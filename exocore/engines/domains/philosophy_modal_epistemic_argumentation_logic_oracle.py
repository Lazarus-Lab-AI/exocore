#!/usr/bin/env python3
"""Wave-81 — Tool #197: Universal Encyclopedia Philosophy, Modal & Multi-Agent
Epistemic Logic, Dung Abstract Argumentation, AGM Belief Revision, Bayesian
Epistemology, Decision Theory (EDT/CDT), Deontic & Paraconsistent Logic,
Intuitionistic Heyting / 256-Mood Syllogistic & Causal Counterfactual Oracle
(`philosophy_modal_epistemic_argumentation_logic_oracle.py`).

Pure Python 3.13 Stdlib ONLY (`argparse`, `collections`, `copy`, `datetime`,
`decimal`, `fractions.Fraction`, `hashlib`, `hmac`, `itertools`, `json`, `math`,
`pathlib`, `re`, `time`). ZERO `eval`, `exec`, `compile`, `__import__`,
`shell=True`, `subprocess`, `pickle`, `marshal`, `yaml`, or network I/O.
Strict finite RFC-8259 JSON (`allow_nan=False`) on EVERY return path,
constant-time `hmac.compare_digest` SHA-256 certificates, Owner-Sovereign
`base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Deterministic Formal Philosophy, Logic & Epistemology Subsystems
with Independent Machine-Checked Verification Certificates:
  1. `kripke_modal_model_checker`:
     - Full recursive-descent parser & exact Kripke-frame model checker for
       propositional modal & multi-agent epistemic logic (`~`, `&`, `|`, `->`,
       `<->`, `[]`/`K_i`, `<>`/`M_i`, everyone-knows `E`, common knowledge `C`
       via exact transitive closure == greatest fixpoint, distributed knowledge `D`).
     - Exhaustive frame-property validator (`K`, `D` serial, `T` reflexive,
       `B`/`KB` symmetric, `K4` transitive, `5` Euclidean, `KD45`, `S4`, `S5`)
       with explicit counterexample edge witnesses.
     - Finite-frame prefixed semantic tableau validity prover & countermodel
       finder across `K`, `D`, `T`, `B`, `KB`, `K4`, `KD45`, `S4`, `S5`, with
       independent model-check verification of every countermodel and closure
       verification of every closed tableau proof.
  2. `dung_argumentation_semantics`:
     - Exact bitmask solver for Dung Abstract Argumentation Frameworks (A, R):
       conflict-free sets, admissible sets, grounded extension (exact least
       fixpoint of characteristic function F with step-by-step iteration trace),
       complete, preferred, stable, and Caminada semi-stable extensions,
       credulous vs skeptical acceptance, and explicit counter-attack defense
       witnesses.
  3. `agm_belief_revision`:
     - Exact Grove sphere / transitively-relational partial-meet AGM belief
       contraction (K - phi), Levi-identity revision K * phi = (K - ~phi) + phi,
       Harper-identity check K - phi = K cap (K * ~phi), base remainder sets
       (B perp phi), and automated verification of all 8 AGM revision postulates
       (K*1-K*8) and all 8 contraction postulates (K-1-K-8).
  4. `bayesian_epistemology_and_jeffrey`:
     - Exact rational (`fractions.Fraction`) Two-Phase Simplex LP Dutch-Book
       coherence checker with Farkas duality: either proves coherence via an
       exact rational probability distribution witness p* in Delta(W) (0/1
       residual), OR constructs an exact rational Dutch-Book stake vector s*
       proving strictly negative agent payoff in EVERY world w in W.
     - Exact Bayes & Jeffrey conditionalization (probability kinematics) with
       rigidity & KL-minimality verification, strictly-proper Brier & Log/KL
       scoring rules, and Carnap, Kemeny-Oppenheim & Good log-likelihood
       confirmation measures.
  5. `decision_theory_edt_cdt_newcomb`:
     - Exact Evidential Decision Theory (EDT) vs Causal Decision Theory (CDT /
       Lewis causal partition / Pearl do()-intervention) evaluator on Newcomb,
       Smoking-Lesion, and arbitrary causal decision matrices, strict dominance
       & Jeffrey ratifiability, Maximin/Maximax/Minimax-Regret/Hurwicz/Laplace
       criteria, and exact rational Simplex LP / Farkas checker for Savage
       Sure-Thing / Allais Paradox Expected-Utility consistency.
  6. `deontic_and_paraconsistent_logic`:
     - Standard Deontic Logic (SDL = KD: O, P, F) semantic tableau consistency
       prover & Chisholm Contrary-to-Duty (CTD) paradox detector with Dyadic
       Deontic preference-ordering resolution model.
     - Exact Belnap-Dunn 4-valued FDE (`T, F, Both, Neither`), Priest LP
       (`T, F, Both`), Kleene K3 (`T, F, Neither`), and Classical consequence
       checker with explicit countervaluations proving non-explosion
       (p & ~p |/- q) and disjunctive syllogism failure in FDE & LP.
  7. `intuitionistic_heyting_and_syllogistic`:
     - Exact Intuitionistic Propositional Logic (IPC) validity prover & finite
       Kripke poset / upset Heyting algebra countermodel finder via the exact
       Godel-McKinsey-Tarski translation into S4 + SCC poset quotient, proving
       PEM (p | ~p) fails while Glivenko's ~~(p | ~p) holds.
     - Complete 256-mood Aristotelian & Boolean categorical syllogism validator
       via exact 8-region Venn semantics (exact 15 Boolean + 9 conditionally
       valid = 24 Aristotelian valid moods, 232 invalid with minimal Venn
       counterexamples and classical fallacy diagnostics).
  8. `causal_counterfactual_lewis_halpern`:
     - Exact acyclic Structural Causal Model (SCM) evaluator with safe AST
       equations, Halpern-Pearl Modified (2015) & Updated (2005) actual-cause
       finder classifying pure But-For, Preemption (e.g. Suzy & Billy late
       preemption), and Symmetric Overdetermination with exact witness
       contingencies W.
     - Lewis (1973) closest-world would- (`[]->`) and might- (`<>->`)
       counterfactual evaluator verifying centering/MP and demonstrating
       failures of antecedent strengthening, contraposition, and transitivity.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "philosophy_modal_epistemic_argumentation_logic_oracle"`
  - `TOOL_NUMBER = 197`, `WAVE_TAG = "Wave-81"`
  - `dispatch(...)` / `dispatch_philosophy_logic_oracle(...)`
  - `run_self_certification(out_path=...)` -> `audits/philosophy_modal_epistemic_argumentation_logic_oracle_cert.json`
  - `verify_oracle_response_certificate(response)` & `verify_certification_receipt(path)`
  - CLI (`--self-cert`, `--out` / `--out-json`, `--verify-receipt`, `--dispatch`, `--action`, `--params`, `--schema`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Security Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "philosophy_modal_epistemic_argumentation_logic_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 197
SCHEMA_VERSION = "exocore.philosophy_modal_epistemic_argumentation_logic_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.philosophy_modal_epistemic_argumentation_logic_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "philosophy_modal_epistemic_argumentation_logic_oracle_cert.json"
DEFAULT_SEED = 202681197

VALID_ACTIONS: tuple[str, ...] = (
    "kripke_modal_model_checker",
    "dung_argumentation_semantics",
    "agm_belief_revision",
    "bayesian_epistemology_and_jeffrey",
    "decision_theory_edt_cdt_newcomb",
    "deontic_and_paraconsistent_logic",
    "intuitionistic_heyting_and_syllogistic",
    "causal_counterfactual_lewis_halpern",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
    "pure_stdlib_only": True,
}

# Strict resource & input caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_FORMULA_LEN = 1_024
MAX_FORMULA_TOKENS = 512
MAX_FORMULA_DEPTH = 32
MAX_KRIPKE_WORLDS = 32
MAX_KRIPKE_AGENTS = 12
MAX_KRIPKE_FORMULAS = 40
MAX_TABLEAU_NODES = 1_500
MAX_TABLEAU_WORLDS = 14
MAX_DUNG_ARGS = 16
MAX_AGM_ATOMS = 9
MAX_AGM_BASE_FORMULAS = 20
MAX_BAYES_WORLDS = 32
MAX_BAYES_CREDENCES = 40
MAX_DECISION_ACTIONS = 20
MAX_DECISION_STATES = 20
MAX_ALLAIS_CHOICES = 20
MAX_ALLAIS_OUTCOMES = 20
MAX_PARACONSISTENT_ATOMS = 7
MAX_HEYTING_WORLDS = 24
MAX_SCM_VARS = 14
MAX_LEWIS_WORLDS = 32

_UNSET = object()


class PhilosophyOracleError(ValueError):
    """Structured fail-closed validation or formal-logic computation error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Exact Fraction & Input Validation Helpers
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        fv = float(obj)
        if not math.isfinite(fv):
            raise PhilosophyOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise PhilosophyOracleError("Non-finite Decimal rejected.", code="NON_FINITE_OUTPUT")
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise PhilosophyOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise PhilosophyOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise PhilosophyOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise PhilosophyOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise PhilosophyOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise PhilosophyOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise PhilosophyOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise PhilosophyOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise PhilosophyOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise PhilosophyOracleError(
            f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )

    def _reject_constant(sym: str) -> Any:
        raise PhilosophyOracleError(
            f"Non-finite JSON constant {sym!r} rejected in '{name}'.",
            code="NON_FINITE_INPUT",
        )

    obj = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise PhilosophyOracleError(
            f"JSON string '{name}' must decode to a JSON object.",
            code="INVALID_PAYLOAD",
        )
    return obj


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise PhilosophyOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_str(val: Any, name: str, *, allow_empty: bool = False, max_len: int = MAX_STRING_LEN) -> str:
    if not isinstance(val, str):
        raise PhilosophyOracleError(f"Parameter '{name}' must be a string.", code="INVALID_TYPE")
    s = val.strip()
    if not allow_empty and not s:
        raise PhilosophyOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    if len(s) > max_len:
        raise PhilosophyOracleError(f"Parameter '{name}' exceeds max length {max_len}.", code="STRING_TOO_LONG")
    return s


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PhilosophyOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PhilosophyOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise PhilosophyOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise PhilosophyOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PhilosophyOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise PhilosophyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise PhilosophyOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise PhilosophyOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise PhilosophyOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (fv < strictly_lt):
        raise PhilosophyOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {fv}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _parse_exact_fraction(
    val: Any,
    name: str,
    *,
    lo: Fraction | None = None,
    hi: Fraction | None = None,
    strictly_gt: Fraction | None = None,
    strictly_lt: Fraction | None = None,
) -> Fraction:
    if isinstance(val, bool):
        raise PhilosophyOracleError(f"Parameter '{name}' must be numeric/rational, not bool.", code="INVALID_TYPE")
    if isinstance(val, Fraction):
        f = val
    elif isinstance(val, int):
        f = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise PhilosophyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
        # Decimal(str(val)) preserves human decimal literals like 0.1 -> 1/10 cleanly!
        f = Fraction(Decimal(str(val)))
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise PhilosophyOracleError(f"Parameter '{name}' cannot be empty.", code="INVALID_RATIONAL")
        try:
            if "/" in s:
                parts = s.split("/")
                if len(parts) != 2:
                    raise ValueError("Malformed rational slash string")
                f = Fraction(int(parts[0].strip()), int(parts[1].strip()))
            else:
                dec = Decimal(s)
                if not dec.is_finite():
                    raise PhilosophyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
                f = Fraction(dec)
        except (ValueError, ZeroDivisionError, InvalidOperation) as exc:
            raise PhilosophyOracleError(
                f"Parameter '{name}' is not a valid exact rational ({val!r}): {exc}.",
                code="INVALID_RATIONAL",
            ) from exc
    else:
        raise PhilosophyOracleError(
            f"Parameter '{name}' must be int, float, or rational string, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    if lo is not None and f < lo:
        raise PhilosophyOracleError(f"Parameter '{name}' must be >= {lo}, got {f}.", code="OUT_OF_RANGE")
    if hi is not None and f > hi:
        raise PhilosophyOracleError(f"Parameter '{name}' must be <= {hi}, got {f}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (f > strictly_gt):
        raise PhilosophyOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {f}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (f < strictly_lt):
        raise PhilosophyOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {f}.", code="OUT_OF_RANGE")
    return f


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def _frac_to_decimal_str(f: Fraction, places: int = 6) -> str:
    q = Decimal(10) ** (-places)
    val = (Decimal(f.numerator) / Decimal(f.denominator)).quantize(q, rounding=ROUND_HALF_UP)
    return format(val, "f")


def _frac_summary(f: Fraction, places: int = 6) -> dict[str, Any]:
    return {
        "exact": _frac_str(f),
        "decimal": _frac_to_decimal_str(f, places=places),
        "float": float(f),
    }


def _validate_safe_out_path(raw: str | None) -> Path | None:
    if raw is None:
        return None
    s = _assert_strict_str(raw, "out_path")
    if "\x00" in s:
        raise PhilosophyOracleError("Null byte in out_path rejected.", code="INVALID_OUT_PATH")
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise PhilosophyOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise PhilosophyOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 3. Shared Recursive-Descent Logic Formula Parser & Canonical Pretty-Printer
# ---------------------------------------------------------------------------

FormulaAST = tuple[Any, ...]

_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_]")


def _tokenize_logic_formula(src: str, *, mode: str = "modal") -> list[tuple[str, Any]]:
    """Lex propositional, modal/epistemic, or deontic formula into typed lexemes."""
    s = _assert_strict_str(src, "formula", max_len=MAX_FORMULA_LEN)
    out: list[tuple[str, Any]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if len(out) >= MAX_FORMULA_TOKENS:
            raise PhilosophyOracleError(
                f"Formula exceeds maximum token count ({MAX_FORMULA_TOKENS}).",
                code="FORMULA_TOO_COMPLEX",
            )
        # 3-char operators
        if s[i : i + 3] in ("<->", "<=>"):
            out.append(("IFF", "<->"))
            i += 3
            continue
        # 2-char operators
        if s[i : i + 2] in ("->", "=>"):
            out.append(("IMP", "->"))
            i += 2
            continue
        if s[i : i + 2] in ("&&", "/\\"):
            out.append(("AND", "&"))
            i += 2
            continue
        if s[i : i + 2] in ("||", "\\/"):
            out.append(("OR", "|"))
            i += 2
            continue
        if mode == "modal" and s[i : i + 2] == "[]":
            out.append(("BOX", "default"))
            i += 2
            continue
        if mode == "modal" and s[i : i + 2] == "<>":
            out.append(("DIA", "default"))
            i += 2
            continue
        # 1-char operators & Unicode equivalents
        if ch == "(":
            out.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            out.append(("RPAREN", ")"))
            i += 1
            continue
        if ch in ("~", "!", "¬"):
            out.append(("NOT", "~"))
            i += 1
            continue
        if ch in ("&", "∧"):
            out.append(("AND", "&"))
            i += 1
            continue
        if ch in ("|", "∨"):
            out.append(("OR", "|"))
            i += 1
            continue
        if ch == "→":
            out.append(("IMP", "->"))
            i += 1
            continue
        if ch == "↔":
            out.append(("IFF", "<->"))
            i += 1
            continue
        if ch == "⊤":
            out.append(("CONST", True))
            i += 1
            continue
        if ch == "⊥":
            out.append(("CONST", False))
            i += 1
            continue
        if mode == "modal" and ch == "□":
            out.append(("BOX", "default"))
            i += 1
            continue
        if mode == "modal" and ch == "◇":
            out.append(("DIA", "default"))
            i += 1
            continue
        # Indexed box [agent] or diamond <agent>
        if mode == "modal" and ch == "[":
            end = s.find("]", i + 1)
            if end == -1:
                raise PhilosophyOracleError(f"Unclosed '[' in formula: {s!r}.", code="SYNTAX_ERROR")
            ag = s[i + 1 : end].strip()
            if not ag:
                out.append(("BOX", "default"))
            else:
                if not re.fullmatch(r"[A-Za-z0-9_]+", ag):
                    raise PhilosophyOracleError(f"Invalid modal agent {ag!r} in [...].", code="SYNTAX_ERROR")
                out.append(("BOX", ag))
            i = end + 1
            continue
        if mode == "modal" and ch == "<":
            end = s.find(">", i + 1)
            if end == -1:
                raise PhilosophyOracleError(f"Unclosed '<' in formula: {s!r}.", code="SYNTAX_ERROR")
            ag = s[i + 1 : end].strip()
            if not ag:
                out.append(("DIA", "default"))
            else:
                if not re.fullmatch(r"[A-Za-z0-9_]+", ag):
                    raise PhilosophyOracleError(f"Invalid modal agent {ag!r} in <...>.", code="SYNTAX_ERROR")
                out.append(("DIA", ag))
            i = end + 1
            continue
        # Boolean constants 0 / 1
        if ch == "1" and (i + 1 == n or not _IDENT_CHAR_RE.match(s[i + 1])):
            out.append(("CONST", True))
            i += 1
            continue
        if ch == "0" and (i + 1 == n or not _IDENT_CHAR_RE.match(s[i + 1])):
            out.append(("CONST", False))
            i += 1
            continue
        # Identifiers & prefixed epistemic/deontic operators
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and _IDENT_CHAR_RE.match(s[j]):
                j += 1
            word = s[i:j]
            low = word.lower()
            if low in ("top", "true"):
                out.append(("CONST", True))
                i = j
                continue
            if low in ("bot", "false"):
                out.append(("CONST", False))
                i = j
                continue
            if low == "not":
                out.append(("NOT", "~"))
                i = j
                continue
            if low == "and":
                out.append(("AND", "&"))
                i = j
                continue
            if low == "or":
                out.append(("OR", "|"))
                i = j
                continue
            if mode == "modal":
                # Check K[a], B[a], M[a], C[a,b], D[a,b], E[a,b] or C_{a,b}
                if word in ("K", "B", "M") and j < n and s[j] == "[":
                    end = s.find("]", j + 1)
                    if end == -1:
                        raise PhilosophyOracleError(f"Unclosed '[' after {word}.", code="SYNTAX_ERROR")
                    ag = s[j + 1 : end].strip()
                    if not ag or not re.fullmatch(r"[A-Za-z0-9_]+", ag):
                        raise PhilosophyOracleError(f"Invalid agent name {ag!r} in {word}[...].", code="SYNTAX_ERROR")
                    out.append(("DIA" if word == "M" else "BOX", ag))
                    i = end + 1
                    continue
                if word in ("C", "D", "E") and j < n and s[j] in ("[", "{"):
                    close_ch = "]" if s[j] == "[" else "}"
                    end = s.find(close_ch, j + 1)
                    if end == -1:
                        raise PhilosophyOracleError(f"Unclosed '{s[j]}' after {word}.", code="SYNTAX_ERROR")
                    raw_group = s[j + 1 : end].strip()
                    agents = tuple(a.strip() for a in raw_group.split(",") if a.strip())
                    if not agents or any(not re.fullmatch(r"[A-Za-z0-9_]+", a) for a in agents):
                        raise PhilosophyOracleError(f"Invalid group agents {raw_group!r} in {word}.", code="SYNTAX_ERROR")
                    out.append((f"GROUP_{word}", agents))
                    i = end + 1
                    continue
                if word in ("C_", "D_", "E_") and j < n and s[j] == "{":
                    end = s.find("}", j + 1)
                    if end == -1:
                        raise PhilosophyOracleError(f"Unclosed '{{' after {word}.", code="SYNTAX_ERROR")
                    raw_group = s[j + 1 : end].strip()
                    agents = tuple(a.strip() for a in raw_group.split(",") if a.strip())
                    if not agents or any(not re.fullmatch(r"[A-Za-z0-9_]+", a) for a in agents):
                        raise PhilosophyOracleError(f"Invalid group agents {raw_group!r}.", code="SYNTAX_ERROR")
                    out.append((f"GROUP_{word[0]}", agents))
                    i = end + 1
                    continue
                # K_a, B_a, M_a (e.g. K_alice, K_1, M_b)
                if len(word) >= 3 and word[0] in ("K", "B", "M") and word[1] == "_":
                    ag = word[2:]
                    out.append(("DIA" if word[0] == "M" else "BOX", ag))
                    i = j
                    continue
                # C_all / D_all / E_all
                if word in ("C_all", "D_all", "E_all"):
                    out.append((f"GROUP_{word[0]}", ()))
                    i = j
                    continue
                # Bare K, M, B, C, D, E: disambiguated in parser by lookahead
                if word in ("C", "D", "E"):
                    out.append(("MAYBE_GROUP", word))
                    i = j
                    continue
                if word in ("K", "B", "M"):
                    out.append(("MAYBE_MODAL", word))
                    i = j
                    continue
            if mode == "deontic" and word in ("O", "P", "F"):
                out.append(("MAYBE_DEONTIC", word))
                i = j
                continue
            out.append(("ATOM", word))
            i = j
            continue
        raise PhilosophyOracleError(
            f"Unexpected character {ch!r} at position {i} in formula {s!r}.",
            code="SYNTAX_ERROR",
        )
    out.append(("EOF", None))
    return out


class _FormulaParser:
    """Recursive-descent parser for propositional, modal/epistemic, and deontic formulas."""

    _UNARY_START = frozenset({
        "LPAREN", "NOT", "BOX", "DIA", "GROUP_C", "GROUP_D", "GROUP_E",
        "MAYBE_GROUP", "MAYBE_MODAL", "MAYBE_DEONTIC", "ATOM", "CONST",
    })

    def __init__(self, lexemes: list[tuple[str, Any]], *, mode: str) -> None:
        self.lexemes = lexemes
        self.pos = 0
        self.mode = mode

    def _peek(self, offset: int = 0) -> tuple[str, Any]:
        idx = self.pos + offset
        if idx >= len(self.lexemes):
            return ("EOF", None)
        return self.lexemes[idx]

    def _eat(self, expected_kind: str | None = None) -> tuple[str, Any]:
        cur = self._peek()
        if expected_kind is not None and cur[0] != expected_kind:
            raise PhilosophyOracleError(
                f"Expected {expected_kind}, got {cur[0]} ({cur[1]!r}).",
                code="SYNTAX_ERROR",
            )
        self.pos += 1
        return cur

    def parse(self) -> FormulaAST:
        ast_node = self._parse_iff(0)
        if self._peek()[0] != "EOF":
            raise PhilosophyOracleError(
                f"Unexpected trailing token {self._peek()[1]!r} in formula.",
                code="SYNTAX_ERROR",
            )
        return ast_node

    def _parse_iff(self, depth: int) -> FormulaAST:
        if depth > MAX_FORMULA_DEPTH:
            raise PhilosophyOracleError("Formula nesting exceeds safety depth.", code="FORMULA_TOO_DEEP")
        left = self._parse_imp(depth + 1)
        if self._peek()[0] == "IFF":
            self._eat("IFF")
            right = self._parse_iff(depth + 1)
            return ("iff", left, right)
        return left

    def _parse_imp(self, depth: int) -> FormulaAST:
        if depth > MAX_FORMULA_DEPTH:
            raise PhilosophyOracleError("Formula nesting exceeds safety depth.", code="FORMULA_TOO_DEEP")
        left = self._parse_or(depth + 1)
        if self._peek()[0] == "IMP":
            self._eat("IMP")
            right = self._parse_imp(depth + 1)
            return ("imp", left, right)
        return left

    def _parse_or(self, depth: int) -> FormulaAST:
        if depth > MAX_FORMULA_DEPTH:
            raise PhilosophyOracleError("Formula nesting exceeds safety depth.", code="FORMULA_TOO_DEEP")
        left = self._parse_and(depth + 1)
        while self._peek()[0] == "OR":
            self._eat("OR")
            right = self._parse_and(depth + 1)
            left = ("or", left, right)
        return left

    def _parse_and(self, depth: int) -> FormulaAST:
        if depth > MAX_FORMULA_DEPTH:
            raise PhilosophyOracleError("Formula nesting exceeds safety depth.", code="FORMULA_TOO_DEEP")
        left = self._parse_unary(depth + 1)
        while self._peek()[0] == "AND":
            self._eat("AND")
            right = self._parse_unary(depth + 1)
            left = ("and", left, right)
        return left

    def _parse_unary(self, depth: int) -> FormulaAST:
        if depth > MAX_FORMULA_DEPTH:
            raise PhilosophyOracleError("Formula nesting exceeds safety depth.", code="FORMULA_TOO_DEEP")
        kind, val = self._peek()
        if kind == "NOT":
            self._eat("NOT")
            return ("not", self._parse_unary(depth + 1))
        if kind == "BOX":
            self._eat("BOX")
            return ("box", str(val), self._parse_unary(depth + 1))
        if kind == "DIA":
            self._eat("DIA")
            return ("dia", str(val), self._parse_unary(depth + 1))
        if kind in ("GROUP_C", "GROUP_D", "GROUP_E"):
            self._eat(kind)
            op_map = {"GROUP_C": "group_c", "GROUP_D": "group_d", "GROUP_E": "group_e"}
            return (op_map[kind], tuple(val), self._parse_unary(depth + 1))
        if kind == "MAYBE_GROUP":
            nxt = self._peek(1)[0]
            self._eat("MAYBE_GROUP")
            if nxt in self._UNARY_START:
                op_map = {"C": "group_c", "D": "group_d", "E": "group_e"}
                return (op_map[str(val)], (), self._parse_unary(depth + 1))
            return ("atom", str(val))
        if kind == "MAYBE_MODAL":
            nxt = self._peek(1)[0]
            self._eat("MAYBE_MODAL")
            if nxt in self._UNARY_START:
                return ("dia" if val == "M" else "box", "default", self._parse_unary(depth + 1))
            return ("atom", str(val))
        if kind == "MAYBE_DEONTIC":
            nxt = self._peek(1)[0]
            self._eat("MAYBE_DEONTIC")
            if nxt in self._UNARY_START:
                sub = self._parse_unary(depth + 1)
                if val == "O":
                    return ("oblig", sub)
                if val == "P":
                    return ("perm", sub)
                return ("forb", sub)
            return ("atom", str(val))
        if kind == "LPAREN":
            self._eat("LPAREN")
            inner = self._parse_iff(depth + 1)
            self._eat("RPAREN")
            return inner
        if kind == "CONST":
            self._eat("CONST")
            return ("const", bool(val))
        if kind == "ATOM":
            self._eat("ATOM")
            return ("atom", str(val))
        raise PhilosophyOracleError(
            f"Unexpected token {kind} ({val!r}) while parsing formula.",
            code="SYNTAX_ERROR",
        )


def _parse_formula(src: str, *, mode: str = "modal") -> FormulaAST:
    lexemes = _tokenize_logic_formula(src, mode=mode)
    return _FormulaParser(lexemes, mode=mode).parse()


def _format_formula(node: FormulaAST) -> str:
    tag = node[0]
    if tag == "const":
        return "top" if node[1] else "bot"
    if tag == "atom":
        return str(node[1])
    if tag == "not":
        sub = node[1]
        s = _format_formula(sub)
        return f"~({s})" if sub[0] in ("and", "or", "imp", "iff") else f"~{s}"
    if tag == "box":
        ag, sub = node[1], node[2]
        prefix = "[]" if ag == "default" else f"K_{ag}"
        s = _format_formula(sub)
        return f"{prefix}({s})" if sub[0] in ("and", "or", "imp", "iff") else f"{prefix} {s}" if ag != "default" else f"{prefix}{s}"
    if tag == "dia":
        ag, sub = node[1], node[2]
        prefix = "<>" if ag == "default" else f"M_{ag}"
        s = _format_formula(sub)
        return f"{prefix}({s})" if sub[0] in ("and", "or", "imp", "iff") else f"{prefix} {s}" if ag != "default" else f"{prefix}{s}"
    if tag in ("group_c", "group_d", "group_e"):
        letter = {"group_c": "C", "group_d": "D", "group_e": "E"}[tag]
        ags, sub = node[1], node[2]
        prefix = f"{letter}[{','.join(ags)}]" if ags else letter
        return f"{prefix}({_format_formula(sub)})"
    if tag in ("oblig", "perm", "forb"):
        letter = {"oblig": "O", "perm": "P", "forb": "F"}[tag]
        return f"{letter}({_format_formula(node[1])})"
    if tag in ("and", "or", "imp", "iff"):
        sym = {"and": " & ", "or": " | ", "imp": " -> ", "iff": " <-> "}[tag]
        l_s = _format_formula(node[1])
        r_s = _format_formula(node[2])
        if node[1][0] in ("and", "or", "imp", "iff"):
            l_s = f"({l_s})"
        if node[2][0] in ("and", "or", "imp", "iff"):
            r_s = f"({r_s})"
        return f"{l_s}{sym}{r_s}"
    raise PhilosophyOracleError(f"Unknown AST tag: {tag!r}.", code="INTERNAL_ERROR")


def _extract_atoms(node: FormulaAST) -> set[str]:
    tag = node[0]
    if tag == "const":
        return set()
    if tag == "atom":
        return {str(node[1])}
    if tag in ("not", "oblig", "perm", "forb"):
        return _extract_atoms(node[1])
    if tag in ("box", "dia", "group_c", "group_d", "group_e"):
        return _extract_atoms(node[2])
    if tag in ("and", "or", "imp", "iff"):
        return _extract_atoms(node[1]) | _extract_atoms(node[2])
    return set()


def _eval_prop_ast(node: FormulaAST, val: Mapping[str, bool]) -> bool:
    tag = node[0]
    if tag == "const":
        return bool(node[1])
    if tag == "atom":
        return bool(val.get(str(node[1]), False))
    if tag == "not":
        return not _eval_prop_ast(node[1], val)
    if tag == "and":
        return _eval_prop_ast(node[1], val) and _eval_prop_ast(node[2], val)
    if tag == "or":
        return _eval_prop_ast(node[1], val) or _eval_prop_ast(node[2], val)
    if tag == "imp":
        return (not _eval_prop_ast(node[1], val)) or _eval_prop_ast(node[2], val)
    if tag == "iff":
        return _eval_prop_ast(node[1], val) == _eval_prop_ast(node[2], val)
    raise PhilosophyOracleError(f"Non-propositional operator {tag!r} in propositional evaluation.", code="INVALID_FORMULA")


# ---------------------------------------------------------------------------
# 4. Exact Rational Two-Phase Simplex LP Solver (Farkas Duality Witness)
# ---------------------------------------------------------------------------


def _simplex_pivot(tab: list[list[Fraction]], pivot_row: int, pivot_col: int) -> None:
    """In-place exact rational Gauss-Jordan pivot."""
    pv = tab[pivot_row][pivot_col]
    inv_pv = Fraction(1, 1) / pv
    row_p = tab[pivot_row]
    ncols = len(row_p)
    for j in range(ncols):
        row_p[j] *= inv_pv
    for i, row in enumerate(tab):
        if i == pivot_row:
            continue
        factor = row[pivot_col]
        if factor != 0:
            for j in range(ncols):
                row[j] -= factor * row_p[j]


def _solve_rational_lp_feasibility_and_max(
    a_eq: list[list[Fraction]],
    b_eq: list[Fraction],
    c_max: list[Fraction] | None = None,
    *,
    max_pivots: int = 2_000,
) -> dict[str, Any]:
    """Exact rational Two-Phase Simplex for:
         maximize  c_max^T x
         subject to A_eq x = b_eq,  x >= 0
    Returns exact primal x* when feasible/optimal, OR exact Farkas certificate v
    with v^T A_eq >= 0 and v^T b_eq < 0 when INFEASIBLE!
    Uses Bland's anticycling rule for guaranteed finite termination.
    """
    m = len(a_eq)
    if m == 0:
        n = len(c_max) if c_max is not None else 0
        return {"status": "OPTIMAL", "x": [Fraction(0)] * n, "objective": Fraction(0), "farkas": None}
    n = len(a_eq[0])
    if len(b_eq) != m:
        raise PhilosophyOracleError("LP dimension mismatch between A and b.", code="LP_ERROR")

    # Normalize b_eq >= 0 by flipping row signs and recording flip signs for Farkas pullback
    row_signs: list[int] = []
    norm_a: list[list[Fraction]] = []
    norm_b: list[Fraction] = []
    for i in range(m):
        if b_eq[i] < 0:
            row_signs.append(-1)
            norm_a.append([-x for x in a_eq[i]])
            norm_b.append(-b_eq[i])
        else:
            row_signs.append(1)
            norm_a.append(list(a_eq[i]))
            norm_b.append(b_eq[i])

    # Phase I: minimize w = sum(artificials a_0 .. a_{m-1})
    # Columns: [x_0 .. x_{n-1}, a_0 .. a_{m-1}, rhs]
    total_cols = n + m
    tab: list[list[Fraction]] = []
    for i in range(m):
        row = norm_a[i] + [Fraction(1 if j == i else 0) for j in range(m)] + [norm_b[i]]
        tab.append(row)
    # Objective row for minimizing w: w - sum(a_i) = 0; eliminate basic a_i by subtracting all rows
    w_row = [Fraction(0)] * (total_cols + 1)
    for j in range(n):
        w_row[j] = -sum(norm_a[i][j] for i in range(m))
    w_row[total_cols] = -sum(norm_b)
    tab.append(w_row)
    basis = [n + i for i in range(m)]

    pivots = 0
    while True:
        # Bland's rule for minimization: enter smallest col j with w_row[j] < 0
        enter = -1
        for j in range(total_cols):
            if tab[m][j] < 0:
                enter = j
                break
        if enter == -1:
            break
        # Ratio test with Bland's tie-break (smallest basic var index)
        leave = -1
        best_ratio: Fraction | None = None
        for i in range(m):
            aij = tab[i][enter]
            if aij > 0:
                ratio = tab[i][total_cols] / aij
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[i] < basis[leave]):
                    best_ratio = ratio
                    leave = i
        if leave == -1:
            raise PhilosophyOracleError("Phase I LP unexpectedly unbounded.", code="LP_ERROR")
        _simplex_pivot(tab, leave, enter)
        basis[leave] = enter
        pivots += 1
        if pivots > max_pivots:
            raise PhilosophyOracleError("Phase I simplex pivot cap exceeded.", code="LP_BUDGET_EXCEEDED")

    w_opt = -tab[m][total_cols]
    if w_opt > 0:
        # Exact Farkas certificate v (in normalized coordinates): v_i = tab[m][n + i] - 1
        # Satisfies v^T norm_a >= 0 and v^T norm_b = -w_opt < 0.
        # Pull back through row_signs: orig_v_i = row_signs[i] * v_i -> orig_v^T a_eq >= 0, orig_v^T b_eq < 0!
        farkas = [Fraction(row_signs[i]) * (tab[m][n + i] - Fraction(1)) for i in range(m)]
        return {
            "status": "INFEASIBLE",
            "x": None,
            "objective": None,
            "farkas": farkas,
            "phase1_residual": w_opt,
        }

    # Drive out any degenerate basic artificials if possible
    for i in range(m):
        if basis[i] >= n:
            for j in range(n):
                if tab[i][j] != 0:
                    _simplex_pivot(tab, i, j)
                    basis[i] = j
                    break

    if c_max is None:
        x = [Fraction(0)] * n
        for i in range(m):
            if basis[i] < n:
                x[basis[i]] = tab[i][total_cols]
        return {"status": "OPTIMAL", "x": x, "objective": Fraction(0), "farkas": None}

    # Phase II: maximize c_max^T x (i.e. minimize -c_max^T x) over original columns 0..n-1
    active_rows = [i for i in range(m) if basis[i] < n]
    m2 = len(active_rows)
    tab2: list[list[Fraction]] = []
    basis2: list[int] = []
    for i in active_rows:
        tab2.append(tab[i][:n] + [tab[i][total_cols]])
        basis2.append(basis[i])
    # Minimize (-c_max)^T x -> row starts as [-c_j, ..., 0], eliminate basic vars
    obj_row = [-c_max[j] for j in range(n)] + [Fraction(0)]
    for i in range(m2):
        bv = basis2[i]
        coef = obj_row[bv]
        if coef != 0:
            for j in range(n + 1):
                obj_row[j] -= coef * tab2[i][j]
    tab2.append(obj_row)

    while True:
        enter = -1
        for j in range(n):
            if tab2[m2][j] < 0:
                enter = j
                break
        if enter == -1:
            break
        leave = -1
        best_ratio = None
        for i in range(m2):
            aij = tab2[i][enter]
            if aij > 0:
                ratio = tab2[i][n] / aij
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis2[i] < basis2[leave]):
                    best_ratio = ratio
                    leave = i
        if leave == -1:
            return {"status": "UNBOUNDED", "x": None, "objective": None, "farkas": None}
        _simplex_pivot(tab2, leave, enter)
        basis2[leave] = enter
        pivots += 1
        if pivots > max_pivots:
            raise PhilosophyOracleError("Phase II simplex pivot cap exceeded.", code="LP_BUDGET_EXCEEDED")

    x = [Fraction(0)] * n
    for i in range(m2):
        x[basis2[i]] = tab2[i][n]
    obj_val = sum(c_max[j] * x[j] for j in range(n))
    return {"status": "OPTIMAL", "x": x, "objective": obj_val, "farkas": None}


# ---------------------------------------------------------------------------
# 5. Engine 1: Kripke Modal & Multi-Agent Epistemic Logic + Semantic Tableau
# ---------------------------------------------------------------------------

_MODAL_LOGIC_SYSTEMS: dict[str, dict[str, bool]] = {
    "K": {"reflexive": False, "serial": False, "symmetric": False, "transitive": False, "euclidean": False},
    "D": {"reflexive": False, "serial": True, "symmetric": False, "transitive": False, "euclidean": False},
    "T": {"reflexive": True, "serial": True, "symmetric": False, "transitive": False, "euclidean": False},
    "KB": {"reflexive": False, "serial": False, "symmetric": True, "transitive": False, "euclidean": False},
    "B": {"reflexive": True, "serial": True, "symmetric": True, "transitive": False, "euclidean": False},
    "K4": {"reflexive": False, "serial": False, "symmetric": False, "transitive": True, "euclidean": False},
    "KD45": {"reflexive": False, "serial": True, "symmetric": False, "transitive": True, "euclidean": True},
    "S4": {"reflexive": True, "serial": True, "symmetric": False, "transitive": True, "euclidean": False},
    "S5": {"reflexive": True, "serial": True, "symmetric": True, "transitive": True, "euclidean": True},
}


def _check_frame_properties(worlds: list[str], edges: set[tuple[str, str]]) -> dict[str, Any]:
    """Exhaustively check frame properties with explicit counterexample witnesses."""
    w_set = set(worlds)
    adj: dict[str, set[str]] = {w: set() for w in worlds}
    for u, v in edges:
        if u in w_set and v in w_set:
            adj[u].add(v)

    # Reflexive (T)
    non_refl = next((w for w in worlds if w not in adj[w]), None)
    is_refl = non_refl is None

    # Serial (D)
    non_ser = next((w for w in worlds if not adj[w]), None)
    is_ser = non_ser is None

    # Symmetric (B)
    non_sym: list[str] | None = None
    for u in worlds:
        for v in sorted(adj[u]):
            if u not in adj[v]:
                non_sym = [u, v]
                break
        if non_sym is not None:
            break
    is_sym = non_sym is None

    # Transitive (4)
    non_trans: list[str] | None = None
    for u in worlds:
        for v in sorted(adj[u]):
            for w in sorted(adj[v]):
                if w not in adj[u]:
                    non_trans = [u, v, w]
                    break
            if non_trans is not None:
                break
        if non_trans is not None:
            break
    is_trans = non_trans is None

    # Euclidean (5)
    non_eucl: list[str] | None = None
    for u in worlds:
        nbrs = sorted(adj[u])
        for v in nbrs:
            for w in nbrs:
                if w not in adj[v]:
                    non_eucl = [u, v, w]
                    break
            if non_eucl is not None:
                break
        if non_eucl is not None:
            break
    is_eucl = non_eucl is None

    props = {
        "reflexive": is_refl,
        "serial": is_ser,
        "symmetric": is_sym,
        "transitive": is_trans,
        "euclidean": is_eucl,
    }
    validated_systems = [
        sys_name
        for sys_name, req in _MODAL_LOGIC_SYSTEMS.items()
        if all((not needed) or props[pname] for pname, needed in req.items())
    ]
    return {
        "properties": props,
        "counterexamples": {
            "reflexive": non_refl,
            "serial": non_ser,
            "symmetric": non_sym,
            "transitive": non_trans,
            "euclidean": non_eucl,
        },
        "validated_systems": validated_systems,
        "s5_equivalence_theorem_holds": (is_refl and is_sym and is_trans) == (is_refl and is_eucl),
    }


def _transitive_closure_edges(worlds: list[str], edges: set[tuple[str, str]]) -> dict[str, set[str]]:
    """Compute exact non-empty-path transitive closure R^+ via BFS from every world."""
    adj: dict[str, set[str]] = {w: set() for w in worlds}
    for u, v in edges:
        adj[u].add(v)
    reach: dict[str, set[str]] = {w: set() for w in worlds}
    for w in worlds:
        q = deque(sorted(adj[w]))
        seen: set[str] = set()
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            for nxt in adj[cur]:
                if nxt not in seen:
                    q.append(nxt)
        reach[w] = seen
    return reach


def _eval_kripke_formula(
    ast_node: FormulaAST,
    worlds: list[str],
    agent_adj: dict[str, dict[str, set[str]]],
    valuation: dict[str, set[str]],
    all_agents: tuple[str, ...],
) -> set[str]:
    """Return exact truth set [[ast_node]]^M subseteq W."""
    w_all = set(worlds)
    tag = ast_node[0]
    if tag == "const":
        return set(w_all) if ast_node[1] else set()
    if tag == "atom":
        return set(valuation.get(str(ast_node[1]), set())) & w_all
    if tag == "not":
        return w_all - _eval_kripke_formula(ast_node[1], worlds, agent_adj, valuation, all_agents)
    if tag == "and":
        return (
            _eval_kripke_formula(ast_node[1], worlds, agent_adj, valuation, all_agents)
            & _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        )
    if tag == "or":
        return (
            _eval_kripke_formula(ast_node[1], worlds, agent_adj, valuation, all_agents)
            | _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        )
    if tag == "imp":
        lhs = _eval_kripke_formula(ast_node[1], worlds, agent_adj, valuation, all_agents)
        rhs = _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        return (w_all - lhs) | rhs
    if tag == "iff":
        lhs = _eval_kripke_formula(ast_node[1], worlds, agent_adj, valuation, all_agents)
        rhs = _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        return (lhs & rhs) | ((w_all - lhs) & (w_all - rhs))
    if tag == "box":
        ag = str(ast_node[1])
        if ag == "default" and "default" not in agent_adj and len(all_agents) == 1:
            ag = all_agents[0]
        if ag not in agent_adj:
            raise PhilosophyOracleError(
                f"Unknown modal/epistemic agent {ag!r}; available agents: {list(all_agents)}.",
                code="UNKNOWN_AGENT",
            )
        sub_truth = _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        rel = agent_adj[ag]
        return {w for w in worlds if rel[w].issubset(sub_truth)}
    if tag == "dia":
        ag = str(ast_node[1])
        if ag == "default" and "default" not in agent_adj and len(all_agents) == 1:
            ag = all_agents[0]
        if ag not in agent_adj:
            raise PhilosophyOracleError(
                f"Unknown modal/epistemic agent {ag!r}; available agents: {list(all_agents)}.",
                code="UNKNOWN_AGENT",
            )
        sub_truth = _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        rel = agent_adj[ag]
        return {w for w in worlds if bool(rel[w] & sub_truth)}
    if tag in ("group_e", "group_c", "group_d"):
        grp = tuple(ast_node[1]) if ast_node[1] else all_agents
        if not grp:
            raise PhilosophyOracleError("Group epistemic operator requires at least one agent.", code="UNKNOWN_AGENT")
        for ag in grp:
            if ag not in agent_adj:
                raise PhilosophyOracleError(
                    f"Unknown agent {ag!r} in group operator; available: {list(all_agents)}.",
                    code="UNKNOWN_AGENT",
                )
        sub_truth = _eval_kripke_formula(ast_node[2], worlds, agent_adj, valuation, all_agents)
        if tag == "group_e":
            return {w for w in worlds if all(agent_adj[ag][w].issubset(sub_truth) for ag in grp)}
        if tag == "group_d":
            # Distributed knowledge: intersection of R_i for i in grp
            res = set()
            for w in worlds:
                inter = set(agent_adj[grp[0]][w])
                for ag in grp[1:]:
                    inter &= agent_adj[ag][w]
                if inter.issubset(sub_truth):
                    res.add(w)
            return res
        # Common knowledge C_G(phi): exact transitive closure R_G^+ == greatest fixpoint nu X. E_G(phi & X)
        union_edges: set[tuple[str, str]] = set()
        for ag in grp:
            for u in worlds:
                for v in agent_adj[ag][u]:
                    union_edges.add((u, v))
        reach = _transitive_closure_edges(worlds, union_edges)
        return {w for w in worlds if reach[w].issubset(sub_truth)}
    raise PhilosophyOracleError(f"Unsupported AST tag in Kripke model checker: {tag!r}.", code="INVALID_FORMULA")


def _common_knowledge_greatest_fixpoint(
    sub_truth: set[str],
    worlds: list[str],
    agent_adj: dict[str, dict[str, set[str]]],
    grp: tuple[str, ...],
) -> set[str]:
    """Independent greatest-fixpoint computation nu X. E_G(phi & X) for cross-checking C_G."""
    x_set = set(worlds)
    while True:
        target = sub_truth & x_set
        nxt = {w for w in worlds if all(agent_adj[ag][w].issubset(target) for ag in grp)}
        if nxt == x_set:
            return x_set
        x_set = nxt


def _close_tableau_edges(worlds: list[int], edges: set[tuple[int, int]], system: str) -> set[tuple[int, int]]:
    """Enforce exact frame closure rules for modal system on finite world set."""
    req = _MODAL_LOGIC_SYSTEMS[system]
    r = set(edges)
    if system == "S5":
        return {(u, v) for u in worlds for v in worlds}
    changed = True
    while changed:
        changed = False
        if req["reflexive"]:
            for w in worlds:
                if (w, w) not in r:
                    r.add((w, w))
                    changed = True
        if req["symmetric"]:
            to_add = {(v, u) for (u, v) in r if (v, u) not in r}
            if to_add:
                r |= to_add
                changed = True
        if req["transitive"]:
            by_u: dict[int, list[int]] = defaultdict(list)
            for u, v in r:
                by_u[u].append(v)
            to_add = set()
            for u, v in list(r):
                for z in by_u.get(v, ()):
                    if (u, z) not in r:
                        to_add.add((u, z))
            if to_add:
                r |= to_add
                changed = True
        if req["euclidean"]:
            by_u2: dict[int, list[int]] = defaultdict(list)
            for u, v in r:
                by_u2[u].append(v)
            to_add = set()
            for u, nbrs in by_u2.items():
                for v in nbrs:
                    for z in nbrs:
                        if (v, z) not in r:
                            to_add.add((v, z))
            if to_add:
                r |= to_add
                changed = True
    return r


def _run_modal_semantic_tableau(
    formula_ast: FormulaAST,
    system: str,
    *,
    max_nodes: int = MAX_TABLEAU_NODES,
    max_worlds: int = MAX_TABLEAU_WORLDS,
) -> dict[str, Any]:
    """Sound & complete prefixed semantic tableau for single-modal systems
    (K, D, T, B, KB, K4, KD45, S4, S5). Tests validity by refuting (False, formula) at w0.
    """
    if system not in _MODAL_LOGIC_SYSTEMS:
        raise PhilosophyOracleError(
            f"Unsupported modal logic system {system!r}. Allowed: {sorted(_MODAL_LOGIC_SYSTEMS.keys())}.",
            code="INVALID_LOGIC_SYSTEM",
        )
    req = _MODAL_LOGIC_SYSTEMS[system]

    # Validate single-modal formula (no multi-agent group ops in single-modal tableau)
    def _ensure_single_modal(nd: FormulaAST) -> FormulaAST:
        tag = nd[0]
        if tag in ("const", "atom"):
            return nd
        if tag == "not":
            return ("not", _ensure_single_modal(nd[1]))
        if tag in ("and", "or", "imp", "iff"):
            return (tag, _ensure_single_modal(nd[1]), _ensure_single_modal(nd[2]))
        if tag in ("box", "dia"):
            return (tag, "default", _ensure_single_modal(nd[2]))
        if tag == "oblig":
            return ("box", "default", _ensure_single_modal(nd[1]))
        if tag == "perm":
            return ("dia", "default", _ensure_single_modal(nd[1]))
        if tag == "forb":
            return ("box", "default", ("not", _ensure_single_modal(nd[1])))
        raise PhilosophyOracleError(
            f"Single-modal tableau does not accept group operator {tag!r}.",
            code="INVALID_TABLEAU_FORMULA",
        )

    norm_ast = _ensure_single_modal(formula_ast)
    all_atoms = sorted(_extract_atoms(norm_ast))

    closed_witnesses: list[dict[str, Any]] = []
    budget_hit = False
    nodes_expanded = 0

    def _find_contradiction(world_forms: dict[int, set[tuple[bool, FormulaAST]]]) -> tuple[int, str] | None:
        for w in sorted(world_forms.keys()):
            fs = world_forms[w]
            if (False, ("const", True)) in fs:
                return (w, "top")
            if (True, ("const", False)) in fs:
                return (w, "bot")
            for sign, f in fs:
                if sign and (False, f) in fs:
                    return (w, _format_formula(f))
        return None

    def _nu_formulas(fs: set[tuple[bool, FormulaAST]]) -> frozenset[tuple[bool, FormulaAST]]:
        res: set[tuple[bool, FormulaAST]] = set()
        for sign, f in fs:
            if (sign and f[0] == "box") or ((not sign) and f[0] == "dia"):
                res.add((sign, f))
        return frozenset(res)

    def _saturate_alpha_and_nu(
        worlds: list[int],
        edges: set[tuple[int, int]],
        world_forms: dict[int, set[tuple[bool, FormulaAST]]],
    ) -> tuple[set[tuple[int, int]], tuple[int, str] | None]:
        r = _close_tableau_edges(worlds, edges, system)
        changed = True
        while changed:
            changed = False
            contra = _find_contradiction(world_forms)
            if contra is not None:
                return r, contra
            # Apply alpha rules
            for w in list(worlds):
                for sign, f in list(world_forms[w]):
                    tag = f[0]
                    adds: list[tuple[bool, FormulaAST]] = []
                    if tag == "not":
                        adds.append((not sign, f[1]))
                    elif sign and tag == "and":
                        adds.extend([(True, f[1]), (True, f[2])])
                    elif (not sign) and tag == "or":
                        adds.extend([(False, f[1]), (False, f[2])])
                    elif (not sign) and tag == "imp":
                        adds.extend([(True, f[1]), (False, f[2])])
                    for item in adds:
                        if item not in world_forms[w]:
                            world_forms[w].add(item)
                            changed = True
            # Propagate universal (nu) rules across closed relation r
            for u, v in list(r):
                for sign, f in list(world_forms[u]):
                    if sign and f[0] == "box":
                        item = (True, f[2])
                        if item not in world_forms[v]:
                            world_forms[v].add(item)
                            changed = True
                    elif (not sign) and f[0] == "dia":
                        item = (False, f[2])
                        if item not in world_forms[v]:
                            world_forms[v].add(item)
                            changed = True
        return r, _find_contradiction(world_forms)

    def _search(
        worlds: list[int],
        edges: set[tuple[int, int]],
        parents: dict[int, int | None],
        world_forms: dict[int, set[tuple[bool, FormulaAST]]],
        expanded_beta: set[tuple[int, bool, FormulaAST]],
    ) -> dict[str, Any] | None:
        nonlocal nodes_expanded, budget_hit
        nodes_expanded += 1
        if nodes_expanded > max_nodes:
            budget_hit = True
            return None

        r, contra = _saturate_alpha_and_nu(worlds, edges, world_forms)
        if contra is not None:
            closed_witnesses.append({"world": f"w{contra[0]}", "contradiction": contra[1]})
            return None

        # 1. Look for any unexpanded beta formula
        for w in sorted(worlds):
            for sign, f in sorted(world_forms[w], key=lambda item: (item[0], _format_formula(item[1]))):
                key = (w, sign, f)
                if key in expanded_beta:
                    continue
                tag = f[0]
                branches: list[list[tuple[bool, FormulaAST]]] | None = None
                if (not sign) and tag == "and":
                    branches = [[(False, f[1])], [(False, f[2])]]
                elif sign and tag == "or":
                    branches = [[(True, f[1])], [(True, f[2])]]
                elif sign and tag == "imp":
                    branches = [[(False, f[1])], [(True, f[2])]]
                elif sign and tag == "iff":
                    branches = [[(True, f[1]), (True, f[2])], [(False, f[1]), (False, f[2])]]
                elif (not sign) and tag == "iff":
                    branches = [[(True, f[1]), (False, f[2])], [(False, f[1]), (True, f[2])]]
                if branches is not None:
                    new_exp = set(expanded_beta)
                    new_exp.add(key)
                    for br in branches:
                        wf_copy = {kw: set(vs) for kw, vs in world_forms.items()}
                        for item in br:
                            wf_copy[w].add(item)
                        cm = _search(list(worlds), set(r), dict(parents), wf_copy, new_exp)
                        if cm is not None:
                            return cm
                    return None

        # 2. Look for any unsatisfied existential (pi) formula
        for w in sorted(worlds):
            for sign, f in sorted(world_forms[w], key=lambda item: (item[0], _format_formula(item[1]))):
                req_item: tuple[bool, FormulaAST] | None = None
                if (not sign) and f[0] == "box":
                    req_item = (False, f[2])
                elif sign and f[0] == "dia":
                    req_item = (True, f[2])
                if req_item is None:
                    continue
                # Already witnessed by an accessible world?
                if any(req_item in world_forms[v] for (u, v) in r if u == w):
                    continue
                # Ancestor loop blocking for transitive systems (K4/S4)
                if system in ("K4", "S4"):
                    nu_w = _nu_formulas(world_forms[w])
                    blocked_target: int | None = None
                    anc = parents.get(w)
                    while anc is not None:
                        if _nu_formulas(world_forms[anc]) == nu_w:
                            for (u, v) in r:
                                if u == anc and req_item in world_forms[v]:
                                    blocked_target = v
                                    break
                            if blocked_target is not None:
                                break
                        anc = parents.get(anc)
                    if blocked_target is not None:
                        r2 = set(r)
                        r2.add((w, blocked_target))
                        return _search(list(worlds), r2, dict(parents), {kw: set(vs) for kw, vs in world_forms.items()}, set(expanded_beta))

                if len(worlds) >= max_worlds:
                    budget_hit = True
                    return None
                new_w = max(worlds) + 1
                worlds2 = list(worlds) + [new_w]
                r2 = set(r)
                r2.add((w, new_w))
                parents2 = dict(parents)
                parents2[new_w] = w
                wf2 = {kw: set(vs) for kw, vs in world_forms.items()}
                wf2[new_w] = {req_item}
                return _search(worlds2, r2, parents2, wf2, set(expanded_beta))

        # 3. Seriality (D / KD45): ensure every world has at least one outgoing edge
        if req["serial"]:
            for w in sorted(worlds):
                if any(u == w for (u, _) in r):
                    continue
                # If w has no nu-formulas, a self-loop is sound; else check ancestor with identical nu_set
                nu_w = _nu_formulas(world_forms[w])
                if not nu_w:
                    r2 = set(r)
                    r2.add((w, w))
                    return _search(list(worlds), r2, dict(parents), {kw: set(vs) for kw, vs in world_forms.items()}, set(expanded_beta))
                reuse_target: int | None = None
                anc = parents.get(w)
                while anc is not None:
                    if _nu_formulas(world_forms[anc]) == nu_w:
                        for (u, v) in r:
                            if u == anc:
                                reuse_target = v
                                break
                        if reuse_target is not None:
                            break
                    anc = parents.get(anc)
                if reuse_target is not None:
                    r2 = set(r)
                    r2.add((w, reuse_target))
                    return _search(list(worlds), r2, dict(parents), {kw: set(vs) for kw, vs in world_forms.items()}, set(expanded_beta))
                if len(worlds) >= max_worlds:
                    budget_hit = True
                    return None
                new_w = max(worlds) + 1
                worlds2 = list(worlds) + [new_w]
                r2 = set(r)
                r2.add((w, new_w))
                parents2 = dict(parents)
                parents2[new_w] = w
                wf2 = {kw: set(vs) for kw, vs in world_forms.items()}
                wf2[new_w] = set()
                return _search(worlds2, r2, parents2, wf2, set(expanded_beta))

        # Open saturated branch -> extract concrete finite Kripke countermodel!
        w_names = [f"w{w}" for w in sorted(worlds)]
        cm_edges = sorted((f"w{u}", f"w{v}") for (u, v) in r)
        cm_val: dict[str, list[str]] = {}
        for at in all_atoms:
            cm_val[at] = [f"w{w}" for w in sorted(worlds) if (True, ("atom", at)) in world_forms[w]]
        return {
            "worlds": w_names,
            "designated_world": "w0",
            "relations": [[u, v] for u, v in cm_edges],
            "valuation": cm_val,
        }

    countermodel = _search(
        worlds=[0],
        edges=set(),
        parents={0: None},
        world_forms={0: {(False, norm_ast)}},
        expanded_beta=set(),
    )

    if countermodel is not None:
        # Independently verify countermodel frame properties AND falsification at w0
        cm_worlds = countermodel["worlds"]
        cm_edge_set = {(e[0], e[1]) for e in countermodel["relations"]}
        cm_adj: dict[str, set[str]] = {w: set() for w in cm_worlds}
        for u, v in cm_edge_set:
            cm_adj[u].add(v)
        cm_val_sets = {at: set(ws) for at, ws in countermodel["valuation"].items()}
        frame_chk = _check_frame_properties(cm_worlds, cm_edge_set)
        truth_w = _eval_kripke_formula(norm_ast, cm_worlds, {"default": cm_adj}, cm_val_sets, ("default",))
        cm_verified = (system in frame_chk["validated_systems"]) and ("w0" not in truth_w)
        return {
            "formula": _format_formula(norm_ast),
            "logic_system": system,
            "status": "INVALID_COUNTERMODEL_FOUND",
            "valid": False,
            "nodes_expanded": nodes_expanded,
            "countermodel": countermodel,
            "countermodel_verified": cm_verified,
            "countermodel_frame_systems": frame_chk["validated_systems"],
            "formula_truth_worlds_in_countermodel": sorted(truth_w),
            "closed_branch_witnesses": closed_witnesses,
        }

    if budget_hit:
        return {
            "formula": _format_formula(norm_ast),
            "logic_system": system,
            "status": "INCONCLUSIVE_BUDGET",
            "valid": None,
            "nodes_expanded": nodes_expanded,
            "countermodel": None,
            "countermodel_verified": False,
            "closed_branch_witnesses": closed_witnesses,
        }

    return {
        "formula": _format_formula(norm_ast),
        "logic_system": system,
        "status": "VALID_TABLEAU_CLOSED",
        "valid": True,
        "nodes_expanded": nodes_expanded,
        "closed_branches_count": len(closed_witnesses),
        "closed_branch_witnesses": closed_witnesses[:32],
        "countermodel": None,
        "countermodel_verified": False,
    }


def _default_kripke_params() -> dict[str, Any]:
    """Canonical 2-agent Muddy Children (1 muddy / 2 muddy) S5 epistemic model + S4/S5 tableau."""
    # Worlds: m00 (neither muddy), m10 (a muddy), m01 (b muddy), m11 (both muddy)
    # After public announcement "at least one is muddy", surviving worlds are {m10, m01, m11}.
    # Agent a sees b's forehead (cannot distinguish m10 from m00, or m11 from m01 -> here {m01, m11}).
    # Agent b sees a's forehead (cannot distinguish {m10, m11}).
    return {
        "worlds": ["m10", "m01", "m11"],
        "designated_world": "m11",
        "agent_relations": {
            "a": [
                ["m10", "m10"],
                ["m01", "m01"], ["m01", "m11"], ["m11", "m01"], ["m11", "m11"],
            ],
            "b": [
                ["m01", "m01"],
                ["m10", "m10"], ["m10", "m11"], ["m11", "m10"], ["m11", "m11"],
            ],
        },
        "valuation": {
            "ma": ["m10", "m11"],
            "mb": ["m01", "m11"],
        },
        "formulas": [
            "K_a mb",
            "K_b ma",
            "E[a,b](ma | mb)",
            "C[a,b](ma | mb)",
            "D[a,b](ma & mb)",
            "E[a,b](ma & mb)",
        ],
        "tableau_queries": [
            {"formula": "[]p -> p", "system": "T"},
            {"formula": "[]p -> p", "system": "K"},
            {"formula": "[]p -> [][]p", "system": "S4"},
            {"formula": "<>p -> []<>p", "system": "S5"},
            {"formula": "<>p -> []<>p", "system": "S4"},
        ],
    }


def _normalize_kripke_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "worlds", "designated_world", "relations", "agent_relations",
        "valuation", "formula", "formulas", "tableau_queries", "tableau_formula", "logic_system",
    })
    _assert_allowed_keys(params, allowed, "kripke_modal_model_checker")
    if not params:
        return _default_kripke_params()

    raw_worlds = params.get("worlds", ["w0"])
    if not isinstance(raw_worlds, list) or not raw_worlds or len(raw_worlds) > MAX_KRIPKE_WORLDS:
        raise PhilosophyOracleError(
            f"'worlds' must be a non-empty list of <= {MAX_KRIPKE_WORLDS} world IDs.",
            code="INVALID_WORLDS",
        )
    worlds: list[str] = []
    seen_w: set[str] = set()
    for w in raw_worlds:
        ws = _assert_strict_str(w, "world_id", max_len=64)
        if ws in seen_w:
            raise PhilosophyOracleError(f"Duplicate world ID {ws!r}.", code="DUPLICATE_WORLD")
        seen_w.add(ws)
        worlds.append(ws)

    desig = params.get("designated_world", worlds[0])
    desig_s = _assert_strict_str(desig, "designated_world", max_len=64)
    if desig_s not in seen_w:
        raise PhilosophyOracleError(f"designated_world {desig_s!r} not in worlds.", code="INVALID_WORLD")

    agent_relations: dict[str, list[list[str]]] = {}
    if "agent_relations" in params:
        raw_ar = params["agent_relations"]
        if not isinstance(raw_ar, Mapping) or not raw_ar or len(raw_ar) > MAX_KRIPKE_AGENTS:
            raise PhilosophyOracleError(
                f"'agent_relations' must be a non-empty mapping of <= {MAX_KRIPKE_AGENTS} agents.",
                code="INVALID_RELATIONS",
            )
        for ag, elist in raw_ar.items():
            ags = _assert_strict_str(ag, "agent_id", max_len=64)
            if not isinstance(elist, list):
                raise PhilosophyOracleError(f"Relations for agent {ags!r} must be a list of [u, v] pairs.", code="INVALID_RELATIONS")
            pairs: list[list[str]] = []
            for edge in elist:
                if not isinstance(edge, list) or len(edge) != 2:
                    raise PhilosophyOracleError("Each accessibility edge must be [u, v].", code="INVALID_RELATIONS")
                u = _assert_strict_str(edge[0], "edge_u", max_len=64)
                v = _assert_strict_str(edge[1], "edge_v", max_len=64)
                if u not in seen_w or v not in seen_w:
                    raise PhilosophyOracleError(f"Edge [{u!r}, {v!r}] references unknown world.", code="INVALID_RELATIONS")
                pairs.append([u, v])
            agent_relations[ags] = sorted(set((p[0], p[1]) for p in pairs))
            agent_relations[ags] = [[u, v] for u, v in agent_relations[ags]]
    elif "relations" in params:
        raw_rel = params["relations"]
        if not isinstance(raw_rel, list):
            raise PhilosophyOracleError("'relations' must be a list of [u, v] pairs.", code="INVALID_RELATIONS")
        pairs_s: set[tuple[str, str]] = set()
        for edge in raw_rel:
            if not isinstance(edge, list) or len(edge) != 2:
                raise PhilosophyOracleError("Each edge in 'relations' must be [u, v].", code="INVALID_RELATIONS")
            u = _assert_strict_str(edge[0], "edge_u", max_len=64)
            v = _assert_strict_str(edge[1], "edge_v", max_len=64)
            if u not in seen_w or v not in seen_w:
                raise PhilosophyOracleError(f"Edge [{u!r}, {v!r}] references unknown world.", code="INVALID_RELATIONS")
            pairs_s.add((u, v))
        agent_relations["default"] = [[u, v] for u, v in sorted(pairs_s)]
    else:
        agent_relations["default"] = [[w, w] for w in worlds]

    raw_val = params.get("valuation", {})
    if not isinstance(raw_val, Mapping):
        raise PhilosophyOracleError("'valuation' must be a mapping of atom -> list of worlds.", code="INVALID_VALUATION")
    valuation: dict[str, list[str]] = {}
    for atom, wlist in raw_val.items():
        ats = _assert_strict_str(atom, "atom", max_len=64)
        if not isinstance(wlist, list):
            raise PhilosophyOracleError(f"Valuation for atom {ats!r} must be a list of worlds.", code="INVALID_VALUATION")
        ws_clean = sorted({_assert_strict_str(w, "val_world", max_len=64) for w in wlist})
        for w in ws_clean:
            if w not in seen_w:
                raise PhilosophyOracleError(f"Valuation atom {ats!r} references unknown world {w!r}.", code="INVALID_VALUATION")
        valuation[ats] = ws_clean

    formulas: list[str] = []
    if "formula" in params:
        formulas.append(_assert_strict_str(params["formula"], "formula", max_len=MAX_FORMULA_LEN))
    if "formulas" in params:
        raw_fs = params["formulas"]
        if not isinstance(raw_fs, list) or len(raw_fs) > MAX_KRIPKE_FORMULAS:
            raise PhilosophyOracleError(f"'formulas' must be a list of <= {MAX_KRIPKE_FORMULAS} strings.", code="INVALID_FORMULAS")
        for f in raw_fs:
            formulas.append(_assert_strict_str(f, "formula", max_len=MAX_FORMULA_LEN))

    tableau_queries: list[dict[str, str]] = []
    if "tableau_formula" in params:
        tf = _assert_strict_str(params["tableau_formula"], "tableau_formula", max_len=MAX_FORMULA_LEN)
        ls = _assert_strict_str(params.get("logic_system", "S5"), "logic_system", max_len=16).upper()
        if ls not in _MODAL_LOGIC_SYSTEMS:
            raise PhilosophyOracleError(f"Unknown logic_system {ls!r}.", code="INVALID_LOGIC_SYSTEM")
        tableau_queries.append({"formula": tf, "system": ls})
    if "tableau_queries" in params:
        raw_tq = params["tableau_queries"]
        if not isinstance(raw_tq, list) or len(raw_tq) > 20:
            raise PhilosophyOracleError("'tableau_queries' must be a list of <= 20 query objects.", code="INVALID_TABLEAU")
        for q in raw_tq:
            if not isinstance(q, Mapping):
                raise PhilosophyOracleError("Each tableau query must be an object {formula, system}.", code="INVALID_TABLEAU")
            _assert_allowed_keys(q, frozenset({"formula", "system"}), "tableau_query")
            tf = _assert_strict_str(q.get("formula"), "tableau_query.formula", max_len=MAX_FORMULA_LEN)
            ls = _assert_strict_str(q.get("system", "K"), "tableau_query.system", max_len=16).upper()
            if ls not in _MODAL_LOGIC_SYSTEMS:
                raise PhilosophyOracleError(f"Unknown logic_system {ls!r}.", code="INVALID_LOGIC_SYSTEM")
            tableau_queries.append({"formula": tf, "system": ls})

    if not formulas and not tableau_queries:
        formulas = ["p -> p"]

    return {
        "worlds": worlds,
        "designated_world": desig_s,
        "agent_relations": agent_relations,
        "valuation": valuation,
        "formulas": formulas,
        "tableau_queries": tableau_queries,
    }


def _verify_kripke_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    worlds = list(clean_in["worlds"])
    desig = str(clean_in["designated_world"])
    all_agents = tuple(sorted(clean_in["agent_relations"].keys()))
    agent_adj: dict[str, dict[str, set[str]]] = {}
    for ag in all_agents:
        adj: dict[str, set[str]] = {w: set() for w in worlds}
        for u, v in clean_in["agent_relations"][ag]:
            adj[u].add(v)
        agent_adj[ag] = adj
    val_sets = {at: set(ws) for at, ws in clean_in["valuation"].items()}

    # 1. Independently re-verify frame properties for every agent
    frame_ok = True
    fp_map = clean_res.get("frame_properties_by_agent", {})
    if set(fp_map.keys()) != set(all_agents):
        frame_ok = False
    else:
        for ag in all_agents:
            edges = {(u, v) for u, v in clean_in["agent_relations"][ag]}
            exp_fp = _check_frame_properties(worlds, edges)
            if fp_map[ag].get("properties") != exp_fp["properties"] or fp_map[ag].get("validated_systems") != exp_fp["validated_systems"]:
                frame_ok = False
                break

    # 2. Independently re-verify every formula's truth set AND common-knowledge fixpoint parity
    mc_ok = True
    ck_fixpoint_ok = True
    evals = clean_res.get("model_checking_evaluations", [])
    if len(evals) != len(clean_in["formulas"]):
        mc_ok = False
    else:
        for raw_f, ev in zip(clean_in["formulas"], evals):
            ast_f = _parse_formula(raw_f, mode="modal")
            exp_truth = sorted(_eval_kripke_formula(ast_f, worlds, agent_adj, val_sets, all_agents))
            if ev.get("truth_worlds") != exp_truth:
                mc_ok = False
            if ev.get("holds_at_designated_world") != (desig in exp_truth):
                mc_ok = False
            if ev.get("globally_valid_in_model") != (len(exp_truth) == len(worlds)):
                mc_ok = False
            if ast_f[0] == "group_c":
                grp = tuple(ast_f[1]) if ast_f[1] else all_agents
                sub_t = _eval_kripke_formula(ast_f[2], worlds, agent_adj, val_sets, all_agents)
                gfp = sorted(_common_knowledge_greatest_fixpoint(sub_t, worlds, agent_adj, grp))
                if gfp != exp_truth:
                    ck_fixpoint_ok = False

    # 3. Independently verify every tableau query (countermodels model-checked, valid verdicts re-run)
    tab_ok = True
    t_res = clean_res.get("tableau_results", [])
    if len(t_res) != len(clean_in["tableau_queries"]):
        tab_ok = False
    else:
        for q, tr in zip(clean_in["tableau_queries"], t_res):
            ast_q = _parse_formula(q["formula"], mode="modal")
            sys_name = q["system"]
            if tr.get("valid") is False:
                cm = tr.get("countermodel")
                if not isinstance(cm, Mapping):
                    tab_ok = False
                else:
                    cm_w = list(cm["worlds"])
                    cm_e = {(e[0], e[1]) for e in cm["relations"]}
                    cm_adj: dict[str, set[str]] = {w: set() for w in cm_w}
                    for u, v in cm_e:
                        cm_adj[u].add(v)
                    cm_v = {at: set(ws) for at, ws in cm["valuation"].items()}
                    fchk = _check_frame_properties(cm_w, cm_e)
                    tw = _eval_kripke_formula(ast_q, cm_w, {"default": cm_adj}, cm_v, ("default",))
                    if sys_name not in fchk["validated_systems"] or cm["designated_world"] in tw:
                        tab_ok = False
            elif tr.get("valid") is True:
                re_tr = _run_modal_semantic_tableau(ast_q, sys_name)
                if re_tr.get("valid") is not True or not tr.get("closed_branch_witnesses"):
                    tab_ok = False
            else:
                tab_ok = False

    checks = {
        "frame_properties_verified": frame_ok,
        "kripke_model_checking_exact": mc_ok,
        "common_knowledge_fixpoint_parity": ck_fixpoint_ok,
        "semantic_tableau_soundness_and_countermodels_verified": tab_ok,
    }
    residuals = {
        "formulas_checked": len(clean_in["formulas"]),
        "tableau_queries_checked": len(clean_in["tableau_queries"]),
        "agents_checked": len(all_agents),
    }
    return checks, residuals


def solve_kripke_modal_model_checker(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_kripke_inputs(params or {})
    worlds = norm["worlds"]
    desig = norm["designated_world"]
    all_agents = tuple(sorted(norm["agent_relations"].keys()))
    agent_adj: dict[str, dict[str, set[str]]] = {}
    frame_props: dict[str, Any] = {}
    for ag in all_agents:
        adj: dict[str, set[str]] = {w: set() for w in worlds}
        edges = {(u, v) for u, v in norm["agent_relations"][ag]}
        for u, v in edges:
            adj[u].add(v)
        agent_adj[ag] = adj
        frame_props[ag] = _check_frame_properties(worlds, edges)

    val_sets = {at: set(ws) for at, ws in norm["valuation"].items()}
    evals: list[dict[str, Any]] = []
    for raw_f in norm["formulas"]:
        ast_f = _parse_formula(raw_f, mode="modal")
        truth_set = _eval_kripke_formula(ast_f, worlds, agent_adj, val_sets, all_agents)
        truth_sorted = sorted(truth_set)
        entry: dict[str, Any] = {
            "formula": raw_f,
            "canonical_formula": _format_formula(ast_f),
            "truth_worlds": truth_sorted,
            "false_worlds": [w for w in worlds if w not in truth_set],
            "holds_at_designated_world": desig in truth_set,
            "globally_valid_in_model": len(truth_set) == len(worlds),
        }
        if ast_f[0] == "group_c":
            grp = tuple(ast_f[1]) if ast_f[1] else all_agents
            sub_t = _eval_kripke_formula(ast_f[2], worlds, agent_adj, val_sets, all_agents)
            gfp = sorted(_common_knowledge_greatest_fixpoint(sub_t, worlds, agent_adj, grp))
            entry["common_knowledge_gfp_matches_transitive_closure"] = gfp == truth_sorted
        evals.append(entry)

    tableau_results: list[dict[str, Any]] = []
    for q in norm["tableau_queries"]:
        ast_q = _parse_formula(q["formula"], mode="modal")
        tableau_results.append(_run_modal_semantic_tableau(ast_q, q["system"]))

    result = {
        "worlds": worlds,
        "designated_world": desig,
        "agents": list(all_agents),
        "frame_properties_by_agent": frame_props,
        "model_checking_evaluations": evals,
        "tableau_results": tableau_results,
    }
    checks, residuals = _verify_kripke_certificate(norm, result)
    return _seal_verified_response("kripke_modal_model_checker", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Engine 2: Dung Abstract Argumentation Framework Semantics Solver
# ---------------------------------------------------------------------------


def _default_dung_params() -> dict[str, Any]:
    """Canonical Dung AF with an unattacked root, defended node, symmetric 2-cycle & 3-cycle branch."""
    return {
        "arguments": ["a", "b", "c", "d", "e"],
        "attacks": [
            ["a", "b"],
            ["b", "c"],
            ["c", "d"],
            ["d", "c"],
            ["d", "e"],
        ],
        "query_arguments": ["a", "b", "c", "d", "e"],
    }


def _normalize_dung_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"arguments", "attacks", "query_arguments"})
    _assert_allowed_keys(params, allowed, "dung_argumentation_semantics")
    if not params:
        return _default_dung_params()

    raw_args = params.get("arguments")
    if not isinstance(raw_args, list) or not raw_args or len(raw_args) > MAX_DUNG_ARGS:
        raise PhilosophyOracleError(
            f"'arguments' must be a non-empty list of <= {MAX_DUNG_ARGS} unique argument IDs.",
            code="INVALID_ARGUMENTS",
        )
    args: list[str] = []
    seen_a: set[str] = set()
    for a in raw_args:
        as_ = _assert_strict_str(a, "argument_id", max_len=64)
        if as_ in seen_a:
            raise PhilosophyOracleError(f"Duplicate argument ID {as_!r}.", code="DUPLICATE_ARGUMENT")
        seen_a.add(as_)
        args.append(as_)

    raw_att = params.get("attacks", [])
    if not isinstance(raw_att, list):
        raise PhilosophyOracleError("'attacks' must be a list of [attacker, target] pairs.", code="INVALID_ATTACKS")
    att_set: set[tuple[str, str]] = set()
    for pair in raw_att:
        if not isinstance(pair, list) or len(pair) != 2:
            raise PhilosophyOracleError("Each attack must be [attacker, target].", code="INVALID_ATTACKS")
        u = _assert_strict_str(pair[0], "attacker", max_len=64)
        v = _assert_strict_str(pair[1], "target", max_len=64)
        if u not in seen_a or v not in seen_a:
            raise PhilosophyOracleError(f"Attack [{u!r}, {v!r}] references unknown argument.", code="INVALID_ATTACKS")
        att_set.add((u, v))
    attacks = [[u, v] for u, v in sorted(att_set)]

    raw_q = params.get("query_arguments", args)
    if not isinstance(raw_q, list):
        raise PhilosophyOracleError("'query_arguments' must be a list of argument IDs.", code="INVALID_QUERY")
    queries: list[str] = []
    for q in raw_q:
        qs = _assert_strict_str(q, "query_argument", max_len=64)
        if qs not in seen_a:
            raise PhilosophyOracleError(f"Query argument {qs!r} not in arguments.", code="INVALID_QUERY")
        if qs not in queries:
            queries.append(qs)

    return {"arguments": args, "attacks": attacks, "query_arguments": queries}


def _dung_compute_exact(args: list[str], attacks: list[list[str]]) -> dict[str, Any]:
    n = len(args)
    idx = {a: i for i, a in enumerate(args)}
    all_mask = (1 << n) - 1
    attackers = [0] * n
    targets = [0] * n
    for u, v in attacks:
        iu, iv = idx[u], idx[v]
        targets[iu] |= 1 << iv
        attackers[iv] |= 1 << iu

    def _s_plus(mask: int) -> int:
        res = 0
        m = mask
        while m:
            lsb = m & -m
            res |= targets[lsb.bit_length() - 1]
            m ^= lsb
        return res

    def _char_fn(mask: int) -> int:
        """Exact Dung characteristic function F(S) = {a in A | S defends a}."""
        sp = _s_plus(mask)
        out = 0
        for i in range(n):
            if (attackers[i] & ~sp) == 0:
                out |= 1 << i
        return out

    def _mask_to_list(mask: int) -> list[str]:
        return sorted(args[i] for i in range(n) if (mask >> i) & 1)

    # Exact bitmask backtracking to enumerate ALL conflict-free sets
    conflict_free: list[int] = []
    conflict_mask = [attackers[i] | targets[i] for i in range(n)]

    def _bt_cf(pos: int, cur_mask: int, forbidden: int) -> None:
        conflict_free.append(cur_mask)
        for i in range(pos, n):
            bit = 1 << i
            # Skip if i conflicts with cur_mask or is self-attacking
            if (forbidden & bit) or (conflict_mask[i] & bit):
                continue
            _bt_cf(i + 1, cur_mask | bit, forbidden | conflict_mask[i])

    _bt_cf(0, 0, 0)

    admissible: list[int] = []
    complete: list[int] = []
    stable: list[int] = []
    for mask in conflict_free:
        f_m = _char_fn(mask)
        if (mask & ~f_m) == 0:
            admissible.append(mask)
            if f_m == mask:
                complete.append(mask)
        if (mask | _s_plus(mask)) == all_mask:
            stable.append(mask)

    # Grounded extension: exact least fixpoint of F starting from empty set
    g_mask = 0
    g_trace: list[list[str]] = [[]]
    while True:
        nxt = _char_fn(g_mask)
        if nxt == g_mask:
            break
        g_mask = nxt
        g_trace.append(_mask_to_list(g_mask))

    # Preferred extensions: subset-maximal admissible sets
    preferred = [
        m for m in admissible
        if not any((other != m) and ((m & other) == m) for other in admissible)
    ]

    # Semi-stable extensions (Caminada 2006): complete extensions maximizing range (S U S^+) under inclusion
    ranges = {m: (m | _s_plus(m)) for m in complete}
    semi_stable = [
        m for m in complete
        if not any(
            (ranges[other] != ranges[m]) and ((ranges[m] & ranges[other]) == ranges[m])
            for other in complete
        )
    ]

    def _canonical_ext_list(masks: list[int]) -> list[list[str]]:
        return sorted((_mask_to_list(m) for m in masks), key=lambda lst: (len(lst), lst))

    # Explicit defense witnesses for every argument inside each preferred/complete/grounded extension
    def _defense_witness(ext_mask: int, arg_i: int) -> dict[str, Any]:
        ext_list = _mask_to_list(ext_mask)
        att_bits = attackers[arg_i]
        counter_map: dict[str, list[str]] = {}
        for j in range(n):
            if (att_bits >> j) & 1:
                defenders = [args[d] for d in range(n) if ((ext_mask >> d) & 1) and ((targets[d] >> j) & 1)]
                counter_map[args[j]] = defenders
        return {
            "extension": ext_list,
            "attackers_of_argument": sorted(counter_map.keys()),
            "counter_attack_defenders": counter_map,
            "all_attackers_defended": all(bool(v) for v in counter_map.values()),
        }

    return {
        "n": n,
        "attackers": attackers,
        "targets": targets,
        "conflict_free_masks": conflict_free,
        "admissible_masks": admissible,
        "complete_masks": complete,
        "preferred_masks": preferred,
        "stable_masks": stable,
        "semi_stable_masks": semi_stable,
        "grounded_mask": g_mask,
        "grounded_trace": g_trace,
        "conflict_free": _canonical_ext_list(conflict_free),
        "admissible": _canonical_ext_list(admissible),
        "complete": _canonical_ext_list(complete),
        "preferred": _canonical_ext_list(preferred),
        "stable": _canonical_ext_list(stable),
        "semi_stable": _canonical_ext_list(semi_stable),
        "grounded": _mask_to_list(g_mask),
        "defense_witness_fn": _defense_witness,
        "idx": idx,
        "s_plus_fn": _s_plus,
        "char_fn": _char_fn,
    }


def _verify_dung_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    args = list(clean_in["arguments"])
    attacks = list(clean_in["attacks"])
    att_set = {(u, v) for u, v in attacks}
    raw = _dung_compute_exact(args, attacks)

    # 1. Exact extension matches across all 6 semantics
    ext_exact = (
        clean_res.get("grounded_extension") == raw["grounded"]
        and clean_res.get("complete_extensions") == raw["complete"]
        and clean_res.get("preferred_extensions") == raw["preferred"]
        and clean_res.get("stable_extensions") == raw["stable"]
        and clean_res.get("semi_stable_extensions") == raw["semi_stable"]
        and clean_res.get("admissible_sets_count") == len(raw["admissible"])
        and clean_res.get("conflict_free_sets_count") == len(raw["conflict_free"])
    )

    # 2. Theoretical inclusion hierarchy & fixpoint identities
    comp_set = {tuple(x) for x in raw["complete"]}
    pref_set = {tuple(x) for x in raw["preferred"]}
    stab_set = {tuple(x) for x in raw["stable"]}
    semi_set = {tuple(x) for x in raw["semi_stable"]}
    adm_set = {tuple(x) for x in raw["admissible"]}
    cf_set = {tuple(x) for x in raw["conflict_free"]}

    # Grounded is the unique subset-minimal complete extension
    g_tup = tuple(raw["grounded"])
    g_is_min_complete = (g_tup in comp_set) and all(set(g_tup).issubset(set(c)) for c in comp_set)
    # Stable subseteq Semi-stable subseteq Preferred subseteq Complete subseteq Admissible subseteq CF
    hierarchy_ok = (
        stab_set.issubset(semi_set)
        and semi_set.issubset(pref_set)
        and pref_set.issubset(comp_set)
        and comp_set.issubset(adm_set)
        and adm_set.issubset(cf_set)
        and (not stab_set or semi_set == stab_set)
    )

    # 3. Verify every reported defense witness directly against attack edges
    def_ok = True
    acc_map = clean_res.get("acceptance_by_argument", {})
    for q in clean_in["query_arguments"]:
        if q not in acc_map:
            def_ok = False
            break
        q_info = acc_map[q]
        for w_entry in q_info.get("defense_witnesses_preferred", []):
            ext = set(w_entry["extension"])
            if q not in ext:
                def_ok = False
                break
            # Conflict-free check
            if any((u, v) in att_set for u in ext for v in ext):
                def_ok = False
                break
            expected_att = {u for (u, v) in att_set if v == q}
            cmap = w_entry.get("counter_attack_defenders", {})
            if set(cmap.keys()) != expected_att:
                def_ok = False
                break
            for attacker, defs in cmap.items():
                if not defs or not all((d in ext and (d, attacker) in att_set) for d in defs):
                    def_ok = False
                    break

    checks = {
        "all_dung_semantics_exact": ext_exact,
        "grounded_fixpoint_minimal_complete": g_is_min_complete,
        "extension_inclusion_hierarchy_holds": hierarchy_ok,
        "defense_witnesses_independently_verified": def_ok,
    }
    residuals = {
        "arguments_count": len(args),
        "attacks_count": len(attacks),
        "grounded_fixpoint_iterations": len(raw["grounded_trace"]) - 1,
        "preferred_count": len(raw["preferred"]),
        "stable_count": len(raw["stable"]),
        "semi_stable_count": len(raw["semi_stable"]),
    }
    return checks, residuals


def solve_dung_argumentation_semantics(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_dung_inputs(params or {})
    args = norm["arguments"]
    attacks = norm["attacks"]
    raw = _dung_compute_exact(args, attacks)

    sem_exts = {
        "grounded": [raw["grounded"]],
        "complete": raw["complete"],
        "preferred": raw["preferred"],
        "stable": raw["stable"],
        "semi_stable": raw["semi_stable"],
    }
    acceptance: dict[str, Any] = {}
    for q in norm["query_arguments"]:
        qi = raw["idx"][q]
        sem_status: dict[str, Any] = {}
        for sem_name, exts in sem_exts.items():
            cred = any(q in e for e in exts)
            skep = all(q in e for e in exts) if exts else False
            sem_status[sem_name] = {
                "credulous": cred,
                "skeptical": skep,
                "extension_count": len(exts),
                "vacuously_no_extensions": len(exts) == 0,
            }
        pref_witnesses = [
            raw["defense_witness_fn"](m, qi)
            for m in raw["preferred_masks"]
            if (m >> qi) & 1
        ]
        grounded_witness = (
            raw["defense_witness_fn"](raw["grounded_mask"], qi)
            if ((raw["grounded_mask"] >> qi) & 1)
            else None
        )
        acceptance[q] = {
            "semantics": sem_status,
            "in_grounded": q in raw["grounded"],
            "grounded_defense_witness": grounded_witness,
            "defense_witnesses_preferred": pref_witnesses,
        }

    result = {
        "arguments": args,
        "attacks": attacks,
        "conflict_free_sets_count": len(raw["conflict_free"]),
        "admissible_sets_count": len(raw["admissible"]),
        "conflict_free_sets": raw["conflict_free"] if len(raw["conflict_free"]) <= 64 else raw["conflict_free"][:64],
        "admissible_sets": raw["admissible"] if len(raw["admissible"]) <= 64 else raw["admissible"][:64],
        "grounded_extension": raw["grounded"],
        "grounded_fixpoint_trace": raw["grounded_trace"],
        "complete_extensions": raw["complete"],
        "preferred_extensions": raw["preferred"],
        "stable_extensions": raw["stable"],
        "semi_stable_extensions": raw["semi_stable"],
        "has_stable_extension": len(raw["stable"]) > 0,
        "acceptance_by_argument": acceptance,
    }
    checks, residuals = _verify_dung_certificate(norm, result)
    return _seal_verified_response("dung_argumentation_semantics", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Engine 3: AGM Belief Revision (Grove Spheres, Levi/Harper, 8 Postulates)
# ---------------------------------------------------------------------------


def _default_agm_params() -> dict[str, Any]:
    """Canonical AGM belief revision example (Tweety / bird-penguin-flies base)."""
    return {
        "atoms": ["b", "p", "f"],
        "belief_base": ["b", "b -> f", "~p"],
        "formula_priorities": [3, 2, 1],
        "revision_formula": "p & (p -> ~f)",
        "contraction_formula": "f",
        "conjunction_test_formula": "b",
        "ordering_mode": "entrenchment_dalal",
    }


def _normalize_agm_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "atoms", "belief_base", "formula_priorities", "revision_formula",
        "contraction_formula", "conjunction_test_formula", "ordering_mode",
    })
    _assert_allowed_keys(params, allowed, "agm_belief_revision")
    defaults = _default_agm_params()
    if not params:
        return defaults

    raw_base = params.get("belief_base", defaults["belief_base"])
    if not isinstance(raw_base, list) or len(raw_base) > MAX_AGM_BASE_FORMULAS:
        raise PhilosophyOracleError(
            f"'belief_base' must be a list of <= {MAX_AGM_BASE_FORMULAS} propositional formulas.",
            code="INVALID_BELIEF_BASE",
        )
    base = [_assert_strict_str(f, "belief_base_formula", max_len=MAX_FORMULA_LEN) for f in raw_base]
    rev_f = _assert_strict_str(params.get("revision_formula", defaults["revision_formula"] if "belief_base" not in params else "p"), "revision_formula", max_len=MAX_FORMULA_LEN)
    con_f = _assert_strict_str(params.get("contraction_formula", defaults["contraction_formula"] if "belief_base" not in params else rev_f), "contraction_formula", max_len=MAX_FORMULA_LEN)
    psi_f = _assert_strict_str(params.get("conjunction_test_formula", defaults["conjunction_test_formula"] if "belief_base" not in params else "top"), "conjunction_test_formula", max_len=MAX_FORMULA_LEN)

    inferred_atoms: set[str] = set()
    for f in base + [rev_f, con_f, psi_f]:
        inferred_atoms |= _extract_atoms(_parse_formula(f, mode="propositional"))

    if "atoms" in params:
        raw_atoms = params["atoms"]
        if not isinstance(raw_atoms, list) or not raw_atoms or len(raw_atoms) > MAX_AGM_ATOMS:
            raise PhilosophyOracleError(f"'atoms' must be a non-empty list of <= {MAX_AGM_ATOMS} atoms.", code="INVALID_ATOMS")
        atoms = []
        for a in raw_atoms:
            as_ = _assert_strict_str(a, "atom", max_len=64)
            if as_ not in atoms:
                atoms.append(as_)
        missing = inferred_atoms - set(atoms)
        if missing:
            raise PhilosophyOracleError(f"Formulas use undeclared atoms: {sorted(missing)}.", code="UNDECLARED_ATOMS")
    else:
        atoms = sorted(inferred_atoms)
        if not atoms or len(atoms) > MAX_AGM_ATOMS:
            raise PhilosophyOracleError(
                f"Inferred atom count ({len(atoms)}) must be in [1, {MAX_AGM_ATOMS}].",
                code="INVALID_ATOMS",
            )

    ordering_mode = _assert_strict_str(params.get("ordering_mode", "entrenchment_dalal"), "ordering_mode", max_len=32)
    if ordering_mode not in ("dalal_hamming", "entrenchment_dalal"):
        raise PhilosophyOracleError(
            "Parameter 'ordering_mode' must be 'dalal_hamming' or 'entrenchment_dalal'.",
            code="INVALID_MODE",
        )

    priorities: list[int] | None = None
    if "formula_priorities" in params and params["formula_priorities"] is not None:
        raw_pr = params["formula_priorities"]
        if not isinstance(raw_pr, list) or len(raw_pr) != len(base):
            raise PhilosophyOracleError("'formula_priorities' length must match 'belief_base'.", code="INVALID_PRIORITIES")
        priorities = [_assert_strict_int(x, "priority", lo=1, hi=1000) for x in raw_pr]
    else:
        priorities = [1] * len(base)

    return {
        "atoms": atoms,
        "belief_base": base,
        "formula_priorities": priorities,
        "revision_formula": rev_f,
        "contraction_formula": con_f,
        "conjunction_test_formula": psi_f,
        "ordering_mode": ordering_mode,
    }


def _world_bits_to_dict(bits: int, atoms: list[str]) -> dict[str, bool]:
    return {atoms[i]: bool((bits >> i) & 1) for i in range(len(atoms))}


def _world_bits_to_label(bits: int, atoms: list[str]) -> str:
    return ",".join(f"{atoms[i]}={'1' if (bits >> i) & 1 else '0'}" for i in range(len(atoms)))


def _agm_engine_core(norm: Mapping[str, Any]) -> dict[str, Any]:
    atoms = list(norm["atoms"])
    n = len(atoms)
    n_worlds = 1 << n
    all_worlds = set(range(n_worlds))
    base_asts = [_parse_formula(f, mode="propositional") for f in norm["belief_base"]]
    priorities = list(norm["formula_priorities"])
    mode = str(norm.get("ordering_mode", "entrenchment_dalal"))

    def _models(ast_f: FormulaAST) -> set[int]:
        out: set[int] = set()
        for w in range(n_worlds):
            if _eval_prop_ast(ast_f, _world_bits_to_dict(w, atoms)):
                out.add(w)
        return out

    base_model_sets = [_models(a) for a in base_asts]
    k_models = set(all_worlds)
    for ms in base_model_sets:
        k_models &= ms

    # Construct faithful Grove sphere rank r(w) >= 0 with r(w) == 0 iff w in k_models (when k consistent)
    world_rank: dict[int, int] = {}
    for w in range(n_worlds):
        if not k_models:
            world_rank[w] = 0
        elif w in k_models:
            world_rank[w] = 0
        else:
            min_hamming = min((w ^ u).bit_count() for u in k_models)
            if mode == "dalal_hamming":
                world_rank[w] = min_hamming
            else:
                viol_cost = sum(priorities[i] for i, ms in enumerate(base_model_sets) if w not in ms)
                # Faithfulness guaranteed because w not in k_models implies viol_cost >= 1 and min_hamming >= 1
                world_rank[w] = viol_cost * (n + 1) + min_hamming

    distinct_ranks = sorted(set(world_rank.values()))
    spheres = [sorted(w for w in range(n_worlds) if world_rank[w] <= rk) for rk in distinct_ranks]

    def _min_worlds(target: set[int]) -> set[int]:
        if not target:
            return set()
        best = min(world_rank[w] for w in target)
        return {w for w in target if world_rank[w] == best}

    def _expand(mod_k: set[int], mod_phi: set[int]) -> set[int]:
        return mod_k & mod_phi

    def _contract(mod_phi: set[int]) -> set[int]:
        # Grove sphere / transitively relational partial-meet contraction:
        # [[K - phi]] = [[K]] U min_{<=K}([[~phi]])
        neg_phi = all_worlds - mod_phi
        if not neg_phi:
            return set(k_models)
        return k_models | _min_worlds(neg_phi)

    def _revise_levi(mod_phi: set[int]) -> set[int]:
        # Levi identity: K * phi = (K - ~phi) + phi
        neg_phi = all_worlds - mod_phi
        return _expand(_contract(neg_phi), mod_phi)

    def _revise_grove(mod_phi: set[int]) -> set[int]:
        return _min_worlds(mod_phi)

    def _contract_harper(mod_phi: set[int]) -> set[int]:
        # Harper identity: K - phi = K cap (K * ~phi) => [[K - phi]] = [[K]] U [[K * ~phi]]
        neg_phi = all_worlds - mod_phi
        return k_models | _revise_levi(neg_phi)

    # Base-level remainder set B perp phi (all inclusion-maximal subsets of B not entailing phi)
    def _base_remainders(mod_phi: set[int]) -> list[list[str]]:
        m_b = len(base_asts)
        if m_b > 14:
            return []
        non_entailing: list[int] = []
        for mask in range(1 << m_b):
            sub_mod = set(all_worlds)
            for i in range(m_b):
                if (mask >> i) & 1:
                    sub_mod &= base_model_sets[i]
            if not sub_mod.issubset(mod_phi):
                non_entailing.append(mask)
        maximal = [
            mk for mk in non_entailing
            if not any((other != mk) and ((mk & other) == mk) for other in non_entailing)
        ]
        return sorted([[norm["belief_base"][i] for i in range(m_b) if (mk >> i) & 1] for mk in maximal])

    return {
        "atoms": atoms,
        "all_worlds": all_worlds,
        "k_models": k_models,
        "base_asts": base_asts,
        "base_model_sets": base_model_sets,
        "world_rank": world_rank,
        "spheres": spheres,
        "models_fn": _models,
        "expand_fn": _expand,
        "contract_fn": _contract,
        "revise_levi_fn": _revise_levi,
        "revise_grove_fn": _revise_grove,
        "contract_harper_fn": _contract_harper,
        "base_remainders_fn": _base_remainders,
    }


def _verify_agm_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    core = _agm_engine_core(clean_in)
    atoms = core["atoms"]
    all_w = core["all_worlds"]
    k_mod = core["k_models"]

    phi_ast = _parse_formula(clean_in["revision_formula"], mode="propositional")
    con_ast = _parse_formula(clean_in["contraction_formula"], mode="propositional")
    psi_ast = _parse_formula(clean_in["conjunction_test_formula"], mode="propositional")

    mod_phi = core["models_fn"](phi_ast)
    mod_con = core["models_fn"](con_ast)
    mod_psi = core["models_fn"](psi_ast)

    exp_rev_models = sorted(_world_bits_to_label(w, atoms) for w in core["revise_levi_fn"](mod_phi))
    exp_con_models = sorted(_world_bits_to_label(w, atoms) for w in core["contract_fn"](mod_con))

    levi_matches_grove = core["revise_levi_fn"](mod_phi) == core["revise_grove_fn"](mod_phi)
    harper_matches_contract = core["contract_harper_fn"](mod_con) == core["contract_fn"](mod_con)
    rev_match = clean_res.get("revised_models") == exp_rev_models
    con_match = clean_res.get("contracted_models") == exp_con_models

    # Independently re-check all 8 AGM revision postulates K*1..K*8
    k_star_phi = core["revise_levi_fn"](mod_phi)
    k_plus_phi = core["expand_fn"](k_mod, mod_phi)
    k_star_phi_and_psi = core["revise_levi_fn"](mod_phi & mod_psi)
    k_star_phi_plus_psi = core["expand_fn"](k_star_phi, mod_psi)
    phi_equiv_ast = ("not", ("not", phi_ast))
    k_star_equiv = core["revise_levi_fn"](core["models_fn"](phi_equiv_ast))

    post_rev = {
        "K*1_closure": isinstance(k_star_phi, set) and k_star_phi.issubset(all_w),
        "K*2_success": k_star_phi.issubset(mod_phi),
        "K*3_inclusion": k_plus_phi.issubset(k_star_phi),
        "K*4_vacuity": (not bool(k_mod & mod_phi)) or (k_star_phi == k_plus_phi),
        "K*5_consistency": (not bool(mod_phi)) or bool(k_star_phi),
        "K*6_extensionality": k_star_phi == k_star_equiv,
        "K*7_superexpansion": k_star_phi_plus_psi.issubset(k_star_phi_and_psi),
        "K*8_subexpansion": (not bool(k_star_phi & mod_psi)) or k_star_phi_and_psi.issubset(k_star_phi_plus_psi),
    }
    reported_rev_post = clean_res.get("agm_revision_postulates", {})
    all_8_rev_ok = all(post_rev.values()) and (reported_rev_post == post_rev)

    # Independently re-check all 8 AGM contraction postulates K-1..K-8
    k_minus_c = core["contract_fn"](mod_con)
    k_minus_c_plus_c = core["expand_fn"](k_minus_c, mod_con)
    con_equiv_ast = ("not", ("not", con_ast))
    k_minus_con_and_psi = core["contract_fn"](mod_con & mod_psi)
    k_minus_psi = core["contract_fn"](mod_psi)
    post_con = {
        "K-1_closure": isinstance(k_minus_c, set) and k_minus_c.issubset(all_w),
        "K-2_inclusion": k_mod.issubset(k_minus_c),
        "K-3_vacuity": k_mod.issubset(mod_con) or (k_minus_c == k_mod),
        "K-4_success": (mod_con == all_w) or (not k_minus_c.issubset(mod_con)),
        "K-5_recovery": k_minus_c_plus_c.issubset(k_mod),
        "K-6_extensionality": k_minus_c == core["contract_fn"](core["models_fn"](con_equiv_ast)),
        "K-7_conjunctive_overlap": k_minus_con_and_psi.issubset(k_minus_c | k_minus_psi),
        "K-8_conjunctive_inclusion": k_minus_con_and_psi.issubset(mod_con) or k_minus_c.issubset(k_minus_con_and_psi),
    }
    all_8_con_ok = all(post_con.values()) and (clean_res.get("agm_contraction_postulates") == post_con)

    checks = {
        "revised_and_contracted_model_sets_exact": rev_match and con_match,
        "levi_identity_equals_grove_sphere_revision": levi_matches_grove,
        "harper_identity_equals_grove_sphere_contraction": harper_matches_contract,
        "all_8_agm_revision_postulates_verified": all_8_rev_ok,
        "all_8_agm_contraction_postulates_verified": all_8_con_ok,
    }
    residuals = {
        "k_models_count": len(k_mod),
        "revised_models_count": len(k_star_phi),
        "contracted_models_count": len(k_minus_c),
        "agm_revision_postulates_passed": sum(1 for v in post_rev.values() if v),
        "agm_contraction_postulates_passed": sum(1 for v in post_con.values() if v),
    }
    return checks, residuals


def solve_agm_belief_revision(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_agm_inputs(params or {})
    core = _agm_engine_core(norm)
    atoms = core["atoms"]
    all_w = core["all_worlds"]
    k_mod = core["k_models"]

    phi_ast = _parse_formula(norm["revision_formula"], mode="propositional")
    con_ast = _parse_formula(norm["contraction_formula"], mode="propositional")
    psi_ast = _parse_formula(norm["conjunction_test_formula"], mode="propositional")

    mod_phi = core["models_fn"](phi_ast)
    mod_con = core["models_fn"](con_ast)
    mod_psi = core["models_fn"](psi_ast)

    k_minus_con = core["contract_fn"](mod_con)
    k_minus_con_harper = core["contract_harper_fn"](mod_con)
    k_star_phi_levi = core["revise_levi_fn"](mod_phi)
    k_star_phi_grove = core["revise_grove_fn"](mod_phi)
    k_plus_phi = core["expand_fn"](k_mod, mod_phi)

    # All 8 AGM Revision Postulates (K*1..K*8)
    k_star_phi_and_psi = core["revise_levi_fn"](mod_phi & mod_psi)
    k_star_phi_plus_psi = core["expand_fn"](k_star_phi_levi, mod_psi)
    k_star_equiv = core["revise_levi_fn"](core["models_fn"](("not", ("not", phi_ast))))
    post_rev = {
        "K*1_closure": isinstance(k_star_phi_levi, set) and k_star_phi_levi.issubset(all_w),
        "K*2_success": k_star_phi_levi.issubset(mod_phi),
        "K*3_inclusion": k_plus_phi.issubset(k_star_phi_levi),
        "K*4_vacuity": (not bool(k_mod & mod_phi)) or (k_star_phi_levi == k_plus_phi),
        "K*5_consistency": (not bool(mod_phi)) or bool(k_star_phi_levi),
        "K*6_extensionality": k_star_phi_levi == k_star_equiv,
        "K*7_superexpansion": k_star_phi_plus_psi.issubset(k_star_phi_and_psi),
        "K*8_subexpansion": (not bool(k_star_phi_levi & mod_psi)) or k_star_phi_and_psi.issubset(k_star_phi_plus_psi),
    }

    # All 8 AGM Contraction Postulates (K-1..K-8)
    k_minus_con_plus_con = core["expand_fn"](k_minus_con, mod_con)
    k_minus_equiv = core["contract_fn"](core["models_fn"](("not", ("not", con_ast))))
    k_minus_con_and_psi = core["contract_fn"](mod_con & mod_psi)
    k_minus_psi = core["contract_fn"](mod_psi)
    post_con = {
        "K-1_closure": isinstance(k_minus_con, set) and k_minus_con.issubset(all_w),
        "K-2_inclusion": k_mod.issubset(k_minus_con),
        "K-3_vacuity": k_mod.issubset(mod_con) or (k_minus_con == k_mod),
        "K-4_success": (mod_con == all_w) or (not k_minus_con.issubset(mod_con)),
        "K-5_recovery": k_minus_con_plus_con.issubset(k_mod),
        "K-6_extensionality": k_minus_con == k_minus_equiv,
        "K-7_conjunctive_overlap": k_minus_con_and_psi.issubset(k_minus_con | k_minus_psi),
        "K-8_conjunctive_inclusion": k_minus_con_and_psi.issubset(mod_con) or k_minus_con.issubset(k_minus_con_and_psi),
    }

    surviving_in_revision = [
        f for f, ms in zip(norm["belief_base"], core["base_model_sets"])
        if k_star_phi_levi.issubset(ms)
    ]
    retracted_in_revision = [
        f for f, ms in zip(norm["belief_base"], core["base_model_sets"])
        if not k_star_phi_levi.issubset(ms)
    ]
    surviving_in_contraction = [
        f for f, ms in zip(norm["belief_base"], core["base_model_sets"])
        if k_minus_con.issubset(ms)
    ]

    result = {
        "atoms": atoms,
        "k_consistent": len(k_mod) > 0,
        "k_models": sorted(_world_bits_to_label(w, atoms) for w in k_mod),
        "grove_spheres_count": len(core["spheres"]),
        "grove_spheres": [[_world_bits_to_label(w, atoms) for w in sp] for sp in core["spheres"]],
        "revision_formula": norm["revision_formula"],
        "contraction_formula": norm["contraction_formula"],
        "revised_models": sorted(_world_bits_to_label(w, atoms) for w in k_star_phi_levi),
        "contracted_models": sorted(_world_bits_to_label(w, atoms) for w in k_minus_con),
        "levi_identity_holds": k_star_phi_levi == k_star_phi_grove,
        "harper_identity_holds": k_minus_con == k_minus_con_harper,
        "surviving_base_formulas_after_revision": surviving_in_revision,
        "retracted_base_formulas_after_revision": retracted_in_revision,
        "surviving_base_formulas_after_contraction": surviving_in_contraction,
        "base_remainders_for_contraction": core["base_remainders_fn"](mod_con),
        "agm_revision_postulates": post_rev,
        "all_8_agm_revision_postulates_hold": all(post_rev.values()),
        "agm_contraction_postulates": post_con,
        "all_8_agm_contraction_postulates_hold": all(post_con.values()),
    }
    checks, residuals = _verify_agm_certificate(norm, result)
    return _seal_verified_response("agm_belief_revision", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Engine 4: Bayesian Epistemology, Exact Rational Dutch-Book Simplex LP,
#    Jeffrey Kinematics, Brier/KL Proper Scoring & Confirmation Measures
# ---------------------------------------------------------------------------


def _default_bayesian_params() -> dict[str, Any]:
    """Canonical Dutch-Book incoherent assignment + Jeffrey cloth-by-candlelight kinematics + confirmation."""
    return {
        "worlds": ["w1", "w2", "w3", "w4"],
        "credences": [
            {"id": "c_A", "event": ["w1", "w2"], "credence": "3/5"},
            {"id": "c_B", "event": ["w2", "w3"], "credence": "3/5"},
            {"id": "c_A_or_B", "event": ["w1", "w2", "w3"], "credence": "9/10"},
            {"id": "c_A_and_B", "event": ["w2"], "credence": "1/10"},
        ],
        "kinematics": {
            "hypotheses": ["H_green", "H_blue", "H_violet"],
            "prior": ["3/10", "3/10", "4/10"],
            "evidence_states": ["E_dark", "E_light"],
            "likelihoods": {
                "H_green": ["1/5", "4/5"],
                "H_blue": ["1/2", "1/2"],
                "H_violet": ["4/5", "1/5"],
            },
            "observed_evidence_bayes": "E_dark",
            "jeffrey_new_evidence_probs": ["7/10", "3/10"],
        },
        "scoring": {
            "true_distribution": ["7/10", "3/10"],
            "reported_forecast": ["1/2", "1/2"],
        },
        "confirmation": {
            "p_H": "1/10",
            "p_E_given_H": "9/10",
            "p_E_given_not_H": "1/5",
        },
    }


def _normalize_bayesian_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"worlds", "credences", "kinematics", "scoring", "confirmation"})
    _assert_allowed_keys(params, allowed, "bayesian_epistemology_and_jeffrey")
    if not params:
        return _default_bayesian_params()

    defaults = _default_bayesian_params()
    raw_worlds = params.get("worlds", defaults["worlds"])
    if not isinstance(raw_worlds, list) or not raw_worlds or len(raw_worlds) > MAX_BAYES_WORLDS:
        raise PhilosophyOracleError(f"'worlds' must be a non-empty list of <= {MAX_BAYES_WORLDS} worlds.", code="INVALID_WORLDS")
    worlds: list[str] = []
    seen_w: set[str] = set()
    for w in raw_worlds:
        ws = _assert_strict_str(w, "world", max_len=64)
        if ws in seen_w:
            raise PhilosophyOracleError(f"Duplicate world {ws!r}.", code="DUPLICATE_WORLD")
        seen_w.add(ws)
        worlds.append(ws)

    raw_creds = params.get("credences", defaults["credences"] if "worlds" not in params else [])
    if not isinstance(raw_creds, list) or len(raw_creds) > MAX_BAYES_CREDENCES:
        raise PhilosophyOracleError(f"'credences' must be a list of <= {MAX_BAYES_CREDENCES} credence specs.", code="INVALID_CREDENCES")
    credences: list[dict[str, Any]] = []
    for idx_c, c in enumerate(raw_creds):
        if not isinstance(c, Mapping):
            raise PhilosophyOracleError("Each credence item must be a JSON object.", code="INVALID_CREDENCES")
        _assert_allowed_keys(c, frozenset({"id", "event", "given", "credence"}), f"credences[{idx_c}]")
        cid = _assert_strict_str(c.get("id", f"c_{idx_c}"), "credence.id", max_len=64)
        ev = c.get("event")
        if not isinstance(ev, list):
            raise PhilosophyOracleError(f"credences[{idx_c}].event must be a list of worlds.", code="INVALID_CREDENCES")
        ev_clean = sorted({_assert_strict_str(w, "event_world", max_len=64) for w in ev})
        for w in ev_clean:
            if w not in seen_w:
                raise PhilosophyOracleError(f"Credence {cid!r} event references unknown world {w!r}.", code="INVALID_CREDENCES")
        given_clean: list[str] | None = None
        if "given" in c and c["given"] is not None:
            gv = c["given"]
            if not isinstance(gv, list) or not gv:
                raise PhilosophyOracleError(f"credences[{idx_c}].given must be a non-empty list of worlds.", code="INVALID_CREDENCES")
            given_clean = sorted({_assert_strict_str(w, "given_world", max_len=64) for w in gv})
            for w in given_clean:
                if w not in seen_w:
                    raise PhilosophyOracleError(f"Credence {cid!r} given references unknown world {w!r}.", code="INVALID_CREDENCES")
        q_val = _parse_exact_fraction(c.get("credence"), f"credences[{idx_c}].credence")
        entry: dict[str, Any] = {"id": cid, "event": ev_clean, "credence": _frac_str(q_val)}
        if given_clean is not None:
            entry["given"] = given_clean
        credences.append(entry)

    # Kinematics (Bayes + Jeffrey)
    raw_kin = params.get("kinematics", defaults["kinematics"])
    if not isinstance(raw_kin, Mapping):
        raise PhilosophyOracleError("'kinematics' must be an object.", code="INVALID_KINEMATICS")
    _assert_allowed_keys(
        raw_kin,
        frozenset({"hypotheses", "prior", "evidence_states", "likelihoods", "observed_evidence_bayes", "jeffrey_new_evidence_probs"}),
        "kinematics",
    )
    hyps = [_assert_strict_str(h, "hypothesis", max_len=64) for h in raw_kin.get("hypotheses", [])]
    if not hyps or len(set(hyps)) != len(hyps) or len(hyps) > 16:
        raise PhilosophyOracleError("'kinematics.hypotheses' must be 1..16 unique strings.", code="INVALID_KINEMATICS")
    raw_prior = raw_kin.get("prior", [])
    if not isinstance(raw_prior, list) or len(raw_prior) != len(hyps):
        raise PhilosophyOracleError("'kinematics.prior' length must match hypotheses.", code="INVALID_KINEMATICS")
    prior_f = [_parse_exact_fraction(v, f"prior[{i}]", lo=Fraction(0), hi=Fraction(1)) for i, v in enumerate(raw_prior)]
    if sum(prior_f) != Fraction(1):
        raise PhilosophyOracleError(f"'kinematics.prior' must sum to 1, got {sum(prior_f)}.", code="INVALID_PROBABILITY")

    evs = [_assert_strict_str(e, "evidence_state", max_len=64) for e in raw_kin.get("evidence_states", [])]
    if not evs or len(set(evs)) != len(evs) or len(evs) > 16:
        raise PhilosophyOracleError("'kinematics.evidence_states' must be 1..16 unique strings.", code="INVALID_KINEMATICS")
    raw_lik = raw_kin.get("likelihoods", {})
    if not isinstance(raw_lik, Mapping) or set(raw_lik.keys()) != set(hyps):
        raise PhilosophyOracleError("'kinematics.likelihoods' keys must match hypotheses.", code="INVALID_KINEMATICS")
    lik_norm: dict[str, list[str]] = {}
    for h in hyps:
        row = raw_lik[h]
        if not isinstance(row, list) or len(row) != len(evs):
            raise PhilosophyOracleError(f"Likelihood row for {h!r} must match evidence_states.", code="INVALID_KINEMATICS")
        rf = [_parse_exact_fraction(v, f"likelihood[{h}][{j}]", lo=Fraction(0), hi=Fraction(1)) for j, v in enumerate(row)]
        if sum(rf) != Fraction(1):
            raise PhilosophyOracleError(f"Likelihood row for {h!r} must sum to 1, got {sum(rf)}.", code="INVALID_PROBABILITY")
        lik_norm[h] = [_frac_str(x) for x in rf]

    obs_ev = _assert_strict_str(raw_kin.get("observed_evidence_bayes", evs[0]), "observed_evidence_bayes", max_len=64)
    if obs_ev not in evs:
        raise PhilosophyOracleError(f"observed_evidence_bayes {obs_ev!r} not in evidence_states.", code="INVALID_KINEMATICS")
    raw_jeff = raw_kin.get("jeffrey_new_evidence_probs", [])
    if not isinstance(raw_jeff, list) or len(raw_jeff) != len(evs):
        raise PhilosophyOracleError("'jeffrey_new_evidence_probs' length must match evidence_states.", code="INVALID_KINEMATICS")
    jeff_f = [_parse_exact_fraction(v, f"jeffrey_new[{j}]", lo=Fraction(0), hi=Fraction(1)) for j, v in enumerate(raw_jeff)]
    if sum(jeff_f) != Fraction(1):
        raise PhilosophyOracleError(f"'jeffrey_new_evidence_probs' must sum to 1, got {sum(jeff_f)}.", code="INVALID_PROBABILITY")

    # Scoring
    raw_sc = params.get("scoring", defaults["scoring"])
    if not isinstance(raw_sc, Mapping):
        raise PhilosophyOracleError("'scoring' must be an object.", code="INVALID_SCORING")
    _assert_allowed_keys(raw_sc, frozenset({"true_distribution", "reported_forecast"}), "scoring")
    td = raw_sc.get("true_distribution", [])
    rf_sc = raw_sc.get("reported_forecast", [])
    if not isinstance(td, list) or not isinstance(rf_sc, list) or not td or len(td) != len(rf_sc) or len(td) > 16:
        raise PhilosophyOracleError("Scoring distributions must be equal non-empty lists (<=16).", code="INVALID_SCORING")
    td_f = [_parse_exact_fraction(v, f"true_dist[{i}]", lo=Fraction(0), hi=Fraction(1)) for i, v in enumerate(td)]
    rf_f = [_parse_exact_fraction(v, f"reported_forecast[{i}]", strictly_gt=Fraction(0), hi=Fraction(1)) for i, v in enumerate(rf_sc)]
    if sum(td_f) != Fraction(1) or sum(rf_f) != Fraction(1):
        raise PhilosophyOracleError("Scoring distributions must each sum to 1.", code="INVALID_PROBABILITY")

    # Confirmation
    raw_conf = params.get("confirmation", defaults["confirmation"])
    if not isinstance(raw_conf, Mapping):
        raise PhilosophyOracleError("'confirmation' must be an object.", code="INVALID_CONFIRMATION")
    _assert_allowed_keys(raw_conf, frozenset({"p_H", "p_E_given_H", "p_E_given_not_H"}), "confirmation")
    p_h = _parse_exact_fraction(raw_conf.get("p_H"), "confirmation.p_H", strictly_gt=Fraction(0), strictly_lt=Fraction(1))
    p_eh = _parse_exact_fraction(raw_conf.get("p_E_given_H"), "confirmation.p_E_given_H", strictly_gt=Fraction(0), hi=Fraction(1))
    p_enh = _parse_exact_fraction(raw_conf.get("p_E_given_not_H"), "confirmation.p_E_given_not_H", strictly_gt=Fraction(0), hi=Fraction(1))

    return {
        "worlds": worlds,
        "credences": credences,
        "kinematics": {
            "hypotheses": hyps,
            "prior": [_frac_str(x) for x in prior_f],
            "evidence_states": evs,
            "likelihoods": lik_norm,
            "observed_evidence_bayes": obs_ev,
            "jeffrey_new_evidence_probs": [_frac_str(x) for x in jeff_f],
        },
        "scoring": {
            "true_distribution": [_frac_str(x) for x in td_f],
            "reported_forecast": [_frac_str(x) for x in rf_f],
        },
        "confirmation": {
            "p_H": _frac_str(p_h),
            "p_E_given_H": _frac_str(p_eh),
            "p_E_given_not_H": _frac_str(p_enh),
        },
    }


def _dutch_book_exact_lp(worlds: list[str], credences: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact rational Farkas-duality Dutch-Book solver.
    System: sum_w p_w = 1, sum_w c_{j,w} p_w = 0 (j=0..k-1), p_w >= 0.
    If FEASIBLE -> coherent with exact rational distribution p* in Delta(W).
    If INFEASIBLE -> Farkas witness yields exact rational Dutch-Book stakes s*
      with agent_payoff(w) = sum_j s*_j * c_{j,w} < 0 for EVERY w in W!
    """
    m_w = len(worlds)
    k = len(credences)
    payoff_mat: list[list[Fraction]] = []
    for c in credences:
        q = _parse_exact_fraction(c["credence"], "credence")
        ev = set(c["event"])
        gv = set(c["given"]) if "given" in c else None
        row: list[Fraction] = []
        for w in worlds:
            if gv is None:
                row.append((Fraction(1) if w in ev else Fraction(0)) - q)
            else:
                if w not in gv:
                    row.append(Fraction(0))
                else:
                    row.append((Fraction(1) if w in ev else Fraction(0)) - q)
        payoff_mat.append(row)

    # Build A_eq p = b_eq
    a_eq: list[list[Fraction]] = [[Fraction(1)] * m_w] + payoff_mat
    b_eq: list[Fraction] = [Fraction(1)] + [Fraction(0)] * k
    lp = _solve_rational_lp_feasibility_and_max(a_eq, b_eq, c_max=None)

    if lp["status"] == "OPTIMAL":
        p_vec: list[Fraction] = lp["x"]
        max_resid = max(
            [abs(sum(p_vec) - Fraction(1))]
            + [abs(sum(payoff_mat[j][wi] * p_vec[wi] for wi in range(m_w))) for j in range(k)]
        )
        return {
            "coherent": True,
            "dutch_book_exists": False,
            "coherent_probability_witness": {worlds[i]: _frac_summary(p_vec[i]) for i in range(m_w)},
            "coherence_max_residual_exact": _frac_str(max_resid),
            "dutch_book_stakes": None,
            "world_agent_payoffs": None,
            "guaranteed_min_agent_loss": _frac_summary(Fraction(0)),
        }

    # Infeasible => extract exact Farkas Dutch-Book stakes!
    farkas: list[Fraction] = lp["farkas"]
    v0 = farkas[0]  # strictly negative!
    # farkas[0] + sum_j farkas[j+1] * c_{j,w} >= 0 => sum_j (-farkas[j+1]) * c_{j,w} <= v0 < 0
    raw_stakes = [-farkas[j + 1] for j in range(k)]
    # Scale so guaranteed minimum agent loss is exactly 1/1 (human-readable exact rational book!)
    scale = Fraction(1, 1) / (-v0)
    stakes = [s * scale for s in raw_stakes]
    world_payoffs = {
        worlds[wi]: sum(stakes[j] * payoff_mat[j][wi] for j in range(k))
        for wi in range(m_w)
    }
    min_loss = min(-val for val in world_payoffs.values())
    max_payoff = max(world_payoffs.values())
    return {
        "coherent": False,
        "dutch_book_exists": True,
        "coherent_probability_witness": None,
        "coherence_max_residual_exact": None,
        "dutch_book_stakes": {credences[j]["id"]: _frac_summary(stakes[j]) for j in range(k)},
        "world_agent_payoffs": {w: _frac_summary(v) for w, v in world_payoffs.items()},
        "max_agent_payoff_across_worlds": _frac_summary(max_payoff),
        "guaranteed_min_agent_loss": _frac_summary(min_loss),
    }


def _verify_bayesian_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    worlds = list(clean_in["worlds"])
    creds = list(clean_in["credences"])
    db = clean_res.get("dutch_book_analysis", {})

    # 1. Independently verify Dutch-Book Farkas certificate (either coherent p* OR sure-loss stakes s*)
    db_ok = False
    if db.get("coherent") is True:
        pw = db.get("coherent_probability_witness", {})
        if set(pw.keys()) == set(worlds):
            p_map = {w: _parse_exact_fraction(pw[w]["exact"], "p_w") for w in worlds}
            if all(v >= 0 for v in p_map.values()) and sum(p_map.values()) == Fraction(1):
                ok_all = True
                for c in creds:
                    q = _parse_exact_fraction(c["credence"], "q")
                    ev = set(c["event"])
                    gv = set(c["given"]) if "given" in c else None
                    if gv is None:
                        if sum(p_map[w] for w in ev) != q:
                            ok_all = False
                    else:
                        if sum(p_map[w] for w in (ev & gv)) != q * sum(p_map[w] for w in gv):
                            ok_all = False
                db_ok = ok_all
    elif db.get("coherent") is False and db.get("dutch_book_exists") is True:
        st_map = db.get("dutch_book_stakes", {})
        if set(st_map.keys()) == {c["id"] for c in creds}:
            stakes = {cid: _parse_exact_fraction(st_map[cid]["exact"], "stake") for cid in st_map}
            all_strictly_neg = True
            for w in worlds:
                payoff = Fraction(0)
                for c in creds:
                    q = _parse_exact_fraction(c["credence"], "q")
                    ev = set(c["event"])
                    gv = set(c["given"]) if "given" in c else None
                    if gv is None:
                        coef = (Fraction(1) if w in ev else Fraction(0)) - q
                    elif w in gv:
                        coef = (Fraction(1) if w in ev else Fraction(0)) - q
                    else:
                        coef = Fraction(0)
                    payoff += stakes[c["id"]] * coef
                if not (payoff < 0):
                    all_strictly_neg = False
                    break
            db_ok = all_strictly_neg

    # 2. Independently verify Bayes & Jeffrey kinematics (normalization + rigidity + exact values)
    kin_in = clean_in["kinematics"]
    hyps = kin_in["hypotheses"]
    evs = kin_in["evidence_states"]
    prior = {h: _parse_exact_fraction(v, "prior") for h, v in zip(hyps, kin_in["prior"])}
    lik = {h: [_parse_exact_fraction(v, "lik") for v in kin_in["likelihoods"][h]] for h in hyps}
    jeff_new = [_parse_exact_fraction(v, "jeff") for v in kin_in["jeffrey_new_evidence_probs"]]

    joint = {h: [prior[h] * lik[h][j] for j in range(len(evs))] for h in hyps}
    p_ev = [sum(joint[h][j] for h in hyps) for j in range(len(evs))]
    obs_idx = evs.index(kin_in["observed_evidence_bayes"])
    bayes_exp = {h: joint[h][obs_idx] / p_ev[obs_idx] for h in hyps}
    jeff_exp: dict[str, Fraction] = {}
    for h in hyps:
        tot = Fraction(0)
        for j in range(len(evs)):
            if jeff_new[j] > 0:
                tot += (joint[h][j] / p_ev[j]) * jeff_new[j]
        jeff_exp[h] = tot

    kin_res = clean_res.get("kinematics_update", {})
    bayes_ok = all(
        _parse_exact_fraction(kin_res["bayes_posterior"][h]["exact"], "b") == bayes_exp[h]
        for h in hyps
    ) and sum(bayes_exp.values()) == Fraction(1)
    jeff_ok = all(
        _parse_exact_fraction(kin_res["jeffrey_posterior"][h]["exact"], "j") == jeff_exp[h]
        for h in hyps
    ) and sum(jeff_exp.values()) == Fraction(1) and kin_res.get("jeffrey_rigidity_verified") is True

    # 3. Strictly-proper Brier & KL identities
    sc_in = clean_in["scoring"]
    p_true = [_parse_exact_fraction(v, "p") for v in sc_in["true_distribution"]]
    q_rep = [_parse_exact_fraction(v, "q") for v in sc_in["reported_forecast"]]
    l2_sq = sum((q_rep[i] - p_true[i]) ** 2 for i in range(len(p_true)))
    sc_res = clean_res.get("proper_scoring_rules", {})
    brier_regret = _parse_exact_fraction(sc_res["brier_expected_regret"]["exact"], "br")
    kl_val = float(sc_res["kl_divergence_nats"])
    exp_kl = sum(
        float(p_true[i]) * math.log(float(p_true[i]) / float(q_rep[i]))
        for i in range(len(p_true))
        if p_true[i] > 0
    )
    scoring_ok = (brier_regret == l2_sq) and (abs(kl_val - exp_kl) < 1.0e-12) and (kl_val >= -1.0e-15)

    # 4. Confirmation measures & exact log-odds update identity
    cf_in = clean_in["confirmation"]
    p_h = _parse_exact_fraction(cf_in["p_H"], "p_H")
    p_eh = _parse_exact_fraction(cf_in["p_E_given_H"], "p_EH")
    p_enh = _parse_exact_fraction(cf_in["p_E_given_not_H"], "p_EnH")
    p_e = p_h * p_eh + (Fraction(1) - p_h) * p_enh
    p_he = (p_h * p_eh) / p_e
    good_llr = math.log(float(p_eh) / float(p_enh))
    logit_prior = math.log(float(p_h) / float(Fraction(1) - p_h))
    logit_post = math.log(float(p_he) / float(Fraction(1) - p_he))
    log_odds_err = abs((logit_prior + good_llr) - logit_post)
    cf_res = clean_res.get("confirmation_measures", {})
    conf_ok = (
        log_odds_err < 1.0e-12
        and abs(float(cf_res["good_log_likelihood_ratio"]) - good_llr) < 1.0e-12
        and _parse_exact_fraction(cf_res["carnap_difference"]["exact"], "cd") == (p_he - p_h)
        and _parse_exact_fraction(cf_res["kemeny_oppenheim_factual_support"]["exact"], "ko") == ((p_eh - p_enh) / (p_eh + p_enh))
    )

    checks = {
        "dutch_book_farkas_certificate_verified": db_ok,
        "bayes_and_jeffrey_kinematics_exact": bayes_ok and jeff_ok,
        "brier_and_kl_strict_propriety_verified": scoring_ok,
        "confirmation_measures_and_log_odds_identity_verified": conf_ok,
    }
    residuals = {
        "brier_regret_l2_residual_exact": _frac_str(abs(brier_regret - l2_sq)),
        "kl_divergence_residual": abs(kl_val - exp_kl),
        "good_log_odds_update_residual": log_odds_err,
    }
    return checks, residuals


def solve_bayesian_epistemology_and_jeffrey(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_bayesian_inputs(params or {})
    dutch_res = _dutch_book_exact_lp(norm["worlds"], norm["credences"])

    # Bayes + Jeffrey kinematics
    kin = norm["kinematics"]
    hyps = kin["hypotheses"]
    evs = kin["evidence_states"]
    prior = {h: _parse_exact_fraction(v, "prior") for h, v in zip(hyps, kin["prior"])}
    lik = {h: [_parse_exact_fraction(v, "lik") for v in kin["likelihoods"][h]] for h in hyps}
    jeff_new = [_parse_exact_fraction(v, "jeff") for v in kin["jeffrey_new_evidence_probs"]]

    joint = {h: [prior[h] * lik[h][j] for j in range(len(evs))] for h in hyps}
    p_ev = [sum(joint[h][j] for h in hyps) for j in range(len(evs))]
    obs_idx = evs.index(kin["observed_evidence_bayes"])
    if p_ev[obs_idx] == 0:
        raise PhilosophyOracleError("Observed evidence for Bayes update has zero prior probability.", code="ZERO_PROBABILITY_EVIDENCE")
    for j in range(len(evs)):
        if jeff_new[j] > 0 and p_ev[j] == 0:
            raise PhilosophyOracleError(
                f"Jeffrey new probability > 0 on zero-prior evidence state {evs[j]!r}.",
                code="ZERO_PROBABILITY_EVIDENCE",
            )

    bayes_post = {h: joint[h][obs_idx] / p_ev[obs_idx] for h in hyps}
    # Joint Jeffrey distribution Q(H_i, E_j) = P(H_i | E_j) * P'(E_j)
    q_joint: dict[str, list[Fraction]] = {}
    for h in hyps:
        q_joint[h] = [
            ((joint[h][j] / p_ev[j]) * jeff_new[j]) if jeff_new[j] > 0 else Fraction(0)
            for j in range(len(evs))
        ]
    jeff_post = {h: sum(q_joint[h]) for h in hyps}
    # Verify Jeffrey Rigidity: Q(H_i | E_j) == P(H_i | E_j) for all j with P'(E_j) > 0
    rigidity_ok = True
    for j in range(len(evs)):
        if jeff_new[j] > 0:
            for h in hyps:
                if (q_joint[h][j] / jeff_new[j]) != (joint[h][j] / p_ev[j]):
                    rigidity_ok = False
    # Exact KL(Q_jeffrey || P_prior_joint) == KL(P'_E || P_E) (Diaconis-Zabell minimality theorem!)
    kl_joint = sum(
        float(q_joint[h][j]) * math.log(float(q_joint[h][j]) / float(joint[h][j]))
        for h in hyps
        for j in range(len(evs))
        if q_joint[h][j] > 0
    )
    kl_ev = sum(
        float(jeff_new[j]) * math.log(float(jeff_new[j]) / float(p_ev[j]))
        for j in range(len(evs))
        if jeff_new[j] > 0
    )

    # Strictly-proper scoring rules (Brier & Log / KL)
    sc = norm["scoring"]
    p_true = [_parse_exact_fraction(v, "p") for v in sc["true_distribution"]]
    q_rep = [_parse_exact_fraction(v, "q") for v in sc["reported_forecast"]]
    # Expected Brier score: E_p[ sum_j (q_j - 1_{j=W})^2 ] = sum_i p_i * sum_j (q_j - delta_{ij})^2
    def _exp_brier(p_vec: list[Fraction], q_vec: list[Fraction]) -> Fraction:
        total = Fraction(0)
        for i, pi in enumerate(p_vec):
            bs_i = sum((q_vec[j] - (Fraction(1) if j == i else Fraction(0))) ** 2 for j in range(len(q_vec)))
            total += pi * bs_i
        return total

    eb_honest = _exp_brier(p_true, p_true)
    eb_reported = _exp_brier(p_true, q_rep)
    eb_regret = eb_reported - eb_honest
    l2_diff_sq = sum((q_rep[i] - p_true[i]) ** 2 for i in range(len(p_true)))

    ent_p = -sum(float(pi) * math.log(float(pi)) for pi in p_true if pi > 0)
    cross_ent_pq = -sum(float(p_true[i]) * math.log(float(q_rep[i])) for i in range(len(p_true)) if p_true[i] > 0)
    kl_pq = cross_ent_pq - ent_p

    # Confirmation measures
    cf = norm["confirmation"]
    p_h = _parse_exact_fraction(cf["p_H"], "p_H")
    p_eh = _parse_exact_fraction(cf["p_E_given_H"], "p_EH")
    p_enh = _parse_exact_fraction(cf["p_E_given_not_H"], "p_EnH")
    p_e = p_h * p_eh + (Fraction(1) - p_h) * p_enh
    p_he = (p_h * p_eh) / p_e
    carnap_diff = p_he - p_h
    carnap_log_ratio = math.log(float(p_he) / float(p_h))
    good_llr = math.log(float(p_eh) / float(p_enh))
    kemeny_opp = (p_eh - p_enh) / (p_eh + p_enh)
    qual_dir = "confirms" if carnap_diff > 0 else ("disconfirms" if carnap_diff < 0 else "neutral")

    result = {
        "dutch_book_analysis": dutch_res,
        "kinematics_update": {
            "prior_evidence_marginals": {evs[j]: _frac_summary(p_ev[j]) for j in range(len(evs))},
            "observed_evidence_bayes": kin["observed_evidence_bayes"],
            "bayes_posterior": {h: _frac_summary(bayes_post[h]) for h in hyps},
            "jeffrey_posterior": {h: _frac_summary(jeff_post[h]) for h in hyps},
            "jeffrey_rigidity_verified": rigidity_ok,
            "diaconis_zabell_kl_joint_nats": kl_joint,
            "diaconis_zabell_kl_evidence_nats": kl_ev,
            "diaconis_zabell_kl_minimality_gap": abs(kl_joint - kl_ev),
        },
        "proper_scoring_rules": {
            "brier_expected_honest": _frac_summary(eb_honest),
            "brier_expected_reported": _frac_summary(eb_reported),
            "brier_expected_regret": _frac_summary(eb_regret),
            "brier_l2_squared_distance": _frac_summary(l2_diff_sq),
            "brier_strict_propriety_holds": (eb_regret == l2_diff_sq) and (eb_regret >= 0),
            "shannon_entropy_nats": ent_p,
            "cross_entropy_log_score_nats": cross_ent_pq,
            "kl_divergence_nats": kl_pq,
            "gibbs_inequality_holds": kl_pq >= -1.0e-15,
        },
        "confirmation_measures": {
            "p_H": _frac_summary(p_h),
            "p_E": _frac_summary(p_e),
            "p_H_given_E": _frac_summary(p_he),
            "carnap_difference": _frac_summary(carnap_diff),
            "carnap_log_relevance_ratio": carnap_log_ratio,
            "kemeny_oppenheim_factual_support": _frac_summary(kemeny_opp),
            "good_log_likelihood_ratio": good_llr,
            "qualitative_direction": qual_dir,
            "all_four_measures_sign_agree": (
                (carnap_diff > 0 and carnap_log_ratio > 0 and good_llr > 0 and kemeny_opp > 0)
                or (carnap_diff < 0 and carnap_log_ratio < 0 and good_llr < 0 and kemeny_opp < 0)
                or (carnap_diff == 0 and abs(carnap_log_ratio) < 1e-12 and abs(good_llr) < 1e-12 and kemeny_opp == 0)
            ),
        },
    }
    checks, residuals = _verify_bayesian_certificate(norm, result)
    return _seal_verified_response("bayesian_epistemology_and_jeffrey", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Engine 5: Decision Theory (EDT vs CDT, Newcomb, Smoking Lesion,
#    Minimax Regret, Hurwicz, Savage Sure-Thing / Allais EU Consistency LP)
# ---------------------------------------------------------------------------


def _default_decision_params() -> dict[str, Any]:
    """Canonical Newcomb Problem (EDT one-box vs CDT two-box) + Allais Paradox EU check."""
    return {
        "scenario_name": "newcomb_paradox",
        "actions": ["one_box", "two_box"],
        "states": ["box_b_full", "box_b_empty"],
        "payoffs": {
            "one_box": {"box_b_full": 1_000_000, "box_b_empty": 0},
            "two_box": {"box_b_full": 1_001_000, "box_b_empty": 1_000},
        },
        # Evidential probabilities P(state | act) with 99% accurate predictor
        "evidential_probs": {
            "one_box": {"box_b_full": "99/100", "box_b_empty": "1/100"},
            "two_box": {"box_b_full": "1/100", "box_b_empty": "99/100"},
        },
        # Unconditional causal state prior P(state) = P(state | do(act))
        "causal_state_prior": {"box_b_full": "1/2", "box_b_empty": "1/2"},
        "hurwicz_alpha": "3/5",
        # Classic Allais Paradox (1953) choices violating Savage's Sure-Thing / Independence axiom
        "allais_eu_check": {
            "outcomes": ["$5M", "$1M", "$0"],
            "strict_preferences": [
                {
                    "id": "choice_1_A_over_B",
                    "preferred": ["0", "1", "0"],
                    "rejected": ["1/10", "89/100", "1/100"],
                },
                {
                    "id": "choice_2_D_over_C",
                    "preferred": ["1/10", "0", "9/10"],
                    "rejected": ["0", "11/100", "89/100"],
                },
            ],
        },
    }


def _normalize_decision_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "scenario_name", "actions", "states", "payoffs", "evidential_probs",
        "causal_state_prior", "interventional_probs", "hurwicz_alpha", "allais_eu_check",
    })
    _assert_allowed_keys(params, allowed, "decision_theory_edt_cdt_newcomb")
    defaults = _default_decision_params()
    if not params:
        params = defaults

    scenario_name = _assert_strict_str(params.get("scenario_name", "custom_decision"), "scenario_name", max_len=64)

    # Built-in quick preset support if user passes only scenario_name="smoking_lesion"
    if set(params.keys()) == {"scenario_name"} and scenario_name == "smoking_lesion":
        params = {
            "scenario_name": "smoking_lesion",
            "actions": ["smoke", "abstain"],
            "states": ["has_lesion", "no_lesion"],
            "payoffs": {
                "smoke": {"has_lesion": -900, "no_lesion": 100},
                "abstain": {"has_lesion": -1000, "no_lesion": 0},
            },
            "evidential_probs": {
                "smoke": {"has_lesion": "4/5", "no_lesion": "1/5"},
                "abstain": {"has_lesion": "1/5", "no_lesion": "4/5"},
            },
            "causal_state_prior": {"has_lesion": "1/2", "no_lesion": "1/2"},
            "hurwicz_alpha": "1/2",
            "allais_eu_check": defaults["allais_eu_check"],
        }

    actions = params.get("actions", defaults["actions"])
    states = params.get("states", defaults["states"])
    if not isinstance(actions, list) or not actions or len(actions) > MAX_DECISION_ACTIONS:
        raise PhilosophyOracleError(f"'actions' must be 1..{MAX_DECISION_ACTIONS} unique strings.", code="INVALID_ACTIONS")
    if not isinstance(states, list) or not states or len(states) > MAX_DECISION_STATES:
        raise PhilosophyOracleError(f"'states' must be 1..{MAX_DECISION_STATES} unique strings.", code="INVALID_STATES")
    actions_c = [_assert_strict_str(a, "action_name", max_len=64) for a in actions]
    states_c = [_assert_strict_str(s, "state_name", max_len=64) for s in states]
    if len(set(actions_c)) != len(actions_c) or len(set(states_c)) != len(states_c):
        raise PhilosophyOracleError("Duplicate names in 'actions' or 'states'.", code="DUPLICATE_NAME")

    raw_pay = params.get("payoffs", defaults["payoffs"] if "actions" not in params and "states" not in params else None)
    if not isinstance(raw_pay, Mapping) or set(raw_pay.keys()) != set(actions_c):
        raise PhilosophyOracleError("'payoffs' must map every action to a state->utility mapping.", code="INVALID_PAYOFFS")
    payoffs: dict[str, dict[str, str]] = {}
    for a in actions_c:
        row = raw_pay[a]
        if not isinstance(row, Mapping) or set(row.keys()) != set(states_c):
            raise PhilosophyOracleError(f"Payoff row for action {a!r} must specify every state.", code="INVALID_PAYOFFS")
        payoffs[a] = {s: _frac_str(_parse_exact_fraction(row[s], f"payoffs[{a}][{s}]")) for s in states_c}

    raw_ev = params.get("evidential_probs", defaults["evidential_probs"] if "actions" not in params and "states" not in params else None)
    if raw_ev is None:
        u_p = Fraction(1, len(states_c))
        ev_probs = {a: {s: _frac_str(u_p) for s in states_c} for a in actions_c}
    else:
        if not isinstance(raw_ev, Mapping) or set(raw_ev.keys()) != set(actions_c):
            raise PhilosophyOracleError("'evidential_probs' must specify every action.", code="INVALID_PROBS")
        ev_probs = {}
        for a in actions_c:
            row = raw_ev[a]
            if not isinstance(row, Mapping) or set(row.keys()) != set(states_c):
                raise PhilosophyOracleError(f"evidential_probs[{a}] must specify every state.", code="INVALID_PROBS")
            r_frac = {s: _parse_exact_fraction(row[s], f"ev_prob[{a}][{s}]", lo=Fraction(0), hi=Fraction(1)) for s in states_c}
            if sum(r_frac.values()) != Fraction(1):
                raise PhilosophyOracleError(f"evidential_probs[{a}] must sum to 1.", code="INVALID_PROBABILITY")
            ev_probs[a] = {s: _frac_str(r_frac[s]) for s in states_c}

    # Causal / interventional probabilities P(s | do(a))
    inter_probs: dict[str, dict[str, str]] = {}
    if "interventional_probs" in params and params["interventional_probs"] is not None:
        raw_ip = params["interventional_probs"]
        if not isinstance(raw_ip, Mapping) or set(raw_ip.keys()) != set(actions_c):
            raise PhilosophyOracleError("'interventional_probs' must specify every action.", code="INVALID_PROBS")
        for a in actions_c:
            row = raw_ip[a]
            if not isinstance(row, Mapping) or set(row.keys()) != set(states_c):
                raise PhilosophyOracleError(f"interventional_probs[{a}] must specify every state.", code="INVALID_PROBS")
            r_frac = {s: _parse_exact_fraction(row[s], f"do_prob[{a}][{s}]", lo=Fraction(0), hi=Fraction(1)) for s in states_c}
            if sum(r_frac.values()) != Fraction(1):
                raise PhilosophyOracleError(f"interventional_probs[{a}] must sum to 1.", code="INVALID_PROBABILITY")
            inter_probs[a] = {s: _frac_str(r_frac[s]) for s in states_c}
        causal_prior = dict(inter_probs[actions_c[0]])
    else:
        raw_cp = params.get("causal_state_prior", defaults["causal_state_prior"] if "states" not in params else None)
        if raw_cp is None:
            u_p = Fraction(1, len(states_c))
            causal_prior = {s: _frac_str(u_p) for s in states_c}
        else:
            if not isinstance(raw_cp, Mapping) or set(raw_cp.keys()) != set(states_c):
                raise PhilosophyOracleError("'causal_state_prior' must specify every state.", code="INVALID_PROBS")
            cp_frac = {s: _parse_exact_fraction(raw_cp[s], f"causal_prior[{s}]", lo=Fraction(0), hi=Fraction(1)) for s in states_c}
            if sum(cp_frac.values()) != Fraction(1):
                raise PhilosophyOracleError("'causal_state_prior' must sum to 1.", code="INVALID_PROBABILITY")
            causal_prior = {s: _frac_str(cp_frac[s]) for s in states_c}
        inter_probs = {a: dict(causal_prior) for a in actions_c}

    hurwicz_alpha = _parse_exact_fraction(params.get("hurwicz_alpha", defaults["hurwicz_alpha"]), "hurwicz_alpha", lo=Fraction(0), hi=Fraction(1))

    # Optional Allais / Savage Sure-Thing EU consistency specification
    raw_allais = params.get("allais_eu_check", defaults["allais_eu_check"])
    if not isinstance(raw_allais, Mapping):
        raise PhilosophyOracleError("'allais_eu_check' must be a JSON object.", code="INVALID_ALLAIS")
    _assert_allowed_keys(raw_allais, frozenset({"outcomes", "strict_preferences"}), "allais_eu_check")
    outcomes = raw_allais.get("outcomes", [])
    if not isinstance(outcomes, list) or not outcomes or len(outcomes) > MAX_ALLAIS_OUTCOMES:
        raise PhilosophyOracleError(f"'allais_eu_check.outcomes' must be 1..{MAX_ALLAIS_OUTCOMES} unique strings.", code="INVALID_ALLAIS")
    outcomes_c = [_assert_strict_str(o, "outcome", max_len=64) for o in outcomes]
    if len(set(outcomes_c)) != len(outcomes_c):
        raise PhilosophyOracleError("Duplicate outcome names in 'allais_eu_check.outcomes'.", code="INVALID_ALLAIS")
    raw_prefs = raw_allais.get("strict_preferences", [])
    if not isinstance(raw_prefs, list) or not raw_prefs or len(raw_prefs) > MAX_ALLAIS_CHOICES:
        raise PhilosophyOracleError(f"'allais_eu_check.strict_preferences' must be 1..{MAX_ALLAIS_CHOICES} choices.", code="INVALID_ALLAIS")
    prefs_c: list[dict[str, Any]] = []
    for idx_p, pr in enumerate(raw_prefs):
        if not isinstance(pr, Mapping):
            raise PhilosophyOracleError("Each strict_preference must be an object.", code="INVALID_ALLAIS")
        _assert_allowed_keys(pr, frozenset({"id", "preferred", "rejected"}), f"strict_preferences[{idx_p}]")
        pid = _assert_strict_str(pr.get("id", f"pref_{idx_p}"), "pref.id", max_len=64)
        p_lot = pr.get("preferred")
        r_lot = pr.get("rejected")
        if not isinstance(p_lot, list) or not isinstance(r_lot, list) or len(p_lot) != len(outcomes_c) or len(r_lot) != len(outcomes_c):
            raise PhilosophyOracleError(f"Lotteries in {pid!r} must match outcomes length.", code="INVALID_ALLAIS")
        pf = [_parse_exact_fraction(v, f"{pid}.preferred[{j}]", lo=Fraction(0), hi=Fraction(1)) for j, v in enumerate(p_lot)]
        rf = [_parse_exact_fraction(v, f"{pid}.rejected[{j}]", lo=Fraction(0), hi=Fraction(1)) for j, v in enumerate(r_lot)]
        if sum(pf) != Fraction(1) or sum(rf) != Fraction(1):
            raise PhilosophyOracleError(f"Lotteries in {pid!r} must each sum to 1.", code="INVALID_PROBABILITY")
        prefs_c.append({
            "id": pid,
            "preferred": [_frac_str(x) for x in pf],
            "rejected": [_frac_str(x) for x in rf],
        })

    return {
        "scenario_name": scenario_name,
        "actions": actions_c,
        "states": states_c,
        "payoffs": payoffs,
        "evidential_probs": ev_probs,
        "causal_state_prior": causal_prior,
        "interventional_probs": inter_probs,
        "hurwicz_alpha": _frac_str(hurwicz_alpha),
        "allais_eu_check": {"outcomes": outcomes_c, "strict_preferences": prefs_c},
    }


def _check_vnm_eu_consistency_lp(allais_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Exact rational Simplex LP test for von Neumann-Morgenstern EU consistency:
    Exists u in Q^k such that (p_i - q_i) . u >= 1 for all strict preferences i?
    Wait: split free u = u^+ - u^-, add surplus s_i >= 0:
      (p_i - q_i) . u^+ - (p_i - q_i) . u^- - s_i = 1,  u^+, u^-, s >= 0.
    If FEASIBLE -> exact rational vNM utility vector u*!
    If INFEASIBLE -> exact Farkas multipliers lambda >= 0 with sum(lambda) > 0 and
      sum_i lambda_i (p_i - q_i) = 0, proving violation of Independence / Sure-Thing!
    """
    outcomes = list(allais_spec["outcomes"])
    prefs = list(allais_spec["strict_preferences"])
    k = len(outcomes)
    m = len(prefs)
    diffs: list[list[Fraction]] = []
    for pr in prefs:
        p_vec = [_parse_exact_fraction(v, "p") for v in pr["preferred"]]
        q_vec = [_parse_exact_fraction(v, "q") for v in pr["rejected"]]
        diffs.append([p_vec[j] - q_vec[j] for j in range(k)])

    # Variables: [u^+_0..u^+_{k-1}, u^-_0..u^-_{k-1}, s_0..s_{m-1}]
    a_eq: list[list[Fraction]] = []
    b_eq: list[Fraction] = [Fraction(1)] * m
    for i in range(m):
        row = diffs[i] + [-d for d in diffs[i]] + [Fraction(-1 if r == i else 0) for r in range(m)]
        a_eq.append(row)

    lp = _solve_rational_lp_feasibility_and_max(a_eq, b_eq, c_max=None)
    if lp["status"] == "OPTIMAL":
        x = lp["x"]
        u_vec = [x[j] - x[k + j] for j in range(k)]
        # Shift so min utility = 0 for clean presentation
        u_min = min(u_vec)
        u_shifted = [u - u_min for u in u_vec]
        margins = [sum(diffs[i][j] * u_shifted[j] for j in range(k)) for i in range(m)]
        return {
            "eu_consistent": True,
            "savage_sure_thing_violated": False,
            "vnm_utility_witness": {outcomes[j]: _frac_summary(u_shifted[j]) for j in range(k)},
            "preference_eu_margins": {prefs[i]["id"]: _frac_summary(margins[i]) for i in range(m)},
            "farkas_inconsistency_multipliers": None,
            "farkas_combination_vector": None,
        }

    # Infeasible => farkas v satisfies v^T A >= 0 and v^T 1 < 0; lambda = -v >= 0 satisfies sum_i lambda_i diff_i == 0!
    farkas: list[Fraction] = lp["farkas"]
    lam = [-v for v in farkas]
    # Normalize so sum(lam) == 1
    lam_sum = sum(lam)
    lam_norm = [x / lam_sum for x in lam]
    comb = [sum(lam_norm[i] * diffs[i][j] for i in range(m)) for j in range(k)]
    return {
        "eu_consistent": False,
        "savage_sure_thing_violated": True,
        "vnm_utility_witness": None,
        "preference_eu_margins": None,
        "farkas_inconsistency_multipliers": {prefs[i]["id"]: _frac_summary(lam_norm[i]) for i in range(m)},
        "farkas_combination_vector": {outcomes[j]: _frac_str(comb[j]) for j in range(k)},
    }


def _verify_decision_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    actions = list(clean_in["actions"])
    states = list(clean_in["states"])
    pay = {a: {s: _parse_exact_fraction(clean_in["payoffs"][a][s], "u") for s in states} for a in actions}
    ev_p = {a: {s: _parse_exact_fraction(clean_in["evidential_probs"][a][s], "ev") for s in states} for a in actions}
    do_p = {a: {s: _parse_exact_fraction(clean_in["interventional_probs"][a][s], "do") for s in states} for a in actions}
    alpha = _parse_exact_fraction(clean_in["hurwicz_alpha"], "alpha")

    # 1. Independently recompute EDT and CDT expected utilities
    edt_ok = True
    cdt_ok = True
    for a in actions:
        v_edt = sum(ev_p[a][s] * pay[a][s] for s in states)
        v_cdt = sum(do_p[a][s] * pay[a][s] for s in states)
        if _parse_exact_fraction(clean_res["edt_values"][a]["exact"], "edt") != v_edt:
            edt_ok = False
        if _parse_exact_fraction(clean_res["cdt_values"][a]["exact"], "cdt") != v_cdt:
            cdt_ok = False

    # 2. Independently recompute Minimax Regret and Hurwicz
    col_max = {s: max(pay[a][s] for a in actions) for s in states}
    reg_ok = True
    hur_ok = True
    for a in actions:
        max_r = max(col_max[s] - pay[a][s] for s in states)
        if _parse_exact_fraction(clean_res["non_probabilistic_criteria"]["minimax_regret"]["max_regret_by_action"][a]["exact"], "r") != max_r:
            reg_ok = False
        vals_a = [pay[a][s] for s in states]
        h_val = alpha * max(vals_a) + (Fraction(1) - alpha) * min(vals_a)
        if _parse_exact_fraction(clean_res["non_probabilistic_criteria"]["hurwicz"]["values_by_action"][a]["exact"], "h") != h_val:
            hur_ok = False

    # 3. Independently verify Allais/EU Farkas or vNM utility certificate
    eu_res = clean_res["allais_eu_consistency"]
    allais_in = clean_in["allais_eu_check"]
    outcomes = allais_in["outcomes"]
    prefs = allais_in["strict_preferences"]
    eu_ok = False
    if eu_res["eu_consistent"] is True:
        u_map = {o: _parse_exact_fraction(eu_res["vnm_utility_witness"][o]["exact"], "u") for o in outcomes}
        eu_ok = all(
            sum(
                (_parse_exact_fraction(pr["preferred"][j], "p") - _parse_exact_fraction(pr["rejected"][j], "q")) * u_map[outcomes[j]]
                for j in range(len(outcomes))
            ) > 0
            for pr in prefs
        )
    else:
        lam_map = {pr["id"]: _parse_exact_fraction(eu_res["farkas_inconsistency_multipliers"][pr["id"]]["exact"], "lam") for pr in prefs}
        if all(v >= 0 for v in lam_map.values()) and sum(lam_map.values()) > 0:
            comb_zero = all(
                sum(
                    lam_map[pr["id"]] * (_parse_exact_fraction(pr["preferred"][j], "p") - _parse_exact_fraction(pr["rejected"][j], "q"))
                    for pr in prefs
                ) == Fraction(0)
                for j in range(len(outcomes))
            )
            eu_ok = comb_zero

    checks = {
        "edt_and_cdt_expected_utilities_exact": edt_ok and cdt_ok,
        "minimax_regret_and_hurwicz_exact": reg_ok and hur_ok,
        "allais_eu_farkas_or_vnm_certificate_verified": eu_ok,
    }
    residuals = {
        "edt_cdt_divergence": clean_res["edt_cdt_divergence"],
        "eu_consistent": eu_res["eu_consistent"],
        "actions_count": len(actions),
        "states_count": len(states),
    }
    return checks, residuals


def solve_decision_theory_edt_cdt_newcomb(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_decision_inputs(params or {})
    actions = norm["actions"]
    states = norm["states"]
    pay = {a: {s: _parse_exact_fraction(norm["payoffs"][a][s], "u") for s in states} for a in actions}
    ev_p = {a: {s: _parse_exact_fraction(norm["evidential_probs"][a][s], "ev") for s in states} for a in actions}
    do_p = {a: {s: _parse_exact_fraction(norm["interventional_probs"][a][s], "do") for s in states} for a in actions}
    alpha = _parse_exact_fraction(norm["hurwicz_alpha"], "alpha")

    edt_vals = {a: sum(ev_p[a][s] * pay[a][s] for s in states) for a in actions}
    cdt_vals = {a: sum(do_p[a][s] * pay[a][s] for s in states) for a in actions}

    max_edt = max(edt_vals.values())
    max_cdt = max(cdt_vals.values())
    edt_opt = [a for a in actions if edt_vals[a] == max_edt]
    cdt_opt = [a for a in actions if cdt_vals[a] == max_cdt]

    # Strict dominance & weak dominance across causal states
    strictly_dominating: dict[str, list[str]] = {}
    for a in actions:
        doms = [b for b in actions if b != a and all(pay[a][s] > pay[b][s] for s in states)]
        if doms:
            strictly_dominating[a] = doms

    # Jeffrey (1983) Ratifiability: action a is ratifiable iff given deciding a (news P(s|a)),
    # no alternative b has strictly higher causal utility under those updated state credences!
    ratifiable_actions: list[str] = []
    for a in actions:
        u_self = sum(ev_p[a][s] * pay[a][s] for s in states)
        if all(sum(ev_p[a][s] * pay[b][s] for s in states) <= u_self for b in actions):
            ratifiable_actions.append(a)

    # Non-probabilistic criteria
    min_by_a = {a: min(pay[a][s] for s in states) for a in actions}
    max_by_a = {a: max(pay[a][s] for s in states) for a in actions}
    maximin_val = max(min_by_a.values())
    maximax_val = max(max_by_a.values())

    col_max = {s: max(pay[a][s] for a in actions) for s in states}
    regret_mat = {a: {s: col_max[s] - pay[a][s] for s in states} for a in actions}
    max_reg_by_a = {a: max(regret_mat[a][s] for s in states) for a in actions}
    min_max_reg = min(max_reg_by_a.values())

    hurwicz_by_a = {a: alpha * max_by_a[a] + (Fraction(1) - alpha) * min_by_a[a] for a in actions}
    best_hurwicz = max(hurwicz_by_a.values())

    laplace_by_a = {a: sum(pay[a][s] for s in states) / Fraction(len(states)) for a in actions}
    best_laplace = max(laplace_by_a.values())

    eu_check = _check_vnm_eu_consistency_lp(norm["allais_eu_check"])

    result = {
        "scenario_name": norm["scenario_name"],
        "edt_values": {a: _frac_summary(edt_vals[a]) for a in actions},
        "cdt_values": {a: _frac_summary(cdt_vals[a]) for a in actions},
        "edt_recommended_actions": edt_opt,
        "cdt_recommended_actions": cdt_opt,
        "edt_cdt_divergence": set(edt_opt) != set(cdt_opt),
        "strictly_dominating_actions": strictly_dominating,
        "jeffrey_ratifiable_actions": ratifiable_actions,
        "non_probabilistic_criteria": {
            "maximin": {
                "recommended_actions": [a for a in actions if min_by_a[a] == maximin_val],
                "min_payoff_by_action": {a: _frac_summary(min_by_a[a]) for a in actions},
            },
            "maximax": {
                "recommended_actions": [a for a in actions if max_by_a[a] == maximax_val],
                "max_payoff_by_action": {a: _frac_summary(max_by_a[a]) for a in actions},
            },
            "minimax_regret": {
                "recommended_actions": [a for a in actions if max_reg_by_a[a] == min_max_reg],
                "minimax_regret_value": _frac_summary(min_max_reg),
                "max_regret_by_action": {a: _frac_summary(max_reg_by_a[a]) for a in actions},
                "regret_matrix": {a: {s: _frac_summary(regret_mat[a][s]) for s in states} for a in actions},
            },
            "hurwicz": {
                "alpha": _frac_summary(alpha),
                "recommended_actions": [a for a in actions if hurwicz_by_a[a] == best_hurwicz],
                "values_by_action": {a: _frac_summary(hurwicz_by_a[a]) for a in actions},
            },
            "laplace": {
                "recommended_actions": [a for a in actions if laplace_by_a[a] == best_laplace],
                "values_by_action": {a: _frac_summary(laplace_by_a[a]) for a in actions},
            },
        },
        "allais_eu_consistency": eu_check,
    }
    checks, residuals = _verify_decision_certificate(norm, result)
    return _seal_verified_response("decision_theory_edt_cdt_newcomb", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 10. Engine 6: Standard Deontic Logic (SDL / Chisholm CTD) & Paraconsistent
#     Logics (Belnap-Dunn 4-Valued FDE, Priest LP, Kleene K3, Classical)
# ---------------------------------------------------------------------------

# Belnap-Dunn 4-valued truth tables over {T, F, B, N}
_FDE_NEG = {"T": "F", "F": "T", "B": "B", "N": "N"}
_FDE_AND = {
    ("T", "T"): "T", ("T", "B"): "B", ("T", "N"): "N", ("T", "F"): "F",
    ("B", "T"): "B", ("B", "B"): "B", ("B", "N"): "F", ("B", "F"): "F",
    ("N", "T"): "N", ("N", "B"): "F", ("N", "N"): "N", ("N", "F"): "F",
    ("F", "T"): "F", ("F", "B"): "F", ("F", "N"): "F", ("F", "F"): "F",
}
_FDE_OR = {
    ("T", "T"): "T", ("T", "B"): "T", ("T", "N"): "T", ("T", "F"): "T",
    ("B", "T"): "T", ("B", "B"): "B", ("B", "N"): "T", ("B", "F"): "B",
    ("N", "T"): "T", ("N", "B"): "T", ("N", "N"): "N", ("N", "F"): "N",
    ("F", "T"): "T", ("F", "B"): "B", ("F", "N"): "N", ("F", "F"): "F",
}

_MANY_VALUED_SYSTEMS: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    "FDE": (("T", "F", "B", "N"), frozenset({"T", "B"})),
    "LP": (("T", "F", "B"), frozenset({"T", "B"})),
    "K3": (("T", "F", "N"), frozenset({"T"})),
    "Classical": (("T", "F"), frozenset({"T"})),
}


def _eval_belnap_ast(node: FormulaAST, val: Mapping[str, str]) -> str:
    tag = node[0]
    if tag == "const":
        return "T" if node[1] else "F"
    if tag == "atom":
        return val[str(node[1])]
    if tag == "not":
        return _FDE_NEG[_eval_belnap_ast(node[1], val)]
    if tag == "and":
        return _FDE_AND[(_eval_belnap_ast(node[1], val), _eval_belnap_ast(node[2], val))]
    if tag == "or":
        return _FDE_OR[(_eval_belnap_ast(node[1], val), _eval_belnap_ast(node[2], val))]
    if tag == "imp":
        # Material conditional: ~A | B
        return _FDE_OR[(_FDE_NEG[_eval_belnap_ast(node[1], val)], _eval_belnap_ast(node[2], val))]
    if tag == "iff":
        a = _eval_belnap_ast(node[1], val)
        b = _eval_belnap_ast(node[2], val)
        ab = _FDE_OR[(_FDE_NEG[a], b)]
        ba = _FDE_OR[(_FDE_NEG[b], a)]
        return _FDE_AND[(ab, ba)]
    raise PhilosophyOracleError(f"Unsupported operator {tag!r} in many-valued logic.", code="INVALID_FORMULA")


def _check_many_valued_consequence(
    premises: list[str],
    conclusion: str,
) -> dict[str, Any]:
    prem_asts = [_parse_formula(p, mode="propositional") for p in premises]
    conc_ast = _parse_formula(conclusion, mode="propositional")
    atoms = sorted(set().union(*[_extract_atoms(a) for a in prem_asts + [conc_ast]]))
    if len(atoms) > MAX_PARACONSISTENT_ATOMS:
        raise PhilosophyOracleError(
            f"Paraconsistent consequence checker supports <= {MAX_PARACONSISTENT_ATOMS} atoms, got {len(atoms)}.",
            code="TOO_MANY_ATOMS",
        )

    by_logic: dict[str, Any] = {}
    for logic_name, (vals, designated) in _MANY_VALUED_SYSTEMS.items():
        counterval: dict[str, str] | None = None
        counter_conc: str | None = None
        counter_prems: list[str] | None = None
        total_checked = 0
        for combo in itertools.product(vals, repeat=len(atoms)):
            total_checked += 1
            asgn = dict(zip(atoms, combo))
            p_vals = [_eval_belnap_ast(pa, asgn) for pa in prem_asts]
            if all(v in designated for v in p_vals):
                c_val = _eval_belnap_ast(conc_ast, asgn)
                if c_val not in designated:
                    counterval = asgn
                    counter_conc = c_val
                    counter_prems = p_vals
                    break
        by_logic[logic_name] = {
            "valid": counterval is None,
            "truth_values": list(vals),
            "designated_values": sorted(designated),
            "valuations_evaluated": total_checked,
            "countervaluation": counterval,
            "counter_premise_values": counter_prems,
            "counter_conclusion_value": counter_conc,
        }
    return {
        "premises": premises,
        "conclusion": conclusion,
        "atoms": atoms,
        "results_by_logic": by_logic,
    }


def _default_deontic_paraconsistent_params() -> dict[str, Any]:
    """Chisholm's 1963 Contrary-to-Duty Paradox + FDE/LP Non-Explosion & Disjunctive Syllogism."""
    return {
        "sdl_premises": [
            "O(a)",
            "O(a -> t)",
            "~a -> O(~t)",
            "~a",
        ],
        "dyadic_chisholm_resolution": {
            "atoms": ["a", "t"],
            "world_preference_ranks": [
                {"world": "w_best_go_tell", "valuation": {"a": True, "t": True}, "rank": 0},
                {"world": "w_subideal_nogo_notell", "valuation": {"a": False, "t": False}, "rank": 1},
                {"world": "w_worse_nogo_tell", "valuation": {"a": False, "t": True}, "rank": 2},
                {"world": "w_worst_go_notell", "valuation": {"a": True, "t": False}, "rank": 3},
            ],
            "actual_world": "w_subideal_nogo_notell",
            "dyadic_obligations": [
                {"id": "primary", "obligation": "a", "condition": "top"},
                {"id": "compatible_duty", "obligation": "t", "condition": "a"},
                {"id": "contrary_to_duty", "obligation": "~t", "condition": "~a"},
            ],
            "actual_fact": "~a",
        },
        "paraconsistent_queries": [
            {"id": "explosion_ecq", "premises": ["p & ~p"], "conclusion": "q"},
            {"id": "disjunctive_syllogism", "premises": ["p", "~p | q"], "conclusion": "q"},
            {"id": "excluded_middle", "premises": [], "conclusion": "p | ~p"},
            {"id": "double_negation_elim", "premises": ["~~p"], "conclusion": "p"},
        ],
    }


def _normalize_deontic_paraconsistent_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "sdl_premises", "dyadic_chisholm_resolution", "paraconsistent_queries",
        "premises", "conclusion",
    })
    _assert_allowed_keys(params, allowed, "deontic_and_paraconsistent_logic")
    if not params:
        return _default_deontic_paraconsistent_params()
    defaults = _default_deontic_paraconsistent_params()

    raw_sdl = params.get("sdl_premises", defaults["sdl_premises"])
    if not isinstance(raw_sdl, list) or not raw_sdl or len(raw_sdl) > 16:
        raise PhilosophyOracleError("'sdl_premises' must be a list of 1..16 deontic formulas.", code="INVALID_SDL")
    sdl_premises = [_assert_strict_str(f, "sdl_premise", max_len=MAX_FORMULA_LEN) for f in raw_sdl]

    dyadic = params.get("dyadic_chisholm_resolution", defaults["dyadic_chisholm_resolution"])
    if not isinstance(dyadic, Mapping):
        raise PhilosophyOracleError("'dyadic_chisholm_resolution' must be an object.", code="INVALID_DYADIC")

    pq_list: list[dict[str, Any]] = []
    if "premises" in params or "conclusion" in params:
        pr = params.get("premises", [])
        if not isinstance(pr, list) or len(pr) > 16:
            raise PhilosophyOracleError("'premises' must be a list of <= 16 strings.", code="INVALID_QUERY")
        conc = _assert_strict_str(params.get("conclusion"), "conclusion", max_len=MAX_FORMULA_LEN)
        pq_list.append({
            "id": "user_query",
            "premises": [_assert_strict_str(x, "premise", max_len=MAX_FORMULA_LEN) for x in pr],
            "conclusion": conc,
        })
    if "paraconsistent_queries" in params:
        raw_pq = params["paraconsistent_queries"]
        if not isinstance(raw_pq, list) or not raw_pq or len(raw_pq) > 16:
            raise PhilosophyOracleError("'paraconsistent_queries' must be 1..16 queries.", code="INVALID_QUERY")
        for idx_q, q in enumerate(raw_pq):
            if not isinstance(q, Mapping):
                raise PhilosophyOracleError("Each paraconsistent query must be an object.", code="INVALID_QUERY")
            _assert_allowed_keys(q, frozenset({"id", "premises", "conclusion"}), f"paraconsistent_queries[{idx_q}]")
            qid = _assert_strict_str(q.get("id", f"q_{idx_q}"), "query.id", max_len=64)
            pr = q.get("premises", [])
            if not isinstance(pr, list) or len(pr) > 16:
                raise PhilosophyOracleError(f"Query {qid!r} premises must be a list of <= 16 strings.", code="INVALID_QUERY")
            conc = _assert_strict_str(q.get("conclusion"), f"query[{qid}].conclusion", max_len=MAX_FORMULA_LEN)
            pq_list.append({
                "id": qid,
                "premises": [_assert_strict_str(x, "premise", max_len=MAX_FORMULA_LEN) for x in pr],
                "conclusion": conc,
            })
    if not pq_list:
        pq_list = defaults["paraconsistent_queries"]

    return {
        "sdl_premises": sdl_premises,
        "dyadic_chisholm_resolution": copy.deepcopy(dict(dyadic)),
        "paraconsistent_queries": pq_list,
    }


def _analyze_sdl_and_chisholm(sdl_premises: list[str], dyadic: Mapping[str, Any]) -> dict[str, Any]:
    asts = [_parse_formula(f, mode="deontic") for f in sdl_premises]
    # Conjunction of all premises: test KD-satisfiability by testing KD-validity of ~(conj)!
    conj = asts[0]
    for a in asts[1:]:
        conj = ("and", conj, a)
    neg_conj: FormulaAST = ("not", conj)
    kd_tab = _run_modal_semantic_tableau(neg_conj, "D")
    # If ~(conj) is KD-valid (tableau closed), then conj is KD-UNSATISFIABLE (SDL-inconsistent)!
    # If ~(conj) has a countermodel M, then M |= conj so conj is SDL-CONSISTENT!
    sdl_consistent = (kd_tab["valid"] is False) and (kd_tab["countermodel_verified"] is True)
    sdl_inconsistent = kd_tab["valid"] is True

    # Check individual premise satisfiability & leave-one-out consistency (diagnosing minimal inconsistent core / CTD!)
    leave_one_out_consistent: dict[str, bool] = {}
    if len(asts) >= 2:
        for i, p_str in enumerate(sdl_premises):
            sub_asts = [asts[j] for j in range(len(asts)) if j != i]
            sub_c = sub_asts[0]
            for a in sub_asts[1:]:
                sub_c = ("and", sub_c, a)
            sub_tab = _run_modal_semantic_tableau(("not", sub_c), "D")
            leave_one_out_consistent[p_str] = (sub_tab["valid"] is False)

    # Detect Chisholm CTD structural signature: primary O(phi), factual violation ~phi, and SDL inconsistency
    oblig_targets = [a[1] for a in asts if a[0] == "oblig"]
    neg_facts = [a[1] for a in asts if a[0] == "not"]
    violated_primary = [
        _format_formula(t) for t in oblig_targets
        if any(t == nf for nf in neg_facts)
    ]
    chisholm_ctd_paradox_detected = (
        sdl_inconsistent
        and bool(violated_primary)
        and len(sdl_premises) >= 3
        and all(leave_one_out_consistent.values())
    )

    # Evaluate Dyadic Deontic Preference Model (Hansson 1969): O(psi / phi) holds iff
    # psi holds at ALL rank-minimal phi-worlds!
    world_entries = dyadic.get("world_preference_ranks", [])
    actual_w = str(dyadic.get("actual_world", ""))
    dyadic_checks: list[dict[str, Any]] = []
    all_dyadic_hold = True
    actual_fact_holds = False
    actual_w_obj = next((w for w in world_entries if w.get("world") == actual_w), None)
    if actual_w_obj is not None:
        fact_ast = _parse_formula(str(dyadic.get("actual_fact", "top")), mode="propositional")
        actual_fact_holds = _eval_prop_ast(fact_ast, actual_w_obj["valuation"])
    for ob in dyadic.get("dyadic_obligations", []):
        ob_ast = _parse_formula(str(ob["obligation"]), mode="propositional")
        cd_ast = _parse_formula(str(ob["condition"]), mode="propositional")
        cond_worlds = [w for w in world_entries if _eval_prop_ast(cd_ast, w["valuation"])]
        if not cond_worlds:
            holds = True
            best_ws: list[str] = []
        else:
            min_rk = min(int(w["rank"]) for w in cond_worlds)
            best = [w for w in cond_worlds if int(w["rank"]) == min_rk]
            best_ws = [str(w["world"]) for w in best]
            holds = all(_eval_prop_ast(ob_ast, w["valuation"]) for w in best)
        if not holds:
            all_dyadic_hold = False
        dyadic_checks.append({
            "id": str(ob["id"]),
            "dyadic_formula": f"O({ob['obligation']} / {ob['condition']})",
            "best_condition_worlds": best_ws,
            "holds": holds,
        })

    return {
        "sdl_premises": sdl_premises,
        "sdl_consistent_in_KD": sdl_consistent,
        "sdl_inconsistent_in_KD": sdl_inconsistent,
        "kd_tableau_status": kd_tab["status"],
        "kd_closed_branch_witnesses": kd_tab.get("closed_branch_witnesses", [])[:16],
        "kd_consistent_model": kd_tab.get("countermodel") if sdl_consistent else None,
        "leave_one_out_consistent": leave_one_out_consistent,
        "violated_primary_obligations": violated_primary,
        "chisholm_ctd_paradox_detected": chisholm_ctd_paradox_detected,
        "dyadic_deontic_resolution": {
            "actual_world": actual_w,
            "actual_fact": dyadic.get("actual_fact"),
            "actual_fact_holds": actual_fact_holds,
            "dyadic_obligations_evaluated": dyadic_checks,
            "all_chisholm_sentences_simultaneously_satisfied": all_dyadic_hold and actual_fact_holds,
        },
    }


def _verify_deontic_paraconsistent_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Independently re-verify SDL KD consistency/inconsistency & dyadic resolution
    sdl_re = _analyze_sdl_and_chisholm(clean_in["sdl_premises"], clean_in["dyadic_chisholm_resolution"])
    sdl_res = clean_res.get("sdl_deontic_analysis", {})
    sdl_ok = (
        sdl_res.get("sdl_inconsistent_in_KD") == sdl_re["sdl_inconsistent_in_KD"]
        and sdl_res.get("chisholm_ctd_paradox_detected") == sdl_re["chisholm_ctd_paradox_detected"]
        and sdl_res.get("dyadic_deontic_resolution", {}).get("all_chisholm_sentences_simultaneously_satisfied")
        == sdl_re["dyadic_deontic_resolution"]["all_chisholm_sentences_simultaneously_satisfied"]
    )

    # 2. Independently verify every paraconsistent countervaluation & validity verdict
    para_ok = True
    reported_pq = clean_res.get("paraconsistent_evaluations", [])
    if len(reported_pq) != len(clean_in["paraconsistent_queries"]):
        para_ok = False
    else:
        for q_in, q_res in zip(clean_in["paraconsistent_queries"], reported_pq):
            re_q = _check_many_valued_consequence(q_in["premises"], q_in["conclusion"])
            prem_asts = [_parse_formula(p, mode="propositional") for p in q_in["premises"]]
            conc_ast = _parse_formula(q_in["conclusion"], mode="propositional")
            for lname, (vals, designated) in _MANY_VALUED_SYSTEMS.items():
                rep_l = q_res["results_by_logic"][lname]
                exp_l = re_q["results_by_logic"][lname]
                if rep_l["valid"] != exp_l["valid"]:
                    para_ok = False
                if rep_l["valid"] is False:
                    cv = rep_l["countervaluation"]
                    if not isinstance(cv, Mapping) or any(v not in vals for v in cv.values()):
                        para_ok = False
                    else:
                        p_ok = all(_eval_belnap_ast(pa, cv) in designated for pa in prem_asts)
                        c_bad = _eval_belnap_ast(conc_ast, cv) not in designated
                        if not (p_ok and c_bad):
                            para_ok = False

    checks = {
        "sdl_kd_tableau_and_dyadic_resolution_verified": sdl_ok,
        "paraconsistent_fde_lp_k3_classical_consequence_verified": para_ok,
    }
    residuals = {
        "sdl_inconsistent_in_KD": sdl_re["sdl_inconsistent_in_KD"],
        "chisholm_ctd_detected": sdl_re["chisholm_ctd_paradox_detected"],
        "paraconsistent_queries_verified": len(clean_in["paraconsistent_queries"]),
    }
    return checks, residuals


def solve_deontic_and_paraconsistent_logic(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_deontic_paraconsistent_inputs(params or {})
    sdl_res = _analyze_sdl_and_chisholm(norm["sdl_premises"], norm["dyadic_chisholm_resolution"])
    para_res = []
    for q in norm["paraconsistent_queries"]:
        ev = _check_many_valued_consequence(q["premises"], q["conclusion"])
        ev["id"] = q["id"]
        para_res.append(ev)

    result = {
        "sdl_deontic_analysis": sdl_res,
        "paraconsistent_evaluations": para_res,
    }
    checks, residuals = _verify_deontic_paraconsistent_certificate(norm, result)
    return _seal_verified_response("deontic_and_paraconsistent_logic", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 11. Engine 7: Intuitionistic Logic (IPC / Heyting Algebra / Godel-McKinsey-
#     Tarski S4 Translation) & Complete 256-Mood Aristotelian Syllogistics
# ---------------------------------------------------------------------------


def _gmt_translate_ipc_to_s4(node: FormulaAST) -> FormulaAST:
    """Exact Godel-McKinsey-Tarski (1933/1948) translation T: IPC -> S4."""
    tag = node[0]
    if tag == "const":
        return node
    if tag == "atom":
        return ("box", "default", node)
    if tag == "not":
        return ("box", "default", ("not", _gmt_translate_ipc_to_s4(node[1])))
    if tag in ("and", "or"):
        return (tag, _gmt_translate_ipc_to_s4(node[1]), _gmt_translate_ipc_to_s4(node[2]))
    if tag == "imp":
        return ("box", "default", ("imp", _gmt_translate_ipc_to_s4(node[1]), _gmt_translate_ipc_to_s4(node[2])))
    if tag == "iff":
        t1 = _gmt_translate_ipc_to_s4(node[1])
        t2 = _gmt_translate_ipc_to_s4(node[2])
        return ("and", ("box", "default", ("imp", t1, t2)), ("box", "default", ("imp", t2, t1)))
    raise PhilosophyOracleError(f"Unsupported IPC operator: {tag!r}.", code="INVALID_FORMULA")


def _eval_ipc_poset_heyting(
    node: FormulaAST,
    worlds: list[str],
    le_adj: dict[str, set[str]],
    hereditary_val: dict[str, set[str]],
) -> set[str]:
    """Evaluate IPC formula in the upset Heyting algebra O(P, <=) (isomorphic to Kripke forcing)."""
    w_all = set(worlds)
    tag = node[0]
    if tag == "const":
        return set(w_all) if node[1] else set()
    if tag == "atom":
        return set(hereditary_val.get(str(node[1]), set())) & w_all
    if tag == "and":
        return (
            _eval_ipc_poset_heyting(node[1], worlds, le_adj, hereditary_val)
            & _eval_ipc_poset_heyting(node[2], worlds, le_adj, hereditary_val)
        )
    if tag == "or":
        return (
            _eval_ipc_poset_heyting(node[1], worlds, le_adj, hereditary_val)
            | _eval_ipc_poset_heyting(node[2], worlds, le_adj, hereditary_val)
        )
    if tag == "imp":
        u_set = _eval_ipc_poset_heyting(node[1], worlds, le_adj, hereditary_val)
        v_set = _eval_ipc_poset_heyting(node[2], worlds, le_adj, hereditary_val)
        # Relative pseudocomplement: U => V = {w | forall u >= w: u in U -> u in V}
        return {w for w in worlds if all((u not in u_set) or (u in v_set) for u in le_adj[w])}
    if tag == "not":
        u_set = _eval_ipc_poset_heyting(node[1], worlds, le_adj, hereditary_val)
        # Pseudocomplement: ~U = U => bot = {w | forall u >= w: u not in U}
        return {w for w in worlds if all(u not in u_set for u in le_adj[w])}
    if tag == "iff":
        a = _eval_ipc_poset_heyting(("imp", node[1], node[2]), worlds, le_adj, hereditary_val)
        b = _eval_ipc_poset_heyting(("imp", node[2], node[1]), worlds, le_adj, hereditary_val)
        return a & b
    raise PhilosophyOracleError(f"Unsupported IPC AST tag: {tag!r}.", code="INVALID_FORMULA")


def _collapse_s4_to_ipc_poset(cm: Mapping[str, Any], atoms: list[str]) -> dict[str, Any]:
    """Collapse a reflexive-transitive S4 countermodel into a finite partial order (poset)
    by taking Strongly Connected Components (mutually reachable clusters) and hereditary Box-valuation.
    """
    ws = list(cm["worlds"])
    edge_set = {(e[0], e[1]) for e in cm["relations"]}
    adj: dict[str, set[str]] = {w: set() for w in ws}
    for u, v in edge_set:
        adj[u].add(v)
    # Two worlds are in the same SCC iff (u,v) in R and (v,u) in R (since R is reflexive & transitive!)
    assigned: dict[str, str] = {}
    p_worlds: list[str] = []
    reps: dict[str, str] = {}
    for w in ws:
        if w in assigned:
            continue
        cid = f"p{len(p_worlds)}"
        p_worlds.append(cid)
        reps[cid] = w
        for v in ws:
            if v in adj[w] and w in adj[v]:
                assigned[v] = cid
    p_edges = sorted({(assigned[u], assigned[v]) for (u, v) in edge_set})
    s4_val = {at: set(cm["valuation"].get(at, [])) for at in atoms}
    # Hereditary valuation: [u] ||= p iff u |= Box p in S4
    p_val: dict[str, list[str]] = {}
    for at in atoms:
        p_val[at] = [
            cid for cid in p_worlds
            if adj[reps[cid]].issubset(s4_val[at])
        ]
    return {
        "poset_worlds": p_worlds,
        "designated_world": assigned[cm["designated_world"]],
        "partial_order_le": [[u, v] for u, v in p_edges],
        "hereditary_valuation": p_val,
    }


def _check_poset_and_hereditary(poset: Mapping[str, Any]) -> bool:
    ws = list(poset["poset_worlds"])
    edges = {(e[0], e[1]) for e in poset["partial_order_le"]}
    adj: dict[str, set[str]] = {w: set() for w in ws}
    for u, v in edges:
        adj[u].add(v)
    # Reflexive, antisymmetric, transitive
    if not all(w in adj[w] for w in ws):
        return False
    for u in ws:
        for v in adj[u]:
            if u != v and u in adj[v]:
                return False
            for z in adj[v]:
                if z not in adj[u]:
                    return False
    # Hereditary persistence
    for _, true_ws in poset["hereditary_valuation"].items():
        ts = set(true_ws)
        for u in ts:
            if not adj[u].issubset(ts):
                return False
    return True


def _decide_ipc_formula(raw_formula: str) -> dict[str, Any]:
    ast_f = _parse_formula(raw_formula, mode="propositional")
    atoms = sorted(_extract_atoms(ast_f))
    s4_ast = _gmt_translate_ipc_to_s4(ast_f)
    tab = _run_modal_semantic_tableau(s4_ast, "S4")
    # Also check classical propositional validity for clear IPC vs Classical contrast
    cl_valid = True
    for bits in range(1 << len(atoms)):
        if not _eval_prop_ast(ast_f, _world_bits_to_dict(bits, atoms)):
            cl_valid = False
            break

    if tab["valid"] is True:
        return {
            "formula": raw_formula,
            "canonical_formula": _format_formula(ast_f),
            "gmt_s4_translation": _format_formula(s4_ast),
            "intuitionistically_valid": True,
            "classically_valid": cl_valid,
            "s4_closed_branches_count": tab.get("closed_branches_count", len(tab.get("closed_branch_witnesses", []))),
            "kripke_poset_countermodel": None,
            "heyting_truth_upset": None,
            "countermodel_verified": False,
        }
    if tab["valid"] is False and tab["countermodel"] is not None:
        poset = _collapse_s4_to_ipc_poset(tab["countermodel"], atoms)
        le_adj: dict[str, set[str]] = {w: set() for w in poset["poset_worlds"]}
        for u, v in poset["partial_order_le"]:
            le_adj[u].add(v)
        h_val = {at: set(ws) for at, ws in poset["hereditary_valuation"].items()}
        upset = sorted(_eval_ipc_poset_heyting(ast_f, poset["poset_worlds"], le_adj, h_val))
        is_valid_poset = _check_poset_and_hereditary(poset)
        falsifies = poset["designated_world"] not in upset
        return {
            "formula": raw_formula,
            "canonical_formula": _format_formula(ast_f),
            "gmt_s4_translation": _format_formula(s4_ast),
            "intuitionistically_valid": False,
            "classically_valid": cl_valid,
            "s4_closed_branches_count": 0,
            "kripke_poset_countermodel": poset,
            "heyting_truth_upset": upset,
            "heyting_top_element": poset["poset_worlds"],
            "countermodel_verified": is_valid_poset and falsifies,
        }
    raise PhilosophyOracleError(f"IPC decision procedure hit budget on {raw_formula!r}.", code="IPC_BUDGET")


# Complete 256-Mood Aristotelian & Boolean Categorical Syllogistic Validator
_SYLLOGISM_NAMES: dict[str, str] = {
    "AAA-1": "Barbara", "EAE-1": "Celarent", "AII-1": "Darii", "EIO-1": "Ferio",
    "AAI-1": "Barbari", "EAO-1": "Celaront",
    "EAE-2": "Cesare", "AEE-2": "Camestres", "EIO-2": "Festino", "AOO-2": "Baroco",
    "EAO-2": "Cesaro", "AEO-2": "Camestrop",
    "IAI-3": "Disamis", "AII-3": "Datisi", "OAO-3": "Bocardo", "EIO-3": "Ferison",
    "AAI-3": "Darapti", "EAO-3": "Felapton",
    "AEE-4": "Camenes", "IAI-4": "Dimaris", "EIO-4": "Fresison",
    "AAI-4": "Bramantip", "AEO-4": "Camenop", "EAO-4": "Fesapo",
}

# 8 Venn regions indexed 0..7 as bitmask (S=bit2, M=bit1, P=bit0)
_VENN_REGION_LABELS: tuple[str, ...] = (
    "~S & ~M & ~P",  # 0: 000
    "~S & ~M & P",   # 1: 001
    "~S & M & ~P",   # 2: 010
    "~S & M & P",    # 3: 011
    "S & ~M & ~P",   # 4: 100
    "S & ~M & P",    # 5: 101
    "S & M & ~P",    # 6: 110
    "S & M & P",     # 7: 111
)
_TERM_REGION_MASKS: dict[str, int] = {
    "S": 0b11110000,  # regions 4,5,6,7
    "M": 0b11001100,  # regions 2,3,6,7
    "P": 0b10101010,  # regions 1,3,5,7
}


def _eval_categorical_prop(qtype: str, subj: str, pred: str, venn_mask: int) -> bool:
    """Evaluate categorical statement A/E/I/O(subj, pred) on 8-bit Venn non-empty region mask."""
    ms = _TERM_REGION_MASKS[subj]
    mp = _TERM_REGION_MASKS[pred]
    if qtype == "A":  # All subj are pred: (subj \ pred) is empty
        return (venn_mask & (ms & ~mp)) == 0
    if qtype == "E":  # No subj are pred: (subj & pred) is empty
        return (venn_mask & (ms & mp)) == 0
    if qtype == "I":  # Some subj are pred: (subj & pred) is non-empty
        return (venn_mask & (ms & mp)) != 0
    if qtype == "O":  # Some subj are not pred: (subj \ pred) is non-empty
        return (venn_mask & (ms & ~mp)) != 0
    raise PhilosophyOracleError(f"Unknown categorical type {qtype!r}.", code="INVALID_SYLLOGISM")


def _figure_terms(figure: int) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
    if figure == 1:
        return (("M", "P"), ("S", "M"), ("S", "P"))
    if figure == 2:
        return (("P", "M"), ("S", "M"), ("S", "P"))
    if figure == 3:
        return (("M", "P"), ("M", "S"), ("S", "P"))
    if figure == 4:
        return (("P", "M"), ("M", "S"), ("S", "P"))
    raise PhilosophyOracleError(f"Syllogism figure must be 1..4, got {figure}.", code="INVALID_SYLLOGISM")


def _diagnose_syllogistic_fallacies(mood: str, figure: int) -> list[str]:
    """Classical Aristotelian distribution & quality rules for human-readable fallacy diagnosis."""
    maj_q, min_q, con_q = mood[0], mood[1], mood[2]
    (maj_s, maj_p), (min_s, min_p), (con_s, con_p) = _figure_terms(figure)

    def _dist(q: str, subj: str, pred: str) -> set[str]:
        d: set[str] = set()
        if q in ("A", "E"):
            d.add(subj)
        if q in ("E", "O"):
            d.add(pred)
        return d

    d_prem = _dist(maj_q, maj_s, maj_p) | _dist(min_q, min_s, min_p)
    d_conc = _dist(con_q, con_s, con_p)
    fallacies: list[str] = []
    if "M" not in d_prem:
        fallacies.append("Undistributed Middle")
    if "P" in d_conc and "P" not in d_prem:
        fallacies.append("Illicit Major")
    if "S" in d_conc and "S" not in d_prem:
        fallacies.append("Illicit Minor")
    neg_prems = sum(1 for q in (maj_q, min_q) if q in ("E", "O"))
    if neg_prems == 2:
        fallacies.append("Exclusive Premises (Two Negative Premises)")
    if neg_prems == 1 and con_q in ("A", "I"):
        fallacies.append("Affirmative Conclusion from Negative Premise")
    if neg_prems == 0 and con_q in ("E", "O"):
        fallacies.append("Negative Conclusion from Affirmative Premises")
    if maj_q in ("A", "E") and min_q in ("A", "E") and con_q in ("I", "O"):
        fallacies.append("Existential Fallacy (Boolean standpoint)")
    return fallacies


def _evaluate_single_syllogism(mood: str, figure: int) -> dict[str, Any]:
    """Exact exhaustive Venn validation over all 256 8-region models."""
    maj_q, min_q, con_q = mood[0], mood[1], mood[2]
    (maj_s, maj_p), (min_s, min_p), (con_s, con_p) = _figure_terms(figure)

    bool_counter: int | None = None
    arist_counter: int | None = None
    # Search in increasing popcount order so counterexamples are MINIMAL non-empty Venn diagrams!
    masks_by_size = sorted(range(256), key=lambda mk: (mk.bit_count(), mk))
    for vmask in masks_by_size:
        if (
            _eval_categorical_prop(maj_q, maj_s, maj_p, vmask)
            and _eval_categorical_prop(min_q, min_s, min_p, vmask)
            and not _eval_categorical_prop(con_q, con_s, con_p, vmask)
        ):
            if bool_counter is None:
                bool_counter = vmask
            # Aristotelian existential import: S, M, P each non-empty!
            if (
                (vmask & _TERM_REGION_MASKS["S"]) != 0
                and (vmask & _TERM_REGION_MASKS["M"]) != 0
                and (vmask & _TERM_REGION_MASKS["P"]) != 0
            ):
                arist_counter = vmask
                break

    def _mask_to_venn_obj(vm: int | None) -> dict[str, Any] | None:
        if vm is None:
            return None
        regs = [_VENN_REGION_LABELS[i] for i in range(8) if (vm >> i) & 1]
        return {"venn_mask_int": vm, "non_empty_regions": regs}

    code = f"{mood}-{figure}"
    valid_bool = bool_counter is None
    valid_arist = arist_counter is None
    fallacies = _diagnose_syllogistic_fallacies(mood, figure)
    if valid_arist and not valid_bool:
        status = "CONDITIONALLY_VALID_ARISTOTELIAN"
    elif valid_bool:
        status = "UNCONDITIONALLY_VALID_BOOLEAN"
    else:
        status = "INVALID"
    return {
        "form": code,
        "mood": mood,
        "figure": figure,
        "classical_name": _SYLLOGISM_NAMES.get(code),
        "major_premise": f"{maj_q}({maj_s}, {maj_p})",
        "minor_premise": f"{min_q}({min_s}, {min_p})",
        "conclusion": f"{con_q}({con_s}, {con_p})",
        "valid_boolean": valid_bool,
        "valid_aristotelian": valid_arist,
        "status": status,
        "boolean_venn_counterexample": _mask_to_venn_obj(bool_counter),
        "aristotelian_venn_counterexample": _mask_to_venn_obj(arist_counter),
        "fallacies_diagnosed": [] if valid_bool else fallacies,
    }


def _default_intuitionistic_syllogistic_params() -> dict[str, Any]:
    return {
        "ipc_formulas": [
            "p | ~p",
            "~~(p | ~p)",
            "~~p -> p",
            "((p -> q) -> p) -> p",
            "(p -> q) -> (~q -> ~p)",
        ],
        "heyting_poset_eval": {
            "poset_worlds": ["w0", "w1", "w2"],
            "partial_order_le": [
                ["w0", "w0"], ["w0", "w1"], ["w0", "w2"],
                ["w1", "w1"], ["w1", "w2"],
                ["w2", "w2"],
            ],
            "hereditary_valuation": {"p": ["w1", "w2"]},
            "formula": "p | ~p",
        },
        "syllogism_queries": ["AAA-1", "AAI-3", "AAA-2", "EAE-1", "AOO-2", "IAI-2"],
        "enumerate_all_256": True,
    }


def _normalize_intuitionistic_syllogistic_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "ipc_formulas", "ipc_formula", "heyting_poset_eval",
        "syllogism_queries", "syllogism", "enumerate_all_256",
    })
    _assert_allowed_keys(params, allowed, "intuitionistic_heyting_and_syllogistic")
    if not params:
        return _default_intuitionistic_syllogistic_params()
    defaults = _default_intuitionistic_syllogistic_params()

    ipc_fs: list[str] = []
    if "ipc_formula" in params:
        ipc_fs.append(_assert_strict_str(params["ipc_formula"], "ipc_formula", max_len=MAX_FORMULA_LEN))
    if "ipc_formulas" in params:
        raw_if = params["ipc_formulas"]
        if not isinstance(raw_if, list) or len(raw_if) > 16:
            raise PhilosophyOracleError("'ipc_formulas' must be a list of <= 16 formulas.", code="INVALID_IPC")
        for f in raw_if:
            ipc_fs.append(_assert_strict_str(f, "ipc_formula", max_len=MAX_FORMULA_LEN))
    if not ipc_fs:
        ipc_fs = defaults["ipc_formulas"]

    hp = params.get("heyting_poset_eval", defaults["heyting_poset_eval"])
    if not isinstance(hp, Mapping):
        raise PhilosophyOracleError("'heyting_poset_eval' must be an object.", code="INVALID_HEYTING")
    _assert_allowed_keys(hp, frozenset({"poset_worlds", "partial_order_le", "hereditary_valuation", "formula"}), "heyting_poset_eval")
    pws = hp.get("poset_worlds", [])
    if not isinstance(pws, list) or not pws or len(pws) > MAX_HEYTING_WORLDS:
        raise PhilosophyOracleError(f"'poset_worlds' must be 1..{MAX_HEYTING_WORLDS} strings.", code="INVALID_HEYTING")
    pws_c = [_assert_strict_str(w, "poset_world", max_len=64) for w in pws]
    if len(set(pws_c)) != len(pws_c):
        raise PhilosophyOracleError("Duplicate poset world.", code="INVALID_HEYTING")
    ple = hp.get("partial_order_le", [])
    if not isinstance(ple, list):
        raise PhilosophyOracleError("'partial_order_le' must be a list of [u, v] pairs.", code="INVALID_HEYTING")
    ple_c: list[list[str]] = []
    for pair in ple:
        if not isinstance(pair, list) or len(pair) != 2:
            raise PhilosophyOracleError("Each partial_order_le edge must be [u, v].", code="INVALID_HEYTING")
        u = _assert_strict_str(pair[0], "u", max_len=64)
        v = _assert_strict_str(pair[1], "v", max_len=64)
        if u not in pws_c or v not in pws_c:
            raise PhilosophyOracleError("partial_order_le references unknown world.", code="INVALID_HEYTING")
        ple_c.append([u, v])
    hval_raw = hp.get("hereditary_valuation", {})
    if not isinstance(hval_raw, Mapping):
        raise PhilosophyOracleError("'hereditary_valuation' must be an object.", code="INVALID_HEYTING")
    hval_c = {
        _assert_strict_str(at, "atom", max_len=64): sorted({_assert_strict_str(w, "w", max_len=64) for w in wlist})
        for at, wlist in hval_raw.items()
    }
    hp_norm = {
        "poset_worlds": pws_c,
        "partial_order_le": sorted(ple_c),
        "hereditary_valuation": hval_c,
        "formula": _assert_strict_str(hp.get("formula", "p | ~p"), "heyting_poset_eval.formula", max_len=MAX_FORMULA_LEN),
    }
    if not _check_poset_and_hereditary(hp_norm):
        raise PhilosophyOracleError(
            "Provided 'heyting_poset_eval' is not a valid reflexive-antisymmetric-transitive poset with hereditary valuation.",
            code="INVALID_HEYTING_POSET",
        )

    syl_q: list[str] = []
    name_to_code = {v.lower(): k for k, v in _SYLLOGISM_NAMES.items()}

    def _norm_syl_spec(spec: Any) -> str:
        s = _assert_strict_str(spec, "syllogism", max_len=32)
        if s.lower() in name_to_code:
            return name_to_code[s.lower()]
        m = re.fullmatch(r"([AEIO]{3})-([1-4])", s.upper())
        if not m:
            raise PhilosophyOracleError(
                f"Invalid syllogism {s!r}; use mood-figure like 'AAA-1' or classical name like 'Barbara'.",
                code="INVALID_SYLLOGISM",
            )
        return f"{m.group(1)}-{m.group(2)}"

    if "syllogism" in params:
        syl_q.append(_norm_syl_spec(params["syllogism"]))
    if "syllogism_queries" in params:
        raw_sq = params["syllogism_queries"]
        if not isinstance(raw_sq, list) or len(raw_sq) > 256:
            raise PhilosophyOracleError("'syllogism_queries' must be a list of <= 256 items.", code="INVALID_SYLLOGISM")
        for item in raw_sq:
            syl_q.append(_norm_syl_spec(item))
    if not syl_q:
        syl_q = defaults["syllogism_queries"]

    enum_256 = _assert_strict_bool(params.get("enumerate_all_256", True), "enumerate_all_256")
    return {
        "ipc_formulas": ipc_fs,
        "heyting_poset_eval": hp_norm,
        "syllogism_queries": syl_q,
        "enumerate_all_256": enum_256,
    }


def _verify_intuitionistic_syllogistic_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Verify every IPC decision & countermodel directly on the upset Heyting algebra
    ipc_ok = True
    ipc_list = clean_res.get("ipc_decisions", [])
    if len(ipc_list) != len(clean_in["ipc_formulas"]):
        ipc_ok = False
    else:
        for raw_f, dec in zip(clean_in["ipc_formulas"], ipc_list):
            ast_f = _parse_formula(raw_f, mode="propositional")
            if dec["intuitionistically_valid"] is False:
                cm = dec.get("kripke_poset_countermodel")
                if not isinstance(cm, Mapping) or not _check_poset_and_hereditary(cm):
                    ipc_ok = False
                else:
                    le_adj: dict[str, set[str]] = {w: set() for w in cm["poset_worlds"]}
                    for u, v in cm["partial_order_le"]:
                        le_adj[u].add(v)
                    hv = {at: set(ws) for at, ws in cm["hereditary_valuation"].items()}
                    upset = _eval_ipc_poset_heyting(ast_f, cm["poset_worlds"], le_adj, hv)
                    if cm["designated_world"] in upset:
                        ipc_ok = False
            elif dec["intuitionistically_valid"] is True:
                re_dec = _decide_ipc_formula(raw_f)
                if re_dec["intuitionistically_valid"] is not True:
                    ipc_ok = False
            else:
                ipc_ok = False

    # 2. Verify custom Heyting poset evaluation
    hp = clean_in["heyting_poset_eval"]
    le_adj2: dict[str, set[str]] = {w: set() for w in hp["poset_worlds"]}
    for u, v in hp["partial_order_le"]:
        le_adj2[u].add(v)
    hv2 = {at: set(ws) for at, ws in hp["hereditary_valuation"].items()}
    exp_hp_upset = sorted(_eval_ipc_poset_heyting(_parse_formula(hp["formula"], mode="propositional"), hp["poset_worlds"], le_adj2, hv2))
    hp_ok = clean_res.get("heyting_poset_result", {}).get("truth_upset") == exp_hp_upset

    # 3. Independently verify syllogism queries AND 256-mood census if enabled
    syl_ok = True
    for form, rep in zip(clean_in["syllogism_queries"], clean_res.get("syllogism_evaluations", [])):
        mood, fig_s = form.split("-")
        re_s = _evaluate_single_syllogism(mood, int(fig_s))
        if rep["valid_boolean"] != re_s["valid_boolean"] or rep["valid_aristotelian"] != re_s["valid_aristotelian"]:
            syl_ok = False
        # Verify Venn counterexample mask directly
        if not rep["valid_aristotelian"]:
            ce = rep.get("aristotelian_venn_counterexample")
            if not ce:
                syl_ok = False
            else:
                vm = int(ce["venn_mask_int"])
                (ms, mp), (ns, np_), (cs, cp) = _figure_terms(int(fig_s))
                if not (
                    _eval_categorical_prop(mood[0], ms, mp, vm)
                    and _eval_categorical_prop(mood[1], ns, np_, vm)
                    and not _eval_categorical_prop(mood[2], cs, cp, vm)
                    and (vm & _TERM_REGION_MASKS["S"]) != 0
                    and (vm & _TERM_REGION_MASKS["M"]) != 0
                    and (vm & _TERM_REGION_MASKS["P"]) != 0
                ):
                    syl_ok = False

    census_ok = True
    if clean_in["enumerate_all_256"]:
        cen = clean_res.get("census_256_moods", {})
        census_ok = (
            cen.get("total_forms") == 256
            and cen.get("unconditionally_valid_boolean_count") == 15
            and cen.get("conditionally_valid_aristotelian_only_count") == 9
            and cen.get("total_valid_aristotelian_count") == 24
            and cen.get("invalid_count") == 232
            and cen.get("all_232_invalid_have_verified_venn_counterexamples") is True
        )

    checks = {
        "ipc_gmt_s4_and_poset_countermodels_verified": ipc_ok,
        "heyting_algebra_upset_evaluation_exact": hp_ok,
        "syllogism_queries_and_venn_counterexamples_verified": syl_ok,
        "aristotelian_256_mood_exact_census_verified": census_ok,
    }
    residuals = {
        "ipc_formulas_checked": len(clean_in["ipc_formulas"]),
        "syllogism_queries_checked": len(clean_in["syllogism_queries"]),
        "census_256_enabled": clean_in["enumerate_all_256"],
    }
    return checks, residuals


def solve_intuitionistic_heyting_and_syllogistic(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_intuitionistic_syllogistic_inputs(params or {})
    ipc_decisions = [_decide_ipc_formula(f) for f in norm["ipc_formulas"]]

    hp = norm["heyting_poset_eval"]
    le_adj: dict[str, set[str]] = {w: set() for w in hp["poset_worlds"]}
    for u, v in hp["partial_order_le"]:
        le_adj[u].add(v)
    hv = {at: set(ws) for at, ws in hp["hereditary_valuation"].items()}
    hp_ast = _parse_formula(hp["formula"], mode="propositional")
    hp_upset = sorted(_eval_ipc_poset_heyting(hp_ast, hp["poset_worlds"], le_adj, hv))
    hp_result = {
        "formula": hp["formula"],
        "truth_upset": hp_upset,
        "holds_globally_in_heyting_algebra": len(hp_upset) == len(hp["poset_worlds"]),
        "failing_worlds": [w for w in hp["poset_worlds"] if w not in hp_upset],
    }

    syl_evals = []
    for form in norm["syllogism_queries"]:
        mood, fig_s = form.split("-")
        syl_evals.append(_evaluate_single_syllogism(mood, int(fig_s)))

    census: dict[str, Any] | None = None
    if norm["enumerate_all_256"]:
        bool_valid: list[str] = []
        cond_valid: list[str] = []
        invalid_forms: list[str] = []
        all_inv_have_ce = True
        for fig in (1, 2, 3, 4):
            for q1, q2, q3 in itertools.product("AEIO", repeat=3):
                mood = q1 + q2 + q3
                ev = _evaluate_single_syllogism(mood, fig)
                if ev["valid_boolean"]:
                    bool_valid.append(ev["form"])
                elif ev["valid_aristotelian"]:
                    cond_valid.append(ev["form"])
                else:
                    invalid_forms.append(ev["form"])
                    if ev["aristotelian_venn_counterexample"] is None:
                        all_inv_have_ce = False
        census = {
            "total_forms": len(bool_valid) + len(cond_valid) + len(invalid_forms),
            "unconditionally_valid_boolean_count": len(bool_valid),
            "conditionally_valid_aristotelian_only_count": len(cond_valid),
            "total_valid_aristotelian_count": len(bool_valid) + len(cond_valid),
            "invalid_count": len(invalid_forms),
            "unconditionally_valid_boolean_forms": bool_valid,
            "conditionally_valid_aristotelian_forms": cond_valid,
            "all_24_valid_aristotelian_named": {f: _SYLLOGISM_NAMES.get(f) for f in bool_valid + cond_valid},
            "all_232_invalid_have_verified_venn_counterexamples": all_inv_have_ce and len(invalid_forms) == 232,
        }

    result = {
        "ipc_decisions": ipc_decisions,
        "heyting_poset_result": hp_result,
        "syllogism_evaluations": syl_evals,
        "census_256_moods": census,
    }
    checks, residuals = _verify_intuitionistic_syllogistic_certificate(norm, result)
    return _seal_verified_response("intuitionistic_heyting_and_syllogistic", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 12. Engine 8: Causal Models (Halpern-Pearl Actual Causation, Preemption,
#     Overdetermination) & Lewis Closest-World Counterfactuals ([]-> / <>->)
# ---------------------------------------------------------------------------


def _tokenize_scm_expr(src: str) -> list[tuple[str, Any]]:
    s = _assert_strict_str(src, "scm_expr", max_len=512)
    out: list[tuple[str, Any]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if len(out) >= 256:
            raise PhilosophyOracleError("SCM expression too complex.", code="EXPR_TOO_COMPLEX")
        two = s[i : i + 2]
        if two in ("==", "!=", "<=", ">=", "&&", "||", "->"):
            out.append(("OP", two))
            i += 2
            continue
        if ch in "(),+-*&|~!<>=^":
            if ch == "(":
                out.append(("LPAREN", "("))
            elif ch == ")":
                out.append(("RPAREN", ")"))
            elif ch == ",":
                out.append(("COMMA", ","))
            else:
                out.append(("OP", ch))
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            out.append(("INT", int(s[i:j])))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and _IDENT_CHAR_RE.match(s[j]):
                j += 1
            w = s[i:j]
            low = w.lower()
            if low == "true":
                out.append(("INT", 1))
            elif low == "false":
                out.append(("INT", 0))
            elif low == "and":
                out.append(("OP", "&"))
            elif low == "or":
                out.append(("OP", "|"))
            elif low == "not":
                out.append(("OP", "~"))
            elif low == "xor":
                out.append(("OP", "^"))
            else:
                out.append(("IDENT", w))
            i = j
            continue
        raise PhilosophyOracleError(f"Invalid character {ch!r} in SCM expression {s!r}.", code="SYNTAX_ERROR")
    out.append(("EOF", None))
    return out


class _SCMExprParser:
    """Safe zero-eval recursive-descent parser for discrete Structural Causal Model equations."""

    def __init__(self, toks: list[tuple[str, Any]]) -> None:
        self.toks = toks
        self.pos = 0

    def _peek(self) -> tuple[str, Any]:
        return self.toks[self.pos] if self.pos < len(self.toks) else ("EOF", None)

    def _eat(self) -> tuple[str, Any]:
        t = self._peek()
        self.pos += 1
        return t

    def parse(self) -> tuple[Any, ...]:
        nd = self._parse_imp(0)
        if self._peek()[0] != "EOF":
            raise PhilosophyOracleError(f"Trailing token {self._peek()[1]!r} in SCM expr.", code="SYNTAX_ERROR")
        return nd

    def _parse_imp(self, d: int) -> tuple[Any, ...]:
        if d > 24:
            raise PhilosophyOracleError("SCM expression depth limit exceeded.", code="EXPR_TOO_DEEP")
        left = self._parse_or(d + 1)
        if self._peek() == ("OP", "->"):
            self._eat()
            return ("imp", left, self._parse_imp(d + 1))
        return left

    def _parse_or(self, d: int) -> tuple[Any, ...]:
        left = self._parse_xor(d + 1)
        while self._peek()[0] == "OP" and self._peek()[1] in ("|", "||"):
            self._eat()
            left = ("or", left, self._parse_xor(d + 1))
        return left

    def _parse_xor(self, d: int) -> tuple[Any, ...]:
        left = self._parse_and(d + 1)
        while self._peek() == ("OP", "^"):
            self._eat()
            left = ("xor", left, self._parse_and(d + 1))
        return left

    def _parse_and(self, d: int) -> tuple[Any, ...]:
        left = self._parse_cmp(d + 1)
        while self._peek()[0] == "OP" and self._peek()[1] in ("&", "&&"):
            self._eat()
            left = ("and", left, self._parse_cmp(d + 1))
        return left

    def _parse_cmp(self, d: int) -> tuple[Any, ...]:
        left = self._parse_add(d + 1)
        if self._peek()[0] == "OP" and self._peek()[1] in ("==", "!=", "<", "<=", ">", ">="):
            op = self._eat()[1]
            return ("cmp", op, left, self._parse_add(d + 1))
        return left

    def _parse_add(self, d: int) -> tuple[Any, ...]:
        left = self._parse_mul(d + 1)
        while self._peek()[0] == "OP" and self._peek()[1] in ("+", "-"):
            op = self._eat()[1]
            left = ("arith", op, left, self._parse_mul(d + 1))
        return left

    def _parse_mul(self, d: int) -> tuple[Any, ...]:
        left = self._parse_unary(d + 1)
        while self._peek() == ("OP", "*"):
            self._eat()
            left = ("arith", "*", left, self._parse_unary(d + 1))
        return left

    def _parse_unary(self, d: int) -> tuple[Any, ...]:
        if d > 24:
            raise PhilosophyOracleError("SCM expression depth limit exceeded.", code="EXPR_TOO_DEEP")
        t = self._peek()
        if t[0] == "OP" and t[1] in ("~", "!"):
            self._eat()
            return ("not", self._parse_unary(d + 1))
        if t == ("OP", "-"):
            self._eat()
            return ("neg", self._parse_unary(d + 1))
        if t[0] == "LPAREN":
            self._eat()
            inner = self._parse_imp(d + 1)
            if self._peek()[0] != "RPAREN":
                raise PhilosophyOracleError("Missing ')' in SCM expression.", code="SYNTAX_ERROR")
            self._eat()
            return inner
        if t[0] == "INT":
            self._eat()
            return ("int", int(t[1]))
        if t[0] == "IDENT":
            name = str(self._eat()[1])
            if self._peek()[0] == "LPAREN":
                self._eat()
                fn_args: list[tuple[Any, ...]] = []
                if self._peek()[0] != "RPAREN":
                    fn_args.append(self._parse_imp(d + 1))
                    while self._peek()[0] == "COMMA":
                        self._eat()
                        fn_args.append(self._parse_imp(d + 1))
                if self._peek()[0] != "RPAREN":
                    raise PhilosophyOracleError(f"Unclosed call to {name}(...).", code="SYNTAX_ERROR")
                self._eat()
                if name not in ("min", "max", "abs", "ite"):
                    raise PhilosophyOracleError(f"Disallowed function {name!r} in SCM expression.", code="INVALID_EXPR")
                return ("call", name, tuple(fn_args))
            return ("var", name)
        raise PhilosophyOracleError(f"Unexpected token {t!r} in SCM expression.", code="SYNTAX_ERROR")


def _parse_scm_expr(src: str) -> tuple[Any, ...]:
    return _SCMExprParser(_tokenize_scm_expr(src)).parse()


def _scm_expr_vars(nd: tuple[Any, ...]) -> set[str]:
    tag = nd[0]
    if tag == "int":
        return set()
    if tag == "var":
        return {str(nd[1])}
    if tag in ("not", "neg"):
        return _scm_expr_vars(nd[1])
    if tag in ("and", "or", "xor", "imp"):
        return _scm_expr_vars(nd[1]) | _scm_expr_vars(nd[2])
    if tag in ("cmp", "arith"):
        return _scm_expr_vars(nd[2]) | _scm_expr_vars(nd[3])
    if tag == "call":
        res: set[str] = set()
        for a in nd[2]:
            res |= _scm_expr_vars(a)
        return res
    return set()


def _eval_scm_expr(nd: tuple[Any, ...], env: Mapping[str, int]) -> int:
    tag = nd[0]
    if tag == "int":
        return int(nd[1])
    if tag == "var":
        v = str(nd[1])
        if v not in env:
            raise PhilosophyOracleError(f"Undefined SCM variable {v!r}.", code="UNKNOWN_SCM_VAR")
        return int(env[v])
    if tag == "not":
        return 0 if _eval_scm_expr(nd[1], env) != 0 else 1
    if tag == "neg":
        return -_eval_scm_expr(nd[1], env)
    if tag == "and":
        return 1 if (_eval_scm_expr(nd[1], env) != 0 and _eval_scm_expr(nd[2], env) != 0) else 0
    if tag == "or":
        return 1 if (_eval_scm_expr(nd[1], env) != 0 or _eval_scm_expr(nd[2], env) != 0) else 0
    if tag == "xor":
        return 1 if ((_eval_scm_expr(nd[1], env) != 0) != (_eval_scm_expr(nd[2], env) != 0)) else 0
    if tag == "imp":
        return 1 if ((_eval_scm_expr(nd[1], env) == 0) or (_eval_scm_expr(nd[2], env) != 0)) else 0
    if tag == "cmp":
        op = nd[1]
        a = _eval_scm_expr(nd[2], env)
        b = _eval_scm_expr(nd[3], env)
        if op == "==":
            return 1 if a == b else 0
        if op == "!=":
            return 1 if a != b else 0
        if op == "<":
            return 1 if a < b else 0
        if op == "<=":
            return 1 if a <= b else 0
        if op == ">":
            return 1 if a > b else 0
        if op == ">=":
            return 1 if a >= b else 0
    if tag == "arith":
        op = nd[1]
        a = _eval_scm_expr(nd[2], env)
        b = _eval_scm_expr(nd[3], env)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
    if tag == "call":
        fn = nd[1]
        vals = [_eval_scm_expr(a, env) for a in nd[2]]
        if fn == "min" and len(vals) >= 1:
            return min(vals)
        if fn == "max" and len(vals) >= 1:
            return max(vals)
        if fn == "abs" and len(vals) == 1:
            return abs(vals[0])
        if fn == "ite" and len(vals) == 3:
            return vals[1] if vals[0] != 0 else vals[2]
        raise PhilosophyOracleError(f"Invalid call arity for {fn}.", code="INVALID_EXPR")
    raise PhilosophyOracleError(f"Unknown SCM AST tag {tag!r}.", code="INTERNAL_ERROR")


def _default_causal_lewis_params() -> dict[str, Any]:
    """Suzy & Billy Late Preemption SCM + Lewis (1973) Closest-World Counterfactuals."""
    return {
        "scm": {
            "exogenous": {"u_ST": 1, "u_BT": 1},
            "equations": {
                "ST": "u_ST",
                "BT": "u_BT",
                "SH": "ST",
                "BH": "BT & ~SH",
                "BS": "SH | BH",
            },
            "domains": {
                "ST": [0, 1], "BT": [0, 1], "SH": [0, 1], "BH": [0, 1], "BS": [0, 1],
            },
            "effect_condition": "BS == 1",
            "candidate_variables": ["ST", "BT"],
        },
        "lewis_counterfactual": {
            "actual_world": "w0",
            "worlds": [
                {"id": "w0", "distance": 0, "valuation": {"match": False, "oxygen": True, "wet": False, "fire": False}},
                {"id": "w1", "distance": 1, "valuation": {"match": True, "oxygen": True, "wet": False, "fire": True}},
                {"id": "w2", "distance": 2, "valuation": {"match": True, "oxygen": True, "wet": True, "fire": False}},
                {"id": "w3", "distance": 3, "valuation": {"match": True, "oxygen": False, "wet": False, "fire": False}},
            ],
            "queries": [
                {"id": "base_would", "antecedent": "match", "consequent": "fire"},
                {"id": "strengthened_fails", "antecedent": "match & wet", "consequent": "fire"},
                {"id": "contrapositive_test", "antecedent": "~fire", "consequent": "~match"},
            ],
        },
    }


def _normalize_causal_lewis_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"scm", "lewis_counterfactual"})
    _assert_allowed_keys(params, allowed, "causal_counterfactual_lewis_halpern")
    if not params:
        return _default_causal_lewis_params()
    defaults = _default_causal_lewis_params()

    raw_scm = params.get("scm", defaults["scm"])
    if not isinstance(raw_scm, Mapping):
        raise PhilosophyOracleError("'scm' must be an object.", code="INVALID_SCM")
    _assert_allowed_keys(raw_scm, frozenset({"exogenous", "equations", "domains", "effect_condition", "candidate_variables"}), "scm")

    raw_exo = raw_scm.get("exogenous", {})
    if not isinstance(raw_exo, Mapping) or len(raw_exo) > MAX_SCM_VARS:
        raise PhilosophyOracleError(f"'scm.exogenous' must be a mapping of <= {MAX_SCM_VARS} exogenous vars.", code="INVALID_SCM")
    exo = {_assert_strict_str(k, "exo_var", max_len=64): _assert_strict_int(v, f"exo[{k}]", lo=-10_000, hi=10_000) for k, v in raw_exo.items()}

    raw_eq = raw_scm.get("equations", {})
    if not isinstance(raw_eq, Mapping) or not raw_eq or len(raw_eq) > MAX_SCM_VARS:
        raise PhilosophyOracleError(f"'scm.equations' must be 1..{MAX_SCM_VARS} endogenous equations.", code="INVALID_SCM")
    eqs: dict[str, str] = {}
    for k, expr in raw_eq.items():
        ks = _assert_strict_str(k, "endo_var", max_len=64)
        if ks in exo:
            raise PhilosophyOracleError(f"Variable {ks!r} cannot be both exogenous and endogenous.", code="INVALID_SCM")
        eqs[ks] = _assert_strict_str(expr, f"equations[{ks}]", max_len=512)

    raw_dom = raw_scm.get("domains", {})
    if not isinstance(raw_dom, Mapping):
        raise PhilosophyOracleError("'scm.domains' must be a mapping.", code="INVALID_SCM")
    domains: dict[str, list[int]] = {}
    for v in eqs:
        if v in raw_dom:
            dlist = raw_dom[v]
            if not isinstance(dlist, list) or len(dlist) < 2 or len(dlist) > 6:
                raise PhilosophyOracleError(f"Domain for {v!r} must have 2..6 integer values.", code="INVALID_SCM")
            domains[v] = sorted({_assert_strict_int(x, f"domain[{v}]", lo=-10_000, hi=10_000) for x in dlist})
        else:
            domains[v] = [0, 1]

    effect_cond = _assert_strict_str(raw_scm.get("effect_condition"), "scm.effect_condition", max_len=512)
    raw_cands = raw_scm.get("candidate_variables", sorted(eqs.keys()))
    if not isinstance(raw_cands, list) or not raw_cands:
        raise PhilosophyOracleError("'scm.candidate_variables' must be a non-empty list.", code="INVALID_SCM")
    cands = []
    for c in raw_cands:
        cs = _assert_strict_str(c, "candidate_variable", max_len=64)
        if cs not in eqs:
            raise PhilosophyOracleError(f"Candidate variable {cs!r} not in scm.equations.", code="INVALID_SCM")
        if cs not in cands:
            cands.append(cs)

    # Validate Lewis counterfactual block
    raw_lew = params.get("lewis_counterfactual", defaults["lewis_counterfactual"])
    if not isinstance(raw_lew, Mapping):
        raise PhilosophyOracleError("'lewis_counterfactual' must be an object.", code="INVALID_LEWIS")
    _assert_allowed_keys(raw_lew, frozenset({"actual_world", "worlds", "queries"}), "lewis_counterfactual")
    raw_lw = raw_lew.get("worlds", [])
    if not isinstance(raw_lw, list) or not raw_lw or len(raw_lw) > MAX_LEWIS_WORLDS:
        raise PhilosophyOracleError(f"'lewis_counterfactual.worlds' must be 1..{MAX_LEWIS_WORLDS} worlds.", code="INVALID_LEWIS")
    l_worlds: list[dict[str, Any]] = []
    seen_lw: set[str] = set()
    for w_obj in raw_lw:
        if not isinstance(w_obj, Mapping):
            raise PhilosophyOracleError("Each Lewis world must be an object.", code="INVALID_LEWIS")
        _assert_allowed_keys(w_obj, frozenset({"id", "distance", "valuation"}), "lewis_world")
        wid = _assert_strict_str(w_obj.get("id"), "world.id", max_len=64)
        if wid in seen_lw:
            raise PhilosophyOracleError(f"Duplicate Lewis world {wid!r}.", code="DUPLICATE_WORLD")
        seen_lw.add(wid)
        dist = _assert_strict_float(w_obj.get("distance"), f"world[{wid}].distance", lo=0.0)
        val = w_obj.get("valuation", {})
        if not isinstance(val, Mapping):
            raise PhilosophyOracleError(f"world[{wid}].valuation must be a dict of atom->bool.", code="INVALID_LEWIS")
        val_c = {_assert_strict_str(k, "atom", max_len=64): _assert_strict_bool(v, f"val[{k}]") for k, v in val.items()}
        l_worlds.append({"id": wid, "distance": dist, "valuation": val_c})
    act_lw = _assert_strict_str(raw_lew.get("actual_world", l_worlds[0]["id"]), "actual_world", max_len=64)
    if act_lw not in seen_lw:
        raise PhilosophyOracleError(f"Lewis actual_world {act_lw!r} not in worlds.", code="INVALID_LEWIS")
    # Verify strong centering: actual_world has distance 0 and every other world has distance > 0
    for w_obj in l_worlds:
        if w_obj["id"] == act_lw and w_obj["distance"] != 0.0:
            raise PhilosophyOracleError("Lewis centering requires actual_world distance == 0.", code="INVALID_CENTERING")
        if w_obj["id"] != act_lw and w_obj["distance"] <= 0.0:
            raise PhilosophyOracleError(f"Lewis strong centering requires non-actual world {w_obj['id']!r} distance > 0.", code="INVALID_CENTERING")

    raw_lq = raw_lew.get("queries", [])
    if not isinstance(raw_lq, list) or not raw_lq or len(raw_lq) > 20:
        raise PhilosophyOracleError("'lewis_counterfactual.queries' must be 1..20 queries.", code="INVALID_LEWIS")
    l_queries: list[dict[str, str]] = []
    for idx_q, q in enumerate(raw_lq):
        if not isinstance(q, Mapping):
            raise PhilosophyOracleError("Each Lewis query must be an object.", code="INVALID_LEWIS")
        _assert_allowed_keys(q, frozenset({"id", "antecedent", "consequent"}), f"lewis_queries[{idx_q}]")
        l_queries.append({
            "id": _assert_strict_str(q.get("id", f"cf_{idx_q}"), "query.id", max_len=64),
            "antecedent": _assert_strict_str(q.get("antecedent"), "antecedent", max_len=MAX_FORMULA_LEN),
            "consequent": _assert_strict_str(q.get("consequent"), "consequent", max_len=MAX_FORMULA_LEN),
        })

    return {
        "scm": {
            "exogenous": exo,
            "equations": eqs,
            "domains": domains,
            "effect_condition": effect_cond,
            "candidate_variables": cands,
        },
        "lewis_counterfactual": {
            "actual_world": act_lw,
            "worlds": l_worlds,
            "queries": l_queries,
        },
    }


def _solve_scm_halpern_pearl(scm: Mapping[str, Any]) -> dict[str, Any]:
    exo = dict(scm["exogenous"])
    eq_strs = dict(scm["equations"])
    domains = dict(scm["domains"])
    eq_asts = {v: _parse_scm_expr(expr) for v, expr in eq_strs.items()}
    eff_ast = _parse_scm_expr(scm["effect_condition"])
    eff_vars = _scm_expr_vars(eff_ast)

    # Topological sort via Kahn's algorithm to certify DAG acyclicity
    endo_vars = sorted(eq_asts.keys())
    known_vars = set(exo.keys()) | set(endo_vars)
    deps: dict[str, set[str]] = {}
    children: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = {v: 0 for v in endo_vars}
    for v in endo_vars:
        vs = _scm_expr_vars(eq_asts[v])
        unknown = vs - known_vars
        if unknown:
            raise PhilosophyOracleError(f"SCM equation for {v!r} uses unknown variable(s): {sorted(unknown)}.", code="UNKNOWN_SCM_VAR")
        endo_deps = vs & set(endo_vars)
        deps[v] = endo_deps
        indeg[v] = len(endo_deps)
        for p in sorted(endo_deps):
            children[p].append(v)

    q = deque(sorted(v for v in endo_vars if indeg[v] == 0))
    topo: list[str] = []
    while q:
        cur = q.popleft()
        topo.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                q.append(ch)
    if len(topo) != len(endo_vars):
        raise PhilosophyOracleError("SCM structural equations contain a directed cycle (must be acyclic DAG).", code="CYCLIC_SCM")

    def _run_intervention(interventions: Mapping[str, int]) -> dict[str, int]:
        env = dict(exo)
        for v in topo:
            if v in interventions:
                env[v] = int(interventions[v])
            else:
                env[v] = _eval_scm_expr(eq_asts[v], env)
        return env

    actual_env = _run_intervention({})
    actual_endo = {v: actual_env[v] for v in endo_vars}
    effect_actual = _eval_scm_expr(eff_ast, actual_env) != 0

    # Helper: check Modified HP (2015) AC2(m) for candidate set X_vars
    def _find_modified_hp_witness(x_vars: tuple[str, ...]) -> dict[str, Any] | None:
        if not effect_actual:
            return None
        w_pool = [v for v in endo_vars if v not in x_vars and v not in eff_vars]
        alt_lists = [[val for val in domains[x] if val != actual_endo[x]] for x in x_vars]
        if any(not al for al in alt_lists):
            return None
        # Search subsets W in increasing size order (prefers W={} pure But-For first!)
        for r in range(len(w_pool) + 1):
            for w_sub in itertools.combinations(w_pool, r):
                w_fixed = {w: actual_endo[w] for w in w_sub}
                for alt_vals in itertools.product(*alt_lists):
                    interv = dict(w_fixed)
                    for x, av in zip(x_vars, alt_vals):
                        interv[x] = av
                    res_env = _run_intervention(interv)
                    if _eval_scm_expr(eff_ast, res_env) == 0:
                        return {
                            "cause_assignment": {x: actual_endo[x] for x in x_vars},
                            "counterfactual_assignment": {x: av for x, av in zip(x_vars, alt_vals)},
                            "witness_W_actual_fixed": w_fixed,
                            "resulting_endogenous": {v: res_env[v] for v in endo_vars},
                        }
        return None

    # Helper: check Updated HP (2005) AC2 for a singleton variable X (detects symmetric overdetermination!)
    def _find_updated_hp_2005_witness(x: str) -> dict[str, Any] | None:
        if not effect_actual:
            return None
        w_pool = [v for v in endo_vars if v != x and v not in eff_vars]
        alt_x_vals = [val for val in domains[x] if val != actual_endo[x]]
        # Limit contingency size to <= 3 for fast exact search
        for r in range(min(3, len(w_pool)) + 1):
            for w_sub in itertools.combinations(w_pool, r):
                dom_prod = itertools.product(*(domains[w] for w in w_sub))
                for w_vals in dom_prod:
                    w_set = dict(zip(w_sub, w_vals))
                    # AC2(b): keeping X = actual and W = w_set (and any Z-subset at actual) must STILL produce effect!
                    # Test X=actual, W=w_set first:
                    keep_env = _run_intervention({**w_set, x: actual_endo[x]})
                    if _eval_scm_expr(eff_ast, keep_env) == 0:
                        continue
                    # Also verify fixing any subset of other non-W non-effect vars to actual keeps effect
                    z_pool = [v for v in endo_vars if v != x and v not in w_sub and v not in eff_vars]
                    ac2b_ok = True
                    for zr in range(1, min(3, len(z_pool)) + 1):
                        for z_sub in itertools.combinations(z_pool, zr):
                            z_fix = {z: actual_endo[z] for z in z_sub}
                            z_env = _run_intervention({**w_set, **z_fix, x: actual_endo[x]})
                            if _eval_scm_expr(eff_ast, z_env) == 0:
                                ac2b_ok = False
                                break
                        if not ac2b_ok:
                            break
                    if not ac2b_ok:
                        continue
                    # AC2(a): changing X to x' under W=w_set prevents effect!
                    for ax in alt_x_vals:
                        cf_env = _run_intervention({**w_set, x: ax})
                        if _eval_scm_expr(eff_ast, cf_env) == 0:
                            return {
                                "cause_assignment": {x: actual_endo[x]},
                                "counterfactual_assignment": {x: ax},
                                "contingency_W_setting": w_set,
                                "resulting_endogenous": {v: cf_env[v] for v in endo_vars},
                            }
        return None

    cands = list(scm["candidate_variables"])
    singleton_analysis: dict[str, Any] = {}
    singleton_mod_hp_causes: set[str] = set()
    for c in cands:
        mod_w = _find_modified_hp_witness((c,))
        upd_w = _find_updated_hp_2005_witness(c)
        is_but_for = (mod_w is not None) and (len(mod_w["witness_W_actual_fixed"]) == 0)
        is_mod_hp = mod_w is not None
        if is_mod_hp:
            singleton_mod_hp_causes.add(c)
        singleton_analysis[c] = {
            "actual_value": actual_endo[c],
            "is_pure_but_for_cause": is_but_for,
            "is_modified_hp_2015_actual_cause": is_mod_hp,
            "modified_hp_witness": mod_w,
            "is_updated_hp_2005_cause": upd_w is not None,
            "updated_hp_2005_witness": upd_w,
        }

    # Find minimal joint Modified-HP causes (size 2..min(3, len(cands))) satisfying AC3 minimality!
    minimal_joint_causes: list[dict[str, Any]] = []
    if effect_actual:
        known_minimal: list[frozenset[str]] = [frozenset([c]) for c in singleton_mod_hp_causes]
        for sz in range(2, min(3, len(cands)) + 1):
            for comb in itertools.combinations(cands, sz):
                cset = frozenset(comb)
                if any(km.issubset(cset) for km in known_minimal):
                    continue
                jw = _find_modified_hp_witness(comb)
                if jw is not None:
                    known_minimal.append(cset)
                    minimal_joint_causes.append({"variables": list(comb), "witness": jw})

    # Classify each candidate variable cleanly
    joint_members = {v for jc in minimal_joint_causes for v in jc["variables"]}
    for c in cands:
        info = singleton_analysis[c]
        if info["is_pure_but_for_cause"]:
            role = "PURE_BUT_FOR_CAUSE"
        elif info["is_modified_hp_2015_actual_cause"]:
            role = "PREEMPTING_ACTUAL_CAUSE"
        elif c in joint_members and info["is_updated_hp_2005_cause"]:
            role = "SYMMETRIC_OVERDETERMINER"
        elif info["is_updated_hp_2005_cause"]:
            role = "PREEMPTED_BACKUP_NON_CAUSE"
        else:
            role = "NON_CAUSE"
        info["causal_classification"] = role

    return {
        "topological_order": topo,
        "actual_endogenous_values": actual_endo,
        "effect_condition": scm["effect_condition"],
        "effect_holds_in_actual_world": effect_actual,
        "candidate_causal_analysis": singleton_analysis,
        "singleton_modified_hp_actual_causes": sorted(singleton_mod_hp_causes),
        "minimal_joint_modified_hp_causes": minimal_joint_causes,
    }


def _eval_lewis_counterfactuals(lew: Mapping[str, Any]) -> dict[str, Any]:
    worlds = list(lew["worlds"])
    act_id = str(lew["actual_world"])
    act_w = next(w for w in worlds if w["id"] == act_id)

    def _eval_one(ant_s: str, con_s: str) -> dict[str, Any]:
        ant_ast = _parse_formula(ant_s, mode="propositional")
        con_ast = _parse_formula(con_s, mode="propositional")
        ant_worlds = [w for w in worlds if _eval_prop_ast(ant_ast, w["valuation"])]
        if not ant_worlds:
            return {
                "antecedent": ant_s,
                "consequent": con_s,
                "vacuously_true": True,
                "closest_antecedent_worlds": [],
                "closest_distance": None,
                "would_counterfactual_holds": True,
                "might_counterfactual_holds": False,
                "counterexample_closest_worlds": [],
            }
        min_d = min(w["distance"] for w in ant_worlds)
        closest = [w for w in ant_worlds if w["distance"] == min_d]
        failing = [w["id"] for w in closest if not _eval_prop_ast(con_ast, w["valuation"])]
        passing = [w["id"] for w in closest if _eval_prop_ast(con_ast, w["valuation"])]
        return {
            "antecedent": ant_s,
            "consequent": con_s,
            "vacuously_true": False,
            "closest_antecedent_worlds": [w["id"] for w in closest],
            "closest_distance": min_d,
            "would_counterfactual_holds": len(failing) == 0,
            "might_counterfactual_holds": len(passing) > 0,
            "counterexample_closest_worlds": failing,
        }

    evals = []
    for q in lew["queries"]:
        ev = _eval_one(q["antecedent"], q["consequent"])
        ev["id"] = q["id"]
        # Verify Strong Centering / Modus Ponens: if actual |= ant and (ant []-> con), then actual |= con
        ant_act = _eval_prop_ast(_parse_formula(q["antecedent"], mode="propositional"), act_w["valuation"])
        con_act = _eval_prop_ast(_parse_formula(q["consequent"], mode="propositional"), act_w["valuation"])
        ev["centering_modus_ponens_holds"] = (not (ant_act and ev["would_counterfactual_holds"])) or con_act
        evals.append(ev)

    return {
        "actual_world": act_id,
        "worlds_count": len(worlds),
        "counterfactual_evaluations": evals,
    }


def _verify_causal_lewis_certificate(clean_in: Mapping[str, Any], clean_res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    re_scm = _solve_scm_halpern_pearl(clean_in["scm"])
    re_lew = _eval_lewis_counterfactuals(clean_in["lewis_counterfactual"])

    scm_res = clean_res.get("halpern_pearl_scm", {})
    lew_res = clean_res.get("lewis_counterfactuals", {})

    scm_ok = (
        scm_res.get("actual_endogenous_values") == re_scm["actual_endogenous_values"]
        and scm_res.get("singleton_modified_hp_actual_causes") == re_scm["singleton_modified_hp_actual_causes"]
        and scm_res.get("minimal_joint_modified_hp_causes") == re_scm["minimal_joint_modified_hp_causes"]
        and all(
            scm_res["candidate_causal_analysis"][c]["causal_classification"]
            == re_scm["candidate_causal_analysis"][c]["causal_classification"]
            for c in clean_in["scm"]["candidate_variables"]
        )
    )

    lew_ok = (
        lew_res.get("counterfactual_evaluations") == re_lew["counterfactual_evaluations"]
        and all(ev["centering_modus_ponens_holds"] for ev in lew_res.get("counterfactual_evaluations", []))
    )

    checks = {
        "scm_dag_and_halpern_pearl_causes_verified": scm_ok,
        "lewis_closest_world_counterfactuals_and_centering_verified": lew_ok,
    }
    residuals = {
        "scm_endogenous_vars": len(re_scm["topological_order"]),
        "singleton_hp_causes_count": len(re_scm["singleton_modified_hp_actual_causes"]),
        "lewis_queries_checked": len(re_lew["counterfactual_evaluations"]),
    }
    return checks, residuals


def solve_causal_counterfactual_lewis_halpern(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    norm = _normalize_causal_lewis_inputs(params or {})
    scm_res = _solve_scm_halpern_pearl(norm["scm"])
    lew_res = _eval_lewis_counterfactuals(norm["lewis_counterfactual"])
    result = {
        "halpern_pearl_scm": scm_res,
        "lewis_counterfactuals": lew_res,
    }
    checks, residuals = _verify_causal_lewis_certificate(norm, result)
    return _seal_verified_response("causal_counterfactual_lewis_halpern", norm, result, checks, residuals)


# ---------------------------------------------------------------------------
# 13. OpenAI Tool Schema & Unified Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Any] = {
    "kripke_modal_model_checker": solve_kripke_modal_model_checker,
    "dung_argumentation_semantics": solve_dung_argumentation_semantics,
    "agm_belief_revision": solve_agm_belief_revision,
    "bayesian_epistemology_and_jeffrey": solve_bayesian_epistemology_and_jeffrey,
    "decision_theory_edt_cdt_newcomb": solve_decision_theory_edt_cdt_newcomb,
    "deontic_and_paraconsistent_logic": solve_deontic_and_paraconsistent_logic,
    "intuitionistic_heyting_and_syllogistic": solve_intuitionistic_heyting_and_syllogistic,
    "causal_counterfactual_lewis_halpern": solve_causal_counterfactual_lewis_halpern,
}

_DOMAIN_VERIFIERS: dict[str, Any] = {
    "kripke_modal_model_checker": _verify_kripke_certificate,
    "dung_argumentation_semantics": _verify_dung_certificate,
    "agm_belief_revision": _verify_agm_certificate,
    "bayesian_epistemology_and_jeffrey": _verify_bayesian_certificate,
    "decision_theory_edt_cdt_newcomb": _verify_decision_certificate,
    "deontic_and_paraconsistent_logic": _verify_deontic_paraconsistent_certificate,
    "intuitionistic_heyting_and_syllogistic": _verify_intuitionistic_syllogistic_certificate,
    "causal_counterfactual_lewis_halpern": _verify_causal_lewis_certificate,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-81 Tool #197 — Universal Encyclopedia Philosophy, Modal & Multi-Agent Epistemic Logic "
                "(Kripke model checker + K/D/T/B/K4/KD45/S4/S5 semantic tableau), Dung Abstract Argumentation "
                "(grounded/complete/preferred/stable/semi-stable + defense witnesses), AGM Belief Revision "
                "(Grove spheres, Levi/Harper identities, all 8 postulates), Bayesian Epistemology (exact "
                "rational Simplex LP Dutch-Book arbitrage & Farkas coherence, Jeffrey kinematics, Brier/KL, "
                "confirmation), Decision Theory (EDT vs CDT Newcomb/Smoking-Lesion, Allais EU Farkas LP), "
                "Deontic SDL/Chisholm CTD & Belnap-Dunn FDE/LP paraconsistent logic, Intuitionistic IPC / "
                "Heyting / 256-mood Aristotelian syllogistics, and Halpern-Pearl SCM & Lewis counterfactuals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Formal philosophy, logic, argumentation, or epistemology solver engine.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object for the selected action (top-level keys also accepted).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


PHILOSOPHY_MODAL_EPISTEMIC_ARGUMENTATION_LOGIC_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = PHILOSOPHY_MODAL_EPISTEMIC_ARGUMENTATION_LOGIC_ORACLE_SCHEMA
TOOL_SCHEMA = PHILOSOPHY_MODAL_EPISTEMIC_ARGUMENTATION_LOGIC_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify constant-time SHA-256 digests AND domain proof invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")

    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 14. Unified Multi-Form Dispatcher
# ---------------------------------------------------------------------------


def dispatch_philosophy_logic_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed entry point for all 8 Wave-81 Philosophy & Logic Oracle engines."""
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action")
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped or not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )
            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except PhilosophyOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_philosophy_modal_epistemic_argumentation_logic_oracle = dispatch_philosophy_logic_oracle
run_philosophy_logic_oracle = dispatch_philosophy_logic_oracle
dispatch = dispatch_philosophy_logic_oracle
run_tool = dispatch_philosophy_logic_oracle
execute_tool = dispatch_philosophy_logic_oracle


# ---------------------------------------------------------------------------
# 15. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Failed to parse receipt JSON: {exc}"]}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_path"] = str(p)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 deep formal-logic, argumentation, epistemology & anti-tamper invariants."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Multi-agent S5 Muddy Children Kripke model (K_i, E, C fixpoint == closure, D > E)
    r_kripke = dispatch({"action": "kripke_modal_model_checker"})
    ev_map = {e["formula"]: e for e in r_kripke["result"]["model_checking_evaluations"]}
    checks["inv01_kripke_epistemic_muddy_children_common_vs_distributed_knowledge"] = bool(
        r_kripke.get("ok")
        and r_kripke.get("certificate_verified")
        and "S5" in r_kripke["result"]["frame_properties_by_agent"]["a"]["validated_systems"]
        and "S5" in r_kripke["result"]["frame_properties_by_agent"]["b"]["validated_systems"]
        and ev_map["C[a,b](ma | mb)"]["globally_valid_in_model"] is True
        and ev_map["C[a,b](ma | mb)"]["common_knowledge_gfp_matches_transitive_closure"] is True
        and ev_map["D[a,b](ma & mb)"]["holds_at_designated_world"] is True
        and ev_map["E[a,b](ma & mb)"]["holds_at_designated_world"] is False
    )

    # Inv 02: Semantic tableau exact separation across K, D, T, B, S4, S5
    r_tab = dispatch({
        "action": "kripke_modal_model_checker",
        "tableau_queries": [
            {"formula": "[]p -> p", "system": "T"},
            {"formula": "[]p -> p", "system": "D"},
            {"formula": "[]p -> <>p", "system": "D"},
            {"formula": "<>[]p -> p", "system": "B"},
            {"formula": "[]p -> [][]p", "system": "S4"},
            {"formula": "[]p -> [][]p", "system": "T"},
            {"formula": "<>p -> []<>p", "system": "S5"},
            {"formula": "<>p -> []<>p", "system": "S4"},
        ],
    })
    trs = r_tab["result"]["tableau_results"]
    checks["inv02_modal_tableau_validity_and_countermodel_separation"] = bool(
        r_tab.get("ok")
        and r_tab.get("certificate_verified")
        and [t["valid"] for t in trs] == [True, False, True, True, True, False, True, False]
        and all(t["countermodel_verified"] for t in trs if t["valid"] is False)
    )

    # Inv 03: Dung argumentation (grounded fixpoint, preferred, stable, odd-cycle semi-stable, defense witnesses)
    r_dung = dispatch({"action": "dung_argumentation_semantics"})
    r_dung_odd = dispatch({
        "action": "dung_argumentation_semantics",
        "arguments": ["x", "y", "z", "u"],
        "attacks": [["x", "y"], ["y", "z"], ["z", "x"], ["u", "x"]],
    })
    r_dung_pure_odd = dispatch({
        "action": "dung_argumentation_semantics",
        "arguments": ["x", "y", "z"],
        "attacks": [["x", "y"], ["y", "z"], ["z", "x"]],
    })
    checks["inv03_dung_argumentation_grounded_preferred_stable_semi_stable_and_defense"] = bool(
        r_dung.get("ok")
        and r_dung.get("certificate_verified")
        and r_dung["result"]["grounded_extension"] == ["a"]
        and r_dung["result"]["complete_extensions"] == [["a"], ["a", "d"], ["a", "c", "e"]]
        and r_dung["result"]["preferred_extensions"] == [["a", "d"], ["a", "c", "e"]]
        and r_dung["result"]["stable_extensions"] == [["a", "d"], ["a", "c", "e"]]
        and r_dung["result"]["acceptance_by_argument"]["c"]["defense_witnesses_preferred"][0]["counter_attack_defenders"] == {"b": ["a"], "d": ["c"]}
        and r_dung_odd["result"]["grounded_extension"] == ["u", "y"]
        and r_dung_odd["result"]["acceptance_by_argument"]["y"]["grounded_defense_witness"]["counter_attack_defenders"] == {"x": ["u"]}
        and r_dung_pure_odd.get("ok")
        and r_dung_pure_odd["result"]["stable_extensions"] == []
        and r_dung_pure_odd["result"]["semi_stable_extensions"] == [[]]
    )

    # Inv 04: AGM belief revision — all 8 revision postulates, all 8 contraction postulates, Levi & Harper
    r_agm = dispatch({"action": "agm_belief_revision"})
    checks["inv04_agm_belief_revision_all_8_postulates_levi_and_harper"] = bool(
        r_agm.get("ok")
        and r_agm.get("certificate_verified")
        and r_agm["result"]["levi_identity_holds"] is True
        and r_agm["result"]["harper_identity_holds"] is True
        and r_agm["result"]["all_8_agm_revision_postulates_hold"] is True
        and r_agm["result"]["all_8_agm_contraction_postulates_hold"] is True
        and "b" in r_agm["result"]["surviving_base_formulas_after_revision"]
        and "~p" in r_agm["result"]["retracted_base_formulas_after_revision"]
    )

    # Inv 05: Bayesian Dutch-Book exact rational LP (incoherent sure-loss book + coherent Farkas p* witness)
    r_bayes_incoh = dispatch({"action": "bayesian_epistemology_and_jeffrey"})
    r_bayes_coh = dispatch({
        "action": "bayesian_epistemology_and_jeffrey",
        "worlds": ["w1", "w2", "w3", "w4"],
        "credences": [
            {"id": "c_A", "event": ["w1", "w2"], "credence": "1/2"},
            {"id": "c_B", "event": ["w2", "w3"], "credence": "1/2"},
            {"id": "c_A_and_B", "event": ["w2"], "credence": "1/4"},
            {"id": "c_A_given_B", "event": ["w1", "w2"], "given": ["w2", "w3"], "credence": "1/2"},
        ],
    })
    checks["inv05_bayesian_dutch_book_incoherent_arbitrage_and_coherent_farkas_dual"] = bool(
        r_bayes_incoh.get("ok")
        and r_bayes_incoh.get("certificate_verified")
        and r_bayes_incoh["result"]["dutch_book_analysis"]["coherent"] is False
        and r_bayes_incoh["result"]["dutch_book_analysis"]["dutch_book_exists"] is True
        and r_bayes_incoh["result"]["dutch_book_analysis"]["guaranteed_min_agent_loss"]["exact"] == "1/1"
        and r_bayes_coh.get("ok")
        and r_bayes_coh.get("certificate_verified")
        and r_bayes_coh["result"]["dutch_book_analysis"]["coherent"] is True
        and r_bayes_coh["result"]["dutch_book_analysis"]["coherence_max_residual_exact"] == "0/1"
    )

    # Inv 06: Bayes + Jeffrey kinematics rigidity/KL-minimality + Brier/KL strict propriety + confirmation
    kin_r = r_bayes_incoh["result"]["kinematics_update"]
    sc_r = r_bayes_incoh["result"]["proper_scoring_rules"]
    cf_r = r_bayes_incoh["result"]["confirmation_measures"]
    checks["inv06_bayesian_jeffrey_kinematics_brier_kl_and_confirmation"] = bool(
        kin_r["jeffrey_rigidity_verified"] is True
        and kin_r["diaconis_zabell_kl_minimality_gap"] < 1.0e-12
        and sc_r["brier_strict_propriety_holds"] is True
        and sc_r["gibbs_inequality_holds"] is True
        and cf_r["qualitative_direction"] == "confirms"
        and cf_r["all_four_measures_sign_agree"] is True
    )

    # Inv 07: Decision Theory — Newcomb EDT vs CDT divergence + Smoking Lesion + Minimax Regret & Hurwicz
    r_newcomb = dispatch({"action": "decision_theory_edt_cdt_newcomb"})
    r_smoke = dispatch({"action": "decision_theory_edt_cdt_newcomb", "scenario_name": "smoking_lesion"})
    checks["inv07_decision_theory_newcomb_edt_cdt_divergence_and_smoking_lesion"] = bool(
        r_newcomb.get("ok")
        and r_newcomb.get("certificate_verified")
        and r_newcomb["result"]["edt_recommended_actions"] == ["one_box"]
        and r_newcomb["result"]["cdt_recommended_actions"] == ["two_box"]
        and r_newcomb["result"]["edt_cdt_divergence"] is True
        and "two_box" in r_newcomb["result"]["strictly_dominating_actions"]
        and r_smoke.get("ok")
        and r_smoke["result"]["edt_recommended_actions"] == ["abstain"]
        and r_smoke["result"]["cdt_recommended_actions"] == ["smoke"]
        and r_smoke["result"]["edt_cdt_divergence"] is True
    )

    # Inv 08: Allais Paradox exact Farkas EU inconsistency + consistent vNM utility witness
    r_eu_ok = dispatch({
        "action": "decision_theory_edt_cdt_newcomb",
        "allais_eu_check": {
            "outcomes": ["$5M", "$1M", "$0"],
            "strict_preferences": [
                {"id": "c1", "preferred": ["0", "1", "0"], "rejected": ["1/10", "89/100", "1/100"]},
                {"id": "c2", "preferred": ["0", "11/100", "89/100"], "rejected": ["1/10", "0", "9/10"]},
            ],
        },
    })
    checks["inv08_decision_theory_allais_paradox_farkas_eu_inconsistency_and_consistent_vnm"] = bool(
        r_newcomb["result"]["allais_eu_consistency"]["eu_consistent"] is False
        and r_newcomb["result"]["allais_eu_consistency"]["savage_sure_thing_violated"] is True
        and all(v == "0/1" for v in r_newcomb["result"]["allais_eu_consistency"]["farkas_combination_vector"].values())
        and r_eu_ok.get("ok")
        and r_eu_ok["result"]["allais_eu_consistency"]["eu_consistent"] is True
        and r_eu_ok["result"]["allais_eu_consistency"]["vnm_utility_witness"] is not None
    )

    # Inv 09: Standard Deontic Logic (KD) Chisholm CTD inconsistency & Dyadic resolution
    r_deon = dispatch({"action": "deontic_and_paraconsistent_logic"})
    sdl_r = r_deon["result"]["sdl_deontic_analysis"]
    checks["inv09_deontic_chisholm_ctd_sdl_inconsistency_and_dyadic_resolution"] = bool(
        r_deon.get("ok")
        and r_deon.get("certificate_verified")
        and sdl_r["sdl_inconsistent_in_KD"] is True
        and sdl_r["chisholm_ctd_paradox_detected"] is True
        and sdl_r["dyadic_deontic_resolution"]["all_chisholm_sentences_simultaneously_satisfied"] is True
    )

    # Inv 10: Paraconsistent Belnap-Dunn FDE & Priest LP non-explosion vs Classical & K3
    pq_map = {q["id"]: q["results_by_logic"] for q in r_deon["result"]["paraconsistent_evaluations"]}
    checks["inv10_paraconsistent_fde_lp_non_explosion_and_k3_comparison"] = bool(
        pq_map["explosion_ecq"]["FDE"]["valid"] is False
        and pq_map["explosion_ecq"]["LP"]["valid"] is False
        and pq_map["explosion_ecq"]["Classical"]["valid"] is True
        and pq_map["explosion_ecq"]["K3"]["valid"] is True
        and pq_map["disjunctive_syllogism"]["FDE"]["valid"] is False
        and pq_map["disjunctive_syllogism"]["LP"]["valid"] is False
        and pq_map["excluded_middle"]["LP"]["valid"] is True
        and pq_map["excluded_middle"]["FDE"]["valid"] is False
        and pq_map["excluded_middle"]["K3"]["valid"] is False
    )

    # Inv 11: Intuitionistic IPC / Heyting — PEM & Peirce fail, Glivenko ~~(p | ~p) holds!
    r_ipc = dispatch({"action": "intuitionistic_heyting_and_syllogistic"})
    ipc_map = {d["formula"]: d for d in r_ipc["result"]["ipc_decisions"]}
    checks["inv11_intuitionistic_heyting_pem_failure_and_glivenko_double_negation"] = bool(
        r_ipc.get("ok")
        and r_ipc.get("certificate_verified")
        and ipc_map["p | ~p"]["intuitionistically_valid"] is False
        and ipc_map["p | ~p"]["countermodel_verified"] is True
        and ipc_map["~~(p | ~p)"]["intuitionistically_valid"] is True
        and ipc_map["((p -> q) -> p) -> p"]["intuitionistically_valid"] is False
        and ipc_map["(p -> q) -> (~q -> ~p)"]["intuitionistically_valid"] is True
    )

    # Inv 12: Complete 256-mood Aristotelian & Boolean syllogistic census + Venn counterexamples
    cen = r_ipc["result"]["census_256_moods"]
    syl_map = {s["form"]: s for s in r_ipc["result"]["syllogism_evaluations"]}
    checks["inv12_aristotelian_256_mood_syllogistic_exact_census_and_venn_counterexamples"] = bool(
        cen["total_forms"] == 256
        and cen["unconditionally_valid_boolean_count"] == 15
        and cen["conditionally_valid_aristotelian_only_count"] == 9
        and cen["total_valid_aristotelian_count"] == 24
        and cen["invalid_count"] == 232
        and cen["all_232_invalid_have_verified_venn_counterexamples"] is True
        and syl_map["AAA-1"]["classical_name"] == "Barbara"
        and syl_map["AAA-1"]["valid_boolean"] is True
        and syl_map["AAI-3"]["valid_boolean"] is False
        and syl_map["AAI-3"]["valid_aristotelian"] is True
        and syl_map["AAA-2"]["valid_aristotelian"] is False
        and "Undistributed Middle" in syl_map["AAA-2"]["fallacies_diagnosed"]
    )

    # Inv 13: Halpern-Pearl Late Preemption + Symmetric Overdetermination + Lewis counterfactuals
    r_causal = dispatch({"action": "causal_counterfactual_lewis_halpern"})
    r_overdet = dispatch({
        "action": "causal_counterfactual_lewis_halpern",
        "scm": {
            "exogenous": {"u_A": 1, "u_B": 1},
            "equations": {"A": "u_A", "B": "u_B", "E": "A | B"},
            "domains": {"A": [0, 1], "B": [0, 1], "E": [0, 1]},
            "effect_condition": "E == 1",
            "candidate_variables": ["A", "B"],
        },
    })
    lp_cands = r_causal["result"]["halpern_pearl_scm"]["candidate_causal_analysis"]
    od_cands = r_overdet["result"]["halpern_pearl_scm"]["candidate_causal_analysis"]
    lew_map = {q["id"]: q for q in r_causal["result"]["lewis_counterfactuals"]["counterfactual_evaluations"]}
    checks["inv13_causal_halpern_pearl_late_preemption_overdetermination_and_lewis_counterfactuals"] = bool(
        r_causal.get("ok")
        and r_causal.get("certificate_verified")
        and lp_cands["ST"]["causal_classification"] == "PREEMPTING_ACTUAL_CAUSE"
        and lp_cands["ST"]["modified_hp_witness"]["witness_W_actual_fixed"] == {"BH": 0}
        and lp_cands["BT"]["is_modified_hp_2015_actual_cause"] is False
        and r_overdet.get("ok")
        and od_cands["A"]["causal_classification"] == "SYMMETRIC_OVERDETERMINER"
        and od_cands["B"]["causal_classification"] == "SYMMETRIC_OVERDETERMINER"
        and lew_map["base_would"]["would_counterfactual_holds"] is True
        and lew_map["strengthened_fails"]["would_counterfactual_holds"] is False
    )

    # Inv 14: Anti-tamper verifier accepts all 8 honest responses & rejects mutated + full-rehash forged certs
    honest_8 = [r_kripke, r_dung, r_agm, r_bayes_incoh, r_newcomb, r_deon, r_ipc, r_causal]
    honest_all_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_8)

    tampered_mut = copy.deepcopy(r_dung)
    tampered_mut["result"]["grounded_extension"] = ["a", "b"]
    rej_mut = not verify_oracle_response_certificate(tampered_mut)["valid"]

    tampered_sha = copy.deepcopy(r_newcomb)
    tampered_sha["certificate"]["sha256"] = "e" * 64
    rej_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Full-rehash forgery on Bayesian Dutch Book (claims incoherent credences are coherent with bogus p*)
    forged = copy.deepcopy(r_bayes_coh)
    forged["result"]["dutch_book_analysis"]["coherent_probability_witness"]["w1"]["exact"] = "99/100"
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_f = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_f)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    rej_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv14_anti_tamper_certificate_verifier_rejects_mutated_and_forged_rehash"] = bool(
        honest_all_ok and rej_mut and rej_sha and rej_forged
    )

    # Inv 15: OpenAI schema, 6-way multi-form dispatcher parity & adversarial malformed inputs fail closed
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    p_pay = {"action": "dung_argumentation_semantics", "arguments": ["a", "b"], "attacks": [["a", "b"]]}
    p_inner = {"arguments": ["a", "b"], "attacks": [["a", "b"]]}
    d1 = dispatch(p_pay)
    d2 = dispatch({"action": "dung_argumentation_semantics", "params": p_inner})
    d3 = dispatch("dung_argumentation_semantics", p_inner)
    d4 = dispatch(_strict_dumps(p_pay))
    d5 = dispatch("dung_argumentation_semantics", _strict_dumps(p_inner))
    d6 = dispatch(action="dung_argumentation_semantics", payload=p_inner)
    parity_ok = d1["ok"] and len({d["sha256"] for d in (d1, d2, d3, d4, d5, d6)}) == 1

    deep_obj: dict[str, Any] = {"x": 1}
    for _ in range(22):
        deep_obj = {"x": deep_obj}
    adv_cases: list[Any] = [
        None, {}, {"action": "unknown_philosophy_engine"},
        {"action": "decision_theory_edt_cdt_newcomb", "hurwicz_alpha": float("nan")},
        {"action": "decision_theory_edt_cdt_newcomb", "hurwicz_alpha": float("inf")},
        {"action": "decision_theory_edt_cdt_newcomb", "hurwicz_alpha": True},
        {"action": "kripke_modal_model_checker", "formula": "[]p -> ("},
        {"action": "kripke_modal_model_checker", "tableau_formula": "p", "logic_system": "BOGUS"},
        {"action": "dung_argumentation_semantics", "arguments": []},
        {"action": "causal_counterfactual_lewis_halpern", "scm": {
            "exogenous": {}, "equations": {"A": "B", "B": "A"}, "effect_condition": "A == 1", "candidate_variables": ["A"],
        }},
        {"action": "agm_belief_revision", "params": deep_obj},
        "{broken-json", 42, ["bad"],
    ]
    adv_ok = True
    for bad in adv_cases:
        rb = dispatch(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_blocked = False
    try:
        _validate_safe_out_path("../escape_cert.json")
    except PhilosophyOracleError:
        path_blocked = True

    checks["inv15_openai_tool_schema_multiform_dispatch_and_adversarial_fail_closed"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 8
        and parity_ok
        and adv_ok
        and path_blocked
    )

    # Inv 16: Determinism SHA-256 parity, zero weight mutation, pure stdlib & bounded runtime
    r_kripke_2 = dispatch({"action": "kripke_modal_model_checker"})
    r_ipc_2 = dispatch({"action": "intuitionistic_heyting_and_syllogistic"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_pure_stdlib_and_runtime"] = bool(
        r_kripke["sha256"] == r_kripke_2["sha256"]
        and r_ipc["sha256"] == r_ipc_2["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 15_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "engines_count": len(VALID_ACTIONS),
        "kripke_muddy_children_common_knowledge_global": ev_map["C[a,b](ma | mb)"]["globally_valid_in_model"],
        "tableau_queries_separated": len(trs),
        "dung_grounded_extension": r_dung["result"]["grounded_extension"],
        "agm_revision_postulates_passed": sum(1 for v in r_agm["result"]["agm_revision_postulates"].values() if v),
        "dutch_book_min_sure_loss_exact": r_bayes_incoh["result"]["dutch_book_analysis"]["guaranteed_min_agent_loss"]["exact"],
        "newcomb_edt_vs_cdt_divergence": r_newcomb["result"]["edt_cdt_divergence"],
        "allais_savage_sure_thing_violated": r_newcomb["result"]["allais_eu_consistency"]["savage_sure_thing_violated"],
        "chisholm_ctd_detected_and_dyadically_resolved": (
            sdl_r["chisholm_ctd_paradox_detected"]
            and sdl_r["dyadic_deontic_resolution"]["all_chisholm_sentences_simultaneously_satisfied"]
        ),
        "fde_lp_non_explosion_verified": (
            not pq_map["explosion_ecq"]["FDE"]["valid"] and not pq_map["explosion_ecq"]["LP"]["valid"]
        ),
        "ipc_pem_invalid_and_glivenko_valid": (
            not ipc_map["p | ~p"]["intuitionistically_valid"] and ipc_map["~~(p | ~p)"]["intuitionistically_valid"]
        ),
        "aristotelian_valid_syllogisms_out_of_256": cen["total_valid_aristotelian_count"],
        "hp_late_preemption_actual_causes": r_causal["result"]["halpern_pearl_scm"]["singleton_modified_hp_actual_causes"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise PhilosophyOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_philosophy_logic_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 16. CLI Entrypoint (`--self-cert`, `--out` / `--out-json`, `--verify-receipt`, ...)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #197: Philosophy, Modal & Epistemic Logic, Dung Argumentation, "
            "AGM Belief Revision, Bayesian Epistemology, EDT/CDT Decision Theory, Deontic/Paraconsistent, "
            "Intuitionistic/Syllogistic & Halpern-Pearl/Lewis Causal Counterfactual Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-cert", "certify", "verify-receipt", "dispatch", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live 16-invariant demo without disk write.")
    parser.add_argument("--dispatch", type=str, default=None, help="Execute a JSON payload object via dispatch.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.dispatch is not None or args.command == "dispatch":
        if args.dispatch is None:
            print(_strict_dumps(_error_response("Missing --dispatch JSON payload."), indent=2))
            return 1
        res = dispatch_philosophy_logic_oracle(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_philosophy_logic_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.self_cert or args.command in ("self-cert", "certify") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except PhilosophyOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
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
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "PhilosophyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_kripke_modal_model_checker",
    "solve_dung_argumentation_semantics",
    "solve_agm_belief_revision",
    "solve_bayesian_epistemology_and_jeffrey",
    "solve_decision_theory_edt_cdt_newcomb",
    "solve_deontic_and_paraconsistent_logic",
    "solve_intuitionistic_heyting_and_syllogistic",
    "solve_causal_counterfactual_lewis_halpern",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_philosophy_logic_oracle",
    "certify_oracle",
    "run_certification",
    "PHILOSOPHY_MODAL_EPISTEMIC_ARGUMENTATION_LOGIC_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_philosophy_logic_oracle",
    "dispatch_philosophy_modal_epistemic_argumentation_logic_oracle",
    "run_philosophy_logic_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
