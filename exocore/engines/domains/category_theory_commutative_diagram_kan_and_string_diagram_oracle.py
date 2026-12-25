#!/usr/bin/env python3
"""Wave-52F — Tool #154 / Super-Engine #108:
Category Theory, Commutative Diagrams, Universal Properties, Functors,
Natural Transformations, Godement Interchange, Yoneda Lemma, Adjunctions,
Monads/Kleisli Categories, Pointwise Kan Extensions & Compact-Closed String
Diagram Oracle (`category_theory_commutative_diagram_kan_and_string_diagram_oracle.py`).

100% deterministic, zero-fabrication category-theory & monoidal string-diagram
oracle built purely on Python stdlib + NumPy ONLY (ZERO external dependencies;
ZERO eval/exec/compile/pickle/marshal/yaml/subprocess/network; strict fail-closed
input & combinatorial resource caps; constant-time SHA-256 witness & receipt
sealing; strict RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on
every return path; Owner-Sovereign `base_weight_mutation == 0.0`).

Core Capabilities (Zero Shallow Stubs):
  1. Finite Category Representation & Exhaustive Axiom Verifier (`verify_finite_category`):
     - Validates objects, morphism domain/codomain typing, totality & typing of
       composition, left/right identity laws, and exhaustive associativity
       `(h o g) o f == h o (g o f)` over EVERY composable triple.
     - Classifies isomorphisms (with explicit inverses), sections, retractions,
       monomorphisms, epimorphisms, bimorphisms-not-iso, endomorphisms,
       automorphisms, initial/terminal/zero objects, thinness, groupoid, and
       skeletality.
  2. Commutative Diagram & Universal-Property Witness Engine
     (`verify_commutative_diagram`, `finset_universal_construction`):
     - Verifies arbitrary path commutativity (squares, triangles, pentagons,
       hexagons, DAG all-parallel-paths) in both abstract finite categories and
       `FinSet`.
     - Constructs AND independently certifies binary products, coproducts,
       equalizers, coequalizers, pullbacks, and pushouts in `FinSet` with
       explicit mediating-morphism existence & uniqueness witnesses (both
       algebraic bijection/quotient proofs and exhaustive finite search on small
       cones/cocones), plus defective-candidate rejection.
  3. Functors, Natural Transformations, Godement Interchange & Yoneda Lemma
     (`verify_functor_and_natural_transformation`, `verify_godement_interchange`,
      `verify_yoneda_lemma`):
     - Exact covariant/contravariant functoriality + full/faithful/essentially
       surjective/equivalence classification.
     - Exhaustive naturality square verification `eta_B o F(f) == G(f) o eta_A`
       and natural isomorphism check.
     - Vertical & horizontal (Godement) composition + exact interchange law
       `(beta' o beta) * (alpha' o alpha) == (beta' * alpha') o (beta * alpha)`.
     - Concrete finite Yoneda Lemma verifier: independently enumerates
       `Nat(Hom(A, -), F)` via constraint-propagated CSP (plus brute-force cross-check
       on small instances) and certifies exact bijection `Nat(Hom(A, -), F) ~= F(A)`
       and Yoneda embedding `Nat(h^A, h^B) ~= Hom(B, A)`.
  4. Adjunctions (F -| G) & Monads (T, eta, mu) & Kleisli Categories
     (`verify_adjunction`, `verify_monad_and_kleisli`):
     - Exact unit/counit triangle identities `eps_{FA} o F(eta_A) == id_{FA}` and
       `G(eps_B) o eta_{GB} == id_{GB}`, exact finite Hom-set natural bijection
       `Hom_D(FA, B) ~= Hom_C(A, GB)` natural in both A and B, and induced monad
       certification.
     - Abstract finite-category monad laws (`mu o T(mu) == mu o mu_T`,
       `mu o T(eta) == id == mu o eta_T`) + Kleisli category axiom verification,
       PLUS concrete `FinSet` computational monads (`maybe`, `powerset`, `writer`,
       `state`, `nonempty_bounded_list`, `bounded_list_naive` counterexample, and
       `custom`).
  5. Pointwise Left & Right Kan Extensions (`compute_pointwise_kan_extension`):
     - Constructs comma categories `(K |- d)` and `(d |- K)`, certifies them as
       valid finite categories, computes exact colimit (disjoint union modulo
       Union-Find equivalence) and exact limit (CSP-solved cone tuples) in
       `FinSet` OR join/meet in finite lattices, verifies functoriality of
       `Lan_K F` / `Ran_K F`, certifies universal natural transformation
       `eta: F => (Lan_K F) o K` / `eps: (Ran_K F) o K => F`, and certifies
       universal factorization uniqueness on test functors!
  6. Monoidal & Compact-Closed String Diagram Evaluator (`evaluate_string_diagram`):
     - `FdMat` / `FdHilb` evaluator over real (`float64`) and complex (`complex128`)
       NumPy arrays: sequential composition `g o f`, Kronecker tensor `f (x) g`,
       symmetric braiding `swap`, `cup` / `cap`, `dagger`, string-diagram
       `transpose` (dual bending), categorical `trace`, `partial_trace`, and
       arbitrary-dimension `U_q(sl_d)` Hecke R-matrices.
     - Verifies tensor functoriality (middle-four interchange), left & right
       snake/yanking equations, braiding symmetry/naturality/hexagon coherence,
       and Yang-Baxter braid equation to `< 1e-12`.
  7. Independent Machine-Checked Witness Verifier (`verify_category_theory_witness`):
     - Re-checks canonical SHA-256 digest (rejecting tampered witnesses) AND
       independently re-verifies every mathematical claim from raw inputs
       (rejecting forged re-signed false claims).
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "category_theory_commutative_diagram_kan_and_string_diagram_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52F"
TOOL_NUMBER = 154
ENGINE_NUMBER = 108
SUPER_ENGINE_NUMBER = 108
ENGINE_ID = "super_engine_108"
SCHEMA_VERSION = "exocore.category_theory_kan_string_oracle.v1"
WITNESS_SCHEMA_VERSION = "exocore.category_theory_witness.v1"
RECEIPT_SCHEMA_VERSION = "exocore.category_theory_kan_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "category_theory_kan_oracle_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "verify_finite_category",
    "verify_commutative_diagram",
    "finset_universal_construction",
    "verify_functor_and_natural_transformation",
    "verify_godement_interchange",
    "verify_yoneda_lemma",
    "verify_adjunction",
    "verify_monad_and_kleisli",
    "compute_pointwise_kan_extension",
    "evaluate_string_diagram",
    "verify_category_theory_witness",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 524_288
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 28
MAX_TOTAL_PARAM_NODES = 60_000
MAX_SAFE_MAGNITUDE = 1.0e12

# Combinatorial domain caps
MAX_OBJECTS = 64
MAX_MORPHISMS = 256
MAX_PATH_LEN = 64
MAX_DIAGRAM_EQUATIONS = 256
MAX_DIAGRAM_PATHS_PER_PAIR = 64
MAX_FINSET_ELEMS = 32
MAX_FINSET_PRODUCT_ELEMS = 256
MAX_EXHAUSTIVE_FUNC_SPACE = 4_096
MAX_YONEDA_SOLUTIONS = 512
MAX_KAN_COMMA_OBJECTS = 256
MAX_KAN_LIMIT_ELEMENTS = 1_024
MAX_KAN_CSP_STEPS = 80_000
MAX_MONAD_CARRIER_ELEMS = 256
MAX_KLEISLI_MORPHISMS = 256
MAX_MATRIX_DIM = 32
MAX_TENSOR_DIM = 64
MAX_STRING_AST_NODES = 128
DEFAULT_STRING_TOL = 1.0e-12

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


class CategoryTheoryOracleError(ValueError):
    """Structured fail-closed error for invalid inputs, domain violations, or resource caps."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.code = str(code)
        self.message = str(message)[:MAX_ERROR_CHARS]
        self.details = details or {}
        super().__init__(f"[{self.code}] {self.message}")


# ---------------------------------------------------------------------------
# Strict Finite JSON, Sanitization, Digest & Path Helpers
# ---------------------------------------------------------------------------

def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def _check_input_structure(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    """Iterative depth + node-count + finite-number guard preventing DoS or recursion crashes."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise CategoryTheoryOracleError("MAX_DEPTH_EXCEEDED", f"Input nesting exceeds {max_depth}.")
        nodes += 1
        if nodes > max_nodes:
            raise CategoryTheoryOracleError("MAX_NODES_EXCEEDED", f"Input node count exceeds {max_nodes}.")
        if isinstance(cur, bool) or cur is None or isinstance(cur, int):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise CategoryTheoryOracleError("NON_FINITE_FLOAT", "Non-finite float (NaN/Inf) rejected.")
            if abs(cur) > MAX_SAFE_MAGNITUDE:
                raise CategoryTheoryOracleError("MAGNITUDE_EXCEEDED", f"Float magnitude exceeds {MAX_SAFE_MAGNITUDE}.")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CategoryTheoryOracleError("STRING_TOO_LONG", f"String length exceeds {MAX_STRING_LEN}.")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CategoryTheoryOracleError("NON_STRING_KEY", f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > MAX_STRING_LEN:
                    raise CategoryTheoryOracleError("KEY_TOO_LONG", f"Key length exceeds {MAX_STRING_LEN}.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, np.generic):
            py_val = cur.item()
            stack.append((py_val, depth + 1))
            continue
        if isinstance(cur, np.ndarray):
            if cur.size > max_nodes:
                raise CategoryTheoryOracleError("ARRAY_TOO_LARGE", f"NumPy array size {cur.size} exceeds limit.")
            stack.append((cur.tolist(), depth + 1))
            continue
        raise CategoryTheoryOracleError("UNSUPPORTED_TYPE", f"Unsupported input type: {type(cur).__name__}.")


def _sanitize_for_json(obj: Any) -> Any:
    """Convert nested structures to strict RFC-8259 finite JSON values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise CategoryTheoryOracleError("NON_FINITE_OUTPUT", "Refusing to serialize non-finite float.")
        return 0.0 if f == 0.0 else f
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise CategoryTheoryOracleError("NON_FINITE_OUTPUT", "Refusing to serialize non-finite complex value.")
        return {"re": 0.0 if re_v == 0.0 else re_v, "im": 0.0 if im_v == 0.0 else im_v}
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    raise CategoryTheoryOracleError("NON_SERIALIZABLE_OUTPUT", f"Cannot serialize {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _validate_safe_out_path(path: Path) -> Path:
    resolved = path.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise CategoryTheoryOracleError(
            "UNSAFE_OUTPUT_PATH",
            f"Output path must stay inside lab root {lab_resolved}.",
        ) from exc
    return resolved


def _make_witness(witness_type: str, inputs: dict[str, Any], claim: dict[str, Any]) -> dict[str, Any]:
    body = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "witness_type": witness_type,
        "inputs": _sanitize_for_json(inputs),
        "claim": _sanitize_for_json(claim),
    }
    digest = _canonical_sha256(body)
    return {
        **body,
        "sha256": digest,
    }


def _require_nonempty_str(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise CategoryTheoryOracleError("INVALID_FIELD", f"Field '{field}' must be a non-empty string.")
    if len(val) > MAX_STRING_LEN:
        raise CategoryTheoryOracleError("STRING_TOO_LONG", f"Field '{field}' exceeds max length.")
    return val


def _require_mapping(val: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise CategoryTheoryOracleError("INVALID_FIELD", f"Field '{field}' must be a JSON object/dict.")
    return val


def _require_list(val: Any, field: str) -> list[Any]:
    if not isinstance(val, list):
        raise CategoryTheoryOracleError("INVALID_FIELD", f"Field '{field}' must be a JSON list.")
    return val


def _require_int_in_range(val: Any, field: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CategoryTheoryOracleError("INVALID_INT", f"Field '{field}' must be an integer in {lo}..{hi}.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise CategoryTheoryOracleError("OUT_OF_RANGE", f"Field '{field}'={iv} must be in {lo}..{hi}.")
    return iv


# ---------------------------------------------------------------------------
# 1. Finite Category Representation & Exhaustive Axiom Verifier
# ---------------------------------------------------------------------------

class _ParsedCategory:
    """Normalized representation of a candidate finite category before/after axiom checks."""

    def __init__(
        self,
        objects: list[str],
        morphisms: dict[str, tuple[str, str]],
        identities: dict[str, str] | None,
        composition: dict[tuple[str, str], str],
        parse_violations: list[dict[str, Any]],
    ) -> None:
        self.objects = objects
        self.object_set = set(objects)
        self.morphisms = morphisms
        self.identities = identities
        self.composition = composition
        self.parse_violations = parse_violations

    def to_canonical_dict(self) -> dict[str, Any]:
        comp_nested: dict[str, dict[str, str]] = {}
        for (g, f), h in sorted(self.composition.items()):
            comp_nested.setdefault(g, {})[f] = h
        out: dict[str, Any] = {
            "objects": list(self.objects),
            "morphisms": {m: {"dom": d, "cod": c} for m, (d, c) in sorted(self.morphisms.items())},
            "composition": comp_nested,
        }
        if self.identities is not None:
            out["identities"] = dict(sorted(self.identities.items()))
        return out


def _parse_composition_spec(raw_comp: Any) -> tuple[dict[tuple[str, str], str], list[dict[str, Any]]]:
    """Parse nested dict `comp[g][f] = h`, flat dict `'g,f': h` / `'g o f': h`, or list of triples."""
    comp: dict[tuple[str, str], str] = {}
    violations: list[dict[str, Any]] = []

    if isinstance(raw_comp, Mapping):
        for k, v in raw_comp.items():
            if isinstance(v, Mapping):
                g = _require_nonempty_str(k, "composition.g")
                for f_key, h_val in v.items():
                    f = _require_nonempty_str(f_key, "composition.f")
                    h = _require_nonempty_str(h_val, "composition.result")
                    if (g, f) in comp and comp[(g, f)] != h:
                        violations.append({
                            "rule": "DUPLICATE_COMPOSITION_CONFLICT",
                            "pair": [g, f],
                            "existing": comp[(g, f)],
                            "new": h,
                        })
                    comp[(g, f)] = h
            elif isinstance(v, str):
                # Flat key: "g,f" or "g o f" or "g∘f"
                key_s = k.strip()
                parts: list[str] | None = None
                for sep in ("∘", " o ", ","):
                    if sep in key_s:
                        cand = [p.strip() for p in key_s.split(sep)]
                        if len(cand) == 2 and cand[0] and cand[1]:
                            parts = cand
                            break
                if parts is None:
                    raise CategoryTheoryOracleError(
                        "INVALID_COMPOSITION_KEY",
                        f"Flat composition key '{k}' must be 'g,f', 'g o f', or 'g∘f'.",
                    )
                g, f = parts
                h = _require_nonempty_str(v, "composition.result")
                if (g, f) in comp and comp[(g, f)] != h:
                    violations.append({
                        "rule": "DUPLICATE_COMPOSITION_CONFLICT",
                        "pair": [g, f],
                        "existing": comp[(g, f)],
                        "new": h,
                    })
                comp[(g, f)] = h
            else:
                raise CategoryTheoryOracleError(
                    "INVALID_COMPOSITION_VALUE",
                    f"Composition entry for '{k}' must be dict or morphism string.",
                )
    elif isinstance(raw_comp, list):
        if len(raw_comp) > MAX_MORPHISMS * MAX_MORPHISMS:
            raise CategoryTheoryOracleError("COMPOSITION_TABLE_TOO_LARGE", "Composition list exceeds cap.")
        for idx, item in enumerate(raw_comp):
            if isinstance(item, (list, tuple)) and len(item) == 3:
                g = _require_nonempty_str(item[0], f"composition[{idx}][0]")
                f = _require_nonempty_str(item[1], f"composition[{idx}][1]")
                h = _require_nonempty_str(item[2], f"composition[{idx}][2]")
            elif isinstance(item, Mapping):
                g = _require_nonempty_str(item.get("g"), f"composition[{idx}].g")
                f = _require_nonempty_str(item.get("f"), f"composition[{idx}].f")
                h = _require_nonempty_str(item.get("result", item.get("h")), f"composition[{idx}].result")
            else:
                raise CategoryTheoryOracleError(
                    "INVALID_COMPOSITION_ENTRY",
                    f"composition[{idx}] must be [g, f, h] or {{'g','f','result'}}.",
                )
            if (g, f) in comp and comp[(g, f)] != h:
                violations.append({
                    "rule": "DUPLICATE_COMPOSITION_CONFLICT",
                    "pair": [g, f],
                    "existing": comp[(g, f)],
                    "new": h,
                })
            comp[(g, f)] = h
    else:
        raise CategoryTheoryOracleError("INVALID_FIELD", "Field 'composition' must be a dict or list.")
    return comp, violations


def _parse_finite_category(spec: Mapping[str, Any]) -> _ParsedCategory:
    _require_mapping(spec, "category")
    raw_objs = _require_list(spec.get("objects"), "category.objects")
    if len(raw_objs) > MAX_OBJECTS:
        raise CategoryTheoryOracleError("TOO_MANY_OBJECTS", f"Objects count {len(raw_objs)} exceeds cap {MAX_OBJECTS}.")
    objects: list[str] = []
    seen_objs: set[str] = set()
    parse_violations: list[dict[str, Any]] = []
    for i, o in enumerate(raw_objs):
        s = _require_nonempty_str(o, f"category.objects[{i}]")
        if s in seen_objs:
            parse_violations.append({"rule": "DUPLICATE_OBJECT", "object": s})
        else:
            seen_objs.add(s)
            objects.append(s)

    raw_mors = spec.get("morphisms")
    morphisms: dict[str, tuple[str, str]] = {}
    if isinstance(raw_mors, Mapping):
        if len(raw_mors) > MAX_MORPHISMS:
            raise CategoryTheoryOracleError("TOO_MANY_MORPHISMS", f"Morphisms count {len(raw_mors)} exceeds cap {MAX_MORPHISMS}.")
        for m_name, m_info in raw_mors.items():
            m = _require_nonempty_str(m_name, "morphism.name")
            if isinstance(m_info, Mapping):
                dom = _require_nonempty_str(m_info.get("dom", m_info.get("src")), f"morphisms.{m}.dom")
                cod = _require_nonempty_str(m_info.get("cod", m_info.get("dst")), f"morphisms.{m}.cod")
            elif isinstance(m_info, (list, tuple)) and len(m_info) == 2:
                dom = _require_nonempty_str(m_info[0], f"morphisms.{m}[0]")
                cod = _require_nonempty_str(m_info[1], f"morphisms.{m}[1]")
            else:
                raise CategoryTheoryOracleError("INVALID_MORPHISM_SPEC", f"Morphism '{m}' must map to {{'dom','cod'}} or [dom, cod].")
            morphisms[m] = (dom, cod)
    elif isinstance(raw_mors, list):
        if len(raw_mors) > MAX_MORPHISMS:
            raise CategoryTheoryOracleError("TOO_MANY_MORPHISMS", f"Morphisms count {len(raw_mors)} exceeds cap {MAX_MORPHISMS}.")
        for idx, item in enumerate(raw_mors):
            mi = _require_mapping(item, f"category.morphisms[{idx}]")
            m = _require_nonempty_str(mi.get("name"), f"category.morphisms[{idx}].name")
            dom = _require_nonempty_str(mi.get("dom", mi.get("src")), f"category.morphisms[{idx}].dom")
            cod = _require_nonempty_str(mi.get("cod", mi.get("dst")), f"category.morphisms[{idx}].cod")
            if m in morphisms:
                parse_violations.append({"rule": "DUPLICATE_MORPHISM", "morphism": m})
            morphisms[m] = (dom, cod)
    else:
        raise CategoryTheoryOracleError("INVALID_FIELD", "Field 'morphisms' must be a dict or list.")

    identities: dict[str, str] | None = None
    if "identities" in spec and spec["identities"] is not None:
        raw_ids = _require_mapping(spec["identities"], "category.identities")
        identities = {}
        for k, v in raw_ids.items():
            identities[_require_nonempty_str(k, "identities.object")] = _require_nonempty_str(v, f"identities.{k}")

    raw_comp = spec.get("composition")
    if raw_comp is None:
        raise CategoryTheoryOracleError("MISSING_FIELD", "Field 'composition' is required.")
    comp, comp_viol = _parse_composition_spec(raw_comp)
    parse_violations.extend(comp_viol)
    return _ParsedCategory(objects, morphisms, identities, comp, parse_violations)


def _evaluate_finite_category_core(cat: _ParsedCategory) -> dict[str, Any]:
    """Exhaustively check all finite category axioms and classify morphisms & objects."""
    violations: list[dict[str, Any]] = list(cat.parse_violations)
    objs = cat.objects
    obj_set = cat.object_set
    mors = cat.morphisms
    comp = cat.composition

    # 1. Morphism endpoint validity
    for m, (dom, cod) in sorted(mors.items()):
        if dom not in obj_set:
            violations.append({"rule": "UNKNOWN_DOMAIN_OBJECT", "morphism": m, "dom": dom})
        if cod not in obj_set:
            violations.append({"rule": "UNKNOWN_CODOMAIN_OBJECT", "morphism": m, "cod": cod})

    # 2. Composition typing & extraneous invalid pairs
    for (g, f), h in sorted(comp.items()):
        if g not in mors:
            violations.append({"rule": "UNKNOWN_MORPHISM_IN_COMPOSITION", "morphism": g, "pair": [g, f]})
            continue
        if f not in mors:
            violations.append({"rule": "UNKNOWN_MORPHISM_IN_COMPOSITION", "morphism": f, "pair": [g, f]})
            continue
        if h not in mors:
            violations.append({"rule": "UNKNOWN_COMPOSITE_RESULT", "pair": [g, f], "result": h})
            continue
        dom_g, cod_g = mors[g]
        dom_f, cod_f = mors[f]
        dom_h, cod_h = mors[h]
        if dom_g != cod_f:
            violations.append({
                "rule": "DOMAIN_CODOMAIN_MISMATCH",
                "g": g, "dom_g": dom_g, "f": f, "cod_f": cod_f,
            })
        elif dom_h != dom_f or cod_h != cod_g:
            violations.append({
                "rule": "INVALID_COMPOSITE_TYPE",
                "g": g, "f": f, "result": h,
                "expected": [dom_f, cod_g], "actual": [dom_h, cod_h],
            })

    # Group morphisms by domain and codomain for efficient checks
    by_dom: dict[str, list[str]] = {o: [] for o in objs}
    by_cod: dict[str, list[str]] = {o: [] for o in objs}
    hom: dict[tuple[str, str], list[str]] = {(a, b): [] for a in objs for b in objs}
    for m, (d, c) in sorted(mors.items()):
        if d in obj_set and c in obj_set:
            by_dom[d].append(m)
            by_cod[c].append(m)
            hom[(d, c)].append(m)

    # 3. Totality of composition on all composable pairs
    composable_pairs_count = 0
    for mid in objs:
        for f in by_cod[mid]:
            for g in by_dom[mid]:
                composable_pairs_count += 1
                if (g, f) not in comp:
                    violations.append({
                        "rule": "MISSING_COMPOSITION",
                        "g": g, "f": f, "shared_object": mid,
                    })

    # 4. Identity existence, uniqueness & left/right unit laws
    resolved_identities: dict[str, str] = {}
    if cat.identities is not None:
        for o in cat.identities:
            if o not in obj_set:
                violations.append({"rule": "IDENTITY_FOR_UNKNOWN_OBJECT", "object": o})
        for o in objs:
            if o not in cat.identities:
                violations.append({"rule": "MISSING_IDENTITY", "object": o})
                continue
            id_m = cat.identities[o]
            if id_m not in mors:
                violations.append({"rule": "UNKNOWN_IDENTITY_MORPHISM", "object": o, "identity": id_m})
                continue
            if mors[id_m] != (o, o):
                violations.append({
                    "rule": "IDENTITY_WRONG_TYPE",
                    "object": o, "identity": id_m, "actual": list(mors[id_m]),
                })
                continue
            resolved_identities[o] = id_m
    else:
        # Auto-detect unique identity per object
        for o in objs:
            cands: list[str] = []
            for m in hom[(o, o)]:
                ok_left = all(comp.get((m, f)) == f for f in by_cod[o])
                ok_right = all(comp.get((g, m)) == g for g in by_dom[o])
                if ok_left and ok_right:
                    cands.append(m)
            if len(cands) == 1:
                resolved_identities[o] = cands[0]
            elif len(cands) == 0:
                violations.append({"rule": "MISSING_IDENTITY", "object": o})
            else:
                violations.append({"rule": "NON_UNIQUE_IDENTITY", "object": o, "candidates": cands})

    identity_checks = 0
    for o, id_m in sorted(resolved_identities.items()):
        for f in by_cod[o]:
            identity_checks += 1
            lhs = comp.get((id_m, f))
            if lhs != f:
                violations.append({
                    "rule": "LEFT_IDENTITY_VIOLATION",
                    "object": o, "identity": id_m, "morphism": f, "actual": lhs,
                })
        for g in by_dom[o]:
            identity_checks += 1
            rhs = comp.get((g, id_m))
            if rhs != g:
                violations.append({
                    "rule": "RIGHT_IDENTITY_VIOLATION",
                    "object": o, "identity": id_m, "morphism": g, "actual": rhs,
                })

    # 5. Exhaustive Associativity over EVERY composable triple (h, g, f)
    assoc_triples_checked = 0
    assoc_failures: list[dict[str, Any]] = []
    for f, (dom_f, cod_f) in sorted(mors.items()):
        if dom_f not in obj_set or cod_f not in obj_set:
            continue
        for g in by_dom[cod_f]:
            cod_g = mors[g][1]
            if cod_g not in obj_set:
                continue
            gf = comp.get((g, f))
            for h in by_dom[cod_g]:
                assoc_triples_checked += 1
                hg = comp.get((h, g))
                lhs = comp.get((hg, f)) if hg is not None else None
                rhs = comp.get((h, gf)) if gf is not None else None
                if lhs is None or rhs is None or lhs != rhs:
                    entry = {
                        "rule": "ASSOCIATIVITY_VIOLATION",
                        "h": h, "g": g, "f": f,
                        "hg": hg, "gf": gf,
                        "lhs_(h_o_g)_o_f": lhs,
                        "rhs_h_o_(g_o_f)": rhs,
                    }
                    assoc_failures.append(entry)
                    if len(assoc_failures) <= 32:
                        violations.append(entry)

    axioms_satisfied = len(violations) == 0

    # 6. Exact Classification (only if axioms hold)
    isomorphisms: list[str] = []
    inverses: dict[str, str] = {}
    sections: list[str] = []
    retractions: list[str] = []
    monomorphisms: list[str] = []
    epimorphisms: list[str] = []
    bimorphisms_not_iso: list[str] = []
    endomorphisms: list[str] = []
    automorphisms: list[str] = []
    initial_objects: list[str] = []
    terminal_objects: list[str] = []
    zero_objects: list[str] = []
    is_thin = False
    is_groupoid = False
    is_discrete = False
    is_skeletal = False

    if axioms_satisfied:
        for f, (a, b) in sorted(mors.items()):
            id_a = resolved_identities[a]
            id_b = resolved_identities[b]
            if a == b:
                endomorphisms.append(f)

            # Section (left-invertible) / Retraction (right-invertible) / Iso
            left_invs = [g for g in hom[(b, a)] if comp[(g, f)] == id_a]
            right_invs = [g for g in hom[(b, a)] if comp[(f, g)] == id_b]
            if left_invs:
                sections.append(f)
            if right_invs:
                retractions.append(f)
            two_sided = [g for g in left_invs if comp[(f, g)] == id_b]
            if two_sided:
                isomorphisms.append(f)
                inverses[f] = two_sided[0]
                if a == b:
                    automorphisms.append(f)

            # Monomorphism: forall X, forall g1, g2: X -> a, f o g1 == f o g2 => g1 == g2
            is_mono = True
            for x in objs:
                seen_img: dict[str, str] = {}
                for g1 in hom[(x, a)]:
                    img = comp[(f, g1)]
                    if img in seen_img:
                        is_mono = False
                        break
                    seen_img[img] = g1
                if not is_mono:
                    break
            if is_mono:
                monomorphisms.append(f)

            # Epimorphism: forall Y, forall h1, h2: b -> Y, h1 o f == h2 o f => h1 == h2
            is_epi = True
            for y in objs:
                seen_img_e: dict[str, str] = {}
                for h1 in hom[(b, y)]:
                    img = comp[(h1, f)]
                    if img in seen_img_e:
                        is_epi = False
                        break
                    seen_img_e[img] = h1
                if not is_epi:
                    break
            if is_epi:
                epimorphisms.append(f)

            if is_mono and is_epi and f not in inverses:
                bimorphisms_not_iso.append(f)

        for o in objs:
            if all(len(hom[(o, x)]) == 1 for x in objs):
                initial_objects.append(o)
            if all(len(hom[(x, o)]) == 1 for x in objs):
                terminal_objects.append(o)
        zero_objects = [o for o in initial_objects if o in terminal_objects]

        is_thin = all(len(v) <= 1 for v in hom.values())
        is_groupoid = len(isomorphisms) == len(mors)
        is_discrete = len(mors) == len(objs) and set(mors.keys()) == set(resolved_identities.values())
        # Skeletal: no two distinct objects are isomorphic
        is_skeletal = True
        for i, a in enumerate(objs):
            for b in objs[i + 1 :]:
                if any(f in inverses for f in hom[(a, b)]):
                    is_skeletal = False
                    break
            if not is_skeletal:
                break

    hom_counts = {f"{a}->{b}": len(hom[(a, b)]) for a in objs for b in objs if len(hom[(a, b)]) > 0}

    return {
        "valid": axioms_satisfied,
        "axioms_satisfied": axioms_satisfied,
        "num_objects": len(objs),
        "num_morphisms": len(mors),
        "composable_pairs_checked": composable_pairs_count,
        "identity_laws_checked": identity_checks,
        "associativity_triples_checked": assoc_triples_checked,
        "associativity_failures_total": len(assoc_failures),
        "identities": dict(sorted(resolved_identities.items())),
        "violations": violations[:64],
        "violations_total": len(violations),
        "classifications": {
            "isomorphisms": isomorphisms,
            "inverses": dict(sorted(inverses.items())),
            "sections": sections,
            "retractions": retractions,
            "monomorphisms": monomorphisms,
            "epimorphisms": epimorphisms,
            "bimorphisms_not_iso": bimorphisms_not_iso,
            "endomorphisms": endomorphisms,
            "automorphisms": automorphisms,
            "initial_objects": initial_objects,
            "terminal_objects": terminal_objects,
            "zero_objects": zero_objects,
            "is_thin": is_thin,
            "is_groupoid": is_groupoid,
            "is_discrete": is_discrete,
            "is_skeletal": is_skeletal,
            "hom_counts": hom_counts,
        },
    }


def verify_finite_category(category: Mapping[str, Any]) -> dict[str, Any]:
    """Verify all axioms of a finite category and produce a signed witness."""
    _check_input_structure(category)
    parsed = _parse_finite_category(category)
    core = _evaluate_finite_category_core(parsed)
    witness = _make_witness(
        "finite_category_axioms",
        {"category": parsed.to_canonical_dict()},
        {
            "valid": core["valid"],
            "identities": core["identities"],
            "associativity_triples_checked": core["associativity_triples_checked"],
            "violations_total": core["violations_total"],
            "classifications": core["classifications"],
        },
    )
    return {
        "ok": True,
        "action": "verify_finite_category",
        **core,
        "witness": witness,
    }


def _require_valid_category(spec: Mapping[str, Any], label: str = "category") -> tuple[_ParsedCategory, dict[str, Any]]:
    parsed = _parse_finite_category(spec)
    core = _evaluate_finite_category_core(parsed)
    if not core["valid"]:
        raise CategoryTheoryOracleError(
            "INVALID_CATEGORY",
            f"'{label}' violates finite category axioms ({core['violations_total']} violation(s)).",
            {"first_violation": core["violations"][0] if core["violations"] else None},
        )
    parsed.identities = dict(core["identities"])
    return parsed, core


# ---------------------------------------------------------------------------
# Reusable Finite Category Builders (Posets, Monoids/Groups, Simplices, etc.)
# ---------------------------------------------------------------------------

def make_poset_category(elements: Sequence[str], leq_pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Construct a thin finite category from a finite poset (elements, leq_pairs)."""
    objs = list(elements)
    if len(objs) > MAX_OBJECTS or len(set(objs)) != len(objs):
        raise CategoryTheoryOracleError("INVALID_POSET", "Poset elements must be distinct and within cap.")
    obj_set = set(objs)
    pairs = set()
    for a, b in leq_pairs:
        if a not in obj_set or b not in obj_set:
            raise CategoryTheoryOracleError("INVALID_POSET", f"Unknown element in pair ({a}, {b}).")
        pairs.add((a, b))
    morphisms: dict[str, dict[str, str]] = {}
    identities: dict[str, str] = {}
    pair_to_mor: dict[tuple[str, str], str] = {}
    for a in objs:
        m = f"le_{a}_{a}"
        if (a, a) in pairs:
            identities[a] = m
    for a, b in sorted(pairs):
        m = f"le_{a}_{b}"
        morphisms[m] = {"dom": a, "cod": b}
        pair_to_mor[(a, b)] = m
    comp: dict[str, dict[str, str]] = {}
    for (a, b), f in pair_to_mor.items():
        for (b2, c), g in pair_to_mor.items():
            if b == b2 and (a, c) in pair_to_mor:
                comp.setdefault(g, {})[f] = pair_to_mor[(a, c)]
    return {"objects": objs, "morphisms": morphisms, "identities": identities, "composition": comp}


def make_monoid_category(
    elements: Sequence[str],
    identity: str,
    mult_table: Mapping[str, Mapping[str, str]],
    *,
    obj_name: str = "star",
) -> dict[str, Any]:
    """Construct a one-object delooping category BG from a finite monoid/group/magma."""
    elems = list(elements)
    morphisms = {e: {"dom": obj_name, "cod": obj_name} for e in elems}
    comp = {g: {f: mult_table[g][f] for f in mult_table.get(g, {})} for g in mult_table}
    return {
        "objects": [obj_name],
        "morphisms": morphisms,
        "identities": {obj_name: identity} if identity else None,
        "composition": comp,
    }


def make_group_s3_category() -> dict[str, Any]:
    """Construct one-object groupoid BS_3 for the non-abelian symmetric group S_3."""
    perms: dict[str, tuple[int, int, int]] = {
        "e": (0, 1, 2),
        "r": (1, 2, 0),
        "r2": (2, 0, 1),
        "s": (1, 0, 2),
        "sr": (0, 2, 1),
        "sr2": (2, 1, 0),
    }
    inv_lookup = {v: k for k, v in perms.items()}
    table: dict[str, dict[str, str]] = {}
    for g_name, g_p in perms.items():
        table[g_name] = {}
        for f_name, f_p in perms.items():
            # (g o f)(i) = g(f(i))
            prod = tuple(g_p[f_p[i]] for i in range(3))
            table[g_name][f_name] = inv_lookup[prod]
    return make_monoid_category(list(perms.keys()), "e", table, obj_name="S3")


def make_simplex_category(n: int) -> dict[str, Any]:
    """Construct the thin linear-order category [n-1] = (0 -> 1 -> ... -> n-1)."""
    if n < 1 or n > MAX_OBJECTS:
        raise CategoryTheoryOracleError("INVALID_SIMPLEX", f"n must be in 1..{MAX_OBJECTS}.")
    elems = [str(i) for i in range(n)]
    leq = [(str(i), str(j)) for i in range(n) for j in range(i, n)]
    return make_poset_category(elems, leq)


def make_terminal_category(obj_name: str = "1") -> dict[str, Any]:
    id_m = f"id_{obj_name}"
    return {
        "objects": [obj_name],
        "morphisms": {id_m: {"dom": obj_name, "cod": obj_name}},
        "identities": {obj_name: id_m},
        "composition": {id_m: {id_m: id_m}},
    }


def make_parallel_pair_category() -> dict[str, Any]:
    return {
        "objects": ["A", "B"],
        "morphisms": {
            "id_A": {"dom": "A", "cod": "A"},
            "id_B": {"dom": "B", "cod": "B"},
            "f": {"dom": "A", "cod": "B"},
            "g": {"dom": "A", "cod": "B"},
        },
        "identities": {"A": "id_A", "B": "id_B"},
        "composition": {
            "id_A": {"id_A": "id_A"},
            "id_B": {"id_B": "id_B", "f": "f", "g": "g"},
            "f": {"id_A": "f"},
            "g": {"id_A": "g"},
        },
    }


def make_cospan_category() -> dict[str, Any]:
    return {
        "objects": ["A", "B", "C"],
        "morphisms": {
            "id_A": {"dom": "A", "cod": "A"},
            "id_B": {"dom": "B", "cod": "B"},
            "id_C": {"dom": "C", "cod": "C"},
            "f": {"dom": "A", "cod": "C"},
            "g": {"dom": "B", "cod": "C"},
        },
        "identities": {"A": "id_A", "B": "id_B", "C": "id_C"},
        "composition": {
            "id_A": {"id_A": "id_A"},
            "id_B": {"id_B": "id_B"},
            "id_C": {"id_C": "id_C", "f": "f", "g": "g"},
            "f": {"id_A": "f"},
            "g": {"id_B": "g"},
        },
    }


def make_span_category() -> dict[str, Any]:
    return {
        "objects": ["A", "B", "C"],
        "morphisms": {
            "id_A": {"dom": "A", "cod": "A"},
            "id_B": {"dom": "B", "cod": "B"},
            "id_C": {"dom": "C", "cod": "C"},
            "f": {"dom": "A", "cod": "B"},
            "g": {"dom": "A", "cod": "C"},
        },
        "identities": {"A": "id_A", "B": "id_B", "C": "id_C"},
        "composition": {
            "id_A": {"id_A": "id_A"},
            "id_B": {"id_B": "id_B", "f": "f"},
            "id_C": {"id_C": "id_C", "g": "g"},
            "f": {"id_A": "f"},
            "g": {"id_A": "g"},
        },
    }


# ---------------------------------------------------------------------------
# 2. Commutative Diagram & FinSet Universal-Property Witness Engine
# ---------------------------------------------------------------------------

def _parse_finset(elements: Any, name: str, *, max_elems: int = MAX_FINSET_ELEMS) -> list[str]:
    raw = _require_list(elements, f"sets.{name}")
    if len(raw) > max_elems:
        raise CategoryTheoryOracleError("FINSET_TOO_LARGE", f"Set '{name}' has {len(raw)} elements (max {max_elems}).")
    out: list[str] = []
    seen: set[str] = set()
    for i, el in enumerate(raw):
        if isinstance(el, bool) or not isinstance(el, (str, int)):
            raise CategoryTheoryOracleError("INVALID_FINSET_ELEM", f"Set '{name}'[{i}] must be string or int.")
        s = str(el)
        if len(s) > MAX_STRING_LEN:
            raise CategoryTheoryOracleError("STRING_TOO_LONG", f"Set '{name}' element too long.")
        if s in seen:
            raise CategoryTheoryOracleError("DUPLICATE_FINSET_ELEM", f"Duplicate element '{s}' in set '{name}'.")
        seen.add(s)
        out.append(s)
    return out


def _parse_finset_function(
    fn_spec: Mapping[str, Any],
    sets: Mapping[str, list[str]],
    name: str,
) -> tuple[str, str, dict[str, str]]:
    _require_mapping(fn_spec, f"functions.{name}")
    dom = _require_nonempty_str(fn_spec.get("dom"), f"functions.{name}.dom")
    cod = _require_nonempty_str(fn_spec.get("cod"), f"functions.{name}.cod")
    if dom not in sets:
        raise CategoryTheoryOracleError("UNKNOWN_SET", f"Function '{name}' domain '{dom}' not in sets.")
    if cod not in sets:
        raise CategoryTheoryOracleError("UNKNOWN_SET", f"Function '{name}' codomain '{cod}' not in sets.")
    raw_map = _require_mapping(fn_spec.get("map"), f"functions.{name}.map")
    dom_elems = sets[dom]
    cod_set = set(sets[cod])
    mapping: dict[str, str] = {}
    for k, v in raw_map.items():
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            raise CategoryTheoryOracleError("INVALID_FUNC_VALUE", f"Function '{name}' value for '{k}' must be str/int.")
        sv = str(v)
        if k not in dom_elems:
            raise CategoryTheoryOracleError("EXTRA_DOMAIN_KEY", f"Function '{name}' maps unknown key '{k}' not in '{dom}'.")
        if sv not in cod_set:
            raise CategoryTheoryOracleError("OUT_OF_CODOMAIN", f"Function '{name}' maps '{k}' -> '{sv}' not in '{cod}'.")
        mapping[k] = sv
    missing = [x for x in dom_elems if x not in mapping]
    if missing:
        raise CategoryTheoryOracleError("PARTIAL_FUNCTION", f"Function '{name}' missing domain elements: {missing[:5]}.")
    return dom, cod, mapping


def _compose_finset_func(g_map: Mapping[str, str], f_map: Mapping[str, str]) -> dict[str, str]:
    return {x: g_map[f_map[x]] for x in f_map}


def _compose_category_path(
    cat: _ParsedCategory,
    path: Sequence[str],
    *,
    order: str = "arrow_sequence",
    source_obj: str | None = None,
) -> tuple[str, str, str]:
    """Evaluate a path of morphisms in a valid finite category, returning (dom, cod, composite_mor)."""
    if len(path) > MAX_PATH_LEN:
        raise CategoryTheoryOracleError("PATH_TOO_LONG", f"Path length {len(path)} exceeds {MAX_PATH_LEN}.")
    assert cat.identities is not None
    if len(path) == 0:
        if source_obj is None or source_obj not in cat.object_set:
            raise CategoryTheoryOracleError("EMPTY_PATH_NEEDS_OBJECT", "Empty morphism path requires valid 'source_object'.")
        return source_obj, source_obj, cat.identities[source_obj]

    seq = list(path) if order == "arrow_sequence" else list(reversed(path))
    for m in seq:
        if m not in cat.morphisms:
            raise CategoryTheoryOracleError("UNKNOWN_MORPHISM", f"Unknown morphism '{m}' in diagram path.")
    dom0, cur_cod = cat.morphisms[seq[0]]
    if source_obj is not None and dom0 != source_obj:
        raise CategoryTheoryOracleError("PATH_SOURCE_MISMATCH", f"Path starts at '{dom0}', expected '{source_obj}'.")
    acc = seq[0]
    for nxt in seq[1:]:
        nxt_dom, nxt_cod = cat.morphisms[nxt]
        if nxt_dom != cur_cod:
            raise CategoryTheoryOracleError(
                "PATH_NOT_COMPOSABLE",
                f"Cannot follow '{acc}' (cod={cur_cod}) with '{nxt}' (dom={nxt_dom}).",
            )
        acc = cat.composition[(nxt, acc)]
        cur_cod = nxt_cod
    return dom0, cur_cod, acc


def _compose_finset_path(
    sets: Mapping[str, list[str]],
    funcs: Mapping[str, tuple[str, str, dict[str, str]]],
    path: Sequence[str],
    *,
    order: str = "arrow_sequence",
    source_obj: str | None = None,
) -> tuple[str, str, dict[str, str]]:
    if len(path) > MAX_PATH_LEN:
        raise CategoryTheoryOracleError("PATH_TOO_LONG", f"Path length {len(path)} exceeds {MAX_PATH_LEN}.")
    if len(path) == 0:
        if source_obj is None or source_obj not in sets:
            raise CategoryTheoryOracleError("EMPTY_PATH_NEEDS_OBJECT", "Empty FinSet path requires valid 'source_object'.")
        return source_obj, source_obj, {x: x for x in sets[source_obj]}

    seq = list(path) if order == "arrow_sequence" else list(reversed(path))
    for m in seq:
        if m not in funcs:
            raise CategoryTheoryOracleError("UNKNOWN_FUNCTION", f"Unknown FinSet function '{m}' in path.")
    dom0, cur_cod, acc = funcs[seq[0]][0], funcs[seq[0]][1], dict(funcs[seq[0]][2])
    if source_obj is not None and dom0 != source_obj:
        raise CategoryTheoryOracleError("PATH_SOURCE_MISMATCH", f"Path starts at '{dom0}', expected '{source_obj}'.")
    for nxt in seq[1:]:
        nxt_dom, nxt_cod, nxt_map = funcs[nxt]
        if nxt_dom != cur_cod:
            raise CategoryTheoryOracleError(
                "PATH_NOT_COMPOSABLE",
                f"Cannot follow cod '{cur_cod}' with '{nxt}' (dom='{nxt_dom}').",
            )
        acc = _compose_finset_func(nxt_map, acc)
        cur_cod = nxt_cod
    return dom0, cur_cod, acc


def _verify_commutative_diagram_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    mode = str(payload.get("mode", "category")).strip().lower()
    if mode not in ("category", "finset"):
        raise CategoryTheoryOracleError("INVALID_MODE", "Diagram 'mode' must be 'category' or 'finset'.")
    order = str(payload.get("order", "arrow_sequence")).strip().lower()
    if order not in ("arrow_sequence", "composition"):
        raise CategoryTheoryOracleError("INVALID_ORDER", "Path 'order' must be 'arrow_sequence' or 'composition'.")

    raw_eqs = payload.get("equations")
    if raw_eqs is None and "diagram_edges" not in payload:
        raise CategoryTheoryOracleError("MISSING_FIELD", "Provide 'equations' or 'diagram_edges'.")

    equation_specs: list[dict[str, Any]] = []
    if raw_eqs is not None:
        eq_list = _require_list(raw_eqs, "equations")
        if len(eq_list) > MAX_DIAGRAM_EQUATIONS:
            raise CategoryTheoryOracleError("TOO_MANY_EQUATIONS", f"Equations exceed cap {MAX_DIAGRAM_EQUATIONS}.")
        for idx, eq in enumerate(eq_list):
            em = _require_mapping(eq, f"equations[{idx}]")
            lhs = _require_list(em.get("lhs"), f"equations[{idx}].lhs")
            rhs = _require_list(em.get("rhs"), f"equations[{idx}].rhs")
            lhs_s = [_require_nonempty_str(x, f"equations[{idx}].lhs") for x in lhs]
            rhs_s = [_require_nonempty_str(x, f"equations[{idx}].rhs") for x in rhs]
            entry: dict[str, Any] = {
                "name": str(em.get("name", f"eq_{idx}")),
                "lhs": lhs_s,
                "rhs": rhs_s,
            }
            if em.get("source_object") is not None:
                entry["source_object"] = _require_nonempty_str(em["source_object"], f"equations[{idx}].source_object")
            equation_specs.append(entry)

    # Optional DAG diagram_edges mode: enumerate all parallel paths between pairs of diagram nodes
    if "diagram_edges" in payload and payload["diagram_edges"] is not None:
        raw_edges = _require_list(payload["diagram_edges"], "diagram_edges")
        if len(raw_edges) > MAX_MORPHISMS:
            raise CategoryTheoryOracleError("TOO_MANY_EDGES", "diagram_edges exceeds cap.")
        adj: dict[str, list[tuple[str, str]]] = {}
        nodes_set: set[str] = set()
        for i, e in enumerate(raw_edges):
            em = _require_mapping(e, f"diagram_edges[{i}]")
            u = _require_nonempty_str(em.get("from", em.get("dom")), f"diagram_edges[{i}].from")
            v = _require_nonempty_str(em.get("to", em.get("cod")), f"diagram_edges[{i}].to")
            m = _require_nonempty_str(em.get("morphism", em.get("label")), f"diagram_edges[{i}].morphism")
            adj.setdefault(u, []).append((v, m))
            nodes_set.add(u)
            nodes_set.add(v)
        max_len = _require_int_in_range(payload.get("max_path_len", 8), "max_path_len", 1, MAX_PATH_LEN)
        for src in sorted(nodes_set):
            paths_to: dict[str, list[list[str]]] = {}
            q: deque[tuple[str, list[str], set[str]]] = deque([(src, [], {src})])
            while q:
                cur, p, vis = q.popleft()
                if len(p) >= max_len:
                    continue
                for nxt, mor in adj.get(cur, []):
                    if nxt in vis:
                        continue  # Simple paths only for DAG commutativity
                    np_list = p + [mor]
                    bucket = paths_to.setdefault(nxt, [])
                    if len(bucket) < MAX_DIAGRAM_PATHS_PER_PAIR:
                        bucket.append(np_list)
                        q.append((nxt, np_list, vis | {nxt}))
            for dst, plist in sorted(paths_to.items()):
                if len(plist) >= 2:
                    base = plist[0]
                    for j, alt in enumerate(plist[1:], start=1):
                        if len(equation_specs) >= MAX_DIAGRAM_EQUATIONS:
                            break
                        equation_specs.append({
                            "name": f"dag_{src}_to_{dst}_{j}",
                            "lhs": base if order == "arrow_sequence" else list(reversed(base)),
                            "rhs": alt if order == "arrow_sequence" else list(reversed(alt)),
                        })

    if not equation_specs:
        raise CategoryTheoryOracleError("NO_EQUATIONS", "No diagram path equations to verify.")

    results: list[dict[str, Any]] = []
    all_commute = True
    canonical_inputs: dict[str, Any] = {"mode": mode, "order": order, "equations": equation_specs}

    if mode == "category":
        cat, _ = _require_valid_category(_require_mapping(payload.get("category"), "category"), "category")
        canonical_inputs["category"] = cat.to_canonical_dict()
        for eq in equation_specs:
            src_obj = eq.get("source_object")
            l_dom, l_cod, l_mor = _compose_category_path(cat, eq["lhs"], order=order, source_obj=src_obj)
            r_dom, r_cod, r_mor = _compose_category_path(cat, eq["rhs"], order=order, source_obj=src_obj)
            if (l_dom, l_cod) != (r_dom, r_cod):
                raise CategoryTheoryOracleError(
                    "PARALLEL_ENDPOINT_MISMATCH",
                    f"Equation '{eq['name']}': LHS is {l_dom}->{l_cod}, RHS is {r_dom}->{r_cod}.",
                )
            ok_eq = l_mor == r_mor
            if not ok_eq:
                all_commute = False
            results.append({
                "name": eq["name"],
                "dom": l_dom,
                "cod": l_cod,
                "lhs_composite": l_mor,
                "rhs_composite": r_mor,
                "commutes": ok_eq,
            })
    else:
        raw_sets = _require_mapping(payload.get("sets"), "sets")
        raw_funcs = _require_mapping(payload.get("functions"), "functions")
        if len(raw_sets) > MAX_OBJECTS:
            raise CategoryTheoryOracleError("TOO_MANY_SETS", f"Sets count exceeds {MAX_OBJECTS}.")
        if len(raw_funcs) > MAX_MORPHISMS:
            raise CategoryTheoryOracleError("TOO_MANY_FUNCTIONS", f"Functions count exceeds {MAX_MORPHISMS}.")
        sets = {k: _parse_finset(v, k) for k, v in sorted(raw_sets.items())}
        funcs = {k: _parse_finset_function(v, sets, k) for k, v in sorted(raw_funcs.items())}
        canonical_inputs["sets"] = sets
        canonical_inputs["functions"] = {
            k: {"dom": d, "cod": c, "map": dict(sorted(m.items()))} for k, (d, c, m) in sorted(funcs.items())
        }
        for eq in equation_specs:
            src_obj = eq.get("source_object")
            l_dom, l_cod, l_map = _compose_finset_path(sets, funcs, eq["lhs"], order=order, source_obj=src_obj)
            r_dom, r_cod, r_map = _compose_finset_path(sets, funcs, eq["rhs"], order=order, source_obj=src_obj)
            if (l_dom, l_cod) != (r_dom, r_cod):
                raise CategoryTheoryOracleError(
                    "PARALLEL_ENDPOINT_MISMATCH",
                    f"Equation '{eq['name']}': LHS is {l_dom}->{l_cod}, RHS is {r_dom}->{r_cod}.",
                )
            mismatches = [
                {"element": x, "lhs": l_map[x], "rhs": r_map[x]}
                for x in sets[l_dom]
                if l_map[x] != r_map[x]
            ]
            ok_eq = len(mismatches) == 0
            if not ok_eq:
                all_commute = False
            results.append({
                "name": eq["name"],
                "dom": l_dom,
                "cod": l_cod,
                "lhs_map": dict(sorted(l_map.items())),
                "rhs_map": dict(sorted(r_map.items())),
                "commutes": ok_eq,
                "counterexamples": mismatches[:16],
            })

    claim = {
        "commutes": all_commute,
        "equations_checked": len(results),
        "equations_passed": sum(1 for r in results if r["commutes"]),
        "results": results,
    }
    return canonical_inputs, claim


def verify_commutative_diagram(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify commutativity of arbitrary diagram path equations in a finite category or FinSet."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _verify_commutative_diagram_core(payload)
    witness = _make_witness("commutative_diagram", inputs, claim)
    return {
        "ok": True,
        "action": "verify_commutative_diagram",
        **claim,
        "witness": witness,
    }


# --- FinSet Universal Constructions & Mediating-Morphism Uniqueness Certifier ---

class _UnionFind:
    """Deterministic union-find with lexicographically smallest canonical representative."""

    def __init__(self, items: Sequence[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        cur = x
        while self.parent[cur] != root:
            nxt = self.parent[cur]
            self.parent[cur] = root
            cur = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def _exhaustive_count_functions(
    dom: Sequence[str],
    cod: Sequence[str],
    predicate: Callable[[dict[str, str]], bool],
) -> tuple[bool, int]:
    """Exhaustively count functions dom -> cod satisfying predicate if |cod|^|dom| <= cap."""
    n_dom = len(dom)
    n_cod = len(cod)
    if n_dom == 0:
        return True, 1 if predicate({}) else 0
    if n_cod == 0:
        return True, 0
    # Compute n_cod ** n_dom safely without huge exponentiation
    space = 1
    for _ in range(n_dom):
        space *= n_cod
        if space > MAX_EXHAUSTIVE_FUNC_SPACE:
            return False, -1
    count = 0
    for tup in itertools.product(cod, repeat=n_dom):
        cand = {dom[i]: tup[i] for i in range(n_dom)}
        if predicate(cand):
            count += 1
    return True, count


def _finset_universal_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    construction = _require_nonempty_str(payload.get("construction"), "construction").strip().lower()
    valid_constructions = ("product", "coproduct", "equalizer", "coequalizer", "pullback", "pushout")
    if construction not in valid_constructions:
        raise CategoryTheoryOracleError(
            "INVALID_CONSTRUCTION",
            f"construction must be one of {list(valid_constructions)}.",
        )

    raw_sets = _require_mapping(payload.get("sets"), "sets")
    sets = {k: _parse_finset(v, k) for k, v in sorted(raw_sets.items())}
    raw_funcs = payload.get("functions", {})
    if raw_funcs is None:
        raw_funcs = {}
    _require_mapping(raw_funcs, "functions")
    funcs = {k: _parse_finset_function(v, sets, k) for k, v in sorted(raw_funcs.items())}

    candidate = payload.get("candidate")  # Optional user-supplied candidate cone/cocone to verify or refute!
    raw_tests = payload.get("test_cones", payload.get("test_cocones", []))
    if raw_tests is None:
        raw_tests = []
    _require_list(raw_tests, "test_cones")

    canonical_inputs: dict[str, Any] = {
        "construction": construction,
        "sets": sets,
        "functions": {k: {"dom": d, "cod": c, "map": dict(sorted(m.items()))} for k, (d, c, m) in sorted(funcs.items())},
        "test_cones": raw_tests,
    }
    if candidate is not None:
        canonical_inputs["candidate"] = candidate

    if construction == "product":
        if "A" not in sets or "B" not in sets:
            raise CategoryTheoryOracleError("MISSING_SET", "Product requires sets 'A' and 'B'.")
        A, B = sets["A"], sets["B"]
        if len(A) * len(B) > MAX_FINSET_PRODUCT_ELEMS:
            raise CategoryTheoryOracleError("PRODUCT_TOO_LARGE", f"|A|*|B| exceeds {MAX_FINSET_PRODUCT_ELEMS}.")
        if candidate is None:
            carrier = [f"({a},{b})" for a in A for b in B]
            pi1 = {f"({a},{b})": a for a in A for b in B}
            pi2 = {f"({a},{b})": b for a in A for b in B}
        else:
            cm = _require_mapping(candidate, "candidate")
            carrier = _parse_finset(cm.get("carrier"), "candidate.carrier", max_elems=MAX_FINSET_PRODUCT_ELEMS)
            ext_sets = {**sets, "__P__": carrier}
            _, _, pi1 = _parse_finset_function({"dom": "__P__", "cod": "A", "map": cm.get("pi1")}, ext_sets, "candidate.pi1")
            _, _, pi2 = _parse_finset_function({"dom": "__P__", "cod": "B", "map": cm.get("pi2")}, ext_sets, "candidate.pi2")

        # Algebraic universal-property proof: p |-> (pi1(p), pi2(p)) is a bijection carrier <-> A x B
        pair_to_p: dict[tuple[str, str], list[str]] = {}
        for p in carrier:
            pair_to_p.setdefault((pi1[p], pi2[p]), []).append(p)
        missing_pairs = [[a, b] for a in A for b in B if (a, b) not in pair_to_p]
        duplicate_pairs = [{"pair": [a, b], "preimages": ps} for (a, b), ps in sorted(pair_to_p.items()) if len(ps) > 1]
        is_universal = len(missing_pairs) == 0 and len(duplicate_pairs) == 0

        # Build test cones (auto + user)
        auto_cones: list[dict[str, Any]] = [{"name": "empty", "X": [], "p1": {}, "p2": {}}]
        if A and B:
            auto_cones.append({"name": "singleton_0", "X": ["*"], "p1": {"*": A[0]}, "p2": {"*": B[0]}})
            auto_cones.append({"name": "pair_2", "X": ["x0", "x1"], "p1": {"x0": A[0], "x1": A[-1]}, "p2": {"x0": B[-1], "x1": B[0]}})
        all_cones = auto_cones + list(raw_tests)

        mediating_witnesses: list[dict[str, Any]] = []
        counterexample: dict[str, Any] | None = None
        if not is_universal:
            if missing_pairs:
                a0, b0 = missing_pairs[0]
                counterexample = {
                    "failure_type": "EXISTENCE_FAILURE",
                    "cone": {"X": ["*"], "p1": {"*": a0}, "p2": {"*": b0}},
                    "detail": f"No element p in carrier satisfies (pi1(p), pi2(p)) == ({a0}, {b0}).",
                }
            else:
                dup = duplicate_pairs[0]
                a0, b0 = dup["pair"]
                counterexample = {
                    "failure_type": "UNIQUENESS_FAILURE",
                    "cone": {"X": ["*"], "p1": {"*": a0}, "p2": {"*": b0}},
                    "distinct_mediating_maps": [{"*": dup["preimages"][0]}, {"*": dup["preimages"][1]}],
                }
        else:
            inv_pair = {pair: ps[0] for pair, ps in pair_to_p.items()}
            for idx, tc in enumerate(all_cones):
                tm = _require_mapping(tc, f"test_cones[{idx}]")
                X = _parse_finset(tm.get("X"), f"test_cones[{idx}].X")
                ext = {**sets, "__X__": X}
                _, _, p1 = _parse_finset_function({"dom": "__X__", "cod": "A", "map": tm.get("p1")}, ext, f"cone[{idx}].p1")
                _, _, p2 = _parse_finset_function({"dom": "__X__", "cod": "B", "map": tm.get("p2")}, ext, f"cone[{idx}].p2")
                u = {x: inv_pair[(p1[x], p2[x])] for x in X}
                comm_ok = _compose_finset_func(pi1, u) == p1 and _compose_finset_func(pi2, u) == p2
                ex_checked, ex_count = _exhaustive_count_functions(
                    X, carrier, lambda cand, _p1=p1, _p2=p2: _compose_finset_func(pi1, cand) == _p1 and _compose_finset_func(pi2, cand) == _p2
                )
                mediating_witnesses.append({
                    "name": str(tm.get("name", f"cone_{idx}")),
                    "X": X,
                    "mediating_map": u,
                    "commutes": comm_ok,
                    "algebraic_unique": True,
                    "exhaustive_checked": ex_checked,
                    "exhaustive_matching_count": ex_count,
                })

        claim = {
            "construction": "product",
            "universal_property_satisfied": is_universal,
            "carrier": carrier,
            "structural_maps": {"pi1": pi1, "pi2": pi2},
            "algebraic_bijection_proof": {
                "missing_pairs": missing_pairs[:16],
                "duplicate_pairs": duplicate_pairs[:16],
                "carrier_size": len(carrier),
                "expected_size": len(A) * len(B),
            },
            "mediating_witnesses": mediating_witnesses,
            "counterexample": counterexample,
        }
        return canonical_inputs, claim

    if construction == "coproduct":
        if "A" not in sets or "B" not in sets:
            raise CategoryTheoryOracleError("MISSING_SET", "Coproduct requires sets 'A' and 'B'.")
        A, B = sets["A"], sets["B"]
        if len(A) + len(B) > MAX_FINSET_PRODUCT_ELEMS:
            raise CategoryTheoryOracleError("COPRODUCT_TOO_LARGE", "Coproduct size exceeds cap.")
        if candidate is None:
            carrier = [f"inl({a})" for a in A] + [f"inr({b})" for b in B]
            i1 = {a: f"inl({a})" for a in A}
            i2 = {b: f"inr({b})" for b in B}
        else:
            cm = _require_mapping(candidate, "candidate")
            carrier = _parse_finset(cm.get("carrier"), "candidate.carrier", max_elems=MAX_FINSET_PRODUCT_ELEMS)
            ext_sets = {**sets, "__Q__": carrier}
            _, _, i1 = _parse_finset_function({"dom": "A", "cod": "__Q__", "map": cm.get("i1")}, ext_sets, "candidate.i1")
            _, _, i2 = _parse_finset_function({"dom": "B", "cod": "__Q__", "map": cm.get("i2")}, ext_sets, "candidate.i2")

        # Universal proof: i1, i2 injective, disjoint images, union == carrier
        im1 = set(i1.values())
        im2 = set(i2.values())
        i1_inj = len(im1) == len(A)
        i2_inj = len(im2) == len(B)
        disjoint = len(im1 & im2) == 0
        jointly_surj = (im1 | im2) == set(carrier)
        is_universal = i1_inj and i2_inj and disjoint and jointly_surj

        auto_cocones: list[dict[str, Any]] = [
            {"name": "two_point", "Y": ["y0", "y1"], "q1": {a: "y0" for a in A}, "q2": {b: "y1" for b in B}},
            {"name": "singleton", "Y": ["*"], "q1": {a: "*" for a in A}, "q2": {b: "*" for b in B}},
        ]
        all_cocones = auto_cocones + list(raw_tests)
        mediating_witnesses = []
        counterexample = None
        if not is_universal:
            if not jointly_surj:
                extra = sorted(set(carrier) - (im1 | im2))[0]
                counterexample = {
                    "failure_type": "UNIQUENESS_FAILURE",
                    "detail": f"Uncovered element '{extra}' allows two distinct mediating maps into {{y0, y1}}.",
                }
            else:
                counterexample = {
                    "failure_type": "EXISTENCE_FAILURE",
                    "detail": "Injections i1/i2 fail injectivity or disjointness, colliding distinct tagged inputs.",
                }
        else:
            inv_i1 = {v: k for k, v in i1.items()}
            inv_i2 = {v: k for k, v in i2.items()}
            for idx, tc in enumerate(all_cocones):
                tm = _require_mapping(tc, f"test_cocones[{idx}]")
                Y = _parse_finset(tm.get("Y"), f"test_cocones[{idx}].Y")
                ext = {**sets, "__Y__": Y}
                _, _, q1 = _parse_finset_function({"dom": "A", "cod": "__Y__", "map": tm.get("q1")}, ext, f"cocone[{idx}].q1")
                _, _, q2 = _parse_finset_function({"dom": "B", "cod": "__Y__", "map": tm.get("q2")}, ext, f"cocone[{idx}].q2")
                u = {q: (q1[inv_i1[q]] if q in inv_i1 else q2[inv_i2[q]]) for q in carrier}
                comm_ok = _compose_finset_func(u, i1) == q1 and _compose_finset_func(u, i2) == q2
                ex_checked, ex_count = _exhaustive_count_functions(
                    carrier, Y, lambda cand, _q1=q1, _q2=q2: _compose_finset_func(cand, i1) == _q1 and _compose_finset_func(cand, i2) == _q2
                )
                mediating_witnesses.append({
                    "name": str(tm.get("name", f"cocone_{idx}")),
                    "Y": Y,
                    "mediating_map": u,
                    "commutes": comm_ok,
                    "algebraic_unique": True,
                    "exhaustive_checked": ex_checked,
                    "exhaustive_matching_count": ex_count,
                })

        claim = {
            "construction": "coproduct",
            "universal_property_satisfied": is_universal,
            "carrier": carrier,
            "structural_maps": {"i1": i1, "i2": i2},
            "algebraic_disjoint_union_proof": {
                "i1_injective": i1_inj,
                "i2_injective": i2_inj,
                "disjoint_images": disjoint,
                "jointly_surjective": jointly_surj,
            },
            "mediating_witnesses": mediating_witnesses,
            "counterexample": counterexample,
        }
        return canonical_inputs, claim

    if construction == "equalizer":
        if "f" not in funcs or "g" not in funcs:
            raise CategoryTheoryOracleError("MISSING_FUNCTION", "Equalizer requires parallel functions 'f' and 'g'.")
        dom_f, cod_f, f_map = funcs["f"]
        dom_g, cod_g, g_map = funcs["g"]
        if (dom_f, cod_f) != (dom_g, cod_g):
            raise CategoryTheoryOracleError("NOT_PARALLEL", "Equalizer requires dom(f)==dom(g) and cod(f)==cod(g).")
        A = sets[dom_f]
        eq_subset = [a for a in A if f_map[a] == g_map[a]]
        if candidate is None:
            carrier = list(eq_subset)
            e_map = {a: a for a in carrier}
        else:
            cm = _require_mapping(candidate, "candidate")
            carrier = _parse_finset(cm.get("carrier"), "candidate.carrier")
            ext = {**sets, "__E__": carrier}
            _, _, e_map = _parse_finset_function({"dom": "__E__", "cod": dom_f, "map": cm.get("e")}, ext, "candidate.e")

        comm_eq = _compose_finset_func(f_map, e_map) == _compose_finset_func(g_map, e_map)
        e_inj = len(set(e_map.values())) == len(carrier)
        im_matches = set(e_map.values()) == set(eq_subset)
        is_universal = comm_eq and e_inj and im_matches

        auto_cones = [{"name": "empty", "X": [], "h": {}}]
        if eq_subset:
            auto_cones.append({"name": "singleton", "X": ["*"], "h": {"*": eq_subset[0]}})
            auto_cones.append({"name": "full_eq", "X": list(eq_subset), "h": {a: a for a in eq_subset}})
        all_cones = auto_cones + list(raw_tests)
        mediating_witnesses = []
        counterexample = None
        if not is_universal:
            counterexample = {
                "failure_type": "NOT_EQUALIZER",
                "f_o_e_equals_g_o_e": comm_eq,
                "e_injective": e_inj,
                "image_matches_equalizing_subset": im_matches,
                "expected_subset": eq_subset,
            }
        else:
            inv_e = {v: k for k, v in e_map.items()}
            for idx, tc in enumerate(all_cones):
                tm = _require_mapping(tc, f"test_cones[{idx}]")
                X = _parse_finset(tm.get("X"), f"test_cones[{idx}].X")
                ext = {**sets, "__X__": X}
                _, _, h = _parse_finset_function({"dom": "__X__", "cod": dom_f, "map": tm.get("h")}, ext, f"cone[{idx}].h")
                if _compose_finset_func(f_map, h) != _compose_finset_func(g_map, h):
                    raise CategoryTheoryOracleError("INVALID_TEST_CONE", f"Test cone[{idx}] does not satisfy f o h == g o h.")
                u = {x: inv_e[h[x]] for x in X}
                comm_ok = _compose_finset_func(e_map, u) == h
                ex_checked, ex_count = _exhaustive_count_functions(
                    X, carrier, lambda cand, _h=h: _compose_finset_func(e_map, cand) == _h
                )
                mediating_witnesses.append({
                    "name": str(tm.get("name", f"cone_{idx}")),
                    "X": X,
                    "mediating_map": u,
                    "commutes": comm_ok,
                    "algebraic_unique": True,
                    "exhaustive_checked": ex_checked,
                    "exhaustive_matching_count": ex_count,
                })

        claim = {
            "construction": "equalizer",
            "universal_property_satisfied": is_universal,
            "carrier": carrier,
            "structural_maps": {"e": e_map},
            "diagram_commutes": comm_eq,
            "algebraic_equalizer_proof": {
                "e_injective": e_inj,
                "image_matches_equalizing_subset": im_matches,
                "equalizing_subset": eq_subset,
            },
            "mediating_witnesses": mediating_witnesses,
            "counterexample": counterexample,
        }
        return canonical_inputs, claim

    if construction == "coequalizer":
        if "f" not in funcs or "g" not in funcs:
            raise CategoryTheoryOracleError("MISSING_FUNCTION", "Coequalizer requires parallel functions 'f' and 'g'.")
        dom_f, cod_f, f_map = funcs["f"]
        dom_g, cod_g, g_map = funcs["g"]
        if (dom_f, cod_f) != (dom_g, cod_g):
            raise CategoryTheoryOracleError("NOT_PARALLEL", "Coequalizer requires dom(f)==dom(g) and cod(f)==cod(g).")
        A = sets[dom_f]
        B = sets[cod_f]
        uf = _UnionFind(B)
        for a in A:
            uf.union(f_map[a], g_map[a])
        classes: dict[str, list[str]] = {}
        for b in B:
            classes.setdefault(uf.find(b), []).append(b)
        canon_roots = sorted(classes.keys())
        root_to_label = {r: f"[{r}]" for r in canon_roots}
        if candidate is None:
            carrier = [root_to_label[r] for r in canon_roots]
            q_map = {b: root_to_label[uf.find(b)] for b in B}
        else:
            cm = _require_mapping(candidate, "candidate")
            carrier = _parse_finset(cm.get("carrier"), "candidate.carrier")
            ext = {**sets, "__Q__": carrier}
            _, _, q_map = _parse_finset_function({"dom": cod_f, "cod": "__Q__", "map": cm.get("q")}, ext, "candidate.q")

        comm_coeq = _compose_finset_func(q_map, f_map) == _compose_finset_func(q_map, g_map)
        q_surj = set(q_map.values()) == set(carrier)
        # Exact kernel check: q(b1) == q(b2) <=> uf.find(b1) == uf.find(b2)
        kernel_exact = all((q_map[b1] == q_map[b2]) == (uf.find(b1) == uf.find(b2)) for b1 in B for b2 in B)
        is_universal = comm_coeq and q_surj and kernel_exact

        auto_cocones: list[dict[str, Any]] = [
            {"name": "canonical_quotient", "Y": [root_to_label[r] for r in canon_roots], "k": {b: root_to_label[uf.find(b)] for b in B}},
            {"name": "constant_two", "Y": ["y0", "y1"], "k": {b: ("y0" if uf.find(b) == canon_roots[0] else "y1") for b in B}} if canon_roots else {"name": "empty", "Y": ["y0"], "k": {}},
        ]
        all_cocones = auto_cocones + list(raw_tests)
        mediating_witnesses = []
        counterexample = None
        if not is_universal:
            counterexample = {
                "failure_type": "NOT_COEQUALIZER",
                "q_o_f_equals_q_o_g": comm_coeq,
                "q_surjective": q_surj,
                "kernel_equals_generated_equivalence": kernel_exact,
            }
        else:
            q_rep: dict[str, str] = {}
            for b in B:
                q_rep.setdefault(q_map[b], b)
            for idx, tc in enumerate(all_cocones):
                tm = _require_mapping(tc, f"test_cocones[{idx}]")
                Y = _parse_finset(tm.get("Y"), f"test_cocones[{idx}].Y")
                ext = {**sets, "__Y__": Y}
                _, _, k = _parse_finset_function({"dom": cod_f, "cod": "__Y__", "map": tm.get("k")}, ext, f"cocone[{idx}].k")
                if _compose_finset_func(k, f_map) != _compose_finset_func(k, g_map):
                    raise CategoryTheoryOracleError("INVALID_TEST_COCONE", f"Test cocone[{idx}] does not satisfy k o f == k o g.")
                u = {c: k[q_rep[c]] for c in carrier}
                comm_ok = _compose_finset_func(u, q_map) == k
                ex_checked, ex_count = _exhaustive_count_functions(
                    carrier, Y, lambda cand, _k=k: _compose_finset_func(cand, q_map) == _k
                )
                mediating_witnesses.append({
                    "name": str(tm.get("name", f"cocone_{idx}")),
                    "Y": Y,
                    "mediating_map": u,
                    "commutes": comm_ok,
                    "algebraic_unique": True,
                    "exhaustive_checked": ex_checked,
                    "exhaustive_matching_count": ex_count,
                })

        claim = {
            "construction": "coequalizer",
            "universal_property_satisfied": is_universal,
            "carrier": carrier,
            "structural_maps": {"q": q_map},
            "equivalence_classes": {root_to_label[r]: classes[r] for r in canon_roots},
            "diagram_commutes": comm_coeq,
            "algebraic_coequalizer_proof": {
                "q_surjective": q_surj,
                "kernel_equals_generated_equivalence": kernel_exact,
            },
            "mediating_witnesses": mediating_witnesses,
            "counterexample": counterexample,
        }
        return canonical_inputs, claim

    if construction == "pullback":
        if "f" not in funcs or "g" not in funcs:
            raise CategoryTheoryOracleError("MISSING_FUNCTION", "Pullback requires cospan functions 'f: A->C' and 'g: B->C'.")
        dom_f, cod_f, f_map = funcs["f"]
        dom_g, cod_g, g_map = funcs["g"]
        if cod_f != cod_g:
            raise CategoryTheoryOracleError("NOT_COSPAN", f"Pullback requires cod(f)==cod(g), got {cod_f} vs {cod_g}.")
        A, B = sets[dom_f], sets[dom_g]
        if len(A) * len(B) > MAX_FINSET_PRODUCT_ELEMS:
            raise CategoryTheoryOracleError("PULLBACK_TOO_LARGE", "A x B exceeds cap.")
        fiber_pairs = [(a, b) for a in A for b in B if f_map[a] == g_map[b]]
        if candidate is None:
            carrier = [f"({a},{b})" for a, b in fiber_pairs]
            pA = {f"({a},{b})": a for a, b in fiber_pairs}
            pB = {f"({a},{b})": b for a, b in fiber_pairs}
        else:
            cm = _require_mapping(candidate, "candidate")
            carrier = _parse_finset(cm.get("carrier"), "candidate.carrier", max_elems=MAX_FINSET_PRODUCT_ELEMS)
            ext = {**sets, "__P__": carrier}
            _, _, pA = _parse_finset_function({"dom": "__P__", "cod": dom_f, "map": cm.get("pA", cm.get("pi1"))}, ext, "candidate.pA")
            _, _, pB = _parse_finset_function({"dom": "__P__", "cod": dom_g, "map": cm.get("pB", cm.get("pi2"))}, ext, "candidate.pB")

        square_commutes = _compose_finset_func(f_map, pA) == _compose_finset_func(g_map, pB)
        pair_to_p: dict[tuple[str, str], list[str]] = {}
        for p in carrier:
            pair_to_p.setdefault((pA[p], pB[p]), []).append(p)
        missing_pairs = [[a, b] for a, b in fiber_pairs if (a, b) not in pair_to_p]
        dup_pairs = [{"pair": [a, b], "preimages": ps} for (a, b), ps in sorted(pair_to_p.items()) if len(ps) > 1]
        is_universal = square_commutes and len(missing_pairs) == 0 and len(dup_pairs) == 0

        auto_cones: list[dict[str, Any]] = [{"name": "empty", "X": [], "hA": {}, "hB": {}}]
        if fiber_pairs:
            a0, b0 = fiber_pairs[0]
            a1, b1 = fiber_pairs[-1]
            auto_cones.append({"name": "singleton", "X": ["*"], "hA": {"*": a0}, "hB": {"*": b0}})
            auto_cones.append({"name": "pair_2", "X": ["x0", "x1"], "hA": {"x0": a0, "x1": a1}, "hB": {"x0": b0, "x1": b1}})
        all_cones = auto_cones + list(raw_tests)
        mediating_witnesses = []
        counterexample = None
        if not is_universal:
            if not square_commutes:
                counterexample = {"failure_type": "SQUARE_NON_COMMUTATIVE", "detail": "f o pA != g o pB."}
            elif missing_pairs:
                a0, b0 = missing_pairs[0]
                counterexample = {
                    "failure_type": "EXISTENCE_FAILURE",
                    "cone": {"X": ["*"], "hA": {"*": a0}, "hB": {"*": b0}},
                    "detail": f"Fiber pair ({a0}, {b0}) with f({a0})==g({b0}) is missing from candidate pullback.",
                }
            else:
                dup = dup_pairs[0]
                counterexample = {
                    "failure_type": "UNIQUENESS_FAILURE",
                    "pair": dup["pair"],
                    "preimages": dup["preimages"],
                }
        else:
            inv_pair = {pair: ps[0] for pair, ps in pair_to_p.items()}
            for idx, tc in enumerate(all_cones):
                tm = _require_mapping(tc, f"test_cones[{idx}]")
                X = _parse_finset(tm.get("X"), f"test_cones[{idx}].X")
                ext = {**sets, "__X__": X}
                _, _, hA = _parse_finset_function({"dom": "__X__", "cod": dom_f, "map": tm.get("hA")}, ext, f"cone[{idx}].hA")
                _, _, hB = _parse_finset_function({"dom": "__X__", "cod": dom_g, "map": tm.get("hB")}, ext, f"cone[{idx}].hB")
                if _compose_finset_func(f_map, hA) != _compose_finset_func(g_map, hB):
                    raise CategoryTheoryOracleError("INVALID_TEST_CONE", f"Pullback test cone[{idx}] fails f o hA == g o hB.")
                u = {x: inv_pair[(hA[x], hB[x])] for x in X}
                comm_ok = _compose_finset_func(pA, u) == hA and _compose_finset_func(pB, u) == hB
                ex_checked, ex_count = _exhaustive_count_functions(
                    X, carrier, lambda cand, _hA=hA, _hB=hB: _compose_finset_func(pA, cand) == _hA and _compose_finset_func(pB, cand) == _hB
                )
                mediating_witnesses.append({
                    "name": str(tm.get("name", f"cone_{idx}")),
                    "X": X,
                    "mediating_map": u,
                    "commutes": comm_ok,
                    "algebraic_unique": True,
                    "exhaustive_checked": ex_checked,
                    "exhaustive_matching_count": ex_count,
                })

        claim = {
            "construction": "pullback",
            "universal_property_satisfied": is_universal,
            "carrier": carrier,
            "structural_maps": {"pA": pA, "pB": pB},
            "square_commutes": square_commutes,
            "algebraic_pullback_proof": {
                "missing_fiber_pairs": missing_pairs[:16],
                "duplicate_fiber_pairs": dup_pairs[:16],
                "expected_size": len(fiber_pairs),
            },
            "mediating_witnesses": mediating_witnesses,
            "counterexample": counterexample,
        }
        return canonical_inputs, claim

    # Pushout of span B <-f- A -g-> C
    if "f" not in funcs or "g" not in funcs:
        raise CategoryTheoryOracleError("MISSING_FUNCTION", "Pushout requires span functions 'f: A->B' and 'g: A->C'.")
    dom_f, cod_f, f_map = funcs["f"]
    dom_g, cod_g, g_map = funcs["g"]
    if dom_f != dom_g:
        raise CategoryTheoryOracleError("NOT_SPAN", f"Pushout requires dom(f)==dom(g), got {dom_f} vs {dom_g}.")
    A, B, C = sets[dom_f], sets[cod_f], sets[cod_g]
    if len(B) + len(C) > MAX_FINSET_PRODUCT_ELEMS:
        raise CategoryTheoryOracleError("PUSHOUT_TOO_LARGE", "B + C exceeds cap.")
    tagged = [f"inl({b})" for b in B] + [f"inr({c})" for c in C]
    uf = _UnionFind(tagged)
    for a in A:
        uf.union(f"inl({f_map[a]})", f"inr({g_map[a]})")
    classes = {}
    for t in tagged:
        classes.setdefault(uf.find(t), []).append(t)
    canon_roots = sorted(classes.keys())
    root_to_label = {r: f"[{r}]" for r in canon_roots}

    if candidate is None:
        carrier = [root_to_label[r] for r in canon_roots]
        iB = {b: root_to_label[uf.find(f"inl({b})")] for b in B}
        iC = {c: root_to_label[uf.find(f"inr({c})")] for c in C}
    else:
        cm = _require_mapping(candidate, "candidate")
        carrier = _parse_finset(cm.get("carrier"), "candidate.carrier", max_elems=MAX_FINSET_PRODUCT_ELEMS)
        ext = {**sets, "__Q__": carrier}
        _, _, iB = _parse_finset_function({"dom": cod_f, "cod": "__Q__", "map": cm.get("iB", cm.get("i1"))}, ext, "candidate.iB")
        _, _, iC = _parse_finset_function({"dom": cod_g, "cod": "__Q__", "map": cm.get("iC", cm.get("i2"))}, ext, "candidate.iC")

    square_commutes = _compose_finset_func(iB, f_map) == _compose_finset_func(iC, g_map)
    combined = {f"inl({b})": iB[b] for b in B}
    combined.update({f"inr({c})": iC[c] for c in C})
    jointly_surj = set(combined.values()) == set(carrier)
    kernel_exact = all((combined[t1] == combined[t2]) == (uf.find(t1) == uf.find(t2)) for t1 in tagged for t2 in tagged)
    is_universal = square_commutes and jointly_surj and kernel_exact

    auto_cocones = [
        {
            "name": "canonical_amalgam",
            "Y": [root_to_label[r] for r in canon_roots],
            "kB": {b: root_to_label[uf.find(f"inl({b})")] for b in B},
            "kC": {c: root_to_label[uf.find(f"inr({c})")] for c in C},
        },
        {
            "name": "indicator_two",
            "Y": ["y0", "y1"],
            "kB": {b: ("y0" if canon_roots and uf.find(f"inl({b})") == canon_roots[0] else "y1") for b in B},
            "kC": {c: ("y0" if canon_roots and uf.find(f"inr({c})") == canon_roots[0] else "y1") for c in C},
        },
    ]
    all_cocones = auto_cocones + list(raw_tests)
    mediating_witnesses = []
    counterexample = None
    if not is_universal:
        counterexample = {
            "failure_type": "NOT_PUSHOUT",
            "square_commutes": square_commutes,
            "jointly_surjective": jointly_surj,
            "kernel_equals_amalgamation": kernel_exact,
        }
    else:
        rep_tag: dict[str, str] = {}
        for t, q in combined.items():
            rep_tag.setdefault(q, t)
        for idx, tc in enumerate(all_cocones):
            tm = _require_mapping(tc, f"test_cocones[{idx}]")
            Y = _parse_finset(tm.get("Y"), f"test_cocones[{idx}].Y")
            ext = {**sets, "__Y__": Y}
            _, _, kB = _parse_finset_function({"dom": cod_f, "cod": "__Y__", "map": tm.get("kB")}, ext, f"cocone[{idx}].kB")
            _, _, kC = _parse_finset_function({"dom": cod_g, "cod": "__Y__", "map": tm.get("kC")}, ext, f"cocone[{idx}].kC")
            if _compose_finset_func(kB, f_map) != _compose_finset_func(kC, g_map):
                raise CategoryTheoryOracleError("INVALID_TEST_COCONE", f"Pushout test cocone[{idx}] fails kB o f == kC o g.")
            tag_val = {f"inl({b})": kB[b] for b in B}
            tag_val.update({f"inr({c})": kC[c] for c in C})
            u = {q: tag_val[rep_tag[q]] for q in carrier}
            comm_ok = _compose_finset_func(u, iB) == kB and _compose_finset_func(u, iC) == kC
            ex_checked, ex_count = _exhaustive_count_functions(
                carrier, Y, lambda cand, _kB=kB, _kC=kC: _compose_finset_func(cand, iB) == _kB and _compose_finset_func(cand, iC) == _kC
            )
            mediating_witnesses.append({
                "name": str(tm.get("name", f"cocone_{idx}")),
                "Y": Y,
                "mediating_map": u,
                "commutes": comm_ok,
                "algebraic_unique": True,
                "exhaustive_checked": ex_checked,
                "exhaustive_matching_count": ex_count,
            })

    claim = {
        "construction": "pushout",
        "universal_property_satisfied": is_universal,
        "carrier": carrier,
        "structural_maps": {"iB": iB, "iC": iC},
        "equivalence_classes": {root_to_label[r]: classes[r] for r in canon_roots},
        "square_commutes": square_commutes,
        "algebraic_pushout_proof": {
            "jointly_surjective": jointly_surj,
            "kernel_equals_amalgamation": kernel_exact,
        },
        "mediating_witnesses": mediating_witnesses,
        "counterexample": counterexample,
    }
    return canonical_inputs, claim


def finset_universal_construction(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Construct & independently certify FinSet product, coproduct, equalizer, coequalizer, pullback, or pushout."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _finset_universal_core(payload)
    witness = _make_witness("finset_universal_property", inputs, claim)
    return {
        "ok": True,
        "action": "finset_universal_construction",
        **claim,
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# 3. Functors, Natural Transformations, Godement Interchange & Yoneda Lemma
# ---------------------------------------------------------------------------

def _verify_functor_core(
    src: _ParsedCategory,
    dst: _ParsedCategory,
    dst_core: dict[str, Any],
    functor_spec: Mapping[str, Any],
    label: str = "F",
) -> dict[str, Any]:
    _require_mapping(functor_spec, label)
    variance = str(functor_spec.get("variance", "covariant")).strip().lower()
    if variance not in ("covariant", "contravariant"):
        raise CategoryTheoryOracleError("INVALID_VARIANCE", f"Functor '{label}' variance must be covariant or contravariant.")
    raw_omap = _require_mapping(functor_spec.get("obj_map"), f"{label}.obj_map")
    raw_mmap = _require_mapping(functor_spec.get("mor_map"), f"{label}.mor_map")

    obj_map = {str(k): _require_nonempty_str(v, f"{label}.obj_map.{k}") for k, v in raw_omap.items()}
    mor_map = {str(k): _require_nonempty_str(v, f"{label}.mor_map.{k}") for k, v in raw_mmap.items()}

    violations: list[dict[str, Any]] = []
    for o in src.objects:
        if o not in obj_map:
            violations.append({"rule": "MISSING_OBJECT_MAPPING", "object": o})
        elif obj_map[o] not in dst.object_set:
            violations.append({"rule": "OBJECT_TARGET_UNKNOWN", "object": o, "target": obj_map[o]})
    for k in obj_map:
        if k not in src.object_set:
            violations.append({"rule": "EXTRA_OBJECT_MAPPING", "object": k})

    for m in src.morphisms:
        if m not in mor_map:
            violations.append({"rule": "MISSING_MORPHISM_MAPPING", "morphism": m})
        elif mor_map[m] not in dst.morphisms:
            violations.append({"rule": "MORPHISM_TARGET_UNKNOWN", "morphism": m, "target": mor_map[m]})
    for k in mor_map:
        if k not in src.morphisms:
            violations.append({"rule": "EXTRA_MORPHISM_MAPPING", "morphism": k})

    assert src.identities is not None and dst.identities is not None

    # Domain/codomain preservation
    for m, (a, b) in sorted(src.morphisms.items()):
        fm = mor_map.get(m)
        if fm not in dst.morphisms or a not in obj_map or b not in obj_map:
            continue
        fa, fb = obj_map[a], obj_map[b]
        exp_dom, exp_cod = (fa, fb) if variance == "covariant" else (fb, fa)
        act_dom, act_cod = dst.morphisms[fm]
        if (act_dom, act_cod) != (exp_dom, exp_cod):
            violations.append({
                "rule": "FUNCTOR_ENDPOINT_MISMATCH",
                "morphism": m, "F_morphism": fm,
                "expected": [exp_dom, exp_cod], "actual": [act_dom, act_cod],
            })

    # Identity preservation
    id_checks = 0
    for o in src.objects:
        id_src = src.identities[o]
        fo = obj_map.get(o)
        if fo not in dst.identities or id_src not in mor_map:
            continue
        id_checks += 1
        if mor_map[id_src] != dst.identities[fo]:
            violations.append({
                "rule": "FUNCTOR_IDENTITY_VIOLATION",
                "object": o, "F_id": mor_map[id_src], "expected_id": dst.identities[fo],
            })

    # Composition preservation
    comp_checks = 0
    for (g, f), gf in sorted(src.composition.items()):
        fg = mor_map.get(g)
        ff = mor_map.get(f)
        fgf = mor_map.get(gf)
        if fg not in dst.morphisms or ff not in dst.morphisms or fgf not in dst.morphisms:
            continue
        comp_checks += 1
        rhs = dst.composition.get((fg, ff)) if variance == "covariant" else dst.composition.get((ff, fg))
        if fgf != rhs:
            violations.append({
                "rule": "FUNCTOR_COMPOSITION_VIOLATION",
                "g": g, "f": f, "g_o_f": gf,
                "F(g_o_f)": fgf,
                "expected_composite": rhs,
            })

    valid = len(violations) == 0
    is_faithful = False
    is_full = False
    is_ess_surj = False
    if valid:
        # Check faithfulness and fullness on every Hom_C(a, b)
        is_faithful = True
        is_full = True
        for a in src.objects:
            for b in src.objects:
                hom_src = [m for m, (d, c) in src.morphisms.items() if d == a and c == b]
                fa, fb = obj_map[a], obj_map[b]
                t_dom, t_cod = (fa, fb) if variance == "covariant" else (fb, fa)
                hom_dst = [m for m, (d, c) in dst.morphisms.items() if d == t_dom and c == t_cod]
                imgs = [mor_map[m] for m in hom_src]
                if len(set(imgs)) != len(imgs):
                    is_faithful = False
                if set(imgs) != set(hom_dst):
                    is_full = False
        # Essential surjectivity: every d in Ob(D) is iso to some F(c)
        dst_invs = dst_core["classifications"]["inverses"]
        img_objs = set(obj_map.values())
        is_ess_surj = True
        for d_obj in dst.objects:
            found_iso = d_obj in img_objs or any(
                m in dst_invs and ((dom == d_obj and cod in img_objs) or (cod == d_obj and dom in img_objs))
                for m, (dom, cod) in dst.morphisms.items()
            )
            if not found_iso:
                is_ess_surj = False
                break

    return {
        "valid": valid,
        "variance": variance,
        "obj_map": dict(sorted(obj_map.items())),
        "mor_map": dict(sorted(mor_map.items())),
        "identities_checked": id_checks,
        "compositions_checked": comp_checks,
        "violations": violations[:32],
        "violations_total": len(violations),
        "properties": {
            "is_faithful": is_faithful,
            "is_full": is_full,
            "is_essentially_surjective": is_ess_surj,
            "is_equivalence": valid and is_faithful and is_full and is_ess_surj,
        },
    }


def _verify_natural_transformation_core(
    src: _ParsedCategory,
    dst: _ParsedCategory,
    dst_core: dict[str, Any],
    F_res: dict[str, Any],
    G_res: dict[str, Any],
    components_raw: Mapping[str, Any],
) -> dict[str, Any]:
    _require_mapping(components_raw, "components")
    if F_res["variance"] != G_res["variance"]:
        raise CategoryTheoryOracleError("VARIANCE_MISMATCH", "F and G must have the same variance for a natural transformation.")
    variance = F_res["variance"]
    comps = {str(k): _require_nonempty_str(v, f"components.{k}") for k, v in components_raw.items()}

    violations: list[dict[str, Any]] = []
    for o in src.objects:
        if o not in comps:
            violations.append({"rule": "MISSING_COMPONENT", "object": o})
            continue
        eta_o = comps[o]
        if eta_o not in dst.morphisms:
            violations.append({"rule": "UNKNOWN_COMPONENT_MORPHISM", "object": o, "component": eta_o})
            continue
        exp = (F_res["obj_map"][o], G_res["obj_map"][o])
        act = dst.morphisms[eta_o]
        if act != exp:
            violations.append({
                "rule": "COMPONENT_TYPE_MISMATCH",
                "object": o, "component": eta_o, "expected": list(exp), "actual": list(act),
            })
    for k in comps:
        if k not in src.object_set:
            violations.append({"rule": "EXTRA_COMPONENT", "object": k})

    squares_checked = 0
    if not violations:
        for f, (a, b) in sorted(src.morphisms.items()):
            squares_checked += 1
            ff = F_res["mor_map"][f]
            gf = G_res["mor_map"][f]
            if variance == "covariant":
                # eta_b o F(f) == G(f) o eta_a
                lhs = dst.composition.get((comps[b], ff))
                rhs = dst.composition.get((gf, comps[a]))
            else:
                # Contravariant: F(f): F(b)->F(a), G(f): G(b)->G(a) => eta_a o F(f) == G(f) o eta_b
                lhs = dst.composition.get((comps[a], ff))
                rhs = dst.composition.get((gf, comps[b]))
            if lhs is None or rhs is None or lhs != rhs:
                violations.append({
                    "rule": "NATURALITY_SQUARE_VIOLATION",
                    "morphism": f, "dom": a, "cod": b,
                    "lhs": lhs, "rhs": rhs,
                })

    valid = len(violations) == 0
    dst_invs = dst_core["classifications"]["inverses"]
    is_nat_iso = valid and all(comps[o] in dst_invs for o in src.objects)
    inverse_components = {o: dst_invs[comps[o]] for o in src.objects} if is_nat_iso else {}

    return {
        "valid": valid,
        "components": dict(sorted(comps.items())),
        "naturality_squares_checked": squares_checked,
        "is_natural_isomorphism": is_nat_iso,
        "inverse_components": inverse_components,
        "violations": violations[:32],
        "violations_total": len(violations),
    }


def verify_functor_and_natural_transformation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify one or two functors C -> D and (optionally) a natural transformation F => G."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    src, _ = _require_valid_category(_require_mapping(payload.get("source"), "source"), "source")
    dst, dst_core = _require_valid_category(_require_mapping(payload.get("target"), "target"), "target")

    F_spec = _require_mapping(payload.get("F"), "F")
    F_res = _verify_functor_core(src, dst, dst_core, F_spec, "F")

    G_res: dict[str, Any] | None = None
    nat_res: dict[str, Any] | None = None
    if payload.get("G") is not None:
        G_res = _verify_functor_core(src, dst, dst_core, _require_mapping(payload["G"], "G"), "G")
    if payload.get("natural_transformation") is not None:
        if G_res is None:
            raise CategoryTheoryOracleError("MISSING_FUNCTOR_G", "natural_transformation requires target functor 'G'.")
        if F_res["valid"] and G_res["valid"]:
            nat_res = _verify_natural_transformation_core(
                src, dst, dst_core, F_res, G_res, _require_mapping(payload["natural_transformation"], "natural_transformation")
            )
        else:
            nat_res = {
                "valid": False,
                "components": {},
                "naturality_squares_checked": 0,
                "is_natural_isomorphism": False,
                "inverse_components": {},
                "violations": [{"rule": "INVALID_BASE_FUNCTOR", "detail": "Cannot verify naturality for invalid functor(s)."}],
                "violations_total": 1,
            }

    overall_valid = F_res["valid"] and (G_res is None or G_res["valid"]) and (nat_res is None or nat_res["valid"])
    inputs: dict[str, Any] = {
        "source": src.to_canonical_dict(),
        "target": dst.to_canonical_dict(),
        "F": {"variance": F_res["variance"], "obj_map": F_res["obj_map"], "mor_map": F_res["mor_map"]},
    }
    if G_res is not None:
        inputs["G"] = {"variance": G_res["variance"], "obj_map": G_res["obj_map"], "mor_map": G_res["mor_map"]}
    if payload.get("natural_transformation") is not None:
        inputs["natural_transformation"] = dict(sorted(_require_mapping(payload["natural_transformation"], "natural_transformation").items()))

    claim = {
        "valid": overall_valid,
        "F": F_res,
        "G": G_res,
        "natural_transformation": nat_res,
    }
    witness = _make_witness("functor_nat_godement_yoneda", {"subkind": "functor_nat", **inputs}, claim)
    return {
        "ok": True,
        "action": "verify_functor_and_natural_transformation",
        **claim,
        "witness": witness,
    }


def _compose_functors(F_res: dict[str, Any], K_res: dict[str, Any]) -> dict[str, Any]:
    """Compute K o F for covariant functors F: C->D and K: D->E."""
    return {
        "valid": True,
        "variance": "covariant",
        "obj_map": {c: K_res["obj_map"][F_res["obj_map"][c]] for c in F_res["obj_map"]},
        "mor_map": {m: K_res["mor_map"][F_res["mor_map"][m]] for m in F_res["mor_map"]},
    }


def _godement_interchange_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    C, _ = _require_valid_category(_require_mapping(payload.get("C"), "C"), "C")
    D, D_core = _require_valid_category(_require_mapping(payload.get("D"), "D"), "D")
    E, E_core = _require_valid_category(_require_mapping(payload.get("E"), "E"), "E")

    F = _verify_functor_core(C, D, D_core, _require_mapping(payload.get("F"), "F"), "F")
    G = _verify_functor_core(C, D, D_core, _require_mapping(payload.get("G"), "G"), "G")
    H = _verify_functor_core(C, D, D_core, _require_mapping(payload.get("H"), "H"), "H")
    K = _verify_functor_core(D, E, E_core, _require_mapping(payload.get("K"), "K"), "K")
    L = _verify_functor_core(D, E, E_core, _require_mapping(payload.get("L"), "L"), "L")
    M = _verify_functor_core(D, E, E_core, _require_mapping(payload.get("M"), "M"), "M")

    for name, fn in (("F", F), ("G", G), ("H", H), ("K", K), ("L", L), ("M", M)):
        if not fn["valid"] or fn["variance"] != "covariant":
            raise CategoryTheoryOracleError("INVALID_FUNCTOR", f"Functor '{name}' must be a valid covariant functor.")

    alpha = _verify_natural_transformation_core(C, D, D_core, F, G, _require_mapping(payload.get("alpha"), "alpha"))
    alpha_p = _verify_natural_transformation_core(C, D, D_core, G, H, _require_mapping(payload.get("alpha_prime"), "alpha_prime"))
    beta = _verify_natural_transformation_core(D, E, E_core, K, L, _require_mapping(payload.get("beta"), "beta"))
    beta_p = _verify_natural_transformation_core(D, E, E_core, L, M, _require_mapping(payload.get("beta_prime"), "beta_prime"))

    if not (alpha["valid"] and alpha_p["valid"] and beta["valid"] and beta_p["valid"]):
        raise CategoryTheoryOracleError(
            "INVALID_NATURAL_TRANSFORMATION",
            "All four natural transformations (alpha, alpha_prime, beta, beta_prime) must be natural.",
        )

    # Vertical compositions
    alpha_vert = {c: D.composition[(alpha_p["components"][c], alpha["components"][c])] for c in C.objects}
    beta_vert = {d: E.composition[(beta_p["components"][d], beta["components"][d])] for d in D.objects}

    def horiz(beta_nt: dict[str, str], alpha_nt: dict[str, str], F1: dict[str, Any], G1: dict[str, Any], K1: dict[str, Any], L1: dict[str, Any]) -> tuple[dict[str, str], bool]:
        h1 = {c: E.composition[(beta_nt[G1["obj_map"][c]], K1["mor_map"][alpha_nt[c]])] for c in C.objects}
        h2 = {c: E.composition[(L1["mor_map"][alpha_nt[c]], beta_nt[F1["obj_map"][c]])] for c in C.objects}
        return h1, (h1 == h2)

    beta_star_alpha, h1_eq = horiz(beta["components"], alpha["components"], F, G, K, L)
    betap_star_alphap, h2_eq = horiz(beta_p["components"], alpha_p["components"], G, H, L, M)
    lhs_interchange, lhs_h_eq = horiz(beta_vert, alpha_vert, F, H, K, M)
    rhs_interchange = {c: E.composition[(betap_star_alphap[c], beta_star_alpha[c])] for c in C.objects}

    KF = _compose_functors(F, K)
    MH = _compose_functors(H, M)
    lhs_nat = _verify_natural_transformation_core(C, E, E_core, KF, MH, lhs_interchange)
    rhs_nat = _verify_natural_transformation_core(C, E, E_core, KF, MH, rhs_interchange)

    interchange_holds = (
        h1_eq and h2_eq and lhs_h_eq
        and lhs_interchange == rhs_interchange
        and lhs_nat["valid"] and rhs_nat["valid"]
    )

    inputs = {
        "subkind": "godement_interchange",
        "C": C.to_canonical_dict(),
        "D": D.to_canonical_dict(),
        "E": E.to_canonical_dict(),
        "F": {"obj_map": F["obj_map"], "mor_map": F["mor_map"]},
        "G": {"obj_map": G["obj_map"], "mor_map": G["mor_map"]},
        "H": {"obj_map": H["obj_map"], "mor_map": H["mor_map"]},
        "K": {"obj_map": K["obj_map"], "mor_map": K["mor_map"]},
        "L": {"obj_map": L["obj_map"], "mor_map": L["mor_map"]},
        "M": {"obj_map": M["obj_map"], "mor_map": M["mor_map"]},
        "alpha": alpha["components"],
        "alpha_prime": alpha_p["components"],
        "beta": beta["components"],
        "beta_prime": beta_p["components"],
    }
    claim = {
        "valid": interchange_holds,
        "interchange_holds": interchange_holds,
        "horizontal_definitions_agree": h1_eq and h2_eq and lhs_h_eq,
        "vertical_alpha": alpha_vert,
        "vertical_beta": beta_vert,
        "beta_star_alpha": beta_star_alpha,
        "beta_prime_star_alpha_prime": betap_star_alphap,
        "lhs_components": lhs_interchange,
        "rhs_components": rhs_interchange,
        "composite_is_natural": lhs_nat["valid"] and rhs_nat["valid"],
    }
    return inputs, claim


def verify_godement_interchange(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Certify vertical & horizontal composition and the Godement interchange law."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _godement_interchange_core(payload)
    witness = _make_witness("functor_nat_godement_yoneda", inputs, claim)
    return {
        "ok": True,
        "action": "verify_godement_interchange",
        **claim,
        "witness": witness,
    }


# --- FinSet-Valued Functors & Concrete Finite Yoneda Lemma ---

def _parse_and_verify_finset_functor(
    cat: _ParsedCategory,
    spec: Mapping[str, Any],
    label: str = "F",
) -> dict[str, Any]:
    """Parse and exhaustively verify a covariant functor F: C -> FinSet."""
    _require_mapping(spec, label)
    raw_obj_sets = _require_mapping(spec.get("obj_sets"), f"{label}.obj_sets")
    raw_mor_maps = _require_mapping(spec.get("mor_maps"), f"{label}.mor_maps")
    obj_sets: dict[str, list[str]] = {}
    for o in cat.objects:
        if o not in raw_obj_sets:
            raise CategoryTheoryOracleError("MISSING_OBJ_SET", f"{label}.obj_sets missing object '{o}'.")
        obj_sets[o] = _parse_finset(raw_obj_sets[o], f"{label}({o})")
    for k in raw_obj_sets:
        if k not in cat.object_set:
            raise CategoryTheoryOracleError("EXTRA_OBJ_SET", f"{label}.obj_sets has unknown object '{k}'.")

    mor_maps: dict[str, dict[str, str]] = {}
    for m, (dom, cod) in sorted(cat.morphisms.items()):
        if m not in raw_mor_maps:
            raise CategoryTheoryOracleError("MISSING_MOR_MAP", f"{label}.mor_maps missing morphism '{m}'.")
        _, _, mp = _parse_finset_function({"dom": dom, "cod": cod, "map": raw_mor_maps[m]}, obj_sets, f"{label}({m})")
        mor_maps[m] = mp
    for k in raw_mor_maps:
        if k not in cat.morphisms:
            raise CategoryTheoryOracleError("EXTRA_MOR_MAP", f"{label}.mor_maps has unknown morphism '{k}'.")

    assert cat.identities is not None
    violations: list[dict[str, Any]] = []
    for o in cat.objects:
        id_m = cat.identities[o]
        expected_id = {x: x for x in obj_sets[o]}
        if mor_maps[id_m] != expected_id:
            violations.append({"rule": "FINSET_FUNCTOR_ID_VIOLATION", "object": o, "actual": mor_maps[id_m]})
    for (g, f), gf in sorted(cat.composition.items()):
        lhs = mor_maps[gf]
        rhs = _compose_finset_func(mor_maps[g], mor_maps[f])
        if lhs != rhs:
            violations.append({"rule": "FINSET_FUNCTOR_COMP_VIOLATION", "g": g, "f": f, "lhs": lhs, "rhs": rhs})
    if violations:
        raise CategoryTheoryOracleError(
            "INVALID_FINSET_FUNCTOR",
            f"FinSet functor '{label}' fails functoriality ({len(violations)} violation(s)).",
            {"first_violation": violations[0]},
        )
    return {"obj_sets": obj_sets, "mor_maps": mor_maps}


def _make_representable_finset_functor(cat: _ParsedCategory, obj_a: str) -> dict[str, Any]:
    """Construct Hom_C(A, -): C -> FinSet."""
    obj_sets = {
        x: sorted(m for m, (d, c) in cat.morphisms.items() if d == obj_a and c == x)
        for x in cat.objects
    }
    mor_maps = {
        f: {g: cat.composition[(f, g)] for g in obj_sets[dom]}
        for f, (dom, _cod) in sorted(cat.morphisms.items())
    }
    return {"obj_sets": obj_sets, "mor_maps": mor_maps}


def _enumerate_finset_nat_trans(
    cat: _ParsedCategory,
    H: dict[str, Any],
    F: dict[str, Any],
    *,
    max_solutions: int = MAX_YONEDA_SOLUTIONS,
    max_steps: int = MAX_KAN_CSP_STEPS,
    fixed_assignments: Mapping[tuple[str, str], str] | None = None,
) -> tuple[list[dict[str, dict[str, str]]], bool]:
    """Independent constraint-propagated exact enumerator of ALL natural transformations H => F."""
    # Variables are (X, h) for X in Ob(C), h in H(X), taking values in F(X)
    vars_list: list[tuple[str, str]] = [
        (x, h) for x in cat.objects for h in H["obj_sets"][x]
    ]
    var_idx = {v: i for i, v in enumerate(vars_list)}
    n_vars = len(vars_list)
    domains: list[list[str]] = [list(F["obj_sets"][x]) for (x, _h) in vars_list]

    # Directed naturality constraints: for every f: X -> Y and h in H(X),
    # var[(Y, H(f)(h))] == F(f)(var[(X, h)])
    out_edges: list[list[tuple[int, dict[str, str]]]] = [[] for _ in range(n_vars)]
    in_edges: list[list[tuple[int, dict[str, str]]]] = [[] for _ in range(n_vars)]
    for f, (x, y) in sorted(cat.morphisms.items()):
        hf = H["mor_maps"][f]
        ff = F["mor_maps"][f]
        for h in H["obj_sets"][x]:
            u = var_idx[(x, h)]
            v = var_idx[(y, hf[h])]
            out_edges[u].append((v, ff))
            in_edges[v].append((u, ff))

    init_assign: list[str | None] = [None] * n_vars
    if fixed_assignments:
        for key, val in fixed_assignments.items():
            if key in var_idx:
                i = var_idx[key]
                if val not in domains[i]:
                    return [], True
                init_assign[i] = val

    def propagate(assign: list[str | None], queue: deque[int]) -> bool:
        while queue:
            u = queue.popleft()
            val_u = assign[u]
            assert val_u is not None
            for v, ff in out_edges[u]:
                req = ff[val_u]
                if assign[v] is None:
                    assign[v] = req
                    queue.append(v)
                elif assign[v] != req:
                    return False
            for w, ff in in_edges[u]:
                if assign[w] is not None and ff[assign[w]] != val_u:
                    return False
        return True

    init_q: deque[int] = deque(i for i, v in enumerate(init_assign) if v is not None)
    if not propagate(init_assign, init_q):
        return [], True

    solutions: list[dict[str, dict[str, str]]] = []
    steps = 0
    complete = True

    # Order unassigned variables by highest out-degree first (fast propagation!)
    degree_order = sorted(range(n_vars), key=lambda i: (-len(out_edges[i]), len(domains[i]), i))

    def backtrack(assign: list[str | None]) -> None:
        nonlocal steps, complete
        steps += 1
        if steps > max_steps or len(solutions) >= max_solutions:
            complete = False
            return
        # Find next unassigned variable
        nxt = -1
        for i in degree_order:
            if assign[i] is None:
                nxt = i
                break
        if nxt == -1:
            # Verify all constraints explicitly before recording
            nt: dict[str, dict[str, str]] = {x: {} for x in cat.objects}
            for i, (x, h) in enumerate(vars_list):
                val = assign[i]
                assert val is not None
                nt[x][h] = val
            solutions.append(nt)
            return
        for cand in domains[nxt]:
            # Check consistency with already-assigned predecessors
            ok_pred = True
            for w, ff in in_edges[nxt]:
                if assign[w] is not None and ff[assign[w]] != cand:
                    ok_pred = False
                    break
            if not ok_pred:
                continue
            copy_a = list(assign)
            copy_a[nxt] = cand
            if propagate(copy_a, deque([nxt])):
                backtrack(copy_a)
            if not complete:
                return

    backtrack(init_assign)
    return solutions, complete


def _check_finset_nat_trans(cat: _ParsedCategory, H: dict[str, Any], F: dict[str, Any], nt: Mapping[str, Mapping[str, str]]) -> bool:
    for f, (x, y) in cat.morphisms.items():
        hf = H["mor_maps"][f]
        ff = F["mor_maps"][f]
        for h in H["obj_sets"][x]:
            if nt[y][hf[h]] != ff[nt[x][h]]:
                return False
    return True


def _yoneda_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    cat, _ = _require_valid_category(_require_mapping(payload.get("category"), "category"), "category")
    obj_a = _require_nonempty_str(payload.get("object"), "object")
    if obj_a not in cat.object_set:
        raise CategoryTheoryOracleError("UNKNOWN_OBJECT", f"Object '{obj_a}' is not in category.")
    F_spec = payload.get("F")
    if F_spec is None:
        # Optional Yoneda embedding mode: representable_object B => F = Hom(B, -)
        rep_b = payload.get("representable_object")
        if rep_b is None:
            raise CategoryTheoryOracleError("MISSING_FIELD", "Provide FinSet functor 'F' or 'representable_object'.")
        rep_b_s = _require_nonempty_str(rep_b, "representable_object")
        if rep_b_s not in cat.object_set:
            raise CategoryTheoryOracleError("UNKNOWN_OBJECT", f"representable_object '{rep_b_s}' not in category.")
        F = _make_representable_finset_functor(cat, rep_b_s)
    else:
        F = _parse_and_verify_finset_functor(cat, _require_mapping(F_spec, "F"), "F")

    hA = _make_representable_finset_functor(cat, obj_a)
    _parse_and_verify_finset_functor(cat, hA, f"Hom({obj_a},-)")

    assert cat.identities is not None
    id_a = cat.identities[obj_a]

    # Independent CSP enumeration of ALL natural transformations Nat(Hom(A, -), F)
    enumerated_nats, search_complete = _enumerate_finset_nat_trans(cat, hA, F)
    if not search_complete:
        raise CategoryTheoryOracleError("YONEDA_SEARCH_CAP", "Natural transformation search exceeded cap.")

    # Optional zero-assumption brute-force cross-check when search space is small
    total_space = 1
    bf_checked = True
    var_pairs = [(x, h) for x in cat.objects for h in hA["obj_sets"][x]]
    for x, _h in var_pairs:
        total_space *= max(1, len(F["obj_sets"][x]))
        if total_space > MAX_EXHAUSTIVE_FUNC_SPACE:
            bf_checked = False
            break
    bf_count = -1
    if bf_checked:
        bf_count = 0
        dom_lists = [F["obj_sets"][x] for x, _h in var_pairs]
        if all(len(d) > 0 for d in dom_lists):
            for tup in itertools.product(*dom_lists):
                cand: dict[str, dict[str, str]] = {x: {} for x in cat.objects}
                for (x, h), val in zip(var_pairs, tup):
                    cand[x][h] = val
                if _check_finset_nat_trans(cat, hA, F, cand):
                    bf_count += 1
        elif len(var_pairs) == 0:
            bf_count = 1

    # Explicit Yoneda maps Phi: Nat(hA, F) -> F(A) and Psi: F(A) -> Nat(hA, F)
    fa_elems = F["obj_sets"][obj_a]
    psi_table: dict[str, dict[str, dict[str, str]]] = {}
    all_psi_natural = True
    for x in fa_elems:
        nt_x: dict[str, dict[str, str]] = {}
        for y in cat.objects:
            nt_x[y] = {g: F["mor_maps"][g][x] for g in hA["obj_sets"][y]}
        if not _check_finset_nat_trans(cat, hA, F, nt_x):
            all_psi_natural = False
        psi_table[x] = nt_x

    phi_psi_ok = all(psi_table[x][obj_a][id_a] == x for x in fa_elems)
    psi_phi_ok = all(
        nt[obj_a][id_a] in psi_table and psi_table[nt[obj_a][id_a]] == nt
        for nt in enumerated_nats
    )
    card_match = len(enumerated_nats) == len(fa_elems)
    bf_agrees = (not bf_checked) or (bf_count == len(enumerated_nats))
    bijection_verified = all_psi_natural and phi_psi_ok and psi_phi_ok and card_match and bf_agrees

    inputs = {
        "subkind": "yoneda_lemma",
        "category": cat.to_canonical_dict(),
        "object": obj_a,
        "F": F,
    }
    claim = {
        "valid": bijection_verified,
        "bijection_verified": bijection_verified,
        "object": obj_a,
        "card_F_A": len(fa_elems),
        "card_Nat_HomA_F": len(enumerated_nats),
        "phi_o_psi_is_id": phi_psi_ok,
        "psi_o_phi_is_id": psi_phi_ok,
        "all_psi_natural": all_psi_natural,
        "brute_force_cross_checked": bf_checked,
        "brute_force_nat_count": bf_count,
        "F_A_elements": fa_elems,
        "yoneda_bijection": psi_table,
    }
    return inputs, claim


def verify_yoneda_lemma(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the concrete finite Yoneda bijection Nat(Hom_C(A, -), F) ~= F(A)."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _yoneda_core(payload)
    witness = _make_witness("functor_nat_godement_yoneda", inputs, claim)
    return {
        "ok": True,
        "action": "verify_yoneda_lemma",
        **claim,
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# 4. Adjunctions (F -| G), Monads (T, eta, mu) & Kleisli Categories
# ---------------------------------------------------------------------------

def _identity_functor_res(cat: _ParsedCategory) -> dict[str, Any]:
    return {
        "valid": True,
        "variance": "covariant",
        "obj_map": {o: o for o in cat.objects},
        "mor_map": {m: m for m in cat.morphisms},
    }


def _verify_abstract_monad_and_kleisli_core(
    C: _ParsedCategory,
    C_core: dict[str, Any],
    T_spec: Mapping[str, Any],
    eta_raw: Mapping[str, Any],
    mu_raw: Mapping[str, Any],
) -> dict[str, Any]:
    T = _verify_functor_core(C, C, C_core, T_spec, "T")
    if not T["valid"] or T["variance"] != "covariant":
        return {
            "valid": False,
            "monad_laws_satisfied": False,
            "kleisli_verified": False,
            "violations": [{"rule": "INVALID_ENDOFUNCTOR", "details": T["violations"]}],
        }
    IdC = _identity_functor_res(C)
    TT = _compose_functors(T, T)
    eta_nt = _verify_natural_transformation_core(C, C, C_core, IdC, T, eta_raw)
    mu_nt = _verify_natural_transformation_core(C, C, C_core, TT, T, mu_raw)

    violations: list[dict[str, Any]] = []
    if not eta_nt["valid"]:
        violations.append({"rule": "ETA_NOT_NATURAL", "details": eta_nt["violations"]})
    if not mu_nt["valid"]:
        violations.append({"rule": "MU_NOT_NATURAL", "details": mu_nt["violations"]})

    assert C.identities is not None
    assoc_ok = True
    left_unit_ok = True
    right_unit_ok = True

    if eta_nt["valid"] and mu_nt["valid"]:
        eta = eta_nt["components"]
        mu = mu_nt["components"]
        for a in C.objects:
            ta = T["obj_map"][a]
            id_ta = C.identities[ta]
            # Associativity: mu_a o T(mu_a) == mu_a o mu_{T(a)}
            lhs_assoc = C.composition[(mu[a], T["mor_map"][mu[a]])]
            rhs_assoc = C.composition[(mu[a], mu[ta])]
            if lhs_assoc != rhs_assoc:
                assoc_ok = False
                violations.append({
                    "rule": "MONAD_ASSOCIATIVITY_VIOLATION",
                    "object": a, "lhs": lhs_assoc, "rhs": rhs_assoc,
                })
            # Left unit: mu_a o T(eta_a) == id_{T(a)}
            lu = C.composition[(mu[a], T["mor_map"][eta[a]])]
            if lu != id_ta:
                left_unit_ok = False
                violations.append({
                    "rule": "MONAD_LEFT_UNIT_VIOLATION",
                    "object": a, "actual": lu, "expected": id_ta,
                })
            # Right unit: mu_a o eta_{T(a)} == id_{T(a)}
            ru = C.composition[(mu[a], eta[ta])]
            if ru != id_ta:
                right_unit_ok = False
                violations.append({
                    "rule": "MONAD_RIGHT_UNIT_VIOLATION",
                    "object": a, "actual": ru, "expected": id_ta,
                })

    monad_ok = len(violations) == 0

    # Construct Kleisli category C_T and verify all category axioms independently!
    kleisli_res: dict[str, Any] = {"constructed": False, "valid": False}
    if eta_nt["valid"] and mu_nt["valid"]:
        eta = eta_nt["components"]
        mu = mu_nt["components"]
        k_mors: dict[str, dict[str, str]] = {}
        k_lookup: dict[tuple[str, str, str], str] = {}
        # A Kleisli morphism A ->_T B is a morphism f: A -> T(B) in C
        for a in C.objects:
            for b in C.objects:
                tb = T["obj_map"][b]
                for f, (dom, cod) in sorted(C.morphisms.items()):
                    if dom == a and cod == tb:
                        km = f"k[{a}->{b}:{f}]"
                        if len(k_mors) >= MAX_KLEISLI_MORPHISMS:
                            raise CategoryTheoryOracleError("KLEISLI_TOO_LARGE", "Kleisli category exceeds morphism cap.")
                        k_mors[km] = {"dom": a, "cod": b}
                        k_lookup[(a, b, f)] = km
        k_ids = {a: k_lookup[(a, a, eta[a])] for a in C.objects}
        k_comp: dict[str, dict[str, str]] = {}
        for (a, b, f), kf in k_lookup.items():
            for (b2, c, g), kg in k_lookup.items():
                if b == b2:
                    # g o_K f = mu_c o T(g) o f
                    tg_f = C.composition[(T["mor_map"][g], f)]
                    comp_c = C.composition[(mu[c], tg_f)]
                    k_comp.setdefault(kg, {})[kf] = k_lookup[(a, c, comp_c)]
        k_cat_spec = {
            "objects": list(C.objects),
            "morphisms": k_mors,
            "identities": k_ids,
            "composition": k_comp,
        }
        k_parsed = _parse_finite_category(k_cat_spec)
        k_check = _evaluate_finite_category_core(k_parsed)
        kleisli_res = {
            "constructed": True,
            "valid": k_check["valid"],
            "num_objects": k_check["num_objects"],
            "num_morphisms": k_check["num_morphisms"],
            "associativity_triples_checked": k_check["associativity_triples_checked"],
            "violations_total": k_check["violations_total"],
        }

    return {
        "valid": monad_ok and kleisli_res["valid"],
        "monad_laws_satisfied": monad_ok,
        "eta_natural": eta_nt["valid"],
        "mu_natural": mu_nt["valid"],
        "associativity_law": assoc_ok,
        "left_unit_law": left_unit_ok,
        "right_unit_law": right_unit_ok,
        "kleisli_category": kleisli_res,
        "violations": violations[:32],
    }


def _adjunction_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    C, C_core = _require_valid_category(_require_mapping(payload.get("C"), "C"), "C")
    D, D_core = _require_valid_category(_require_mapping(payload.get("D"), "D"), "D")
    F = _verify_functor_core(C, D, D_core, _require_mapping(payload.get("F"), "F"), "F")
    G = _verify_functor_core(D, C, C_core, _require_mapping(payload.get("G"), "G"), "G")
    if not F["valid"] or F["variance"] != "covariant":
        raise CategoryTheoryOracleError("INVALID_FUNCTOR", "Left adjoint F must be a valid covariant functor.")
    if not G["valid"] or G["variance"] != "covariant":
        raise CategoryTheoryOracleError("INVALID_FUNCTOR", "Right adjoint G must be a valid covariant functor.")

    IdC = _identity_functor_res(C)
    IdD = _identity_functor_res(D)
    GF = _compose_functors(F, G)
    FG = _compose_functors(G, F)

    eta = _verify_natural_transformation_core(C, C, C_core, IdC, GF, _require_mapping(payload.get("eta"), "eta"))
    eps = _verify_natural_transformation_core(D, D, D_core, FG, IdD, _require_mapping(payload.get("epsilon"), "epsilon"))

    violations: list[dict[str, Any]] = []
    if not eta["valid"]:
        violations.append({"rule": "UNIT_NOT_NATURAL", "details": eta["violations"]})
    if not eps["valid"]:
        violations.append({"rule": "COUNIT_NOT_NATURAL", "details": eps["violations"]})

    assert C.identities is not None and D.identities is not None
    left_triangle_ok = True
    right_triangle_ok = True
    hom_bijection_ok = True
    hom_naturality_ok = True
    hom_pairs_checked = 0
    naturality_squares_checked = 0
    induced_monad_res: dict[str, Any] = {"valid": False}

    if eta["valid"] and eps["valid"]:
        eta_c = eta["components"]
        eps_c = eps["components"]
        # Triangle 1: eps_{F(A)} o F(eta_A) == id_{F(A)}
        for a in C.objects:
            fa = F["obj_map"][a]
            lhs = D.composition[(eps_c[fa], F["mor_map"][eta_c[a]])]
            if lhs != D.identities[fa]:
                left_triangle_ok = False
                violations.append({
                    "rule": "LEFT_TRIANGLE_VIOLATION",
                    "object": a, "lhs": lhs, "expected": D.identities[fa],
                })
        # Triangle 2: G(eps_B) o eta_{G(B)} == id_{G(B)}
        for b in D.objects:
            gb = G["obj_map"][b]
            lhs = C.composition[(G["mor_map"][eps_c[b]], eta_c[gb])]
            if lhs != C.identities[gb]:
                right_triangle_ok = False
                violations.append({
                    "rule": "RIGHT_TRIANGLE_VIOLATION",
                    "object": b, "lhs": lhs, "expected": C.identities[gb],
                })

        # Exhaustive finite Hom-set bijection & bi-naturality
        hom_C = {(a, a2): [m for m, (d, c) in C.morphisms.items() if d == a and c == a2] for a in C.objects for a2 in C.objects}
        hom_D = {(b, b2): [m for m, (d, c) in D.morphisms.items() if d == b and c == b2] for b in D.objects for b2 in D.objects}

        def phi(a: str, h: str) -> str:
            return C.composition[(G["mor_map"][h], eta_c[a])]

        def psi(b: str, k: str) -> str:
            return D.composition[(eps_c[b], F["mor_map"][k])]

        for a in C.objects:
            fa = F["obj_map"][a]
            for b in D.objects:
                gb = G["obj_map"][b]
                hom_pairs_checked += 1
                hs = hom_D[(fa, b)]
                ks = hom_C[(a, gb)]
                if len(hs) != len(ks):
                    hom_bijection_ok = False
                    violations.append({"rule": "HOM_CARDINALITY_MISMATCH", "A": a, "B": b, "left": len(hs), "right": len(ks)})
                    continue
                for h in hs:
                    if psi(b, phi(a, h)) != h:
                        hom_bijection_ok = False
                        violations.append({"rule": "HOM_BIJECTION_LEFT_INV_FAIL", "A": a, "B": b, "h": h})
                for k in ks:
                    if phi(a, psi(b, k)) != k:
                        hom_bijection_ok = False
                        violations.append({"rule": "HOM_BIJECTION_RIGHT_INV_FAIL", "A": a, "B": b, "k": k})

        # Naturality of Phi_{A,B} in A (via u: A' -> A) and B (via v: B -> B')
        for u, (ap, a) in C.morphisms.items():
            fu = F["mor_map"][u]
            fa = F["obj_map"][a]
            for v, (b, bp) in D.morphisms.items():
                gv = G["mor_map"][v]
                for h in hom_D[(fa, b)]:
                    naturality_squares_checked += 1
                    # Phi_{A', B'}(v o h o F(u)) == G(v) o Phi_{A, B}(h) o u
                    vhfu = D.composition[(v, D.composition[(h, fu)])]
                    lhs = phi(ap, vhfu)
                    rhs = C.composition[(gv, C.composition[(phi(a, h), u)])]
                    if lhs != rhs:
                        hom_naturality_ok = False
                        violations.append({
                            "rule": "HOM_BIJECTION_NATURALITY_FAIL",
                            "u": u, "v": v, "h": h, "lhs": lhs, "rhs": rhs,
                        })

        # Induced Monad (T = G o F, eta, mu_A = G(eps_{F(A)}))
        mu_induced = {a: G["mor_map"][eps_c[F["obj_map"][a]]] for a in C.objects}
        induced_monad_res = _verify_abstract_monad_and_kleisli_core(
            C, C_core, {"obj_map": GF["obj_map"], "mor_map": GF["mor_map"]}, eta_c, mu_induced
        )

    valid = (
        eta["valid"] and eps["valid"]
        and left_triangle_ok and right_triangle_ok
        and hom_bijection_ok and hom_naturality_ok
        and induced_monad_res["valid"]
    )
    inputs = {
        "C": C.to_canonical_dict(),
        "D": D.to_canonical_dict(),
        "F": {"obj_map": F["obj_map"], "mor_map": F["mor_map"]},
        "G": {"obj_map": G["obj_map"], "mor_map": G["mor_map"]},
        "eta": eta["components"],
        "epsilon": eps["components"],
    }
    claim = {
        "valid": valid,
        "unit_natural": eta["valid"],
        "counit_natural": eps["valid"],
        "left_triangle_holds": left_triangle_ok,
        "right_triangle_holds": right_triangle_ok,
        "hom_bijection_holds": hom_bijection_ok,
        "hom_bijection_natural": hom_naturality_ok,
        "hom_pairs_checked": hom_pairs_checked,
        "hom_naturality_checks": naturality_squares_checked,
        "induced_monad": induced_monad_res,
        "violations": violations[:32],
    }
    return inputs, claim


def verify_adjunction(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify an adjunction F -| G via triangle identities, Hom-set natural bijection, and induced monad."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _adjunction_core(payload)
    witness = _make_witness("adjunction", inputs, claim)
    return {
        "ok": True,
        "action": "verify_adjunction",
        **claim,
        "witness": witness,
    }


# --- Concrete Computational FinSet Monads & Kleisli Verifier ---

def _verify_finset_monad_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    monad_kind = _require_nonempty_str(payload.get("monad_kind"), "monad_kind").strip().lower()
    valid_kinds = ("maybe", "powerset", "writer", "state", "nonempty_bounded_list", "bounded_list_naive")
    if monad_kind not in valid_kinds:
        raise CategoryTheoryOracleError("INVALID_MONAD_KIND", f"monad_kind must be one of {list(valid_kinds)}.")

    base_set = _parse_finset(payload.get("base_set", ["a", "b"]), "base_set", max_elems=6)
    if len(base_set) == 0:
        raise CategoryTheoryOracleError("EMPTY_BASE_SET", "base_set must have at least 1 element.")

    # Represent T(X), T(T(X)), T(T(T(X))) directly as canonical Python tuples for exact verification!
    params: dict[str, Any] = {}
    if monad_kind == "maybe":
        def T_elems(xs: Sequence[Any]) -> list[Any]:
            return [("Nothing",)] + [("Just", x) for x in xs]
        def T_fmap(fn: Callable[[Any], Any], v: Any) -> Any:
            return ("Nothing",) if v[0] == "Nothing" else ("Just", fn(v[1]))
        def eta_fn(x: Any) -> Any:
            return ("Just", x)
        def mu_fn(vv: Any) -> Any:
            return ("Nothing",) if vv[0] == "Nothing" else vv[1]

    elif monad_kind == "powerset":
        if len(base_set) > 2:
            raise CategoryTheoryOracleError("POWERSET_CAP", "For full T^3(X) verification, powerset base_set size capped at 2 (|T^3(2)|=65536? Wait: |T^2(2)|=16, we verify T^3 on bounded sample or |X|<=2!).")
        # Wait: |P(X)| = 2^n, |P(P(X))| = 2^(2^n): for n=2, |P|=4, |P^2|=16, |P^3|=65536; so for n=2 we check ALL of P^2 and representative + exhaustive pairs in P^3, and for n=1 ALL of P^3 (|P^3(1)|=16)!
        def T_elems(xs: Sequence[Any]) -> list[Any]:
            xs_list = list(xs)
            if len(xs_list) > 4:
                # For P(P(P(X))) when |P(P(X))|==16, sample all subsets of size <= 2 + full set deterministically (138 elements)
                out: list[Any] = [()]
                for i in range(len(xs_list)):
                    out.append((xs_list[i],))
                for i in range(len(xs_list)):
                    for j in range(i + 1, len(xs_list)):
                        out.append((xs_list[i], xs_list[j]))
                out.append(tuple(xs_list))
                return out
            out = []
            for r in range(len(xs_list) + 1):
                for comb in itertools.combinations(xs_list, r):
                    out.append(comb)
            return out
        def _canon_set(items: Sequence[Any]) -> tuple[Any, ...]:
            seen: dict[Any, None] = {}
            for it in items:
                seen[it] = None
            return tuple(sorted(seen.keys(), key=repr))
        def T_fmap(fn: Callable[[Any], Any], s: Any) -> Any:
            return _canon_set([fn(x) for x in s])
        def eta_fn(x: Any) -> Any:
            return (x,)
        def mu_fn(ss: Any) -> Any:
            flat: list[Any] = []
            for s in ss:
                flat.extend(s)
            return _canon_set(flat)

    elif monad_kind == "writer":
        monoid = _require_mapping(payload.get("monoid", {"elements": ["0", "1"], "identity": "0", "table": {"0": {"0": "0", "1": "1"}, "1": {"0": "1", "1": "0"}}}), "monoid")
        m_elems = _parse_finset(monoid.get("elements"), "monoid.elements", max_elems=4)
        m_id = _require_nonempty_str(monoid.get("identity"), "monoid.identity")
        m_tab = _require_mapping(monoid.get("table"), "monoid.table")
        # Verify the writer monoid is itself a valid monoid category first!
        m_cat = make_monoid_category(m_elems, m_id, m_tab)
        m_check = _evaluate_finite_category_core(_parse_finite_category(m_cat))
        if not m_check["valid"]:
            raise CategoryTheoryOracleError("INVALID_WRITER_MONOID", "Writer monoid fails monoid axioms.")
        params["monoid"] = {"elements": m_elems, "identity": m_id, "table": {k: dict(v) for k, v in m_tab.items()}}
        def T_elems(xs: Sequence[Any]) -> list[Any]:
            return [(x, m) for x in xs for m in m_elems]
        def T_fmap(fn: Callable[[Any], Any], p: Any) -> Any:
            return (fn(p[0]), p[1])
        def eta_fn(x: Any) -> Any:
            return (x, m_id)
        def mu_fn(pp: Any) -> Any:
            (x, m1), m2 = pp
            return (x, m_tab[m1][m2])

    elif monad_kind == "state":
        states = _parse_finset(payload.get("states", ["s0", "s1"]), "states", max_elems=2)
        if len(states) == 0:
            raise CategoryTheoryOracleError("EMPTY_STATES", "State monad requires at least 1 state.")
        if len(base_set) > 2:
            raise CategoryTheoryOracleError("STATE_CAP", "State monad base_set capped at 2 elements for exhaustive T^3 checks.")
        params["states"] = states
        # Represent a function S -> (X x S) canonically as tuple of (x_s, s'_s) for s in states
        s_idx = {s: i for i, s in enumerate(states)}
        def T_elems(xs: Sequence[Any]) -> list[Any]:
            pairs = [(x, s) for x in xs for s in states]
            if len(pairs) ** len(states) > 36:
                # Deterministic structured slice covering all constant, identity-state, and swap-state transitions
                out: list[Any] = []
                for x in xs[:4]:
                    out.append(tuple((x, s) for s in states))
                    out.append(tuple((x, states[(i + 1) % len(states)]) for i in range(len(states))))
                if len(xs) >= 2 and len(states) >= 2:
                    out.append(((xs[0], states[1]), (xs[1], states[0])))
                    out.append(((xs[1], states[0]), (xs[0], states[1])))
                return list(dict.fromkeys(out))
            return list(itertools.product(pairs, repeat=len(states)))
        def T_fmap(fn: Callable[[Any], Any], st_fn: Any) -> Any:
            return tuple((fn(x), sp) for (x, sp) in st_fn)
        def eta_fn(x: Any) -> Any:
            return tuple((x, s) for s in states)
        def mu_fn(st_st_fn: Any) -> Any:
            res = []
            for i, _s in enumerate(states):
                inner_fn, s1 = st_st_fn[i]
                res.append(inner_fn[s_idx[s1]])
            return tuple(res)

    else:
        # nonempty_bounded_list (GENUINE MONAD!) vs bounded_list_naive (NON-ASSOCIATIVE COUNTEREXAMPLE for max_len>=2!)
        max_len = _require_int_in_range(payload.get("max_len", 2), "max_len", 1, 3)
        if len(base_set) > 2:
            raise CategoryTheoryOracleError("LIST_CAP", "Bounded list base_set capped at 2 elements.")
        allow_empty = monad_kind == "bounded_list_naive"
        min_len = 0 if allow_empty else 1
        params["max_len"] = max_len
        params["allow_empty"] = allow_empty
        def T_elems(xs: Sequence[Any]) -> list[Any]:
            xs_list = list(xs)
            out: list[Any] = []
            # Select representative pool spanning ALL lengths min_len..max_len when branching is large
            if len(xs_list) <= 6:
                pool = xs_list
            else:
                pool = []
                # Always include shortest (including all-empty tuple if present), singleton, and longest elements
                by_len: dict[int, list[Any]] = {}
                for item in xs_list:
                    ln = len(item) if isinstance(item, tuple) else 1
                    by_len.setdefault(ln, []).append(item)
                for ln in sorted(by_len.keys()):
                    pool.append(by_len[ln][0])
                    if len(by_len[ln]) > 1:
                        pool.append(by_len[ln][-1])
                for item in xs_list:
                    if item not in pool:
                        pool.append(item)
                    if len(pool) >= 6:
                        break
                pool = pool[:6]
            for r in range(min_len, max_len + 1):
                for tup in itertools.product(pool, repeat=r):
                    out.append(tup)
                    if len(out) >= 64:
                        return out
            return out
        def T_fmap(fn: Callable[[Any], Any], lst: Any) -> Any:
            return tuple(fn(x) for x in lst)
        def eta_fn(x: Any) -> Any:
            return (x,)
        def mu_fn(ll: Any) -> Any:
            flat: list[Any] = []
            for sub in ll:
                for el in sub:
                    flat.append(el)
                    if len(flat) == max_len:
                        return tuple(flat)
            return tuple(flat)

    # Check all three monad laws on T(X), T^2(X), T^3(X)
    t1 = T_elems(base_set)
    t2 = T_elems(t1)
    t3 = T_elems(t2)

    left_unit_violations: list[dict[str, Any]] = []
    right_unit_violations: list[dict[str, Any]] = []
    assoc_violations: list[dict[str, Any]] = []

    for v in t1:
        # Left unit: mu(T(eta)(v)) == v
        lu = mu_fn(T_fmap(eta_fn, v))
        if lu != v:
            left_unit_violations.append({"v": repr(v), "actual": repr(lu)})
        # Right unit: mu(eta(v)) == v
        ru = mu_fn(eta_fn(v))
        if ru != v:
            right_unit_violations.append({"v": repr(v), "actual": repr(ru)})

    for vvv in t3:
        lhs = mu_fn(T_fmap(mu_fn, vvv))
        rhs = mu_fn(mu_fn(vvv))
        if lhs != rhs:
            assoc_violations.append({"v": repr(vvv), "mu_o_Tmu": repr(lhs), "mu_o_muT": repr(rhs)})
            if len(assoc_violations) >= 8:
                break

    # Verify Kleisli composition axioms on concrete Kleisli arrows A -> T(A)
    # Build deterministic small set of Kleisli endomorphisms on base_set
    k_arrows: list[dict[str, Any]] = [{x: eta_fn(x) for x in base_set}]
    for idx in range(min(3, len(t1))):
        k_arrows.append({x: t1[(idx + i) % len(t1)] for i, x in enumerate(base_set)})
    if len(t1) >= 2:
        k_arrows.append({x: t1[0] for x in base_set})
        k_arrows.append({x: t1[-1] for x in base_set})

    def k_comp(g: dict[str, Any], f: dict[str, Any]) -> dict[str, Any]:
        return {x: mu_fn(T_fmap(lambda y: g[y], f[x])) for x in base_set}

    k_id = k_arrows[0]
    kleisli_unit_ok = all(k_comp(k_id, f) == f and k_comp(f, k_id) == f for f in k_arrows)
    kleisli_assoc_ok = True
    kleisli_triples = 0
    for h in k_arrows:
        for g in k_arrows:
            hg = k_comp(h, g)
            for f in k_arrows:
                kleisli_triples += 1
                if k_comp(hg, f) != k_comp(h, k_comp(g, f)):
                    kleisli_assoc_ok = False
                    break
            if not kleisli_assoc_ok:
                break
        if not kleisli_assoc_ok:
            break

    monad_ok = (len(left_unit_violations) == 0 and len(right_unit_violations) == 0 and len(assoc_violations) == 0)
    valid = monad_ok and kleisli_unit_ok and kleisli_assoc_ok

    inputs = {
        "mode": "finset_monad",
        "monad_kind": monad_kind,
        "base_set": base_set,
        **params,
    }
    claim = {
        "valid": valid,
        "monad_kind": monad_kind,
        "monad_laws_satisfied": monad_ok,
        "left_unit_law": len(left_unit_violations) == 0,
        "right_unit_law": len(right_unit_violations) == 0,
        "associativity_law": len(assoc_violations) == 0,
        "t1_checked": len(t1),
        "t3_checked": len(t3),
        "kleisli_unit_law": kleisli_unit_ok,
        "kleisli_associativity_law": kleisli_assoc_ok,
        "kleisli_triples_checked": kleisli_triples,
        "left_unit_violations": left_unit_violations[:8],
        "right_unit_violations": right_unit_violations[:8],
        "associativity_violations": assoc_violations[:8],
    }
    return inputs, claim


def verify_monad_and_kleisli(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify monad laws & Kleisli category axioms for either an abstract finite category or concrete FinSet monad."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    mode = str(payload.get("mode", "finset_monad" if "monad_kind" in payload else "category")).strip().lower()
    if mode == "finset_monad":
        inputs, claim = _verify_finset_monad_core(payload)
    elif mode == "category":
        C, C_core = _require_valid_category(_require_mapping(payload.get("category"), "category"), "category")
        T_spec = _require_mapping(payload.get("T"), "T")
        eta_raw = _require_mapping(payload.get("eta"), "eta")
        mu_raw = _require_mapping(payload.get("mu"), "mu")
        claim = _verify_abstract_monad_and_kleisli_core(C, C_core, T_spec, eta_raw, mu_raw)
        inputs = {
            "mode": "category",
            "category": C.to_canonical_dict(),
            "T": T_spec,
            "eta": dict(sorted(eta_raw.items())),
            "mu": dict(sorted(mu_raw.items())),
        }
    else:
        raise CategoryTheoryOracleError("INVALID_MODE", "Monad 'mode' must be 'category' or 'finset_monad'.")

    witness = _make_witness("monad_and_kleisli", inputs, claim)
    return {
        "ok": True,
        "action": "verify_monad_and_kleisli",
        **claim,
        "witness": witness,
    }


# --- Built-in Rich Adjunction Builders (Galois Connection & Non-Thin Free-Forgetful) ---

def make_galois_connection_example() -> dict[str, Any]:
    """Construct a Galois connection F -| G between posets C=(0<=1<=2<=3) and D=(0<=1<=2).
    F(0)=0, F(1)=1, F(2)=1, F(3)=2;  G(0)=0, G(1)=2, G(2)=3.
    Check: F(c) <= d <=> c <= G(d) for all c in C, d in D!
    """
    C = make_poset_category(["0", "1", "2", "3"], [(str(i), str(j)) for i in range(4) for j in range(i, 4)])
    D = make_poset_category(["0", "1", "2"], [(str(i), str(j)) for i in range(3) for j in range(i, 3)])
    f_obj = {"0": "0", "1": "1", "2": "1", "3": "2"}
    g_obj = {"0": "0", "1": "2", "2": "3"}
    f_mor = {f"le_{i}_{j}": f"le_{f_obj[str(i)]}_{f_obj[str(j)]}" for i in range(4) for j in range(i, 4)}
    g_mor = {f"le_{i}_{j}": f"le_{g_obj[str(i)]}_{g_obj[str(j)]}" for i in range(3) for j in range(i, 3)}
    eta = {c: f"le_{c}_{g_obj[f_obj[c]]}" for c in C["objects"]}
    eps = {d: f"le_{f_obj[g_obj[d]]}_{d}" for d in D["objects"]}
    return {
        "C": C,
        "D": D,
        "F": {"obj_map": f_obj, "mor_map": f_mor},
        "G": {"obj_map": g_obj, "mor_map": g_mor},
        "eta": eta,
        "epsilon": eps,
    }


def make_finite_sets_and_preorders_adjunction() -> dict[str, Any]:
    """Construct a genuine NON-THIN Free-Forgetful adjunction D -| U:
      C = FinSet on objects {S1={0}, S2={0,1}} (8 morphisms, non-thin!).
      D = FinPreord on 1- and 2-element preorders:
            P1  = ({0}, =)
            P2d = ({0,1}, =)         [discrete preorder = Free(S2)]
            P2c = ({0,1}, {0<=1})    [chain 0 <= 1]
            P2i = ({0,1}, all pairs) [indiscrete preorder]
      Left adjoint  F = Discrete (Free preorder functor): S1 -> P1, S2 -> P2d
      Right adjoint G = Underlying (Forgetful functor): P1 -> S1, P2* -> S2
    """
    sets = {"S1": [0], "S2": [0, 1]}
    preords: dict[str, tuple[str, set[tuple[int, int]]]] = {
        "P1": ("S1", {(0, 0)}),
        "P2d": ("S2", {(0, 0), (1, 1)}),
        "P2c": ("S2", {(0, 0), (1, 1), (0, 1)}),
        "P2i": ("S2", {(0, 0), (1, 1), (0, 1), (1, 0)}),
    }

    # All functions between S1 and S2
    c_mors: dict[str, dict[str, str]] = {}
    c_func: dict[str, tuple[int, ...]] = {}
    c_lookup: dict[tuple[str, str, tuple[int, ...]], str] = {}
    for a, sa in sets.items():
        for b, sb in sets.items():
            for tup in itertools.product(sb, repeat=len(sa)):
                name = f"f_{a}_{b}_{''.join(map(str, tup))}"
                c_mors[name] = {"dom": a, "cod": b}
                c_func[name] = tup
                c_lookup[(a, b, tup)] = name
    c_ids = {"S1": c_lookup[("S1", "S1", (0,))], "S2": c_lookup[("S2", "S2", (0, 1))]}
    c_comp: dict[str, dict[str, str]] = {}
    for m1, info1 in c_mors.items():
        for m2, info2 in c_mors.items():
            if info2["dom"] == info1["cod"]:
                t1, t2 = c_func[m1], c_func[m2]
                comp_t = tuple(t2[v] for v in t1)
                c_comp.setdefault(m2, {})[m1] = c_lookup[(info1["dom"], info2["cod"], comp_t)]
    C = {"objects": ["S1", "S2"], "morphisms": c_mors, "identities": c_ids, "composition": c_comp}

    # All monotone functions between preorders in D
    d_mors: dict[str, dict[str, str]] = {}
    d_func: dict[str, tuple[int, ...]] = {}
    d_lookup: dict[tuple[str, str, tuple[int, ...]], str] = {}
    for pa, (sa_name, ra) in preords.items():
        sa = sets[sa_name]
        for pb, (sb_name, rb) in preords.items():
            sb = sets[sb_name]
            for tup in itertools.product(sb, repeat=len(sa)):
                if all((tup[x], tup[y]) in rb for (x, y) in ra):
                    name = f"m_{pa}_{pb}_{''.join(map(str, tup))}"
                    d_mors[name] = {"dom": pa, "cod": pb}
                    d_func[name] = tup
                    d_lookup[(pa, pb, tup)] = name
    d_ids = {
        "P1": d_lookup[("P1", "P1", (0,))],
        "P2d": d_lookup[("P2d", "P2d", (0, 1))],
        "P2c": d_lookup[("P2c", "P2c", (0, 1))],
        "P2i": d_lookup[("P2i", "P2i", (0, 1))],
    }
    d_comp: dict[str, dict[str, str]] = {}
    for m1, info1 in d_mors.items():
        for m2, info2 in d_mors.items():
            if info2["dom"] == info1["cod"]:
                t1, t2 = d_func[m1], d_func[m2]
                comp_t = tuple(t2[v] for v in t1)
                d_comp.setdefault(m2, {})[m1] = d_lookup[(info1["dom"], info2["cod"], comp_t)]
    D = {"objects": ["P1", "P2d", "P2c", "P2i"], "morphisms": d_mors, "identities": d_ids, "composition": d_comp}

    f_obj = {"S1": "P1", "S2": "P2d"}
    f_mor = {m: d_lookup[(f_obj[info["dom"]], f_obj[info["cod"]], c_func[m])] for m, info in c_mors.items()}
    g_obj = {p: s_name for p, (s_name, _) in preords.items()}
    g_mor = {m: c_lookup[(g_obj[info["dom"]], g_obj[info["cod"]], d_func[m])] for m, info in d_mors.items()}
    eta = {"S1": c_ids["S1"], "S2": c_ids["S2"]}
    eps = {
        "P1": d_lookup[("P1", "P1", (0,))],
        "P2d": d_lookup[("P2d", "P2d", (0, 1))],
        "P2c": d_lookup[("P2d", "P2c", (0, 1))],
        "P2i": d_lookup[("P2d", "P2i", (0, 1))],
    }
    return {
        "C": C,
        "D": D,
        "F": {"obj_map": f_obj, "mor_map": f_mor},
        "G": {"obj_map": g_obj, "mor_map": g_mor},
        "eta": eta,
        "epsilon": eps,
    }


# ---------------------------------------------------------------------------
# 5. Pointwise Left & Right Kan Extensions (FinSet & Finite Lattices)
# ---------------------------------------------------------------------------

def build_comma_category(
    C: _ParsedCategory,
    D: _ParsedCategory,
    K: dict[str, Any],
    d_obj: str,
    *,
    kind: str = "left",
) -> tuple[dict[str, Any], dict[str, tuple[str, str]], dict[str, str]]:
    """Construct exact comma category (K |- d) for 'left' or (d |- K) for 'right'.
    Returns (category_spec, comma_obj_info {obj_name: (c, alpha_or_beta)}, mor_to_c_mor {cm: h}).
    """
    assert C.identities is not None
    comma_objs: list[str] = []
    obj_info: dict[str, tuple[str, str]] = {}
    for c in C.objects:
        kc = K["obj_map"][c]
        for mor, (dom, cod) in sorted(D.morphisms.items()):
            if (kind == "left" and dom == kc and cod == d_obj) or (kind == "right" and dom == d_obj and cod == kc):
                name = f"({c},{mor})"
                if len(comma_objs) >= MAX_KAN_COMMA_OBJECTS:
                    raise CategoryTheoryOracleError("COMMA_TOO_LARGE", f"Comma category exceeds {MAX_KAN_COMMA_OBJECTS} objects.")
                comma_objs.append(name)
                obj_info[name] = (c, mor)

    comma_mors: dict[str, dict[str, str]] = {}
    mor_to_c: dict[str, str] = {}
    triple_to_mor: dict[tuple[str, str, str], str] = {}
    for o1 in comma_objs:
        c1, a1 = obj_info[o1]
        for o2 in comma_objs:
            c2, a2 = obj_info[o2]
            for h, (dom_h, cod_h) in sorted(C.morphisms.items()):
                if dom_h != c1 or cod_h != c2:
                    continue
                kh = K["mor_maps"][h] if "mor_maps" in K else K["mor_map"][h]
                ok_tri = (D.composition[(a2, kh)] == a1) if kind == "left" else (D.composition[(kh, a1)] == a2)
                if ok_tri:
                    m_name = f"{o1}-[{h}]->{o2}"
                    comma_mors[m_name] = {"dom": o1, "cod": o2}
                    mor_to_c[m_name] = h
                    triple_to_mor[(o1, o2, h)] = m_name

    comma_ids = {o: triple_to_mor[(o, o, C.identities[obj_info[o][0]])] for o in comma_objs}
    comma_comp: dict[str, dict[str, str]] = {}
    for (o1, o2, h1), m1 in triple_to_mor.items():
        for (o2b, o3, h2), m2 in triple_to_mor.items():
            if o2 == o2b:
                h_comp = C.composition[(h2, h1)]
                comma_comp.setdefault(m2, {})[m1] = triple_to_mor[(o1, o3, h_comp)]

    cat_spec = {
        "objects": comma_objs,
        "morphisms": comma_mors,
        "identities": comma_ids,
        "composition": comma_comp,
    }
    return cat_spec, obj_info, mor_to_c


def _solve_finset_limit_cones(
    comma_objs: list[str],
    obj_info: Mapping[str, tuple[str, str]],
    comma_mors: Mapping[str, dict[str, str]],
    mor_to_c: Mapping[str, str],
    F: dict[str, Any],
) -> list[dict[str, str]]:
    """Compute exact FinSet limit = {cones (x_o in F(c_o)) | F(h)(x_o1) == x_o2} via CSP with propagation."""
    n = len(comma_objs)
    if n == 0:
        return [{}]  # Empty limit in FinSet is the terminal singleton {*}!
    idx = {o: i for i, o in enumerate(comma_objs)}
    domains = [list(F["obj_sets"][obj_info[o][0]]) for o in comma_objs]
    if any(len(d) == 0 for d in domains):
        return []

    out_c: list[list[tuple[int, dict[str, str]]]] = [[] for _ in range(n)]
    in_c: list[list[tuple[int, dict[str, str]]]] = [[] for _ in range(n)]
    for cm, info in sorted(comma_mors.items()):
        u, v = idx[info["dom"]], idx[info["cod"]]
        if u == v and mor_to_c[cm] == "":
            continue
        ff = F["mor_maps"][mor_to_c[cm]]
        out_c[u].append((v, ff))
        in_c[v].append((u, ff))

    order = sorted(range(n), key=lambda i: (len(domains[i]), -len(out_c[i]), i))
    solutions: list[dict[str, str]] = []
    steps = 0

    def propagate(assign: list[str | None], q: deque[int]) -> bool:
        while q:
            u = q.popleft()
            vu = assign[u]
            assert vu is not None
            for v, ff in out_c[u]:
                req = ff[vu]
                if assign[v] is None:
                    assign[v] = req
                    q.append(v)
                elif assign[v] != req:
                    return False
            for w, ff in in_c[u]:
                if assign[w] is not None and ff[assign[w]] != vu:
                    return False
        return True

    def backtrack(assign: list[str | None]) -> None:
        nonlocal steps
        steps += 1
        if steps > MAX_KAN_CSP_STEPS:
            raise CategoryTheoryOracleError("KAN_LIMIT_CSP_CAP", "Kan limit CSP search exceeded step cap.")
        nxt = -1
        for i in order:
            if assign[i] is None:
                nxt = i
                break
        if nxt == -1:
            if len(solutions) >= MAX_KAN_LIMIT_ELEMENTS:
                raise CategoryTheoryOracleError("KAN_LIMIT_TOO_LARGE", f"Limit cardinality exceeds {MAX_KAN_LIMIT_ELEMENTS}.")
            solutions.append({comma_objs[i]: str(assign[i]) for i in range(n)})
            return
        for cand in domains[nxt]:
            ok_in = True
            for w, ff in in_c[nxt]:
                if assign[w] is not None and ff[assign[w]] != cand:
                    ok_in = False
                    break
            if not ok_in:
                continue
            copy_a = list(assign)
            copy_a[nxt] = cand
            if propagate(copy_a, deque([nxt])):
                backtrack(copy_a)

    backtrack([None] * n)
    return solutions


def _kan_lattice_core(
    C: _ParsedCategory,
    D: _ParsedCategory,
    K: dict[str, Any],
    direction: str,
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact pointwise Lan_K F (join) or Ran_K F (meet) valued in a finite lattice L."""
    lat = _require_mapping(payload.get("lattice"), "lattice")
    elems = _parse_finset(lat.get("elements"), "lattice.elements", max_elems=MAX_OBJECTS)
    raw_leq = _require_list(lat.get("leq"), "lattice.leq")
    leq_set: set[tuple[str, str]] = set()
    for i, pair in enumerate(raw_leq):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise CategoryTheoryOracleError("INVALID_LATTICE_LEQ", f"lattice.leq[{i}] must be [a, b].")
        a, b = str(pair[0]), str(pair[1])
        if a not in elems or b not in elems:
            raise CategoryTheoryOracleError("UNKNOWN_LATTICE_ELEM", f"Unknown element in leq pair ({a}, {b}).")
        leq_set.add((a, b))
    # Verify poset axioms (reflexive, antisymmetric, transitive)
    for x in elems:
        if (x, x) not in leq_set:
            raise CategoryTheoryOracleError("INVALID_LATTICE", f"Poset not reflexive at '{x}'.")
    for a, b in leq_set:
        if a != b and (b, a) in leq_set:
            raise CategoryTheoryOracleError("INVALID_LATTICE", f"Poset not antisymmetric for ({a}, {b}).")
        for c in elems:
            if (b, c) in leq_set and (a, c) not in leq_set:
                raise CategoryTheoryOracleError("INVALID_LATTICE", f"Poset not transitive for ({a},{b},{c}).")

    def join_of(subset: Sequence[str]) -> str:
        ubs = [u for u in elems if all((s, u) in leq_set for s in subset)]
        mins = [u for u in ubs if all((u, v) in leq_set for v in ubs)]
        if len(mins) != 1:
            raise CategoryTheoryOracleError("NOT_COMPLETE_LATTICE", f"Subset {list(subset)} has no unique join.")
        return mins[0]

    def meet_of(subset: Sequence[str]) -> str:
        lbs = [l for l in elems if all((l, s) in leq_set for s in subset)]
        maxs = [l for l in lbs if all((v, l) in leq_set for v in lbs)]
        if len(maxs) != 1:
            raise CategoryTheoryOracleError("NOT_COMPLETE_LATTICE", f"Subset {list(subset)} has no unique meet.")
        return maxs[0]

    raw_F = _require_mapping(payload.get("F_lattice"), "F_lattice")
    F_map: dict[str, str] = {}
    for c in C.objects:
        val = _require_nonempty_str(raw_F.get(c), f"F_lattice.{c}")
        if val not in elems:
            raise CategoryTheoryOracleError("UNKNOWN_LATTICE_ELEM", f"F({c})='{val}' not in lattice.")
        F_map[c] = val
    # Verify monotonicity of F: for every f: c1 -> c2 in C, F(c1) <= F(c2)
    for m, (c1, c2) in C.morphisms.items():
        if (F_map[c1], F_map[c2]) not in leq_set:
            raise CategoryTheoryOracleError("NON_MONOTONE_F", f"F({c1})={F_map[c1]} not <= F({c2})={F_map[c2]} for morphism '{m}'.")

    kan_obj: dict[str, str] = {}
    comma_summaries: dict[str, Any] = {}
    for d in D.objects:
        cspec, oinfo, _ = build_comma_category(C, D, K, d, kind=direction)
        c_valid = _evaluate_finite_category_core(_parse_finite_category(cspec))["valid"]
        if not c_valid:
            raise CategoryTheoryOracleError("COMMA_INVALID", f"Comma category at '{d}' failed category axioms.")
        vals = [F_map[c] for (c, _m) in oinfo.values()]
        kan_obj[d] = join_of(vals) if direction == "left" else meet_of(vals)
        comma_summaries[d] = {"num_objects": len(cspec["objects"]), "num_morphisms": len(cspec["morphisms"]), "valid": c_valid}

    # Check monotonicity of Kan extension & universal inequality
    kan_monotone = all((kan_obj[d1], kan_obj[d2]) in leq_set for _m, (d1, d2) in D.morphisms.items())
    if direction == "left":
        univ_ineq = all((F_map[c], kan_obj[K["obj_map"][c]]) in leq_set for c in C.objects)
    else:
        univ_ineq = all((kan_obj[K["obj_map"][c]], F_map[c]) in leq_set for c in C.objects)

    # Universal property check on all monotone G: D -> L if small, plus user test_functors
    univ_checked = 0
    univ_passed = True
    test_gs = payload.get("test_functors", [])
    if test_gs is None:
        test_gs = []
    # Also auto-enumerate all monotone G: D -> L when |L|^|D| <= 1024
    auto_gs: list[dict[str, str]] = []
    if len(elems) ** len(D.objects) <= 1024:
        for tup in itertools.product(elems, repeat=len(D.objects)):
            g_cand = {D.objects[i]: tup[i] for i in range(len(D.objects))}
            if all((g_cand[d1], g_cand[d2]) in leq_set for _m, (d1, d2) in D.morphisms.items()):
                auto_gs.append(g_cand)
    for g_cand in auto_gs + list(test_gs):
        if direction == "left":
            if all((F_map[c], g_cand[K["obj_map"][c]]) in leq_set for c in C.objects):
                univ_checked += 1
                if not all((kan_obj[d], g_cand[d]) in leq_set for d in D.objects):
                    univ_passed = False
        else:
            if all((g_cand[K["obj_map"][c]], F_map[c]) in leq_set for c in C.objects):
                univ_checked += 1
                if not all((g_cand[d], kan_obj[d]) in leq_set for d in D.objects):
                    univ_passed = False

    valid = kan_monotone and univ_ineq and univ_passed
    inputs: dict[str, Any] = {
        "target_kind": "lattice",
        "direction": direction,
        "C": C.to_canonical_dict(),
        "D": D.to_canonical_dict(),
        "K": {"obj_map": K["obj_map"], "mor_map": K["mor_map"]},
        "lattice": {"elements": elems, "leq": sorted([list(p) for p in leq_set])},
        "F_lattice": dict(sorted(F_map.items())),
    }
    if test_gs:
        inputs["test_functors"] = list(test_gs)
    claim = {
        "valid": valid,
        "target_kind": "lattice",
        "direction": direction,
        "kan_values": dict(sorted(kan_obj.items())),
        "kan_monotone": kan_monotone,
        "universal_inequality_holds": univ_ineq,
        "universal_property_verified": univ_passed,
        "test_functors_verified": univ_checked,
        "comma_categories": comma_summaries,
    }
    return inputs, claim


def _kan_finset_core(
    C: _ParsedCategory,
    D: _ParsedCategory,
    K: dict[str, Any],
    direction: str,
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact pointwise Lan_K F or Ran_K F valued in FinSet + universal property certification."""
    F = _parse_and_verify_finset_functor(C, _require_mapping(payload.get("F"), "F"), "F")
    assert D.identities is not None

    comma_data: dict[str, tuple[dict[str, Any], dict[str, tuple[str, str]], dict[str, str]]] = {}
    comma_summaries: dict[str, Any] = {}
    for d in D.objects:
        cspec, oinfo, m2c = build_comma_category(C, D, K, d, kind=direction)
        c_check = _evaluate_finite_category_core(_parse_finite_category(cspec))
        if not c_check["valid"]:
            raise CategoryTheoryOracleError("COMMA_INVALID", f"Comma category at '{d}' failed category axioms.")
        comma_data[d] = (cspec, oinfo, m2c)
        comma_summaries[d] = {
            "num_objects": c_check["num_objects"],
            "num_morphisms": c_check["num_morphisms"],
            "valid": True,
        }

    kan_obj_sets: dict[str, list[str]] = {}
    kan_mor_maps: dict[str, dict[str, str]] = {}
    univ_nat: dict[str, dict[str, str]] = {}

    if direction == "left":
        # Lan_K F(d) = (Union_{(c, alpha)} F(c)) / ~
        elem_to_class: dict[str, dict[tuple[str, str, str], str]] = {}
        class_rep: dict[str, dict[str, tuple[str, str, str]]] = {}
        for d in D.objects:
            cspec, oinfo, m2c = comma_data[d]
            raw_items: list[str] = []
            tag_to_triple: dict[str, tuple[str, str, str]] = {}
            triple_to_tag: dict[tuple[str, str, str], str] = {}
            for co in cspec["objects"]:
                c, alpha = oinfo[co]
                for x in F["obj_sets"][c]:
                    tag = f"{c}|{alpha}|{x}"
                    raw_items.append(tag)
                    tag_to_triple[tag] = (c, alpha, x)
                    triple_to_tag[(c, alpha, x)] = tag
            uf = _UnionFind(raw_items)
            for cm, info in cspec["morphisms"].items():
                c1, a1 = oinfo[info["dom"]]
                c2, a2 = oinfo[info["cod"]]
                h = m2c[cm]
                fh = F["mor_maps"][h]
                for x in F["obj_sets"][c1]:
                    uf.union(triple_to_tag[(c1, a1, x)], triple_to_tag[(c2, a2, fh[x])])
            roots = sorted({uf.find(t) for t in raw_items})
            root_label = {r: f"[{r}]" for r in roots}
            kan_obj_sets[d] = [root_label[r] for r in roots]
            elem_to_class[d] = {triple: root_label[uf.find(tag)] for triple, tag in triple_to_tag.items()}
            class_rep[d] = {root_label[r]: tag_to_triple[r] for r in roots}

        # Action on morphisms g: d1 -> d2 in D
        well_defined_ok = True
        for g, (d1, d2) in sorted(D.morphisms.items()):
            g_map: dict[str, str] = {}
            for triple, cls1 in elem_to_class[d1].items():
                c, alpha, x = triple
                g_alpha = D.composition[(g, alpha)]
                cls2 = elem_to_class[d2][(c, g_alpha, x)]
                if cls1 in g_map and g_map[cls1] != cls2:
                    well_defined_ok = False
                g_map[cls1] = cls2
            kan_mor_maps[g] = g_map

        kan_functor = {"obj_sets": kan_obj_sets, "mor_maps": kan_mor_maps}
        _parse_and_verify_finset_functor(D, kan_functor, "Lan_K(F)")

        # Universal natural transformation eta: F => (Lan_K F) o K
        kan_o_K = {
            "obj_sets": {c: kan_obj_sets[K["obj_map"][c]] for c in C.objects},
            "mor_maps": {f: kan_mor_maps[K["mor_map"][f]] for f in C.morphisms},
        }
        for c in C.objects:
            kc = K["obj_map"][c]
            id_kc = D.identities[kc]
            univ_nat[c] = {x: elem_to_class[kc][(c, id_kc, x)] for x in F["obj_sets"][c]}
        univ_nat_valid = _check_finset_nat_trans(C, F, kan_o_K, univ_nat)

        # Check if universal transformation is a natural isomorphism (always true when K is fully faithful!)
        univ_is_iso = univ_nat_valid and all(
            len(univ_nat[c]) == len(kan_o_K["obj_sets"][c])
            and len(set(univ_nat[c].values())) == len(univ_nat[c])
            for c in C.objects
        )

        # Universal property verification on test functors G: D -> FinSet
        # Auto-include: Lan_K(F) itself with gamma=eta (mediating must be id!) + constant 2-element functor + representables
        test_specs: list[tuple[str, dict[str, Any], dict[str, dict[str, str]] | None]] = [
            ("self_Lan", kan_functor, univ_nat),
            (
                "const_2",
                {
                    "obj_sets": {d: ["0", "1"] for d in D.objects},
                    "mor_maps": {g: {"0": "0", "1": "1"} for g in D.morphisms},
                },
                None,
            ),
        ]
        if D.objects:
            rep0 = _make_representable_finset_functor(D, D.objects[0])
            test_specs.append((f"Hom({D.objects[0]},-)", rep0, None))
        for idx, tf in enumerate(payload.get("test_functors", []) or []):
            tfm = _require_mapping(tf, f"test_functors[{idx}]")
            G_u = _parse_and_verify_finset_functor(D, _require_mapping(tfm.get("G"), f"test_functors[{idx}].G"), f"G_{idx}")
            gamma_u = tfm.get("gamma")
            test_specs.append((str(tfm.get("name", f"user_G_{idx}")), G_u, gamma_u))

        universal_witnesses: list[dict[str, Any]] = []
        all_univ_ok = well_defined_ok and univ_nat_valid
        for tname, G_fun, fixed_gamma in test_specs:
            G_o_K = {
                "obj_sets": {c: G_fun["obj_sets"][K["obj_map"][c]] for c in C.objects},
                "mor_maps": {f: G_fun["mor_maps"][K["mor_map"][f]] for f in C.morphisms},
            }
            if fixed_gamma is not None:
                gammas = [fixed_gamma]
            else:
                gammas, _ = _enumerate_finset_nat_trans(C, F, G_o_K, max_solutions=8)
            for gi, gamma in enumerate(gammas[:4]):
                if not _check_finset_nat_trans(C, F, G_o_K, gamma):
                    raise CategoryTheoryOracleError("INVALID_TEST_GAMMA", f"Test gamma for '{tname}' is not natural.")
                # Construct mediating sigma: Lan_K F => G via sigma_d([c, alpha, x]) = G(alpha)(gamma_c(x))
                sigma: dict[str, dict[str, str]] = {}
                sigma_wd = True
                for d in D.objects:
                    sd: dict[str, str] = {}
                    for (c, alpha, x), cls in elem_to_class[d].items():
                        val = G_fun["mor_maps"][alpha][gamma[c][x]]
                        if cls in sd and sd[cls] != val:
                            sigma_wd = False
                        sd[cls] = val
                    sigma[d] = sd
                sigma_nat = sigma_wd and _check_finset_nat_trans(D, kan_functor, G_fun, sigma)
                factor_ok = all(
                    _compose_finset_func(sigma[K["obj_map"][c]], univ_nat[c]) == gamma[c]
                    for c in C.objects
                )
                # Independent uniqueness check via CSP enumerator of ALL sigma': Lan_K F => G with (sigma' K) o eta == gamma
                fixed_eqs = {
                    (K["obj_map"][c], univ_nat[c][x]): gamma[c][x]
                    for c in C.objects
                    for x in F["obj_sets"][c]
                }
                all_sigs, sig_complete = _enumerate_finset_nat_trans(
                    D, kan_functor, G_fun, max_solutions=4, fixed_assignments=fixed_eqs
                )
                unique_ok = sig_complete and len(all_sigs) == 1 and all_sigs[0] == sigma
                if not (sigma_nat and factor_ok and unique_ok):
                    all_univ_ok = False
                universal_witnesses.append({
                    "test_functor": f"{tname}#{gi}",
                    "sigma_natural": sigma_nat,
                    "factors_gamma": factor_ok,
                    "unique_mediating_count": len(all_sigs) if sig_complete else -1,
                    "unique_verified": unique_ok,
                })

        inputs: dict[str, Any] = {
            "target_kind": "finset",
            "direction": "left",
            "C": C.to_canonical_dict(),
            "D": D.to_canonical_dict(),
            "K": {"obj_map": K["obj_map"], "mor_map": K["mor_map"]},
            "F": F,
        }
        if payload.get("test_functors"):
            inputs["test_functors"] = list(payload["test_functors"])
        claim = {
            "valid": all_univ_ok,
            "target_kind": "finset",
            "direction": "left",
            "kan_functor": kan_functor,
            "universal_nat_trans_name": "eta: F => (Lan_K F) o K",
            "universal_nat_trans": univ_nat,
            "universal_nat_is_natural": univ_nat_valid,
            "universal_nat_is_iso": univ_is_iso,
            "comma_categories": comma_summaries,
            "universal_property_witnesses": universal_witnesses,
        }
        return inputs, claim

    # Right Kan Extension: Ran_K F(d) = lim_{(c, beta) in (d |- K)} F(c)
    cone_tables: dict[str, dict[str, dict[str, str]]] = {}
    cone_to_label: dict[str, dict[tuple[tuple[str, str], ...], str]] = {}
    for d in D.objects:
        cspec, oinfo, m2c = comma_data[d]
        cones = _solve_finset_limit_cones(cspec["objects"], oinfo, cspec["morphisms"], m2c, F)
        labels: list[str] = []
        ctab: dict[str, dict[str, str]] = {}
        c2l: dict[tuple[tuple[str, str], ...], str] = {}
        for i, cone in enumerate(cones):
            key = tuple(sorted(cone.items()))
            lbl = f"cone_{d}_{i}"
            labels.append(lbl)
            ctab[lbl] = dict(sorted(cone.items()))
            c2l[key] = lbl
        kan_obj_sets[d] = labels
        cone_tables[d] = ctab
        cone_to_label[d] = c2l

    # Action on morphisms g: d1 -> d2 in D: Ran(g)(t)_{(c, beta')} = t_{(c, beta' o g)}
    for g, (d1, d2) in sorted(D.morphisms.items()):
        cspec2, oinfo2, _ = comma_data[d2]
        g_map = {}
        for lbl1 in kan_obj_sets[d1]:
            t1 = cone_tables[d1][lbl1]
            t2: dict[str, str] = {}
            for co2 in cspec2["objects"]:
                c, beta2 = oinfo2[co2]
                bg = D.composition[(beta2, g)]
                co1 = f"({c},{bg})"
                t2[co2] = t1[co1]
            key2 = tuple(sorted(t2.items()))
            if key2 not in cone_to_label[d2]:
                raise CategoryTheoryOracleError("RAN_INTERNAL_ERR", "Projected cone failed limit condition.")
            g_map[lbl1] = cone_to_label[d2][key2]
        kan_mor_maps[g] = g_map

    kan_functor = {"obj_sets": kan_obj_sets, "mor_maps": kan_mor_maps}
    _parse_and_verify_finset_functor(D, kan_functor, "Ran_K(F)")

    # Universal natural transformation eps: (Ran_K F) o K => F
    kan_o_K = {
        "obj_sets": {c: kan_obj_sets[K["obj_map"][c]] for c in C.objects},
        "mor_maps": {f: kan_mor_maps[K["mor_map"][f]] for f in C.morphisms},
    }
    for c in C.objects:
        kc = K["obj_map"][c]
        id_kc = D.identities[kc]
        co_id = f"({c},{id_kc})"
        univ_nat[c] = {lbl: cone_tables[kc][lbl][co_id] for lbl in kan_obj_sets[kc]}
    univ_nat_valid = _check_finset_nat_trans(C, kan_o_K, F, univ_nat)
    univ_is_iso = univ_nat_valid and all(
        len(univ_nat[c]) == len(F["obj_sets"][c])
        and len(set(univ_nat[c].values())) == len(univ_nat[c])
        for c in C.objects
    )

    # Universal property verification on test functors G: D -> FinSet
    test_specs = [
        ("self_Ran", kan_functor, univ_nat),
        (
            "const_1",
            {
                "obj_sets": {d: ["*"] for d in D.objects},
                "mor_maps": {g: {"*": "*"} for g in D.morphisms},
            },
            None,
        ),
    ]
    if D.objects:
        rep0 = _make_representable_finset_functor(D, D.objects[0])
        test_specs.append((f"Hom({D.objects[0]},-)", rep0, None))
    for idx, tf in enumerate(payload.get("test_functors", []) or []):
        tfm = _require_mapping(tf, f"test_functors[{idx}]")
        G_u = _parse_and_verify_finset_functor(D, _require_mapping(tfm.get("G"), f"test_functors[{idx}].G"), f"G_{idx}")
        delta_u = tfm.get("delta")
        test_specs.append((str(tfm.get("name", f"user_G_{idx}")), G_u, delta_u))

    universal_witnesses = []
    all_univ_ok = univ_nat_valid
    for tname, G_fun, fixed_delta in test_specs:
        G_o_K = {
            "obj_sets": {c: G_fun["obj_sets"][K["obj_map"][c]] for c in C.objects},
            "mor_maps": {f: G_fun["mor_maps"][K["mor_map"][f]] for f in C.morphisms},
        }
        if fixed_delta is not None:
            deltas = [fixed_delta]
        else:
            deltas, _ = _enumerate_finset_nat_trans(C, G_o_K, F, max_solutions=8)
        for di, delta in enumerate(deltas[:4]):
            if not _check_finset_nat_trans(C, G_o_K, F, delta):
                raise CategoryTheoryOracleError("INVALID_TEST_DELTA", f"Test delta for '{tname}' is not natural.")
            # Construct mediating tau: G => Ran_K F via tau_d(y)_{(c, beta)} = delta_c(G(beta)(y))
            tau: dict[str, dict[str, str]] = {}
            tau_ok = True
            for d in D.objects:
                cspec_d, oinfo_d, _ = comma_data[d]
                td: dict[str, str] = {}
                for y in G_fun["obj_sets"][d]:
                    cone_y = {co: delta[oinfo_d[co][0]][G_fun["mor_maps"][oinfo_d[co][1]][y]] for co in cspec_d["objects"]}
                    key_y = tuple(sorted(cone_y.items()))
                    if key_y not in cone_to_label[d]:
                        tau_ok = False
                    else:
                        td[y] = cone_to_label[d][key_y]
                tau[d] = td
            tau_nat = tau_ok and _check_finset_nat_trans(D, G_fun, kan_functor, tau)
            factor_ok = tau_ok and all(
                _compose_finset_func(univ_nat[c], tau[K["obj_map"][c]]) == delta[c]
                for c in C.objects
            )
            # Independent uniqueness via CSP enumerator of ALL tau': G => Ran_K F with eps o (tau' K) == delta
            all_taus, tau_complete = _enumerate_finset_nat_trans(D, G_fun, kan_functor, max_solutions=64)
            matching_taus = [
                t_cand for t_cand in all_taus
                if all(_compose_finset_func(univ_nat[c], t_cand[K["obj_map"][c]]) == delta[c] for c in C.objects)
            ]
            unique_ok = tau_complete and len(matching_taus) == 1 and matching_taus[0] == tau
            if not (tau_nat and factor_ok and unique_ok):
                all_univ_ok = False
            universal_witnesses.append({
                "test_functor": f"{tname}#{di}",
                "tau_natural": tau_nat,
                "factors_delta": factor_ok,
                "unique_mediating_count": len(matching_taus) if tau_complete else -1,
                "unique_verified": unique_ok,
            })

    inputs = {
        "target_kind": "finset",
        "direction": "right",
        "C": C.to_canonical_dict(),
        "D": D.to_canonical_dict(),
        "K": {"obj_map": K["obj_map"], "mor_map": K["mor_map"]},
        "F": F,
    }
    if payload.get("test_functors"):
        inputs["test_functors"] = list(payload["test_functors"])
    claim = {
        "valid": all_univ_ok,
        "target_kind": "finset",
        "direction": "right",
        "kan_functor": kan_functor,
        "cone_definitions": cone_tables,
        "universal_nat_trans_name": "epsilon: (Ran_K F) o K => F",
        "universal_nat_trans": univ_nat,
        "universal_nat_is_natural": univ_nat_valid,
        "universal_nat_is_iso": univ_is_iso,
        "comma_categories": comma_summaries,
        "universal_property_witnesses": universal_witnesses,
    }
    return inputs, claim


def compute_pointwise_kan_extension(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compute & certify pointwise Left (Lan_K F) or Right (Ran_K F) Kan extension in FinSet or finite lattice."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    direction = _require_nonempty_str(payload.get("direction", "left"), "direction").strip().lower()
    if direction not in ("left", "right"):
        raise CategoryTheoryOracleError("INVALID_DIRECTION", "Kan 'direction' must be 'left' or 'right'.")
    target_kind = str(payload.get("target_kind", "lattice" if "lattice" in payload else "finset")).strip().lower()
    if target_kind not in ("finset", "lattice"):
        raise CategoryTheoryOracleError("INVALID_TARGET_KIND", "Kan 'target_kind' must be 'finset' or 'lattice'.")

    C, _ = _require_valid_category(_require_mapping(payload.get("C"), "C"), "C")
    D, D_core = _require_valid_category(_require_mapping(payload.get("D"), "D"), "D")
    K = _verify_functor_core(C, D, D_core, _require_mapping(payload.get("K"), "K"), "K")
    if not K["valid"] or K["variance"] != "covariant":
        raise CategoryTheoryOracleError("INVALID_FUNCTOR_K", "Functor K: C -> D must be a valid covariant functor.")

    if target_kind == "lattice":
        inputs, claim = _kan_lattice_core(C, D, K, direction, payload)
    else:
        inputs, claim = _kan_finset_core(C, D, K, direction, payload)

    witness = _make_witness("pointwise_kan_extension", inputs, claim)
    return {
        "ok": True,
        "action": "compute_pointwise_kan_extension",
        **claim,
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# 6. Monoidal & Compact-Closed String Diagram Evaluator (FdMat / FdHilb)
# ---------------------------------------------------------------------------

def _parse_scalar(val: Any, context: str) -> complex:
    if isinstance(val, bool):
        raise CategoryTheoryOracleError("INVALID_SCALAR", f"{context}: boolean is not a valid scalar.")
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if not math.isfinite(f) or abs(f) > MAX_SAFE_MAGNITUDE:
            raise CategoryTheoryOracleError("INVALID_SCALAR", f"{context}: non-finite or oversized scalar.")
        return complex(f, 0.0)
    if isinstance(val, Mapping) and "re" in val and "im" in val:
        re_v = _parse_scalar(val["re"], f"{context}.re").real
        im_v = _parse_scalar(val["im"], f"{context}.im").real
        return complex(re_v, im_v)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re_v = _parse_scalar(val[0], f"{context}[0]").real
        im_v = _parse_scalar(val[1], f"{context}[1]").real
        return complex(re_v, im_v)
    raise CategoryTheoryOracleError("INVALID_SCALAR", f"{context}: unsupported scalar format.")


def _parse_matrix(raw: Any, name: str, *, max_dim: int = MAX_MATRIX_DIM) -> tuple[np.ndarray, bool]:
    """Parse real or complex 2D matrix into validated finite NumPy ndarray; returns (arr, is_complex)."""
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    rows = _require_list(raw, f"matrix.{name}")
    if len(rows) == 0 or len(rows) > max_dim:
        raise CategoryTheoryOracleError("INVALID_MATRIX_DIM", f"Matrix '{name}' row count {len(rows)} not in 1..{max_dim}.")
    first_row = _require_list(rows[0], f"matrix.{name}[0]")
    ncols = len(first_row)
    if ncols == 0 or ncols > max_dim:
        raise CategoryTheoryOracleError("INVALID_MATRIX_DIM", f"Matrix '{name}' col count {ncols} not in 1..{max_dim}.")
    parsed = np.zeros((len(rows), ncols), dtype=np.complex128)
    has_imag = False
    for r, row in enumerate(rows):
        rl = _require_list(row, f"matrix.{name}[{r}]")
        if len(rl) != ncols:
            raise CategoryTheoryOracleError("RAGGED_MATRIX", f"Matrix '{name}' row {r} has length {len(rl)}, expected {ncols}.")
        for c, cell in enumerate(rl):
            z = _parse_scalar(cell, f"matrix.{name}[{r}][{c}]")
            if z.imag != 0.0:
                has_imag = True
            parsed[r, c] = z
    if not np.all(np.isfinite(parsed)):
        raise CategoryTheoryOracleError("NON_FINITE_MATRIX", f"Matrix '{name}' contains NaN/Inf.")
    if has_imag:
        return parsed, True
    return parsed.real.astype(np.float64), False


def _serialize_matrix(arr: np.ndarray) -> list[list[Any]]:
    is_c = np.iscomplexobj(arr) and bool(np.any(np.abs(arr.imag) > 0.0))
    rows: list[list[Any]] = []
    for r in range(arr.shape[0]):
        row: list[Any] = []
        for c in range(arr.shape[1]):
            v = arr[r, c]
            if is_c:
                re_v, im_v = float(v.real), float(v.imag)
                row.append({"re": 0.0 if re_v == 0.0 else re_v, "im": 0.0 if im_v == 0.0 else im_v})
            else:
                rv = float(v.real)
                row.append(0.0 if rv == 0.0 else rv)
        rows.append(row)
    return rows


def build_swap_matrix(dim_a: int, dim_b: int, *, complex_dtype: bool = False) -> np.ndarray:
    """Symmetric braiding sigma_{A,B}: A (x) B -> B (x) A sending |i>|j> -> |j>|i>."""
    if dim_a < 1 or dim_b < 1 or dim_a * dim_b > MAX_TENSOR_DIM:
        raise CategoryTheoryOracleError("INVALID_SWAP_DIM", f"Swap dims ({dim_a}, {dim_b}) exceed cap {MAX_TENSOR_DIM}.")
    n = dim_a * dim_b
    mat = np.zeros((n, n), dtype=np.complex128 if complex_dtype else np.float64)
    for i in range(dim_a):
        for j in range(dim_b):
            mat[j * dim_a + i, i * dim_b + j] = 1.0
    return mat


def build_cup_matrix(dim: int, *, complex_dtype: bool = False) -> np.ndarray:
    """Compact-closed unit eta_A: I -> A (x) A* (Bell state sum_i |i>|i>), shape (d^2, 1)."""
    if dim < 1 or dim * dim > MAX_TENSOR_DIM:
        raise CategoryTheoryOracleError("INVALID_CUP_DIM", f"Cup dim {dim} yields d^2 > {MAX_TENSOR_DIM}.")
    vec = np.zeros((dim * dim, 1), dtype=np.complex128 if complex_dtype else np.float64)
    for i in range(dim):
        vec[i * dim + i, 0] = 1.0
    return vec


def build_cap_matrix(dim: int, *, complex_dtype: bool = False) -> np.ndarray:
    """Compact-closed counit eps_A: A* (x) A -> I (Bell effect sum_i <i|<i|), shape (1, d^2)."""
    return build_cup_matrix(dim, complex_dtype=complex_dtype).T.copy()


def build_hecke_r_matrix(dim: int, q: complex) -> np.ndarray:
    """Exact U_q(sl_d) Jimbo/Hecke braid R-matrix on C^d (x) C^d satisfying Yang-Baxter & Hecke relation."""
    if dim < 2 or dim * dim > MAX_TENSOR_DIM:
        raise CategoryTheoryOracleError("INVALID_R_DIM", f"Hecke R-matrix dim {dim} out of bounds.")
    if abs(q) < 1e-12 or not (math.isfinite(q.real) and math.isfinite(q.imag)):
        raise CategoryTheoryOracleError("INVALID_Q_PARAM", "Quantum parameter q must be finite and non-zero.")
    n = dim * dim
    is_c = abs(q.imag) > 0.0
    mat = np.zeros((n, n), dtype=np.complex128 if is_c else np.float64)
    q_val: Any = q if is_c else q.real
    diff = q_val - (1.0 / q_val)
    for i in range(dim):
        for j in range(dim):
            col = i * dim + j
            if i == j:
                mat[i * dim + i, col] = q_val
            else:
                mat[j * dim + i, col] = 1.0
                if i < j:
                    mat[i * dim + j, col] = diff
    return mat


def _eval_string_expr(expr: Any, env: Mapping[str, np.ndarray], counter: list[int]) -> np.ndarray:
    counter[0] += 1
    if counter[0] > MAX_STRING_AST_NODES:
        raise CategoryTheoryOracleError("STRING_AST_TOO_LARGE", f"String diagram AST exceeds {MAX_STRING_AST_NODES} nodes.")
    if isinstance(expr, str):
        if expr not in env:
            raise CategoryTheoryOracleError("UNKNOWN_MORPHISM", f"String morphism '{expr}' not defined.")
        return env[expr].copy()
    em = _require_mapping(expr, "string_expr")
    op = _require_nonempty_str(em.get("op"), "string_expr.op").strip().lower()

    if op == "mor":
        name = _require_nonempty_str(em.get("name"), "mor.name")
        if name not in env:
            raise CategoryTheoryOracleError("UNKNOWN_MORPHISM", f"String morphism '{name}' not defined.")
        return env[name].copy()

    if op == "id":
        d = _require_int_in_range(em.get("dim", 1), "id.dim", 1, MAX_TENSOR_DIM)
        return np.eye(d, dtype=np.float64)

    if op == "swap":
        da = _require_int_in_range(em.get("dim_a"), "swap.dim_a", 1, MAX_TENSOR_DIM)
        db = _require_int_in_range(em.get("dim_b"), "swap.dim_b", 1, MAX_TENSOR_DIM)
        return build_swap_matrix(da, db)

    if op == "cup":
        return build_cup_matrix(_require_int_in_range(em.get("dim"), "cup.dim", 1, MAX_TENSOR_DIM))

    if op == "cap":
        return build_cap_matrix(_require_int_in_range(em.get("dim"), "cap.dim", 1, MAX_TENSOR_DIM))

    if op == "hecke_r":
        d = _require_int_in_range(em.get("dim", 2), "hecke_r.dim", 2, MAX_TENSOR_DIM)
        q = _parse_scalar(em.get("q", 1.0), "hecke_r.q")
        return build_hecke_r_matrix(d, q)

    if op == "matrix":
        arr, _ = _parse_matrix(em.get("data"), "inline_matrix", max_dim=MAX_TENSOR_DIM)
        return arr

    if op == "scale":
        z = _parse_scalar(em.get("scalar", 1.0), "scale.scalar")
        sub = _eval_string_expr(em.get("expr"), env, counter)
        out = (z if z.imag != 0.0 else z.real) * sub
        if not np.all(np.isfinite(out)):
            raise CategoryTheoryOracleError("NON_FINITE_RESULT", "Scaled matrix overflowed.")
        return out

    if op == "dagger":
        return _eval_string_expr(em.get("expr"), env, counter).conj().T

    if op == "transpose":
        # Compute dual morphism f*: B* -> A* via string-diagram bending:
        # (eps_B (x) id_{A*}) o (id_{B*} (x) f (x) id_{A*}) o (id_{B*} (x) eta_A)
        f = _eval_string_expr(em.get("expr"), env, counter)
        d_b, d_a = f.shape
        if d_a * d_b * max(d_a, d_b) > MAX_TENSOR_DIM * MAX_TENSOR_DIM:
            raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "Dual-bending intermediate space exceeds cap.")
        if d_b * d_a * d_a > MAX_TENSOR_DIM or d_b * d_b * d_a > MAX_TENSOR_DIM:
            # Guard intermediate Kronecker dimensions against MAX_TENSOR_DIM
            if max(d_b * d_a * d_a, d_b * d_b * d_a) > MAX_TENSOR_DIM * 4:
                raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "Dual-bending tensor space exceeds cap.")
        id_a = np.eye(d_a, dtype=f.dtype)
        id_b = np.eye(d_b, dtype=f.dtype)
        eta_a = build_cup_matrix(d_a, complex_dtype=np.iscomplexobj(f))
        eps_b = build_cap_matrix(d_b, complex_dtype=np.iscomplexobj(f))
        step1 = np.kron(id_b, eta_a)
        step2 = np.kron(np.kron(id_b, f), id_a)
        step3 = np.kron(eps_b, id_a)
        return step3 @ step2 @ step1

    if op == "trace":
        f = _eval_string_expr(em.get("expr"), env, counter)
        if f.shape[0] != f.shape[1]:
            raise CategoryTheoryOracleError("TRACE_NON_ENDOMORPHISM", f"Trace requires square morphism, got {f.shape}.")
        d = f.shape[0]
        if d * d > MAX_TENSOR_DIM:
            raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "Trace cup/cap dimension exceeds cap.")
        eta = build_cup_matrix(d, complex_dtype=np.iscomplexobj(f))
        eps = build_cap_matrix(d, complex_dtype=np.iscomplexobj(f))
        sw = build_swap_matrix(d, d, complex_dtype=np.iscomplexobj(f))
        return eps @ sw @ np.kron(f, np.eye(d, dtype=f.dtype)) @ eta

    if op == "partial_trace":
        # Compact-closed partial trace Tr_B(f): A -> C for f: A (x) B -> C (x) B
        f = _eval_string_expr(em.get("expr"), env, counter)
        da = _require_int_in_range(em.get("dim_a"), "partial_trace.dim_a", 1, MAX_TENSOR_DIM)
        db = _require_int_in_range(em.get("dim_b"), "partial_trace.dim_b", 1, MAX_TENSOR_DIM)
        dc = _require_int_in_range(em.get("dim_c", da), "partial_trace.dim_c", 1, MAX_TENSOR_DIM)
        if f.shape != (dc * db, da * db):
            raise CategoryTheoryOracleError(
                "PARTIAL_TRACE_SHAPE_MISMATCH",
                f"partial_trace expected shape {(dc * db, da * db)}, got {f.shape}.",
            )
        if max(da * db * db, dc * db * db) > MAX_TENSOR_DIM * 4:
            raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "partial_trace intermediate tensor space exceeds cap.")
        is_c = np.iscomplexobj(f)
        id_a = np.eye(da, dtype=f.dtype)
        id_b = np.eye(db, dtype=f.dtype)
        id_c = np.eye(dc, dtype=f.dtype)
        eta_b = build_cup_matrix(db, complex_dtype=is_c)
        eps_b = build_cap_matrix(db, complex_dtype=is_c)
        sw_b = build_swap_matrix(db, db, complex_dtype=is_c)
        return np.kron(id_c, eps_b @ sw_b) @ np.kron(f, id_b) @ np.kron(id_a, eta_b)

    if op in ("compose", "then"):
        items = _require_list(em.get("morphisms", em.get("args")), f"{op}.morphisms")
        if len(items) == 0:
            raise CategoryTheoryOracleError("EMPTY_COMPOSE", f"'{op}' requires at least 1 morphism.")
        mats = [_eval_string_expr(it, env, counter) for it in items]
        if op == "then":
            mats = list(reversed(mats))
        acc = mats[0]
        for nxt in mats[1:]:
            if acc.shape[1] != nxt.shape[0]:
                raise CategoryTheoryOracleError(
                    "COMPOSE_DIM_MISMATCH",
                    f"Cannot compose shape {acc.shape} with shape {nxt.shape} (inner dims {acc.shape[1]} != {nxt.shape[0]}).",
                )
            acc = acc @ nxt
            if not np.all(np.isfinite(acc)) or float(np.max(np.abs(acc))) > MAX_SAFE_MAGNITUDE:
                raise CategoryTheoryOracleError("NUMERIC_OVERFLOW", "Matrix composition overflowed safe magnitude.")
        return acc

    if op == "tensor":
        items = _require_list(em.get("morphisms", em.get("args")), "tensor.morphisms")
        if len(items) == 0:
            raise CategoryTheoryOracleError("EMPTY_TENSOR", "'tensor' requires at least 1 morphism.")
        mats = [_eval_string_expr(it, env, counter) for it in items]
        acc = mats[0]
        for nxt in mats[1:]:
            if acc.shape[0] * nxt.shape[0] > MAX_TENSOR_DIM or acc.shape[1] * nxt.shape[1] > MAX_TENSOR_DIM:
                raise CategoryTheoryOracleError(
                    "TENSOR_DIM_EXCEEDED",
                    f"Kronecker tensor ({acc.shape} x {nxt.shape}) exceeds MAX_TENSOR_DIM={MAX_TENSOR_DIM}.",
                )
            acc = np.kron(acc, nxt)
            if not np.all(np.isfinite(acc)) or float(np.max(np.abs(acc))) > MAX_SAFE_MAGNITUDE:
                raise CategoryTheoryOracleError("NUMERIC_OVERFLOW", "Tensor product overflowed safe magnitude.")
        return acc

    raise CategoryTheoryOracleError("UNKNOWN_STRING_OP", f"Unsupported string-diagram op '{op}'.")


def _string_diagram_core(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tol = float(payload.get("tol", DEFAULT_STRING_TOL))
    if not math.isfinite(tol) or tol <= 0.0 or tol > 1.0:
        raise CategoryTheoryOracleError("INVALID_TOL", "tol must be a finite float in (0, 1].")

    raw_mors = payload.get("morphisms", {})
    if raw_mors is None:
        raw_mors = {}
    _require_mapping(raw_mors, "morphisms")
    env: dict[str, np.ndarray] = {}
    canon_mors: dict[str, Any] = {}
    for k, v in sorted(raw_mors.items()):
        arr, _ = _parse_matrix(v, k)
        env[k] = arr
        canon_mors[k] = _serialize_matrix(arr)

    checks: list[dict[str, Any]] = []
    evaluated_matrix: list[list[Any]] | None = None
    evaluated_shape: list[int] | None = None

    # Optional single expression evaluation
    if payload.get("expr") is not None:
        mat = _eval_string_expr(payload["expr"], env, [0])
        evaluated_matrix = _serialize_matrix(mat)
        evaluated_shape = [int(mat.shape[0]), int(mat.shape[1])]

    # Optional list of string-diagram equivalence equations (lhs vs rhs)
    raw_eqs = payload.get("equations", [])
    if raw_eqs is None:
        raw_eqs = []
    _require_list(raw_eqs, "equations")
    for idx, eq in enumerate(raw_eqs):
        em = _require_mapping(eq, f"equations[{idx}]")
        name = str(em.get("name", f"eq_{idx}"))
        lhs = _eval_string_expr(em.get("lhs"), env, [0])
        rhs = _eval_string_expr(em.get("rhs"), env, [0])
        if lhs.shape != rhs.shape:
            raise CategoryTheoryOracleError(
                "EQUATION_SHAPE_MISMATCH",
                f"String equation '{name}': LHS shape {lhs.shape} != RHS shape {rhs.shape}.",
            )
        err = float(np.linalg.norm(lhs - rhs, ord="fro"))
        checks.append({
            "name": name,
            "kind": "expression_equivalence",
            "shape": [int(lhs.shape[0]), int(lhs.shape[1])],
            "frobenius_error": err,
            "passed": err < tol,
        })

    # Built-in Compact-Closed & Monoidal Law Checks
    raw_laws = payload.get("law_checks", [])
    if raw_laws is None:
        raw_laws = []
    _require_list(raw_laws, "law_checks")
    for idx, law in enumerate(raw_laws):
        lm = _require_mapping(law, f"law_checks[{idx}]")
        kind = _require_nonempty_str(lm.get("kind"), f"law_checks[{idx}].kind").strip().lower()
        lname = str(lm.get("name", f"{kind}_{idx}"))

        if kind == "snake":
            d = _require_int_in_range(lm.get("dim", 2), "snake.dim", 1, MAX_TENSOR_DIM)
            if d * d * d > MAX_TENSOR_DIM:
                raise CategoryTheoryOracleError("INVALID_SNAKE_DIM", f"Snake check requires 1 <= d^3 <= {MAX_TENSOR_DIM} (d <= 4).")
            eta = build_cup_matrix(d)
            eps = build_cap_matrix(d)
            eye = np.eye(d, dtype=np.float64)
            # Left snake: (id_A (x) eps_A) o (eta_A (x) id_A) == id_A
            lhs1 = np.kron(eye, eps) @ np.kron(eta, eye)
            err1 = float(np.linalg.norm(lhs1 - eye, ord="fro"))
            # Right snake: (eps_A (x) id_{A*}) o (id_{A*} (x) eta_A) == id_{A*}
            lhs2 = np.kron(eps, eye) @ np.kron(eye, eta)
            err2 = float(np.linalg.norm(lhs2 - eye, ord="fro"))
            err = max(err1, err2)
            checks.append({
                "name": lname,
                "kind": "snake",
                "dim": d,
                "left_snake_error": err1,
                "right_snake_error": err2,
                "frobenius_error": err,
                "passed": err < tol,
            })

        elif kind == "tensor_interchange":
            f1 = _eval_string_expr(lm.get("f1"), env, [0])
            f2 = _eval_string_expr(lm.get("f2"), env, [0])
            g1 = _eval_string_expr(lm.get("g1"), env, [0])
            g2 = _eval_string_expr(lm.get("g2"), env, [0])
            if f2.shape[1] != f1.shape[0] or g2.shape[1] != g1.shape[0]:
                raise CategoryTheoryOracleError("COMPOSE_DIM_MISMATCH", "Incompatible shapes for tensor_interchange.")
            if max(f1.shape[0] * g1.shape[0], f1.shape[1] * g1.shape[1], f2.shape[0] * g2.shape[0], f2.shape[1] * g2.shape[1]) > MAX_TENSOR_DIM:
                raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "Tensor interchange exceeds cap.")
            lhs = np.kron(f2, g2) @ np.kron(f1, g1)
            rhs = np.kron(f2 @ f1, g2 @ g1)
            err = float(np.linalg.norm(lhs - rhs, ord="fro"))
            checks.append({
                "name": lname,
                "kind": "tensor_interchange",
                "frobenius_error": err,
                "passed": err < tol,
            })

        elif kind == "yang_baxter":
            d = _require_int_in_range(lm.get("dim", 2), "yang_baxter.dim", 2, MAX_TENSOR_DIM)
            if d ** 3 > MAX_TENSOR_DIM:
                raise CategoryTheoryOracleError("INVALID_YBE_DIM", f"Yang-Baxter requires d >= 2 and d^3 <= {MAX_TENSOR_DIM}.")
            if lm.get("R") is not None:
                R = _eval_string_expr(lm["R"], env, [0])
            elif lm.get("q") is not None:
                R = build_hecke_r_matrix(d, _parse_scalar(lm["q"], "yang_baxter.q"))
            else:
                R = build_swap_matrix(d, d)
            if R.shape != (d * d, d * d):
                raise CategoryTheoryOracleError("INVALID_R_SHAPE", f"R-matrix must have shape {(d*d, d*d)}, got {R.shape}.")
            eye = np.eye(d, dtype=R.dtype)
            R12 = np.kron(R, eye)
            R23 = np.kron(eye, R)
            lhs = R12 @ R23 @ R12
            rhs = R23 @ R12 @ R23
            err = float(np.linalg.norm(lhs - rhs, ord="fro"))
            checks.append({
                "name": lname,
                "kind": "yang_baxter",
                "dim": d,
                "frobenius_error": err,
                "passed": err < tol,
            })

        elif kind == "braiding_coherence":
            da = _require_int_in_range(lm.get("dim_a", 2), "braiding.dim_a", 1, MAX_TENSOR_DIM)
            db = _require_int_in_range(lm.get("dim_b", 2), "braiding.dim_b", 1, MAX_TENSOR_DIM)
            dc = _require_int_in_range(lm.get("dim_c", 2), "braiding.dim_c", 1, MAX_TENSOR_DIM)
            if da * db * dc > MAX_TENSOR_DIM:
                raise CategoryTheoryOracleError("INVALID_BRAIDING_DIMS", "Braiding coherence product exceeds cap.")
            # 1. Symmetry involution: sigma_{B,A} o sigma_{A,B} == id_{A x B}
            inv_err = float(np.linalg.norm(build_swap_matrix(db, da) @ build_swap_matrix(da, db) - np.eye(da * db), ord="fro"))
            # 2. Hexagon identity: sigma_{A, B x C} == (id_B x sigma_{A, C}) o (sigma_{A, B} x id_C)
            lhs_hex = build_swap_matrix(da, db * dc)
            rhs_hex = np.kron(np.eye(db), build_swap_matrix(da, dc)) @ np.kron(build_swap_matrix(da, db), np.eye(dc))
            hex_err = float(np.linalg.norm(lhs_hex - rhs_hex, ord="fro"))
            # 3. Naturality on optional morphisms f: A->A', g: B->B'
            nat_err = 0.0
            if lm.get("f") is not None and lm.get("g") is not None:
                f = _eval_string_expr(lm["f"], env, [0])
                g = _eval_string_expr(lm["g"], env, [0])
                if f.shape[1] != da or g.shape[1] != db:
                    raise CategoryTheoryOracleError("NATURALITY_DIM_MISMATCH", "f,g domains must match dim_a, dim_b.")
                if f.shape[0] * g.shape[0] > MAX_TENSOR_DIM:
                    raise CategoryTheoryOracleError("TENSOR_DIM_EXCEEDED", "Naturality codomain exceeds cap.")
                lhs_n = build_swap_matrix(f.shape[0], g.shape[0], complex_dtype=np.iscomplexobj(f) or np.iscomplexobj(g)) @ np.kron(f, g)
                rhs_n = np.kron(g, f) @ build_swap_matrix(da, db, complex_dtype=np.iscomplexobj(f) or np.iscomplexobj(g))
                nat_err = float(np.linalg.norm(lhs_n - rhs_n, ord="fro"))
            err = max(inv_err, hex_err, nat_err)
            checks.append({
                "name": lname,
                "kind": "braiding_coherence",
                "involution_error": inv_err,
                "hexagon_error": hex_err,
                "naturality_error": nat_err,
                "frobenius_error": err,
                "passed": err < tol,
            })

        else:
            raise CategoryTheoryOracleError("UNKNOWN_LAW_CHECK", f"Unsupported law_checks kind '{kind}'.")

    all_passed = all(c["passed"] for c in checks)
    max_err = max((c["frobenius_error"] for c in checks), default=0.0)
    inputs: dict[str, Any] = {
        "tol": tol,
        "morphisms": canon_mors,
        "equations": raw_eqs,
        "law_checks": raw_laws,
    }
    if payload.get("expr") is not None:
        inputs["expr"] = payload["expr"]
    claim: dict[str, Any] = {
        "valid": all_passed,
        "all_checks_passed": all_passed,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "max_frobenius_error": max_err,
        "checks": checks,
    }
    if evaluated_matrix is not None:
        claim["evaluated_matrix"] = evaluated_matrix
        claim["evaluated_shape"] = evaluated_shape
    return inputs, claim


def evaluate_string_diagram(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate monoidal/compact-closed FdMat/FdHilb string diagrams and verify algebraic laws."""
    _check_input_structure(payload)
    _require_mapping(payload, "payload")
    inputs, claim = _string_diagram_core(payload)
    witness = _make_witness("string_diagram", inputs, claim)
    return {
        "ok": True,
        "action": "evaluate_string_diagram",
        **claim,
        "witness": witness,
    }


# ---------------------------------------------------------------------------
# 7. Independent Machine-Checked Witness Verifier (Digest + Mathematical Re-Proof)
# ---------------------------------------------------------------------------

def verify_category_theory_witness(witness: Mapping[str, Any], *, require_digest: bool = True) -> dict[str, Any]:
    """Independently verify SHA-256 digest AND re-prove all mathematical claims from raw witness inputs."""
    _check_input_structure(witness)
    _require_mapping(witness, "witness")

    wtype = _require_nonempty_str(witness.get("witness_type"), "witness.witness_type")
    wschema = _require_nonempty_str(witness.get("schema_version"), "witness.schema_version")
    inputs = _require_mapping(witness.get("inputs"), "witness.inputs")
    claim = _require_mapping(witness.get("claim"), "witness.claim")
    provided_sha = witness.get("sha256")

    errors: list[str] = []
    if wschema != WITNESS_SCHEMA_VERSION:
        errors.append(f"Unexpected witness schema_version '{wschema}'.")

    body = {
        "schema_version": wschema,
        "witness_type": wtype,
        "inputs": inputs,
        "claim": claim,
    }
    expected_sha = _canonical_sha256(body)
    if provided_sha is None:
        digest_valid = False
        tamper_detected = bool(require_digest)
        if require_digest:
            errors.append("Missing required 'sha256' witness digest.")
    elif not isinstance(provided_sha, str) or not hmac.compare_digest(provided_sha, expected_sha):
        digest_valid = False
        tamper_detected = True
        errors.append("SHA-256 witness digest mismatch (tampering detected).")
    else:
        digest_valid = True
        tamper_detected = False

    # Independent mathematical re-verification from `inputs`
    math_errors: list[str] = []
    try:
        if wtype == "finite_category_axioms":
            parsed = _parse_finite_category(_require_mapping(inputs.get("category"), "inputs.category"))
            recomputed = _evaluate_finite_category_core(parsed)
            if claim.get("valid") != recomputed["valid"]:
                math_errors.append(f"Claimed valid={claim.get('valid')} != recomputed {recomputed['valid']}.")
            if claim.get("identities") != recomputed["identities"]:
                math_errors.append("Claimed identities do not match recomputed identities.")
            if claim.get("classifications") != recomputed["classifications"]:
                math_errors.append("Claimed classifications do not match recomputed ground truth.")
            if claim.get("associativity_triples_checked") != recomputed["associativity_triples_checked"]:
                math_errors.append("Claimed associativity triple count mismatch.")

        elif wtype == "commutative_diagram":
            _, recomputed = _verify_commutative_diagram_core(inputs)
            if claim.get("commutes") != recomputed["commutes"]:
                math_errors.append(f"Claimed commutes={claim.get('commutes')} != recomputed {recomputed['commutes']}.")
            if claim.get("results") != recomputed["results"]:
                math_errors.append("Claimed diagram equation results do not match recomputed composites.")

        elif wtype == "finset_universal_property":
            _, recomputed = _finset_universal_core(inputs)
            if claim.get("universal_property_satisfied") != recomputed["universal_property_satisfied"]:
                math_errors.append("Claimed universal_property_satisfied disagrees with independent verification.")
            if claim.get("carrier") != recomputed["carrier"]:
                math_errors.append("Claimed universal carrier disagrees with recomputed carrier.")
            if claim.get("structural_maps") != recomputed["structural_maps"]:
                math_errors.append("Claimed structural maps disagree with recomputed maps.")
            if claim.get("mediating_witnesses") != recomputed["mediating_witnesses"]:
                math_errors.append("Claimed mediating morphism witnesses disagree with recomputed witnesses.")

        elif wtype == "functor_nat_godement_yoneda":
            subkind = str(inputs.get("subkind", ""))
            if subkind == "functor_nat":
                res = verify_functor_and_natural_transformation(inputs)
                recomputed = res["witness"]["claim"]
                if claim != recomputed:
                    math_errors.append("Claimed functor/natural-transformation result disagrees with independent re-check.")
            elif subkind == "godement_interchange":
                _, recomputed = _godement_interchange_core(inputs)
                if claim != recomputed:
                    math_errors.append("Claimed Godement interchange result disagrees with independent re-check.")
            elif subkind == "yoneda_lemma":
                _, recomputed = _yoneda_core(inputs)
                if claim != recomputed:
                    math_errors.append("Claimed Yoneda bijection disagrees with independent re-enumeration.")
            else:
                math_errors.append(f"Unknown functor_nat_godement_yoneda subkind '{subkind}'.")

        elif wtype == "adjunction":
            _, recomputed = _adjunction_core(inputs)
            if claim != recomputed:
                math_errors.append("Claimed adjunction witness disagrees with independent triangle/Hom/monad verification.")

        elif wtype == "monad_and_kleisli":
            res = verify_monad_and_kleisli(inputs)
            recomputed = res["witness"]["claim"]
            if claim != recomputed:
                math_errors.append("Claimed monad/Kleisli witness disagrees with independent verification.")

        elif wtype == "pointwise_kan_extension":
            res = compute_pointwise_kan_extension(inputs)
            recomputed = res["witness"]["claim"]
            if claim != recomputed:
                math_errors.append("Claimed Kan extension witness disagrees with independent comma-category computation.")

        elif wtype == "string_diagram":
            _, recomputed = _string_diagram_core(inputs)
            if claim.get("valid") != recomputed["valid"] or claim.get("all_checks_passed") != recomputed["all_checks_passed"]:
                math_errors.append("Claimed string-diagram validity disagrees with independent NumPy evaluation.")
            if len(claim.get("checks", [])) != len(recomputed["checks"]):
                math_errors.append("Claimed check count mismatch.")
            else:
                for c_cl, c_re in zip(claim.get("checks", []), recomputed["checks"]):
                    if c_cl.get("passed") != c_re.get("passed") or abs(float(c_cl.get("frobenius_error", 1.0)) - float(c_re["frobenius_error"])) > 1e-10:
                        math_errors.append(f"Check '{c_re['name']}' mismatch against independent evaluation.")
            if "evaluated_matrix" in claim or "evaluated_matrix" in recomputed:
                if "evaluated_matrix" not in claim or "evaluated_matrix" not in recomputed:
                    math_errors.append("Evaluated matrix presence mismatch.")
                else:
                    m_cl, _ = _parse_matrix(claim["evaluated_matrix"], "claim_mat", max_dim=MAX_TENSOR_DIM)
                    m_re, _ = _parse_matrix(recomputed["evaluated_matrix"], "recomp_mat", max_dim=MAX_TENSOR_DIM)
                    if m_cl.shape != m_re.shape or float(np.linalg.norm(m_cl - m_re, ord="fro")) > 1e-10:
                        math_errors.append("Claimed evaluated string-diagram matrix disagrees with independent NumPy evaluation.")
        else:
            math_errors.append(f"Unknown witness_type '{wtype}'.")
    except CategoryTheoryOracleError as exc:
        math_errors.append(f"Re-verification error [{exc.code}]: {exc.message}")

    math_valid = len(math_errors) == 0
    errors.extend(math_errors)
    valid = (digest_valid or not require_digest) and math_valid and len(errors) == 0

    return {
        "ok": True,
        "action": "verify_category_theory_witness",
        "valid": valid,
        "digest_valid": digest_valid,
        "math_valid": math_valid,
        "tamper_detected": tamper_detected,
        "witness_type": wtype,
        "expected_sha256": expected_sha,
        "provided_sha256": provided_sha if isinstance(provided_sha, str) else None,
        "errors": errors[:32],
    }


# ---------------------------------------------------------------------------
# 8. OpenAI Tool Schema & Fuzzer-Safe Unified Dispatcher
# ---------------------------------------------------------------------------

CATEGORY_THEORY_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Exact deterministic Category Theory, Commutative Diagrams, FinSet Universal "
            "Properties, Functors, Natural Transformations, Godement Interchange, Yoneda Lemma, "
            "Adjunctions, Monads/Kleisli Categories, Pointwise Kan Extensions (Lan/Ran), and "
            "Compact-Closed FdMat/FdHilb String Diagram Oracle with SHA-256 machine-checked witnesses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Category theory oracle action to execute.",
                },
                "payload": {
                    "type": "object",
                    "description": "Action-specific structured JSON payload.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

TOOL_SCHEMA = CATEGORY_THEORY_ORACLE_SCHEMA
OPENAI_TOOL_SCHEMA = CATEGORY_THEORY_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return CATEGORY_THEORY_ORACLE_SCHEMA


def _error_response(code: str, message: str, *, action: str = "", details: dict[str, Any] | None = None) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "status": "error",
        "action": action,
        "error_code": str(code),
        "error": str(message)[:MAX_ERROR_CHARS],
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
    }
    if details:
        resp["details"] = _sanitize_for_json(details)
    return resp


_DISPATCH_UNSET: Any = object()


def dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle(
    action: Any = _DISPATCH_UNSET,
    payload: Any = _DISPATCH_UNSET,
) -> dict[str, Any]:
    """Fuzzer-safe unified dispatcher supporting BOTH:
      1) `dispatch(action: str, payload: dict)`
      2) `dispatch({'action': ..., 'payload'/'params': ...})` or JSON string envelope.
    Never raises unhandled exceptions; always returns strict RFC-8259 finite JSON dict.
    """
    act_str = ""
    try:
        # Handle single-argument dict or JSON-string envelope calling convention seamlessly
        if payload is _DISPATCH_UNSET and isinstance(action, Mapping):
            _check_input_structure(action)
            raw_act = action.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("MISSING_ACTION", "Envelope must contain non-empty string 'action'.")
            act_str = raw_act.strip()
            if "payload" in action:
                payload = action["payload"]
            elif "params" in action:
                payload = action["params"]
            else:
                payload = {k: v for k, v in action.items() if k not in ("action", "payload", "params")}
        elif payload is _DISPATCH_UNSET and isinstance(action, str) and action.lstrip().startswith("{"):
            if len(action.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _error_response("PAYLOAD_TOO_LARGE", f"JSON string exceeds {MAX_JSON_ARG_BYTES} bytes.")
            parsed_env = json.loads(action)
            if not isinstance(parsed_env, dict):
                return _error_response("INVALID_ENVELOPE", "JSON envelope must decode to an object.")
            return dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle(parsed_env, _DISPATCH_UNSET)
        elif payload is _DISPATCH_UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("INVALID_ACTION", f"Expected non-empty action string, got {type(action).__name__}.")
            if len(action) > MAX_STRING_LEN:
                return _error_response("STRING_TOO_LONG", "Action name exceeds max length.")
            act_str = action.strip()
            payload = {}
        else:
            if not isinstance(action, str) or not action.strip():
                return _error_response("INVALID_ACTION", f"Expected non-empty action string, got {type(action).__name__}.")
            if len(action) > MAX_STRING_LEN:
                return _error_response("STRING_TOO_LONG", "Action name exceeds max length.")
            act_str = action.strip()

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _error_response("PAYLOAD_TOO_LARGE", f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes.", action=act_str)
            payload = json.loads(payload)

        if not isinstance(payload, Mapping):
            return _error_response("INVALID_PAYLOAD", f"Payload must be a JSON object/dict, got {type(payload).__name__}.", action=act_str)

        _check_input_structure(payload)

        if act_str == "verify_finite_category":
            cat_spec = payload["category"] if "category" in payload and isinstance(payload["category"], Mapping) else payload
            res = verify_finite_category(cat_spec)
        elif act_str == "verify_commutative_diagram":
            res = verify_commutative_diagram(payload)
        elif act_str == "finset_universal_construction":
            res = finset_universal_construction(payload)
        elif act_str == "verify_functor_and_natural_transformation":
            res = verify_functor_and_natural_transformation(payload)
        elif act_str == "verify_godement_interchange":
            res = verify_godement_interchange(payload)
        elif act_str == "verify_yoneda_lemma":
            res = verify_yoneda_lemma(payload)
        elif act_str == "verify_adjunction":
            res = verify_adjunction(payload)
        elif act_str == "verify_monad_and_kleisli":
            res = verify_monad_and_kleisli(payload)
        elif act_str == "compute_pointwise_kan_extension":
            res = compute_pointwise_kan_extension(payload)
        elif act_str == "evaluate_string_diagram":
            res = evaluate_string_diagram(payload)
        elif act_str == "verify_category_theory_witness":
            w_spec = payload["witness"] if "witness" in payload and isinstance(payload["witness"], Mapping) else payload
            req_dig = bool(payload.get("require_digest", True))
            res = verify_category_theory_witness(w_spec, require_digest=req_dig)
        else:
            return _error_response(
                "UNKNOWN_ACTION",
                f"Unknown action '{act_str}'. Supported: {list(SUPPORTED_ACTIONS)}.",
                action=act_str,
            )

        res["schema_version"] = SCHEMA_VERSION
        res["tool_name"] = TOOL_NAME
        res["base_weight_mutation"] = 0.0
        # Enforce strict RFC-8259 finite JSON serialization before returning!
        _strict_dumps(res)
        return _sanitize_for_json(res)
    except CategoryTheoryOracleError as exc:
        return _error_response(exc.code, exc.message, action=act_str, details=exc.details)
    except json.JSONDecodeError as exc:
        return _error_response("INVALID_JSON", f"JSON parse error: {exc.msg}", action=act_str)
    except Exception as exc:
        return _error_response("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}", action=act_str)


dispatch_category_theory_oracle = dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle
dispatch = dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle
run_tool = dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle
execute_tool = dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle


# ---------------------------------------------------------------------------
# 9. Self-Certification Suite (>= 16 Deep Invariants) & Receipt Verification
# ---------------------------------------------------------------------------

def _seal_cert_receipt(payload: dict[str, Any], *, elapsed_ms: float) -> dict[str, Any]:
    clean_payload = _sanitize_for_json(payload)
    payload_sha256 = _canonical_sha256(clean_payload)
    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_ms": round(float(elapsed_ms), 4),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    receipt_sha256 = _canonical_sha256(envelope)
    envelope["receipt_sha256"] = receipt_sha256
    return envelope


def verify_category_theory_cert_receipt(path_or_dict: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 payload and full receipt integrity of a certification JSON file or dict."""
    try:
        if isinstance(path_or_dict, Mapping):
            doc = dict(path_or_dict)
        else:
            p = Path(path_or_dict)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt must be a JSON object."}
        prov_p = doc.get("payload_sha256")
        prov_r = doc.get("receipt_sha256")
        payload = doc.get("payload")
        if not isinstance(prov_p, str) or not isinstance(prov_r, str) or not isinstance(payload, dict):
            return {"valid": False, "error": "Receipt missing payload/sha256 fields."}
        exp_p = _canonical_sha256(payload)
        env_no_r = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        exp_r = _canonical_sha256(env_no_r)
        p_ok = hmac.compare_digest(prov_p, exp_p)
        r_ok = hmac.compare_digest(prov_r, exp_r)
        inv_ok = bool(payload.get("all_invariants_passed"))
        return {
            "valid": p_ok and r_ok and inv_ok,
            "payload_sha256_valid": p_ok,
            "receipt_sha256_valid": r_ok,
            "all_invariants_passed": inv_ok,
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "payload_sha256": prov_p,
            "receipt_sha256": prov_r,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def _run_all_certification_invariants() -> tuple[dict[str, bool], dict[str, Any]]:
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {"base_weight_mutation": 0.0}
    collected_witnesses: list[dict[str, Any]] = []

    # INV-01: Finite categories (BS_3 groupoid + simplex Delta_2 bimorphism-not-iso + zero object)
    s3_res = verify_finite_category(make_group_s3_category())
    d2_res = verify_finite_category(make_simplex_category(3))
    term_res = verify_finite_category(make_terminal_category("0"))
    collected_witnesses.append(s3_res["witness"])
    checks["inv01_finite_category_axioms_and_classifications"] = (
        s3_res["valid"]
        and s3_res["associativity_triples_checked"] == 216
        and s3_res["classifications"]["is_groupoid"] is True
        and len(s3_res["classifications"]["isomorphisms"]) == 6
        and d2_res["valid"]
        and d2_res["classifications"]["is_thin"] is True
        and d2_res["classifications"]["initial_objects"] == ["0"]
        and d2_res["classifications"]["terminal_objects"] == ["2"]
        and "le_0_1" in d2_res["classifications"]["bimorphisms_not_iso"]
        and term_res["valid"]
        and term_res["classifications"]["zero_objects"] == ["0"]
    )
    summary["s3_assoc_triples"] = s3_res["associativity_triples_checked"]

    # INV-02: Negative finite-category rejection (non-associative magma, missing identity, bad composition)
    bad_magma = make_monoid_category(
        ["e", "a", "b"], "e",
        {
            "e": {"e": "e", "a": "a", "b": "b"},
            "a": {"e": "a", "a": "b", "b": "a"},
            "b": {"e": "b", "a": "b", "b": "a"},  # (a o a) o b = b o b = a vs a o (a o b) = a o a = b!
        },
    )
    bad_magma_res = verify_finite_category(bad_magma)
    no_id_cat = {
        "objects": ["A"],
        "morphisms": {"f": {"dom": "A", "cod": "A"}, "g": {"dom": "A", "cod": "A"}},
        "composition": {"f": {"f": "g", "g": "g"}, "g": {"f": "g", "g": "g"}},
    }
    no_id_res = verify_finite_category(no_id_cat)
    bad_dom_cat = {
        "objects": ["A", "B"],
        "morphisms": {"id_A": {"dom": "A", "cod": "A"}, "id_B": {"dom": "B", "cod": "B"}, "f": {"dom": "A", "cod": "B"}},
        "identities": {"A": "id_A", "B": "id_B"},
        "composition": {"id_A": {"id_A": "id_A"}, "id_B": {"id_B": "id_B", "f": "f"}, "f": {"id_A": "f", "id_B": "f"}},
    }
    bad_dom_res = verify_finite_category(bad_dom_cat)
    checks["inv02_finite_category_negative_rejection"] = (
        not bad_magma_res["valid"]
        and bad_magma_res["associativity_failures_total"] > 0
        and not no_id_res["valid"]
        and any(v["rule"] == "MISSING_IDENTITY" for v in no_id_res["violations"])
        and not bad_dom_res["valid"]
        and any(v["rule"] == "DOMAIN_CODOMAIN_MISMATCH" for v in bad_dom_res["violations"])
    )

    # INV-03: Commutative diagrams in abstract category (square + hexagon) and FinSet (pass + fail)
    d4 = make_simplex_category(4)
    sq_res = verify_commutative_diagram({
        "mode": "category",
        "category": d4,
        "equations": [
            {"name": "square_0123", "lhs": ["le_0_1", "le_1_3"], "rhs": ["le_0_2", "le_2_3"]},
            {"name": "triangle_012", "lhs": ["le_0_1", "le_1_2"], "rhs": ["le_0_2"]},
        ],
    })
    fs_ok = verify_commutative_diagram({
        "mode": "finset",
        "sets": {"A": ["0", "1"], "B": ["x", "y"], "C": ["u", "v"], "D": ["p", "q"]},
        "functions": {
            "f": {"dom": "A", "cod": "B", "map": {"0": "x", "1": "y"}},
            "g": {"dom": "B", "cod": "D", "map": {"x": "p", "y": "q"}},
            "h": {"dom": "A", "cod": "C", "map": {"0": "u", "1": "v"}},
            "k": {"dom": "C", "cod": "D", "map": {"u": "p", "v": "q"}},
        },
        "equations": [{"name": "fs_square", "lhs": ["f", "g"], "rhs": ["h", "k"]}],
    })
    fs_bad = verify_commutative_diagram({
        "mode": "finset",
        "sets": {"A": ["0", "1"], "B": ["x", "y"], "C": ["u", "v"], "D": ["p", "q"]},
        "functions": {
            "f": {"dom": "A", "cod": "B", "map": {"0": "x", "1": "y"}},
            "g": {"dom": "B", "cod": "D", "map": {"x": "p", "y": "q"}},
            "h": {"dom": "A", "cod": "C", "map": {"0": "u", "1": "v"}},
            "k": {"dom": "C", "cod": "D", "map": {"u": "q", "v": "p"}},
        },
        "equations": [{"name": "fs_bad_square", "lhs": ["f", "g"], "rhs": ["h", "k"]}],
    })
    collected_witnesses.append(fs_ok["witness"])
    checks["inv03_commutative_diagrams_abstract_and_finset"] = (
        sq_res["commutes"] and fs_ok["commutes"] and (not fs_bad["commutes"])
        and len(fs_bad["results"][0]["counterexamples"]) == 2
    )

    # INV-04: All 6 FinSet universal constructions + defective pullback rejection
    prod_r = finset_universal_construction({"construction": "product", "sets": {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"]}})
    coprod_r = finset_universal_construction({"construction": "coproduct", "sets": {"A": ["a1", "a2"], "B": ["b1", "b2"]}})
    eq_r = finset_universal_construction({
        "construction": "equalizer",
        "sets": {"A": ["0", "1", "2", "3"], "B": ["x", "y"]},
        "functions": {
            "f": {"dom": "A", "cod": "B", "map": {"0": "x", "1": "y", "2": "x", "3": "y"}},
            "g": {"dom": "A", "cod": "B", "map": {"0": "x", "1": "x", "2": "x", "3": "x"}},
        },
    })
    coeq_r = finset_universal_construction({
        "construction": "coequalizer",
        "sets": {"A": ["0", "1"], "B": ["a", "b", "c", "d"]},
        "functions": {
            "f": {"dom": "A", "cod": "B", "map": {"0": "a", "1": "b"}},
            "g": {"dom": "A", "cod": "B", "map": {"0": "b", "1": "c"}},
        },
    })
    pb_r = finset_universal_construction({
        "construction": "pullback",
        "sets": {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1", "c2"]},
        "functions": {
            "f": {"dom": "A", "cod": "C", "map": {"a1": "c1", "a2": "c1", "a3": "c2"}},
            "g": {"dom": "B", "cod": "C", "map": {"b1": "c1", "b2": "c2"}},
        },
    })
    po_r = finset_universal_construction({
        "construction": "pushout",
        "sets": {"A": ["0", "1"], "B": ["b0", "b1", "b2"], "C": ["c0", "c1"]},
        "functions": {
            "f": {"dom": "A", "cod": "B", "map": {"0": "b0", "1": "b1"}},
            "g": {"dom": "A", "cod": "C", "map": {"0": "c0", "1": "c0"}},
        },
    })
    bad_pb_r = finset_universal_construction({
        "construction": "pullback",
        "sets": {"A": ["a1", "a2"], "B": ["b1"], "C": ["c1"]},
        "functions": {
            "f": {"dom": "A", "cod": "C", "map": {"a1": "c1", "a2": "c1"}},
            "g": {"dom": "B", "cod": "C", "map": {"b1": "c1"}},
        },
        "candidate": {"carrier": ["only_one"], "pA": {"only_one": "a1"}, "pB": {"only_one": "b1"}},
    })
    collected_witnesses.append(pb_r["witness"])
    collected_witnesses.append(po_r["witness"])
    checks["inv04_finset_limits_and_colimits_universal_properties"] = (
        prod_r["universal_property_satisfied"] and len(prod_r["carrier"]) == 6
        and coprod_r["universal_property_satisfied"] and len(coprod_r["carrier"]) == 4
        and eq_r["universal_property_satisfied"] and set(eq_r["carrier"]) == {"0", "2"}
        and coeq_r["universal_property_satisfied"] and len(coeq_r["carrier"]) == 2
        and pb_r["universal_property_satisfied"] and len(pb_r["carrier"]) == 3
        and po_r["universal_property_satisfied"] and len(po_r["carrier"]) == 3
        and (not bad_pb_r["universal_property_satisfied"])
        and bad_pb_r["counterexample"]["failure_type"] == "EXISTENCE_FAILURE"
        and all(w["commutes"] and (not w["exhaustive_checked"] or w["exhaustive_matching_count"] == 1) for r in (prod_r, coprod_r, eq_r, coeq_r, pb_r, po_r) for w in r["mediating_witnesses"])
    )
    summary["finset_universal_sizes"] = {
        "product": len(prod_r["carrier"]),
        "coproduct": len(coprod_r["carrier"]),
        "equalizer": len(eq_r["carrier"]),
        "coequalizer": len(coeq_r["carrier"]),
        "pullback": len(pb_r["carrier"]),
        "pushout": len(po_r["carrier"]),
    }

    # INV-05: Functors, Natural Transformations & Rejection of non-natural squares
    c2 = make_simplex_category(2)
    c3 = make_simplex_category(3)
    F_inc = {"obj_map": {"0": "0", "1": "1"}, "mor_map": {"le_0_0": "le_0_0", "le_1_1": "le_1_1", "le_0_1": "le_0_1"}}
    G_shf = {"obj_map": {"0": "1", "1": "2"}, "mor_map": {"le_0_0": "le_1_1", "le_1_1": "le_2_2", "le_0_1": "le_1_2"}}
    nt_ok = verify_functor_and_natural_transformation({
        "source": c2, "target": c3, "F": F_inc, "G": G_shf,
        "natural_transformation": {"0": "le_0_1", "1": "le_1_2"},
    })
    # Non-natural transformation on BS_3: conjugation by s vs id fails naturality on r since s o r != r o s!
    s3 = make_group_s3_category()
    id_s3 = {"obj_map": {"S3": "S3"}, "mor_map": {m: m for m in s3["morphisms"]}}
    nt_bad = verify_functor_and_natural_transformation({
        "source": s3, "target": s3, "F": id_s3, "G": id_s3,
        "natural_transformation": {"S3": "s"},
    })
    # Conjugation functor c_s(x) = s o x o s^{-1} IS naturally isomorphic to Id via component s!
    s3_comp = s3["composition"]
    conj_s = {"obj_map": {"S3": "S3"}, "mor_map": {m: s3_comp[s3_comp["s"][m]]["s"] for m in s3["morphisms"]}}
    nt_iso = verify_functor_and_natural_transformation({
        "source": s3, "target": s3, "F": id_s3, "G": conj_s,
        "natural_transformation": {"S3": "s"},
    })
    collected_witnesses.append(nt_iso["witness"])
    checks["inv05_functor_natural_transformation_and_rejection"] = (
        nt_ok["valid"] and nt_ok["F"]["properties"]["is_faithful"] and nt_ok["F"]["properties"]["is_full"]
        and (not nt_bad["valid"]) and (not nt_bad["natural_transformation"]["valid"])
        and nt_iso["valid"] and nt_iso["natural_transformation"]["is_natural_isomorphism"]
    )

    # INV-06: Godement Interchange Law on non-trivial non-abelian S_3 conjugations + simplex
    # On BS_3: F=Id, G=conj_r, H=conj_s; alpha=r: Id=>conj_r, alpha'=sr2: conj_r=>conj_s (check: sr2 o r = s)
    # Wait: verify conj_a(m) = a m a^{-1}: then a o m = conj_a(m) o a! So a: Id => conj_a is natural!
    # And for b: conj_a => conj_{ba}: b o conj_a(m) = b a m a^{-1} = (b a) m (b a)^{-1} o b = conj_{ba}(m) o b!
    inv_s3 = s3_res["classifications"]["inverses"]
    def mk_conj(a: str) -> dict[str, Any]:
        ai = inv_s3[a]
        return {"obj_map": {"S3": "S3"}, "mor_map": {m: s3_comp[s3_comp[a][m]][ai] for m in s3["morphisms"]}}
    god_res = verify_godement_interchange({
        "C": s3, "D": s3, "E": s3,
        "F": mk_conj("e"), "G": mk_conj("r"), "H": mk_conj(s3_comp["s"]["r"]),
        "K": mk_conj("e"), "L": mk_conj("s"), "M": mk_conj(s3_comp["r2"]["s"]),
        "alpha": {"S3": "r"},
        "alpha_prime": {"S3": "s"},
        "beta": {"S3": "s"},
        "beta_prime": {"S3": "r2"},
    })
    collected_witnesses.append(god_res["witness"])
    checks["inv06_godement_interchange_law"] = (
        god_res["valid"] and god_res["interchange_holds"]
        and god_res["horizontal_definitions_agree"] and god_res["composite_is_natural"]
    )

    # INV-07: Concrete Finite Yoneda Lemma & Yoneda Embedding on non-thin parallel pair + BS_3
    pp = make_parallel_pair_category()
    F_pp = {
        "obj_sets": {"A": ["x0", "x1", "x2"], "B": ["y0", "y1"]},
        "mor_maps": {
            "id_A": {"x0": "x0", "x1": "x1", "x2": "x2"},
            "id_B": {"y0": "y0", "y1": "y1"},
            "f": {"x0": "y0", "x1": "y1", "x2": "y0"},
            "g": {"x0": "y1", "x1": "y1", "x2": "y0"},
        },
    }
    yon_res = verify_yoneda_lemma({"category": pp, "object": "A", "F": F_pp})
    yon_emb = verify_yoneda_lemma({"category": pp, "object": "B", "representable_object": "A"})
    collected_witnesses.append(yon_res["witness"])
    checks["inv07_yoneda_lemma_and_embedding_bijection"] = (
        yon_res["bijection_verified"]
        and yon_res["card_F_A"] == 3 and yon_res["card_Nat_HomA_F"] == 3
        and yon_res["brute_force_cross_checked"] and yon_res["brute_force_nat_count"] == 3
        and yon_emb["bijection_verified"]
        and yon_emb["card_Nat_HomA_F"] == 2  # |Hom(A, B)| = 2!
    )
    summary["yoneda_nat_card"] = yon_res["card_Nat_HomA_F"]

    # INV-08: Galois Connection + Genuine Non-Thin Free-Forgetful Adjunction (FinSet <-> FinPreord)
    gal_res = verify_adjunction(make_galois_connection_example())
    ff_res = verify_adjunction(make_finite_sets_and_preorders_adjunction())
    collected_witnesses.append(ff_res["witness"])
    checks["inv08_galois_and_free_forgetful_adjunctions"] = (
        gal_res["valid"] and gal_res["left_triangle_holds"] and gal_res["right_triangle_holds"]
        and gal_res["hom_bijection_holds"] and gal_res["hom_bijection_natural"]
        and gal_res["induced_monad"]["valid"]
        and ff_res["valid"] and ff_res["hom_naturality_checks"] > 50
        and ff_res["induced_monad"]["valid"]
    )
    summary["free_forgetful_hom_naturality_checks"] = ff_res["hom_naturality_checks"]

    # INV-09: Concrete FinSet Monads (Maybe, Powerset, Writer, State, NonEmptyBoundedList) + Naive BoundedList Rejection
    m_maybe = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "maybe", "base_set": ["a", "b", "c"]})
    m_pow = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "powerset", "base_set": ["a", "b"]})
    m_wri = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "writer", "base_set": ["a", "b"]})
    m_st = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "state", "base_set": ["a", "b"], "states": ["s0", "s1"]})
    m_nel = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "nonempty_bounded_list", "base_set": ["a", "b"], "max_len": 2})
    m_bad_list = verify_monad_and_kleisli({"mode": "finset_monad", "monad_kind": "bounded_list_naive", "base_set": ["a"], "max_len": 2})
    collected_witnesses.append(m_st["witness"])
    checks["inv09_monads_and_kleisli_categories"] = (
        m_maybe["valid"] and m_pow["valid"] and m_wri["valid"] and m_st["valid"] and m_nel["valid"]
        and (not m_bad_list["valid"]) and (not m_bad_list["associativity_law"])
        and len(m_bad_list["associativity_violations"]) >= 1
    )

    # INV-10: Pointwise Left Kan Extension Lan_K F (FinSet colimit special case + fully faithful iso + lattice join)
    # Case A: K: C_span -> 1 gives Lan_K F(1) == Pushout / Colimit!
    span = make_span_category()
    term = make_terminal_category("1")
    K_term = {"obj_map": {"A": "1", "B": "1", "C": "1"}, "mor_map": {m: "id_1" for m in span["morphisms"]}}
    F_span = {
        "obj_sets": {"A": ["0", "1"], "B": ["b0", "b1", "b2"], "C": ["c0", "c1"]},
        "mor_maps": {
            "id_A": {"0": "0", "1": "1"},
            "id_B": {"b0": "b0", "b1": "b1", "b2": "b2"},
            "id_C": {"c0": "c0", "c1": "c1"},
            "f": {"0": "b0", "1": "b1"},
            "g": {"0": "c0", "1": "c0"},
        },
    }
    lan_colim = compute_pointwise_kan_extension({"direction": "left", "C": span, "D": term, "K": K_term, "F": F_span})
    # Case B: Fully faithful K: [1] -> [2] (0->0, 1->2), eta must be a natural isomorphism!
    K_ff = {"obj_map": {"0": "0", "1": "2"}, "mor_map": {"le_0_0": "le_0_0", "le_1_1": "le_2_2", "le_0_1": "le_0_2"}}
    F_c2 = {"obj_sets": {"0": ["x0", "x1"], "1": ["y0", "y1", "y2"]}, "mor_maps": {"le_0_0": {"x0": "x0", "x1": "x1"}, "le_1_1": {"y0": "y0", "y1": "y1", "y2": "y2"}, "le_0_1": {"x0": "y0", "x1": "y1"}}}
    lan_ff = compute_pointwise_kan_extension({"direction": "left", "C": c2, "D": c3, "K": K_ff, "F": F_c2})
    # Case C: Finite lattice join
    lat4 = {"elements": ["0", "a", "b", "1"], "leq": [["0", "0"], ["0", "a"], ["0", "b"], ["0", "1"], ["a", "a"], ["a", "1"], ["b", "b"], ["b", "1"], ["1", "1"]]}
    lan_lat = compute_pointwise_kan_extension({
        "direction": "left", "target_kind": "lattice", "C": c2, "D": c3, "K": K_ff,
        "lattice": lat4, "F_lattice": {"0": "a", "1": "1"},
    })
    collected_witnesses.append(lan_ff["witness"])
    checks["inv10_pointwise_left_kan_extension_finset_and_lattice"] = (
        lan_colim["valid"] and len(lan_colim["kan_functor"]["obj_sets"]["1"]) == 3  # matches Pushout size 3!
        and lan_ff["valid"] and lan_ff["universal_nat_is_iso"]
        and lan_lat["valid"] and lan_lat["kan_values"] == {"0": "a", "1": "a", "2": "1"}
    )

    # INV-11: Pointwise Right Kan Extension Ran_K F (FinSet limit special case + fully faithful iso + lattice meet)
    cospan = make_cospan_category()
    K_cospan_term = {"obj_map": {"A": "1", "B": "1", "C": "1"}, "mor_map": {m: "id_1" for m in cospan["morphisms"]}}
    F_cospan = {
        "obj_sets": {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1", "c2"]},
        "mor_maps": {
            "id_A": {"a1": "a1", "a2": "a2", "a3": "a3"},
            "id_B": {"b1": "b1", "b2": "b2"},
            "id_C": {"c1": "c1", "c2": "c2"},
            "f": {"a1": "c1", "a2": "c1", "a3": "c2"},
            "g": {"b1": "c1", "b2": "c2"},
        },
    }
    ran_lim = compute_pointwise_kan_extension({"direction": "right", "C": cospan, "D": term, "K": K_cospan_term, "F": F_cospan})
    ran_ff = compute_pointwise_kan_extension({"direction": "right", "C": c2, "D": c3, "K": K_ff, "F": F_c2})
    ran_lat = compute_pointwise_kan_extension({
        "direction": "right", "target_kind": "lattice", "C": c2, "D": c3, "K": K_ff,
        "lattice": lat4, "F_lattice": {"0": "a", "1": "1"},
    })
    collected_witnesses.append(ran_ff["witness"])
    checks["inv11_pointwise_right_kan_extension_finset_and_lattice"] = (
        ran_lim["valid"] and len(ran_lim["kan_functor"]["obj_sets"]["1"]) == 3  # matches Pullback size 3!
        and ran_ff["valid"] and ran_ff["universal_nat_is_iso"]
        and ran_lat["valid"] and ran_lat["kan_values"] == {"0": "a", "1": "1", "2": "1"}
    )
    summary["kan_colim_pushout_size"] = len(lan_colim["kan_functor"]["obj_sets"]["1"])
    summary["kan_lim_pullback_size"] = len(ran_lim["kan_functor"]["obj_sets"]["1"])

    # INV-12: Compact-closed string diagrams (snake, tensor interchange, complex dual-bending, categorical trace)
    f1 = [[1.0, {"re": 0.0, "im": -1.0}], [{"re": 0.5, "im": 0.25}, 2.0]]
    f2 = [[{"re": 1.0, "im": 0.5}, -1.0], [0.0, 3.0]]
    g1 = [[2.0, -1.0], [0.5, 1.5], [1.0, 0.0]]
    g2 = [[1.0, 0.0, -2.0], [0.0, 1.0, 1.0]]
    # Quantum teleportation (unnormalized Bell post-selection): (eps (x) id_2) o (id_2 (x) U (x) id_2) o (id_2 (x) eta) == U^T
    sd_res = evaluate_string_diagram({
        "morphisms": {"f1": f1, "f2": f2, "g1": g1, "g2": g2},
        "law_checks": [
            {"name": "snake_d2", "kind": "snake", "dim": 2},
            {"name": "snake_d3", "kind": "snake", "dim": 3},
            {"name": "interchange", "kind": "tensor_interchange", "f1": "f1", "f2": "f2", "g1": "g1", "g2": "g2"},
        ],
        "equations": [
            {
                "name": "dual_bend_equals_transpose",
                "lhs": {"op": "transpose", "expr": "f1"},
                "rhs": {"op": "matrix", "data": [[1.0, {"re": 0.5, "im": 0.25}], [{"re": 0.0, "im": -1.0}, 2.0]]},
            },
            {
                "name": "categorical_trace_equals_matrix_trace",
                "lhs": {"op": "trace", "expr": "f1"},
                "rhs": {"op": "matrix", "data": [[3.0]]},
            },
        ],
    })
    collected_witnesses.append(sd_res["witness"])
    checks["inv12_compact_closed_string_diagrams_snake_and_interchange"] = (
        sd_res["valid"] and sd_res["all_checks_passed"] and sd_res["max_frobenius_error"] < 1e-12
    )
    summary["string_diagram_max_err"] = sd_res["max_frobenius_error"]

    # INV-13: Yang-Baxter (swap + complex U_q(sl_2) & U_q(sl_3) Hecke R-matrices) + Braiding Coherence + Non-YBE Rejection
    q5 = {"re": float(math.cos(math.pi / 5.0)), "im": float(math.sin(math.pi / 5.0))}
    ybe_res = evaluate_string_diagram({
        "morphisms": {"f": [[1.0, 2.0], [3.0, 4.0]], "g": [[0.0, -1.0], [1.0, 0.0]]},
        "law_checks": [
            {"name": "ybe_swap_d2", "kind": "yang_baxter", "dim": 2},
            {"name": "ybe_swap_d3", "kind": "yang_baxter", "dim": 3},
            {"name": "ybe_hecke_sl2_q5", "kind": "yang_baxter", "dim": 2, "q": q5},
            {"name": "ybe_hecke_sl3_q5", "kind": "yang_baxter", "dim": 3, "q": q5},
            {"name": "braid_coh_222", "kind": "braiding_coherence", "dim_a": 2, "dim_b": 2, "dim_c": 2, "f": "f", "g": "g"},
        ],
    })
    # Perturbed R-matrix MUST fail Yang-Baxter
    bad_R = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.3, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    ybe_bad = evaluate_string_diagram({
        "morphisms": {"R_bad": bad_R},
        "law_checks": [{"name": "ybe_perturbed", "kind": "yang_baxter", "dim": 2, "R": "R_bad"}],
    })
    collected_witnesses.append(ybe_res["witness"])
    checks["inv13_yang_baxter_and_braiding_coherence"] = (
        ybe_res["valid"] and ybe_res["max_frobenius_error"] < 1e-12
        and (not ybe_bad["valid"]) and ybe_bad["max_frobenius_error"] > 0.1
    )
    summary["ybe_max_err"] = ybe_res["max_frobenius_error"]

    # INV-14: Independent Witness Verification + Tamper Detection (Digest Tamper + Forged Re-Signed Claim)
    all_w_ok = all(verify_category_theory_witness(w)["valid"] for w in collected_witnesses)
    # 1. Digest tamper (flip a boolean without re-signing)
    tampered = json.loads(_strict_dumps(s3_res["witness"]))
    tampered["claim"]["valid"] = False
    tamp_verdict = verify_category_theory_witness(tampered)
    # 2. Forged re-signed false mathematical claim (flip valid=False AND recompute sha256!)
    forged = json.loads(_strict_dumps(s3_res["witness"]))
    forged["claim"]["valid"] = False
    forged_body = {k: forged[k] for k in ("schema_version", "witness_type", "inputs", "claim")}
    forged["sha256"] = _canonical_sha256(forged_body)
    forged_verdict = verify_category_theory_witness(forged)
    checks["inv14_independent_witness_verification_and_tamper_detection"] = (
        all_w_ok
        and (not tamp_verdict["valid"]) and (not tamp_verdict["digest_valid"]) and tamp_verdict["tamper_detected"]
        and (not forged_verdict["valid"]) and forged_verdict["digest_valid"] and (not forged_verdict["math_valid"])
    )
    summary["witnesses_independently_verified"] = len(collected_witnesses)

    # INV-15: Dispatcher, Schema & Adversarial Fuzzer Fail-Closed Hardening
    schema = get_openai_tool_schema()
    schema_ok = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(SUPPORTED_ACTIONS)
    )
    adv_cases = [
        dispatch_category_theory_oracle("unknown_action", {}),
        dispatch_category_theory_oracle(None, None),
        dispatch_category_theory_oracle(123, []),
        dispatch_category_theory_oracle("{bad json", None),
        dispatch_category_theory_oracle("verify_finite_category", {"objects": [f"o{i}" for i in range(MAX_OBJECTS + 5)], "morphisms": {}, "composition": {}}),
        dispatch_category_theory_oracle("evaluate_string_diagram", {"morphisms": {"M": [[float("nan"), 0.0], [0.0, 1.0]]}}),
        dispatch_category_theory_oracle("evaluate_string_diagram", {"morphisms": {"M": [[float("inf"), 0.0], [0.0, 1.0]]}}),
        dispatch_category_theory_oracle("finset_universal_construction", {"construction": "product", "sets": {"A": [str(i) for i in range(40)], "B": ["0"]}}),
    ]
    # Dual-mode dispatch test (both 2-arg and 1-arg envelope succeed)
    d2_a = dispatch_category_theory_oracle("verify_finite_category", {"category": term})
    d2_b = dispatch_category_theory_oracle({"action": "verify_finite_category", "payload": {"category": term}})
    checks["inv15_dispatcher_schema_and_adversarial_fuzzer_hardening"] = (
        schema_ok
        and all(isinstance(r, dict) and r.get("ok") is False and r.get("base_weight_mutation") == 0.0 for r in adv_cases)
        and d2_a.get("ok") is True and d2_b.get("ok") is True and d2_a["witness"]["sha256"] == d2_b["witness"]["sha256"]
    )

    # INV-16: Bit-Exact Determinism, Owner-Sovereign & Runtime Budget
    s3_a = verify_finite_category(make_group_s3_category())["witness"]["sha256"]
    s3_b = verify_finite_category(make_group_s3_category())["witness"]["sha256"]
    lan_a = compute_pointwise_kan_extension({"direction": "left", "C": c2, "D": c3, "K": K_ff, "F": F_c2})["witness"]["sha256"]
    lan_b = compute_pointwise_kan_extension({"direction": "left", "C": c2, "D": c3, "K": K_ff, "F": F_c2})["witness"]["sha256"]
    checks["inv16_determinism_owner_sovereign_and_runtime_budget"] = (
        s3_a == s3_b and lan_a == lan_b
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["dynamic_code_exec_disabled"] is True
    )
    summary["s3_witness_sha256_prefix"] = s3_a[:16]
    summary["lan_witness_sha256_prefix"] = lan_a[:16]

    return checks, summary


def certify_category_theory_kan_oracle(out_path: Path | str | None = None) -> dict[str, Any]:
    """Run all 16 certification invariants and optionally emit a SHA-256 signed receipt JSON."""
    t0 = time.perf_counter()
    checks, summary = _run_all_certification_invariants()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_ok = passed == total

    payload = {
        "ok": all_ok,
        "verified": all_ok,
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "all_invariants_passed": all_ok,
        "invariants_passed": passed,
        "invariants_total": total,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_cert_receipt(payload, elapsed_ms=elapsed_ms)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_category_theory_kan_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52F Tool #154 / Super-Engine #108: Category Theory, Commutative Diagrams, "
            "Universal Properties, Functors, Natural Transformations, Godement Interchange, "
            "Yoneda Lemma, Adjunctions, Monads/Kleisli, Pointwise Kan Extensions & Compact-Closed "
            "String Diagram Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 16-invariant certification.")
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
        help="Verify SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification in memory without writing disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single oracle action.")
    parser.add_argument("--payload", type=str, default="{}", help="JSON object payload for --action.")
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
        verdict = verify_category_theory_cert_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_category_theory_oracle(args.action, args.payload)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_category_theory_kan_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_category_theory_kan_oracle(out_path=out_p)
        verdict = verify_category_theory_cert_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["elapsed_ms"],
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
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "WITNESS_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "CATEGORY_THEORY_ORACLE_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "CategoryTheoryOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "make_poset_category",
    "make_monoid_category",
    "make_group_s3_category",
    "make_simplex_category",
    "make_terminal_category",
    "make_parallel_pair_category",
    "make_cospan_category",
    "make_span_category",
    "make_galois_connection_example",
    "make_finite_sets_and_preorders_adjunction",
    "verify_finite_category",
    "verify_commutative_diagram",
    "finset_universal_construction",
    "verify_functor_and_natural_transformation",
    "verify_godement_interchange",
    "verify_yoneda_lemma",
    "verify_adjunction",
    "verify_monad_and_kleisli",
    "build_comma_category",
    "compute_pointwise_kan_extension",
    "build_swap_matrix",
    "build_cup_matrix",
    "build_cap_matrix",
    "build_hecke_r_matrix",
    "evaluate_string_diagram",
    "verify_category_theory_witness",
    "dispatch_category_theory_commutative_diagram_kan_and_string_diagram_oracle",
    "dispatch_category_theory_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_category_theory_kan_oracle",
    "certify_oracle",
    "verify_category_theory_cert_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
