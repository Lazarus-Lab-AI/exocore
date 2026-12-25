#!/usr/bin/env python3
"""Wave-37G Tool #109 / Super-Engine #63: Applied Category Theory, Functor /
Natural-Transformation / Adjunction Verifier, Presheaf Topos Subobject-Classifier
(Omega) Heyting Logic & Petri-Net S-Invariant Super-Engine
(`neurosymbolic_category_topos_and_sheaf_logic_engine.py`).

100% deterministic, zero-fabrication formal neurosymbolic mathematics super-engine
built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch,
ZERO eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path; Owner-Sovereign `base_weight_mutation == 0.0`).

Five Deterministic Actions (Zero Stubs):
  1. `verify_category_functor_adjunction`:
     - Exhaustively verifies all finite category axioms (object/morphism typing,
       left & right identity laws, composition totality on matching dom/cod, exact
       associativity `(h o g) o f == h o (g o f)` across 100% of composable triples,
       plus isomorphism/monomorphism/epimorphism/initial/terminal/thin/groupoid audit).
     - Exhaustively verifies covariant & contravariant Functor laws (identity &
       composition preservation, full/faithful/essentially-surjective classification).
     - Exhaustively verifies Natural Transformation commuting squares
       (`eta_B o F(f) == G(f) o eta_A` for covariant; `eta_A o F(f) == G(f) o eta_B`
       for contravariant) across 100% of morphisms `f`, plus natural isomorphism check.
     - Exhaustively verifies Adjunction `F -| G` via unit `eta: Id -> GF`, counit
       `eps: FG -> Id`, BOTH Triangle Identities (`eps_{FA} o F(eta_A) == id_{FA}`
       and `G(eps_B) o eta_{GB} == id_{GB}`), exact Hom-set bijections
       `|Hom(FA, B)| == |Hom(A, GB)|` with inverse transpose maps and naturality in
       both arguments, plus induced Monad `(T=GF, eta, mu)` & Comonad `(W=FG, eps, delta)`
       associativity and unit laws.

  2. `compute_limits_pullback_pushout`:
     - Computes exact Products, Coproducts, Equalizers, Coequalizers, Pullbacks
       (fiber products), and Pushouts (amalgamated sums via exact Union-Find quotient)
       in `FinSet` AND in arbitrary abstract finite categories `C`.
     - Exhaustively verifies the unique mediating morphism universal property across
       all commuting cones/cocones (Yoneda representable bijection check in finite
       categories; exhaustive function enumeration over probe sets in `FinSet`),
       plus Pullback Pasting Lemma and uniqueness-up-to-unique-isomorphism checks.

  3. `build_topos_subobject_classifier`:
     - Constructs the exact presheaf topos `Set^(C^op)` subobject classifier `Omega`
       by enumerating ALL sieves on every object `c in C` (condensation-poset exact
       enumeration cross-checked against direct right-ideal closure), verifying
       contravariant pullback functoriality `Omega(u) = u*`, global truth naturality
       `true: 1 => Omega`, and the exact Subobject Classification Theorem
       `U(c) == {x in P(c) : (chi_U)_c(x) == t_c}`.
     - Verifies 100% of Heyting Algebra axioms on every local `Omega(c)` AND on the
       global subobject algebra `Sub(1)` (partial order, bounded distributive lattice,
       exact Heyting implication adjunction `a ^ x <= b <=> x <= (a => b)` across all
       triples, intuitionistic tautologies, Lawvere-Tierney double-negation topology
       `j = ~~` and its Boolean sheaf subalgebra `Fix(~~)`).
     - Automatically discovers explicit constructive non-Boolean intuitionistic
       witnesses where `~~p != p` (Double Negation Elimination fails), `p v ~p != top`
       (Law of Excluded Middle fails), and `~(p ^ q) != ~p v ~q` (De Morgan 2 fails).

  4. `verify_petri_net_invariants`:
     - Computes exact arbitrary-precision integer nullspace bases (`fractions.Fraction`
       RREF) AND all minimal-support non-negative integer S-invariants (`y^T C = 0,
       y >= 0`) and T-invariants (`C x = 0, x >= 0`) via the exact Farkas /
       Martinez-Silva semiflow elimination algorithm (zero floating-point drift).
     - Runs deterministic bounded reachability BFS with ancestor-dominance (`M' > M`)
       unboundedness detection, exhaustively verifying 100% S-invariant conservation
       `y^T M == y^T M_0` and place upper bounds across all reachable markings, plus
       k-boundedness / 1-safeness, deadlock detection, reverse-BFS reversibility,
       Tarjan terminal-SCC L4-liveness, and structural safety/mutex proofs.

  5. `certify_category_topos_suite`:
     - End-to-end deterministic certification across all 4 engines verifying 15
       quantitative formal invariants and sealing a tamper-evident SHA-256 receipt
       at `audits/category_topos_sheaf_logic_cert.json`.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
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
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ENGINE_NAME = "neurosymbolic_category_topos_and_sheaf_logic_engine"
ORACLE_NAME = ENGINE_NAME
MODULE_NAME = ENGINE_NAME
ENGINE_VERSION = "1.0.0"
ORACLE_VERSION = ENGINE_VERSION
TOOL_NUMBER = 109
SUPER_ENGINE_NUMBER = 63
WAVE_TAG = "Wave-37G"
SCHEMA_VERSION = "exocore.neurosymbolic_category_topos_and_sheaf_logic_engine.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.neurosymbolic_category_topos_and_sheaf_logic_engine_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/category_topos_sheaf_logic_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "verify_category_functor_adjunction",
    "compute_limits_pullback_pushout",
    "build_topos_subobject_classifier",
    "verify_petri_net_invariants",
    "certify_category_topos_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-engine domain caps
MAX_CATEGORY_OBJECTS = 32
MAX_CATEGORY_MORPHISMS = 256
MAX_FINSET_ELEMS = 24
MAX_FINSET_PROBE_FUNCTIONS = 4_096
MAX_SIEVES_PER_OBJECT = 64
MAX_HEYTING_TRIPLE_ELEMENTS = 64
MAX_PETRI_PLACES = 32
MAX_PETRI_TRANSITIONS = 64
MAX_PETRI_SEMIFLOW_ROWS = 512
MAX_PETRI_STATES = 10_000
MAX_PETRI_ARC_WEIGHT = 1_000
MAX_PETRI_INIT_MARKING = 1_000

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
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
    "8.8.8.8",
    "attach database",
    "detach database",
    "load_extension",
    "pragma ",
    "$(printf",
    "$(",
)

_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "max_states": (1, MAX_PETRI_STATES),
    "max_sieves": (2, MAX_SIEVES_PER_OBJECT),
    "max_probe_size": (0, 3),
    "buffer_capacity": (1, 16),
    "n_philosophers": (2, 5),
    "chain_len": (1, 12),
    "h2_init": (0, 20),
    "o2_init": (0, 20),
    "h2o_init": (0, 20),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37G Tool #109 / Super-Engine #63: "
            "Applied Category Theory, Functor / Natural-Transformation / Adjunction Verifier, "
            "Presheaf Topos Subobject-Classifier (Omega) Intuitionistic Heyting Logic & "
            "Petri-Net S-Invariant Super-Engine (pure stdlib + NumPy ONLY; zero eval/exec/"
            "compile/shell=True/pickle/yaml/network; strict finite JSON on every return path). "
            "Actions: "
            "`verify_category_functor_adjunction` (exhaustive finite category axioms including "
            "identity, totality & exact associativity across all composable triples; covariant "
            "& contravariant Functor laws; Natural Transformation commuting squares across 100% "
            "of morphisms; Adjunction triangle identities, Hom-set bijections |Hom(FA,B)|="
            "|Hom(A,GB)|, transpose naturality, and induced Monad/Comonad verification); "
            "`compute_limits_pullback_pushout` (exact Products, Coproducts, Equalizers, "
            "Coequalizers, Pullbacks, and Pushouts in FinSet and arbitrary finite categories "
            "with exhaustive unique mediating morphism universal property & Pullback Pasting); "
            "`build_topos_subobject_classifier` (exact presheaf topos Set^(C^op) subobject "
            "classifier Omega enumerating all sieves on every object, pullback functoriality, "
            "Subobject Classification Theorem, exhaustive Heyting algebra & implication "
            "adjunction a^x<=b <=> x<=(a=>b), Lawvere-Tierney ~~ topology, and constructive "
            "non-Boolean witnesses where ~~p != p, p v ~p != top, and De Morgan 2 fails); "
            "`verify_petri_net_invariants` (exact rational/integer nullspace & Farkas/"
            "Martinez-Silva minimal non-negative S-invariants y^T C=0 & T-invariants Cx=0, "
            "bounded reachability BFS, 100% conservation check across all reachable markings, "
            "deadlock/reversibility/Tarjan terminal-SCC L4-liveness, and unboundedness witness); "
            "`certify_category_topos_suite` (end-to-end deterministic certification across all "
            "4 engines with 15 verified invariants, base_weight_mutation==0.0, SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Super-engine action to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`verify_category_functor_adjunction` -> {preset?, category?, "
                        "functor?, source_category?, target_category?, natural_transformation?, "
                        "adjunction?, check_opposite?}; "
                        "`compute_limits_pullback_pushout` -> {preset?, domain?, construct?, "
                        "sets?, morphisms?, category?, objects?, f?, g?, max_probe_size?, "
                        "custom_cones?, custom_cocones?}; "
                        "`build_topos_subobject_classifier` -> {preset?, category?, "
                        "presheaf?, subpresheaf?, verify_global_sub1?, max_sieves?}; "
                        "`verify_petri_net_invariants` -> {preset?, places?, transitions?, "
                        "pre?, post?, arcs?, initial_marking?, max_states?, "
                        "safety_predicates?, buffer_capacity?, n_philosophers?, "
                        "h2_init?, o2_init?, h2o_init?}; "
                        "`certify_category_topos_suite` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
CATEGORY_TOPOS_SHEAF_LOGIC_TOOL_SCHEMA = TOOL_SCHEMA
NEUROSYMBOLIC_CATEGORY_TOPOS_TOOL_SCHEMA = TOOL_SCHEMA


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
    if _depth > MAX_NESTING_DEPTH + 10:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered in output: {fv!r}")
        if fv == 0.0:
            return 0.0
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
        if np.iscomplexobj(obj):
            raise ValueError("Complex numpy array must be decomposed before JSON")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_json(v, _depth + 1) for v in sorted(obj, key=str)]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    mode: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ENGINE_NAME,
        "engine": ENGINE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ENGINE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
        payload["action"] = str(mode)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ENGINE_NAME,
        "engine": ENGINE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ENGINE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": _owner_sovereign_block(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt_bytes = _strict_dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return _finalize_result(receipt)


def verify_category_topos_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            file_bytes = len(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_sha = None
            file_bytes = None
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or path"})

        if not isinstance(data, dict):
            return _finalize_result({"valid": False, "error": "Receipt JSON must decode to an object"})

        stored_payload_sha = data.get("payload_sha256")
        stored_receipt_sha = data.get("receipt_sha256")
        payload = data.get("payload")
        if (
            not isinstance(stored_payload_sha, str)
            or not isinstance(stored_receipt_sha, str)
            or not isinstance(payload, dict)
        ):
            return _finalize_result({"valid": False, "error": "Missing required SHA-256 receipt fields"})

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        base_mut = data.get("owner_sovereign", {}).get("base_weight_mutation")
        sovereign_ok = base_mut == 0.0
        all_verified = bool(payload.get("all_verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_verified": all_verified,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_sha is not None and file_bytes is not None:
            out["file_sha256"] = file_sha
            out["file_bytes"] = int(file_bytes)
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


verify_receipt = verify_category_topos_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({max_depth})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError(f"Integer magnitude exceeds safe cap ({MAX_SAFE_INT})")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"String argument exceeds maximum length ({MAX_STRING_LEN})")
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(f"Rejected disallowed injection or traversal pattern: {pat!r}")
            continue
        if isinstance(cur, dict):
            if len(cur) > 512:
                raise ValueError("Input dict exceeds maximum key count (512)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ValueError("All dict keys must be short strings")
                low_k = k.lower()
                for pat in _FORBIDDEN_SUBSTRINGS:
                    if pat in low_k:
                        raise ValueError(f"Rejected disallowed key pattern: {pat!r}")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 4_096:
                raise ValueError("Input sequence exceeds maximum length (4096)")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    """Reject hostile resource-exhaustion or bool-as-int keys across all actions."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]")
    return int(val)


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _as_nonempty_str(val: Any, name: str, *, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds max length ({max_len})")
    return val


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "category_topos_sheaf_logic_cert.json"
    if not isinstance(raw_path, str):
        raise ValueError("Parameter 'out_path' must be a string")
    if ".." in raw_path or "\x00" in raw_path:
        raise ValueError("Path traversal rejected in 'out_path'")
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ValueError(f"Output path must reside inside {audits_root}") from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Output certificate path must end with '.json'")
    return cand


# ===========================================================================
# ENGINE 1: Exact Finite Category, Functor, Natural Transformation & Adjunction
# ===========================================================================
class FiniteCategory:
    """Normalized internal representation of a finite category for exact verification."""

    def __init__(
        self,
        name: str,
        objects: list[str],
        morphisms: dict[str, tuple[str, str]],
        identities: dict[str, str],
        comp: dict[tuple[str, str], str],
        extra_errors: list[str] | None = None,
    ) -> None:
        self.name = name
        self.objects = list(objects)
        self.object_set = set(objects)
        self.morphisms = dict(morphisms)  # mor_id -> (dom, cod)
        self.morphism_ids = list(morphisms.keys())
        self.identities = dict(identities)  # obj -> id_mor
        self.comp = dict(comp)  # (g, f) -> g o f
        self.extra_errors = list(extra_errors or [])

    def dom(self, m: str) -> str:
        return self.morphisms[m][0]

    def cod(self, m: str) -> str:
        return self.morphisms[m][1]

    def hom(self, a: str, b: str) -> list[str]:
        return [m for m in self.morphism_ids if self.morphisms[m] == (a, b)]

    def into(self, c: str) -> list[str]:
        return [m for m in self.morphism_ids if self.morphisms[m][1] == c]

    def out_of(self, c: str) -> list[str]:
        return [m for m in self.morphism_ids if self.morphisms[m][0] == c]

    def to_spec(self) -> dict[str, Any]:
        comp_nested: dict[str, dict[str, str]] = {}
        for (g, f), res in sorted(self.comp.items()):
            comp_nested.setdefault(g, {})[f] = res
        return {
            "name": self.name,
            "objects": list(self.objects),
            "morphisms": [
                {"id": m, "dom": self.morphisms[m][0], "cod": self.morphisms[m][1]}
                for m in self.morphism_ids
            ],
            "identities": dict(self.identities),
            "composition": comp_nested,
        }


def parse_finite_category(spec: Mapping[str, Any]) -> FiniteCategory:
    """Parse a JSON category specification into a FiniteCategory object with strict caps."""
    if not isinstance(spec, Mapping):
        raise ValueError("Category specification must be an object/mapping")

    # Support shorthand poset or monoid specs directly!
    if "poset_elements" in spec or "poset_edges" in spec:
        elems = spec.get("poset_elements", [])
        edges = spec.get("poset_edges", [])
        name = str(spec.get("name", "PosetCategory"))
        return build_poset_category(elems, edges, name=name)
    if "monoid_elements" in spec and "monoid_table" in spec:
        return build_monoid_category(
            spec["monoid_elements"],
            spec["monoid_table"],
            str(spec.get("monoid_identity", spec["monoid_elements"][0])),
            name=str(spec.get("name", "MonoidCategory")),
        )

    name = str(spec.get("name", "FiniteCategory"))
    raw_objs = spec.get("objects")
    raw_mors = spec.get("morphisms")
    raw_ids = spec.get("identities")
    raw_comp = spec.get("composition")

    if not isinstance(raw_objs, list) or len(raw_objs) == 0:
        raise ValueError("Category 'objects' must be a non-empty list of unique strings")
    if len(raw_objs) > MAX_CATEGORY_OBJECTS:
        raise ValueError(f"Category exceeds maximum object count ({MAX_CATEGORY_OBJECTS})")
    objects: list[str] = []
    seen_o: set[str] = set()
    for o in raw_objs:
        os_str = _as_nonempty_str(o, "object")
        if os_str in seen_o:
            raise ValueError(f"Duplicate object in category: {os_str!r}")
        seen_o.add(os_str)
        objects.append(os_str)

    if not isinstance(raw_mors, list) or len(raw_mors) == 0:
        raise ValueError("Category 'morphisms' must be a non-empty list")
    if len(raw_mors) > MAX_CATEGORY_MORPHISMS:
        raise ValueError(f"Category exceeds maximum morphism count ({MAX_CATEGORY_MORPHISMS})")
    morphisms: dict[str, tuple[str, str]] = {}
    for entry in raw_mors:
        if not isinstance(entry, Mapping):
            raise ValueError("Each morphism entry must be an object {id, dom, cod}")
        mid = _as_nonempty_str(entry.get("id"), "morphism.id")
        mdom = _as_nonempty_str(entry.get("dom"), "morphism.dom")
        mcod = _as_nonempty_str(entry.get("cod"), "morphism.cod")
        if mid in morphisms:
            raise ValueError(f"Duplicate morphism id: {mid!r}")
        morphisms[mid] = (mdom, mcod)

    if not isinstance(raw_ids, Mapping):
        raise ValueError("Category 'identities' must be a dict mapping object -> morphism id")
    identities: dict[str, str] = {}
    for k, v in raw_ids.items():
        identities[_as_nonempty_str(k, "identity.key")] = _as_nonempty_str(v, "identity.val")

    comp: dict[tuple[str, str], str] = {}
    extra_errors: list[str] = []
    if isinstance(raw_comp, Mapping):
        for g, inner in raw_comp.items():
            g_s = _as_nonempty_str(g, "composition.g")
            if not isinstance(inner, Mapping):
                raise ValueError(f"composition[{g_s!r}] must be a dict mapping f -> (g o f)")
            for f, res in inner.items():
                f_s = _as_nonempty_str(f, "composition.f")
                res_s = _as_nonempty_str(res, "composition.result")
                comp[(g_s, f_s)] = res_s
    elif isinstance(raw_comp, list):
        for item in raw_comp:
            if isinstance(item, Mapping):
                g_s = _as_nonempty_str(item.get("g"), "composition[].g")
                f_s = _as_nonempty_str(item.get("f"), "composition[].f")
                res_s = _as_nonempty_str(item.get("result"), "composition[].result")
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                g_s = _as_nonempty_str(item[0], "composition[][0]")
                f_s = _as_nonempty_str(item[1], "composition[][1]")
                res_s = _as_nonempty_str(item[2], "composition[][2]")
            else:
                raise ValueError("List composition entries must be {g, f, result} or [g, f, result]")
            if (g_s, f_s) in comp and comp[(g_s, f_s)] != res_s:
                extra_errors.append(
                    f"Conflicting composition entries for ({g_s} o {f_s}): {comp[(g_s, f_s)]} vs {res_s}"
                )
            comp[(g_s, f_s)] = res_s
    else:
        raise ValueError("Category 'composition' must be a nested dict {g: {f: h}} or list")

    return FiniteCategory(name, objects, morphisms, identities, comp, extra_errors=extra_errors)


def build_poset_category(
    elements: Sequence[str],
    edges: Sequence[Sequence[str]],
    *,
    name: str = "PosetCategory",
) -> FiniteCategory:
    """Construct the thin finite category from a preorder/poset via reflexive-transitive closure."""
    objs = [_as_nonempty_str(e, "poset_element") for e in elements]
    if len(objs) == 0 or len(objs) > MAX_CATEGORY_OBJECTS:
        raise ValueError(f"Poset must have between 1 and {MAX_CATEGORY_OBJECTS} elements")
    if len(set(objs)) != len(objs):
        raise ValueError("Duplicate elements in poset")
    obj_set = set(objs)
    adj: dict[str, set[str]] = {o: {o} for o in objs}
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError("Each poset edge must be a 2-element pair [u, v]")
        u, v = _as_nonempty_str(edge[0], "edge[0]"), _as_nonempty_str(edge[1], "edge[1]")
        if u not in obj_set or v not in obj_set:
            raise ValueError(f"Poset edge [{u!r}, {v!r}] references unknown object")
        adj[u].add(v)
    # Floyd-Warshall transitive closure
    for k in objs:
        for i in objs:
            if k in adj[i]:
                adj[i].update(adj[k])

    morphisms: dict[str, tuple[str, str]] = {}
    identities: dict[str, str] = {}
    mor_by_pair: dict[tuple[str, str], str] = {}
    for u in objs:
        for v in objs:
            if v in adj[u]:
                mid = f"id_{u}" if u == v else f"{u}_to_{v}"
                morphisms[mid] = (u, v)
                mor_by_pair[(u, v)] = mid
                if u == v:
                    identities[u] = mid

    if len(morphisms) > MAX_CATEGORY_MORPHISMS:
        raise ValueError(f"Poset category exceeds max morphism cap ({MAX_CATEGORY_MORPHISMS})")

    comp: dict[tuple[str, str], str] = {}
    for g, (gd, gc) in morphisms.items():
        for f, (fd, fc) in morphisms.items():
            if gd == fc:
                comp[(g, f)] = mor_by_pair[(fd, gc)]

    return FiniteCategory(name, objs, morphisms, identities, comp)


def build_monoid_category(
    elements: Sequence[str],
    table: Mapping[str, Mapping[str, str]],
    identity: str,
    *,
    name: str = "MonoidCategory",
) -> FiniteCategory:
    """Build the single-object delooping category BM from a finite monoid (M, *, e)."""
    elems = [_as_nonempty_str(e, "monoid_element") for e in elements]
    if len(elems) == 0 or len(elems) > MAX_CATEGORY_MORPHISMS:
        raise ValueError(f"Monoid must have 1..{MAX_CATEGORY_MORPHISMS} elements")
    if len(set(elems)) != len(elems):
        raise ValueError("Duplicate elements in monoid")
    obj = "*"
    morphisms = {e: (obj, obj) for e in elems}
    identities = {obj: _as_nonempty_str(identity, "monoid_identity")}
    comp: dict[tuple[str, str], str] = {}
    for g, row in table.items():
        if not isinstance(row, Mapping):
            raise ValueError("Monoid table rows must be dicts")
        for f, res in row.items():
            comp[(str(g), str(f))] = str(res)
    return FiniteCategory(name, [obj], morphisms, identities, comp)


def build_opposite_category(cat: FiniteCategory) -> FiniteCategory:
    """Construct exact opposite category C^op reversing domains/codomains and composition."""
    morphisms_op = {m: (cod, dom) for m, (dom, cod) in cat.morphisms.items()}
    comp_op = {(f, g): res for (g, f), res in cat.comp.items()}
    return FiniteCategory(
        f"{cat.name}^op",
        list(cat.objects),
        morphisms_op,
        dict(cat.identities),
        comp_op,
    )


def verify_finite_category(cat: FiniteCategory) -> dict[str, Any]:
    """Exhaustively verify all finite category axioms and compute structural diagnostics."""
    errors: list[str] = list(cat.extra_errors)
    # 1. Morphism typing
    for m, (d, c) in cat.morphisms.items():
        if d not in cat.object_set:
            errors.append(f"Morphism {m!r} has unknown domain {d!r}")
        if c not in cat.object_set:
            errors.append(f"Morphism {m!r} has unknown codomain {c!r}")

    # 2. Identity well-typedness
    for o in cat.objects:
        if o not in cat.identities:
            errors.append(f"Missing identity morphism for object {o!r}")
        else:
            idm = cat.identities[o]
            if idm not in cat.morphisms:
                errors.append(f"Identity morphism {idm!r} for object {o!r} not in morphisms")
            elif cat.morphisms[idm] != (o, o):
                errors.append(
                    f"Identity morphism {idm!r} for object {o!r} has wrong type {cat.morphisms[idm]}"
                )
    for o in cat.identities:
        if o not in cat.object_set:
            errors.append(f"Identity entry for unknown object {o!r}")

    # 3. Composition totality, typing, and spurious non-composable pair rejection
    composable_pairs: list[tuple[str, str]] = []
    for g, (gd, gc) in cat.morphisms.items():
        for f, (fd, fc) in cat.morphisms.items():
            if gd == fc:
                composable_pairs.append((g, f))
                if (g, f) not in cat.comp:
                    errors.append(f"Missing composition ({g} o {f}) for composable pair")
                else:
                    h = cat.comp[(g, f)]
                    if h not in cat.morphisms:
                        errors.append(f"Composition ({g} o {f}) = {h!r} is not a known morphism")
                    else:
                        hd, hc = cat.morphisms[h]
                        if (hd, hc) != (fd, gc):
                            errors.append(
                                f"Composition ({g} o {f}) = {h!r} has type ({hd}->{hc}), expected ({fd}->{gc})"
                            )
    for (g, f), h in cat.comp.items():
        if g not in cat.morphisms or f not in cat.morphisms:
            errors.append(f"Composition ({g} o {f}) = {h} references unknown morphism")
        elif cat.morphisms[g][0] != cat.morphisms[f][1]:
            errors.append(
                f"Spurious composition ({g} o {f}) defined on non-composable pair "
                f"(dom({g})={cat.morphisms[g][0]} != cod({f})={cat.morphisms[f][1]})"
            )

    # 4. Left and Right Identity laws across 100% of morphisms
    left_id_ok = 0
    right_id_ok = 0
    identity_violations: list[dict[str, Any]] = []
    for f, (fd, fc) in cat.morphisms.items():
        id_cod = cat.identities.get(fc)
        id_dom = cat.identities.get(fd)
        if id_cod is not None and (id_cod, f) in cat.comp:
            got_l = cat.comp[(id_cod, f)]
            if got_l == f:
                left_id_ok += 1
            else:
                identity_violations.append({"law": "left_identity", "f": f, "expected": f, "got": got_l})
                errors.append(f"Left identity failure: {id_cod} o {f} = {got_l} != {f}")
        if id_dom is not None and (f, id_dom) in cat.comp:
            got_r = cat.comp[(f, id_dom)]
            if got_r == f:
                right_id_ok += 1
            else:
                identity_violations.append({"law": "right_identity", "f": f, "expected": f, "got": got_r})
                errors.append(f"Right identity failure: {f} o {id_dom} = {got_r} != {f}")

    # 5. Exact Associativity across 100% of composable triples (h, g, f)
    triples_checked = 0
    triples_passed = 0
    assoc_violations: list[dict[str, Any]] = []
    # Index morphisms by codomain for O(1) lookup of composable triples
    by_cod: dict[str, list[str]] = {o: [] for o in cat.objects}
    for m, (_, mc) in cat.morphisms.items():
        if mc in by_cod:
            by_cod[mc].append(m)

    for h, (hd, _) in cat.morphisms.items():
        for g in by_cod.get(hd, []):
            gd = cat.morphisms[g][0]
            for f in by_cod.get(gd, []):
                triples_checked += 1
                hg = cat.comp.get((h, g))
                gf = cat.comp.get((g, f))
                lhs = cat.comp.get((hg, f)) if hg is not None else None
                rhs = cat.comp.get((h, gf)) if gf is not None else None
                if lhs is not None and rhs is not None and lhs == rhs:
                    triples_passed += 1
                else:
                    if len(assoc_violations) < 8:
                        assoc_violations.append(
                            {
                                "h": h,
                                "g": g,
                                "f": f,
                                "lhs_(h_o_g)_o_f": lhs,
                                "rhs_h_o_(g_o_f)": rhs,
                            }
                        )
                    if len(errors) < 32:
                        errors.append(
                            f"Associativity failure on ({h}, {g}, {f}): ({h} o {g}) o {f} = {lhs} != {rhs} = {h} o ({g} o {f})"
                        )

    is_valid = len(errors) == 0

    # 6. Structural classification (when valid)
    isomorphisms: list[str] = []
    iso_inverses: dict[str, str] = {}
    monomorphisms: list[str] = []
    epimorphisms: list[str] = []
    initial_objects: list[str] = []
    terminal_objects: list[str] = []
    is_thin = False
    is_groupoid = False
    is_skeletal = False

    if is_valid:
        hom_table: dict[tuple[str, str], list[str]] = {
            (a, b): cat.hom(a, b) for a in cat.objects for b in cat.objects
        }
        is_thin = all(len(ms) <= 1 for ms in hom_table.values())

        for f, (a, b) in cat.morphisms.items():
            # Isomorphism check
            for g in hom_table[(b, a)]:
                if cat.comp[(g, f)] == cat.identities[a] and cat.comp[(f, g)] == cat.identities[b]:
                    isomorphisms.append(f)
                    iso_inverses[f] = g
                    break
            # Monomorphism check: f o u == f o v => u == v for all u, v: x -> a
            is_mono = True
            for x in cat.objects:
                hx = hom_table[(x, a)]
                seen_imgs: set[str] = set()
                for u in hx:
                    img = cat.comp[(f, u)]
                    if img in seen_imgs:
                        is_mono = False
                        break
                    seen_imgs.add(img)
                if not is_mono:
                    break
            if is_mono:
                monomorphisms.append(f)

            # Epimorphism check: u o f == v o f => u == v for all u, v: b -> y
            is_epi = True
            for y in cat.objects:
                hy = hom_table[(b, y)]
                seen_imgs = set()
                for u in hy:
                    img = cat.comp[(u, f)]
                    if img in seen_imgs:
                        is_epi = False
                        break
                    seen_imgs.add(img)
                if not is_epi:
                    break
            if is_epi:
                epimorphisms.append(f)

        is_groupoid = len(isomorphisms) == len(cat.morphisms)
        for o in cat.objects:
            if all(len(hom_table[(o, b)]) == 1 for b in cat.objects):
                initial_objects.append(o)
            if all(len(hom_table[(a, o)]) == 1 for a in cat.objects):
                terminal_objects.append(o)

        # Skeletal: no two distinct objects are isomorphic
        iso_set = set(isomorphisms)
        is_skeletal = True
        for i, a in enumerate(cat.objects):
            for b in cat.objects[i + 1 :]:
                if any(f in iso_set for f in hom_table[(a, b)]):
                    is_skeletal = False
                    break
            if not is_skeletal:
                break

    return {
        "name": cat.name,
        "valid": is_valid,
        "object_count": len(cat.objects),
        "morphism_count": len(cat.morphisms),
        "composable_pairs_checked": len(composable_pairs),
        "composable_triples_checked": triples_checked,
        "associativity_triples_passed": triples_passed,
        "left_identity_passed": left_id_ok,
        "right_identity_passed": right_id_ok,
        "is_thin": is_thin,
        "is_groupoid": is_groupoid,
        "is_skeletal": is_skeletal,
        "initial_objects": initial_objects,
        "terminal_objects": terminal_objects,
        "isomorphism_count": len(isomorphisms),
        "monomorphism_count": len(monomorphisms),
        "epimorphism_count": len(epimorphisms),
        "isomorphisms": isomorphisms,
        "iso_inverses": iso_inverses,
        "identity_violations": identity_violations[:8],
        "associativity_violations": assoc_violations,
        "errors": errors[:16],
    }


def verify_functor(
    functor_spec: Mapping[str, Any],
    src: FiniteCategory,
    dst: FiniteCategory,
) -> dict[str, Any]:
    """Exhaustively verify covariant or contravariant Functor laws between finite categories."""
    name = str(functor_spec.get("name", "F"))
    variance = str(functor_spec.get("variance", "covariant")).strip().lower()
    if variance not in ("covariant", "contravariant"):
        raise ValueError(f"Functor variance must be 'covariant' or 'contravariant', got {variance!r}")
    obj_map = functor_spec.get("obj_map")
    mor_map = functor_spec.get("mor_map")
    if not isinstance(obj_map, Mapping) or not isinstance(mor_map, Mapping):
        raise ValueError("Functor must provide 'obj_map' and 'mor_map' dicts")

    errors: list[str] = []
    # 1. Object mapping totality & codomain validity
    for k in obj_map:
        if k not in src.object_set:
            errors.append(f"Functor {name}: unexpected obj_map key {k!r} not in source objects")
    for a in src.objects:
        if a not in obj_map:
            errors.append(f"Functor {name}: missing obj_map[{a!r}]")
        elif obj_map[a] not in dst.object_set:
            errors.append(f"Functor {name}: obj_map[{a!r}] = {obj_map[a]!r} not in target objects")

    # 2. Morphism mapping totality & typing
    for k in mor_map:
        if k not in src.morphisms:
            errors.append(f"Functor {name}: unexpected mor_map key {k!r} not in source morphisms")
    typing_checked = 0
    for f, (a, b) in src.morphisms.items():
        if f not in mor_map:
            errors.append(f"Functor {name}: missing mor_map[{f!r}]")
            continue
        ff = mor_map[f]
        if ff not in dst.morphisms:
            errors.append(f"Functor {name}: mor_map[{f!r}] = {ff!r} not in target morphisms")
            continue
        typing_checked += 1
        if a in obj_map and b in obj_map:
            exp = (obj_map[a], obj_map[b]) if variance == "covariant" else (obj_map[b], obj_map[a])
            if dst.morphisms[ff] != exp:
                errors.append(
                    f"Functor {name}: typing error on {f!r}: got {dst.morphisms[ff]}, expected {exp}"
                )

    # 3. Identity preservation
    id_checked = 0
    id_passed = 0
    for a in src.objects:
        id_a = src.identities.get(a)
        fa = obj_map.get(a)
        if id_a is not None and fa in dst.identities and id_a in mor_map:
            id_checked += 1
            if mor_map[id_a] == dst.identities[fa]:
                id_passed += 1
            else:
                errors.append(
                    f"Functor {name}: identity law failed on {a!r}: "
                    f"F({id_a}) = {mor_map[id_a]} != {dst.identities[fa]}"
                )

    # 4. Composition preservation across 100% of composable pairs
    comp_checked = 0
    comp_passed = 0
    comp_violations: list[dict[str, Any]] = []
    for (g, f), gf in src.comp.items():
        if g in mor_map and f in mor_map and gf in mor_map:
            comp_checked += 1
            fg, ff, fgf = mor_map[g], mor_map[f], mor_map[gf]
            pair_dst = (fg, ff) if variance == "covariant" else (ff, fg)
            rhs = dst.comp.get(pair_dst)
            if rhs is not None and fgf == rhs:
                comp_passed += 1
            else:
                if len(comp_violations) < 8:
                    comp_violations.append({"g": g, "f": f, "F(g o f)": fgf, "expected": rhs})
                if len(errors) < 32:
                    errors.append(
                        f"Functor {name}: composition law failed on ({g} o {f}): F({gf})={fgf} != {rhs}"
                    )

    is_valid = len(errors) == 0

    # 5. Full, Faithful, Essentially Surjective
    is_full = False
    is_faithful = False
    is_essentially_surjective = False
    if is_valid:
        is_full = True
        is_faithful = True
        for a in src.objects:
            for b in src.objects:
                src_hom = src.hom(a, b)
                fa, fb = obj_map[a], obj_map[b]
                dst_hom = dst.hom(fa, fb) if variance == "covariant" else dst.hom(fb, fa)
                imgs = [mor_map[m] for m in src_hom]
                if len(set(imgs)) != len(imgs):
                    is_faithful = False
                if set(imgs) != set(dst_hom):
                    is_full = False
        # Essentially surjective: every object y in dst is isomorphic to some F(a)
        dst_info = verify_finite_category(dst)
        dst_isos = set(dst_info["isomorphisms"])
        img_objs = set(obj_map[a] for a in src.objects)
        is_essentially_surjective = True
        for y in dst.objects:
            if y in img_objs:
                continue
            found_iso = any(
                any(m in dst_isos for m in dst.hom(x_img, y)) for x_img in img_objs
            )
            if not found_iso:
                is_essentially_surjective = False
                break

    return {
        "name": name,
        "variance": variance,
        "source": src.name,
        "target": dst.name,
        "valid": is_valid,
        "typing_checked": typing_checked,
        "identity_laws_checked": id_checked,
        "identity_laws_passed": id_passed,
        "composition_laws_checked": comp_checked,
        "composition_laws_passed": comp_passed,
        "is_full": is_full,
        "is_faithful": is_faithful,
        "is_essentially_surjective": is_essentially_surjective,
        "is_equivalence": bool(is_valid and is_full and is_faithful and is_essentially_surjective),
        "composition_violations": comp_violations,
        "errors": errors[:16],
    }


def compose_functor_specs(
    g_spec: Mapping[str, Any],
    f_spec: Mapping[str, Any],
    src: FiniteCategory,
    *,
    name: str | None = None,
) -> dict[str, Any]:
    """Compose two functor specs G o F on source category src."""
    var_f = str(f_spec.get("variance", "covariant")).lower()
    var_g = str(g_spec.get("variance", "covariant")).lower()
    out_var = "covariant" if var_f == var_g else "contravariant"
    obj_map = {a: g_spec["obj_map"][f_spec["obj_map"][a]] for a in src.objects}
    mor_map = {m: g_spec["mor_map"][f_spec["mor_map"][m]] for m in src.morphism_ids}
    return {
        "name": name or f"{g_spec.get('name', 'G')}o{f_spec.get('name', 'F')}",
        "variance": out_var,
        "obj_map": obj_map,
        "mor_map": mor_map,
    }


def identity_functor_spec(cat: FiniteCategory) -> dict[str, Any]:
    return {
        "name": f"Id_{cat.name}",
        "variance": "covariant",
        "obj_map": {o: o for o in cat.objects},
        "mor_map": {m: m for m in cat.morphism_ids},
    }


def verify_natural_transformation(
    nat_spec: Mapping[str, Any],
    f_spec: Mapping[str, Any],
    g_spec: Mapping[str, Any],
    src: FiniteCategory,
    dst: FiniteCategory,
) -> dict[str, Any]:
    """Exhaustively verify Natural Transformation commuting squares across 100% of morphisms."""
    name = str(nat_spec.get("name", "eta"))
    components = nat_spec.get("components")
    if not isinstance(components, Mapping):
        raise ValueError("Natural transformation must specify 'components' dict {obj -> mor_in_dst}")

    var_f = str(f_spec.get("variance", "covariant")).strip().lower()
    var_g = str(g_spec.get("variance", "covariant")).strip().lower()
    errors: list[str] = []
    if var_f != var_g:
        errors.append(f"Functor variance mismatch: F is {var_f}, G is {var_g}")

    f_ver = verify_functor(f_spec, src, dst)
    g_ver = verify_functor(g_spec, src, dst)
    if not f_ver["valid"]:
        errors.append(f"Source functor {f_spec.get('name', 'F')} is invalid")
    if not g_ver["valid"]:
        errors.append(f"Target functor {g_spec.get('name', 'G')} is invalid")

    # 1. Component typing: eta_A : F(A) -> G(A)
    for k in components:
        if k not in src.object_set:
            errors.append(f"Natural transformation {name}: unexpected component key {k!r} not in source objects")
    comp_typed = 0
    for a in src.objects:
        if a not in components:
            errors.append(f"Natural transformation {name}: missing component for object {a!r}")
            continue
        eta_a = components[a]
        if eta_a not in dst.morphisms:
            errors.append(f"Natural transformation {name}: component {eta_a!r} not in target morphisms")
            continue
        fa = f_spec["obj_map"].get(a)
        ga = g_spec["obj_map"].get(a)
        if dst.morphisms[eta_a] != (fa, ga):
            errors.append(
                f"Natural transformation {name}: component at {a!r} has type {dst.morphisms[eta_a]}, "
                f"expected ({fa} -> {ga})"
            )
        else:
            comp_typed += 1

    # 2. Naturality commuting squares across 100% of morphisms f: A -> B in src
    squares_checked = 0
    squares_passed = 0
    square_violations: list[dict[str, Any]] = []
    if f_ver["valid"] and g_ver["valid"] and var_f == var_g:
        for f, (a, b) in src.morphisms.items():
            if a not in components or b not in components:
                continue
            eta_a = components[a]
            eta_b = components[b]
            ff = f_spec["mor_map"][f]
            gf = g_spec["mor_map"][f]
            squares_checked += 1
            if var_f == "covariant":
                # eta_B o F(f) == G(f) o eta_A
                lhs = dst.comp.get((eta_b, ff))
                rhs = dst.comp.get((gf, eta_a))
            else:
                # Contravariant: F(f): F(B)->F(A), G(f): G(B)->G(A)
                # eta_A o F(f) == G(f) o eta_B
                lhs = dst.comp.get((eta_a, ff))
                rhs = dst.comp.get((gf, eta_b))
            if lhs is not None and rhs is not None and lhs == rhs:
                squares_passed += 1
            else:
                if len(square_violations) < 8:
                    square_violations.append(
                        {"morphism": f, "dom": a, "cod": b, "lhs": lhs, "rhs": rhs}
                    )
                if len(errors) < 32:
                    errors.append(
                        f"Naturality square failed for {name} on {f} ({a}->{b}): lhs={lhs} != rhs={rhs}"
                    )

    is_valid = len(errors) == 0
    is_nat_iso = False
    inverse_components: dict[str, str] = {}
    if is_valid:
        dst_info = verify_finite_category(dst)
        iso_inv = dst_info["iso_inverses"]
        if all(components[a] in iso_inv for a in src.objects):
            is_nat_iso = True
            inverse_components = {a: iso_inv[components[a]] for a in src.objects}

    return {
        "name": name,
        "variance": var_f,
        "valid": is_valid,
        "components_checked": comp_typed,
        "naturality_squares_checked": squares_checked,
        "naturality_squares_passed": squares_passed,
        "is_natural_isomorphism": is_nat_iso,
        "inverse_components": inverse_components if is_nat_iso else {},
        "square_violations": square_violations,
        "errors": errors[:16],
    }


def verify_adjunction(
    cat_c: FiniteCategory,
    cat_d: FiniteCategory,
    f_spec: Mapping[str, Any],
    g_spec: Mapping[str, Any],
    unit_eta: Mapping[str, str],
    counit_eps: Mapping[str, str],
    *,
    name: str = "F -| G",
) -> dict[str, Any]:
    """Exhaustively verify Adjunction F -| G: categories, functors, unit/counit naturality,
    both triangle identities, Hom-set bijections & transpose naturality, and induced monad/comonad."""
    c_ver = verify_finite_category(cat_c)
    d_ver = verify_finite_category(cat_d)
    errors: list[str] = []
    if not c_ver["valid"]:
        errors.append("Category C failed category axioms")
    if not d_ver["valid"]:
        errors.append("Category D failed category axioms")

    f_ver = verify_functor(f_spec, cat_c, cat_d) if (c_ver["valid"] and d_ver["valid"]) else {"valid": False}
    g_ver = verify_functor(g_spec, cat_d, cat_c) if (c_ver["valid"] and d_ver["valid"]) else {"valid": False}
    if not f_ver["valid"]:
        errors.append("Left adjoint F failed covariant functor axioms")
    if not g_ver["valid"]:
        errors.append("Right adjoint G failed covariant functor axioms")
    if str(f_spec.get("variance", "covariant")).lower() != "covariant":
        errors.append("Left adjoint F must be covariant")
    if str(g_spec.get("variance", "covariant")).lower() != "covariant":
        errors.append("Right adjoint G must be covariant")

    if errors:
        return {
            "name": name,
            "valid": False,
            "category_C_valid": c_ver["valid"],
            "category_D_valid": d_ver["valid"],
            "functor_F_valid": f_ver["valid"],
            "functor_G_valid": g_ver["valid"],
            "errors": errors,
        }

    # Compose GF and FG
    id_c = identity_functor_spec(cat_c)
    id_d = identity_functor_spec(cat_d)
    gf_spec = compose_functor_specs(g_spec, f_spec, cat_c, name="GF")
    fg_spec = compose_functor_specs(f_spec, g_spec, cat_d, name="FG")

    eta_ver = verify_natural_transformation(
        {"name": "unit_eta", "components": dict(unit_eta)}, id_c, gf_spec, cat_c, cat_c
    )
    eps_ver = verify_natural_transformation(
        {"name": "counit_eps", "components": dict(counit_eps)}, fg_spec, id_d, cat_d, cat_d
    )
    if not eta_ver["valid"]:
        errors.append("Unit eta: Id_C => GF failed natural transformation verification")
    if not eps_ver["valid"]:
        errors.append("Counit eps: FG => Id_D failed natural transformation verification")

    # Triangle Identity 1: eps_{F(A)} o_D F(eta_A) == id_{F(A)} for every A in C
    tri1_checked = 0
    tri1_passed = 0
    tri1_violations: list[dict[str, Any]] = []
    for a in cat_c.objects:
        tri1_checked += 1
        fa = f_spec["obj_map"][a]
        eta_a = unit_eta.get(a)
        eps_fa = counit_eps.get(fa)
        f_eta_a = f_spec["mor_map"].get(eta_a) if eta_a is not None else None
        lhs = cat_d.comp.get((eps_fa, f_eta_a)) if (eps_fa and f_eta_a) else None
        rhs = cat_d.identities[fa]
        if lhs == rhs:
            tri1_passed += 1
        else:
            tri1_violations.append({"A": a, "FA": fa, "lhs": lhs, "expected_id_FA": rhs})
            errors.append(f"Triangle 1 failed at A={a!r}: eps_FA o F(eta_A) = {lhs} != {rhs}")

    # Triangle Identity 2: G(eps_B) o_C eta_{G(B)} == id_{G(B)} for every B in D
    tri2_checked = 0
    tri2_passed = 0
    tri2_violations: list[dict[str, Any]] = []
    for b in cat_d.objects:
        tri2_checked += 1
        gb = g_spec["obj_map"][b]
        eps_b = counit_eps.get(b)
        eta_gb = unit_eta.get(gb)
        g_eps_b = g_spec["mor_map"].get(eps_b) if eps_b is not None else None
        lhs = cat_c.comp.get((g_eps_b, eta_gb)) if (g_eps_b and eta_gb) else None
        rhs = cat_c.identities[gb]
        if lhs == rhs:
            tri2_passed += 1
        else:
            tri2_violations.append({"B": b, "GB": gb, "lhs": lhs, "expected_id_GB": rhs})
            errors.append(f"Triangle 2 failed at B={b!r}: G(eps_B) o eta_GB = {lhs} != {rhs}")

    # Hom-set bijection & transpose naturality across ALL (A, B) pairs
    hom_pairs_checked = 0
    hom_bijections_passed = 0
    hom_cardinalities: list[dict[str, Any]] = []
    transpose_roundtrips_checked = 0
    transpose_roundtrips_passed = 0
    transpose_naturality_checked = 0
    transpose_naturality_passed = 0

    def phi(a: str, u: str) -> str | None:
        gu = g_spec["mor_map"].get(u)
        ea = unit_eta.get(a)
        return cat_c.comp.get((gu, ea)) if (gu and ea) else None

    def psi(b: str, v: str) -> str | None:
        fv = f_spec["mor_map"].get(v)
        eb = counit_eps.get(b)
        return cat_d.comp.get((eb, fv)) if (eb and fv) else None

    for a in cat_c.objects:
        fa = f_spec["obj_map"][a]
        for b in cat_d.objects:
            gb = g_spec["obj_map"][b]
            hom_l = cat_d.hom(fa, b)
            hom_r = cat_c.hom(a, gb)
            hom_pairs_checked += 1
            card_eq = len(hom_l) == len(hom_r)
            rt_ok = True
            for u in hom_l:
                transpose_roundtrips_checked += 1
                v = phi(a, u)
                u2 = psi(b, v) if v is not None else None
                if v in hom_r and u2 == u:
                    transpose_roundtrips_passed += 1
                else:
                    rt_ok = False
            for v in hom_r:
                transpose_roundtrips_checked += 1
                u = psi(b, v)
                v2 = phi(a, u) if u is not None else None
                if u in hom_l and v2 == v:
                    transpose_roundtrips_passed += 1
                else:
                    rt_ok = False
            if card_eq and rt_ok:
                hom_bijections_passed += 1
            else:
                errors.append(
                    f"Hom-set bijection failed for (A={a}, B={b}): "
                    f"|Hom(FA,B)|={len(hom_l)}, |Hom(A,GB)|={len(hom_r)}, roundtrip_ok={rt_ok}"
                )
            hom_cardinalities.append(
                {"A": a, "B": b, "hom_FA_B_size": len(hom_l), "hom_A_GB_size": len(hom_r)}
            )

    # Naturality of Phi_{A,B}: Phi(g o u o F(f)) == G(g) o Phi(u) o f
    # Check across all f: A' -> A in C, g: B -> B' in D, u: FA -> B in D (capped cleanly)
    if eta_ver["valid"] and eps_ver["valid"]:
        for f, (a_p, a) in cat_c.morphisms.items():
            ff = f_spec["mor_map"][f]
            fa = f_spec["obj_map"][a]
            for g, (b, b_p) in cat_d.morphisms.items():
                gg = g_spec["mor_map"][g]
                for u in cat_d.hom(fa, b):
                    transpose_naturality_checked += 1
                    u_ff = cat_d.comp[(u, ff)]
                    g_u_ff = cat_d.comp[(g, u_ff)]
                    lhs = phi(a_p, g_u_ff)
                    phi_u = phi(a, u)
                    rhs = cat_c.comp[(cat_c.comp[(gg, phi_u)], f)] if phi_u is not None else None
                    if lhs is not None and lhs == rhs:
                        transpose_naturality_passed += 1
                    else:
                        if len(errors) < 32:
                            errors.append(
                                f"Hom-bijection naturality failed for f={f}, g={g}, u={u}: {lhs} != {rhs}"
                            )

    # Induced Monad (T = GF, eta, mu_A = G(eps_{FA})) & Comonad (W = FG, eps, delta_B = F(eta_{GB}))
    monad_ok = False
    comonad_ok = False
    monad_laws = {"assoc_passed": 0, "left_unit_passed": 0, "right_unit_passed": 0, "objects": len(cat_c.objects)}
    comonad_laws = {"coassoc_passed": 0, "left_counit_passed": 0, "right_counit_passed": 0, "objects": len(cat_d.objects)}
    if not errors:
        mu = {a: g_spec["mor_map"][counit_eps[f_spec["obj_map"][a]]] for a in cat_c.objects}
        for a in cat_c.objects:
            ta = gf_spec["obj_map"][a]
            # mu_A o T(mu_A) == mu_A o mu_{T(A)}
            lhs_a = cat_c.comp[(mu[a], gf_spec["mor_map"][mu[a]])]
            rhs_a = cat_c.comp[(mu[a], mu[ta])]
            if lhs_a == rhs_a:
                monad_laws["assoc_passed"] += 1
            # mu_A o eta_{T(A)} == id_{T(A)}
            if cat_c.comp[(mu[a], unit_eta[ta])] == cat_c.identities[ta]:
                monad_laws["left_unit_passed"] += 1
            # mu_A o T(eta_A) == id_{T(A)}
            if cat_c.comp[(mu[a], gf_spec["mor_map"][unit_eta[a]])] == cat_c.identities[ta]:
                monad_laws["right_unit_passed"] += 1
        monad_ok = (
            monad_laws["assoc_passed"] == len(cat_c.objects)
            and monad_laws["left_unit_passed"] == len(cat_c.objects)
            and monad_laws["right_unit_passed"] == len(cat_c.objects)
        )

        delta = {b: f_spec["mor_map"][unit_eta[g_spec["obj_map"][b]]] for b in cat_d.objects}
        for b in cat_d.objects:
            wb = fg_spec["obj_map"][b]
            # W(delta_B) o delta_B == delta_{W(B)} o delta_B
            lhs_c = cat_d.comp[(fg_spec["mor_map"][delta[b]], delta[b])]
            rhs_c = cat_d.comp[(delta[wb], delta[b])]
            if lhs_c == rhs_c:
                comonad_laws["coassoc_passed"] += 1
            # eps_{W(B)} o delta_B == id_{W(B)}
            if cat_d.comp[(counit_eps[wb], delta[b])] == cat_d.identities[wb]:
                comonad_laws["left_counit_passed"] += 1
            # W(eps_B) o delta_B == id_{W(B)}
            if cat_d.comp[(fg_spec["mor_map"][counit_eps[b]], delta[b])] == cat_d.identities[wb]:
                comonad_laws["right_counit_passed"] += 1
        comonad_ok = (
            comonad_laws["coassoc_passed"] == len(cat_d.objects)
            and comonad_laws["left_counit_passed"] == len(cat_d.objects)
            and comonad_laws["right_counit_passed"] == len(cat_d.objects)
        )

    is_valid = (
        len(errors) == 0
        and tri1_passed == tri1_checked
        and tri2_passed == tri2_checked
        and hom_bijections_passed == hom_pairs_checked
        and transpose_naturality_passed == transpose_naturality_checked
        and monad_ok
        and comonad_ok
    )

    return {
        "name": name,
        "valid": is_valid,
        "category_C": {"name": cat_c.name, "valid": c_ver["valid"], "objects": len(cat_c.objects), "morphisms": len(cat_c.morphisms), "triples": c_ver["composable_triples_checked"]},
        "category_D": {"name": cat_d.name, "valid": d_ver["valid"], "objects": len(cat_d.objects), "morphisms": len(cat_d.morphisms), "triples": d_ver["composable_triples_checked"]},
        "functor_F_valid": f_ver["valid"],
        "functor_G_valid": g_ver["valid"],
        "unit_eta_natural": eta_ver["valid"],
        "unit_eta_squares_passed": eta_ver["naturality_squares_passed"],
        "counit_eps_natural": eps_ver["valid"],
        "counit_eps_squares_passed": eps_ver["naturality_squares_passed"],
        "triangle_1_checked": tri1_checked,
        "triangle_1_passed": tri1_passed,
        "triangle_2_checked": tri2_checked,
        "triangle_2_passed": tri2_passed,
        "hom_pairs_checked": hom_pairs_checked,
        "hom_bijections_passed": hom_bijections_passed,
        "max_hom_set_cardinality": max((h["hom_FA_B_size"] for h in hom_cardinalities), default=0),
        "transpose_roundtrips_checked": transpose_roundtrips_checked,
        "transpose_roundtrips_passed": transpose_roundtrips_passed,
        "transpose_naturality_checked": transpose_naturality_checked,
        "transpose_naturality_passed": transpose_naturality_passed,
        "induced_monad_valid": monad_ok,
        "induced_monad_laws": monad_laws,
        "induced_comonad_valid": comonad_ok,
        "induced_comonad_laws": comonad_laws,
        "hom_cardinalities": hom_cardinalities,
        "triangle_1_violations": tri1_violations,
        "triangle_2_violations": tri2_violations,
        "errors": errors[:16],
    }


# ---------------------------------------------------------------------------
# Built-in Canonical Finite Categories & Adjunction Presets
# ---------------------------------------------------------------------------
def build_walking_arrow_category() -> FiniteCategory:
    """Category 2 = (0 -> 1) whose presheaf topos is the Sierpinski topos."""
    return build_poset_category(["0", "1"], [["0", "1"]], name="WalkingArrow_2")


def build_chain_category(n: int = 3) -> FiniteCategory:
    """Finite linear order category 0 -> 1 -> ... -> n-1."""
    elems = [str(i) for i in range(n)]
    edges = [[str(i), str(i + 1)] for i in range(n - 1)]
    return build_poset_category(elems, edges, name=f"Chain_{n}")


def build_graph_index_category() -> FiniteCategory:
    """Parallel pair category G = (V ==s,t==> E) whose presheaf topos is Directed Multigraphs."""
    return FiniteCategory(
        name="GraphIndex_G",
        objects=["V", "E"],
        morphisms={
            "id_V": ("V", "V"),
            "id_E": ("E", "E"),
            "s": ("V", "E"),
            "t": ("V", "E"),
        },
        identities={"V": "id_V", "E": "id_E"},
        comp={
            ("id_V", "id_V"): "id_V",
            ("id_E", "id_E"): "id_E",
            ("s", "id_V"): "s",
            ("id_E", "s"): "s",
            ("t", "id_V"): "t",
            ("id_E", "t"): "t",
        },
    )


def build_diamond_poset_category() -> FiniteCategory:
    """Boolean diamond poset {bot, a, b, top} with bot <= a, b <= top."""
    return build_poset_category(
        ["bot", "a", "b", "top"],
        [["bot", "a"], ["bot", "b"], ["a", "top"], ["b", "top"]],
        name="DiamondLattice_B2",
    )


def build_monoid_z2_category() -> FiniteCategory:
    """Group Z/2Z as a 1-object groupoid B(Z_2)."""
    return build_monoid_category(
        ["1", "g"],
        {"1": {"1": "1", "g": "g"}, "g": {"1": "g", "g": "1"}},
        "1",
        name="Groupoid_BZ2",
    )


def build_monoid_idempotent_category() -> FiniteCategory:
    """Non-group idempotent monoid {1, e} with e*e = e as 1-object category."""
    return build_monoid_category(
        ["1", "e"],
        {"1": {"1": "1", "e": "e"}, "e": {"1": "e", "e": "e"}},
        "1",
        name="IdempotentMonoid_B2",
    )


def build_finset_12_and_finpreord_12_triple() -> dict[str, Any]:
    """Build the genuinely NON-THIN Adjoint Triple D -| U -| I between:
      - C = FinSet_{1,2}: finite sets of cardinalities 1 and 2 (2 objects, 8 morphisms)
      - D = FinPreord_{1,2}: finite preorders on 1 or 2 elements (4 objects:
        P1, P2_disc, P2_chain (0<=1), P2_indisc (0<->1); 39 monotone morphisms!).
    Produces TWO verified non-thin adjunctions:
      - Discrete -| Forgetful (D -| U) with non-invertible counit on P2_chain & P2_indisc
      - Forgetful -| Indiscrete (U -| I) with non-invertible unit on P2_disc & P2_chain
    """
    # Underlying sets: "S1" -> (0,), "S2" -> (0, 1)
    set_elems = {"S1": (0,), "S2": (0, 1)}
    c_mors: dict[str, tuple[str, str]] = {}
    c_fn: dict[str, tuple[int, ...]] = {}
    c_lookup: dict[tuple[str, str, tuple[int, ...]], str] = {}
    c_ids: dict[str, str] = {}
    for a, ea in set_elems.items():
        for b, eb in set_elems.items():
            for img in itertools.product(eb, repeat=len(ea)):
                tag = "".join(str(x) for x in img)
                mid = f"f_{a}_{b}_{tag}"
                c_mors[mid] = (a, b)
                c_fn[mid] = img
                c_lookup[(a, b, img)] = mid
                if a == b and img == ea:
                    c_ids[a] = mid
    c_comp: dict[tuple[str, str], str] = {}
    for g, (gd, gc) in c_mors.items():
        for f, (fd, fc) in c_mors.items():
            if gd == fc:
                gf_img = tuple(c_fn[g][c_fn[f][i]] for i in range(len(set_elems[fd])))
                c_comp[(g, f)] = c_lookup[(fd, gc, gf_img)]
    cat_c = FiniteCategory("FinSet_12", ["S1", "S2"], c_mors, c_ids, c_comp)

    # Preorders: relation as set of ordered pairs (x, y) meaning x <= y
    preorders: dict[str, tuple[tuple[int, ...], set[tuple[int, int]]]] = {
        "P1": ((0,), {(0, 0)}),
        "P2_disc": ((0, 1), {(0, 0), (1, 1)}),
        "P2_chain": ((0, 1), {(0, 0), (1, 1), (0, 1)}),
        "P2_indisc": ((0, 1), {(0, 0), (1, 1), (0, 1), (1, 0)}),
    }
    d_mors: dict[str, tuple[str, str]] = {}
    d_fn: dict[str, tuple[int, ...]] = {}
    d_lookup: dict[tuple[str, str, tuple[int, ...]], str] = {}
    d_ids: dict[str, str] = {}
    for a, (ea, ra) in preorders.items():
        for b, (eb, rb) in preorders.items():
            for img in itertools.product(eb, repeat=len(ea)):
                if all((img[x], img[y]) in rb for (x, y) in ra):
                    tag = "".join(str(x) for x in img)
                    mid = f"m_{a}_{b}_{tag}"
                    d_mors[mid] = (a, b)
                    d_fn[mid] = img
                    d_lookup[(a, b, img)] = mid
                    if a == b and img == ea:
                        d_ids[a] = mid
    d_comp: dict[tuple[str, str], str] = {}
    for g, (gd, gc) in d_mors.items():
        for f, (fd, fc) in d_mors.items():
            if gd == fc:
                gf_img = tuple(d_fn[g][d_fn[f][i]] for i in range(len(preorders[fd][0])))
                d_comp[(g, f)] = d_lookup[(fd, gc, gf_img)]
    cat_d = FiniteCategory("FinPreord_12", list(preorders.keys()), d_mors, d_ids, d_comp)

    # Functors D (Discrete), U (Forgetful), I (Indiscrete)
    d_obj = {"S1": "P1", "S2": "P2_disc"}
    d_mor = {m: d_lookup[(d_obj[a], d_obj[b], c_fn[m])] for m, (a, b) in c_mors.items()}
    functor_D = {"name": "Discrete_D", "variance": "covariant", "obj_map": d_obj, "mor_map": d_mor}

    u_obj = {"P1": "S1", "P2_disc": "S2", "P2_chain": "S2", "P2_indisc": "S2"}
    u_mor = {m: c_lookup[(u_obj[a], u_obj[b], d_fn[m])] for m, (a, b) in d_mors.items()}
    functor_U = {"name": "Forgetful_U", "variance": "covariant", "obj_map": u_obj, "mor_map": u_mor}

    i_obj = {"S1": "P1", "S2": "P2_indisc"}
    i_mor = {m: d_lookup[(i_obj[a], i_obj[b], c_fn[m])] for m, (a, b) in c_mors.items()}
    functor_I = {"name": "Indiscrete_I", "variance": "covariant", "obj_map": i_obj, "mor_map": i_mor}

    # Adjunction 1: D -| U
    # Unit eta1_S : S -> U(D(S)) = S is id_S
    eta_DU = {s: c_ids[s] for s in cat_c.objects}
    # Counit eps1_P : D(U(P)) -> P is identity on underlying elements (monotone from discrete to any preorder!)
    eps_DU = {p: d_lookup[(d_obj[u_obj[p]], p, preorders[p][0])] for p in cat_d.objects}

    # Adjunction 2: U -| I
    # Unit eta2_P : P -> I(U(P)) is identity on underlying elements (monotone into indiscrete!)
    eta_UI = {p: d_lookup[(p, i_obj[u_obj[p]], preorders[p][0])] for p in cat_d.objects}
    # Counit eps2_S : U(I(S)) -> S is id_S
    eps_UI = {s: c_ids[s] for s in cat_c.objects}

    return {
        "cat_C": cat_c,
        "cat_D": cat_d,
        "functor_D": functor_D,
        "functor_U": functor_U,
        "functor_I": functor_I,
        "eta_DU": eta_DU,
        "eps_DU": eps_DU,
        "eta_UI": eta_UI,
        "eps_UI": eps_UI,
    }


def build_galois_double_floor_adjunction() -> dict[str, Any]:
    """Classic Galois connection (x2) -| floor(./2) between chains {0,1,2,3} and {0..7}."""
    cat_c = build_chain_category(4)
    cat_d = build_chain_category(8)
    f_obj = {str(a): str(2 * a) for a in range(4)}
    f_mor = {
        m: (f"id_{f_obj[a]}" if a == b else f"{f_obj[a]}_to_{f_obj[b]}")
        for m, (a, b) in cat_c.morphisms.items()
    }
    g_obj = {str(b): str(b // 2) for b in range(8)}
    g_mor = {
        m: (f"id_{g_obj[a]}" if g_obj[a] == g_obj[b] else f"{g_obj[a]}_to_{g_obj[b]}")
        for m, (a, b) in cat_d.morphisms.items()
    }
    unit_eta = {str(a): f"id_{a}" for a in range(4)}
    counit_eps = {
        str(b): (f"id_{b}" if 2 * (b // 2) == b else f"{2 * (b // 2)}_to_{b}")
        for b in range(8)
    }
    return {
        "cat_C": cat_c,
        "cat_D": cat_d,
        "functor_F": {"name": "Times2", "variance": "covariant", "obj_map": f_obj, "mor_map": f_mor},
        "functor_G": {"name": "FloorDiv2", "variance": "covariant", "obj_map": g_obj, "mor_map": g_mor},
        "unit_eta": unit_eta,
        "counit_eps": counit_eps,
    }


def solve_verify_category_functor_adjunction(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Verify finite categories, functors, natural transformations, and adjunctions."""
    t0 = time.perf_counter()
    preset = params.get("preset")

    if preset is not None:
        preset_s = _as_nonempty_str(preset, "preset")
        if preset_s == "adjoint_triple_finset_finpreord":
            tr = build_finset_12_and_finpreord_12_triple()
            adj_du = verify_adjunction(
                tr["cat_C"], tr["cat_D"], tr["functor_D"], tr["functor_U"],
                tr["eta_DU"], tr["eps_DU"], name="Discrete_D -| Forgetful_U",
            )
            adj_ui = verify_adjunction(
                tr["cat_D"], tr["cat_C"], tr["functor_U"], tr["functor_I"],
                tr["eta_UI"], tr["eps_UI"], name="Forgetful_U -| Indiscrete_I",
            )
            verified = bool(adj_du["valid"] and adj_ui["valid"])
            return _finalize_result({
                "ok": True,
                "verified": verified,
                "action": "verify_category_functor_adjunction",
                "preset": preset_s,
                "adjunction_D_U": adj_du,
                "adjunction_U_I": adj_ui,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        if preset_s == "galois_double_floor":
            gal = build_galois_double_floor_adjunction()
            adj = verify_adjunction(
                gal["cat_C"], gal["cat_D"], gal["functor_F"], gal["functor_G"],
                gal["unit_eta"], gal["counit_eps"], name="Times2 -| FloorDiv2",
            )
            return _finalize_result({
                "ok": True,
                "verified": bool(adj["valid"]),
                "action": "verify_category_functor_adjunction",
                "preset": preset_s,
                "adjunction": adj,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        if preset_s == "corrupted_non_associative":
            # Construct a 1-object magma with identity e and elements {e, a, b} that violates associativity!
            # (a * a) * b = b * b = a, whereas a * (a * b) = a * a = b!
            bad_cat = build_monoid_category(
                ["e", "a", "b"],
                {
                    "e": {"e": "e", "a": "a", "b": "b"},
                    "a": {"e": "a", "a": "b", "b": "a"},
                    "b": {"e": "b", "a": "b", "b": "a"},
                },
                "e",
                name="NonAssociativeMagma",
            )
            cat_ver = verify_finite_category(bad_cat)
            return _finalize_result({
                "ok": True,
                "verified": bool(cat_ver["valid"]),
                "action": "verify_category_functor_adjunction",
                "preset": preset_s,
                "category_verification": cat_ver,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        preset_cat_map = {
            "walking_arrow": build_walking_arrow_category,
            "graph_index": build_graph_index_category,
            "diamond_poset": build_diamond_poset_category,
            "monoid_z2": build_monoid_z2_category,
            "monoid_idempotent": build_monoid_idempotent_category,
        }
        if preset_s in preset_cat_map:
            cat = preset_cat_map[preset_s]()
            cat_ver = verify_finite_category(cat)
            op_ver = verify_finite_category(build_opposite_category(cat))
            return _finalize_result({
                "ok": True,
                "verified": bool(cat_ver["valid"] and op_ver["valid"]),
                "action": "verify_category_functor_adjunction",
                "preset": preset_s,
                "category_verification": cat_ver,
                "opposite_verification": op_ver,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        raise ValueError(f"Unknown preset {preset_s!r} for verify_category_functor_adjunction")

    # Custom user-supplied verification
    out: dict[str, Any] = {"ok": True, "action": "verify_category_functor_adjunction"}
    all_ok = True

    if "adjunction" in params:
        adj_p = params["adjunction"]
        if not isinstance(adj_p, Mapping):
            raise ValueError("'adjunction' must be an object")
        cat_c = parse_finite_category(adj_p["category_C"])
        cat_d = parse_finite_category(adj_p["category_D"])
        adj_res = verify_adjunction(
            cat_c,
            cat_d,
            adj_p["F"],
            adj_p["G"],
            adj_p["unit_eta"],
            adj_p["counit_eps"],
            name=str(adj_p.get("name", "CustomAdjunction")),
        )
        out["adjunction"] = adj_res
        all_ok = all_ok and adj_res["valid"]

    elif "natural_transformation" in params:
        nt_p = params["natural_transformation"]
        src_c = parse_finite_category(params.get("source_category") or nt_p["source_category"])
        dst_c = parse_finite_category(params.get("target_category") or nt_p["target_category"])
        src_ver = verify_finite_category(src_c)
        dst_ver = verify_finite_category(dst_c)
        out["source_category_verification"] = src_ver
        out["target_category_verification"] = dst_ver
        if src_ver["valid"] and dst_ver["valid"]:
            nt_res = verify_natural_transformation(nt_p, nt_p["F"], nt_p["G"], src_c, dst_c)
            out["natural_transformation"] = nt_res
            all_ok = all_ok and nt_res["valid"]
        else:
            all_ok = False

    elif "functor" in params:
        fn_p = params["functor"]
        src_c = parse_finite_category(params.get("source_category") or fn_p["source_category"])
        dst_c = parse_finite_category(params.get("target_category") or fn_p["target_category"])
        src_ver = verify_finite_category(src_c)
        dst_ver = verify_finite_category(dst_c)
        out["source_category_verification"] = src_ver
        out["target_category_verification"] = dst_ver
        if src_ver["valid"] and dst_ver["valid"]:
            fn_res = verify_functor(fn_p, src_c, dst_c)
            out["functor_verification"] = fn_res
            all_ok = all_ok and fn_res["valid"]
        else:
            all_ok = False

    elif "category" in params:
        cat = parse_finite_category(params["category"])
        cat_ver = verify_finite_category(cat)
        out["category_verification"] = cat_ver
        all_ok = all_ok and cat_ver["valid"]
        if params.get("check_opposite", False) and cat_ver["valid"]:
            op_ver = verify_finite_category(build_opposite_category(cat))
            out["opposite_verification"] = op_ver
            all_ok = all_ok and op_ver["valid"]
    else:
        # Default canonical run: adjoint triple
        return solve_verify_category_functor_adjunction({"preset": "adjoint_triple_finset_finpreord"})

    out["verified"] = bool(all_ok)
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 2: Exact Universal Limits & Colimits (FinSet & Abstract Categories)
# ===========================================================================
def _validate_finset(raw: Any, name: str) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError(f"FinSet {name!r} must be a list of elements")
    if len(raw) > MAX_FINSET_ELEMS:
        raise ValueError(f"FinSet {name!r} exceeds maximum cardinality ({MAX_FINSET_ELEMS})")
    out: list[str] = []
    seen: set[str] = set()
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (str, int)):
            raise ValueError(f"FinSet {name!r} elements must be strings or ints, got {type(x).__name__}")
        xs = str(x)
        if xs in seen:
            raise ValueError(f"Duplicate element {xs!r} in FinSet {name!r}")
        seen.add(xs)
        out.append(xs)
    return out


def _validate_finset_map(raw: Any, dom: list[str], cod: list[str], name: str) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"FinSet morphism {name!r} must be a dict mapping domain -> codomain")
    cod_set = set(cod)
    fn: dict[str, str] = {}
    for a in dom:
        if a not in raw:
            raise ValueError(f"FinSet morphism {name!r} missing value for domain element {a!r}")
        val = str(raw[a])
        if val not in cod_set:
            raise ValueError(f"FinSet morphism {name!r}[{a!r}] = {val!r} not in codomain")
        fn[a] = val
    for k in raw:
        if str(k) not in set(dom):
            raise ValueError(f"FinSet morphism {name!r} contains unexpected domain key {k!r}")
    return fn


def _all_finset_functions(dom: list[str], cod: list[str], cap: int = MAX_FINSET_PROBE_FUNCTIONS) -> list[dict[str, str]]:
    if len(dom) == 0:
        return [{}]
    if len(cod) == 0:
        return []
    total = len(cod) ** len(dom)
    if total > cap:
        raise ValueError(f"Exhaustive function space |cod|^|dom|={total} exceeds cap {cap}")
    return [{dom[i]: vals[i] for i in range(len(dom))} for vals in itertools.product(cod, repeat=len(dom))]


def solve_finset_product(set_a: list[str], set_b: list[str], *, max_probe_size: int = 2) -> dict[str, Any]:
    """Construct exact FinSet product A x B and exhaustively verify universal property."""
    pairs = [(a, b) for a in set_a for b in set_b]
    p_elems = [f"({a},{b})" for (a, b) in pairs]
    p1 = {f"({a},{b})": a for (a, b) in pairs}
    p2 = {f"({a},{b})": b for (a, b) in pairs}

    cones_verified = 0
    unique_ok = True
    for k in range(0, max_probe_size + 1):
        xk = [f"x{i}" for i in range(k)]
        # Guard combinatorial explosion
        if (len(set_a) ** k) * (len(set_b) ** k) > 1024 or (len(p_elems) ** k if len(p_elems) > 0 else 1) > MAX_FINSET_PROBE_FUNCTIONS:
            break
        u_all = _all_finset_functions(xk, set_a)
        v_all = _all_finset_functions(xk, set_b)
        h_all = _all_finset_functions(xk, p_elems)
        for u in u_all:
            for v in v_all:
                matches = [
                    h for h in h_all
                    if all(p1[h[x]] == u[x] and p2[h[x]] == v[x] for x in xk)
                ]
                cones_verified += 1
                if len(matches) != 1:
                    unique_ok = False
    return {
        "construct": "product",
        "domain": "finset",
        "object": p_elems,
        "element_pairs": [[a, b] for (a, b) in pairs],
        "cardinality": len(p_elems),
        "p1": p1,
        "p2": p2,
        "cones_exhaustively_verified": cones_verified,
        "universal_property_verified": unique_ok,
        "verified": bool(unique_ok and len(p_elems) == len(set_a) * len(set_b)),
    }


def solve_finset_coproduct(set_a: list[str], set_b: list[str], *, max_probe_size: int = 2) -> dict[str, Any]:
    """Construct exact FinSet coproduct A + B and exhaustively verify universal property."""
    q_elems = [f"L:{a}" for a in set_a] + [f"R:{b}" for b in set_b]
    i1 = {a: f"L:{a}" for a in set_a}
    i2 = {b: f"R:{b}" for b in set_b}

    cocones_verified = 0
    unique_ok = True
    for k in range(1, max_probe_size + 2):
        yk = [f"y{i}" for i in range(k)]
        if (k ** len(q_elems)) > MAX_FINSET_PROBE_FUNCTIONS:
            break
        u_all = _all_finset_functions(set_a, yk)
        v_all = _all_finset_functions(set_b, yk)
        h_all = _all_finset_functions(q_elems, yk)
        for u in u_all:
            for v in v_all:
                matches = [
                    h for h in h_all
                    if all(h[i1[a]] == u[a] for a in set_a) and all(h[i2[b]] == v[b] for b in set_b)
                ]
                cocones_verified += 1
                if len(matches) != 1:
                    unique_ok = False
    return {
        "construct": "coproduct",
        "domain": "finset",
        "object": q_elems,
        "cardinality": len(q_elems),
        "i1": i1,
        "i2": i2,
        "cocones_exhaustively_verified": cocones_verified,
        "universal_property_verified": unique_ok,
        "verified": bool(unique_ok and len(q_elems) == len(set_a) + len(set_b)),
    }


def solve_finset_equalizer(
    set_a: list[str],
    set_b: list[str],
    f_map: dict[str, str],
    g_map: dict[str, str],
    *,
    max_probe_size: int = 2,
) -> dict[str, Any]:
    """Construct exact FinSet equalizer Eq(f, g) = {a in A : f(a) == g(a)}."""
    eq_elems = [a for a in set_a if f_map[a] == g_map[a]]
    incl = {a: a for a in eq_elems}
    commutes = all(f_map[incl[a]] == g_map[incl[a]] for a in eq_elems)

    cones_verified = 0
    unique_ok = True
    for k in range(0, max_probe_size + 1):
        xk = [f"x{i}" for i in range(k)]
        if (len(set_a) ** k) > 1024 or (len(eq_elems) ** k if len(eq_elems) > 0 else 1) > MAX_FINSET_PROBE_FUNCTIONS:
            break
        u_all = _all_finset_functions(xk, set_a)
        h_all = _all_finset_functions(xk, eq_elems)
        for u in u_all:
            if all(f_map[u[x]] == g_map[u[x]] for x in xk):
                matches = [h for h in h_all if all(incl[h[x]] == u[x] for x in xk)]
                cones_verified += 1
                if len(matches) != 1:
                    unique_ok = False
    return {
        "construct": "equalizer",
        "domain": "finset",
        "object": eq_elems,
        "cardinality": len(eq_elems),
        "inclusion": incl,
        "commutes": commutes,
        "cones_exhaustively_verified": cones_verified,
        "universal_property_verified": unique_ok,
        "verified": bool(commutes and unique_ok),
    }


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: str, y: str) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if rx < ry:
                self.parent[ry] = rx
            else:
                self.parent[rx] = ry


def solve_finset_coequalizer(
    set_a: list[str],
    set_b: list[str],
    f_map: dict[str, str],
    g_map: dict[str, str],
    *,
    max_probe_size: int = 2,
) -> dict[str, Any]:
    """Construct exact FinSet coequalizer B / ~ via Union-Find equivalence closure."""
    uf = _UnionFind(set_b)
    for a in set_a:
        uf.union(f_map[a], g_map[a])
    classes_by_root: dict[str, list[str]] = {}
    for b in set_b:
        classes_by_root.setdefault(uf.find(b), []).append(b)
    ordered_roots = sorted(classes_by_root.keys())
    q_elems = [f"q{idx}" for idx in range(len(ordered_roots))]
    root_to_q = {r: q_elems[idx] for idx, r in enumerate(ordered_roots)}
    q_map = {b: root_to_q[uf.find(b)] for b in set_b}
    commutes = all(q_map[f_map[a]] == q_map[g_map[a]] for a in set_a)

    cocones_verified = 0
    unique_ok = True
    for k in range(1, max_probe_size + 2):
        yk = [f"y{i}" for i in range(k)]
        if (k ** len(set_b)) > MAX_FINSET_PROBE_FUNCTIONS or (k ** len(q_elems)) > MAX_FINSET_PROBE_FUNCTIONS:
            break
        v_all = _all_finset_functions(set_b, yk)
        h_all = _all_finset_functions(q_elems, yk)
        for v in v_all:
            if all(v[f_map[a]] == v[g_map[a]] for a in set_a):
                matches = [h for h in h_all if all(h[q_map[b]] == v[b] for b in set_b)]
                cocones_verified += 1
                if len(matches) != 1:
                    unique_ok = False
    return {
        "construct": "coequalizer",
        "domain": "finset",
        "object": q_elems,
        "cardinality": len(q_elems),
        "equivalence_classes": {root_to_q[r]: classes_by_root[r] for r in ordered_roots},
        "quotient_map": q_map,
        "commutes": commutes,
        "cocones_exhaustively_verified": cocones_verified,
        "universal_property_verified": unique_ok,
        "verified": bool(commutes and unique_ok),
    }


def solve_finset_pullback(
    set_a: list[str],
    set_b: list[str],
    set_c: list[str],
    f_map: dict[str, str],
    g_map: dict[str, str],
    *,
    max_probe_size: int = 2,
    custom_cones: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct exact FinSet pullback (fiber product) A x_C B and verify universal property."""
    pairs = [(a, b) for a in set_a for b in set_b if f_map[a] == g_map[b]]
    p_elems = [f"({a},{b})" for (a, b) in pairs]
    pair_to_elem = {(a, b): f"({a},{b})" for (a, b) in pairs}
    p1 = {f"({a},{b})": a for (a, b) in pairs}
    p2 = {f"({a},{b})": b for (a, b) in pairs}
    commutes = all(f_map[p1[p]] == g_map[p2[p]] for p in p_elems)

    cones_verified = 0
    unique_ok = True
    probe_sizes_checked: list[int] = []
    for k in range(0, max_probe_size + 1):
        xk = [f"x{i}" for i in range(k)]
        p_space = (len(p_elems) ** k) if len(p_elems) > 0 else (1 if k == 0 else 0)
        uv_space = (len(set_a) ** k) * (len(set_b) ** k)
        if uv_space > 2_048 or p_space > MAX_FINSET_PROBE_FUNCTIONS:
            break
        probe_sizes_checked.append(k)
        u_all = _all_finset_functions(xk, set_a)
        v_all = _all_finset_functions(xk, set_b)
        h_all = _all_finset_functions(xk, p_elems)
        for u in u_all:
            for v in v_all:
                if all(f_map[u[x]] == g_map[v[x]] for x in xk):
                    matches = [
                        h for h in h_all
                        if all(p1[h[x]] == u[x] and p2[h[x]] == v[x] for x in xk)
                    ]
                    cones_verified += 1
                    if len(matches) != 1:
                        unique_ok = False

    # Verify any custom user-provided cones and return their unique mediating morphisms
    custom_results: list[dict[str, Any]] = []
    for cone in (custom_cones or []):
        cx = _validate_finset(cone["X"], "cone.X")
        cu = _validate_finset_map(cone["u"], cx, set_a, "cone.u")
        cv = _validate_finset_map(cone["v"], cx, set_b, "cone.v")
        c_comm = all(f_map[cu[x]] == g_map[cv[x]] for x in cx)
        if not c_comm:
            custom_results.append({"commutes": False, "mediating_morphism": None, "unique": False})
            continue
        med = {x: pair_to_elem[(cu[x], cv[x])] for x in cx}
        med_ok = all(p1[med[x]] == cu[x] and p2[med[x]] == cv[x] for x in cx)
        # Prove uniqueness: any h with p1(h(x))=u(x) and p2(h(x))=v(x) must equal (u(x), v(x))
        # because (p1, p2): P -> A x B is injective!
        p12_injective = len({(p1[p], p2[p]) for p in p_elems}) == len(p_elems)
        custom_results.append({
            "commutes": True,
            "mediating_morphism": med,
            "unique": bool(med_ok and p12_injective),
        })
        if not (med_ok and p12_injective):
            unique_ok = False

    return {
        "construct": "pullback",
        "domain": "finset",
        "object": p_elems,
        "element_pairs": [[a, b] for (a, b) in pairs],
        "cardinality": len(p_elems),
        "p1": p1,
        "p2": p2,
        "commutes": commutes,
        "probe_sizes_checked": probe_sizes_checked,
        "cones_exhaustively_verified": cones_verified,
        "custom_cone_mediations": custom_results,
        "universal_property_verified": unique_ok,
        "verified": bool(commutes and unique_ok),
    }


def solve_finset_pushout(
    set_c: list[str],
    set_a: list[str],
    set_b: list[str],
    f_map: dict[str, str],
    g_map: dict[str, str],
    *,
    max_probe_size: int = 2,
    custom_cocones: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct exact FinSet pushout (amalgamated sum) A +_C B via Union-Find quotient."""
    tagged = [f"L:{a}" for a in set_a] + [f"R:{b}" for b in set_b]
    uf = _UnionFind(tagged)
    for c in set_c:
        uf.union(f"L:{f_map[c]}", f"R:{g_map[c]}")

    classes_by_root: dict[str, list[str]] = {}
    for t in tagged:
        classes_by_root.setdefault(uf.find(t), []).append(t)
    ordered_roots = sorted(classes_by_root.keys())
    q_elems = [f"q{idx}" for idx in range(len(ordered_roots))]
    root_to_q = {r: q_elems[idx] for idx, r in enumerate(ordered_roots)}
    i1 = {a: root_to_q[uf.find(f"L:{a}")] for a in set_a}
    i2 = {b: root_to_q[uf.find(f"R:{b}")] for b in set_b}
    commutes = all(i1[f_map[c]] == i2[g_map[c]] for c in set_c)

    cocones_verified = 0
    unique_ok = True
    probe_codomain_sizes_checked: list[int] = []
    for k in range(1, max_probe_size + 2):
        yk = [f"y{i}" for i in range(k)]
        if (k ** len(set_a)) * (k ** len(set_b)) > 2_048 or (k ** len(q_elems)) > MAX_FINSET_PROBE_FUNCTIONS:
            break
        probe_codomain_sizes_checked.append(k)
        u_all = _all_finset_functions(set_a, yk)
        v_all = _all_finset_functions(set_b, yk)
        h_all = _all_finset_functions(q_elems, yk)
        for u in u_all:
            for v in v_all:
                if all(u[f_map[c]] == v[g_map[c]] for c in set_c):
                    matches = [
                        h for h in h_all
                        if all(h[i1[a]] == u[a] for a in set_a) and all(h[i2[b]] == v[b] for b in set_b)
                    ]
                    cocones_verified += 1
                    if len(matches) != 1:
                        unique_ok = False

    # Custom cocones
    custom_results: list[dict[str, Any]] = []
    for cc in (custom_cocones or []):
        cy = _validate_finset(cc["Y"], "cocone.Y")
        cu = _validate_finset_map(cc["u"], set_a, cy, "cocone.u")
        cv = _validate_finset_map(cc["v"], set_b, cy, "cocone.v")
        c_comm = all(cu[f_map[c]] == cv[g_map[c]] for c in set_c)
        if not c_comm:
            custom_results.append({"commutes": False, "mediating_morphism": None, "unique": False})
            continue
        med: dict[str, str] = {}
        consistent = True
        for a in set_a:
            q = i1[a]
            if q in med and med[q] != cu[a]:
                consistent = False
            med[q] = cu[a]
        for b in set_b:
            q = i2[b]
            if q in med and med[q] != cv[b]:
                consistent = False
            med[q] = cv[b]
        jointly_surj = set(med.keys()) == set(q_elems)
        custom_results.append({
            "commutes": True,
            "mediating_morphism": med if consistent else None,
            "unique": bool(consistent and jointly_surj),
        })
        if not (consistent and jointly_surj):
            unique_ok = False

    return {
        "construct": "pushout",
        "domain": "finset",
        "object": q_elems,
        "cardinality": len(q_elems),
        "equivalence_classes": {root_to_q[r]: classes_by_root[r] for r in ordered_roots},
        "i1": i1,
        "i2": i2,
        "commutes": commutes,
        "probe_codomain_sizes_checked": probe_codomain_sizes_checked,
        "cocones_exhaustively_verified": cocones_verified,
        "custom_cocone_mediations": custom_results,
        "universal_property_verified": unique_ok,
        "verified": bool(commutes and unique_ok),
    }


def solve_category_limit_or_colimit(
    cat: FiniteCategory,
    construct: str,
    *,
    obj_a: str | None = None,
    obj_b: str | None = None,
    mor_f: str | None = None,
    mor_g: str | None = None,
) -> dict[str, Any]:
    """Exhaustively search for exact universal limits/colimits in an abstract finite category C
    via exact Yoneda bijection check over 100% of objects X in C."""
    cat_ver = verify_finite_category(cat)
    if not cat_ver["valid"]:
        raise ValueError(f"Category {cat.name!r} is invalid: {cat_ver['errors'][:2]}")

    c_low = construct.strip().lower()
    solutions: list[dict[str, Any]] = []
    candidates_tested = 0
    total_cones_checked = 0

    if c_low == "product":
        if obj_a not in cat.object_set or obj_b not in cat.object_set:
            raise ValueError("Product requires valid objects 'a' and 'b'")
        cones_by_x = {
            x: [(u, v) for u in cat.hom(x, obj_a) for v in cat.hom(x, obj_b)]
            for x in cat.objects
        }
        for p in cat.objects:
            for p1 in cat.hom(p, obj_a):
                for p2 in cat.hom(p, obj_b):
                    candidates_tested += 1
                    ok = True
                    cone_sum = 0
                    for x in cat.objects:
                        hx = cat.hom(x, p)
                        target_cones = cones_by_x[x]
                        if len(hx) != len(target_cones):
                            ok = False
                            break
                        imgs = {(cat.comp[(p1, h)], cat.comp[(p2, h)]) for h in hx}
                        if imgs != set(target_cones):
                            ok = False
                            break
                        cone_sum += len(target_cones)
                    if ok:
                        total_cones_checked += cone_sum
                        solutions.append({"object": p, "p1": p1, "p2": p2, "cones_verified": cone_sum})

    elif c_low == "coproduct":
        if obj_a not in cat.object_set or obj_b not in cat.object_set:
            raise ValueError("Coproduct requires valid objects 'a' and 'b'")
        cocones_by_y = {
            y: [(u, v) for u in cat.hom(obj_a, y) for v in cat.hom(obj_b, y)]
            for y in cat.objects
        }
        for q in cat.objects:
            for i1 in cat.hom(obj_a, q):
                for i2 in cat.hom(obj_b, q):
                    candidates_tested += 1
                    ok = True
                    cc_sum = 0
                    for y in cat.objects:
                        hy = cat.hom(q, y)
                        target = cocones_by_y[y]
                        if len(hy) != len(target):
                            ok = False
                            break
                        imgs = {(cat.comp[(h, i1)], cat.comp[(h, i2)]) for h in hy}
                        if imgs != set(target):
                            ok = False
                            break
                        cc_sum += len(target)
                    if ok:
                        total_cones_checked += cc_sum
                        solutions.append({"object": q, "i1": i1, "i2": i2, "cocones_verified": cc_sum})

    elif c_low == "equalizer":
        if mor_f not in cat.morphisms or mor_g not in cat.morphisms:
            raise ValueError("Equalizer requires valid parallel morphisms 'f' and 'g'")
        if cat.morphisms[mor_f] != cat.morphisms[mor_g]:
            raise ValueError("Equalizer morphisms f and g must be parallel (same dom and cod)")
        dom_a = cat.dom(mor_f)
        cones_by_x = {
            x: [u for u in cat.hom(x, dom_a) if cat.comp[(mor_f, u)] == cat.comp[(mor_g, u)]]
            for x in cat.objects
        }
        for e_obj in cat.objects:
            for e_mor in cat.hom(e_obj, dom_a):
                if cat.comp[(mor_f, e_mor)] != cat.comp[(mor_g, e_mor)]:
                    continue
                candidates_tested += 1
                ok = True
                cone_sum = 0
                for x in cat.objects:
                    hx = cat.hom(x, e_obj)
                    target = cones_by_x[x]
                    if len(hx) != len(target):
                        ok = False
                        break
                    imgs = {cat.comp[(e_mor, h)] for h in hx}
                    if imgs != set(target):
                        ok = False
                        break
                    cone_sum += len(target)
                if ok:
                    total_cones_checked += cone_sum
                    solutions.append({"object": e_obj, "equalizer_morphism": e_mor, "cones_verified": cone_sum})

    elif c_low == "coequalizer":
        if mor_f not in cat.morphisms or mor_g not in cat.morphisms:
            raise ValueError("Coequalizer requires valid parallel morphisms 'f' and 'g'")
        if cat.morphisms[mor_f] != cat.morphisms[mor_g]:
            raise ValueError("Coequalizer morphisms f and g must be parallel (same dom and cod)")
        cod_b = cat.cod(mor_f)
        cocones_by_y = {
            y: [v for v in cat.hom(cod_b, y) if cat.comp[(v, mor_f)] == cat.comp[(v, mor_g)]]
            for y in cat.objects
        }
        for q_obj in cat.objects:
            for q_mor in cat.hom(cod_b, q_obj):
                if cat.comp[(q_mor, mor_f)] != cat.comp[(q_mor, mor_g)]:
                    continue
                candidates_tested += 1
                ok = True
                cc_sum = 0
                for y in cat.objects:
                    hy = cat.hom(q_obj, y)
                    target = cocones_by_y[y]
                    if len(hy) != len(target):
                        ok = False
                        break
                    imgs = {cat.comp[(h, q_mor)] for h in hy}
                    if imgs != set(target):
                        ok = False
                        break
                    cc_sum += len(target)
                if ok:
                    total_cones_checked += cc_sum
                    solutions.append({"object": q_obj, "coequalizer_morphism": q_mor, "cocones_verified": cc_sum})

    elif c_low == "pullback":
        if mor_f not in cat.morphisms or mor_g not in cat.morphisms:
            raise ValueError("Pullback requires valid cospan morphisms 'f' and 'g'")
        a, c1 = cat.morphisms[mor_f]
        b, c2 = cat.morphisms[mor_g]
        if c1 != c2:
            raise ValueError(f"Pullback cospan codomains must match: cod(f)={c1} != cod(g)={c2}")
        cones_by_x = {
            x: [
                (u, v)
                for u in cat.hom(x, a)
                for v in cat.hom(x, b)
                if cat.comp[(mor_f, u)] == cat.comp[(mor_g, v)]
            ]
            for x in cat.objects
        }
        for p in cat.objects:
            for p1 in cat.hom(p, a):
                for p2 in cat.hom(p, b):
                    if cat.comp[(mor_f, p1)] != cat.comp[(mor_g, p2)]:
                        continue
                    candidates_tested += 1
                    ok = True
                    cone_sum = 0
                    for x in cat.objects:
                        hx = cat.hom(x, p)
                        target = cones_by_x[x]
                        if len(hx) != len(target):
                            ok = False
                            break
                        imgs = {(cat.comp[(p1, h)], cat.comp[(p2, h)]) for h in hx}
                        if imgs != set(target):
                            ok = False
                            break
                        cone_sum += len(target)
                    if ok:
                        total_cones_checked += cone_sum
                        solutions.append({"object": p, "p1": p1, "p2": p2, "cones_verified": cone_sum})

    elif c_low == "pushout":
        if mor_f not in cat.morphisms or mor_g not in cat.morphisms:
            raise ValueError("Pushout requires valid span morphisms 'f' and 'g'")
        c1, a = cat.morphisms[mor_f]
        c2, b = cat.morphisms[mor_g]
        if c1 != c2:
            raise ValueError(f"Pushout span domains must match: dom(f)={c1} != dom(g)={c2}")
        cocones_by_y = {
            y: [
                (u, v)
                for u in cat.hom(a, y)
                for v in cat.hom(b, y)
                if cat.comp[(u, mor_f)] == cat.comp[(v, mor_g)]
            ]
            for y in cat.objects
        }
        for q in cat.objects:
            for i1 in cat.hom(a, q):
                for i2 in cat.hom(b, q):
                    if cat.comp[(i1, mor_f)] != cat.comp[(i2, mor_g)]:
                        continue
                    candidates_tested += 1
                    ok = True
                    cc_sum = 0
                    for y in cat.objects:
                        hy = cat.hom(q, y)
                        target = cocones_by_y[y]
                        if len(hy) != len(target):
                            ok = False
                            break
                        imgs = {(cat.comp[(h, i1)], cat.comp[(h, i2)]) for h in hy}
                        if imgs != set(target):
                            ok = False
                            break
                        cc_sum += len(target)
                    if ok:
                        total_cones_checked += cc_sum
                        solutions.append({"object": q, "i1": i1, "i2": i2, "cocones_verified": cc_sum})
    else:
        raise ValueError(
            f"Unsupported construct {construct!r}; choose from product, coproduct, equalizer, coequalizer, pullback, pushout"
        )

    # Verify uniqueness up to unique isomorphism across all found solutions
    unique_up_to_iso = True
    if len(solutions) > 1:
        isos = set(cat_ver["isomorphisms"])
        for s1, s2 in itertools.combinations(solutions, 2):
            o1, o2 = s1["object"], s2["object"]
            if c_low in ("product", "pullback"):
                meds = [
                    h for h in cat.hom(o1, o2)
                    if cat.comp[(s2["p1"], h)] == s1["p1"] and cat.comp[(s2["p2"], h)] == s1["p2"]
                ]
            elif c_low in ("coproduct", "pushout"):
                meds = [
                    h for h in cat.hom(o1, o2)
                    if cat.comp[(h, s1["i1"])] == s2["i1"] and cat.comp[(h, s1["i2"])] == s2["i2"]
                ]
            elif c_low == "equalizer":
                meds = [
                    h for h in cat.hom(o1, o2)
                    if cat.comp[(s2["equalizer_morphism"], h)] == s1["equalizer_morphism"]
                ]
            else:
                meds = [
                    h for h in cat.hom(o1, o2)
                    if cat.comp[(h, s1["coequalizer_morphism"])] == s2["coequalizer_morphism"]
                ]
            if len(meds) != 1 or meds[0] not in isos:
                unique_up_to_iso = False

    return {
        "construct": c_low,
        "domain": "finite_category",
        "category": cat.name,
        "exists": len(solutions) > 0,
        "solution_count": len(solutions),
        "primary_solution": solutions[0] if solutions else None,
        "all_solutions": solutions,
        "candidates_tested": candidates_tested,
        "total_cones_or_cocones_checked": total_cones_checked,
        "unique_up_to_unique_iso": unique_up_to_iso,
        "verified": bool(len(solutions) > 0 and unique_up_to_iso),
    }


def verify_finset_pullback_pasting() -> dict[str, Any]:
    """Verify the Pullback Pasting Lemma in FinSet:
    Given D --g--> F <--h-- E, right pullback B = D x_F E (p1: B->D, p2: B->E),
    and left pullback A = C x_D B for C --f--> D (q1: A->C, q2: A->B),
    prove the pasted outer square A --q1--> C, A --(p2 o q2)--> E is isomorphic to C x_F E!
    """
    set_c = ["c0", "c1", "c2"]
    set_d = ["d0", "d1"]
    set_e = ["e0", "e1", "e2"]
    set_f = ["f0", "f1"]
    f_cd = {"c0": "d0", "c1": "d0", "c2": "d1"}
    g_df = {"d0": "f0", "d1": "f1"}
    h_ef = {"e0": "f0", "e1": "f0", "e2": "f1"}

    pb_right = solve_finset_pullback(set_d, set_e, set_f, g_df, h_ef, max_probe_size=1)
    pb_left = solve_finset_pullback(set_c, pb_right["object"], set_d, f_cd, pb_right["p1"], max_probe_size=1)
    g_of_f = {c: g_df[f_cd[c]] for c in set_c}
    pb_outer = solve_finset_pullback(set_c, set_e, set_f, g_of_f, h_ef, max_probe_size=1)

    # Canonical comparison map A -> C x_F E sending a -> (q1(a), p2(q2(a)))
    comp_map: dict[str, str] = {}
    for a in pb_left["object"]:
        c_val = pb_left["p1"][a]
        b_val = pb_left["p2"][a]
        e_val = pb_right["p2"][b_val]
        comp_map[a] = f"({c_val},{e_val})"
    is_bijection = (
        len(comp_map) == len(pb_outer["object"])
        and set(comp_map.values()) == set(pb_outer["object"])
    )
    return {
        "right_pullback_card": pb_right["cardinality"],
        "left_pullback_card": pb_left["cardinality"],
        "outer_pullback_card": pb_outer["cardinality"],
        "canonical_comparison_bijection": is_bijection,
        "verified": bool(pb_right["verified"] and pb_left["verified"] and pb_outer["verified"] and is_bijection),
    }


def solve_compute_limits_pullback_pushout(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Compute and verify Products, Coproducts, Equalizers, Coequalizers, Pullbacks & Pushouts."""
    t0 = time.perf_counter()
    preset = params.get("preset")
    max_probe = _as_int(params.get("max_probe_size", 2), "max_probe_size", min_val=0, max_val=3)

    if preset is not None:
        ps = _as_nonempty_str(preset, "preset")
        if ps == "finset_suite":
            # Non-trivial pullback: A={a0,a1,a2}, B={b0,b1,b2}, C={c0,c1}
            pb = solve_finset_pullback(
                ["a0", "a1", "a2"],
                ["b0", "b1", "b2"],
                ["c0", "c1"],
                {"a0": "c0", "a1": "c0", "a2": "c1"},
                {"b0": "c0", "b1": "c1", "b2": "c1"},
                max_probe_size=max_probe,
                custom_cones=[
                    {
                        "X": ["t0", "t1"],
                        "u": {"t0": "a1", "t1": "a2"},
                        "v": {"t0": "b0", "t1": "b2"},
                    }
                ],
            )
            # Non-trivial pushout gluing two triangles along a shared 2-point span
            po = solve_finset_pushout(
                ["c0", "c1"],
                ["a0", "a1", "a2"],
                ["b0", "b1", "b2"],
                {"c0": "a0", "c1": "a1"},
                {"c0": "b0", "c1": "b0"},
                max_probe_size=max_probe,
                custom_cocones=[
                    {
                        "Y": ["y0", "y1"],
                        "u": {"a0": "y0", "a1": "y0", "a2": "y1"},
                        "v": {"b0": "y0", "b1": "y1", "b2": "y0"},
                    }
                ],
            )
            prod = solve_finset_product(["a0", "a1"], ["b0", "b1", "b2"], max_probe_size=max_probe)
            coprod = solve_finset_coproduct(["a0", "a1"], ["b0", "b1"], max_probe_size=max_probe)
            eq = solve_finset_equalizer(
                ["a0", "a1", "a2", "a3"],
                ["b0", "b1"],
                {"a0": "b0", "a1": "b1", "a2": "b0", "a3": "b1"},
                {"a0": "b0", "a1": "b0", "a2": "b0", "a3": "b1"},
                max_probe_size=max_probe,
            )
            coeq = solve_finset_coequalizer(
                ["a0", "a1"],
                ["b0", "b1", "b2", "b3"],
                {"a0": "b0", "a1": "b1"},
                {"a0": "b1", "a1": "b2"},
                max_probe_size=max_probe,
            )
            pasting = verify_finset_pullback_pasting()
            all_ok = all(x["verified"] for x in (pb, po, prod, coprod, eq, coeq, pasting))
            return _finalize_result({
                "ok": True,
                "verified": all_ok,
                "action": "compute_limits_pullback_pushout",
                "preset": ps,
                "pullback": pb,
                "pushout": po,
                "product": prod,
                "coproduct": coprod,
                "equalizer": eq,
                "coequalizer": coeq,
                "pullback_pasting": pasting,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        if ps == "category_boolean_lattice_pullback_pushout":
            cat = build_diamond_poset_category()
            pb = solve_category_limit_or_colimit(cat, "pullback", mor_f="a_to_top", mor_g="b_to_top")
            po = solve_category_limit_or_colimit(cat, "pushout", mor_f="bot_to_a", mor_g="bot_to_b")
            prod = solve_category_limit_or_colimit(cat, "product", obj_a="a", obj_b="b")
            coprod = solve_category_limit_or_colimit(cat, "coproduct", obj_a="a", obj_b="b")
            all_ok = all(x["verified"] for x in (pb, po, prod, coprod))
            return _finalize_result({
                "ok": True,
                "verified": all_ok,
                "action": "compute_limits_pullback_pushout",
                "preset": ps,
                "pullback": pb,
                "pushout": po,
                "product": prod,
                "coproduct": coprod,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        if ps == "category_finpreord_pullback":
            # In non-thin FinPreord_12: pullback of P2_chain -> P1 <- P1 is P2_chain!
            tr = build_finset_12_and_finpreord_12_triple()
            cat_d = tr["cat_D"]
            pb = solve_category_limit_or_colimit(
                cat_d, "pullback", mor_f="m_P2_chain_P1_00", mor_g="m_P1_P1_0"
            )
            # And equalizer of constant 0 and id on P2_chain is P1!
            eq = solve_category_limit_or_colimit(
                cat_d, "equalizer", mor_f="m_P2_chain_P2_chain_00", mor_g="m_P2_chain_P2_chain_01"
            )
            return _finalize_result({
                "ok": True,
                "verified": bool(pb["verified"] and eq["verified"]),
                "action": "compute_limits_pullback_pushout",
                "preset": ps,
                "pullback": pb,
                "equalizer": eq,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            })
        raise ValueError(f"Unknown preset {ps!r} for compute_limits_pullback_pushout")

    domain = str(params.get("domain", "finset")).strip().lower()
    construct = str(params.get("construct", "")).strip().lower()
    if not construct:
        return solve_compute_limits_pullback_pushout({"preset": "finset_suite", "max_probe_size": max_probe})

    if domain == "finset":
        sets = params.get("sets")
        mors = params.get("morphisms", {})
        if not isinstance(sets, Mapping):
            raise ValueError("FinSet limit/colimit requires 'sets' dict")
        if construct == "product":
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            res = solve_finset_product(sa, sb, max_probe_size=max_probe)
        elif construct == "coproduct":
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            res = solve_finset_coproduct(sa, sb, max_probe_size=max_probe)
        elif construct == "equalizer":
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            fm = _validate_finset_map(mors["f"], sa, sb, "f")
            gm = _validate_finset_map(mors["g"], sa, sb, "g")
            res = solve_finset_equalizer(sa, sb, fm, gm, max_probe_size=max_probe)
        elif construct == "coequalizer":
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            fm = _validate_finset_map(mors["f"], sa, sb, "f")
            gm = _validate_finset_map(mors["g"], sa, sb, "g")
            res = solve_finset_coequalizer(sa, sb, fm, gm, max_probe_size=max_probe)
        elif construct == "pullback":
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            sc = _validate_finset(sets["C"], "C")
            fm = _validate_finset_map(mors["f"], sa, sc, "f")
            gm = _validate_finset_map(mors["g"], sb, sc, "g")
            res = solve_finset_pullback(
                sa, sb, sc, fm, gm, max_probe_size=max_probe, custom_cones=params.get("custom_cones")
            )
        elif construct == "pushout":
            sc = _validate_finset(sets["C"], "C")
            sa = _validate_finset(sets["A"], "A")
            sb = _validate_finset(sets["B"], "B")
            fm = _validate_finset_map(mors["f"], sc, sa, "f")
            gm = _validate_finset_map(mors["g"], sc, sb, "g")
            res = solve_finset_pushout(
                sc, sa, sb, fm, gm, max_probe_size=max_probe, custom_cocones=params.get("custom_cocones")
            )
        else:
            raise ValueError(f"Unsupported FinSet construct {construct!r}")
    elif domain in ("finite_category", "category"):
        cat = parse_finite_category(params["category"])
        objs = params.get("objects", {})
        res = solve_category_limit_or_colimit(
            cat,
            construct,
            obj_a=objs.get("a") if isinstance(objs, Mapping) else None,
            obj_b=objs.get("b") if isinstance(objs, Mapping) else None,
            mor_f=params.get("f"),
            mor_g=params.get("g"),
        )
    else:
        raise ValueError(f"Unsupported domain {domain!r}; use 'finset' or 'finite_category'")

    return _finalize_result({
        "ok": True,
        "verified": bool(res["verified"]),
        "action": "compute_limits_pullback_pushout",
        "result": res,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    })


# ===========================================================================
# ENGINE 3: Presheaf Topos Subobject Classifier (Omega) & Heyting Algebra
# ===========================================================================
def _is_valid_sieve(cat: FiniteCategory, obj: str, subset: frozenset[str]) -> bool:
    """Direct right-ideal closure check: f in S and dom(f)==cod(g) => f o g in S."""
    for f in subset:
        if cat.cod(f) != obj:
            return False
        fd = cat.dom(f)
        for g in cat.into(fd):
            if cat.comp[(f, g)] not in subset:
                return False
    return True


def enumerate_sieves_on_object(
    cat: FiniteCategory,
    obj: str,
    *,
    max_sieves: int = MAX_SIEVES_PER_OBJECT,
) -> tuple[list[frozenset[str]], bool]:
    """Enumerate 100% of sieves on `obj` via exact condensation-poset order-ideal backtracking,
    cross-checked directly against the right-ideal closure definition (and brute-force for |Into|<=12)."""
    into_c = sorted(cat.into(obj))
    # Precompute principal sieve <f> = {f o g : cod(g) == dom(f)} for every f in Into(c)
    principal: dict[str, frozenset[str]] = {}
    for f in into_c:
        fd = cat.dom(f)
        principal[f] = frozenset(cat.comp[(f, g)] for g in cat.into(fd))

    # Group morphisms with identical principal sieve (SCCs of the precomposition preorder!)
    scc_map: dict[frozenset[str], list[str]] = {}
    for f in into_c:
        scc_map.setdefault(principal[f], []).append(f)

    # Sort SCCs by ascending principal-sieve cardinality (topological order!)
    scc_principals = sorted(scc_map.keys(), key=lambda s: (len(s), sorted(s)))
    num_sccs = len(scc_principals)
    scc_members = [frozenset(scc_map[p]) for p in scc_principals]
    # For each SCC i, required_lower[i] = indices j < i that MUST be included whenever i is included
    required_lower: list[list[int]] = []
    for i in range(num_sccs):
        pi = scc_principals[i]
        req = [j for j in range(i) if scc_members[j].issubset(pi)]
        required_lower.append(req)

    # Exact backtracking over order ideals of the condensation poset
    sieves_found: list[frozenset[str]] = []

    def backtrack(idx: int, chosen_mask: int, cur_set: frozenset[str]) -> None:
        if len(sieves_found) > max_sieves:
            raise ValueError(
                f"Sieve count on object {obj!r} exceeded safe cap ({max_sieves})"
            )
        if idx == num_sccs:
            sieves_found.append(cur_set)
            return
        # Branch 1: exclude SCC idx
        backtrack(idx + 1, chosen_mask, cur_set)
        # Branch 2: include SCC idx ONLY if all required lower SCCs are already included!
        if all((chosen_mask >> j) & 1 for j in required_lower[idx]):
            backtrack(idx + 1, chosen_mask | (1 << idx), cur_set | scc_members[idx])

    backtrack(0, 0, frozenset())

    # Sort deterministically by (len, sorted elements)
    sieves_sorted = sorted(set(sieves_found), key=lambda s: (len(s), sorted(s)))

    # Direct right-ideal check on 100% of enumerated sieves
    all_closed = all(_is_valid_sieve(cat, obj, s) for s in sieves_sorted)

    # Independent brute-force cross-check whenever |Into(c)| <= 12
    brute_match = True
    if len(into_c) <= 12:
        brute_sieves: set[frozenset[str]] = set()
        for r in range(len(into_c) + 1):
            for comb in itertools.combinations(into_c, r):
                cand = frozenset(comb)
                if _is_valid_sieve(cat, obj, cand):
                    brute_sieves.add(cand)
        brute_match = brute_sieves == set(sieves_sorted)

    return sieves_sorted, bool(all_closed and brute_match)


def _sieve_pullback(cat: FiniteCategory, u: str, sieve: frozenset[str]) -> frozenset[str]:
    """Pullback u*(S) = {h in Into(dom(u)) : u o h in S}."""
    c_prime = cat.dom(u)
    return frozenset(h for h in cat.into(c_prime) if cat.comp[(u, h)] in sieve)


def _sieve_implication(
    cat: FiniteCategory,
    obj: str,
    s_a: frozenset[str],
    s_b: frozenset[str],
) -> frozenset[str]:
    """Exact presheaf Heyting implication on Omega(obj):
    S_A => S_B = {f in Into(obj) : forall g composable with f, (f o g in S_A => f o g in S_B)}."""
    res: set[str] = set()
    for f in cat.into(obj):
        fd = cat.dom(f)
        ok = True
        for g in cat.into(fd):
            fg = cat.comp[(f, g)]
            if fg in s_a and fg not in s_b:
                ok = False
                break
        if ok:
            res.add(f)
    return frozenset(res)


def verify_heyting_algebra_exact(
    labels: list[str],
    leq: Callable[[int, int], bool],
    meet_idx: list[list[int]],
    join_idx: list[list[int]],
    imp_idx: list[list[int]],
    bot_i: int,
    top_i: int,
    *,
    algebra_name: str = "HeytingAlgebra",
) -> dict[str, Any]:
    """Exhaustively verify all Heyting Algebra axioms, intuitionistic tautologies,
    Lawvere-Tierney double-negation topology, and extract constructive non-Boolean witnesses."""
    n = len(labels)
    if n == 0 or n > MAX_HEYTING_TRIPLE_ELEMENTS:
        raise ValueError(
            f"Heyting algebra {algebra_name!r} cardinality {n} outside [1, {MAX_HEYTING_TRIPLE_ELEMENTS}]"
        )

    # 1. Partial order axioms
    po_ok = True
    for a in range(n):
        if not leq(a, a):
            po_ok = False
        for b in range(n):
            if leq(a, b) and leq(b, a) and a != b:
                po_ok = False
            for c in range(n):
                if leq(a, b) and leq(b, c) and not leq(a, c):
                    po_ok = False

    # 2. Bounded lattice axioms (bot, top, exact GLB for meet, exact LUB for join)
    bounded_ok = all(leq(bot_i, a) and leq(a, top_i) for a in range(n))
    lattice_ok = True
    for a in range(n):
        for b in range(n):
            m = meet_idx[a][b]
            j = join_idx[a][b]
            if not (leq(m, a) and leq(m, b)):
                lattice_ok = False
            if not (leq(a, j) and leq(b, j)):
                lattice_ok = False
            for x in range(n):
                if leq(x, a) and leq(x, b) and not leq(x, m):
                    lattice_ok = False
                if leq(a, x) and leq(b, x) and not leq(j, x):
                    lattice_ok = False

    # 3. Distributivity & Exact Heyting Implication Adjunction across 100% of triples
    dist_checked = 0
    dist_passed = 0
    heyting_adj_checked = 0
    heyting_adj_passed = 0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                dist_checked += 1
                lhs1 = meet_idx[a][join_idx[b][c]]
                rhs1 = join_idx[meet_idx[a][b]][meet_idx[a][c]]
                lhs2 = join_idx[a][meet_idx[b][c]]
                rhs2 = meet_idx[join_idx[a][b]][join_idx[a][c]]
                if lhs1 == rhs1 and lhs2 == rhs2:
                    dist_passed += 1

                # Heyting adjunction: (a ^ c) <= b  <=>  c <= (a => b)
                heyting_adj_checked += 1
                if leq(meet_idx[a][c], b) == leq(c, imp_idx[a][b]):
                    heyting_adj_passed += 1

    # 4. Intuitionistic negation ~p = (p => bot) & intuitionistic tautologies
    neg = [imp_idx[a][bot_i] for a in range(n)]
    dneg = [neg[neg[a]] for a in range(n)]
    tneg = [neg[dneg[a]] for a in range(n)]

    non_contradiction_ok = all(meet_idx[a][neg[a]] == bot_i for a in range(n))
    dne_intro_ok = all(leq(a, dneg[a]) for a in range(n))
    brouwer_triple_neg_ok = all(tneg[a] == neg[a] for a in range(n))
    glivenko_lem_ok = all(dneg[join_idx[a][neg[a]]] == top_i for a in range(n))
    demorgan_1_ok = all(
        neg[join_idx[a][b]] == meet_idx[neg[a]][neg[b]]
        for a in range(n)
        for b in range(n)
    )
    contraposition_ok = all(
        leq(imp_idx[a][b], imp_idx[neg[b]][neg[a]])
        for a in range(n)
        for b in range(n)
    )

    # 5. Lawvere-Tierney double-negation topology j(p) = ~~p and Boolean sheaf subalgebra Fix(~~)
    lt_preserves_top = dneg[top_i] == top_i
    lt_idempotent = all(dneg[dneg[a]] == dneg[a] for a in range(n))
    lt_preserves_meet = all(
        dneg[meet_idx[a][b]] == meet_idx[dneg[a]][dneg[b]]
        for a in range(n)
        for b in range(n)
    )
    lt_topology_ok = bool(lt_preserves_top and lt_idempotent and lt_preserves_meet)
    regular_indices = [a for a in range(n) if dneg[a] == a]
    # On Fix(~~), Boolean join is a v_j b = ~~(a v b) and ~a stays in Fix(~~); check a v_j ~a == top
    sheaf_fix_is_boolean = all(
        dneg[join_idx[a][neg[a]]] == top_i and neg[a] in regular_indices
        for a in regular_indices
    )

    # 6. Constructive Non-Boolean Intuitionistic Witnesses!
    dne_failure_witnesses: list[dict[str, Any]] = []
    lem_failure_witnesses: list[dict[str, Any]] = []
    demorgan_2_failure_witnesses: list[dict[str, Any]] = []

    for a in range(n):
        if dneg[a] != a:
            dne_failure_witnesses.append({
                "p": labels[a],
                "neg_p": labels[neg[a]],
                "double_neg_p": labels[dneg[a]],
                "p_or_neg_p": labels[join_idx[a][neg[a]]],
            })
        if join_idx[a][neg[a]] != top_i:
            lem_failure_witnesses.append({
                "p": labels[a],
                "neg_p": labels[neg[a]],
                "p_or_neg_p": labels[join_idx[a][neg[a]]],
                "top": labels[top_i],
            })
    for a in range(n):
        for b in range(a + 1, n):
            lhs = neg[meet_idx[a][b]]
            rhs = join_idx[neg[a]][neg[b]]
            if lhs != rhs and len(demorgan_2_failure_witnesses) < 8:
                demorgan_2_failure_witnesses.append({
                    "p": labels[a],
                    "q": labels[b],
                    "neg_p_and_q": labels[lhs],
                    "neg_p_or_neg_q": labels[rhs],
                })

    is_boolean = len(dne_failure_witnesses) == 0 and len(lem_failure_witnesses) == 0
    all_heyting_axioms_ok = bool(
        po_ok
        and bounded_ok
        and lattice_ok
        and dist_passed == dist_checked
        and heyting_adj_passed == heyting_adj_checked
        and non_contradiction_ok
        and dne_intro_ok
        and brouwer_triple_neg_ok
        and glivenko_lem_ok
        and demorgan_1_ok
        and contraposition_ok
        and lt_topology_ok
        and sheaf_fix_is_boolean
    )

    return {
        "algebra_name": algebra_name,
        "cardinality": n,
        "bot": labels[bot_i],
        "top": labels[top_i],
        "heyting_axioms_verified": all_heyting_axioms_ok,
        "partial_order_ok": po_ok,
        "bounded_lattice_ok": bool(bounded_ok and lattice_ok),
        "distributivity_triples_checked": dist_checked,
        "distributivity_triples_passed": dist_passed,
        "heyting_adjunction_triples_checked": heyting_adj_checked,
        "heyting_adjunction_triples_passed": heyting_adj_passed,
        "intuitionistic_tautologies": {
            "non_contradiction": non_contradiction_ok,
            "double_neg_intro": dne_intro_ok,
            "brouwer_triple_neg": brouwer_triple_neg_ok,
            "glivenko_double_neg_lem": glivenko_lem_ok,
            "demorgan_1_holds": demorgan_1_ok,
            "contraposition_holds": contraposition_ok,
        },
        "lawvere_tierney_double_negation": {
            "verified": lt_topology_ok,
            "regular_elements_count": len(regular_indices),
            "regular_elements": [labels[i] for i in regular_indices],
            "sheaf_fix_is_boolean": sheaf_fix_is_boolean,
        },
        "is_boolean": is_boolean,
        "is_strictly_intuitionistic": not is_boolean,
        "dne_failure_count": len(dne_failure_witnesses),
        "lem_failure_count": len(lem_failure_witnesses),
        "demorgan_2_failure_count": len(demorgan_2_failure_witnesses),
        "dne_failure_witnesses": dne_failure_witnesses,
        "lem_failure_witnesses": lem_failure_witnesses,
        "demorgan_2_failure_witnesses": demorgan_2_failure_witnesses,
    }


def _format_sieve(s: frozenset[str]) -> str:
    if not s:
        return "{}"
    return "{" + ",".join(sorted(s)) + "}"


def construct_presheaf_topos_omega(
    cat: FiniteCategory,
    *,
    max_sieves: int = MAX_SIEVES_PER_OBJECT,
    verify_global_sub1: bool = True,
) -> dict[str, Any]:
    """Construct the exact Presheaf Topos Set^(C^op) Subobject Classifier Omega,
    verify contravariant functoriality, global truth naturality, Subobject Classification
    Theorem on representables, local Heyting algebras Omega(c), and global Sub(1)."""
    cat_ver = verify_finite_category(cat)
    if not cat_ver["valid"]:
        raise ValueError(f"Base site category {cat.name!r} failed category axioms: {cat_ver['errors'][:2]}")

    omega_sieves: dict[str, list[frozenset[str]]] = {}
    omega_idx: dict[str, dict[frozenset[str], int]] = {}
    sieve_enum_ok = True
    for c in cat.objects:
        sieves_c, ok_c = enumerate_sieves_on_object(cat, c, max_sieves=max_sieves)
        omega_sieves[c] = sieves_c
        omega_idx[c] = {s: i for i, s in enumerate(sieves_c)}
        sieve_enum_ok = sieve_enum_ok and ok_c

    # 1. Verify contravariant presheaf action Omega(u) = u*: Omega(cod(u)) -> Omega(dom(u))
    pullback_closed_ok = True
    id_action_checked = 0
    id_action_passed = 0
    comp_action_checked = 0
    comp_action_passed = 0
    true_natural_ok = True

    pullback_cache: dict[tuple[str, frozenset[str]], frozenset[str]] = {}
    for u, (c_prime, c) in cat.morphisms.items():
        for s in omega_sieves[c]:
            pb = _sieve_pullback(cat, u, s)
            pullback_cache[(u, s)] = pb
            if pb not in omega_idx[c_prime]:
                pullback_closed_ok = False
        # Global truth element true_c = Into(c)
        t_c = frozenset(cat.into(c))
        t_cp = frozenset(cat.into(c_prime))
        if pullback_cache[(u, t_c)] != t_cp:
            true_natural_ok = False

    for c in cat.objects:
        id_c = cat.identities[c]
        for s in omega_sieves[c]:
            id_action_checked += 1
            if pullback_cache[(id_c, s)] == s:
                id_action_passed += 1

    for (u, v), uv in cat.comp.items():
        c = cat.cod(u)
        for s in omega_sieves[c]:
            comp_action_checked += 1
            lhs = pullback_cache[(uv, s)]
            rhs = pullback_cache[(v, pullback_cache[(u, s)])]
            if lhs == rhs:
                comp_action_passed += 1

    omega_functorial = bool(
        sieve_enum_ok
        and pullback_closed_ok
        and true_natural_ok
        and id_action_passed == id_action_checked
        and comp_action_passed == comp_action_checked
    )

    # 2. Verify Subobject Classification Theorem on ALL subpresheaves (= sieves!) of representables y(c)
    # For each c and each sieve U in Omega(c), y(c)(d) = Hom(d, c), U(d) = {f in U : dom(f) == d}.
    # Characteristic morphism (chi_U)_d(f) = {g: e->d | f o g in U} = f*(U) in Omega(d)!
    # Verify: (a) chi_U is natural, (b) pullback of true along chi_U equals U at every object d!
    subobj_class_checked = 0
    subobj_class_passed = 0
    for c in cat.objects:
        for u_sieve in omega_sieves[c]:
            subobj_class_checked += 1
            nat_ok = True
            pb_eq_ok = True
            for d in cat.objects:
                t_d = frozenset(cat.into(d))
                for f in cat.hom(d, c):
                    chi_f = pullback_cache[(f, u_sieve)]
                    if chi_f not in omega_idx[d]:
                        nat_ok = False
                    # Pullback condition: chi_d(f) == true_d <=> f in U
                    if (chi_f == t_d) != (f in u_sieve):
                        pb_eq_ok = False
                    # Naturality along every h: e -> d: h*(chi_d(f)) == chi_e(f o h)
                    for h in cat.into(d):
                        fh = cat.comp[(f, h)]
                        if pullback_cache[(h, chi_f)] != pullback_cache[(fh, u_sieve)]:
                            nat_ok = False
            if nat_ok and pb_eq_ok:
                subobj_class_passed += 1

    # 3. Verify complete Heyting algebra on EVERY local Omega(c)
    local_heyting: dict[str, dict[str, Any]] = {}
    all_local_heyting_ok = True
    non_boolean_witnesses: list[dict[str, Any]] = []

    for c in cat.objects:
        sieves_c = omega_sieves[c]
        idx_c = omega_idx[c]
        m = len(sieves_c)
        labels_c = [_format_sieve(s) for s in sieves_c]
        bot_i = idx_c[frozenset()]
        top_i = idx_c[frozenset(cat.into(c))]

        meet_mat = [[idx_c[sieves_c[i] & sieves_c[j]] for j in range(m)] for i in range(m)]
        join_mat = [[idx_c[sieves_c[i] | sieves_c[j]] for j in range(m)] for i in range(m)]
        imp_mat = [[idx_c[_sieve_implication(cat, c, sieves_c[i], sieves_c[j])] for j in range(m)] for i in range(m)]

        h_res = verify_heyting_algebra_exact(
            labels_c,
            lambda i, j, sc=sieves_c: sc[i].issubset(sc[j]),
            meet_mat,
            join_mat,
            imp_mat,
            bot_i,
            top_i,
            algebra_name=f"Omega({c})",
        )
        local_heyting[c] = h_res
        if not h_res["heyting_axioms_verified"]:
            all_local_heyting_ok = False
        for w in h_res["dne_failure_witnesses"]:
            non_boolean_witnesses.append({"object": c, "kind": "double_negation_elimination_failure", **w})

    # 4. Global subobject Heyting algebra Sub(1) = Hom(1, Omega)
    # Elements are natural families sigma = (sigma_c in Omega(c)) with u*(sigma_c) == sigma_{c'}
    # Equivalently, each global subobject corresponds 1-to-1 to a downward-closed subset U of Ob(C)
    # where u: c' -> c and c in U => c' in U, with sigma_c = {f in Into(c) : dom(f) in U}!
    global_sub1_res: dict[str, Any] | None = None
    global_sub1_ok = True
    if verify_global_sub1 and len(cat.objects) <= 12:
        # Build condensation of Ob(C) under morphisms (c' <= c iff Hom(c', c) != empty)
        reach: dict[str, set[str]] = {c: {c} for c in cat.objects}
        for _, (cp, c) in cat.morphisms.items():
            reach[c].add(cp)
        for k in cat.objects:
            for i in cat.objects:
                if k in reach[i]:
                    reach[i].update(reach[k])

        # Enumerate all downward-closed subsets of objects (subobjects of terminal presheaf 1)
        sub1_sets: list[frozenset[str]] = []
        objs_sorted = sorted(cat.objects)
        for r in range(len(objs_sorted) + 1):
            for comb in itertools.combinations(objs_sorted, r):
                cand = frozenset(comb)
                if all(reach[c].issubset(cand) for c in cand):
                    sub1_sets.append(cand)
        sub1_sets = sorted(set(sub1_sets), key=lambda s: (len(s), sorted(s)))

        if len(sub1_sets) <= MAX_HEYTING_TRIPLE_ELEMENTS:
            # Verify 1-to-1 naturality bijection with Hom(1, Omega)
            sub1_sections: list[dict[str, frozenset[str]]] = []
            sec_nat_ok = True
            for u_objs in sub1_sets:
                sec = {c: frozenset(f for f in cat.into(c) if cat.dom(f) in u_objs) for c in cat.objects}
                for u, (cp, c) in cat.morphisms.items():
                    if _sieve_pullback(cat, u, sec[c]) != sec[cp]:
                        sec_nat_ok = False
                sub1_sections.append(sec)

            sub1_idx = {s: i for i, s in enumerate(sub1_sets)}
            k_n = len(sub1_sets)
            sub1_labels = ["{" + ",".join(sorted(s)) + "}" if s else "{}" for s in sub1_sets]
            s_meet = [[sub1_idx[sub1_sets[i] & sub1_sets[j]] for j in range(k_n)] for i in range(k_n)]
            s_join = [[sub1_idx[sub1_sets[i] | sub1_sets[j]] for j in range(k_n)] for i in range(k_n)]
            s_imp: list[list[int]] = []
            for i in range(k_n):
                row: list[int] = []
                for j in range(k_n):
                    # U => V = {c in Ob(C) : forall c' in reach[c], c' in U => c' in V}
                    imp_set = frozenset(
                        c for c in cat.objects
                        if all((cp not in sub1_sets[i]) or (cp in sub1_sets[j]) for cp in reach[c])
                    )
                    row.append(sub1_idx[imp_set])
                s_imp.append(row)

            global_sub1_res = verify_heyting_algebra_exact(
                sub1_labels,
                lambda i, j, ss=sub1_sets: ss[i].issubset(ss[j]),
                s_meet,
                s_join,
                s_imp,
                sub1_idx[frozenset()],
                sub1_idx[frozenset(cat.objects)],
                algebra_name="Sub(1)=Hom(1,Omega)",
            )
            global_sub1_res["sections_natural"] = sec_nat_ok
            global_sub1_ok = bool(sec_nat_ok and global_sub1_res["heyting_axioms_verified"])

    topos_is_boolean = all(local_heyting[c]["is_boolean"] for c in cat.objects)
    all_verified = bool(
        omega_functorial
        and subobj_class_passed == subobj_class_checked
        and all_local_heyting_ok
        and global_sub1_ok
    )

    return {
        "site_category": cat.name,
        "site_objects": list(cat.objects),
        "site_morphism_count": len(cat.morphisms),
        "omega_cardinalities": {c: len(omega_sieves[c]) for c in cat.objects},
        "omega_sieves": {c: [_format_sieve(s) for s in omega_sieves[c]] for c in cat.objects},
        "omega_functorial": omega_functorial,
        "omega_id_checks_passed": id_action_passed,
        "omega_comp_checks_passed": comp_action_passed,
        "global_true_natural": true_natural_ok,
        "subobject_classification_checked": subobj_class_checked,
        "subobject_classification_passed": subobj_class_passed,
        "local_heyting_algebras": local_heyting,
        "global_sub1_heyting_algebra": global_sub1_res,
        "topos_is_boolean": topos_is_boolean,
        "topos_is_strictly_intuitionistic": not topos_is_boolean,
        "non_boolean_witness_count": len(non_boolean_witnesses),
        "primary_non_boolean_witness": non_boolean_witnesses[0] if non_boolean_witnesses else None,
        "non_boolean_witnesses": non_boolean_witnesses[:12],
        "verified": all_verified,
    }


def verify_custom_presheaf_subobject(
    cat: FiniteCategory,
    presheaf_spec: Mapping[str, Any],
    subpresheaf_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a user-supplied presheaf P: C^op -> FinSet, a subpresheaf U <= P,
    and construct & verify its exact classifying natural transformation chi_U: P => Omega."""
    p_objs_raw = presheaf_spec.get("sets")
    p_mors_raw = presheaf_spec.get("restrictions")
    if not isinstance(p_objs_raw, Mapping) or not isinstance(p_mors_raw, Mapping):
        raise ValueError("Presheaf must specify 'sets' {obj -> list} and 'restrictions' {mor -> dict}")

    p_sets = {c: _validate_finset(p_objs_raw[c], f"P({c})") for c in cat.objects}
    p_rest = {
        u: _validate_finset_map(p_mors_raw[u], p_sets[c], p_sets[cp], f"P({u})")
        for u, (cp, c) in cat.morphisms.items()
    }
    # Verify contravariant presheaf axioms for P
    p_id_ok = all(
        all(p_rest[cat.identities[c]][x] == x for x in p_sets[c])
        for c in cat.objects
    )
    p_comp_ok = all(
        all(p_rest[uv][x] == p_rest[v][p_rest[u][x]] for x in p_sets[cat.cod(u)])
        for (u, v), uv in cat.comp.items()
    )

    u_sets = {c: set(_validate_finset(subpresheaf_spec[c], f"U({c})")) for c in cat.objects}
    u_subset_ok = all(u_sets[c].issubset(set(p_sets[c])) for c in cat.objects)
    u_closed_ok = all(
        all(p_rest[u][x] in u_sets[cp] for x in u_sets[c])
        for u, (cp, c) in cat.morphisms.items()
    )

    # Construct exact characteristic morphism chi_U: P => Omega
    chi: dict[str, dict[str, frozenset[str]]] = {}
    chi_sieves_valid = True
    chi_natural = True
    chi_pullback_exact = True
    for c in cat.objects:
        chi[c] = {}
        t_c = frozenset(cat.into(c))
        for x in p_sets[c]:
            s_x = frozenset(f for f in cat.into(c) if p_rest[f][x] in u_sets[cat.dom(f)])
            chi[c][x] = s_x
            if not _is_valid_sieve(cat, c, s_x):
                chi_sieves_valid = False
            if (s_x == t_c) != (x in u_sets[c]):
                chi_pullback_exact = False

    for u, (cp, c) in cat.morphisms.items():
        for x in p_sets[c]:
            if _sieve_pullback(cat, u, chi[c][x]) != chi[cp][p_rest[u][x]]:
                chi_natural = False

    return {
        "presheaf_functorial": bool(p_id_ok and p_comp_ok),
        "subpresheaf_valid": bool(u_subset_ok and u_closed_ok),
        "chi_sieves_valid": chi_sieves_valid,
        "chi_natural": chi_natural,
        "chi_pullback_exact": chi_pullback_exact,
        "characteristic_morphism": {
            c: {x: _format_sieve(s) for x, s in chi[c].items()} for c in cat.objects
        },
        "verified": bool(p_id_ok and p_comp_ok and u_subset_ok and u_closed_ok and chi_sieves_valid and chi_natural and chi_pullback_exact),
    }


def solve_build_topos_subobject_classifier(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Construct Presheaf Topos Subobject Classifier Omega & Heyting Logic."""
    t0 = time.perf_counter()
    max_sieves = _as_int(params.get("max_sieves", MAX_SIEVES_PER_OBJECT), "max_sieves", min_val=2, max_val=MAX_SIEVES_PER_OBJECT)
    verify_global = _as_bool(params.get("verify_global_sub1", True), "verify_global_sub1")
    preset = params.get("preset")

    if preset is not None:
        ps = _as_nonempty_str(preset, "preset")
        preset_builders: dict[str, Callable[[], FiniteCategory]] = {
            "walking_arrow": build_walking_arrow_category,
            "sierpinski": build_walking_arrow_category,
            "graph_topos": build_graph_index_category,
            "chain_3": lambda: build_chain_category(3),
            "diamond_poset": build_diamond_poset_category,
            "monoid_idempotent": build_monoid_idempotent_category,
            "group_z2": build_monoid_z2_category,
        }
        if ps not in preset_builders:
            raise ValueError(f"Unknown topos preset {ps!r}; available: {sorted(preset_builders.keys())}")
        cat = preset_builders[ps]()
    elif "category" in params:
        cat = parse_finite_category(params["category"])
    else:
        cat = build_walking_arrow_category()

    omega_res = construct_presheaf_topos_omega(cat, max_sieves=max_sieves, verify_global_sub1=verify_global)
    out: dict[str, Any] = {
        "ok": True,
        "verified": bool(omega_res["verified"]),
        "action": "build_topos_subobject_classifier",
        "topos": omega_res,
    }
    if "presheaf" in params and "subpresheaf" in params:
        sub_res = verify_custom_presheaf_subobject(cat, params["presheaf"], params["subpresheaf"])
        out["custom_subobject_classification"] = sub_res
        out["verified"] = bool(out["verified"] and sub_res["verified"])

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 4: Petri-Net S-Invariants / T-Invariants & Bounded Reachability
# ===========================================================================
def _gcd_list(vals: Sequence[int]) -> int:
    g = 0
    for v in vals:
        g = math.gcd(g, abs(int(v)))
    return g


def exact_integer_nullspace_basis(mat: list[list[int]]) -> tuple[int, list[list[int]]]:
    """Compute exact matrix rank and exact integer basis of ker(mat) = {x : mat @ x == 0}
    using exact fractions.Fraction Gauss-Jordan RREF (zero floating-point error)."""
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    if cols == 0:
        return 0, []
    a = [[Fraction(int(v)) for v in r] for r in mat]

    pivot_cols: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = None
        for i in range(r, rows):
            if a[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        pv = a[r][c]
        a[r] = [x / pv for x in a[r]]
        for i in range(rows):
            if i != r and a[i][c] != 0:
                fac = a[i][c]
                a[i] = [a[i][j] - fac * a[r][j] for j in range(cols)]
        pivot_cols.append(c)
        r += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec_f = [Fraction(0) for _ in range(cols)]
        vec_f[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec_f[pc] = -a[row_idx][fc]
        # Scale by LCM of denominators to exact primitive integer vector
        lcm_den = 1
        for x in vec_f:
            lcm_den = (lcm_den * x.denominator) // math.gcd(lcm_den, x.denominator)
        int_vec = [int(x * lcm_den) for x in vec_f]
        g = _gcd_list(int_vec)
        if g > 1:
            int_vec = [v // g for v in int_vec]
        # Canonicalize sign: first non-zero entry positive
        for v in int_vec:
            if v != 0:
                if v < 0:
                    int_vec = [-u for u in int_vec]
                break
        basis.append(int_vec)
    return len(pivot_cols), basis


def compute_minimal_semiflows(
    incidence_rows: list[list[int]],
    *,
    max_rows: int = MAX_PETRI_SEMIFLOW_ROWS,
) -> list[list[int]]:
    """Exact Farkas / Martinez-Silva algorithm finding ALL minimal-support primitive
    non-negative integer vectors y in Z_{>=0}^m \\ {0} satisfying y^T @ M == 0.
    Uses exact Python arbitrary-precision integers (zero floating-point drift)."""
    m = len(incidence_rows)
    if m == 0:
        return []
    n = len(incidence_rows[0])

    # Each row: (y_tuple, residual_tuple, support_bitmask)
    rows: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    for i in range(m):
        y = tuple(1 if j == i else 0 for j in range(m))
        r = tuple(int(v) for v in incidence_rows[i])
        rows.append((y, r, 1 << i))

    remaining_cols = list(range(n))
    while remaining_cols:
        # Choose column minimizing |pos| * |neg| (Martinez-Silva pivot heuristic)
        best_col = remaining_cols[0]
        best_cost = None
        for col in remaining_cols:
            p_cnt = sum(1 for _, r, _ in rows if r[col] > 0)
            n_cnt = sum(1 for _, r, _ in rows if r[col] < 0)
            cost = p_cnt * n_cnt
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_col = col
        remaining_cols.remove(best_col)

        zero_rows = [row for row in rows if row[1][best_col] == 0]
        pos_rows = [row for row in rows if row[1][best_col] > 0]
        neg_rows = [row for row in rows if row[1][best_col] < 0]

        next_map: dict[tuple[int, ...], tuple[tuple[int, ...], int]] = {
            y: (r, supp) for (y, r, supp) in zero_rows
        }

        for (yp, rp, sp) in pos_rows:
            vp = rp[best_col]
            for (yn, rn, sn) in neg_rows:
                vn = -rn[best_col]
                g = math.gcd(vp, vn)
                a = vn // g
                b = vp // g
                y_new_list = [a * yp[k] + b * yn[k] for k in range(m)]
                r_new_list = [a * rp[k] + b * rn[k] for k in range(n)]
                d = _gcd_list(y_new_list)
                if d > 1:
                    y_new_list = [v // d for v in y_new_list]
                    r_new_list = [v // d for v in r_new_list]
                y_t = tuple(y_new_list)
                if y_t not in next_map:
                    next_map[y_t] = (tuple(r_new_list), sp | sn)
                    if len(next_map) > max_rows * 4:
                        raise ValueError(
                            f"Semiflow elimination exceeded intermediate row cap ({max_rows * 4})"
                        )

        # Prune any row whose support is a STRICT superset of another row's support
        # (Exact Double-Description extreme-ray criterion for pointed cone K_j!)
        cand_list = [(y, r, supp) for y, (r, supp) in next_map.items()]
        cand_list.sort(key=lambda item: (item[2].bit_count(), item[0]))
        kept: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
        for (y, r, supp) in cand_list:
            # Strict subset check: if any already-kept row has k_supp != supp and (k_supp & supp) == k_supp
            if any((ks != supp) and ((ks & supp) == ks) for _, _, ks in kept):
                continue
            kept.append((y, r, supp))
            if len(kept) > max_rows:
                raise ValueError(f"Semiflow extreme-ray count exceeded safe cap ({max_rows})")
        rows = kept

    # Final verification: keep only exact zero-residual primitive non-negative vectors
    result: list[list[int]] = []
    for (y, r, _) in rows:
        if any(v != 0 for v in r):
            continue
        if any(v < 0 for v in y) or all(v == 0 for v in y):
            continue
        # Direct matrix multiplication double-check
        check_res = [sum(y[i] * incidence_rows[i][j] for i in range(m)) for j in range(n)]
        if any(v != 0 for v in check_res):
            raise RuntimeError("Internal semiflow residual check failed")
        result.append(list(y))

    result.sort(key=lambda vec: (sum(1 for v in vec if v > 0), vec))
    return result


def _iterative_tarjan_scc(num_nodes: int, adj: list[list[int]]) -> list[list[int]]:
    """Iterative Tarjan strongly connected components algorithm (no recursion limit risk)."""
    index_counter = 0
    indices = [-1] * num_nodes
    lowlink = [0] * num_nodes
    on_stack = [False] * num_nodes
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(num_nodes):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, edge_i = call_stack[-1]
            if edge_i < len(adj[v]):
                call_stack[-1] = (v, edge_i + 1)
                w = adj[v][edge_i]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent_v = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent_v]:
                        lowlink[parent_v] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def analyze_petri_net(
    places: list[str],
    transitions: list[str],
    pre: list[list[int]],
    post: list[list[int]],
    m0: list[int],
    *,
    name: str = "PetriNet",
    max_states: int = 2_000,
    safety_predicates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exact Petri-Net S-invariant / T-invariant, conservation, boundedness, deadlock,
    reversibility, and Tarjan terminal-SCC L4-liveness analyzer."""
    m = len(places)
    n = len(transitions)
    incidence = [[post[i][j] - pre[i][j] for j in range(n)] for i in range(m)]
    incidence_t = [[incidence[i][j] for i in range(m)] for j in range(n)]

    # 1. Exact rational/integer nullspace bases
    rank_c_t, s_null_basis = exact_integer_nullspace_basis(incidence_t)
    rank_c, t_null_basis = exact_integer_nullspace_basis(incidence)

    # Verify basis equations via exact integer arithmetic AND NumPy cross-check
    c_np = np.array(incidence, dtype=np.int64)
    for y in s_null_basis:
        if not np.all(np.array(y, dtype=np.int64) @ c_np == 0):
            raise RuntimeError("S-nullspace basis failed exact y^T C == 0 check")
    for x in t_null_basis:
        if not np.all(c_np @ np.array(x, dtype=np.int64) == 0):
            raise RuntimeError("T-nullspace basis failed exact C x == 0 check")

    # 2. Exact minimal-support non-negative S-invariants & T-invariants (Farkas/Martinez-Silva)
    s_invariants = compute_minimal_semiflows(incidence)
    t_invariants = compute_minimal_semiflows(incidence_t)

    # Check strict conservativeness (covered by S-invariants) & consistency (covered by T-invariants)
    s_covered_places = [
        places[i] for i in range(m) if any(y[i] > 0 for y in s_invariants)
    ]
    t_covered_transitions = [
        transitions[j] for j in range(n) if any(x[j] > 0 for x in t_invariants)
    ]
    is_strictly_conservative = len(s_covered_places) == m
    is_consistent = len(t_covered_transitions) == n

    # Exact initial conservation constants y^T M_0 and structural upper bounds per place
    s_constants = [sum(y[i] * m0[i] for i in range(m)) for y in s_invariants]
    structural_place_bounds: dict[str, int | None] = {}
    for i, p_name in enumerate(places):
        bounds = [
            s_constants[k] // s_invariants[k][i]
            for k in range(len(s_invariants))
            if s_invariants[k][i] > 0
        ]
        structural_place_bounds[p_name] = min(bounds) if bounds else None

    # 3. Deterministic BFS Bounded Reachability Graph + Ancestor Dominance Unboundedness Witness
    m0_t = tuple(m0)
    state_to_id: dict[tuple[int, ...], int] = {m0_t: 0}
    id_to_state: list[tuple[int, ...]] = [m0_t]
    parent_info: dict[int, tuple[int | None, int | None]] = {0: (None, None)}
    edges: list[tuple[int, int, int]] = []  # (src_id, dst_id, trans_idx)
    adj: list[list[int]] = [[]]
    rev_adj: list[list[int]] = [[]]

    queue: deque[int] = deque([0])
    truncated = False
    unbounded_witness: dict[str, Any] | None = None

    def _check_ancestor_dominance(cur_id: int, next_m: tuple[int, ...]) -> tuple[int, tuple[int, ...]] | None:
        # Walk up BFS shortest path tree to check if next_m > ancestor (strictly >= everywhere and > somewhere)
        anc: int | None = cur_id
        while anc is not None:
            am = id_to_state[anc]
            if all(next_m[i] >= am[i] for i in range(m)) and any(next_m[i] > am[i] for i in range(m)):
                return anc, am
            anc = parent_info[anc][0]
        return None

    while queue:
        sid = queue.popleft()
        cur_m = id_to_state[sid]
        for tj in range(n):
            if all(cur_m[i] >= pre[i][tj] for i in range(m)):
                nxt_m = tuple(cur_m[i] - pre[i][tj] + post[i][tj] for i in range(m))
                # If not structurally bounded, check ancestor dominance M' > M (Karp-Miller unboundedness proof!)
                if not is_strictly_conservative and unbounded_witness is None:
                    dom = _check_ancestor_dominance(sid, nxt_m)
                    if dom is not None:
                        anc_id, anc_m = dom
                        # Reconstruct pumping transition sequence from anc_id -> sid -> tj
                        seq: list[str] = [transitions[tj]]
                        walk = sid
                        while walk != anc_id:
                            p_node, p_tr = parent_info[walk]
                            if p_tr is not None:
                                seq.append(transitions[p_tr])
                            if p_node is None:
                                break
                            walk = p_node
                        seq.reverse()
                        unbounded_witness = {
                            "ancestor_marking": list(anc_m),
                            "dominating_marking": list(nxt_m),
                            "delta": [nxt_m[i] - anc_m[i] for i in range(m)],
                            "pumping_sequence": seq,
                        }
                        truncated = True
                        break
                if nxt_m not in state_to_id:
                    if len(id_to_state) >= max_states:
                        truncated = True
                        break
                    nid = len(id_to_state)
                    state_to_id[nxt_m] = nid
                    id_to_state.append(nxt_m)
                    parent_info[nid] = (sid, tj)
                    adj.append([])
                    rev_adj.append([])
                    queue.append(nid)
                else:
                    nid = state_to_id[nxt_m]
                edges.append((sid, nid, tj))
                adj[sid].append(nid)
                rev_adj[nid].append(sid)
        if truncated:
            break

    # 4. Exhaustive S-invariant conservation verification across 100% of explored reachable markings
    inv_checks_total = 0
    max_conservation_violation = 0
    structural_bound_ok = True
    max_per_place = [0] * m
    for st in id_to_state:
        for i in range(m):
            if st[i] > max_per_place[i]:
                max_per_place[i] = st[i]
            sb = structural_place_bounds[places[i]]
            if sb is not None and st[i] > sb:
                structural_bound_ok = False
        for k, y in enumerate(s_invariants):
            inv_checks_total += 1
            val = sum(y[i] * st[i] for i in range(m))
            diff = abs(val - s_constants[k])
            if diff > max_conservation_violation:
                max_conservation_violation = diff

    # 5. Deadlock, Reversibility, Boundedness & Tarjan Terminal-SCC L4-Liveness
    complete_graph = not truncated and unbounded_witness is None
    dead_markings: list[list[int]] = []
    if complete_graph:
        for sid, st in enumerate(id_to_state):
            if len(adj[sid]) == 0:
                dead_markings.append(list(st))

    deadlock_free = (len(dead_markings) == 0) if complete_graph else False

    # Reversibility: M_0 reachable from every reachable marking (reverse BFS from 0)
    is_reversible = False
    if complete_graph:
        seen_rev = {0}
        rq: deque[int] = deque([0])
        while rq:
            u = rq.popleft()
            for prev in rev_adj[u]:
                if prev not in seen_rev:
                    seen_rev.add(prev)
                    rq.append(prev)
        is_reversible = len(seen_rev) == len(id_to_state)

    # Exact L4-Liveness via Tarjan SCCs & Terminal SCCs
    liveness_by_transition: dict[str, str] = {}
    is_live = False
    scc_count = 0
    terminal_scc_count = 0
    if complete_graph:
        num_st = len(id_to_state)
        sccs = _iterative_tarjan_scc(num_st, adj)
        scc_count = len(sccs)
        node_to_scc = [0] * num_st
        for ci, comp in enumerate(sccs):
            for v in comp:
                node_to_scc[v] = ci

        has_outgoing_scc = [False] * scc_count
        edges_in_scc: list[set[int]] = [set() for _ in range(scc_count)]
        all_fired_transitions: set[int] = set()
        for u, v, tj in edges:
            all_fired_transitions.add(tj)
            cu, cv = node_to_scc[u], node_to_scc[v]
            if cu != cv:
                has_outgoing_scc[cu] = True
            else:
                edges_in_scc[cu].add(tj)

        terminal_sccs = [ci for ci in range(scc_count) if not has_outgoing_scc[ci]]
        terminal_scc_count = len(terminal_sccs)
        for tj, t_name in enumerate(transitions):
            if tj not in all_fired_transitions:
                liveness_by_transition[t_name] = "L0_dead"
            elif all(tj in edges_in_scc[ci] for ci in terminal_sccs):
                liveness_by_transition[t_name] = "L4_live"
            else:
                liveness_by_transition[t_name] = "L1_potentially_fireable"
        is_live = all(lvl == "L4_live" for lvl in liveness_by_transition.values())

    # 6. Optional Linear Safety Predicates (e.g. mutual exclusion cs1 + cs2 <= 1)
    place_idx = {p: i for i, p in enumerate(places)}
    safety_results: list[dict[str, Any]] = []
    all_safety_ok = True
    for pred in (safety_predicates or []):
        if not isinstance(pred, Mapping):
            raise ValueError("Each safety_predicate must be an object {name?, weights, max_sum}")
        pname = str(pred.get("name", "safety_predicate"))
        weights_raw = pred.get("weights")
        max_sum = _as_int(pred.get("max_sum"), "safety_predicate.max_sum", min_val=0, max_val=MAX_SAFE_INT)
        if not isinstance(weights_raw, Mapping):
            raise ValueError("safety_predicate.weights must be a dict {place: int_weight}")
        w_vec = [0] * m
        for pk, wv in weights_raw.items():
            if pk not in place_idx:
                raise ValueError(f"Unknown place {pk!r} in safety_predicate {pname!r}")
            w_vec[place_idx[pk]] = _as_int(wv, f"weight[{pk}]", min_val=0, max_val=MAX_PETRI_ARC_WEIGHT)

        # Check across all explored markings
        max_obs = max(sum(w_vec[i] * st[i] for i in range(m)) for st in id_to_state)
        holds_explored = max_obs <= max_sum
        # Structural proof via S-invariants: if exists y in s_invariants with y >= w_vec and y^T M_0 <= max_sum!
        proved_by_s_inv = any(
            all(s_invariants[k][i] >= w_vec[i] for i in range(m)) and s_constants[k] <= max_sum
            for k in range(len(s_invariants))
        )
        ok_p = bool(holds_explored and (complete_graph or proved_by_s_inv))
        all_safety_ok = all_safety_ok and ok_p
        safety_results.append({
            "name": pname,
            "max_allowed": max_sum,
            "max_observed": max_obs,
            "holds_on_explored_states": holds_explored,
            "algebraically_proved_by_s_invariant": proved_by_s_inv,
            "verified": ok_p,
        })

    # Format S-invariant & T-invariant human-readable equations
    s_inv_dicts = [
        {
            "vector": y,
            "support": {places[i]: y[i] for i in range(m) if y[i] > 0},
            "constant_sum": s_constants[k],
            "equation": " + ".join(
                (f"{y[i]}*{places[i]}" if y[i] > 1 else places[i])
                for i in range(m)
                if y[i] > 0
            )
            + f" = {s_constants[k]}",
        }
        for k, y in enumerate(s_invariants)
    ]
    t_inv_dicts = [
        {
            "vector": x,
            "support": {transitions[j]: x[j] for j in range(n) if x[j] > 0},
        }
        for x in t_invariants
    ]

    net_bound = max(max_per_place) if complete_graph else None
    is_bounded = True if complete_graph else (False if unbounded_witness is not None else None)
    is_safe = (net_bound is not None and net_bound <= 1) if complete_graph else False

    conservation_verified = bool(max_conservation_violation == 0 and structural_bound_ok)

    return {
        "name": name,
        "place_count": m,
        "transition_count": n,
        "places": places,
        "transitions": transitions,
        "initial_marking": m0,
        "incidence_matrix": incidence,
        "incidence_rank": rank_c,
        "s_nullspace_dim": len(s_null_basis),
        "t_nullspace_dim": len(t_null_basis),
        "s_nullspace_basis": s_null_basis,
        "t_nullspace_basis": t_null_basis,
        "s_invariant_count": len(s_invariants),
        "t_invariant_count": len(t_invariants),
        "s_invariants": s_inv_dicts,
        "t_invariants": t_inv_dicts,
        "is_strictly_conservative": is_strictly_conservative,
        "is_consistent": is_consistent,
        "structurally_bounded": is_strictly_conservative,
        "structural_place_bounds": structural_place_bounds,
        "reachability": {
            "complete": complete_graph,
            "truncated": truncated,
            "reachable_state_count": len(id_to_state),
            "edge_count": len(edges),
            "is_bounded": is_bounded,
            "is_1_safe": is_safe,
            "net_k_bound": net_bound,
            "max_per_place": {places[i]: max_per_place[i] for i in range(m)},
            "deadlock_free": deadlock_free,
            "dead_marking_count": len(dead_markings),
            "dead_markings": dead_markings[:8],
            "is_reversible": is_reversible,
            "scc_count": scc_count,
            "terminal_scc_count": terminal_scc_count,
            "is_live_L4": is_live,
            "liveness_by_transition": liveness_by_transition,
            "unbounded_witness": unbounded_witness,
        },
        "conservation_checks_total": inv_checks_total,
        "max_conservation_violation": max_conservation_violation,
        "structural_bounds_respected": structural_bound_ok,
        "conservation_verified": conservation_verified,
        "safety_predicates": safety_results,
        "verified": bool(conservation_verified and all_safety_ok),
    }


def _build_petri_preset(preset: str, params: Mapping[str, Any]) -> tuple[list[str], list[str], list[list[int]], list[list[int]], list[int], list[dict[str, Any]]]:
    if preset == "mutual_exclusion_2proc":
        places = ["idle1", "cs1", "idle2", "cs2", "sem"]
        transitions = ["enter1", "exit1", "enter2", "exit2"]
        pre = [
            [1, 0, 0, 0],  # idle1
            [0, 1, 0, 0],  # cs1
            [0, 0, 1, 0],  # idle2
            [0, 0, 0, 1],  # cs2
            [1, 0, 1, 0],  # sem
        ]
        post = [
            [0, 1, 0, 0],  # idle1
            [1, 0, 0, 0],  # cs1
            [0, 0, 0, 1],  # idle2
            [0, 0, 1, 0],  # cs2
            [0, 1, 0, 1],  # sem
        ]
        m0 = [1, 0, 1, 0, 1]
        safety = [{"name": "mutual_exclusion_cs", "weights": {"cs1": 1, "cs2": 1}, "max_sum": 1}]
        return places, transitions, pre, post, m0, safety

    if preset == "producer_consumer_bounded":
        cap = _as_int(params.get("buffer_capacity", 3), "buffer_capacity", min_val=1, max_val=16)
        places = ["prod_ready", "prod_busy", "buf_full", "buf_empty", "cons_ready", "cons_busy"]
        transitions = ["produce_item", "put_buf", "get_buf", "consume_item"]
        pre = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ]
        post = [
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ]
        m0 = [1, 0, 0, cap, 1, 0]
        safety = [{"name": "buffer_capacity_bound", "weights": {"buf_full": 1}, "max_sum": cap}]
        return places, transitions, pre, post, m0, safety

    if preset in ("dining_philosophers_deadlock", "dining_philosophers_asymmetric"):
        k = _as_int(params.get("n_philosophers", 3), "n_philosophers", min_val=2, max_val=5)
        asym = preset == "dining_philosophers_asymmetric"
        places: list[str] = []
        for i in range(k):
            places.extend([f"think_{i}", f"hold_first_{i}", f"eat_{i}", f"fork_{i}"])
        transitions: list[str] = []
        for i in range(k):
            transitions.extend([f"take1_{i}", f"take2_{i}", f"release_{i}"])
        m, n = len(places), len(transitions)
        p_idx = {p: idx for idx, p in enumerate(places)}
        t_idx = {t: idx for idx, t in enumerate(transitions)}
        pre = [[0] * n for _ in range(m)]
        post = [[0] * n for _ in range(m)]
        for i in range(k):
            left_f = f"fork_{i}"
            right_f = f"fork_{(i + 1) % k}"
            first_f, second_f = (right_f, left_f) if (asym and i == k - 1) else (left_f, right_f)
            t1, t2, tr = t_idx[f"take1_{i}"], t_idx[f"take2_{i}"], t_idx[f"release_{i}"]
            pre[p_idx[f"think_{i}"]][t1] = 1
            pre[p_idx[first_f]][t1] = 1
            post[p_idx[f"hold_first_{i}"]][t1] = 1

            pre[p_idx[f"hold_first_{i}"]][t2] = 1
            pre[p_idx[second_f]][t2] = 1
            post[p_idx[f"eat_{i}"]][t2] = 1

            pre[p_idx[f"eat_{i}"]][tr] = 1
            post[p_idx[f"think_{i}"]][tr] = 1
            post[p_idx[first_f]][tr] = 1
            post[p_idx[second_f]][tr] = 1
        m0 = [0] * m
        for i in range(k):
            m0[p_idx[f"think_{i}"]] = 1
            m0[p_idx[f"fork_{i}"]] = 1
        safety = [
            {
                "name": f"adjacent_philosophers_mutex_0_1",
                "weights": {"eat_0": 1, "eat_1": 1},
                "max_sum": 1,
            }
        ]
        return places, transitions, pre, post, m0, safety

    if preset == "chemical_reaction_h2o":
        # 2 H2 + O2 <==> 2 H2O (non-unit stoichiometric weights!)
        h2 = _as_int(params.get("h2_init", 4), "h2_init", min_val=0, max_val=20)
        o2 = _as_int(params.get("o2_init", 2), "o2_init", min_val=0, max_val=20)
        h2o = _as_int(params.get("h2o_init", 0), "h2o_init", min_val=0, max_val=20)
        places = ["H2", "O2", "H2O"]
        transitions = ["synth_H2O", "electrolysis_H2O"]
        pre = [[2, 0], [1, 0], [0, 2]]
        post = [[0, 2], [0, 1], [2, 0]]
        m0 = [h2, o2, h2o]
        safety = [{"name": "hydrogen_pair_conservation_bound", "weights": {"H2": 1, "H2O": 1}, "max_sum": h2 + h2o}]
        return places, transitions, pre, post, m0, safety

    if preset == "unbounded_producer":
        places = ["ready", "buffer"]
        transitions = ["emit"]
        pre = [[1], [0]]
        post = [[1], [1]]
        m0 = [1, 0]
        return places, transitions, pre, post, m0, []

    raise ValueError(f"Unknown Petri net preset {preset!r}")


def _parse_custom_petri_net(params: Mapping[str, Any]) -> tuple[list[str], list[str], list[list[int]], list[list[int]], list[int]]:
    raw_places = params.get("places")
    raw_trans = params.get("transitions")
    if not isinstance(raw_places, list) or not (1 <= len(raw_places) <= MAX_PETRI_PLACES):
        raise ValueError(f"'places' must be a list of 1..{MAX_PETRI_PLACES} unique strings")
    if not isinstance(raw_trans, list) or not (1 <= len(raw_trans) <= MAX_PETRI_TRANSITIONS):
        raise ValueError(f"'transitions' must be a list of 1..{MAX_PETRI_TRANSITIONS} unique strings")
    places = [_as_nonempty_str(p, "place") for p in raw_places]
    transitions = [_as_nonempty_str(t, "transition") for t in raw_trans]
    if len(set(places)) != len(places):
        raise ValueError("Duplicate place names in Petri net")
    if len(set(transitions)) != len(transitions):
        raise ValueError("Duplicate transition names in Petri net")

    m, n = len(places), len(transitions)
    p_idx = {p: i for i, p in enumerate(places)}
    t_idx = {t: j for j, t in enumerate(transitions)}

    if "pre" in params and "post" in params:
        raw_pre = params["pre"]
        raw_post = params["post"]
        if not isinstance(raw_pre, list) or len(raw_pre) != m or not isinstance(raw_post, list) or len(raw_post) != m:
            raise ValueError(f"'pre' and 'post' must be {m}x{n} matrices")
        pre = []
        post = []
        for i in range(m):
            if not isinstance(raw_pre[i], list) or len(raw_pre[i]) != n:
                raise ValueError(f"pre[{i}] must have length {n}")
            if not isinstance(raw_post[i], list) or len(raw_post[i]) != n:
                raise ValueError(f"post[{i}] must have length {n}")
            pre.append([_as_int(v, f"pre[{i}][{j}]", min_val=0, max_val=MAX_PETRI_ARC_WEIGHT) for j, v in enumerate(raw_pre[i])])
            post.append([_as_int(v, f"post[{i}][{j}]", min_val=0, max_val=MAX_PETRI_ARC_WEIGHT) for j, v in enumerate(raw_post[i])])
    elif "arcs" in params:
        pre = [[0] * n for _ in range(m)]
        post = [[0] * n for _ in range(m)]
        arcs = params["arcs"]
        if isinstance(arcs, Mapping):
            for t_name, spec in arcs.items():
                if t_name not in t_idx or not isinstance(spec, Mapping):
                    raise ValueError(f"Invalid transition arc spec for {t_name!r}")
                tj = t_idx[t_name]
                for p_name, w in spec.get("in", {}).items():
                    if p_name not in p_idx:
                        raise ValueError(f"Unknown input place {p_name!r}")
                    pre[p_idx[p_name]][tj] += _as_int(w, "arc_weight", min_val=0, max_val=MAX_PETRI_ARC_WEIGHT)
                for p_name, w in spec.get("out", {}).items():
                    if p_name not in p_idx:
                        raise ValueError(f"Unknown output place {p_name!r}")
                    post[p_idx[p_name]][tj] += _as_int(w, "arc_weight", min_val=0, max_val=MAX_PETRI_ARC_WEIGHT)
        else:
            raise ValueError("'arcs' must be a dict {transition: {'in': {place: w}, 'out': {place: w}}}")
    else:
        raise ValueError("Custom Petri net must provide either ('pre' and 'post') matrices or 'arcs' dict")

    raw_m0 = params.get("initial_marking")
    if isinstance(raw_m0, list):
        if len(raw_m0) != m:
            raise ValueError(f"'initial_marking' list must have length {m}")
        m0 = [_as_int(v, f"initial_marking[{i}]", min_val=0, max_val=MAX_PETRI_INIT_MARKING) for i, v in enumerate(raw_m0)]
    elif isinstance(raw_m0, Mapping):
        m0 = [0] * m
        for p_name, v in raw_m0.items():
            if p_name not in p_idx:
                raise ValueError(f"Unknown place {p_name!r} in initial_marking")
            m0[p_idx[p_name]] = _as_int(v, f"initial_marking[{p_name}]", min_val=0, max_val=MAX_PETRI_INIT_MARKING)
    else:
        raise ValueError("'initial_marking' must be a list or dict {place: int}")

    return places, transitions, pre, post, m0


def solve_verify_petri_net_invariants(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Compute exact S-invariants, T-invariants & bounded reachability/liveness."""
    t0 = time.perf_counter()
    max_states = _as_int(params.get("max_states", 2_000), "max_states", min_val=1, max_val=MAX_PETRI_STATES)
    preset = params.get("preset")

    if preset is not None:
        ps = _as_nonempty_str(preset, "preset")
        places, transitions, pre, post, m0, default_safety = _build_petri_preset(ps, params)
        safety = params.get("safety_predicates", default_safety)
        name = ps
    elif "places" in params and "transitions" in params:
        places, transitions, pre, post, m0 = _parse_custom_petri_net(params)
        safety = params.get("safety_predicates", [])
        name = str(params.get("name", "CustomPetriNet"))
    else:
        places, transitions, pre, post, m0, safety = _build_petri_preset("mutual_exclusion_2proc", params)
        name = "mutual_exclusion_2proc"

    res = analyze_petri_net(
        places, transitions, pre, post, m0,
        name=name, max_states=max_states, safety_predicates=safety,
    )
    return _finalize_result({
        "ok": True,
        "verified": bool(res["verified"]),
        "action": "verify_petri_net_invariants",
        "petri_net": res,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    })


# ===========================================================================
# ACTION 5: End-to-End Certification Suite (`certify_category_topos_suite`)
# ===========================================================================
def solve_certify_category_topos_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run all 4 formal engines end-to-end, verify 15 quantitative invariants,
    and seal a tamper-evident SHA-256 receipt."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", "")

    # 1. Category, Functor, Natural Transformation & Adjunction checks
    triple_res = solve_verify_category_functor_adjunction({"preset": "adjoint_triple_finset_finpreord"})
    galois_res = solve_verify_category_functor_adjunction({"preset": "galois_double_floor"})
    bad_cat_res = solve_verify_category_functor_adjunction({"preset": "corrupted_non_associative"})

    # Also test an explicit contravariant functor (op involution on WalkingArrow -> WalkingArrow^op)
    wa = build_walking_arrow_category()
    wa_op = build_opposite_category(wa)
    contra_f = verify_functor(
        {
            "name": "Dual_Op",
            "variance": "contravariant",
            "obj_map": {"0": "0", "1": "1"},
            "mor_map": {"id_0": "id_0", "id_1": "id_1", "0_to_1": "0_to_1"},
        },
        wa,
        wa_op,
    )
    # Negative natural transformation check (tamper unit component -> must fail!)
    tr = build_finset_12_and_finpreord_12_triple()
    bad_eta = dict(tr["eta_DU"])
    bad_eta["S2"] = "f_S2_S2_00"  # constant map instead of identity -> violates naturality!
    gf_du = compose_functor_specs(tr["functor_U"], tr["functor_D"], tr["cat_C"], name="UD")
    bad_nt_check = verify_natural_transformation(
        {"name": "tampered_eta", "components": bad_eta},
        identity_functor_spec(tr["cat_C"]),
        gf_du,
        tr["cat_C"],
        tr["cat_C"],
    )

    # 2. Universal Limits & Colimits (FinSet + Abstract Finite Categories)
    finset_lim = solve_compute_limits_pullback_pushout({"preset": "finset_suite", "max_probe_size": 2})
    cat_lat_lim = solve_compute_limits_pullback_pushout({"preset": "category_boolean_lattice_pullback_pushout"})
    cat_preord_lim = solve_compute_limits_pullback_pushout({"preset": "category_finpreord_pullback"})

    # 3. Presheaf Topos Subobject Classifier Omega & Heyting Algebras
    sierp_res = solve_build_topos_subobject_classifier({"preset": "walking_arrow"})
    graph_res = solve_build_topos_subobject_classifier({"preset": "graph_topos"})
    group_res = solve_build_topos_subobject_classifier({"preset": "group_z2"})
    idem_res = solve_build_topos_subobject_classifier({"preset": "monoid_idempotent"})

    # 4. Petri-Net S-Invariants, T-Invariants, Reachability, Deadlock & Liveness
    mutex_res = solve_verify_petri_net_invariants({"preset": "mutual_exclusion_2proc"})
    prodcons_res = solve_verify_petri_net_invariants({"preset": "producer_consumer_bounded", "buffer_capacity": 3})
    chem_res = solve_verify_petri_net_invariants({"preset": "chemical_reaction_h2o", "h2_init": 4, "o2_init": 2, "h2o_init": 0})
    dp_dead_res = solve_verify_petri_net_invariants({"preset": "dining_philosophers_deadlock", "n_philosophers": 3})
    dp_live_res = solve_verify_petri_net_invariants({"preset": "dining_philosophers_asymmetric", "n_philosophers": 3})
    unb_res = solve_verify_petri_net_invariants({"preset": "unbounded_producer"})

    owner_block = _owner_sovereign_block()

    adj_du = triple_res["adjunction_D_U"]
    adj_ui = triple_res["adjunction_U_I"]
    gal_adj = galois_res["adjunction"]
    sierp_t = sierp_res["topos"]
    graph_t = graph_res["topos"]
    group_t = group_res["topos"]
    idem_t = idem_res["topos"]
    mutex_pn = mutex_res["petri_net"]
    prodcons_pn = prodcons_res["petri_net"]
    chem_pn = chem_res["petri_net"]
    dp_dead_pn = dp_dead_res["petri_net"]
    dp_live_pn = dp_live_res["petri_net"]
    unb_pn = unb_res["petri_net"]

    checks: dict[str, bool] = {
        "finite_category_axioms_and_non_assoc_rejection": bool(
            adj_du["category_C"]["valid"]
            and adj_du["category_D"]["valid"]
            and bad_cat_res["category_verification"]["valid"] is False
            and len(bad_cat_res["category_verification"]["associativity_violations"]) > 0
        ),
        "functor_covariant_and_contravariant_laws_verified": bool(
            adj_du["functor_F_valid"]
            and adj_du["functor_G_valid"]
            and adj_ui["functor_G_valid"]
            and contra_f["valid"]
            and contra_f["variance"] == "contravariant"
        ),
        "natural_transformation_commuting_squares_and_tamper_rejection": bool(
            adj_du["unit_eta_natural"]
            and adj_du["counit_eps_natural"]
            and adj_ui["unit_eta_natural"]
            and adj_ui["counit_eps_natural"]
            and bad_nt_check["valid"] is False
            and len(bad_nt_check["square_violations"]) > 0
        ),
        "adjunction_non_thin_triple_D_U_I_triangles_hom_and_monads": bool(
            adj_du["valid"]
            and adj_ui["valid"]
            and adj_du["max_hom_set_cardinality"] == 4
            and adj_ui["max_hom_set_cardinality"] == 4
            and adj_du["induced_monad_valid"]
            and adj_ui["induced_monad_valid"]
            and adj_du["induced_comonad_valid"]
            and adj_ui["induced_comonad_valid"]
        ),
        "adjunction_galois_connection_double_floor_verified": bool(
            gal_adj["valid"]
            and gal_adj["hom_bijections_passed"] == 32
            and gal_adj["triangle_1_passed"] == 4
            and gal_adj["triangle_2_passed"] == 8
        ),
        "finset_pullback_universal_property_exhaustively_verified": bool(
            finset_lim["pullback"]["verified"]
            and finset_lim["pullback"]["cardinality"] == 4
            and finset_lim["pullback"]["cones_exhaustively_verified"] >= 10
            and finset_lim["pullback"]["custom_cone_mediations"][0]["unique"] is True
        ),
        "finset_pushout_universal_property_exhaustively_verified": bool(
            finset_lim["pushout"]["verified"]
            and finset_lim["pushout"]["cardinality"] == 4
            and finset_lim["pushout"]["cocones_exhaustively_verified"] >= 10
            and finset_lim["pushout"]["custom_cocone_mediations"][0]["unique"] is True
        ),
        "finset_product_coproduct_equalizer_coequalizer_and_pasting": bool(
            finset_lim["product"]["verified"]
            and finset_lim["coproduct"]["verified"]
            and finset_lim["equalizer"]["verified"]
            and finset_lim["coequalizer"]["verified"]
            and finset_lim["pullback_pasting"]["verified"]
        ),
        "abstract_finite_category_limits_colimits_verified": bool(
            cat_lat_lim["verified"]
            and cat_lat_lim["pullback"]["primary_solution"]["object"] == "bot"
            and cat_lat_lim["pushout"]["primary_solution"]["object"] == "top"
            and cat_preord_lim["verified"]
            and cat_preord_lim["pullback"]["primary_solution"]["object"] == "P2_chain"
            and cat_preord_lim["equalizer"]["primary_solution"]["object"] == "P1"
        ),
        "presheaf_topos_sierpinski_omega_heyting_and_non_boolean_witness": bool(
            sierp_t["verified"]
            and sierp_t["omega_cardinalities"] == {"0": 2, "1": 3}
            and sierp_t["topos_is_strictly_intuitionistic"] is True
            and sierp_t["primary_non_boolean_witness"] is not None
            and sierp_t["primary_non_boolean_witness"]["p"] == "{0_to_1}"
            and sierp_t["primary_non_boolean_witness"]["double_neg_p"] == "{0_to_1,id_1}"
        ),
        "presheaf_topos_graph_omega_5_truth_values_and_demorgan_2_failure": bool(
            graph_t["verified"]
            and graph_t["omega_cardinalities"] == {"V": 2, "E": 5}
            and graph_t["local_heyting_algebras"]["E"]["heyting_adjunction_triples_passed"] == 125
            and graph_t["local_heyting_algebras"]["E"]["dne_failure_count"] >= 1
            and graph_t["local_heyting_algebras"]["E"]["demorgan_2_failure_count"] >= 1
            and graph_t["local_heyting_algebras"]["E"]["lawvere_tierney_double_negation"]["verified"]
        ),
        "presheaf_topos_groupoid_boolean_vs_idempotent_monoid_intuitionistic": bool(
            group_t["verified"]
            and group_t["topos_is_boolean"] is True
            and group_t["omega_cardinalities"] == {"*": 2}
            and idem_t["verified"]
            and idem_t["topos_is_strictly_intuitionistic"] is True
            and idem_t["omega_cardinalities"] == {"*": 3}
        ),
        "petri_net_mutex_and_prodcons_s_t_invariants_and_l4_liveness": bool(
            mutex_pn["verified"]
            and mutex_pn["s_invariant_count"] == 3
            and mutex_pn["t_invariant_count"] == 2
            and mutex_pn["is_strictly_conservative"]
            and mutex_pn["max_conservation_violation"] == 0
            and mutex_pn["reachability"]["reachable_state_count"] == 3
            and mutex_pn["reachability"]["is_1_safe"]
            and mutex_pn["reachability"]["deadlock_free"]
            and mutex_pn["reachability"]["is_live_L4"]
            and mutex_pn["safety_predicates"][0]["algebraically_proved_by_s_invariant"]
            and prodcons_pn["verified"]
            and prodcons_pn["reachability"]["is_live_L4"]
            and prodcons_pn["reachability"]["net_k_bound"] == 3
        ),
        "petri_net_weighted_stoichiometry_deadlock_vs_live_and_unbounded": bool(
            chem_pn["verified"]
            and chem_pn["s_invariant_count"] == 2
            and chem_pn["is_strictly_conservative"]
            and chem_pn["max_conservation_violation"] == 0
            and dp_dead_pn["is_strictly_conservative"]
            and dp_dead_pn["reachability"]["deadlock_free"] is False
            and dp_dead_pn["reachability"]["dead_marking_count"] >= 1
            and dp_live_pn["is_strictly_conservative"]
            and dp_live_pn["reachability"]["deadlock_free"] is True
            and dp_live_pn["reachability"]["is_live_L4"] is True
            and unb_pn["reachability"]["is_bounded"] is False
            and unb_pn["reachability"]["unbounded_witness"] is not None
        ),
        "owner_sovereign_base_weight_mutation_zero": bool(
            owner_block["base_weight_mutation"] == 0.0
            and owner_block["owner_sovereign_mode"] is True
            and owner_block["dynamic_code_exec_disabled"] is True
        ),
    }

    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    summary: dict[str, Any] = {
        "base_weight_mutation": 0.0,
        "finpreord_objects": adj_du["category_D"]["objects"],
        "finpreord_morphisms": adj_du["category_D"]["morphisms"],
        "finpreord_assoc_triples": adj_du["category_D"]["triples"],
        "adjunction_DU_hom_bijections": adj_du["hom_bijections_passed"],
        "adjunction_DU_transpose_naturality": adj_du["transpose_naturality_passed"],
        "adjunction_UI_hom_bijections": adj_ui["hom_bijections_passed"],
        "adjunction_UI_transpose_naturality": adj_ui["transpose_naturality_passed"],
        "galois_adjunction_hom_bijections": gal_adj["hom_bijections_passed"],
        "finset_pullback_card": finset_lim["pullback"]["cardinality"],
        "finset_pullback_cones_verified": finset_lim["pullback"]["cones_exhaustively_verified"],
        "finset_pushout_card": finset_lim["pushout"]["cardinality"],
        "finset_pushout_cocones_verified": finset_lim["pushout"]["cocones_exhaustively_verified"],
        "sierpinski_omega_cards": sierp_t["omega_cardinalities"],
        "sierpinski_dne_witness_p": sierp_t["primary_non_boolean_witness"]["p"],
        "sierpinski_dne_witness_double_neg_p": sierp_t["primary_non_boolean_witness"]["double_neg_p"],
        "graph_topos_omega_cards": graph_t["omega_cardinalities"],
        "graph_topos_omega_E_heyting_triples": graph_t["local_heyting_algebras"]["E"]["heyting_adjunction_triples_passed"],
        "graph_topos_demorgan_2_failures": graph_t["local_heyting_algebras"]["E"]["demorgan_2_failure_count"],
        "group_z2_topos_boolean": group_t["topos_is_boolean"],
        "idempotent_monoid_topos_boolean": idem_t["topos_is_boolean"],
        "petri_mutex_s_invariants": mutex_pn["s_invariant_count"],
        "petri_mutex_t_invariants": mutex_pn["t_invariant_count"],
        "petri_mutex_reachable_states": mutex_pn["reachability"]["reachable_state_count"],
        "petri_mutex_live_L4": mutex_pn["reachability"]["is_live_L4"],
        "petri_prodcons_reachable_states": prodcons_pn["reachability"]["reachable_state_count"],
        "petri_chem_h2o_s_invariants": chem_pn["s_invariant_count"],
        "petri_dp3_deadlock_count": dp_dead_pn["reachability"]["dead_marking_count"],
        "petri_dp3_asym_live_L4": dp_live_pn["reachability"]["is_live_L4"],
        "petri_unbounded_detected": bool(unb_pn["reachability"]["is_bounded"] is False),
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "mode": "certify_category_topos_suite",
        "action": "certify_category_topos_suite",
        "oracle": ENGINE_NAME,
        "engine": ENGINE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ENGINE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
    }

    receipt = _seal_receipt(payload)
    out: dict[str, Any] = dict(payload)
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]
    out["receipt"] = receipt

    if write_cert:
        cert_path = _resolve_safe_cert_path(out_path_raw)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_text = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        cert_path.write_text(cert_text, encoding="utf-8")
        out["cert_path"] = str(cert_path)
        out["cert_bytes"] = len(cert_text.encode("utf-8"))
        out["cert_file_sha256"] = hashlib.sha256(cert_text.encode("utf-8")).hexdigest()

    return _finalize_result(out)


# ===========================================================================
# Canonical Dispatchers, Tool Entrypoints & CLI
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "verify_category_functor_adjunction": solve_verify_category_functor_adjunction,
    "compute_limits_pullback_pushout": solve_compute_limits_pullback_pushout,
    "build_topos_subobject_classifier": solve_build_topos_subobject_classifier,
    "verify_petri_net_invariants": solve_verify_petri_net_invariants,
    "certify_category_topos_suite": solve_certify_category_topos_suite,
}


_PARAMS_UNSET: Any = object()


def tool_neurosymbolic_category_topos_and_sheaf_logic_engine(
    mode: str,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Two-argument fail-closed entrypoint `(action_or_mode, params)`."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Argument 'action'/'mode' must be a non-empty string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_mode!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_ACTION",
            )
        if params is _PARAMS_UNSET:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping/dict, got {type(params).__name__}",
                mode=clean_mode,
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(clean_params)
        _validate_generic_caps(clean_params)
        return _ACTION_HANDLERS[clean_mode](clean_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_category_topos_sheaf_logic(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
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

        _check_input_tree(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided")
            chosen_mode = raw_action
        elif raw_action is not None:
            chosen_mode = raw_action
        elif raw_mode is not None:
            chosen_mode = raw_mode
        else:
            return _fail("Missing required string argument 'action' (or 'mode')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'action'")
        if len(chosen_mode) > 128:
            return _fail("Argument 'action' exceeds maximum length (128)")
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

        return tool_neurosymbolic_category_topos_and_sheaf_logic_engine(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


dispatch_neurosymbolic_category_topos_and_sheaf_logic_engine = dispatch_category_topos_sheaf_logic
dispatch = dispatch_category_topos_sheaf_logic


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #109 / Super-Engine #63."""
    return dispatch_category_topos_sheaf_logic(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_category_topos_sheaf_logic({"action": arguments, "params": dict(params)})
    return dispatch_category_topos_sheaf_logic(arguments)


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 engines without writing disk."""
    res = solve_certify_category_topos_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_engine(out_path: Path | None = None) -> dict[str, Any]:
    """Run full certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_category_topos_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


certify_oracle = certify_engine
run_certification = certify_engine


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `run`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ENGINE_NAME,
        description=(
            "Wave-37G Tool #109 / Super-Engine #63: Applied Category Theory, Functor / "
            "Natural-Transformation / Adjunction Verifier, Presheaf Topos Subobject-Classifier "
            "(Omega) Heyting Logic & Petri-Net S-Invariant Super-Engine."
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
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic verification demo.")
    parser.add_argument("--action", "--mode", dest="mode", type=str, default="", help="Engine action for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_category_topos_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_engine(out_path=out_p)
        verdict = verify_category_topos_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "engine": receipt["engine"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --action/--mode for run command"), indent=2))
            return 1
        res = dispatch_category_topos_sheaf_logic({"action": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37G Tool #109 / Super-Engine #63 Category / Topos / Petri-Net DEMO] "
                f"FinPreord({s['finpreord_objects']}o,{s['finpreord_morphisms']}m,{s['finpreord_assoc_triples']}triples) "
                f"D-|U-|I_hom={s['adjunction_DU_hom_bijections']}/{s['adjunction_UI_hom_bijections']} "
                f"PB={s['finset_pullback_card']}({s['finset_pullback_cones_verified']}cones) "
                f"PO={s['finset_pushout_card']}({s['finset_pushout_cocones_verified']}cocones) "
                f"Omega(Sierp)={s['sierpinski_omega_cards']} ~~{s['sierpinski_dne_witness_p']}={s['sierpinski_dne_witness_double_neg_p']} "
                f"Omega(Graph)={s['graph_topos_omega_cards']} "
                f"Mutex(S={s['petri_mutex_s_invariants']},T={s['petri_mutex_t_invariants']},live={s['petri_mutex_live_L4']}) "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ENGINE_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "ENGINE_VERSION",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "CATEGORY_TOPOS_SHEAF_LOGIC_TOOL_SCHEMA",
    "NEUROSYMBOLIC_CATEGORY_TOPOS_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "FiniteCategory",
    "parse_finite_category",
    "build_poset_category",
    "build_monoid_category",
    "build_opposite_category",
    "build_walking_arrow_category",
    "build_chain_category",
    "build_graph_index_category",
    "build_diamond_poset_category",
    "build_monoid_z2_category",
    "build_monoid_idempotent_category",
    "build_finset_12_and_finpreord_12_triple",
    "build_galois_double_floor_adjunction",
    "verify_finite_category",
    "verify_functor",
    "compose_functor_specs",
    "identity_functor_spec",
    "verify_natural_transformation",
    "verify_adjunction",
    "solve_finset_product",
    "solve_finset_coproduct",
    "solve_finset_equalizer",
    "solve_finset_coequalizer",
    "solve_finset_pullback",
    "solve_finset_pushout",
    "verify_finset_pullback_pasting",
    "solve_category_limit_or_colimit",
    "enumerate_sieves_on_object",
    "verify_heyting_algebra_exact",
    "construct_presheaf_topos_omega",
    "verify_custom_presheaf_subobject",
    "exact_integer_nullspace_basis",
    "compute_minimal_semiflows",
    "analyze_petri_net",
    "solve_verify_category_functor_adjunction",
    "solve_compute_limits_pullback_pushout",
    "solve_build_topos_subobject_classifier",
    "solve_verify_petri_net_invariants",
    "solve_certify_category_topos_suite",
    "tool_neurosymbolic_category_topos_and_sheaf_logic_engine",
    "dispatch_category_topos_sheaf_logic",
    "dispatch_neurosymbolic_category_topos_and_sheaf_logic_engine",
    "dispatch",
    "run_tool",
    "execute_tool",
    "verify_category_topos_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_engine",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
