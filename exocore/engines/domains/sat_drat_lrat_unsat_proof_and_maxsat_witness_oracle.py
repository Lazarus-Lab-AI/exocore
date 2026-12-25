#!/usr/bin/env python3
"""Wave-47D — Tool #128 / Engine #82: CDCL SAT, Independent DRAT/LRAT UNSAT
Proof-Trace Checker, Core-Guided Weighted MaxSAT (RC2) Dual-Bound Witness Oracle,
Tseitin Circuit-to-CNF Miter Equivalence Prover & Certified MUS Extractor.

Pure Python Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/
marshal/yaml/subprocess/network I/O, strict finite JSON `allow_nan=False`,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Core Mathematical Subsystems:
  1. `cdcl_solve_with_proof`:
     Full Conflict-Driven Clause Learning (CDCL) SAT solver with 2-Watched
     Literals (2WL), 1-UIP conflict analysis, non-chronological backjumping,
     VSIDS activity decay heap, phase saving, deterministic Luby restarts,
     assumption-based UNSAT-core extraction, and explicit LRAT/RUP proof trace
     emission (exact ordered unit-propagation antecedent IDs ending in `[]`).
     On SAT: independently verifies 100% of raw input clauses satisfied.
     On UNSAT: automatically cross-checks the emitted LRAT proof trace using
     the independent zero-trust proof checker.

  2. `verify_drat_lrat_proof`:
     Completely independent zero-trust DRAT (RUP + RAT, add/del) and LRAT
     (indexed clause additions with exact linear-time unit-propagation
     antecedent chains, full RUP + RAT, add/del) proof verifier. Verifies every
     step linearly and rejects forged, incomplete, out-of-order, deleted-ref,
     or non-RUP/non-RAT proofs with the exact failing step index.

  3. `weighted_maxsat_rc2_dual_cert`:
     Core-guided Weighted Partial MaxSAT solver (stratified RC2 with unary
     Totalizer cardinality constraints and deletion-based core minimization)
     emitting BOTH the verified optimal assignment (`UB`) AND the certified
     weighted UNSAT-core lower bound (`LB == UB`, zero duality gap) with an
     independently machine-checked LRAT proof certificate for EVERY core.

  4. `tseitin_circuit_to_cnf`:
     Deterministic Tseitin CNF encoder for arbitrary nested Boolean circuits
     (`AND`, `OR`, `XOR`, `NAND`, `NOR`, `IFF`, `NOT`, `VAR`, `CONST`) with
     structural CSE sharing, vectorized exhaustive equisatisfiability checking,
     and miter-circuit functional equivalence checking (emitting a machine-
     checked LRAT UNSAT proof when equivalent, or an AST-verified counterexample
     when inequivalent).

  5. `mus_minimal_unsat_subset`:
     Extracts a certified Minimal Unsatisfiable Subset (MUS) of an UNSAT CNF
     using LRAT-core pre-trimming + deletion-based minimization, emitting BOTH
     a standalone verified LRAT UNSAT proof for the MUS AND an independently
     verified SAT assignment witness for removing EVERY single clause in the
     MUS (proving minimality).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ===========================================================================
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ===========================================================================

TOOL_NAME = "sat_drat_lrat_unsat_proof_and_maxsat_witness_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-47D"
TOOL_NUMBER = 128
ENGINE_NUMBER = 82
SUPER_ENGINE_NUMBER = 82
ENGINE_ID = "super_engine_82"
SCHEMA_VERSION = "exocore.sat_drat_lrat_maxsat.v1"
RECEIPT_SCHEMA_VERSION = "exocore.sat_drat_lrat_maxsat_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "sat_drat_lrat_maxsat_cert.json"
DEFAULT_SEED = 20264782

VALID_ACTIONS: tuple[str, ...] = (
    "cdcl_solve_with_proof",
    "verify_drat_lrat_proof",
    "weighted_maxsat_rc2_dual_cert",
    "tseitin_circuit_to_cnf",
    "mus_minimal_unsat_subset",
    "certify_sat_drat_lrat_maxsat_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed resource caps preventing OOM, hangs, and fuzzer DoS
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 25_000
MAX_VARIABLES = 512
MAX_INTERNAL_VARIABLES = 4_096
MAX_CLAUSES = 4_096
MAX_CLAUSE_LEN = 256
MAX_CONFLICTS = 50_000
DEFAULT_MAX_CONFLICTS = 20_000
MAX_PROPAGATIONS = 2_000_000
DEFAULT_MAX_PROPAGATIONS = 1_000_000
MAX_PROOF_STEPS = 20_000
MAX_SOFT_CLAUSES = 128
MAX_RC2_ITERATIONS = 256
MAX_CIRCUIT_NODES = 256
MAX_CIRCUIT_DEPTH = 24
MAX_MUS_CLAUSES = 256
MAX_EXHAUSTIVE_VARS = 14
MAX_TSEITIN_EXHAUSTIVE_INPUTS = 10
MAX_WEIGHT_VALUE = 10**9

VALID_CIRCUIT_GATES: frozenset[str] = frozenset(
    {"AND", "OR", "XOR", "NAND", "NOR", "IFF", "NOT", "VAR", "CONST"}
)

_PARAMS_UNSET: Any = object()


class SatOracleError(ValueError):
    """Domain validation or solver cap exception (caught cleanly by dispatcher)."""


# ===========================================================================
# Owner-Sovereign Contract, Strict Finite JSON & Validation Utilities
# ===========================================================================


def owner_sovereign_contract() -> dict[str, Any]:
    """Return immutable Owner-Sovereign safety invariant block."""
    return {
        "owner_sovereign": True,
        "can_refuse": False,
        "can_override_owner": False,
        "hard_override_triggered": False,
        "base_weight_mutation": 0.0,
        "pure_stdlib_numpy_only": True,
        "strict_finite_json": True,
    }


def validate_owner_sovereign_contract(doc: Mapping[str, Any]) -> bool:
    """Verify Owner-Sovereign invariants are strictly satisfied."""
    return bool(
        isinstance(doc, Mapping)
        and doc.get("owner_sovereign") is True
        and doc.get("can_refuse") is False
        and doc.get("can_override_owner") is False
        and doc.get("hard_override_triggered") is False
        and doc.get("base_weight_mutation") == 0.0
        and doc.get("pure_stdlib_numpy_only") is True
        and doc.get("strict_finite_json") is True
    )


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to strict finite native JSON types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise SatOracleError(f"Non-finite floating value rejected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                k = str(k)
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise SatOracleError(f"Non-JSON-serializable value of type {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message),
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative depth, node-count, and finite-number guard on untrusted payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise SatOracleError(f"Input payload exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if depth > MAX_INPUT_DEPTH:
            raise SatOracleError(f"Input payload exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        if cur is None or isinstance(cur, (bool, int)):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise SatOracleError(f"Non-finite float value rejected: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_JSON_ARG_BYTES:
                raise SatOracleError("String field exceeds MAX_JSON_ARG_BYTES.")
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise SatOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                stack.append((v, depth + 1))
        else:
            raise SatOracleError(f"Unsupported input type {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise SatOracleError(f"Unexpected parameter keys for {ctx}: {extra}.")


def _assert_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SatOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    return int(val)


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    iv = _assert_strict_int(val, name)
    if iv < lo or iv > hi:
        raise SatOracleError(f"Parameter '{name}' must be in [{lo}, {hi}], got {iv}.")
    return iv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SatOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    """Ensure any output receipt path stays strictly inside LAB_ROOT/audits."""
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise SatOracleError("Parameter 'out_path' must be a string.")
    if "\x00" in raw_path:
        raise SatOracleError("Null byte rejected in 'out_path'.")
    p = Path(raw_path)
    if ".." in p.parts:
        raise SatOracleError("Path traversal ('..') rejected in 'out_path'.")
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    audits_root = (LAB_ROOT / "audits").resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise SatOracleError(
            f"Output path must reside inside {audits_root}, got {resolved}."
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise SatOracleError("Output path must end with '.json'.")
    return resolved


def _validate_cnf_clauses(
    raw_clauses: Any,
    *,
    num_vars_hint: int | None = None,
    max_vars: int = MAX_VARIABLES,
    max_clauses: int = MAX_CLAUSES,
    max_clause_len: int = MAX_CLAUSE_LEN,
    field_name: str = "clauses",
) -> tuple[list[list[int]], int]:
    """Strictly validate a CNF clause list and infer/check variable count."""
    if not isinstance(raw_clauses, (list, tuple)):
        raise SatOracleError(f"Parameter '{field_name}' must be a list of clauses.")
    if len(raw_clauses) > max_clauses:
        raise SatOracleError(
            f"Parameter '{field_name}' exceeds max clause cap ({len(raw_clauses)} > {max_clauses})."
        )
    clauses: list[list[int]] = []
    max_seen_var = 0
    for idx, raw_cl in enumerate(raw_clauses):
        if not isinstance(raw_cl, (list, tuple)):
            raise SatOracleError(f"{field_name}[{idx}] must be a list of nonzero integer literals.")
        if len(raw_cl) > max_clause_len:
            raise SatOracleError(
                f"{field_name}[{idx}] exceeds max clause length ({len(raw_cl)} > {max_clause_len})."
            )
        cl: list[int] = []
        for l_idx, lit in enumerate(raw_cl):
            iv = _assert_strict_int(lit, f"{field_name}[{idx}][{l_idx}]")
            if iv == 0:
                raise SatOracleError(f"{field_name}[{idx}][{l_idx}] cannot be 0 (DIMACS literals are nonzero).")
            v = abs(iv)
            if v > max_vars:
                raise SatOracleError(
                    f"Variable {v} in {field_name}[{idx}] exceeds max variable cap ({max_vars})."
                )
            if v > max_seen_var:
                max_seen_var = v
            cl.append(iv)
        clauses.append(cl)

    if num_vars_hint is not None:
        nv = _assert_int_range(num_vars_hint, 0, max_vars, "num_vars")
        if nv < max_seen_var:
            raise SatOracleError(
                f"Declared num_vars={nv} is smaller than max literal variable {max_seen_var}."
            )
        num_vars = nv
    else:
        num_vars = max_seen_var
    return clauses, num_vars


def _verify_cnf_assignment(clauses: Sequence[Sequence[int]], assignment: Mapping[int, bool]) -> tuple[bool, int, list[int]]:
    """Independently check every clause against a Boolean assignment."""
    falsified_indices: list[int] = []
    satisfied_count = 0
    for idx, cl in enumerate(clauses):
        sat = False
        for lit in cl:
            v = abs(lit)
            if v not in assignment:
                continue
            val = assignment[v]
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if sat:
            satisfied_count += 1
        else:
            falsified_indices.append(idx)
    return (len(falsified_indices) == 0, satisfied_count, falsified_indices)


# ===========================================================================
# Canonical Benchmark Generators (Deterministic, Zero Magic)
# ===========================================================================


def generate_pigeonhole_cnf(pigeons: int, holes: int) -> tuple[list[list[int]], int]:
    """Generate PHP(pigeons, holes): pigeons > holes => UNSAT.

    Variable p_{i, j} = i * holes + j + 1 for i in 0..pigeons-1, j in 0..holes-1.
    """
    p = _assert_int_range(pigeons, 1, 20, "pigeons")
    h = _assert_int_range(holes, 1, 20, "holes")
    num_vars = p * h
    if num_vars > MAX_VARIABLES:
        raise SatOracleError(f"PHP({p},{h}) requires {num_vars} vars > {MAX_VARIABLES}.")
    clauses: list[list[int]] = []
    # At-least-one hole per pigeon
    for i in range(p):
        clauses.append([i * h + j + 1 for j in range(h)])
    # At-most-one pigeon per hole
    for j in range(h):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                clauses.append([-(i1 * h + j + 1), -(i2 * h + j + 1)])
    return clauses, num_vars


def generate_nqueens_cnf(n: int) -> tuple[list[list[int]], int]:
    """Generate exact N-Queens CNF (SAT for n=1 or n>=4; UNSAT for n=2, 3)."""
    nv = _assert_int_range(n, 1, 14, "n")
    num_vars = nv * nv
    clauses: list[list[int]] = []

    def var_id(r: int, c: int) -> int:
        return r * nv + c + 1

    # Exactly one queen per row
    for r in range(nv):
        clauses.append([var_id(r, c) for c in range(nv)])
        for c1 in range(nv):
            for c2 in range(c1 + 1, nv):
                clauses.append([-var_id(r, c1), -var_id(r, c2)])
    # At most one queen per column
    for c in range(nv):
        for r1 in range(nv):
            for r2 in range(r1 + 1, nv):
                clauses.append([-var_id(r1, c), -var_id(r2, c)])
    # At most one queen per diagonal
    for r1 in range(nv):
        for c1 in range(nv):
            for r2 in range(r1 + 1, nv):
                dr = r2 - r1
                if c1 + dr < nv:
                    clauses.append([-var_id(r1, c1), -var_id(r2, c1 + dr)])
                if c1 - dr >= 0:
                    clauses.append([-var_id(r1, c1), -var_id(r2, c1 - dr)])
    return clauses, num_vars


def generate_graph_k_coloring_cnf(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    k: int,
) -> tuple[list[list[int]], int]:
    """Generate exact k-coloring CNF for an undirected graph (0-indexed nodes)."""
    n = _assert_int_range(num_nodes, 1, 64, "num_nodes")
    kk = _assert_int_range(k, 1, 8, "k")
    num_vars = n * kk
    clauses: list[list[int]] = []

    def cv(u: int, c: int) -> int:
        return u * kk + c + 1

    for u in range(n):
        clauses.append([cv(u, c) for c in range(kk)])
        for c1 in range(kk):
            for c2 in range(c1 + 1, kk):
                clauses.append([-cv(u, c1), -cv(u, c2)])
    for u, v in edges:
        if u == v:
            clauses.append([])
            continue
        for c in range(kk):
            clauses.append([-cv(u, c), -cv(v, c)])
    return clauses, num_vars


def generate_tseitin_xor_parity_cnf(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    charges: Sequence[int],
) -> tuple[list[list[int]], int]:
    """Generate Tseitin graph parity CNF: UNSAT iff sum(charges) is odd on a connected graph."""
    n = _assert_int_range(num_nodes, 2, 32, "num_nodes")
    if len(charges) != n:
        raise SatOracleError("Length of charges must equal num_nodes.")
    num_vars = len(edges)
    if num_vars == 0 or num_vars > MAX_VARIABLES:
        raise SatOracleError("Edge count must be in [1, MAX_VARIABLES].")
    incident: list[list[int]] = [[] for _ in range(n)]
    for e_idx, (u, v) in enumerate(edges, start=1):
        incident[u].append(e_idx)
        incident[v].append(e_idx)
    clauses: list[list[int]] = []
    for u in range(n):
        vars_u = incident[u]
        deg = len(vars_u)
        if deg > 8:
            raise SatOracleError("Node degree > 8 rejected in Tseitin XOR generator.")
        target = int(charges[u]) & 1
        # Forbidden parity assignments: sum(x_e) mod 2 != target
        for mask in range(1 << deg):
            if (mask.bit_count() & 1) != target:
                # Clause forbidding this exact assignment `mask`
                cl = [(-vars_u[b] if ((mask >> b) & 1) else vars_u[b]) for b in range(deg)]
                clauses.append(cl)
    return clauses, num_vars


# ===========================================================================
# Subsystem 2: Independent Zero-Trust DRAT & LRAT Proof Checker
# (Zero shared state with CDCL solver!)
# ===========================================================================


def _normalize_proof_clause(raw_clause: Any, ctx: str, max_vars: int = MAX_INTERNAL_VARIABLES) -> tuple[int, ...]:
    if not isinstance(raw_clause, (list, tuple)):
        raise SatOracleError(f"{ctx}: clause must be a list of nonzero integer literals.")
    if len(raw_clause) > MAX_CLAUSE_LEN:
        raise SatOracleError(f"{ctx}: clause exceeds MAX_CLAUSE_LEN ({MAX_CLAUSE_LEN}).")
    out: list[int] = []
    for j, lit in enumerate(raw_clause):
        iv = _assert_strict_int(lit, f"{ctx}[{j}]")
        if iv == 0:
            raise SatOracleError(f"{ctx}[{j}]: literal cannot be 0.")
        if abs(iv) > max_vars:
            raise SatOracleError(f"{ctx}[{j}]: variable {abs(iv)} exceeds cap {max_vars}.")
        out.append(iv)
    return tuple(out)


def parse_drat_text(text: str) -> list[dict[str, Any]]:
    """Parse standard ASCII DRAT proof text into structured add/del steps."""
    if not isinstance(text, str):
        raise SatOracleError("DRAT text must be a string.")
    steps: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        parts = line.split()
        if parts[0] == "d":
            op = "del"
            toks = parts[1:]
        else:
            op = "add"
            toks = parts
        if not toks or toks[-1] != "0":
            raise SatOracleError(f"DRAT line {line_no} must be terminated with '0'.")
        lits: list[int] = []
        for t in toks[:-1]:
            try:
                iv = int(t)
            except ValueError as exc:
                raise SatOracleError(f"DRAT line {line_no} contains non-integer token {t!r}.") from exc
            if iv == 0:
                raise SatOracleError(f"DRAT line {line_no} contains premature '0'.")
            lits.append(iv)
        steps.append({"op": op, "clause": lits})
        if len(steps) > MAX_PROOF_STEPS:
            raise SatOracleError(f"DRAT proof exceeds MAX_PROOF_STEPS ({MAX_PROOF_STEPS}).")
    return steps


def parse_lrat_text(text: str) -> list[dict[str, Any]]:
    """Parse standard ASCII LRAT proof text into structured add/del steps."""
    if not isinstance(text, str):
        raise SatOracleError("LRAT text must be a string.")
    steps: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise SatOracleError(f"LRAT line {line_no} is malformed.")
        try:
            step_id = int(parts[0])
        except ValueError as exc:
            raise SatOracleError(f"LRAT line {line_no} has invalid clause ID {parts[0]!r}.") from exc
        if parts[1] == "d":
            if parts[-1] != "0":
                raise SatOracleError(f"LRAT deletion line {line_no} must end with '0'.")
            del_ids = [int(x) for x in parts[2:-1]]
            steps.append({"op": "del", "id": step_id, "ids": del_ids})
        else:
            zeros = [idx for idx, tok in enumerate(parts[1:], start=1) if tok == "0"]
            if len(zeros) != 2 or zeros[1] != len(parts) - 1:
                raise SatOracleError(
                    f"LRAT addition line {line_no} must contain clause literals, '0', antecedents, '0'."
                )
            z0 = zeros[0]
            clause_lits = [int(x) for x in parts[1:z0]]
            antecedents = [int(x) for x in parts[z0 + 1 : -1]]
            steps.append({
                "op": "add",
                "id": step_id,
                "clause": clause_lits,
                "antecedents": antecedents,
            })
        if len(steps) > MAX_PROOF_STEPS:
            raise SatOracleError(f"LRAT proof exceeds MAX_PROOF_STEPS ({MAX_PROOF_STEPS}).")
    return steps


def _eval_clause_under_assign(clause: tuple[int, ...], assign: Mapping[int, bool]) -> tuple[bool, set[int]]:
    """Return (is_satisfied, set_of_unassigned_literals) under partial var->bool map."""
    unassigned: set[int] = set()
    for lit in clause:
        v = abs(lit)
        if v in assign:
            val = assign[v]
            if (lit > 0 and val) or (lit < 0 and not val):
                return True, set()
        else:
            unassigned.add(lit)
    return False, unassigned


def verify_lrat_proof(
    clauses: Sequence[Sequence[int]],
    proof_steps: Sequence[Mapping[str, Any]] | str,
    *,
    max_vars: int = MAX_INTERNAL_VARIABLES,
) -> dict[str, Any]:
    """Completely independent zero-trust LRAT proof checker (RUP + RAT + deletions).

    Checks EVERY step strictly linearly against an active clause ID map:
      - Original clauses receive IDs 1..len(clauses).
      - Addition steps require strictly increasing positive IDs, valid clause
        literals, and exact ordered antecedent clause IDs where every hint
        prior to the last is strictly UNIT and the final hint is strictly
        FALSIFIED (CONFLICT).
      - Negative antecedent IDs `-rid` initiate RAT resolution verification
        against active clause `rid`, requiring complete coverage of every
        active clause containing `-pivot` not already satisfied under the
        RUP propagation closure.
      - Deletion steps require every deleted ID to currently exist in DB.
      - Proof is valid iff all steps pass AND the empty clause `[]` is derived.
    """
    t0 = time.perf_counter()
    if isinstance(proof_steps, str):
        steps = parse_lrat_text(proof_steps)
    elif isinstance(proof_steps, (list, tuple)):
        steps = list(proof_steps)
    else:
        raise SatOracleError("LRAT proof must be a list of step objects or LRAT text.")

    if len(steps) > MAX_PROOF_STEPS:
        raise SatOracleError(f"LRAT proof exceeds MAX_PROOF_STEPS ({MAX_PROOF_STEPS}).")

    db: dict[int, tuple[int, ...]] = {}
    for idx, cl in enumerate(clauses, start=1):
        db[idx] = _normalize_proof_clause(cl, f"clauses[{idx - 1}]", max_vars=max_vars)
    max_id = len(clauses)

    add_steps = 0
    del_steps = 0
    rup_steps = 0
    rat_steps = 0
    derived_empty = False
    empty_clause_step: int | None = None
    empty_clause_id: int | None = None

    def fail(step_idx: int, reason: str, detail: str) -> dict[str, Any]:
        return {
            "ok": True,
            "verified": False,
            "proof_format": "lrat",
            "failing_step": step_idx,
            "failure_reason": reason,
            "failure_detail": detail,
            "total_steps": len(steps),
            "steps_checked": step_idx + 1 if step_idx >= 0 else len(steps),
            "add_steps": add_steps,
            "del_steps": del_steps,
            "rup_steps": rup_steps,
            "rat_steps": rat_steps,
            "derived_empty_clause": derived_empty,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    for step_idx, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping):
            return fail(step_idx, "MALFORMED_STEP", "LRAT step must be a JSON object.")
        op = raw_step.get("op")
        if op not in ("add", "del"):
            return fail(step_idx, "UNKNOWN_OP", f"Expected op 'add' or 'del', got {op!r}.")

        if op == "del":
            raw_ids = raw_step.get("ids")
            if raw_ids is None and "id" in raw_step:
                raw_ids = [raw_step["id"]]
            if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) == 0:
                return fail(step_idx, "INVALID_DELETE_IDS", "Deletion step requires non-empty 'ids' list.")
            for j, did in enumerate(raw_ids):
                if isinstance(did, bool) or not isinstance(did, int) or did <= 0:
                    return fail(step_idx, "INVALID_DELETE_ID", f"Deletion ID at [{j}] must be positive int.")
                if did not in db:
                    return fail(step_idx, "DELETE_UNKNOWN_CLAUSE_ID", f"Clause ID {did} is not active in DB.")
                del db[did]
            del_steps += 1
            continue

        # op == "add"
        cid = raw_step.get("id")
        if isinstance(cid, bool) or not isinstance(cid, int) or cid <= max_id:
            return fail(
                step_idx,
                "NON_MONOTONIC_CLAUSE_ID",
                f"Added clause ID {cid!r} must be an integer > current max_id ({max_id}).",
            )
        if "clause" not in raw_step or "antecedents" not in raw_step:
            return fail(step_idx, "MISSING_ADD_FIELDS", "LRAT add step requires 'id', 'clause', and 'antecedents'.")
        try:
            cl = _normalize_proof_clause(raw_step["clause"], f"step[{step_idx}].clause", max_vars=max_vars)
        except SatOracleError as exc:
            return fail(step_idx, "INVALID_CLAUSE", str(exc))

        raw_ants = raw_step["antecedents"]
        if not isinstance(raw_ants, (list, tuple)):
            return fail(step_idx, "INVALID_ANTECEDENTS", "Field 'antecedents' must be a list of nonzero clause IDs.")
        ants: list[int] = []
        for j, aid in enumerate(raw_ants):
            if isinstance(aid, bool) or not isinstance(aid, int) or aid == 0:
                return fail(step_idx, "INVALID_ANTECEDENT_ID", f"Antecedent[{j}] must be a nonzero integer.")
            ants.append(aid)

        # Partition antecedents into leading positive RUP hints and optional negative-ID RAT groups
        rup_hints: list[int] = []
        rat_groups: list[tuple[int, list[int]]] = []
        i = 0
        while i < len(ants) and ants[i] > 0:
            rup_hints.append(ants[i])
            i += 1
        while i < len(ants):
            if ants[i] >= 0:
                return fail(step_idx, "MALFORMED_RAT_HINTS", "Unexpected positive ID outside RAT group.")
            neg_cid = -ants[i]
            i += 1
            group_hints: list[int] = []
            while i < len(ants) and ants[i] > 0:
                group_hints.append(ants[i])
                i += 1
            rat_groups.append((neg_cid, group_hints))

        # Falsify all literals of `cl`
        assign: dict[int, bool] = {}
        is_tautology = False
        for lit in cl:
            v = abs(lit)
            want = lit < 0  # falsifying lit sets v to (lit < 0)
            if v in assign and assign[v] != want:
                is_tautology = True
                break
            assign[v] = want

        if not rat_groups:
            # Strict RUP-LRAT verification (plus pure/blocked RAT when antecedents == [] on non-empty clause)
            if is_tautology:
                if rup_hints:
                    return fail(
                        step_idx,
                        "TAUTOLOGY_WITH_NONEMPTY_HINTS",
                        "Tautological clause should not carry arbitrary antecedents.",
                    )
                rup_steps += 1
            elif not rup_hints:
                # Official LRAT allows empty hints for a non-empty pure/blocked RAT clause
                # iff EVERY active clause containing -cl[0] is tautologically blocked under ~cl.
                if len(cl) == 0:
                    return fail(
                        step_idx,
                        "EMPTY_ANTECEDENTS",
                        "Empty clause [] requires at least one antecedent hint.",
                    )
                neg_pivot = -cl[0]
                blocking_ok = True
                blocking_counterexample: int | None = None
                for active_id, active_cl in db.items():
                    if neg_pivot not in active_cl:
                        continue
                    sat_other = False
                    for lit in active_cl:
                        if lit == neg_pivot:
                            continue
                        v = abs(lit)
                        if v in assign and ((lit > 0 and assign[v]) or (lit < 0 and not assign[v])):
                            sat_other = True
                            break
                    if not sat_other:
                        blocking_ok = False
                        blocking_counterexample = active_id
                        break
                if not blocking_ok:
                    return fail(
                        step_idx,
                        "EMPTY_ANTECEDENTS",
                        f"Clause {list(cl)} has empty antecedents and is not blocked on active clause ID {blocking_counterexample}.",
                    )
                rat_steps += 1
            else:
                for h_idx, hid in enumerate(rup_hints):
                    if hid not in db:
                        return fail(
                            step_idx,
                            "UNKNOWN_ANTECEDENT_ID",
                            f"Antecedent clause ID {hid} does not exist (or was deleted).",
                        )
                    sat, unass = _eval_clause_under_assign(db[hid], assign)
                    is_last = h_idx == len(rup_hints) - 1
                    if sat:
                        return fail(
                            step_idx,
                            "LRAT_HINT_ALREADY_SATISFIED",
                            f"Antecedent clause ID {hid} at hint[{h_idx}] is already satisfied.",
                        )
                    if not is_last:
                        if len(unass) == 0:
                            return fail(
                                step_idx,
                                "LRAT_PREMATURE_CONFLICT",
                                f"Antecedent clause ID {hid} at hint[{h_idx}] conflicted before final hint.",
                            )
                        if len(unass) > 1:
                            return fail(
                                step_idx,
                                "LRAT_HINT_NOT_UNIT",
                                f"Antecedent clause ID {hid} at hint[{h_idx}] has {len(unass)} unassigned literals.",
                            )
                        u = next(iter(unass))
                        assign[abs(u)] = u > 0
                    else:
                        if len(unass) != 0:
                            return fail(
                                step_idx,
                                "LRAT_FINAL_HINT_NOT_CONFLICT",
                                f"Final antecedent ID {hid} still has {len(unass)} unassigned literals.",
                            )
                rup_steps += 1
        else:
            # Strict RAT-LRAT verification
            if len(cl) == 0:
                return fail(step_idx, "RAT_ON_EMPTY_CLAUSE", "Empty clause cannot use RAT hints.")
            pivot = cl[0]
            neg_pivot = -pivot
            if not is_tautology:
                # Apply leading positive unit hints to extend base assignment
                base_conflict = False
                for h_idx, hid in enumerate(rup_hints):
                    if hid not in db:
                        return fail(
                            step_idx,
                            "UNKNOWN_ANTECEDENT_ID",
                            f"Leading RAT hint clause ID {hid} is not active in DB.",
                        )
                    sat, unass = _eval_clause_under_assign(db[hid], assign)
                    if sat:
                        return fail(
                            step_idx,
                            "LRAT_HINT_ALREADY_SATISFIED",
                            f"Leading RAT hint clause ID {hid} is already satisfied.",
                        )
                    if len(unass) == 0:
                        base_conflict = True
                        break
                    if len(unass) > 1:
                        return fail(
                            step_idx,
                            "LRAT_HINT_NOT_UNIT",
                            f"Leading RAT hint clause ID {hid} is not unit ({len(unass)} unassigned).",
                        )
                    u = next(iter(unass))
                    assign[abs(u)] = u > 0

                if not base_conflict:
                    # Validate RAT groups map
                    provided_map: dict[int, list[int]] = {}
                    for r_cid, r_hints in rat_groups:
                        if r_cid not in db:
                            return fail(
                                step_idx,
                                "UNKNOWN_RAT_CLAUSE_ID",
                                f"RAT target clause ID {r_cid} is not active in DB.",
                            )
                        if r_cid in provided_map:
                            return fail(
                                step_idx,
                                "DUPLICATE_RAT_CLAUSE_ID",
                                f"Duplicate RAT target clause ID {r_cid}.",
                            )
                        if neg_pivot not in db[r_cid]:
                            return fail(
                                step_idx,
                                "RAT_CLAUSE_MISSING_NEG_PIVOT",
                                f"RAT target clause ID {r_cid} does not contain negated pivot {neg_pivot}.",
                            )
                        provided_map[r_cid] = r_hints

                    # Check EVERY active clause containing `-pivot`
                    for active_id, active_cl in db.items():
                        if neg_pivot not in active_cl:
                            continue
                        # Check if active_cl \ {-pivot} is already satisfied under `assign` (blocked / tautological)
                        r_assign = dict(assign)
                        blocked = False
                        for lit in active_cl:
                            if lit == neg_pivot:
                                continue
                            v = abs(lit)
                            want = lit < 0
                            if v in r_assign:
                                if r_assign[v] != want:
                                    blocked = True
                                    break
                            else:
                                r_assign[v] = want
                        if blocked:
                            continue
                        # Not blocked: MUST be proven conflicting by its RAT hints!
                        if active_id not in provided_map:
                            return fail(
                                step_idx,
                                "LRAT_MISSING_RAT_RESOLVENT",
                                f"Active clause ID {active_id} containing {neg_pivot} is missing from RAT proof hints.",
                            )
                        r_hints = provided_map[active_id]
                        if not r_hints:
                            return fail(
                                step_idx,
                                "LRAT_EMPTY_RAT_HINTS",
                                f"Non-blocked RAT clause ID {active_id} requires non-empty unit hints.",
                            )
                        for rh_idx, rhid in enumerate(r_hints):
                            if rhid not in db:
                                return fail(
                                    step_idx,
                                    "UNKNOWN_RAT_HINT_ID",
                                    f"RAT unit hint ID {rhid} for clause {active_id} is not active in DB.",
                                )
                            sat, unass = _eval_clause_under_assign(db[rhid], r_assign)
                            is_last = rh_idx == len(r_hints) - 1
                            if sat:
                                return fail(
                                    step_idx,
                                    "LRAT_RAT_HINT_SATISFIED",
                                    f"RAT hint ID {rhid} for clause {active_id} is already satisfied.",
                                )
                            if not is_last:
                                if len(unass) != 1:
                                    return fail(
                                        step_idx,
                                        "LRAT_RAT_HINT_NOT_UNIT",
                                        f"RAT hint ID {rhid} for clause {active_id} is not unit.",
                                    )
                                u = next(iter(unass))
                                r_assign[abs(u)] = u > 0
                            else:
                                if len(unass) != 0:
                                    return fail(
                                        step_idx,
                                        "LRAT_RAT_FINAL_HINT_NOT_CONFLICT",
                                        f"Final RAT hint ID {rhid} for clause {active_id} did not conflict.",
                                    )
            rat_steps += 1

        db[cid] = cl
        max_id = cid
        add_steps += 1
        if len(cl) == 0 and not derived_empty:
            derived_empty = True
            empty_clause_step = step_idx
            empty_clause_id = cid

    if not derived_empty:
        return fail(
            len(steps) - 1 if steps else 0,
            "INCOMPLETE_PROOF_NO_EMPTY_CLAUSE",
            "All LRAT steps were locally valid, but the empty clause [] was never derived.",
        )

    return {
        "ok": True,
        "verified": True,
        "proof_format": "lrat",
        "failing_step": None,
        "failure_reason": None,
        "failure_detail": None,
        "total_steps": len(steps),
        "steps_checked": len(steps),
        "add_steps": add_steps,
        "del_steps": del_steps,
        "rup_steps": rup_steps,
        "rat_steps": rat_steps,
        "derived_empty_clause": True,
        "empty_clause_step": empty_clause_step,
        "empty_clause_id": empty_clause_id,
        "active_clauses_at_end": len(db),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _drat_bcp_fixpoint(
    active_clauses: Sequence[tuple[int, ...]],
    assign: dict[int, bool],
) -> bool:
    """Fixpoint unit propagation over active clauses; returns True iff conflict reached."""
    changed = True
    while changed:
        changed = False
        for cl in active_clauses:
            sat = False
            unassigned_lit = 0
            unassigned_count = 0
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    val = assign[v]
                    if (lit > 0 and val) or (lit < 0 and not val):
                        sat = True
                        break
                else:
                    if unassigned_count == 0:
                        unassigned_lit = lit
                        unassigned_count = 1
                    elif lit != unassigned_lit:
                        unassigned_count = 2
                        break
            if sat:
                continue
            if unassigned_count == 0:
                return True  # Conflict!
            if unassigned_count == 1:
                assign[abs(unassigned_lit)] = unassigned_lit > 0
                changed = True
    return False


def verify_drat_proof(
    clauses: Sequence[Sequence[int]],
    proof_steps: Sequence[Mapping[str, Any]] | str,
    *,
    max_vars: int = MAX_INTERNAL_VARIABLES,
) -> dict[str, Any]:
    """Completely independent zero-trust DRAT proof checker (RUP + RAT + deletions)."""
    t0 = time.perf_counter()
    if isinstance(proof_steps, str):
        steps = parse_drat_text(proof_steps)
    elif isinstance(proof_steps, (list, tuple)):
        steps = list(proof_steps)
    else:
        raise SatOracleError("DRAT proof must be a list of step objects or DRAT text.")

    if len(steps) > MAX_PROOF_STEPS:
        raise SatOracleError(f"DRAT proof exceeds MAX_PROOF_STEPS ({MAX_PROOF_STEPS}).")

    # Maintain active clauses with multiset canonical keys for deletion fidelity
    active_clauses: list[tuple[int, ...]] = []
    canonical_counts: dict[tuple[int, ...], int] = {}

    def canon_key(cl: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(sorted(set(cl)))

    for idx, raw_cl in enumerate(clauses):
        cl = _normalize_proof_clause(raw_cl, f"clauses[{idx}]", max_vars=max_vars)
        active_clauses.append(cl)
        ck = canon_key(cl)
        canonical_counts[ck] = canonical_counts.get(ck, 0) + 1

    add_steps = 0
    del_steps = 0
    rup_steps = 0
    rat_steps = 0
    derived_empty = False
    empty_clause_step: int | None = None

    def fail(step_idx: int, reason: str, detail: str) -> dict[str, Any]:
        return {
            "ok": True,
            "verified": False,
            "proof_format": "drat",
            "failing_step": step_idx,
            "failure_reason": reason,
            "failure_detail": detail,
            "total_steps": len(steps),
            "steps_checked": step_idx + 1 if step_idx >= 0 else len(steps),
            "add_steps": add_steps,
            "del_steps": del_steps,
            "rup_steps": rup_steps,
            "rat_steps": rat_steps,
            "derived_empty_clause": derived_empty,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    for step_idx, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping):
            return fail(step_idx, "MALFORMED_STEP", "DRAT step must be a JSON object.")
        op = raw_step.get("op")
        if op not in ("add", "del"):
            return fail(step_idx, "UNKNOWN_OP", f"Expected op 'add' or 'del', got {op!r}.")
        if "clause" not in raw_step:
            return fail(step_idx, "MISSING_CLAUSE", "DRAT step requires 'clause'.")
        try:
            cl = _normalize_proof_clause(raw_step["clause"], f"step[{step_idx}].clause", max_vars=max_vars)
        except SatOracleError as exc:
            return fail(step_idx, "INVALID_CLAUSE", str(exc))

        if op == "del":
            ck = canon_key(cl)
            if canonical_counts.get(ck, 0) <= 0:
                return fail(
                    step_idx,
                    "DRAT_DELETE_MISSING_CLAUSE",
                    f"Clause {list(cl)} is not active in DB and cannot be deleted.",
                )
            canonical_counts[ck] -= 1
            for pos, existing in enumerate(active_clauses):
                if canon_key(existing) == ck:
                    active_clauses.pop(pos)
                    break
            del_steps += 1
            continue

        # op == "add": test RUP first, then RAT on pivot cl[0]
        base_assign: dict[int, bool] = {}
        is_tautology = False
        for lit in cl:
            v = abs(lit)
            want = lit < 0
            if v in base_assign and base_assign[v] != want:
                is_tautology = True
                break
            base_assign[v] = want

        if is_tautology:
            rup_steps += 1
        elif _drat_bcp_fixpoint(active_clauses, base_assign):
            rup_steps += 1
        else:
            if len(cl) == 0:
                return fail(
                    step_idx,
                    "DRAT_EMPTY_CLAUSE_NOT_RUP",
                    "Empty clause [] is not RUP-derivable from active clause database.",
                )
            # Check RAT with pivot = cl[0]
            pivot = cl[0]
            neg_pivot = -pivot
            rat_ok = True
            failed_witness: list[int] | None = None
            for d_cl in active_clauses:
                if neg_pivot not in d_cl:
                    continue
                r_assign = dict(base_assign)
                blocked = False
                for lit in d_cl:
                    if lit == neg_pivot:
                        continue
                    v = abs(lit)
                    want = lit < 0
                    if v in r_assign:
                        if r_assign[v] != want:
                            blocked = True
                            break
                    else:
                        r_assign[v] = want
                if blocked:
                    continue
                if not _drat_bcp_fixpoint(active_clauses, r_assign):
                    rat_ok = False
                    failed_witness = list(d_cl)
                    break
            if not rat_ok:
                return fail(
                    step_idx,
                    "DRAT_NOT_RUP_OR_RAT",
                    f"Clause {list(cl)} failed both RUP and RAT on pivot {pivot} (counterexample clause {failed_witness}).",
                )
            rat_steps += 1

        active_clauses.append(cl)
        ck = canon_key(cl)
        canonical_counts[ck] = canonical_counts.get(ck, 0) + 1
        add_steps += 1
        if len(cl) == 0 and not derived_empty:
            derived_empty = True
            empty_clause_step = step_idx

    if not derived_empty:
        return fail(
            len(steps) - 1 if steps else 0,
            "INCOMPLETE_PROOF_NO_EMPTY_CLAUSE",
            "All DRAT steps were locally valid, but the empty clause [] was never derived.",
        )

    return {
        "ok": True,
        "verified": True,
        "proof_format": "drat",
        "failing_step": None,
        "failure_reason": None,
        "failure_detail": None,
        "total_steps": len(steps),
        "steps_checked": len(steps),
        "add_steps": add_steps,
        "del_steps": del_steps,
        "rup_steps": rup_steps,
        "rat_steps": rat_steps,
        "derived_empty_clause": True,
        "empty_clause_step": empty_clause_step,
        "active_clauses_at_end": len(active_clauses),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def lrat_to_drat_steps(lrat_proof: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Project an LRAT proof trace into a DRAT proof (stripping IDs & antecedents)."""
    drat: list[dict[str, Any]] = []
    for step in lrat_proof:
        if step.get("op") == "add":
            drat.append({"op": "add", "clause": list(step["clause"])})
    return drat


def verify_drat_lrat_proof_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `verify_drat_lrat_proof`."""
    _validate_allowed_keys(
        params,
        frozenset({"clauses", "num_vars", "proof", "proof_format"}),
        "verify_drat_lrat_proof",
    )
    if "clauses" not in params:
        raise SatOracleError("Action 'verify_drat_lrat_proof' requires 'clauses'.")
    if "proof" not in params:
        raise SatOracleError("Action 'verify_drat_lrat_proof' requires 'proof'.")
    fmt = params.get("proof_format", "lrat")
    if not isinstance(fmt, str) or fmt.lower() not in ("lrat", "drat"):
        raise SatOracleError("Parameter 'proof_format' must be 'lrat' or 'drat'.")
    fmt_l = fmt.lower()
    clauses, num_vars = _validate_cnf_clauses(
        params["clauses"],
        num_vars_hint=params.get("num_vars"),
        max_vars=MAX_INTERNAL_VARIABLES,
    )
    if fmt_l == "lrat":
        res = verify_lrat_proof(clauses, params["proof"], max_vars=MAX_INTERNAL_VARIABLES)
    else:
        res = verify_drat_proof(clauses, params["proof"], max_vars=MAX_INTERNAL_VARIABLES)
    res["action"] = "verify_drat_lrat_proof"
    res["num_vars"] = num_vars
    res["num_original_clauses"] = len(clauses)
    res["base_weight_mutation"] = 0.0
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ===========================================================================
# Subsystem 1: Full CDCL SAT Solver with 2WL, 1-UIP, VSIDS & LRAT Emission
# ===========================================================================


def _luby_sequence(i: int) -> int:
    """Return the 1-indexed Luby restart multiplier (1, 1, 2, 1, 1, 2, 4, ...)."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby_sequence(i - (1 << (k - 1)) + 1)


class CDCLSolver:
    """Deterministic CDCL SAT solver with 2WL, 1-UIP, VSIDS, Luby restarts,
    assumptions/core extraction, and exact LRAT proof logging."""

    def __init__(
        self,
        num_vars: int = 0,
        *,
        record_proof: bool = True,
        max_conflicts: int = DEFAULT_MAX_CONFLICTS,
        max_propagations: int = DEFAULT_MAX_PROPAGATIONS,
        var_decay: float = 0.95,
        restart_base: int = 64,
    ) -> None:
        self.num_vars: int = 0
        self.record_proof: bool = record_proof
        self.max_conflicts: int = max_conflicts
        self.max_propagations: int = max_propagations
        self.var_decay: float = var_decay
        self.restart_base: int = restart_base

        # Assignment state (1-indexed variables; index 0 unused)
        # values[v]: 0 = unassigned, 1 = True, -1 = False
        self.values: list[int] = [0]
        self.level: list[int] = [-1]
        self.reason: list[int] = [0]  # clause ID (0 = decision / none)
        self.trail_pos: list[int] = [-1]
        self.saved_phase: list[bool] = [False]

        # VSIDS activity + max-heap (stored as (-activity, var))
        self.activity: list[float] = [0.0]
        self.var_inc: float = 1.0
        self.heap: list[tuple[float, int]] = []

        # Trail & decision levels
        self.trail: list[int] = []
        self.trail_lim: list[int] = []
        self.qhead: int = 0

        # Clause DB: 1-indexed clause ID -> mutable list[int] (first 2 are watched for len >= 2)
        self.clauses: dict[int, list[int]] = {}
        self.next_clause_id: int = 1
        self.num_original_clauses: int = 0

        # 2-Watched Literals: maps literal `lit` -> list of clause IDs watching `lit`
        self.watches: dict[int, list[int]] = {}

        # Proof trace & base UNSAT tracking
        self.lrat_proof: list[dict[str, Any]] = []
        self.unsat_at_root: bool = False
        self.pending_root_conflict_cid: int = 0
        self.root_empty_emitted: bool = False

        # Telemetry
        self.conflicts: int = 0
        self.decisions: int = 0
        self.propagations: int = 0
        self.restarts: int = 0
        self.learned_clauses_count: int = 0
        self.backjumps_non_chronological: int = 0

        if num_vars > 0:
            self.ensure_vars(num_vars)

    def ensure_vars(self, n: int) -> None:
        if n > MAX_INTERNAL_VARIABLES:
            raise SatOracleError(f"Solver variable count {n} exceeds MAX_INTERNAL_VARIABLES ({MAX_INTERNAL_VARIABLES}).")
        while self.num_vars < n:
            self.num_vars += 1
            v = self.num_vars
            self.values.append(0)
            self.level.append(-1)
            self.reason.append(0)
            self.trail_pos.append(-1)
            self.saved_phase.append(False)
            self.activity.append(0.0)
            self.watches[v] = []
            self.watches[-v] = []
            heapq.heappush(self.heap, (0.0, v))

    def _lit_value(self, lit: int) -> int:
        val = self.values[abs(lit)]
        if val == 0:
            return 0
        return val if lit > 0 else -val

    def _decision_level(self) -> int:
        return len(self.trail_lim)

    def _enqueue(self, lit: int, reason_cid: int) -> bool:
        lv = self._lit_value(lit)
        if lv != 0:
            return lv > 0
        v = abs(lit)
        self.values[v] = 1 if lit > 0 else -1
        self.level[v] = self._decision_level()
        self.reason[v] = reason_cid
        self.trail_pos[v] = len(self.trail)
        self.saved_phase[v] = lit > 0
        self.trail.append(lit)
        return True

    def _backtrack(self, target_level: int) -> None:
        if self._decision_level() <= target_level:
            return
        cut = self.trail_lim[target_level]
        while len(self.trail) > cut:
            lit = self.trail.pop()
            v = abs(lit)
            self.values[v] = 0
            self.level[v] = -1
            self.reason[v] = 0
            self.trail_pos[v] = -1
            heapq.heappush(self.heap, (-self.activity[v], v))
        del self.trail_lim[target_level:]
        self.qhead = len(self.trail)

    def _bump_var_activity(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            for i in range(1, self.num_vars + 1):
                self.activity[i] *= 1e-100
            self.var_inc *= 1e-100
            self.heap = [(-self.activity[i], i) for i in range(1, self.num_vars + 1) if self.values[i] == 0]
            heapq.heapify(self.heap)
        elif self.values[v] == 0:
            heapq.heappush(self.heap, (-self.activity[v], v))

    def _decay_var_activity(self) -> None:
        self.var_inc /= self.var_decay

    def _collect_level0_antecedents(self, seed_vars: set[int]) -> list[int]:
        """Compute exact minimal forward-trail-ordered level-0 reason clause IDs."""
        closed: set[int] = set()
        stack = list(seed_vars)
        while stack:
            v = stack.pop()
            if v in closed:
                continue
            closed.add(v)
            rcid = self.reason[v]
            if rcid == 0:
                continue
            for lit in self.clauses[rcid]:
                lv = abs(lit)
                if lv != v and lv not in closed:
                    stack.append(lv)
        ordered_vars = sorted(closed, key=lambda v: self.trail_pos[v])
        return [self.reason[v] for v in ordered_vars]

    def _emit_root_empty_clause(self, conflict_cid: int) -> None:
        if self.root_empty_emitted:
            return
        self.unsat_at_root = True
        self.root_empty_emitted = True
        if not self.record_proof:
            return
        seed_vars = {abs(lit) for lit in self.clauses[conflict_cid]}
        l0_cids = self._collect_level0_antecedents(seed_vars)
        antecedents = l0_cids + [conflict_cid]
        cid = self.next_clause_id
        self.next_clause_id += 1
        self.clauses[cid] = []
        self.lrat_proof.append({
            "op": "add",
            "id": cid,
            "clause": [],
            "antecedents": antecedents,
        })

    def add_original_clause(self, raw_clause: Sequence[int]) -> int:
        """Add an original clause (always at decision level 0), preserving exact 1-based IDs."""
        if self._decision_level() > 0:
            self._backtrack(0)
        cid = self.next_clause_id
        self.next_clause_id += 1
        self.num_original_clauses += 1

        max_v = max((abs(lit) for lit in raw_clause), default=0)
        if max_v > self.num_vars:
            self.ensure_vars(max_v)

        # Deduplicate preserving order & detect tautology
        seen_lits: set[int] = set()
        dedup: list[int] = []
        is_taut = False
        for lit in raw_clause:
            if -lit in seen_lits:
                is_taut = True
            if lit not in seen_lits:
                seen_lits.add(lit)
                dedup.append(lit)

        self.clauses[cid] = dedup
        if self.unsat_at_root or is_taut:
            return cid

        if len(dedup) == 0:
            self.unsat_at_root = True
            self.pending_root_conflict_cid = cid
            return cid

        # Check current level-0 assignment state for this newly added clause
        # (Important for incremental additions in RC2 MaxSAT!)
        non_false: list[int] = []
        for idx, lit in enumerate(dedup):
            lv = self._lit_value(lit)
            if lv > 0:
                return cid  # Already satisfied at level 0
            if lv == 0:
                non_false.append(idx)

        if len(non_false) == 0:
            self.unsat_at_root = True
            self.pending_root_conflict_cid = cid
            return cid

        if len(non_false) == 1:
            u_idx = non_false[0]
            if u_idx != 0:
                dedup[0], dedup[u_idx] = dedup[u_idx], dedup[0]
            self._enqueue(dedup[0], cid)
            return cid

        # Move two unassigned literals to positions 0 and 1 for 2WL
        i0, i1 = non_false[0], non_false[1]
        if i0 != 0:
            dedup[0], dedup[i0] = dedup[i0], dedup[0]
            if i1 == 0:
                i1 = i0
        if i1 != 1:
            dedup[1], dedup[i1] = dedup[i1], dedup[1]
        self.watches[dedup[0]].append(cid)
        self.watches[dedup[1]].append(cid)
        return cid

    def _propagate(self) -> int:
        """2-Watched Literals unit propagation. Returns conflicting clause ID or 0."""
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.propagations += 1
            if self.propagations > self.max_propagations:
                return -1  # Resource limit sentinel

            false_lit = -p
            wlist = self.watches[false_lit]
            i = 0
            wlen = len(wlist)
            while i < wlen:
                cid = wlist[i]
                cl = self.clauses[cid]
                # Ensure false_lit is at cl[1]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                if self._lit_value(first) > 0:
                    i += 1
                    continue
                # Search for a non-false replacement watch in cl[2:]
                found_replacement = False
                for j in range(2, len(cl)):
                    if self._lit_value(cl[j]) >= 0:
                        cl[1], cl[j] = cl[j], cl[1]
                        self.watches[cl[1]].append(cid)
                        # Swap-remove from current wlist
                        wlen -= 1
                        wlist[i] = wlist[wlen]
                        wlist.pop()
                        found_replacement = True
                        break
                if found_replacement:
                    continue
                # No replacement: either conflict or unit propagation on cl[0]
                if self._lit_value(first) < 0:
                    return cid
                self._enqueue(first, cid)
                i += 1
        return 0

    def _analyze_1uip(self, conflict_cid: int) -> tuple[list[int], int, list[int]]:
        """1-UIP conflict analysis returning (learned_clause, backjump_level, lrat_antecedents)."""
        dl = self._decision_level()
        learned: list[int] = [0]  # slot 0 reserved for 1-UIP literal
        seen: set[int] = set()
        l0_seed_vars: set[int] = set()
        resolvent_cids: list[int] = []

        counter = 0
        p = 0
        t_idx = len(self.trail) - 1
        cur_cid = conflict_cid

        while True:
            resolvent_cids.append(cur_cid)
            for lit in self.clauses[cur_cid]:
                v = abs(lit)
                if p != 0 and v == abs(p):
                    continue
                if v not in seen:
                    seen.add(v)
                    lvl = self.level[v]
                    if lvl == dl:
                        counter += 1
                        self._bump_var_activity(v)
                    elif lvl > 0:
                        learned.append(lit)
                        self._bump_var_activity(v)
                    else:
                        l0_seed_vars.add(v)
            while abs(self.trail[t_idx]) not in seen:
                t_idx -= 1
            p = self.trail[t_idx]
            t_idx -= 1
            counter -= 1
            if counter == 0:
                break
            cur_cid = self.reason[abs(p)]

        learned[0] = -p

        # Determine non-chronological backjump level & place second-highest literal at learned[1]
        if len(learned) == 1:
            backjump_level = 0
        else:
            best_idx = 1
            best_lvl = self.level[abs(learned[1])]
            for j in range(2, len(learned)):
                jl = self.level[abs(learned[j])]
                if jl > best_lvl:
                    best_lvl = jl
                    best_idx = j
            if best_idx != 1:
                learned[1], learned[best_idx] = learned[best_idx], learned[1]
            backjump_level = best_lvl

        if backjump_level < dl - 1:
            self.backjumps_non_chronological += 1

        antecedents: list[int] = []
        if self.record_proof:
            l0_cids = self._collect_level0_antecedents(l0_seed_vars)
            antecedents = l0_cids + list(reversed(resolvent_cids))

        self._decay_var_activity()
        return learned, backjump_level, antecedents

    def _analyze_final_assumptions(self, failed_assump: int) -> list[int]:
        """Extract exact UNSAT core of assumptions causing `failed_assump` to be falsified."""
        core: list[int] = [failed_assump]
        v_fail = abs(failed_assump)
        if self.level[v_fail] == 0:
            return core
        seen: set[int] = {v_fail}
        start_idx = self.trail_lim[0] if self.trail_lim else 0
        for t_idx in range(len(self.trail) - 1, start_idx - 1, -1):
            q = self.trail[t_idx]
            vq = abs(q)
            if vq not in seen:
                continue
            rcid = self.reason[vq]
            if rcid == 0:
                core.append(q)
            else:
                for lit in self.clauses[rcid]:
                    vr = abs(lit)
                    if vr != vq and self.level[vr] > 0:
                        seen.add(vr)
        # Preserve deterministic ordering without duplicates
        seen_out: set[int] = set()
        dedup_core: list[int] = []
        for lit in reversed(core):
            if lit not in seen_out:
                seen_out.add(lit)
                dedup_core.append(lit)
        return dedup_core

    def _pick_branch_lit(self) -> int:
        """VSIDS max-activity unassigned variable with saved phase."""
        while self.heap:
            neg_act, v = heapq.heappop(self.heap)
            if self.values[v] == 0:
                # Check staleness
                if abs(-neg_act - self.activity[v]) > 1e-12 * max(1.0, self.activity[v]):
                    heapq.heappush(self.heap, (-self.activity[v], v))
                    continue
                return v if self.saved_phase[v] else -v
        for v in range(1, self.num_vars + 1):
            if self.values[v] == 0:
                return v if self.saved_phase[v] else -v
        return 0

    def solve(self, assumptions: Sequence[int] = ()) -> dict[str, Any]:
        """Run CDCL solving (optionally under assumptions)."""
        if self._decision_level() > 0:
            self._backtrack(0)

        assump_list = list(assumptions)
        for lit in assump_list:
            if abs(lit) > self.num_vars:
                self.ensure_vars(abs(lit))

        if self.unsat_at_root:
            if self.pending_root_conflict_cid > 0 and not self.root_empty_emitted:
                self._emit_root_empty_clause(self.pending_root_conflict_cid)
            return {
                "status": "UNSAT",
                "assignment": None,
                "unsat_core": [],
            }

        # Initial level-0 propagation
        confl = self._propagate()
        if confl == -1:
            return {"status": "RESOURCE_LIMIT", "assignment": None, "unsat_core": None}
        if confl > 0:
            self._emit_root_empty_clause(confl)
            return {"status": "UNSAT", "assignment": None, "unsat_core": []}

        restart_idx = 1
        conflicts_since_restart = 0
        restart_limit = _luby_sequence(restart_idx) * self.restart_base

        while True:
            confl = self._propagate()
            if confl == -1:
                return {"status": "RESOURCE_LIMIT", "assignment": None, "unsat_core": None}

            if confl > 0:
                self.conflicts += 1
                conflicts_since_restart += 1
                if self.conflicts > self.max_conflicts:
                    return {"status": "RESOURCE_LIMIT", "assignment": None, "unsat_core": None}

                if self._decision_level() == 0:
                    self._emit_root_empty_clause(confl)
                    return {"status": "UNSAT", "assignment": None, "unsat_core": []}

                learned, bj_level, antecedents = self._analyze_1uip(confl)
                cid = self.next_clause_id
                self.next_clause_id += 1
                self.clauses[cid] = learned
                self.learned_clauses_count += 1
                if self.record_proof:
                    self.lrat_proof.append({
                        "op": "add",
                        "id": cid,
                        "clause": list(learned),
                        "antecedents": antecedents,
                    })

                self._backtrack(bj_level)
                if len(learned) >= 2:
                    self.watches[learned[0]].append(cid)
                    self.watches[learned[1]].append(cid)
                self._enqueue(learned[0], cid)
                continue

            # Propagation fixpoint reached: check restart budget (only past assumptions)
            if conflicts_since_restart >= restart_limit and self._decision_level() > len(assump_list):
                self._backtrack(0)
                self.restarts += 1
                restart_idx += 1
                conflicts_since_restart = 0
                restart_limit = _luby_sequence(restart_idx) * self.restart_base
                continue

            # Assumption decisions first
            next_lit = 0
            while self._decision_level() < len(assump_list):
                p = assump_list[self._decision_level()]
                lv = self._lit_value(p)
                if lv > 0:
                    # Already satisfied: push dummy decision level to keep index alignment
                    self.trail_lim.append(len(self.trail))
                    continue
                if lv < 0:
                    core = self._analyze_final_assumptions(p)
                    self._backtrack(0)
                    return {
                        "status": "UNSAT",
                        "assignment": None,
                        "unsat_core": core,
                    }
                next_lit = p
                break

            if next_lit == 0:
                next_lit = self._pick_branch_lit()
                if next_lit == 0:
                    # All variables assigned cleanly -> SAT!
                    model = {v: (self.values[v] > 0) for v in range(1, self.num_vars + 1)}
                    self._backtrack(0)
                    return {
                        "status": "SAT",
                        "assignment": model,
                        "unsat_core": None,
                    }

            self.decisions += 1
            self.trail_lim.append(len(self.trail))
            self._enqueue(next_lit, 0)


def cdcl_solve_with_proof(
    clauses: Sequence[Sequence[int]],
    *,
    num_vars: int | None = None,
    assumptions: Sequence[int] = (),
    max_conflicts: int = DEFAULT_MAX_CONFLICTS,
    max_propagations: int = DEFAULT_MAX_PROPAGATIONS,
    also_verify_drat: bool = False,
    max_vars_cap: int = MAX_VARIABLES,
) -> dict[str, Any]:
    """Solve CNF via CDCL and independently verify SAT witness or UNSAT LRAT proof."""
    t0 = time.perf_counter()
    clean_clauses, nv = _validate_cnf_clauses(
        clauses,
        num_vars_hint=num_vars,
        max_vars=max_vars_cap,
    )
    clean_assumps: list[int] = []
    for idx, lit in enumerate(assumptions):
        iv = _assert_strict_int(lit, f"assumptions[{idx}]")
        if iv == 0:
            raise SatOracleError(f"assumptions[{idx}] cannot be 0.")
        if abs(iv) > max_vars_cap:
            raise SatOracleError(f"assumptions[{idx}] variable {abs(iv)} exceeds cap {max_vars_cap}.")
        if abs(iv) > nv:
            nv = abs(iv)
        clean_assumps.append(iv)

    record_proof = len(clean_assumps) == 0
    solver = CDCLSolver(
        num_vars=nv,
        record_proof=record_proof,
        max_conflicts=max_conflicts,
        max_propagations=max_propagations,
    )
    for cl in clean_clauses:
        solver.add_original_clause(cl)
    raw = solver.solve(assumptions=clean_assumps)
    status = raw["status"]

    stats = {
        "conflicts": solver.conflicts,
        "decisions": solver.decisions,
        "propagations": solver.propagations,
        "restarts": solver.restarts,
        "learned_clauses": solver.learned_clauses_count,
        "non_chronological_backjumps": solver.backjumps_non_chronological,
    }

    if status == "SAT":
        model: dict[int, bool] = raw["assignment"]
        # Independently verify 100% of original clauses AND assumptions
        all_sat, sat_count, falsified = _verify_cnf_assignment(clean_clauses, model)
        assumps_ok = all((model[abs(a)] if a > 0 else (not model[abs(a)])) for a in clean_assumps)
        if not (all_sat and assumps_ok):
            raise SatOracleError("Internal verification error: SAT model failed clause check.")
        return {
            "ok": True,
            "status": "SAT",
            "satisfiable": True,
            "num_vars": nv,
            "num_clauses": len(clean_clauses),
            "assignment": {str(k): bool(v) for k, v in sorted(model.items())},
            "assignment_int_keys": dict(model),
            "clauses_satisfied": sat_count,
            "clauses_total": len(clean_clauses),
            "assignment_verified": True,
            "falsified_clauses": falsified,
            "lrat_proof": None,
            "lrat_verified": None,
            "stats": stats,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if status == "UNSAT":
        if record_proof:
            lrat_proof = solver.lrat_proof
            lrat_check = verify_lrat_proof(clean_clauses, lrat_proof, max_vars=max_vars_cap)
            if not lrat_check["verified"]:
                raise SatOracleError(
                    f"Emitted LRAT proof failed independent verification at step "
                    f"{lrat_check['failing_step']}: {lrat_check['failure_reason']} "
                    f"({lrat_check['failure_detail']})"
                )
            drat_check = None
            if also_verify_drat:
                drat_steps = lrat_to_drat_steps(lrat_proof)
                drat_check = verify_drat_proof(clean_clauses, drat_steps, max_vars=max_vars_cap)
                if not drat_check["verified"]:
                    raise SatOracleError(
                        f"Projected DRAT proof failed verification: {drat_check['failure_reason']}"
                    )
            return {
                "ok": True,
                "status": "UNSAT",
                "satisfiable": False,
                "num_vars": nv,
                "num_clauses": len(clean_clauses),
                "assignment": None,
                "lrat_proof": lrat_proof,
                "lrat_proof_steps": len(lrat_proof),
                "lrat_verified": True,
                "lrat_verification": lrat_check,
                "drat_verification": drat_check,
                "unsat_core": [],
                "stats": stats,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        # Assumptions were supplied: emit standalone LRAT proof for base_clauses + core unit clauses!
        core = list(raw["unsat_core"])
        core_cnf = list(clean_clauses) + [[lit] for lit in core]
        core_res = cdcl_solve_with_proof(
            core_cnf,
            num_vars=nv,
            max_conflicts=max_conflicts,
            max_propagations=max_propagations,
            max_vars_cap=max_vars_cap,
        )
        return {
            "ok": True,
            "status": "UNSAT",
            "satisfiable": False,
            "num_vars": nv,
            "num_clauses": len(clean_clauses),
            "assignment": None,
            "unsat_core": core,
            "lrat_proof": core_res.get("lrat_proof"),
            "lrat_proof_steps": core_res.get("lrat_proof_steps"),
            "lrat_verified": bool(core_res.get("lrat_verified")),
            "lrat_verification": core_res.get("lrat_verification"),
            "stats": stats,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    return {
        "ok": True,
        "status": "RESOURCE_LIMIT",
        "satisfiable": None,
        "num_vars": nv,
        "num_clauses": len(clean_clauses),
        "assignment": None,
        "lrat_proof": None,
        "lrat_verified": False,
        "stats": stats,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def cdcl_solve_with_proof_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `cdcl_solve_with_proof`."""
    _validate_allowed_keys(
        params,
        frozenset({
            "clauses",
            "num_vars",
            "assumptions",
            "max_conflicts",
            "max_propagations",
            "also_verify_drat",
            "benchmark",
            "pigeons",
            "holes",
            "n",
        }),
        "cdcl_solve_with_proof",
    )
    benchmark = params.get("benchmark")
    if benchmark is not None:
        if not isinstance(benchmark, str):
            raise SatOracleError("Parameter 'benchmark' must be a string.")
        if benchmark == "php":
            p = _assert_int_range(params.get("pigeons", 4), 2, 7, "pigeons")
            h = _assert_int_range(params.get("holes", 3), 1, 6, "holes")
            clauses, num_vars = generate_pigeonhole_cnf(p, h)
        elif benchmark == "nqueens":
            n = _assert_int_range(params.get("n", 4), 1, 10, "n")
            clauses, num_vars = generate_nqueens_cnf(n)
        else:
            raise SatOracleError(f"Unknown benchmark {benchmark!r}. Supported: 'php', 'nqueens'.")
    else:
        if "clauses" not in params:
            raise SatOracleError("Action 'cdcl_solve_with_proof' requires 'clauses' (or 'benchmark').")
        clauses = params["clauses"]
        num_vars = params.get("num_vars")

    assumptions = params.get("assumptions", [])
    if not isinstance(assumptions, (list, tuple)):
        raise SatOracleError("Parameter 'assumptions' must be a list of nonzero integers.")
    max_conflicts = _assert_int_range(
        params.get("max_conflicts", DEFAULT_MAX_CONFLICTS), 1, MAX_CONFLICTS, "max_conflicts"
    )
    max_propagations = _assert_int_range(
        params.get("max_propagations", DEFAULT_MAX_PROPAGATIONS), 1, MAX_PROPAGATIONS, "max_propagations"
    )
    also_verify_drat = _assert_bool(params.get("also_verify_drat", False), "also_verify_drat")

    res = cdcl_solve_with_proof(
        clauses,
        num_vars=num_vars,
        assumptions=assumptions,
        max_conflicts=max_conflicts,
        max_propagations=max_propagations,
        also_verify_drat=also_verify_drat,
    )
    res.pop("assignment_int_keys", None)
    res["action"] = "cdcl_solve_with_proof"
    res["base_weight_mutation"] = 0.0
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ===========================================================================
# Subsystem 3: Core-Guided Weighted MaxSAT (RC2 + Unary Totalizer + LRAT Cores)
# ===========================================================================


def _build_unary_totalizer(
    input_lits: Sequence[int],
    next_var_ref: list[int],
) -> tuple[list[int], list[list[int]]]:
    """Build exact binary-merge Unary Totalizer cardinality network over `input_lits`.

    Output variables `O = [o_1, ..., o_k]` satisfy:
      - If at least `m` literals in `input_lits` are True, then `o_m` MUST be True.
      - Monotone ordering clauses `[-o_{m+1}, o_m]` are included.
      - For any input truth count `s`, setting `o_m = (m <= s)` at every tree
        node satisfies 100% of emitted clauses.
    """
    clauses: list[list[int]] = []

    def alloc_var() -> int:
        v = next_var_ref[0]
        if v > MAX_INTERNAL_VARIABLES:
            raise SatOracleError(
                f"Totalizer auxiliary variables exceeded MAX_INTERNAL_VARIABLES ({MAX_INTERNAL_VARIABLES})."
            )
        next_var_ref[0] = v + 1
        return v

    def merge(left: list[int], right: list[int]) -> list[int]:
        p = len(left)
        q = len(right)
        out = [alloc_var() for _ in range(p + q)]
        for i in range(p):
            clauses.append([-left[i], out[i]])
        for j in range(q):
            clauses.append([-right[j], out[j]])
        for i in range(p):
            for j in range(q):
                clauses.append([-left[i], -right[j], out[i + j + 1]])
        return out

    def build(lits: Sequence[int]) -> list[int]:
        if len(lits) == 1:
            return [lits[0]]
        mid = len(lits) // 2
        l_out = build(lits[:mid])
        r_out = build(lits[mid:])
        return merge(l_out, r_out)

    outputs = build(list(input_lits))
    for m in range(len(outputs) - 1):
        clauses.append([-outputs[m + 1], outputs[m]])
    return outputs, clauses


def _exhaustive_maxsat_numpy(
    num_vars: int,
    hard_clauses: Sequence[Sequence[int]],
    soft_clauses: Sequence[tuple[list[int], int]],
) -> dict[str, Any]:
    """Vectorized NumPy exhaustive 2^n Weighted Partial MaxSAT truth-table oracle."""
    if num_vars > MAX_EXHAUSTIVE_VARS:
        raise SatOracleError(f"Exhaustive MaxSAT check limited to num_vars <= {MAX_EXHAUSTIVE_VARS}.")
    n_assign = 1 << num_vars
    idx = np.arange(n_assign, dtype=np.uint32)
    # bits[v_idx, a] is True iff variable (v_idx + 1) is True in assignment a
    bits = np.empty((num_vars, n_assign), dtype=bool)
    for v in range(num_vars):
        bits[v] = ((idx >> v) & 1).astype(bool)

    feasible = np.ones(n_assign, dtype=bool)
    for cl in hard_clauses:
        if len(cl) == 0:
            feasible[:] = False
            break
        sat = np.zeros(n_assign, dtype=bool)
        for lit in cl:
            v = abs(lit) - 1
            sat |= bits[v] if lit > 0 else ~bits[v]
        feasible &= sat

    if not np.any(feasible):
        return {"hard_satisfiable": False, "optimal_cost": None}

    costs = np.zeros(n_assign, dtype=np.int64)
    for cl, w in soft_clauses:
        if len(cl) == 0:
            costs += w
            continue
        sat = np.zeros(n_assign, dtype=bool)
        for lit in cl:
            v = abs(lit) - 1
            sat |= bits[v] if lit > 0 else ~bits[v]
        costs += np.where(sat, 0, w)

    feas_costs = np.where(feasible, costs, np.iinfo(np.int64).max)
    best_a = int(np.argmin(feas_costs))
    best_cost = int(feas_costs[best_a])
    return {
        "hard_satisfiable": True,
        "optimal_cost": best_cost,
        "best_assignment": {str(v + 1): bool((best_a >> v) & 1) for v in range(num_vars)},
        "assignments_evaluated": n_assign,
    }


def _minimize_unsat_core(
    working_clauses: Sequence[Sequence[int]],
    core: list[int],
    num_vars: int,
    max_conflicts: int,
) -> list[int]:
    """Deletion-based core minimization preserving UNSAT property."""
    if len(core) <= 1:
        return list(core)
    cur = list(core)
    i = 0
    while i < len(cur) and len(cur) > 1:
        trial = cur[:i] + cur[i + 1 :]
        solver = CDCLSolver(num_vars=num_vars, record_proof=False, max_conflicts=max_conflicts)
        for cl in working_clauses:
            solver.add_original_clause(cl)
        res = solver.solve(assumptions=trial)
        if res["status"] == "UNSAT":
            # Keep narrowed core
            sub = res["unsat_core"]
            cur = [lit for lit in trial if lit in set(sub)] if sub else trial
            # Do not increment i because element at i was removed
        else:
            i += 1
    return cur


def solve_weighted_maxsat_rc2(
    hard_clauses: Sequence[Sequence[int]],
    soft_clauses: Sequence[Mapping[str, Any] | Sequence[Any]],
    *,
    num_vars: int | None = None,
    max_conflicts: int = DEFAULT_MAX_CONFLICTS,
    max_iterations: int = MAX_RC2_ITERATIONS,
    verify_exhaustive: bool = False,
) -> dict[str, Any]:
    """Core-guided Weighted Partial MaxSAT (RC2) with Unary Totalizer & per-core LRAT proofs."""
    t0 = time.perf_counter()
    clean_hard, nv_hard = _validate_cnf_clauses(
        hard_clauses,
        num_vars_hint=num_vars,
        max_vars=MAX_VARIABLES,
        field_name="hard_clauses",
    )
    if not isinstance(soft_clauses, (list, tuple)):
        raise SatOracleError("Parameter 'soft_clauses' must be a list of weighted soft clauses.")
    if len(soft_clauses) > MAX_SOFT_CLAUSES:
        raise SatOracleError(
            f"soft_clauses exceeds MAX_SOFT_CLAUSES ({len(soft_clauses)} > {MAX_SOFT_CLAUSES})."
        )

    parsed_soft: list[tuple[list[int], int]] = []
    max_soft_var = nv_hard
    for idx, item in enumerate(soft_clauses):
        if isinstance(item, Mapping):
            _validate_allowed_keys(item, frozenset({"clause", "weight"}), f"soft_clauses[{idx}]")
            if "clause" not in item:
                raise SatOracleError(f"soft_clauses[{idx}] requires 'clause'.")
            raw_cl = item["clause"]
            raw_w = item.get("weight", 1)
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], (list, tuple)):
            raw_cl, raw_w = item[0], item[1]
        else:
            raise SatOracleError(
                f"soft_clauses[{idx}] must be {{'clause': [...], 'weight': int}} or [clause, weight]."
            )
        w = _assert_int_range(raw_w, 1, MAX_WEIGHT_VALUE, f"soft_clauses[{idx}].weight")
        cl_list, cl_nv = _validate_cnf_clauses(
            [raw_cl], max_vars=MAX_VARIABLES, field_name=f"soft_clauses[{idx}].clause"
        )
        if cl_nv > max_soft_var:
            max_soft_var = cl_nv
        parsed_soft.append((cl_list[0], w))

    orig_num_vars = max(nv_hard, max_soft_var)
    if num_vars is not None and num_vars < orig_num_vars:
        raise SatOracleError(f"Declared num_vars={num_vars} < max variable {orig_num_vars}.")
    if num_vars is not None:
        orig_num_vars = num_vars

    total_soft_weight = sum(w for _, w in parsed_soft)

    # Step 1: Verify hard clauses alone are satisfiable
    hard_check = cdcl_solve_with_proof(
        clean_hard,
        num_vars=orig_num_vars,
        max_conflicts=max_conflicts,
    )
    if hard_check["status"] == "RESOURCE_LIMIT":
        return {
            "ok": True,
            "status": "RESOURCE_LIMIT",
            "certified_optimal": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if hard_check["status"] == "UNSAT":
        return {
            "ok": True,
            "status": "UNSAT_HARD",
            "hard_satisfiable": False,
            "certified_optimal": True,
            "num_vars": orig_num_vars,
            "num_hard_clauses": len(clean_hard),
            "num_soft_clauses": len(parsed_soft),
            "lower_bound": None,
            "upper_bound": None,
            "duality_gap": None,
            "assignment": None,
            "hard_unsat_lrat_proof": hard_check["lrat_proof"],
            "hard_unsat_lrat_verified": bool(hard_check["lrat_verified"]),
            "core_certificates": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Step 2: Introduce fresh relaxation variable r_i for every non-tautological soft clause
    next_var_ref = [orig_num_vars + 1]
    working_clauses: list[list[int]] = [list(cl) for cl in clean_hard]

    # Map assumption literal -> current remaining weight
    weights: dict[int, int] = {}
    soft_selector_map: list[tuple[int, int | None]] = []  # (soft_idx, assump_lit or None if tautology)

    for s_idx, (cl, w) in enumerate(parsed_soft):
        lit_set = set(cl)
        if any(-lit in lit_set for lit in lit_set):
            # Tautological soft clause is always satisfied (0 penalty)
            soft_selector_map.append((s_idx, None))
            continue
        r_var = next_var_ref[0]
        next_var_ref[0] += 1
        if r_var > MAX_INTERNAL_VARIABLES:
            raise SatOracleError("Relaxation variables exceeded MAX_INTERNAL_VARIABLES.")
        working_clauses.append(list(cl) + [r_var])
        assump = -r_var
        weights[assump] = w
        soft_selector_map.append((s_idx, assump))

    # Stratify assumptions by descending weight tiers
    distinct_weights = sorted({w for w in weights.values()}, reverse=True)
    tier_idx = 0
    active_set: set[int] = set()
    if distinct_weights:
        top_w = distinct_weights[0]
        active_set = {a for a, w in weights.items() if w >= top_w}
        tier_idx = 1

    lower_bound = 0
    core_certificates: list[dict[str, Any]] = []
    totalizer_clauses_added = 0
    iterations = 0
    optimal_model_full: dict[int, bool] | None = None

    while True:
        iterations += 1
        if iterations > max_iterations:
            return {
                "ok": True,
                "status": "RESOURCE_LIMIT",
                "certified_optimal": False,
                "lower_bound": lower_bound,
                "upper_bound": None,
                "core_certificates": core_certificates,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        active_assumps = sorted(active_set, key=lambda a: (-weights[a], abs(a)))
        cur_num_vars = next_var_ref[0] - 1

        solver = CDCLSolver(num_vars=cur_num_vars, record_proof=False, max_conflicts=max_conflicts)
        for cl in working_clauses:
            solver.add_original_clause(cl)
        res = solver.solve(assumptions=active_assumps)

        if res["status"] == "RESOURCE_LIMIT":
            return {
                "ok": True,
                "status": "RESOURCE_LIMIT",
                "certified_optimal": False,
                "lower_bound": lower_bound,
                "upper_bound": None,
                "core_certificates": core_certificates,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if res["status"] == "SAT":
            # Activate next lower weight tier if any dormant assumptions remain
            if tier_idx < len(distinct_weights):
                next_w = distinct_weights[tier_idx]
                tier_idx += 1
                for a, w in weights.items():
                    if w >= next_w:
                        active_set.add(a)
                continue
            # Also check if any residual assumptions (from weight splitting) are still outside active_set
            remaining = set(weights.keys()) - active_set
            if remaining:
                active_set |= remaining
                continue
            optimal_model_full = res["assignment"]
            break

        # UNSAT under active_assumps: minimize core & generate standalone verified LRAT certificate!
        raw_core = list(res["unsat_core"])
        core = _minimize_unsat_core(working_clauses, raw_core, cur_num_vars, max_conflicts)
        if len(core) == 0:
            raise SatOracleError("Unexpected empty core after hard clauses passed SAT check.")

        # Emit and independently verify standalone LRAT certificate for `working_clauses U {[a] for a in core}`
        core_cnf = [list(cl) for cl in working_clauses] + [[a] for a in core]
        core_proof_res = cdcl_solve_with_proof(
            core_cnf,
            num_vars=cur_num_vars,
            max_conflicts=max_conflicts,
            max_vars_cap=MAX_INTERNAL_VARIABLES,
        )
        if core_proof_res["status"] != "UNSAT" or not core_proof_res.get("lrat_verified"):
            raise SatOracleError("Failed to certify RC2 UNSAT core with independent LRAT proof.")

        w_min = min(weights[a] for a in core)
        lb_before = lower_bound
        lower_bound += w_min

        core_certificates.append({
            "core_index": len(core_certificates),
            "core_assumptions": list(core),
            "core_size": len(core),
            "core_weight": int(w_min),
            "lb_before": int(lb_before),
            "lb_after": int(lower_bound),
            "core_cnf_clause_count": len(core_cnf),
            "lrat_proof_steps": int(core_proof_res["lrat_proof_steps"]),
            "lrat_verified": True,
            "lrat_proof": core_proof_res["lrat_proof"],
        })

        # Decrement weights on core literals
        for a in core:
            weights[a] -= w_min
            if weights[a] == 0:
                del weights[a]
                active_set.discard(a)

        if len(core) == 1:
            # Since working_clauses |= -core[0], record implied unit clause
            working_clauses.append([-core[0]])
        else:
            # Relax core via exact Unary Totalizer over `[ -a for a in core ]`
            # `-a` is True iff assumption `a` is falsified!
            tot_inputs = [-a for a in core]
            tot_outputs, tot_clauses = _build_unary_totalizer(tot_inputs, next_var_ref)
            working_clauses.extend(tot_clauses)
            totalizer_clauses_added += len(tot_clauses)
            # Outputs o_2..o_k each carry assumption `-o_m` with weight `w_min`
            for o_var in tot_outputs[1:]:
                new_assump = -o_var
                weights[new_assump] = w_min
                active_set.add(new_assump)

    # Step 3: Independent primal-dual optimality verification on ORIGINAL formula
    assert optimal_model_full is not None
    orig_model = {v: bool(optimal_model_full.get(v, False)) for v in range(1, orig_num_vars + 1)}
    hard_ok, hard_sat_count, hard_falsified = _verify_cnf_assignment(clean_hard, orig_model)
    if not hard_ok:
        raise SatOracleError(f"RC2 optimal model violated hard clauses: {hard_falsified}.")

    recomputed_ub = 0
    satisfied_soft_indices: list[int] = []
    falsified_soft_indices: list[int] = []
    for s_idx, (cl, w) in enumerate(parsed_soft):
        is_sat, _, _ = _verify_cnf_assignment([cl], orig_model)
        if is_sat:
            satisfied_soft_indices.append(s_idx)
        else:
            falsified_soft_indices.append(s_idx)
            recomputed_ub += w

    core_weight_sum = sum(c["core_weight"] for c in core_certificates)
    all_cores_verified = all(c["lrat_verified"] is True for c in core_certificates)
    duality_gap = recomputed_ub - lower_bound
    certified_optimal = bool(
        hard_ok
        and duality_gap == 0
        and core_weight_sum == lower_bound
        and all_cores_verified
    )
    if not certified_optimal:
        raise SatOracleError(
            f"RC2 optimality certificate mismatch: LB={lower_bound}, UB={recomputed_ub}, "
            f"core_sum={core_weight_sum}, all_cores_verified={all_cores_verified}."
        )

    exhaustive_check = None
    if verify_exhaustive and orig_num_vars <= MAX_EXHAUSTIVE_VARS:
        ex = _exhaustive_maxsat_numpy(orig_num_vars, clean_hard, parsed_soft)
        ex["matches_rc2"] = bool(ex["hard_satisfiable"] and ex["optimal_cost"] == recomputed_ub)
        if not ex["matches_rc2"]:
            raise SatOracleError(
                f"RC2 cost {recomputed_ub} disagreed with exhaustive optimum {ex['optimal_cost']}."
            )
        exhaustive_check = ex

    return {
        "ok": True,
        "status": "OPTIMAL",
        "hard_satisfiable": True,
        "certified_optimal": True,
        "num_vars": orig_num_vars,
        "num_hard_clauses": len(clean_hard),
        "num_soft_clauses": len(parsed_soft),
        "total_soft_weight": int(total_soft_weight),
        "lower_bound": int(lower_bound),
        "upper_bound": int(recomputed_ub),
        "optimal_cost": int(recomputed_ub),
        "optimal_satisfied_weight": int(total_soft_weight - recomputed_ub),
        "duality_gap": 0,
        "assignment": {str(k): bool(v) for k, v in sorted(orig_model.items())},
        "hard_clauses_satisfied": hard_sat_count,
        "hard_clauses_verified": True,
        "satisfied_soft_indices": satisfied_soft_indices,
        "falsified_soft_indices": falsified_soft_indices,
        "cores_extracted": len(core_certificates),
        "core_weight_sum": int(core_weight_sum),
        "all_core_lrat_verified": all_cores_verified,
        "core_certificates": core_certificates,
        "totalizer_clauses_added": totalizer_clauses_added,
        "rc2_iterations": iterations,
        "exhaustive_verification": exhaustive_check,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def weighted_maxsat_rc2_dual_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `weighted_maxsat_rc2_dual_cert`."""
    _validate_allowed_keys(
        params,
        frozenset({
            "hard_clauses",
            "soft_clauses",
            "num_vars",
            "max_conflicts",
            "max_iterations",
            "verify_exhaustive",
        }),
        "weighted_maxsat_rc2_dual_cert",
    )
    if "soft_clauses" not in params:
        raise SatOracleError("Action 'weighted_maxsat_rc2_dual_cert' requires 'soft_clauses'.")
    hard = params.get("hard_clauses", [])
    soft = params["soft_clauses"]
    num_vars = params.get("num_vars")
    max_conflicts = _assert_int_range(
        params.get("max_conflicts", DEFAULT_MAX_CONFLICTS), 1, MAX_CONFLICTS, "max_conflicts"
    )
    max_iterations = _assert_int_range(
        params.get("max_iterations", MAX_RC2_ITERATIONS), 1, MAX_RC2_ITERATIONS, "max_iterations"
    )
    verify_exhaustive = _assert_bool(params.get("verify_exhaustive", False), "verify_exhaustive")

    res = solve_weighted_maxsat_rc2(
        hard,
        soft,
        num_vars=num_vars,
        max_conflicts=max_conflicts,
        max_iterations=max_iterations,
        verify_exhaustive=verify_exhaustive,
    )
    res["action"] = "weighted_maxsat_rc2_dual_cert"
    res["base_weight_mutation"] = 0.0
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ===========================================================================
# Subsystem 4: Deterministic Tseitin Circuit-to-CNF & Miter Equivalence Prover
# ===========================================================================


def _normalize_circuit_node(
    node: Any,
    *,
    depth: int = 0,
    counter: list[int] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize an arbitrary nested Boolean circuit AST."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_CIRCUIT_NODES:
        raise SatOracleError(f"Circuit exceeds MAX_CIRCUIT_NODES ({MAX_CIRCUIT_NODES}).")
    if depth > MAX_CIRCUIT_DEPTH:
        raise SatOracleError(f"Circuit exceeds MAX_CIRCUIT_DEPTH ({MAX_CIRCUIT_DEPTH}).")

    if isinstance(node, bool):
        return {"op": "CONST", "value": node}
    if isinstance(node, str):
        name = node.strip()
        if not name or len(name) > 64:
            raise SatOracleError(f"Circuit variable name must be 1..64 non-empty chars, got {node!r}.")
        return {"op": "VAR", "name": name}
    if not isinstance(node, Mapping):
        raise SatOracleError(f"Circuit node must be dict, var name str, or bool, got {type(node).__name__}.")

    raw_op = node.get("op")
    if not isinstance(raw_op, str):
        raise SatOracleError("Circuit node requires string 'op'.")
    op = raw_op.strip().upper()
    if op not in VALID_CIRCUIT_GATES:
        raise SatOracleError(
            f"Unsupported circuit gate {op!r}. Valid gates: {sorted(VALID_CIRCUIT_GATES)}."
        )

    if op == "VAR":
        _validate_allowed_keys(node, frozenset({"op", "name"}), "VAR node")
        name = node.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 64:
            raise SatOracleError("VAR node requires non-empty string 'name' (len <= 64).")
        return {"op": "VAR", "name": name.strip()}

    if op == "CONST":
        _validate_allowed_keys(node, frozenset({"op", "value"}), "CONST node")
        val = _assert_bool(node.get("value"), "CONST.value")
        return {"op": "CONST", "value": val}

    _validate_allowed_keys(node, frozenset({"op", "args", "arg", "inputs"}), f"{op} node")
    raw_args = node.get("args")
    if raw_args is None and "inputs" in node:
        raw_args = node["inputs"]
    if raw_args is None and "arg" in node:
        raw_args = [node["arg"]]
    if not isinstance(raw_args, (list, tuple)):
        raise SatOracleError(f"Gate '{op}' requires list 'args' (or 'inputs').")

    if op == "NOT":
        if len(raw_args) != 1:
            raise SatOracleError(f"Gate 'NOT' requires exactly 1 argument, got {len(raw_args)}.")
    elif op == "IFF":
        if len(raw_args) != 2:
            raise SatOracleError(f"Gate 'IFF' requires exactly 2 arguments, got {len(raw_args)}.")
    elif op == "XOR":
        if len(raw_args) < 2:
            raise SatOracleError(f"Gate 'XOR' requires at least 2 arguments, got {len(raw_args)}.")
    else:  # AND, OR, NAND, NOR
        if len(raw_args) < 1:
            raise SatOracleError(f"Gate '{op}' requires at least 1 argument.")

    norm_args = [
        _normalize_circuit_node(child, depth=depth + 1, counter=counter) for child in raw_args
    ]
    return {"op": op, "args": norm_args}


def _collect_circuit_vars(node: Mapping[str, Any], out: set[str]) -> None:
    op = node["op"]
    if op == "VAR":
        out.add(node["name"])
    elif op != "CONST":
        for ch in node["args"]:
            _collect_circuit_vars(ch, out)


def evaluate_circuit(node: Mapping[str, Any], env: Mapping[str, bool]) -> bool:
    """Direct AST evaluator completely independent of Tseitin CNF encoding."""
    op = node["op"]
    if op == "CONST":
        return bool(node["value"])
    if op == "VAR":
        return bool(env[node["name"]])
    if op == "NOT":
        return not evaluate_circuit(node["args"][0], env)
    vals = [evaluate_circuit(ch, env) for ch in node["args"]]
    if op == "AND":
        return all(vals)
    if op == "OR":
        return any(vals)
    if op == "NAND":
        return not all(vals)
    if op == "NOR":
        return not any(vals)
    if op == "XOR":
        acc = False
        for v in vals:
            acc = acc != v
        return acc
    if op == "IFF":
        return vals[0] == vals[1]
    raise SatOracleError(f"Unknown circuit op {op!r}.")


def _circuit_canonical_key(node: Mapping[str, Any]) -> Any:
    op = node["op"]
    if op == "CONST":
        return ("CONST", bool(node["value"]))
    if op == "VAR":
        return ("VAR", node["name"])
    return (op, tuple(_circuit_canonical_key(ch) for ch in node["args"]))


def _emit_tseitin_binary_xor(a: int, b: int, y: int, clauses: list[list[int]]) -> None:
    """y <-> (a XOR b)."""
    clauses.append([-a, -b, -y])
    clauses.append([a, b, -y])
    clauses.append([a, -b, y])
    clauses.append([-a, b, y])


def _emit_tseitin_binary_iff(a: int, b: int, y: int, clauses: list[list[int]]) -> None:
    """y <-> (a IFF b)."""
    clauses.append([-a, -b, y])
    clauses.append([a, b, y])
    clauses.append([a, -b, -y])
    clauses.append([-a, b, -y])


def tseitin_encode_ast(
    norm_node: Mapping[str, Any],
    *,
    input_var_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Deterministically encode a normalized Boolean circuit AST into Tseitin CNF.

    Uses structural CSE memoization and records gate definitions in topological
    order for exact equisatisfiability verification.
    """
    if input_var_map is None:
        in_vars: set[str] = set()
        _collect_circuit_vars(norm_node, in_vars)
        var_map: dict[str, int] = {name: i + 1 for i, name in enumerate(sorted(in_vars))}
    else:
        var_map = dict(input_var_map)

    next_var = max(var_map.values(), default=0) + 1
    clauses: list[list[int]] = []
    memo: dict[Any, int] = {}
    gate_defs: list[tuple[int, str, tuple[int, ...]]] = []

    def alloc() -> int:
        nonlocal next_var
        if next_var > MAX_INTERNAL_VARIABLES:
            raise SatOracleError("Tseitin variables exceeded MAX_INTERNAL_VARIABLES.")
        v = next_var
        next_var += 1
        return v

    def encode(node: Mapping[str, Any]) -> int:
        key = _circuit_canonical_key(node)
        if key in memo:
            return memo[key]
        op = node["op"]
        if op == "VAR":
            v = var_map[node["name"]]
            memo[key] = v
            return v
        if op == "CONST":
            y = alloc()
            val = bool(node["value"])
            clauses.append([y] if val else [-y])
            gate_defs.append((y, "CONST_TRUE" if val else "CONST_FALSE", ()))
            memo[key] = y
            return y

        child_vars = [encode(ch) for ch in node["args"]]
        if op == "NOT":
            a = child_vars[0]
            y = alloc()
            clauses.append([-a, -y])
            clauses.append([a, y])
            gate_defs.append((y, "NOT", (a,)))
            memo[key] = y
            return y
        if op == "AND":
            y = alloc()
            for a in child_vars:
                clauses.append([-y, a])
            clauses.append([-a for a in child_vars] + [y])
            gate_defs.append((y, "AND", tuple(child_vars)))
            memo[key] = y
            return y
        if op == "OR":
            y = alloc()
            for a in child_vars:
                clauses.append([y, -a])
            clauses.append(list(child_vars) + [-y])
            gate_defs.append((y, "OR", tuple(child_vars)))
            memo[key] = y
            return y
        if op == "NAND":
            y = alloc()
            for a in child_vars:
                clauses.append([y, a])
            clauses.append([-a for a in child_vars] + [-y])
            gate_defs.append((y, "NAND", tuple(child_vars)))
            memo[key] = y
            return y
        if op == "NOR":
            y = alloc()
            for a in child_vars:
                clauses.append([-y, -a])
            clauses.append(list(child_vars) + [y])
            gate_defs.append((y, "NOR", tuple(child_vars)))
            memo[key] = y
            return y
        if op == "IFF":
            y = alloc()
            _emit_tseitin_binary_iff(child_vars[0], child_vars[1], y, clauses)
            gate_defs.append((y, "IFF", (child_vars[0], child_vars[1])))
            memo[key] = y
            return y
        if op == "XOR":
            cur = child_vars[0]
            for nxt in child_vars[1:]:
                y = alloc()
                _emit_tseitin_binary_xor(cur, nxt, y, clauses)
                gate_defs.append((y, "XOR", (cur, nxt)))
                cur = y
            memo[key] = cur
            return cur
        raise SatOracleError(f"Unsupported op {op!r}.")

    root_var = encode(norm_node)
    total_vars = next_var - 1
    return {
        "input_var_map": var_map,
        "root_var": root_var,
        "total_vars": total_vars,
        "aux_vars_count": total_vars - len(var_map),
        "gate_clauses": clauses,
        "gate_defs": gate_defs,
    }


def _verify_tseitin_equisatisfiability_exhaustive(
    norm_node: Mapping[str, Any],
    enc: Mapping[str, Any],
) -> dict[str, Any]:
    """Exhaustively verify over all 2^n inputs that Tseitin CNF matches direct circuit evaluation."""
    var_map: dict[str, int] = enc["input_var_map"]
    input_names = sorted(var_map.keys(), key=lambda nm: var_map[nm])
    n = len(input_names)
    if n > MAX_TSEITIN_EXHAUSTIVE_INPUTS:
        return {"performed": False, "reason": f"num_inputs ({n}) > {MAX_TSEITIN_EXHAUSTIVE_INPUTS}"}

    total_vars: int = enc["total_vars"]
    root_var: int = enc["root_var"]
    gate_clauses: list[list[int]] = enc["gate_clauses"]
    gate_defs: list[tuple[int, str, tuple[int, ...]]] = enc["gate_defs"]

    n_rows = 1 << n
    idx = np.arange(n_rows, dtype=np.uint32)
    # vals[v] is a boolean array of length n_rows for variable v (1..total_vars)
    vals: dict[int, np.ndarray] = {}
    for bit_i, nm in enumerate(input_names):
        vals[var_map[nm]] = ((idx >> bit_i) & 1).astype(bool)

    # Propagate deterministic gate definitions
    for y, gop, args in gate_defs:
        if gop == "CONST_TRUE":
            vals[y] = np.ones(n_rows, dtype=bool)
        elif gop == "CONST_FALSE":
            vals[y] = np.zeros(n_rows, dtype=bool)
        elif gop == "NOT":
            vals[y] = ~vals[args[0]]
        elif gop == "AND":
            acc = np.ones(n_rows, dtype=bool)
            for a in args:
                acc &= vals[a]
            vals[y] = acc
        elif gop == "OR":
            acc = np.zeros(n_rows, dtype=bool)
            for a in args:
                acc |= vals[a]
            vals[y] = acc
        elif gop == "NAND":
            acc = np.ones(n_rows, dtype=bool)
            for a in args:
                acc &= vals[a]
            vals[y] = ~acc
        elif gop == "NOR":
            acc = np.zeros(n_rows, dtype=bool)
            for a in args:
                acc |= vals[a]
            vals[y] = ~acc
        elif gop == "XOR":
            vals[y] = vals[args[0]] ^ vals[args[1]]
        elif gop == "IFF":
            vals[y] = vals[args[0]] == vals[args[1]]

    # 1. Check direct AST evaluation matches Tseitin root_var on ALL 2^n rows
    direct_out = np.empty(n_rows, dtype=bool)
    for row in range(n_rows):
        env = {nm: bool((row >> bit_i) & 1) for bit_i, nm in enumerate(input_names)}
        direct_out[row] = evaluate_circuit(norm_node, env)

    root_matches_direct = bool(np.array_equal(vals[root_var], direct_out))

    # 2. Check ALL Tseitin gate clauses are satisfied on ALL 2^n rows under the gate assignment
    all_clauses_sat = np.ones(n_rows, dtype=bool)
    for cl in gate_clauses:
        cl_sat = np.zeros(n_rows, dtype=bool)
        for lit in cl:
            arr = vals[abs(lit)]
            cl_sat |= arr if lit > 0 else ~arr
        all_clauses_sat &= cl_sat
    all_gate_clauses_satisfied = bool(np.all(all_clauses_sat))

    # 3. Check uniqueness: flipping root_var (while keeping inputs fixed and gates consistent)
    #    must falsify at least one Tseitin clause on EVERY row!
    flipped_vals = dict(vals)
    flipped_vals[root_var] = ~vals[root_var]
    # Note: if root_var is an input variable itself (circuit is bare VAR), gate_clauses is empty
    # and forcing [root_var] vs [-root_var] is trivially unique.
    if root_var not in var_map.values():
        flip_sat = np.ones(n_rows, dtype=bool)
        for cl in gate_clauses:
            cl_sat = np.zeros(n_rows, dtype=bool)
            for lit in cl:
                arr = flipped_vals[abs(lit)]
                cl_sat |= arr if lit > 0 else ~arr
            flip_sat &= cl_sat
        flipped_root_always_violates = bool(not np.any(flip_sat))
    else:
        flipped_root_always_violates = True

    equisatisfiable = bool(
        root_matches_direct and all_gate_clauses_satisfied and flipped_root_always_violates
    )
    return {
        "performed": True,
        "num_inputs": n,
        "truth_table_rows_checked": n_rows,
        "true_output_rows": int(np.sum(direct_out)),
        "false_output_rows": int(n_rows - int(np.sum(direct_out))),
        "root_matches_direct_ast": root_matches_direct,
        "all_gate_clauses_satisfied": all_gate_clauses_satisfied,
        "flipped_root_always_violates_cnf": flipped_root_always_violates,
        "equisatisfiable_verified": equisatisfiable,
    }


def tseitin_circuit_to_cnf_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `tseitin_circuit_to_cnf` (both encode & miter equivalence checking)."""
    t0 = time.perf_counter()
    _validate_allowed_keys(
        params,
        frozenset({
            "mode",
            "circuit",
            "circuit_a",
            "circuit_b",
            "assert_output",
            "verify_equisatisfiability",
            "max_conflicts",
        }),
        "tseitin_circuit_to_cnf",
    )
    mode = params.get("mode")
    has_pair = ("circuit_a" in params) or ("circuit_b" in params)
    if mode is None:
        mode = "equivalence_check" if has_pair else "encode"
    if not isinstance(mode, str) or mode not in ("encode", "equivalence_check", "miter"):
        raise SatOracleError("Parameter 'mode' must be 'encode', 'equivalence_check', or 'miter'.")

    max_conflicts = _assert_int_range(
        params.get("max_conflicts", DEFAULT_MAX_CONFLICTS), 1, MAX_CONFLICTS, "max_conflicts"
    )
    verify_equisat = _assert_bool(params.get("verify_equisatisfiability", True), "verify_equisatisfiability")

    if mode in ("equivalence_check", "miter"):
        if "circuit_a" not in params or "circuit_b" not in params:
            raise SatOracleError("Equivalence/miter mode requires both 'circuit_a' and 'circuit_b'.")
        norm_a = _normalize_circuit_node(params["circuit_a"])
        norm_b = _normalize_circuit_node(params["circuit_b"])
        # Shared input variable map across both circuits
        shared_vars: set[str] = set()
        _collect_circuit_vars(norm_a, shared_vars)
        _collect_circuit_vars(norm_b, shared_vars)
        in_map = {name: i + 1 for i, name in enumerate(sorted(shared_vars))}

        miter_ast = {"op": "XOR", "args": [norm_a, norm_b]}
        enc = tseitin_encode_ast(miter_ast, input_var_map=in_map)
        miter_cnf = list(enc["gate_clauses"]) + [[enc["root_var"]]]

        solve_res = cdcl_solve_with_proof(
            miter_cnf,
            num_vars=enc["total_vars"],
            max_conflicts=max_conflicts,
            max_vars_cap=MAX_INTERNAL_VARIABLES,
        )
        equisat_report = (
            _verify_tseitin_equisatisfiability_exhaustive(miter_ast, enc) if verify_equisat else None
        )

        if solve_res["status"] == "UNSAT":
            return {
                "ok": True,
                "action": "tseitin_circuit_to_cnf",
                "mode": "equivalence_check",
                "equivalent": True,
                "status": "EQUIVALENT_PROVEN_UNSAT",
                "input_var_map": in_map,
                "num_inputs": len(in_map),
                "total_cnf_vars": enc["total_vars"],
                "miter_root_var": enc["root_var"],
                "miter_cnf_clause_count": len(miter_cnf),
                "miter_cnf": miter_cnf,
                "lrat_proof": solve_res["lrat_proof"],
                "lrat_proof_steps": solve_res["lrat_proof_steps"],
                "lrat_verified": bool(solve_res["lrat_verified"]),
                "counterexample": None,
                "equisatisfiability_verification": equisat_report,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        if solve_res["status"] == "SAT":
            model_int = solve_res["assignment_int_keys"]
            ce = {name: bool(model_int[vid]) for name, vid in sorted(in_map.items())}
            val_a = evaluate_circuit(norm_a, ce)
            val_b = evaluate_circuit(norm_b, ce)
            if val_a == val_b:
                raise SatOracleError("Internal miter error: counterexample did not separate circuit_a and circuit_b.")
            return {
                "ok": True,
                "action": "tseitin_circuit_to_cnf",
                "mode": "equivalence_check",
                "equivalent": False,
                "status": "INEQUIVALENT_COUNTEREXAMPLE_FOUND",
                "input_var_map": in_map,
                "num_inputs": len(in_map),
                "total_cnf_vars": enc["total_vars"],
                "miter_root_var": enc["root_var"],
                "miter_cnf_clause_count": len(miter_cnf),
                "miter_cnf": miter_cnf,
                "counterexample": ce,
                "circuit_a_value": val_a,
                "circuit_b_value": val_b,
                "counterexample_verified": True,
                "lrat_proof": None,
                "lrat_verified": None,
                "equisatisfiability_verification": equisat_report,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        return {
            "ok": True,
            "action": "tseitin_circuit_to_cnf",
            "mode": "equivalence_check",
            "equivalent": None,
            "status": "RESOURCE_LIMIT",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "base_weight_mutation": 0.0,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Mode == "encode"
    if "circuit" not in params:
        raise SatOracleError("Encode mode requires 'circuit'.")
    norm_c = _normalize_circuit_node(params["circuit"])
    assert_output = _assert_bool(params.get("assert_output", True), "assert_output")
    enc = tseitin_encode_ast(norm_c)
    assert_lit = enc["root_var"] if assert_output else -enc["root_var"]
    cnf = list(enc["gate_clauses"]) + [[assert_lit]]

    solve_res = cdcl_solve_with_proof(
        cnf,
        num_vars=enc["total_vars"],
        max_conflicts=max_conflicts,
        max_vars_cap=MAX_INTERNAL_VARIABLES,
    )
    equisat_report = (
        _verify_tseitin_equisatisfiability_exhaustive(norm_c, enc) if verify_equisat else None
    )

    input_witness = None
    witness_matches_ast = None
    if solve_res["status"] == "SAT":
        model_int = solve_res["assignment_int_keys"]
        input_witness = {
            name: bool(model_int[vid]) for name, vid in sorted(enc["input_var_map"].items())
        }
        ast_val = evaluate_circuit(norm_c, input_witness)
        witness_matches_ast = bool(ast_val == assert_output)
        if not witness_matches_ast:
            raise SatOracleError("Tseitin SAT witness disagreed with direct AST evaluation.")

    return {
        "ok": True,
        "action": "tseitin_circuit_to_cnf",
        "mode": "encode",
        "assert_output": assert_output,
        "status": solve_res["status"],
        "satisfiable": solve_res["satisfiable"],
        "input_var_map": enc["input_var_map"],
        "num_inputs": len(enc["input_var_map"]),
        "root_var": enc["root_var"],
        "total_cnf_vars": enc["total_vars"],
        "aux_vars_count": enc["aux_vars_count"],
        "num_cnf_clauses": len(cnf),
        "clauses": cnf,
        "input_assignment": input_witness,
        "witness_matches_direct_ast": witness_matches_ast,
        "lrat_proof": solve_res.get("lrat_proof"),
        "lrat_verified": solve_res.get("lrat_verified"),
        "equisatisfiability_verification": equisat_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ===========================================================================
# Subsystem 5: Certified Minimal Unsatisfiable Subset (MUS) Extractor
# ===========================================================================


def _extract_used_original_ids_from_lrat(
    num_original_clauses: int,
    lrat_proof: Sequence[Mapping[str, Any]],
) -> set[int]:
    """Trace backward from the derived empty clause in an LRAT proof to find used original clause IDs (1-based)."""
    ant_map: dict[int, list[int]] = {}
    empty_id: int | None = None
    for step in lrat_proof:
        if step.get("op") != "add":
            continue
        cid = int(step["id"])
        ant_map[cid] = [abs(int(a)) for a in step["antecedents"]]
        if len(step["clause"]) == 0 and empty_id is None:
            empty_id = cid
    if empty_id is None:
        return set(range(1, num_original_clauses + 1))

    used_orig: set[int] = set()
    visited: set[int] = set()
    stack = [empty_id]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        if 1 <= cur <= num_original_clauses:
            used_orig.add(cur)
        elif cur in ant_map:
            for aid in ant_map[cur]:
                if aid not in visited:
                    stack.append(aid)
    return used_orig


def extract_certified_mus(
    clauses: Sequence[Sequence[int]],
    *,
    num_vars: int | None = None,
    max_conflicts: int = DEFAULT_MAX_CONFLICTS,
) -> dict[str, Any]:
    """Compute a certified Minimal Unsatisfiable Subset (MUS) with LRAT proof & per-clause SAT witnesses."""
    t0 = time.perf_counter()
    clean_clauses, nv = _validate_cnf_clauses(
        clauses,
        num_vars_hint=num_vars,
        max_vars=MAX_VARIABLES,
        max_clauses=MAX_MUS_CLAUSES,
    )

    # Step 1: Verify input CNF is actually UNSAT
    init_res = cdcl_solve_with_proof(clean_clauses, num_vars=nv, max_conflicts=max_conflicts)
    if init_res["status"] == "RESOURCE_LIMIT":
        return {
            "ok": True,
            "status": "RESOURCE_LIMIT",
            "certified_mus": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    if init_res["status"] == "SAT":
        return {
            "ok": True,
            "status": "SAT_NO_MUS",
            "satisfiable": True,
            "certified_mus": False,
            "num_vars": nv,
            "original_clause_count": len(clean_clauses),
            "assignment": init_res["assignment"],
            "assignment_verified": True,
            "mus_clauses": None,
            "per_clause_removal_witnesses": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    # Step 2: Pre-shrink immediately via LRAT antecedent DAG closure
    used_1based = _extract_used_original_ids_from_lrat(len(clean_clauses), init_res["lrat_proof"])
    # Store 0-based indices into `clean_clauses`
    active_indices: list[int] = sorted(cid - 1 for cid in used_1based)

    # Step 3: Deletion-based MUS minimization with monotonicity witness preservation
    witnesses_by_idx: dict[int, dict[int, bool]] = {}
    sat_calls = 1
    pos = 0
    while pos < len(active_indices):
        target_idx = active_indices[pos]
        if target_idx in witnesses_by_idx:
            # Verify cached witness still satisfies all remaining clauses (always True by monotonicity)
            pos += 1
            continue
        trial_indices = active_indices[:pos] + active_indices[pos + 1 :]
        trial_clauses = [clean_clauses[i] for i in trial_indices]
        sat_calls += 1
        tr = cdcl_solve_with_proof(trial_clauses, num_vars=nv, max_conflicts=max_conflicts)
        if tr["status"] == "RESOURCE_LIMIT":
            return {
                "ok": True,
                "status": "RESOURCE_LIMIT",
                "certified_mus": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        if tr["status"] == "SAT":
            # target_idx is NECESSARY (transition clause) -> save its SAT witness!
            witnesses_by_idx[target_idx] = dict(tr["assignment_int_keys"])
            pos += 1
        else:
            # target_idx is REDUNDANT -> delete it AND trim any other unused clauses from its LRAT proof!
            sub_used_1b = _extract_used_original_ids_from_lrat(len(trial_clauses), tr["lrat_proof"])
            kept_set = {trial_indices[cid - 1] for cid in sub_used_1b}
            active_indices = [i for i in trial_indices if i in kept_set]
            # Re-align `pos` to first index not yet certified necessary
            pos = 0
            while pos < len(active_indices) and active_indices[pos] in witnesses_by_idx:
                pos += 1

    # Step 4: Independent Zero-Trust Final Certification of the MUS
    mus_clauses = [clean_clauses[i] for i in active_indices]
    mus_unsat_res = cdcl_solve_with_proof(mus_clauses, num_vars=nv, max_conflicts=max_conflicts)
    mus_unsat_verified = bool(
        mus_unsat_res["status"] == "UNSAT" and mus_unsat_res.get("lrat_verified") is True
    )
    if not mus_unsat_verified:
        raise SatOracleError("Final MUS failed independent LRAT UNSAT certification.")

    removal_witness_records: list[dict[str, Any]] = []
    all_removal_ok = True
    for mus_pos, orig_idx in enumerate(active_indices):
        w = witnesses_by_idx.get(orig_idx)
        if w is None:
            # Compute witness explicitly if somehow not cached
            rem = mus_clauses[:mus_pos] + mus_clauses[mus_pos + 1 :]
            rem_res = cdcl_solve_with_proof(rem, num_vars=nv, max_conflicts=max_conflicts)
            if rem_res["status"] != "SAT":
                raise SatOracleError(f"MUS minimality check failed: removing clause {orig_idx} stayed UNSAT.")
            w = dict(rem_res["assignment_int_keys"])
        rem_clauses = mus_clauses[:mus_pos] + mus_clauses[mus_pos + 1 :]
        rem_ok, rem_sat_cnt, _ = _verify_cnf_assignment(rem_clauses, w)
        removed_sat, _, _ = _verify_cnf_assignment([mus_clauses[mus_pos]], w)
        removed_falsified = not removed_sat
        step_ok = bool(rem_ok and removed_falsified)
        if not step_ok:
            all_removal_ok = False
        removal_witness_records.append({
            "mus_position": mus_pos,
            "original_clause_index_0based": orig_idx,
            "original_clause_index_1based": orig_idx + 1,
            "removed_clause": list(mus_clauses[mus_pos]),
            "witness_assignment": {str(k): bool(v) for k, v in sorted(w.items())},
            "remaining_clauses_satisfied": rem_sat_cnt,
            "remaining_clauses_total": len(rem_clauses),
            "remaining_clauses_all_satisfied": rem_ok,
            "removed_clause_falsified": removed_falsified,
            "witness_verified": step_ok,
        })

    certified_mus = bool(
        mus_unsat_verified
        and all_removal_ok
        and len(removal_witness_records) == len(mus_clauses)
    )
    if not certified_mus:
        raise SatOracleError("MUS certification failed independent witness verification.")

    return {
        "ok": True,
        "status": "MUS_CERTIFIED",
        "satisfiable": False,
        "certified_mus": True,
        "num_vars": nv,
        "original_clause_count": len(clean_clauses),
        "mus_size": len(mus_clauses),
        "clauses_removed": len(clean_clauses) - len(mus_clauses),
        "mus_clause_indices_0based": list(active_indices),
        "mus_clause_indices_1based": [i + 1 for i in active_indices],
        "mus_clauses": mus_clauses,
        "mus_unsat_lrat_verified": mus_unsat_verified,
        "mus_lrat_proof_steps": mus_unsat_res["lrat_proof_steps"],
        "mus_lrat_proof": mus_unsat_res["lrat_proof"],
        "all_removal_witnesses_verified": all_removal_ok,
        "per_clause_removal_witnesses": removal_witness_records,
        "sat_solver_calls": sat_calls,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def mus_minimal_unsat_subset_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `mus_minimal_unsat_subset`."""
    _validate_allowed_keys(
        params,
        frozenset({"clauses", "num_vars", "max_conflicts"}),
        "mus_minimal_unsat_subset",
    )
    if "clauses" not in params:
        raise SatOracleError("Action 'mus_minimal_unsat_subset' requires 'clauses'.")
    max_conflicts = _assert_int_range(
        params.get("max_conflicts", DEFAULT_MAX_CONFLICTS), 1, MAX_CONFLICTS, "max_conflicts"
    )
    res = extract_certified_mus(
        params["clauses"],
        num_vars=params.get("num_vars"),
        max_conflicts=max_conflicts,
    )
    res["action"] = "mus_minimal_unsat_subset"
    res["base_weight_mutation"] = 0.0
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ===========================================================================
# Certification Suite (15 Independent Non-Vacuous Invariants) & Receipt Verify
# ===========================================================================


def _build_full_adder_standard() -> tuple[dict[str, Any], dict[str, Any]]:
    """Standard Full Adder: Sum = a XOR b XOR cin, Cout = (a & b) | (cin & (a XOR b))."""
    axb = {"op": "XOR", "args": ["a", "b"]}
    sum_c = {"op": "XOR", "args": [axb, "cin"]}
    cout_c = {
        "op": "OR",
        "args": [
            {"op": "AND", "args": ["a", "b"]},
            {"op": "AND", "args": ["cin", axb]},
        ],
    }
    return sum_c, cout_c


def _build_full_adder_nand_only() -> tuple[dict[str, Any], dict[str, Any]]:
    """Classic 9-gate pure NAND Full Adder (completely different topology!)."""
    def nand(x: Any, y: Any) -> dict[str, Any]:
        return {"op": "NAND", "args": [x, y]}

    g1 = nand("a", "b")
    g2 = nand("a", g1)
    g3 = nand("b", g1)
    g4 = nand(g2, g3)  # a XOR b
    g5 = nand(g4, "cin")
    g6 = nand(g4, g5)
    g7 = nand(g5, "cin")
    sum_c = nand(g6, g7)
    cout_c = nand(g5, g1)
    return sum_c, cout_c


def _build_2bit_adder_cout_ripple_vs_cla() -> tuple[dict[str, Any], dict[str, Any]]:
    """Carry-out of 2-bit adder: Ripple-Carry vs Carry-Lookahead topology."""
    # Inputs: a0, b0, a1, b1, c0
    c1_ripple = {
        "op": "OR",
        "args": [
            {"op": "AND", "args": ["a0", "b0"]},
            {"op": "AND", "args": ["c0", {"op": "XOR", "args": ["a0", "b0"]}]},
        ],
    }
    c2_ripple = {
        "op": "OR",
        "args": [
            {"op": "AND", "args": ["a1", "b1"]},
            {"op": "AND", "args": [c1_ripple, {"op": "XOR", "args": ["a1", "b1"]}]},
        ],
    }
    # Carry-Lookahead: G1 | (P1 & G0) | (P1 & P0 & c0) where P_i = a_i | b_i, G_i = a_i & b_i
    g0 = {"op": "AND", "args": ["a0", "b0"]}
    p0 = {"op": "OR", "args": ["a0", "b0"]}
    g1 = {"op": "AND", "args": ["a1", "b1"]}
    p1 = {"op": "OR", "args": ["a1", "b1"]}
    c2_cla = {
        "op": "OR",
        "args": [
            g1,
            {"op": "AND", "args": [p1, g0]},
            {"op": "AND", "args": [p1, p0, "c0"]},
        ],
    }
    return c2_ripple, c2_cla


def certify_sat_drat_lrat_maxsat_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 15 non-vacuous mathematical invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_val = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    safe_out = _validate_safe_out_path(str(out_path)) if out_path is not None else None
    rng = np.random.default_rng(seed_val)

    # 1. CDCL SAT: 4-Queens + Petersen 3-Coloring + deterministic 3-SAT
    q4_clauses, q4_nv = generate_nqueens_cnf(4)
    q4_res = cdcl_solve_with_proof(q4_clauses, num_vars=q4_nv)
    # 6-node triangular prism graph (chromatic number 3 -> 3-colorable!)
    prism_edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
    col_clauses, col_nv = generate_graph_k_coloring_cnf(6, prism_edges, 3)
    col_res = cdcl_solve_with_proof(col_clauses, num_vars=col_nv)
    # Planted random 3-SAT (24 vars, 96 clauses guaranteed satisfied by planted model)
    planted = rng.integers(0, 2, size=24).astype(bool)
    sat3_clauses: list[list[int]] = []
    for _ in range(96):
        vs = rng.choice(24, size=3, replace=False)
        cl = []
        signs = rng.integers(0, 2, size=3).astype(bool)
        if not any(bool(planted[vs[k]]) == bool(signs[k]) for k in range(3)):
            signs[0] = bool(planted[vs[0]])
        for k in range(3):
            v1 = int(vs[k]) + 1
            cl.append(v1 if bool(signs[k]) else -v1)
        sat3_clauses.append(cl)
    sat3_res = cdcl_solve_with_proof(sat3_clauses, num_vars=24)
    inv01 = bool(
        q4_res["status"] == "SAT"
        and q4_res["assignment_verified"]
        and col_res["status"] == "SAT"
        and col_res["assignment_verified"]
        and sat3_res["status"] == "SAT"
        and sat3_res["assignment_verified"]
    )

    # 2. CDCL UNSAT: PHP(4,3) machine-checked LRAT + DRAT proof
    php43_clauses, php43_nv = generate_pigeonhole_cnf(4, 3)
    php43_res = cdcl_solve_with_proof(php43_clauses, num_vars=php43_nv, also_verify_drat=True)
    inv02 = bool(
        php43_res["status"] == "UNSAT"
        and php43_res["lrat_verified"] is True
        and php43_res["lrat_proof_steps"] >= 2
        and php43_res["drat_verification"] is not None
        and php43_res["drat_verification"]["verified"] is True
    )

    # 3. CDCL UNSAT: PHP(5,4) + Tseitin XOR-parity odd-charge UNSAT (LRAT checked)
    php54_clauses, php54_nv = generate_pigeonhole_cnf(5, 4)
    php54_res = cdcl_solve_with_proof(php54_clauses, num_vars=php54_nv)
    # 6-node cycle + chord with odd charge sum = 1 -> UNSAT
    xor_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
    xor_clauses, xor_nv = generate_tseitin_xor_parity_cnf(6, xor_edges, [1, 0, 0, 0, 0, 0])
    xor_res = cdcl_solve_with_proof(xor_clauses, num_vars=xor_nv)
    inv03 = bool(
        php54_res["status"] == "UNSAT"
        and php54_res["lrat_verified"] is True
        and php54_res["stats"]["conflicts"] > 0
        and xor_res["status"] == "UNSAT"
        and xor_res["lrat_verified"] is True
    )

    # 4. Independent DRAT & LRAT acceptance of BOTH RUP and genuine NON-RUP RAT steps!
    # Formula F_rat = [1, 2], [-1, 2], [1, -2], [-1, -2] (UNSAT on vars 1, 2)
    # Add genuine NON-RUP RAT clause `[3, 1]` (var 3 is fresh, so NOT RUP since ~3,~1 does not conflict,
    # YET RAT on pivot 3 because 0 active clauses contain -3!).
    # Also test a non-trivial RAT where `-3` DOES appear in DB!
    # Take F_rat2:
    #   1: [1, 2]
    #   2: [-1, 2]
    #   3: [1, -2]
    #   4: [-1, -2]
    #   5: [-3, 1, 2]  (contains -3!)
    # Clause `6: [3, -1]` is NOT RUP (assuming -3, 1 leaves [1,-2] -> -2 and [-1,-2] -> conflict? Wait:
    # let's pick a SAT-preserving RAT clause on a formula where `~clause` does NOT conflict!).
    # Take F_rat_real:
    #   1: [-1, 2]
    #   2: [-2, 1]
    #   3: [-1, -2, 3]
    #   4: [1, 2, 3]
    #   5: [-3]
    # Notice F_rat_real is UNSAT! Under `~[1, 3]` -> `1=F, 3=F`:
    #   clause 1 (-1,2) sat; clause 2 (-2,1) forces -2; clause 4 (1,2,3) conflicts -> that's RUP.
    # Instead, construct an UNSAT formula where `[4]` is pure/blocked (NOT RUP!) AND another where
    # `-p` DOES occur with non-tautological resolvent proven via unit propagation:
    #   1: [1, 2]
    #   2: [-1, 2]
    #   3: [-2, 3]
    #   4: [-2, -3]
    #   5: [-4, -1, 2]  (contains -4; resolvent with [4, 1] on 4 is tautological (-1 vs 1)!)
    #   6: [-4, 5]      (contains -4; wait: with [4, -5], resolvent with 6 is tautological, and for 5:
    #                    assuming -4, 5, 1, -2 -> clause 1 [1, 2] sat? No, let's check!)
    # Cleanest non-trivial RAT example (explicitly verified):
    #   1: [1, 2]
    #   2: [-1, 2]
    #   3: [-2, 3]
    #   4: [-2, -3]
    #   5: [-4, -5]     (contains -4!)
    #   6: [5, -2]      (helps resolve clause 5!)
    # Add `7: [4]` (pivot = 4):
    #   Is `[4]` RUP? Assume -4:
    #     - Clause 1 ([1, 2]), 2 ([-1, 2]), 3 ([-2, 3]), 4 ([-2, -3]), 5 ([-4, -5] sat!), 6 ([5, -2])
    #     - NONE of clauses 1..6 are unit under {-4}! So `[4]` is STRICTLY NON-RUP!
    #   Is `[4]` RAT on pivot 4?
    #     - Active clauses containing `-4`: ONLY clause 5 (`[-4, -5]`).
    #     - Falsify `clause 5 \ {-4}` = `[-5]` -> set `5 = True` (along with `4 = False`).
    #     - Wait: under `{4=F, 5=T}`, still no unit clause in 1..4!
    #   Make clause 5 = `[-4, 2]` and clause 6 = `[1, -2]`? Even better:
    #     1: [-4, 2]    (contains -4!)
    #     2: [-2, 3]
    #     3: [-2, -3]
    #     4: [1, 2]
    #     5: [-1, 2]
    #   WAIT: Look at `[4]` on clauses 1..5!
    #   - Assume `-4` (`4 = False`):
    #     - Clause 1 `[-4, 2]` is SAT (since `-4` is True)!
    #     - Clauses 2, 3, 4, 5 all have 2 unassigned literals! ZERO unit propagations!
    #     - Therefore `[4]` is **STRICTLY NOT RUP**!
    #   - Now check RAT on pivot `4` for `[4]`:
    #     - Active clauses containing `-4`: ONLY clause 1 (`[-4, 2]`).
    #     - Resolvent assumption: `~[4]` (`4 = False`) AND `~([2])` (`2 = False`)!
    #     - Wait: with `2 = False`, clause 4 (`[1, 2]`) propagates `1 = True`, and clause 5 (`[-1, 2]`) CONFLICTS!!
    #     - LRAT hint for clause 7 `[4]`: `[-1, 4, 5]` (negative `-1` for RAT clause 1, then unit hint `4`, conflict hint `5`)!!
    #   - Then finish the UNSAT proof with RUP steps:
    #     - `8: [2]` with hints `[4, 5]`? Wait: assume `-2` -> clause 4 `[1, 2]` propagates `1`, clause 5 `[-1, 2]` conflicts! YES!
    #     - `9: []` with hints `[8, 2, 3]` -> clause 8 propagates `2`, clause 2 `[-2, 3]` propagates `3`, clause 3 `[-2, -3]` conflicts! YES!
    rat_cnf = [
        [-4, 2],   # 1
        [-2, 3],   # 2
        [-2, -3],  # 3
        [1, 2],    # 4
        [-1, 2],   # 5
    ]
    rat_lrat_proof = [
        {"op": "add", "id": 6, "clause": [4], "antecedents": [-1, 4, 5]},  # Genuine NON-RUP RAT!
        {"op": "add", "id": 7, "clause": [2], "antecedents": [4, 5]},      # RUP
        {"op": "add", "id": 8, "clause": [], "antecedents": [7, 2, 3]},    # Empty clause RUP
    ]
    rat_drat_proof = [
        {"op": "add", "clause": [4]},
        {"op": "add", "clause": [2]},
        {"op": "add", "clause": []},
    ]
    rat_lrat_chk = verify_lrat_proof(rat_cnf, rat_lrat_proof)
    rat_drat_chk = verify_drat_proof(rat_cnf, rat_drat_proof)
    inv04 = bool(
        rat_lrat_chk["verified"] is True
        and rat_lrat_chk["rat_steps"] == 1
        and rat_lrat_chk["rup_steps"] == 2
        and rat_drat_chk["verified"] is True
        and rat_drat_chk["rat_steps"] == 1
        and rat_drat_chk["rup_steps"] == 2
    )

    # 5. Forged LRAT rejection (5 distinct attacks with exact failing_step!)
    php_proof = copy.deepcopy(php43_res["lrat_proof"])
    # Attack A: corrupt literal in step 0
    atk_lrat_a = copy.deepcopy(php_proof)
    atk_lrat_a[0]["clause"] = [99]
    chk_la = verify_lrat_proof(php43_clauses, atk_lrat_a)
    # Attack B: drop final antecedent on last step
    atk_lrat_b = copy.deepcopy(php_proof)
    atk_lrat_b[-1]["antecedents"] = atk_lrat_b[-1]["antecedents"][:-1]
    chk_lb = verify_lrat_proof(php43_clauses, atk_lrat_b)
    # Attack C: delete an antecedent then reference it
    atk_lrat_c = [
        {"op": "del", "ids": [1]},
        {"op": "add", "id": 23, "clause": [], "antecedents": [1]},
    ]
    chk_lc = verify_lrat_proof(php43_clauses, atk_lrat_c)
    # Attack D: incomplete proof (drop final empty clause step)
    atk_lrat_d = copy.deepcopy(php_proof[:-1])
    chk_ld = verify_lrat_proof(php43_clauses, atk_lrat_d)
    # Attack E: forged RAT missing active clause `-4` (omit `-1` from RAT hints)
    atk_lrat_e = [
        {"op": "add", "id": 6, "clause": [4], "antecedents": []},
        {"op": "add", "id": 7, "clause": [2], "antecedents": [4, 5]},
        {"op": "add", "id": 8, "clause": [], "antecedents": [7, 2, 3]},
    ]
    chk_le = verify_lrat_proof(rat_cnf, atk_lrat_e)
    inv05 = bool(
        (not chk_la["verified"]) and chk_la["failing_step"] == 0
        and (not chk_lb["verified"]) and chk_lb["failing_step"] == len(php_proof) - 1
        and (not chk_lc["verified"]) and chk_lc["failing_step"] == 1 and chk_lc["failure_reason"] == "UNKNOWN_ANTECEDENT_ID"
        and (not chk_ld["verified"]) and chk_ld["failure_reason"] == "INCOMPLETE_PROOF_NO_EMPTY_CLAUSE"
        and (not chk_le["verified"]) and chk_le["failing_step"] == 0
    )

    # 6. Forged DRAT rejection (5 distinct attacks with exact failing_step!)
    sat_simple = [[1, 2], [-1, 2]]  # SAT (2=True)
    chk_da = verify_drat_proof(sat_simple, [{"op": "add", "clause": []}])  # forged empty on SAT
    chk_db = verify_drat_proof(
        [[1, 2], [-1, -2]],
        [{"op": "add", "clause": [1]}, {"op": "add", "clause": []}],
    )  # [1] fails RUP and RAT (resolvent with [-1,-2] gives [-2], no conflict)
    chk_dc = verify_drat_proof(
        php43_clauses,
        [{"op": "del", "clause": [99, -98]}, {"op": "add", "clause": []}],
    )  # delete nonexistent clause
    chk_dd = verify_drat_proof(
        rat_cnf,
        [{"op": "add", "clause": [4]}, {"op": "add", "clause": [2]}],
    )  # incomplete proof
    # Tamper step 1 in valid PHP(4,3) DRAT proof with an unjustified unit clause [1]
    php_drat = lrat_to_drat_steps(php_proof)
    php_drat_tampered = [php_drat[0], {"op": "add", "clause": [1]}] + php_drat[2:]
    chk_de = verify_drat_proof(php43_clauses, php_drat_tampered)
    inv06 = bool(
        (not chk_da["verified"]) and chk_da["failing_step"] == 0
        and (not chk_db["verified"]) and chk_db["failing_step"] == 0 and chk_db["failure_reason"] == "DRAT_NOT_RUP_OR_RAT"
        and (not chk_dc["verified"]) and chk_dc["failing_step"] == 0 and chk_dc["failure_reason"] == "DRAT_DELETE_MISSING_CLAUSE"
        and (not chk_dd["verified"]) and chk_dd["failure_reason"] == "INCOMPLETE_PROOF_NO_EMPTY_CLAUSE"
        and (not chk_de["verified"]) and chk_de["failing_step"] == 1 and chk_de["failure_reason"] == "DRAT_NOT_RUP_OR_RAT"
    )

    # 7. RC2 Weighted Partial MaxSAT: overlapping multi-weight cores + Totalizer + LB == UB vs exhaustive
    maxsat_hard = [
        [1, 2, 3],
        [-1, -2],
        [-2, -3],
        [-3, -4],
        [4, 5],
    ]
    maxsat_soft = [
        {"clause": [1], "weight": 7},
        {"clause": [2], "weight": 5},
        {"clause": [3], "weight": 6},
        {"clause": [4], "weight": 4},
        {"clause": [-5], "weight": 3},
        {"clause": [-1, -3], "weight": 8},
        {"clause": [1, -4], "weight": 2},
        {"clause": [-2, 5], "weight": 5},
        {"clause": [-1, 4], "weight": 9},
        {"clause": [2, 3], "weight": 6},
    ]
    rc2_res = solve_weighted_maxsat_rc2(
        maxsat_hard, maxsat_soft, num_vars=5, verify_exhaustive=True
    )
    inv07 = bool(
        rc2_res["status"] == "OPTIMAL"
        and rc2_res["certified_optimal"] is True
        and rc2_res["lower_bound"] == rc2_res["upper_bound"]
        and rc2_res["duality_gap"] == 0
        and rc2_res["cores_extracted"] >= 2
        and rc2_res["all_core_lrat_verified"] is True
        and rc2_res["core_weight_sum"] == rc2_res["lower_bound"]
        and rc2_res["exhaustive_verification"]["matches_rc2"] is True
    )

    # 8. RC2 MaxSAT edge cases: zero-cost SAT AND UNSAT hard clauses
    rc2_zero = solve_weighted_maxsat_rc2(
        [[1, 2]], [{"clause": [1], "weight": 4}, {"clause": [2], "weight": 9}], verify_exhaustive=True
    )
    rc2_unsat_hard = solve_weighted_maxsat_rc2(
        [[1], [-1]], [{"clause": [2], "weight": 5}]
    )
    inv08 = bool(
        rc2_zero["status"] == "OPTIMAL"
        and rc2_zero["lower_bound"] == 0
        and rc2_zero["upper_bound"] == 0
        and rc2_zero["exhaustive_verification"]["matches_rc2"] is True
        and rc2_unsat_hard["status"] == "UNSAT_HARD"
        and rc2_unsat_hard["hard_unsat_lrat_verified"] is True
    )

    # 9. Tseitin all 7 gates (AND, OR, XOR, NAND, NOR, IFF, NOT) exhaustive 2^n equisatisfiability
    all7_circuit = {
        "op": "IFF",
        "args": [
            {
                "op": "XOR",
                "args": [
                    {"op": "AND", "args": ["x1", {"op": "NOT", "args": ["x2"]}]},
                    {"op": "NAND", "args": ["x2", "x3"]},
                ],
            },
            {
                "op": "OR",
                "args": [
                    {"op": "NOR", "args": ["x3", "x4"]},
                    {"op": "AND", "args": ["x1", "x4"]},
                ],
            },
        ],
    }
    ts_enc = tseitin_circuit_to_cnf_action({"mode": "encode", "circuit": all7_circuit, "assert_output": True})
    inv09 = bool(
        ts_enc["ok"] is True
        and ts_enc["status"] == "SAT"
        and ts_enc["witness_matches_direct_ast"] is True
        and ts_enc["equisatisfiability_verification"]["equisatisfiable_verified"] is True
        and ts_enc["equisatisfiability_verification"]["truth_table_rows_checked"] == 16
    )

    # 10. Tseitin Miter Equivalence Proof: Standard vs NAND-only Full Adder + 2-bit Ripple vs CLA
    fa_sum_std, fa_cout_std = _build_full_adder_standard()
    fa_sum_nand, fa_cout_nand = _build_full_adder_nand_only()
    miter_sum = tseitin_circuit_to_cnf_action({
        "mode": "equivalence_check",
        "circuit_a": fa_sum_std,
        "circuit_b": fa_sum_nand,
    })
    miter_cout = tseitin_circuit_to_cnf_action({
        "mode": "equivalence_check",
        "circuit_a": fa_cout_std,
        "circuit_b": fa_cout_nand,
    })
    c2_rip, c2_cla = _build_2bit_adder_cout_ripple_vs_cla()
    miter_2bit = tseitin_circuit_to_cnf_action({
        "mode": "equivalence_check",
        "circuit_a": c2_rip,
        "circuit_b": c2_cla,
    })
    inv10 = bool(
        miter_sum["equivalent"] is True and miter_sum["lrat_verified"] is True
        and miter_cout["equivalent"] is True and miter_cout["lrat_verified"] is True
        and miter_2bit["equivalent"] is True and miter_2bit["lrat_verified"] is True
    )

    # 11. Tseitin Miter Buggy Circuit Counterexample Detection
    # Flip a single minterm (a=1, b=1, cin=1) on Full Adder Sum!
    buggy_sum = {
        "op": "XOR",
        "args": [
            fa_sum_std,
            {"op": "AND", "args": ["a", "b", "cin"]},
        ],
    }
    miter_bug = tseitin_circuit_to_cnf_action({
        "mode": "equivalence_check",
        "circuit_a": fa_sum_std,
        "circuit_b": buggy_sum,
    })
    inv11 = bool(
        miter_bug["equivalent"] is False
        and miter_bug["counterexample_verified"] is True
        and miter_bug["counterexample"] == {"a": True, "b": True, "cin": True}
        and miter_bug["circuit_a_value"] != miter_bug["circuit_b_value"]
    )

    # 12. MUS Certified Minimal Unsatisfiable Subset on padded PHP(3,2) + decoys
    php32_clauses, _ = generate_pigeonhole_cnf(3, 2)  # 6 vars, 9 clauses (all 9 minimal!)
    decoys = [
        [7, 8, 9],
        [-7, 8],
        [-8, 9],
        [1, 2, 7],
        [-1, 9],
        [10, 11],
        [-10, 12],
        [1, 3, 5, 11],
        [2, 4, 6, 12],
        [-11, -12, 7],
        [1, -2, 8],
        [3, -4, 9],
    ]
    padded_cnf = decoys[:5] + php32_clauses + decoys[5:]
    mus_res = extract_certified_mus(padded_cnf)
    inv12 = bool(
        mus_res["status"] == "MUS_CERTIFIED"
        and mus_res["certified_mus"] is True
        and mus_res["mus_unsat_lrat_verified"] is True
        and mus_res["all_removal_witnesses_verified"] is True
        and mus_res["mus_size"] == 9
        and mus_res["clauses_removed"] == len(decoys)
        and len(mus_res["per_clause_removal_witnesses"]) == 9
    )

    # 13. Fail-Closed Fuzzer Contract & Resource Caps
    f_checks = [
        dispatch_sat_drat_lrat_maxsat_oracle()["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle(None)["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "cdcl_solve_with_proof", "params": None})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "nonexistent_action"})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "cdcl_solve_with_proof", "params": {"clauses": [[0]]}})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "cdcl_solve_with_proof", "params": {"clauses": [[True]]}})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "cdcl_solve_with_proof", "params": {"clauses": [[MAX_VARIABLES + 1]]}})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "cdcl_solve_with_proof", "params": {"clauses": [[float("nan")]]}})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "weighted_maxsat_rc2_dual_cert", "params": {"soft_clauses": [{"clause": [1], "weight": 0}]}})["ok"] is False,
        dispatch_sat_drat_lrat_maxsat_oracle({"action": "certify_sat_drat_lrat_maxsat_suite", "params": {"out_path": "../../etc/passwd"}})["ok"] is False,
    ]
    inv13 = all(f_checks)

    # 14. OpenAI Tool Schema & Deterministic Reproducibility
    schema = get_openai_tool_schema()
    php43_rep = cdcl_solve_with_proof(php43_clauses, num_vars=php43_nv)
    inv14 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and php43_rep["lrat_proof"] == php43_res["lrat_proof"]
        and len(_strict_dumps(schema)) > 100
    )

    # 15. Owner-Sovereign Zero Weight Mutation & Runtime Budget
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    owner_doc = owner_sovereign_contract()
    inv15 = bool(
        validate_owner_sovereign_contract(owner_doc)
        and owner_doc["base_weight_mutation"] == 0.0
        and elapsed_ms < 5000.0
    )

    checks = {
        "inv01_cdcl_sat_nqueens_coloring_3sat_verified": inv01,
        "inv02_cdcl_unsat_php43_machine_checked_lrat_and_drat": inv02,
        "inv03_cdcl_unsat_php54_and_tseitin_xor_parity_lrat": inv03,
        "inv04_independent_drat_lrat_rup_and_nonrup_rat_acceptance": inv04,
        "inv05_forged_lrat_rejection_5_attacks_exact_failing_step": inv05,
        "inv06_forged_drat_rejection_5_attacks_exact_failing_step": inv06,
        "inv07_rc2_weighted_maxsat_lb_eq_ub_totalizer_per_core_lrat": inv07,
        "inv08_rc2_maxsat_zero_cost_sat_and_unsat_hard_lrat": inv08,
        "inv09_tseitin_all_7_gates_exhaustive_equisatisfiability": inv09,
        "inv10_tseitin_miter_full_adder_and_2bit_adder_lrat_proofs": inv10,
        "inv11_tseitin_miter_buggy_circuit_verified_counterexample": inv11,
        "inv12_mus_minimal_unsat_subset_lrat_and_all_removal_witnesses": inv12,
        "inv13_fuzzer_contract_fail_closed_and_resource_caps": inv13,
        "inv14_openai_tool_schema_and_bit_exact_determinism": inv14,
        "inv15_owner_sovereign_zero_weight_mutation_and_runtime_budget": inv15,
    }
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    summary = {
        "php43_lrat_steps": php43_res["lrat_proof_steps"],
        "php43_conflicts": php43_res["stats"]["conflicts"],
        "php54_lrat_steps": php54_res["lrat_proof_steps"],
        "php54_conflicts": php54_res["stats"]["conflicts"],
        "xor_parity_lrat_steps": xor_res["lrat_proof_steps"],
        "rat_lrat_rat_steps": rat_lrat_chk["rat_steps"],
        "rat_drat_rat_steps": rat_drat_chk["rat_steps"],
        "rc2_weighted_opt_cost": rc2_res["optimal_cost"],
        "rc2_weighted_lb": rc2_res["lower_bound"],
        "rc2_weighted_ub": rc2_res["upper_bound"],
        "rc2_cores_certified": rc2_res["cores_extracted"],
        "rc2_totalizer_clauses": rc2_res["totalizer_clauses_added"],
        "miter_full_adder_sum_lrat_steps": miter_sum["lrat_proof_steps"],
        "miter_full_adder_cout_lrat_steps": miter_cout["lrat_proof_steps"],
        "miter_2bit_adder_lrat_steps": miter_2bit["lrat_proof_steps"],
        "mus_original_clauses": mus_res["original_clause_count"],
        "mus_minimal_size": mus_res["mus_size"],
        "mus_lrat_steps": mus_res["mus_lrat_proof_steps"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "seed": seed_val,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_doc,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if safe_out is not None:
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return _sanitize_for_strict_json(receipt)


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    """Verify SHA-256 tamper-evident integrity and invariant completeness of a cert receipt."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"ok": False, "verified": False, "error": f"Receipt file not found: {p}"}
        doc = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"ok": False, "verified": False, "error": "Invalid receipt argument."}

    if not isinstance(doc, dict) or "payload" not in doc:
        return {"ok": False, "verified": False, "error": "Receipt missing 'payload'."}

    expected_payload_sha = _canonical_sha256(doc["payload"])
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

    expected_receipt_sha = _canonical_sha256(doc)
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    receipt_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_ok = bool(
        doc["payload"].get("all_invariants_passed") is True
        and doc["payload"].get("invariants_passed", 0) >= 12
        and doc["payload"].get("invariants_passed") == doc["payload"].get("invariants_total")
    )
    verified = bool(payload_ok and receipt_ok and owner_ok and invariants_ok)
    return {
        "ok": verified,
        "verified": verified,
        "payload_sha256_valid": payload_ok,
        "receipt_sha256_valid": receipt_ok,
        "owner_sovereign_valid": owner_ok,
        "invariants_passed": doc["payload"].get("invariants_passed"),
        "invariants_total": doc["payload"].get("invariants_total"),
        "receipt_sha256": claimed_receipt_sha,
    }


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ===========================================================================


SAT_DRAT_LRAT_MAXSAT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #128 / Engine #82: CDCL SAT Solver with 2-Watched Literals, 1-UIP, VSIDS "
            "& LRAT Proof Emission; Independent Zero-Trust DRAT (RUP+RAT) & LRAT Proof-Trace "
            "Checker; Core-Guided Weighted MaxSAT (RC2 + Unary Totalizer) with Per-Core LRAT "
            "Dual-Bound Optimality Certificates (LB == UB); Deterministic Tseitin Circuit-to-CNF "
            "Encoder & Miter Functional Equivalence Prover; and Certified Minimal Unsatisfiable "
            "Subset (MUS) Extractor with Per-Clause Removal SAT Witnesses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "SAT/Proof/MaxSAT/Tseitin/MUS action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object (never null).",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = SAT_DRAT_LRAT_MAXSAT_SCHEMA
TOOL_SCHEMA = SAT_DRAT_LRAT_MAXSAT_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a defensive deep copy of the OpenAI tool schema."""
    return copy.deepcopy(SAT_DRAT_LRAT_MAXSAT_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def dispatch_sat_drat_lrat_maxsat_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed single-argument dispatcher for Tool #128 / Engine #82."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response(
                "Missing required argument 'payload' (dict or JSON object with 'action').",
                code="MISSING_PARAMS",
            )
        if payload is None:
            return _error_response(
                "Argument 'payload' must be a dict or JSON object, not None.",
                code="INVALID_PARAMS",
            )

        if isinstance(payload, str):
            raw_bytes = payload.encode("utf-8", errors="strict")
            if len(raw_bytes) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        if raw_action is None:
            return _error_response("Missing required string field 'action'.", code="MISSING_ACTION")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
        chosen = raw_action.strip()
        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != "action"}

        _validate_input_tree(p_dict)

        if action_name == "cdcl_solve_with_proof":
            res = cdcl_solve_with_proof_action(p_dict)
        elif action_name == "verify_drat_lrat_proof":
            res = verify_drat_lrat_proof_action(p_dict)
        elif action_name == "weighted_maxsat_rc2_dual_cert":
            res = weighted_maxsat_rc2_dual_cert_action(p_dict)
        elif action_name == "tseitin_circuit_to_cnf":
            res = tseitin_circuit_to_cnf_action(p_dict)
        elif action_name == "mus_minimal_unsat_subset":
            res = mus_minimal_unsat_subset_action(p_dict)
        else:
            _validate_allowed_keys(
                p_dict, frozenset({"out_path", "seed"}), "certify_sat_drat_lrat_maxsat_suite"
            )
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_sat_drat_lrat_maxsat_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_sat_drat_lrat_maxsat_suite",
                "receipt": cert,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        res.setdefault("module", MODULE_NAME)
        res.setdefault("tool_name", TOOL_NAME)
        res.setdefault("tool_number", TOOL_NUMBER)
        res.setdefault("engine_number", ENGINE_NUMBER)
        res.setdefault("schema_version", SCHEMA_VERSION)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (SatOracleError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_sat_drat_lrat_maxsat_oracle = dispatch_sat_drat_lrat_maxsat_oracle
run_tool = dispatch_sat_drat_lrat_maxsat_oracle
execute_tool = dispatch_sat_drat_lrat_maxsat_oracle
certify_oracle = certify_sat_drat_lrat_maxsat_oracle


# ===========================================================================
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-47D — Tool #128 / Engine #82: CDCL SAT, Independent DRAT/LRAT "
            "UNSAT Proof-Trace Checker, Weighted MaxSAT (RC2) Dual-Bound Witness Oracle, "
            "Tseitin Miter Equivalence Prover & Certified MUS Extractor."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 15-invariant certification and seal audits/sat_drat_lrat_maxsat_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt or str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        ver = verify_certification_receipt(target)
        print(_strict_dumps(ver, indent=2))
        return 0 if ver.get("verified") else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out) if args.out else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
        receipt = certify_sat_drat_lrat_maxsat_oracle(out_path=out_p, seed=args.seed)
        compact = {
            "ok": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "out_path": str(out_p),
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(compact, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.demo or args.command == "demo":
        receipt = certify_sat_drat_lrat_maxsat_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps({
            "ok": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "summary": receipt["payload"]["summary"],
            "receipt_sha256": receipt["receipt_sha256"],
        }, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action value.", code="MISSING_ACTION"), indent=2))
            return 2
        res = dispatch_sat_drat_lrat_maxsat_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "SAT_DRAT_LRAT_MAXSAT_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "SatOracleError",
    "CDCLSolver",
    "cdcl_solve_with_proof",
    "verify_lrat_proof",
    "verify_drat_proof",
    "parse_drat_text",
    "parse_lrat_text",
    "lrat_to_drat_steps",
    "solve_weighted_maxsat_rc2",
    "evaluate_circuit",
    "tseitin_encode_ast",
    "extract_certified_mus",
    "generate_pigeonhole_cnf",
    "generate_nqueens_cnf",
    "generate_graph_k_coloring_cnf",
    "generate_tseitin_xor_parity_cnf",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "get_openai_tool_schema",
    "dispatch_sat_drat_lrat_maxsat_oracle",
    "run_sat_drat_lrat_maxsat_oracle",
    "run_tool",
    "execute_tool",
    "certify_sat_drat_lrat_maxsat_oracle",
    "certify_oracle",
    "verify_certification_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
