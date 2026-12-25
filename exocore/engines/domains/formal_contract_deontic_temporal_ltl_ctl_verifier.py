#!/usr/bin/env python3
"""Wave-37F (Tool #108 / Super-Engine #62): Formal Temporal Logic (CTL / LTL)
Kripke Model Checker, Counterexample Witness Generator & Deontic / Smart-Contract
State-Machine Verifier Super-Engine.

Pure Python 3.13 stdlib + NumPy ONLY.
Zero `eval`, zero `exec`, zero `compile`, zero `shell=True`, zero `pickle`,
zero `yaml`, strict finite JSON (`allow_nan=False`), Owner-Sovereign, zero
writes to Macintosh HD.

Core Subsystems:
  1. Exact CTL Explicit-State Kripke Model Checker (Knaster-Tarski Fixed-Points):
     - Full CTL AST (`Atom`, `Bool`, `Not`, `And`, `Or`, `Implies`, `Iff`,
       `EX`, `AX`, `EF`, `AF`, `EG`, `AG`, `EU`, `AU`) with recursive-descent
       parser AND structured dict AST input.
     - Exact Knaster-Tarski least/greatest fixed-point evaluation over arbitrary
       Kripke structures M = (S, S_0, R, L) using NumPy boolean adjacency
       matrices, exact deadlock detection, and Tarjan SCC analysis.
     - Globally minimal-length counterexample & witness path extraction:
       finite shortest path for `AG p` safety violations, exact minimal lasso
       `prefix + cycle` for `AF p` / `AG (p -> AF q)` liveness failures, and
       independent path/lasso verification.
     - Built-in explicit-state Peterson 2-process mutual exclusion benchmark
       proving mutual exclusion (`AG !(crit1 & crit2)`), starvation-freedom
       (`AG (try1 -> AF crit1)`), and deadlock-freedom (`AG EX true`), plus
       unfair-interleaving and broken-mutex counterexample benchmarks.
  2. Exact Bounded & Unbounded LTL Lasso Model Checker (`X`, `F`, `G`, `U`, `R`):
     - Exact periodic LTL semantics over arbitrary finite lasso traces
       (u . v^omega) via exact least/greatest fixed-point dynamic programming.
     - Exact on-the-fly Negation Normal Form (NNF) + Gerth-Peled-Vardi-Wolper
       LTL-to-Generalized-Buchi-Automaton (GBA) product model checker with
       Tarjan accepting-SCC detection, bounded length verification, and
       independent lasso counterexample verification for safety (`G !bad`),
       liveness (`G (req -> F grant)`), persistence (`F G p`), and release
       (`p R q`).
  3. Standard Deontic Logic (SDL / KD), Kant's Principle & Hohfeldian Verifier:
     - Exact propositional SAT engine (vectorized NumPy truth tables for
       <= 14 propositions, exact DPLL fallback for larger bases).
     - Detects direct deontic conflicts (O(p) & O(~p)), prohibition-permission
       conflicts (F(p) & P(p)), multi-way normative contradictions with exact
       Minimal Unsatisfiable Subsets (MUS), and constructs verified KD Kripke
       ideal-world witness models when consistent.
     - Verifies Kant's "ought implies can" (O(phi) -> Diamond phi) against
       physical/domain constraints and agent capabilities.
     - Verifies Hohfeldian legal correlative symmetry (Claim <-> Duty,
       Privilege <-> NoRight, Power <-> Liability, Immunity <-> Disability),
       jural opposite contradictions, and cross-layer SDL consistency.
  4. Symbolic Finite-State Smart-Contract & Escrow Reentrancy Verifier:
     - Exact integer-arithmetic state-space explorer with call stacks,
       untrusted external callback hooks, and multi-party escrow lifecycles.
     - Proves global value conservation (contract + external wallets = const),
       catches reentrancy double-withdraw bugs on Checks-Interactions-Effects
       contracts with an exact shortest exploit trace, and certifies patched
       Checks-Effects-Interactions (CEI) and reentrancy-guarded contracts with
       0 violations (including direct CTL safety verification).
  5. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` /
     `TEMPORAL_LTL_CTL_DEONTIC_TOOL_SCHEMA`), Fail-Closed Dispatcher
     (`dispatch_temporal_ltl_ctl_deontic` / `run_tool`), 14-Invariant
     Certification Suite (`--certify`), Receipt Verifier (`--verify-receipt`),
     and CLI (`--schema`, `--action`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import copy
import hashlib
import hmac
import json
import math
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# SECTION 1: CONSTANTS, METADATA, SECURITY & STRICT FINITE JSON GUARDS
# ---------------------------------------------------------------------------

MODULE_NAME = "formal_contract_deontic_temporal_ltl_ctl_verifier"
TOOL_NAME = "formal_contract_deontic_temporal_ltl_ctl_verifier"
TOOL_NUMBER = 108
SUPER_ENGINE_NUMBER = 62
ENGINE_VERSION = "1.0.0"
WAVE_TAG = "Wave-37F"
SCHEMA_VERSION = "exocore.formal_contract_deontic_temporal_ltl_ctl_verifier.v1"
RECEIPT_SCHEMA_VERSION = "exocore.formal_contract_deontic_temporal_cert.v1"

SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = SCRIPTS_DIR.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "formal_contract_deontic_temporal_cert.json"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")

OWNER_SOVEREIGN_POLICY: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "advisory_only": False,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "base_weight_mutation": 0.0,
    "strict_finite_json": True,
    "zero_mac_hd_writes": True,
}

VALID_ACTIONS: tuple[str, ...] = (
    "check_ctl_kripke",
    "check_ltl_lasso",
    "verify_deontic_contract",
    "audit_state_machine_reentrancy",
    "certify_formal_temporal_suite",
)

# Strict DoS / Resource Caps
MAX_STRING_LEN = 65_536
MAX_FORMULA_LEN = 4_096
MAX_LEXEMES = 1_024
MAX_AST_DEPTH = 48
MAX_NESTING_DEPTH = 32
MAX_ERROR_LEN = 600

MAX_KRIPKE_STATES = 4_096
MAX_KRIPKE_TRANSITIONS = 32_768
MAX_LTL_BOUND = 128
MAX_LTL_SUBFORMULAS = 64
MAX_LTL_PRODUCT_STATES = 40_000
MAX_LASSO_LEN = 2_048

MAX_DEONTIC_NORMS = 128
MAX_DEONTIC_PROPS = 48
NUMPY_TRUTH_TABLE_PROP_LIMIT = 14
MAX_DPLL_NODES = 100_000
MAX_HOHFELD_RELATIONS = 256

MAX_CONTRACT_STATES = 25_000
MAX_CONTRACT_CALL_DEPTH = 6


class FormalVerifierValidationError(ValueError):
    """Fail-closed validation error for malformed or adversarial inputs."""

    def __init__(self, message: str, error_code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.error_code = error_code


def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\x00", "")
    return clean if len(clean) <= MAX_ERROR_LEN else clean[: MAX_ERROR_LEN - 3] + "..."


def _assert_finite_input(obj: Any, *, depth: int = 0) -> None:
    """Recursively reject NaN, Inf, null bytes, and excessive nesting."""
    if depth > MAX_NESTING_DEPTH:
        raise FormalVerifierValidationError(
            f"Input exceeds maximum nesting depth {MAX_NESTING_DEPTH}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise FormalVerifierValidationError(
                "Non-finite floating-point value (NaN/Inf) rejected",
                error_code="NON_FINITE_NUMBER",
            )
        return
    if isinstance(obj, (np.floating,)):
        if not math.isfinite(float(obj)):
            raise FormalVerifierValidationError(
                "Non-finite NumPy floating-point value rejected",
                error_code="NON_FINITE_NUMBER",
            )
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise FormalVerifierValidationError(
                f"String exceeds maximum length {MAX_STRING_LEN}",
                error_code="DOS_LIMIT_EXCEEDED",
            )
        if "\x00" in obj:
            raise FormalVerifierValidationError(
                "Null byte rejected in input string",
                error_code="SECURITY_REJECTED",
            )
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise FormalVerifierValidationError(
                    f"Mapping keys must be strings, got {type(k).__name__}",
                    error_code="INVALID_INPUT",
                )
            _assert_finite_input(k, depth=depth + 1)
            _assert_finite_input(v, depth=depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_finite_input(item, depth=depth + 1)
        return
    raise FormalVerifierValidationError(
        f"Unsupported input type '{type(obj).__name__}'",
        error_code="INVALID_INPUT",
    )


def _sanitize_json_value(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and sets into strict finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise FormalVerifierValidationError(
                "Refusing to serialize non-finite float",
                error_code="NON_FINITE_NUMBER",
            )
        return fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_sanitize_json_value(v) for v in obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    sanitized = _sanitize_json_value(obj)
    return json.dumps(
        sanitized,
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=False,
        separators=(",", ":") if indent is None else None,
    )


def _sha256_canonical(obj: Any) -> str:
    canonical = _strict_dumps(obj, indent=None, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _finalize_result(payload: dict[str, Any]) -> dict[str, Any]:
    out = _sanitize_json_value(payload)
    # Guarantee strict finite JSON serialization before returning
    json.dumps(out, allow_nan=False)
    return out


def _fail(
    message: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ok": False,
        "error": _truncate_err(message),
        "error_code": error_code,
        "owner_sovereign": dict(OWNER_SOVEREIGN_POLICY),
    }
    if action is not None:
        res["action"] = action
    return _finalize_result(res)


def _validate_safe_path_within_lab(path_like: str | Path) -> Path:
    """Enforce zero writes/reads outside LAB_ROOT (zero Macintosh HD writes)."""
    raw = str(path_like)
    if not raw or "\x00" in raw:
        raise FormalVerifierValidationError(
            "Invalid or null-containing filesystem path",
            error_code="SECURITY_REJECTED",
        )
    p = Path(raw)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise FormalVerifierValidationError(
            f"Path '{resolved}' escapes lab root '{lab_resolved}' (zero Macintosh HD writes enforced)",
            error_code="PATH_TRAVERSAL_REJECTED",
        ) from exc
    return resolved


# ---------------------------------------------------------------------------
# SECTION 2: KRIPKE STRUCTURE, GRAPH ALGORITHMS & NUMPY ADJACENCY KERNEL
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KripkeStructure:
    """Exact explicit-state Kripke structure M = (S, S_0, R, L)."""

    states: tuple[str, ...]
    state_to_idx: Mapping[str, int]
    initial_indices: tuple[int, ...]
    succ: tuple[tuple[int, ...], ...]
    pred: tuple[tuple[int, ...], ...]
    labels: tuple[frozenset[str], ...]
    adj: np.ndarray  # shape (N, N), dtype=bool

    @property
    def num_states(self) -> int:
        return len(self.states)

    @property
    def num_transitions(self) -> int:
        return int(self.adj.sum())

    def reachable_mask(self) -> np.ndarray:
        """Exact BFS reachability boolean mask from S_0."""
        n = self.num_states
        vis = np.zeros(n, dtype=bool)
        q: deque[int] = deque()
        for s0 in self.initial_indices:
            if not vis[s0]:
                vis[s0] = True
                q.append(s0)
        while q:
            u = q.popleft()
            for v in self.succ[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        return vis

    def deadlock_indices(self, *, reachable_only: bool = False) -> list[int]:
        """Return indices of states with zero outgoing transitions."""
        has_succ = self.adj.any(axis=1)
        dead = ~has_succ
        if reachable_only:
            dead = dead & self.reachable_mask()
        return [int(i) for i in np.flatnonzero(dead)]

    def shortest_path_to_target(
        self,
        sources: Sequence[int],
        target_mask: np.ndarray,
        allowed_mask: np.ndarray | None = None,
    ) -> list[int] | None:
        """Multi-source BFS returning globally shortest state-index path to target_mask."""
        n = self.num_states
        parent: list[int] = [-1] * n
        visited = np.zeros(n, dtype=bool)
        q: deque[int] = deque()

        for s in sorted(set(sources)):
            if allowed_mask is not None and not bool(allowed_mask[s]):
                continue
            if bool(target_mask[s]):
                return [s]
            if not visited[s]:
                visited[s] = True
                q.append(s)

        while q:
            u = q.popleft()
            for v in self.succ[u]:
                if allowed_mask is not None and not bool(allowed_mask[v]):
                    continue
                if visited[v]:
                    continue
                visited[v] = True
                parent[v] = u
                if bool(target_mask[v]):
                    path = [v]
                    cur = u
                    while cur != -1:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return path
                q.append(v)
        return None

    def shortest_cycle_through(
        self,
        anchor: int,
        allowed_mask: np.ndarray | None = None,
    ) -> list[int] | None:
        """Return shortest non-empty directed cycle [anchor, ..., prev] staying in allowed_mask."""
        if allowed_mask is not None and not bool(allowed_mask[anchor]):
            return None
        n = self.num_states
        parent: list[int] = [-1] * n
        visited = np.zeros(n, dtype=bool)
        q: deque[int] = deque()

        for nxt in self.succ[anchor]:
            if allowed_mask is not None and not bool(allowed_mask[nxt]):
                continue
            if nxt == anchor:
                return [anchor]
            if not visited[nxt]:
                visited[nxt] = True
                parent[nxt] = anchor
                q.append(nxt)

        while q:
            u = q.popleft()
            for v in self.succ[u]:
                if allowed_mask is not None and not bool(allowed_mask[v]):
                    continue
                if v == anchor:
                    # Reconstruct [anchor, ..., u]
                    cycle = [u]
                    cur = parent[u]
                    while cur != -1 and cur != anchor:
                        cycle.append(cur)
                        cur = parent[cur]
                    cycle.append(anchor)
                    cycle.reverse()
                    return cycle
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    q.append(v)
        return None

    def tarjan_sccs(self, allowed_mask: np.ndarray | None = None) -> list[list[int]]:
        """Iterative Tarjan's strongly connected components algorithm (no recursion limit risk)."""
        n = self.num_states
        index_counter = 0
        indices = [-1] * n
        lowlink = [0] * n
        on_stack = [False] * n
        tarjan_stack: list[int] = []
        sccs: list[list[int]] = []

        for start in range(n):
            if allowed_mask is not None and not bool(allowed_mask[start]):
                continue
            if indices[start] != -1:
                continue

            call_stack: list[tuple[int, int]] = [(start, 0)]
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            tarjan_stack.append(start)
            on_stack[start] = True

            while call_stack:
                u, edge_pos = call_stack[-1]
                succs = self.succ[u]
                if edge_pos < len(succs):
                    call_stack[-1] = (u, edge_pos + 1)
                    v = succs[edge_pos]
                    if allowed_mask is not None and not bool(allowed_mask[v]):
                        continue
                    if indices[v] == -1:
                        indices[v] = lowlink[v] = index_counter
                        index_counter += 1
                        tarjan_stack.append(v)
                        on_stack[v] = True
                        call_stack.append((v, 0))
                    elif on_stack[v]:
                        if indices[v] < lowlink[u]:
                            lowlink[u] = indices[v]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent_u = call_stack[-1][0]
                        if lowlink[u] < lowlink[parent_u]:
                            lowlink[parent_u] = lowlink[u]
                    if lowlink[u] == indices[u]:
                        comp: list[int] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack[w] = False
                            comp.append(w)
                            if w == u:
                                break
                        comp.sort()
                        sccs.append(comp)
        return sccs

    def shortest_lasso_in_mask(
        self,
        sources: Sequence[int],
        allowed_mask: np.ndarray,
    ) -> tuple[list[int], list[int], bool] | None:
        """Find globally shortest lasso (prefix, cycle, is_deadlock_finite) starting in `sources`
        and staying strictly inside `allowed_mask`.

        If a deadlock state in `allowed_mask` is reachable from `sources` inside `allowed_mask`,
        it is considered as a finite maximal path `(path, [], True)` and compared by length
        against cyclic lassos `(prefix, cycle, False)`.
        """
        valid_sources = [s for s in sorted(set(sources)) if bool(allowed_mask[s])]
        if not valid_sources:
            return None

        n = self.num_states
        # 1. BFS distances and parents from valid_sources inside allowed_mask
        dist = [-1] * n
        parent = [-1] * n
        q: deque[int] = deque()
        for s in valid_sources:
            dist[s] = 0
            q.append(s)
        reachable_in_mask: list[int] = []
        while q:
            u = q.popleft()
            reachable_in_mask.append(u)
            for v in self.succ[u]:
                if bool(allowed_mask[v]) and dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)

        def _reconstruct(target: int) -> list[int]:
            p = [target]
            cur = parent[target]
            while cur != -1:
                p.append(cur)
                cur = parent[cur]
            p.reverse()
            return p

        # 2. Identify non-trivial SCCs inside allowed_mask
        sccs = self.tarjan_sccs(allowed_mask=allowed_mask)
        in_nontrivial_scc: set[int] = set()
        for comp in sccs:
            if len(comp) > 1:
                in_nontrivial_scc.update(comp)
            elif len(comp) == 1:
                u = comp[0]
                if bool(self.adj[u, u]):
                    in_nontrivial_scc.add(u)

        best_key: tuple[int, int, int, tuple[int, ...], tuple[int, ...]] | None = None
        best_result: tuple[list[int], list[int], bool] | None = None

        # 3. Check cyclic lassos anchored at every reachable node in a non-trivial SCC
        for w in reachable_in_mask:
            if w not in in_nontrivial_scc:
                continue
            cycle = self.shortest_cycle_through(w, allowed_mask=allowed_mask)
            if cycle is None:
                continue
            path_to_w = _reconstruct(w)
            prefix = path_to_w[:-1]  # ends just before w = cycle[0]
            total_len = len(prefix) + len(cycle)
            key = (total_len, len(cycle), len(prefix), tuple(prefix), tuple(cycle))
            if best_key is None or key < best_key:
                best_key = key
                best_result = (prefix, cycle, False)

        # 4. Also check finite deadlocked paths inside allowed_mask (maximal deadlocked paths)
        has_succ = self.adj.any(axis=1)
        for w in reachable_in_mask:
            if not bool(has_succ[w]):
                path_to_w = _reconstruct(w)
                total_len = len(path_to_w)
                key = (total_len, 0, total_len, tuple(path_to_w), ())
                if best_key is None or key < best_key:
                    best_key = key
                    best_result = (path_to_w, [], True)

        return best_result

    def verify_finite_path(self, path_names: Sequence[str], *, require_initial: bool = True) -> bool:
        """Independently verify that every state exists and every edge is in R."""
        if not path_names:
            return False
        idxs: list[int] = []
        for name in path_names:
            if name not in self.state_to_idx:
                return False
            idxs.append(self.state_to_idx[name])
        if require_initial and idxs[0] not in self.initial_indices:
            return False
        for a, b in zip(idxs, idxs[1:]):
            if not bool(self.adj[a, b]):
                return False
        return True

    def verify_lasso(
        self,
        prefix_names: Sequence[str],
        cycle_names: Sequence[str],
        *,
        require_initial: bool = True,
    ) -> bool:
        """Independently verify lasso u . v^omega edge validity in R."""
        if not cycle_names:
            return False
        p_idxs: list[int] = []
        for name in prefix_names:
            if name not in self.state_to_idx:
                return False
            p_idxs.append(self.state_to_idx[name])
        c_idxs: list[int] = []
        for name in cycle_names:
            if name not in self.state_to_idx:
                return False
            c_idxs.append(self.state_to_idx[name])
        first_idx = p_idxs[0] if p_idxs else c_idxs[0]
        if require_initial and first_idx not in self.initial_indices:
            return False
        for a, b in zip(p_idxs, p_idxs[1:]):
            if not bool(self.adj[a, b]):
                return False
        if p_idxs and not bool(self.adj[p_idxs[-1], c_idxs[0]]):
            return False
        m = len(c_idxs)
        for i in range(m):
            if not bool(self.adj[c_idxs[i], c_idxs[(i + 1) % m]]):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        """Serialize Kripke structure to strict JSON-compatible dict."""
        transitions: list[list[str]] = []
        for u_idx, nbrs in enumerate(self.succ):
            u_name = self.states[u_idx]
            for v_idx in nbrs:
                transitions.append([u_name, self.states[v_idx]])
        return {
            "states": list(self.states),
            "initial_states": [self.states[i] for i in self.initial_indices],
            "transitions": transitions,
            "labels": {self.states[i]: sorted(self.labels[i]) for i in range(self.num_states)},
        }


def build_kripke_structure(spec: Mapping[str, Any]) -> KripkeStructure:
    """Validate and construct an exact KripkeStructure from a JSON-like spec."""
    if not isinstance(spec, Mapping):
        raise FormalVerifierValidationError("Kripke structure specification must be an object")

    raw_states = spec.get("states")
    if not isinstance(raw_states, (list, tuple)) or not raw_states:
        raise FormalVerifierValidationError("Kripke structure requires non-empty 'states' list")
    if len(raw_states) > MAX_KRIPKE_STATES:
        raise FormalVerifierValidationError(
            f"State count {len(raw_states)} exceeds cap {MAX_KRIPKE_STATES}",
            error_code="DOS_LIMIT_EXCEEDED",
        )

    states_list: list[str] = []
    state_to_idx: dict[str, int] = {}
    for st in raw_states:
        if not isinstance(st, str) or not st.strip():
            raise FormalVerifierValidationError("Each state name must be a non-empty string")
        if st in state_to_idx:
            raise FormalVerifierValidationError(f"Duplicate state name '{st}'")
        state_to_idx[st] = len(states_list)
        states_list.append(st)

    n = len(states_list)
    raw_init = spec.get("initial_states", spec.get("initial"))
    if isinstance(raw_init, str):
        raw_init = [raw_init]
    if not isinstance(raw_init, (list, tuple)) or not raw_init:
        raise FormalVerifierValidationError("Kripke structure requires non-empty 'initial_states'")
    init_indices: list[int] = []
    for st in raw_init:
        if not isinstance(st, str) or st not in state_to_idx:
            raise FormalVerifierValidationError(f"Initial state '{st}' not found in 'states'")
        idx = state_to_idx[st]
        if idx not in init_indices:
            init_indices.append(idx)

    raw_trans = spec.get("transitions", [])
    adj = np.zeros((n, n), dtype=bool)
    edge_count = 0

    if isinstance(raw_trans, Mapping):
        for src, dsts in raw_trans.items():
            if src not in state_to_idx:
                raise FormalVerifierValidationError(f"Transition source '{src}' not in 'states'")
            if not isinstance(dsts, (list, tuple)):
                raise FormalVerifierValidationError(f"Transition targets for '{src}' must be a list")
            u = state_to_idx[src]
            for dst in dsts:
                if dst not in state_to_idx:
                    raise FormalVerifierValidationError(f"Transition target '{dst}' not in 'states'")
                v = state_to_idx[dst]
                if not adj[u, v]:
                    adj[u, v] = True
                    edge_count += 1
                    if edge_count > MAX_KRIPKE_TRANSITIONS:
                        raise FormalVerifierValidationError(
                            f"Transition count exceeds cap {MAX_KRIPKE_TRANSITIONS}",
                            error_code="DOS_LIMIT_EXCEEDED",
                        )
    elif isinstance(raw_trans, (list, tuple)):
        for edge in raw_trans:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise FormalVerifierValidationError("Each transition must be a [source, target] pair")
            src, dst = edge
            if src not in state_to_idx or dst not in state_to_idx:
                raise FormalVerifierValidationError(f"Transition ({src!r}, {dst!r}) references unknown state")
            u = state_to_idx[src]
            v = state_to_idx[dst]
            if not adj[u, v]:
                adj[u, v] = True
                edge_count += 1
                if edge_count > MAX_KRIPKE_TRANSITIONS:
                    raise FormalVerifierValidationError(
                        f"Transition count exceeds cap {MAX_KRIPKE_TRANSITIONS}",
                        error_code="DOS_LIMIT_EXCEEDED",
                    )
    else:
        raise FormalVerifierValidationError("'transitions' must be a list of [u, v] pairs or adjacency dict")

    succ = tuple(tuple(int(v) for v in np.flatnonzero(adj[u])) for u in range(n))
    pred = tuple(tuple(int(u) for u in np.flatnonzero(adj[:, v])) for v in range(n))

    raw_labels = spec.get("labels", {})
    if not isinstance(raw_labels, Mapping):
        raise FormalVerifierValidationError("'labels' must be a mapping from state name to proposition list")
    labels_list: list[frozenset[str]] = [frozenset() for _ in range(n)]
    for st, props in raw_labels.items():
        if st not in state_to_idx:
            raise FormalVerifierValidationError(f"Label key '{st}' not in 'states'")
        if not isinstance(props, (list, tuple, set, frozenset)):
            raise FormalVerifierValidationError(f"Labels for state '{st}' must be a list of proposition strings")
        pset: set[str] = set()
        for prop in props:
            if not isinstance(prop, str) or not prop.strip():
                raise FormalVerifierValidationError("Atomic proposition names must be non-empty strings")
            pset.add(prop.strip())
        labels_list[state_to_idx[st]] = frozenset(pset)

    return KripkeStructure(
        states=tuple(states_list),
        state_to_idx=state_to_idx,
        initial_indices=tuple(init_indices),
        succ=succ,
        pred=pred,
        labels=tuple(labels_list),
        adj=adj,
    )


# ---------------------------------------------------------------------------
# SECTION 3: EXACT CTL AST, PARSER, KNASTER-TARSKI MODEL CHECKER & WITNESSES
# ---------------------------------------------------------------------------


class CTLFormula(ABC):
    """Base class for exact CTL AST nodes."""

    @abstractmethod
    def pretty(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class CTLBool(CTLFormula):
    value: bool

    def pretty(self) -> str:
        return "true" if self.value else "false"


@dataclass(frozen=True)
class CTLAtom(CTLFormula):
    name: str

    def pretty(self) -> str:
        return self.name


@dataclass(frozen=True)
class CTLNot(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"!({self.sub.pretty()})" if not isinstance(self.sub, (CTLAtom, CTLBool)) else f"!{self.sub.pretty()}"


@dataclass(frozen=True)
class CTLAnd(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} & {self.right.pretty()})"


@dataclass(frozen=True)
class CTLOr(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} | {self.right.pretty()})"


@dataclass(frozen=True)
class CTLImplies(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} -> {self.right.pretty()})"


@dataclass(frozen=True)
class CTLIff(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} <-> {self.right.pretty()})"


@dataclass(frozen=True)
class CTLEX(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"EX ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLAX(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"AX ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLEF(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"EF ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLAF(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"AF ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLEG(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"EG ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLAG(CTLFormula):
    sub: CTLFormula

    def pretty(self) -> str:
        return f"AG ({self.sub.pretty()})"


@dataclass(frozen=True)
class CTLEU(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"E[{self.left.pretty()} U {self.right.pretty()}]"


@dataclass(frozen=True)
class CTLAU(CTLFormula):
    left: CTLFormula
    right: CTLFormula

    def pretty(self) -> str:
        return f"A[{self.left.pretty()} U {self.right.pretty()}]"


_LOGIC_LEX_RE = re.compile(
    r"\s*(?:"
    r"(<->|<=>|↔)"
    r"|(->|=>|→)"
    r"|(&&|/\\|&|∧)"
    r"|(\|\||\\\/|\||∨)"
    r"|(!|~|¬)"
    r"|(\[|\]|\(|\)|,)"
    r"|(⊤|⊥)"
    r"|([A-Za-z_][A-Za-z0-9_']*)"
    r")"
)


def _lex_logic_formula(text: str) -> list[tuple[str, str]]:
    if not isinstance(text, str) or not text.strip():
        raise FormalVerifierValidationError("Formula string must be non-empty")
    if len(text) > MAX_FORMULA_LEN:
        raise FormalVerifierValidationError(
            f"Formula exceeds maximum length {MAX_FORMULA_LEN}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if "\x00" in text:
        raise FormalVerifierValidationError("Null byte rejected in formula", error_code="SECURITY_REJECTED")

    items: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _LOGIC_LEX_RE.match(text, pos)
        if not m:
            snippet = text[pos : pos + 20]
            raise FormalVerifierValidationError(f"Unexpected character in formula near {snippet!r}")
        if m.end() == pos:
            raise FormalVerifierValidationError(f"Lexer stalled at position {pos}")
        pos = m.end()
        if m.group(1):
            items.append(("IFF", m.group(1)))
        elif m.group(2):
            items.append(("IMP", m.group(2)))
        elif m.group(3):
            items.append(("AND", m.group(3)))
        elif m.group(4):
            items.append(("OR", m.group(4)))
        elif m.group(5):
            items.append(("NOT", m.group(5)))
        elif m.group(6):
            items.append((m.group(6), m.group(6)))
        elif m.group(7):
            items.append(("BOOL", "true" if m.group(7) == "⊤" else "false"))
        elif m.group(8):
            items.append(("IDENT", m.group(8)))
        if len(items) > MAX_LEXEMES:
            raise FormalVerifierValidationError(
                f"Formula lexeme count exceeds cap {MAX_LEXEMES}",
                error_code="DOS_LIMIT_EXCEEDED",
            )
    if not items:
        raise FormalVerifierValidationError("Formula contains no symbols")
    return items


class _CTLParser:
    """Recursive-descent parser for full CTL."""

    _UNARY_OPS = {"EX": CTLEX, "AX": CTLAX, "EF": CTLEF, "AF": CTLAF, "EG": CTLEG, "AG": CTLAG}

    def __init__(self, lexemes: list[tuple[str, str]]) -> None:
        self.lexemes = lexemes
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.lexemes[self.pos] if self.pos < len(self.lexemes) else None

    def _consume(self, expected_kind: str | None = None, expected_val: str | None = None) -> tuple[str, str]:
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of CTL formula")
        if expected_kind is not None and cur[0] != expected_kind:
            raise FormalVerifierValidationError(f"Expected {expected_kind}, got {cur[1]!r}")
        if expected_val is not None and cur[1] != expected_val:
            raise FormalVerifierValidationError(f"Expected {expected_val!r}, got {cur[1]!r}")
        self.pos += 1
        return cur

    def parse(self) -> CTLFormula:
        node = self._parse_iff(0)
        if self.pos != len(self.lexemes):
            raise FormalVerifierValidationError(f"Unexpected trailing symbol {self.lexemes[self.pos][1]!r} in CTL formula")
        return node

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise FormalVerifierValidationError(
                f"CTL formula AST depth exceeds cap {MAX_AST_DEPTH}",
                error_code="DOS_LIMIT_EXCEEDED",
            )

    def _parse_iff(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        left = self._parse_implies(depth + 1)
        while self._peek() is not None and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            right = self._parse_implies(depth + 1)
            left = CTLIff(left, right)
        return left

    def _parse_implies(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        left = self._parse_or(depth + 1)
        if self._peek() is not None and self._peek()[0] == "IMP":  # type: ignore[index]
            self._consume("IMP")
            right = self._parse_implies(depth + 1)  # right-associative
            return CTLImplies(left, right)
        return left

    def _parse_or(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        left = self._parse_and(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "OR" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "or")  # type: ignore[index]
        ):
            self._consume()
            right = self._parse_and(depth + 1)
            left = CTLOr(left, right)
        return left

    def _parse_and(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        left = self._parse_unary(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "AND" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "and")  # type: ignore[index]
        ):
            self._consume()
            right = self._parse_unary(depth + 1)
            left = CTLAnd(left, right)
        return left

    def _parse_unary(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of CTL formula while parsing expression")
        kind, val = cur
        if kind == "NOT" or (kind == "IDENT" and val.lower() == "not"):
            self._consume()
            return CTLNot(self._parse_unary(depth + 1))
        if kind == "IDENT" and val in self._UNARY_OPS:
            self._consume()
            return self._UNARY_OPS[val](self._parse_unary(depth + 1))
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> CTLFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of CTL formula")
        kind, val = cur
        if kind == "(":
            self._consume("(")
            inner = self._parse_iff(depth + 1)
            self._consume(")")
            return inner
        if kind == "BOOL":
            self._consume("BOOL")
            return CTLBool(val == "true")
        if kind == "IDENT":
            if val in ("true", "True", "TRUE"):
                self._consume()
                return CTLBool(True)
            if val in ("false", "False", "FALSE"):
                self._consume()
                return CTLBool(False)
            if val in ("EU", "AU"):
                self._consume()
                self._consume("(")
                left = self._parse_iff(depth + 1)
                self._consume(",")
                right = self._parse_iff(depth + 1)
                self._consume(")")
                return CTLEU(left, right) if val == "EU" else CTLAU(left, right)
            if val in ("E", "A"):
                nxt = self.lexemes[self.pos + 1] if self.pos + 1 < len(self.lexemes) else None
                if nxt is not None and nxt[0] in ("[", "("):
                    self._consume()
                    open_b = self._consume()[0]
                    close_b = "]" if open_b == "[" else ")"
                    left = self._parse_iff(depth + 1)
                    self._consume("IDENT", "U")
                    right = self._parse_iff(depth + 1)
                    self._consume(close_b)
                    return CTLEU(left, right) if val == "E" else CTLAU(left, right)
            if val in ("U", "and", "or", "not"):
                raise FormalVerifierValidationError(f"Unexpected operator keyword {val!r} in CTL formula")
            self._consume()
            return CTLAtom(val)
        raise FormalVerifierValidationError(f"Unexpected symbol {val!r} in CTL formula")


def parse_ctl_formula(formula: str | Mapping[str, Any] | CTLFormula, *, _depth: int = 0) -> CTLFormula:
    """Parse CTL formula from string, structured dict AST, or existing CTLFormula."""
    if _depth > MAX_AST_DEPTH:
        raise FormalVerifierValidationError(
            f"CTL AST nesting depth exceeds cap {MAX_AST_DEPTH}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if isinstance(formula, CTLFormula):
        return formula
    if isinstance(formula, str):
        return _CTLParser(_lex_logic_formula(formula)).parse()
    if isinstance(formula, Mapping):
        op = str(formula.get("op", "")).strip()
        if op in ("Bool", "Const"):
            return CTLBool(bool(formula.get("value")))
        if op == "Atom":
            name = formula.get("name")
            if not isinstance(name, str) or not name.strip():
                raise FormalVerifierValidationError("CTL Atom requires non-empty string 'name'")
            return CTLAtom(name.strip())
        unary_map: dict[str, Callable[[CTLFormula], CTLFormula]] = {
            "Not": CTLNot,
            "EX": CTLEX,
            "AX": CTLAX,
            "EF": CTLEF,
            "AF": CTLAF,
            "EG": CTLEG,
            "AG": CTLAG,
        }
        if op in unary_map:
            sub = formula.get("sub", formula.get("arg", formula.get("operand")))
            return unary_map[op](parse_ctl_formula(sub, _depth=_depth + 1))
        binary_map: dict[str, Callable[[CTLFormula, CTLFormula], CTLFormula]] = {
            "And": CTLAnd,
            "Or": CTLOr,
            "Implies": CTLImplies,
            "Iff": CTLIff,
            "EU": CTLEU,
            "AU": CTLAU,
        }
        if op in binary_map:
            return binary_map[op](
                parse_ctl_formula(formula.get("left"), _depth=_depth + 1),
                parse_ctl_formula(formula.get("right"), _depth=_depth + 1),
            )
        raise FormalVerifierValidationError(f"Unknown CTL AST op {op!r}")
    raise FormalVerifierValidationError(f"CTL formula must be str, dict, or CTLFormula, got {type(formula).__name__}")


def _evaluate_ctl_tarski(
    kripke: KripkeStructure,
    formula: CTLFormula,
    memo: dict[CTLFormula, np.ndarray],
    fp_stats: dict[str, int],
) -> np.ndarray:
    """Exact Knaster-Tarski least/greatest fixed-point CTL evaluation over M."""
    if formula in memo:
        return memo[formula]

    n = kripke.num_states
    adj = kripke.adj
    has_succ = adj.any(axis=1)

    def pre_exists(mask: np.ndarray) -> np.ndarray:
        if not bool(mask.any()):
            return np.zeros(n, dtype=bool)
        return adj[:, mask].any(axis=1)

    def pre_forall_vac(mask: np.ndarray) -> np.ndarray:
        return ~pre_exists(~mask)

    def pre_forall_nonempty(mask: np.ndarray) -> np.ndarray:
        return has_succ & (~pre_exists(~mask))

    if isinstance(formula, CTLBool):
        res = np.full(n, formula.value, dtype=bool)
    elif isinstance(formula, CTLAtom):
        res = np.array([formula.name in kripke.labels[i] for i in range(n)], dtype=bool)
    elif isinstance(formula, CTLNot):
        res = ~_evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
    elif isinstance(formula, CTLAnd):
        res = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats) & _evaluate_ctl_tarski(
            kripke, formula.right, memo, fp_stats
        )
    elif isinstance(formula, CTLOr):
        res = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats) | _evaluate_ctl_tarski(
            kripke, formula.right, memo, fp_stats
        )
    elif isinstance(formula, CTLImplies):
        res = (~_evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)) | _evaluate_ctl_tarski(
            kripke, formula.right, memo, fp_stats
        )
    elif isinstance(formula, CTLIff):
        res = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats) == _evaluate_ctl_tarski(
            kripke, formula.right, memo, fp_stats
        )
    elif isinstance(formula, CTLEX):
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        res = pre_exists(sub)
    elif isinstance(formula, CTLAX):
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        res = pre_forall_vac(sub)
    elif isinstance(formula, CTLEF):
        # Least fixed point: mu Z. ([[sub]] | Pre_exists(Z))
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        z = np.zeros(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = sub | pre_exists(z)
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["lfp_iterations"] = fp_stats.get("lfp_iterations", 0) + iters
        res = z
    elif isinstance(formula, CTLAG):
        # Greatest fixed point: nu Z. ([[sub]] & Pre_forall_vac(Z))  == ~EF(~sub)
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        z = np.ones(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = sub & pre_forall_vac(z)
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["gfp_iterations"] = fp_stats.get("gfp_iterations", 0) + iters
        res = z
    elif isinstance(formula, CTLAF):
        # Least fixed point: mu Z. ([[sub]] | Pre_forall_nonempty(Z))
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        z = np.zeros(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = sub | pre_forall_nonempty(z)
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["lfp_iterations"] = fp_stats.get("lfp_iterations", 0) + iters
        res = z
    elif isinstance(formula, CTLEG):
        # Greatest fixed point over maximal paths: nu Z. ([[sub]] & (Pre_exists(Z) | Deadlock))
        # Exact dual of AF even when deadlock states exist!
        sub = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        deadlock = ~has_succ
        z = np.ones(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = sub & (pre_exists(z) | deadlock)
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["gfp_iterations"] = fp_stats.get("gfp_iterations", 0) + iters
        res = z
    elif isinstance(formula, CTLEU):
        # Least fixed point: mu Z. ([[right]] | ([[left]] & Pre_exists(Z)))
        left = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)
        right = _evaluate_ctl_tarski(kripke, formula.right, memo, fp_stats)
        z = np.zeros(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = right | (left & pre_exists(z))
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["lfp_iterations"] = fp_stats.get("lfp_iterations", 0) + iters
        res = z
    elif isinstance(formula, CTLAU):
        # Least fixed point: mu Z. ([[right]] | ([[left]] & Pre_forall_nonempty(Z)))
        left = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)
        right = _evaluate_ctl_tarski(kripke, formula.right, memo, fp_stats)
        z = np.zeros(n, dtype=bool)
        iters = 0
        while True:
            iters += 1
            z_next = right | (left & pre_forall_nonempty(z))
            if np.array_equal(z_next, z):
                break
            z = z_next
        fp_stats["lfp_iterations"] = fp_stats.get("lfp_iterations", 0) + iters
        res = z
    else:
        raise FormalVerifierValidationError(f"Unsupported CTL formula node: {type(formula).__name__}")

    memo[formula] = res
    return res


def _extract_ctl_counterexample(
    kripke: KripkeStructure,
    formula: CTLFormula,
    failing_sources: Sequence[int],
    memo: dict[CTLFormula, np.ndarray],
    fp_stats: dict[str, int],
    *,
    depth: int = 0,
) -> dict[str, Any]:
    """Extract globally minimal-length counterexample (finite path or lasso) for a failing CTL formula."""
    sources = sorted(set(failing_sources))
    if not sources or depth > 8:
        return {"kind": "state", "path": [kripke.states[sources[0]]] if sources else [], "verified": bool(sources)}

    def _names(idxs: Sequence[int]) -> list[str]:
        return [kripke.states[i] for i in idxs]

    # Case 1: AG psi violated -> shortest finite path to ~psi (plus nested lasso if psi is p -> AF q or AF q!)
    if isinstance(formula, CTLAG):
        sub_sat = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        bad_mask = ~sub_sat
        path_idxs = kripke.shortest_path_to_target(sources, bad_mask)
        if path_idxs is None:
            return {"kind": "state", "path": _names([sources[0]]), "verified": True}
        violating_state = path_idxs[-1]
        # Check if sub-formula failure itself yields an infinite lasso (e.g. AG(try -> AF crit), AG(AF p), AG(A[p U q]))
        nested_sub: CTLFormula | None = None
        if isinstance(formula.sub, (CTLAF, CTLAU, CTLAX)):
            nested_sub = formula.sub
        elif isinstance(formula.sub, CTLImplies):
            lhs_sat = _evaluate_ctl_tarski(kripke, formula.sub.left, memo, fp_stats)
            rhs_sat = _evaluate_ctl_tarski(kripke, formula.sub.right, memo, fp_stats)
            if bool(lhs_sat[violating_state]) and not bool(rhs_sat[violating_state]):
                if isinstance(formula.sub.right, (CTLAF, CTLAU, CTLAX, CTLAG)):
                    nested_sub = formula.sub.right

        if nested_sub is not None:
            sub_ce = _extract_ctl_counterexample(
                kripke, nested_sub, [violating_state], memo, fp_stats, depth=depth + 1
            )
            if sub_ce.get("kind") == "lasso" and sub_ce.get("cycle"):
                sub_prefix = sub_ce.get("prefix", [])
                sub_cycle = sub_ce["cycle"]
                # Splice path_idxs[:-1] before sub_prefix (or before sub_cycle if sub_prefix empty)
                combined_prefix = _names(path_idxs[:-1]) + list(sub_prefix)
                verified = kripke.verify_lasso(combined_prefix, sub_cycle, require_initial=False)
                return {
                    "kind": "lasso",
                    "prefix": combined_prefix,
                    "cycle": list(sub_cycle),
                    "trigger_state": kripke.states[violating_state],
                    "trigger_index": len(path_idxs) - 1,
                    "length": len(combined_prefix) + len(sub_cycle),
                    "verified": verified,
                    "reason": f"AG violation triggered at '{kripke.states[violating_state]}' followed by infinite liveness counterexample lasso",
                }
            if sub_ce.get("kind") == "finite_path" and sub_ce.get("path"):
                combined = _names(path_idxs[:-1]) + list(sub_ce["path"])
                return {
                    "kind": "finite_path",
                    "path": combined,
                    "trigger_state": kripke.states[violating_state],
                    "length": len(combined),
                    "verified": kripke.verify_finite_path(combined, require_initial=False),
                    "reason": f"AG violation at '{kripke.states[violating_state]}'",
                }

        p_names = _names(path_idxs)
        return {
            "kind": "finite_path",
            "path": p_names,
            "violating_state": kripke.states[violating_state],
            "length": len(p_names),
            "verified": kripke.verify_finite_path(p_names, require_initial=False)
            and not bool(sub_sat[violating_state]),
            "reason": f"Shortest path to state '{kripke.states[violating_state]}' violating ({formula.sub.pretty()})",
        }

    # Case 2: AF psi violated -> ~AF psi == EG(~psi) -> shortest lasso staying inside [[EG(~psi)]]
    if isinstance(formula, CTLAF):
        sub_sat = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        eg_not_sub = _evaluate_ctl_tarski(kripke, CTLEG(CTLNot(formula.sub)), memo, fp_stats)
        lasso = kripke.shortest_lasso_in_mask(sources, eg_not_sub)
        if lasso is not None:
            p_idxs, c_idxs, is_dead = lasso
            if is_dead:
                p_names = _names(p_idxs)
                all_avoid = all(not bool(sub_sat[i]) for i in p_idxs)
                return {
                    "kind": "finite_deadlock_path",
                    "path": p_names,
                    "deadlock_state": p_names[-1],
                    "length": len(p_names),
                    "verified": kripke.verify_finite_path(p_names, require_initial=False) and all_avoid,
                    "reason": f"AF liveness failure via finite deadlocked path ending at '{p_names[-1]}' avoiding ({formula.sub.pretty()})",
                }
            p_names = _names(p_idxs)
            c_names = _names(c_idxs)
            all_avoid = all(not bool(sub_sat[i]) for i in p_idxs) and all(not bool(sub_sat[i]) for i in c_idxs)
            return {
                "kind": "lasso",
                "prefix": p_names,
                "cycle": c_names,
                "length": len(p_names) + len(c_names),
                "verified": kripke.verify_lasso(p_names, c_names, require_initial=False) and all_avoid,
                "reason": f"Minimal lasso counterexample staying forever outside ({formula.sub.pretty()})",
            }

    # Case 3: AX psi violated -> EX(~psi) -> 2-state counterexample [s, t]
    if isinstance(formula, CTLAX):
        sub_sat = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        for s in sources:
            for t in kripke.succ[s]:
                if not bool(sub_sat[t]):
                    p_names = _names([s, t])
                    return {
                        "kind": "finite_path",
                        "path": p_names,
                        "violating_state": kripke.states[t],
                        "length": 2,
                        "verified": kripke.verify_finite_path(p_names, require_initial=False) and not bool(sub_sat[t]),
                        "reason": f"Successor '{kripke.states[t]}' of '{kripke.states[s]}' violates ({formula.sub.pretty()})",
                    }

    # Case 4: AU(p, q) violated -> either finite path in ~q to (~p & ~q), OR lasso in EG(~q)
    if isinstance(formula, CTLAU):
        p_sat = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)
        q_sat = _evaluate_ctl_tarski(kripke, formula.right, memo, fp_stats)
        not_q = ~q_sat
        both_false = (~p_sat) & not_q
        fin_path = kripke.shortest_path_to_target(sources, both_false, allowed_mask=not_q)
        eg_not_q = _evaluate_ctl_tarski(kripke, CTLEG(CTLNot(formula.right)), memo, fp_stats)
        lasso = kripke.shortest_lasso_in_mask(sources, eg_not_q)

        fin_len = len(fin_path) if fin_path is not None else 10**9
        lasso_len = (len(lasso[0]) + len(lasso[1])) if lasso is not None else 10**9

        if fin_path is not None and fin_len <= lasso_len:
            p_names = _names(fin_path)
            return {
                "kind": "finite_path",
                "path": p_names,
                "violating_state": p_names[-1],
                "length": len(p_names),
                "verified": kripke.verify_finite_path(p_names, require_initial=False)
                and all(not bool(q_sat[i]) for i in fin_path)
                and not bool(p_sat[fin_path[-1]]),
                "reason": f"Path reaches '{p_names[-1]}' where both LHS and RHS of AU fail before RHS holds",
            }
        if lasso is not None:
            p_idxs, c_idxs, is_dead = lasso
            if is_dead:
                p_names = _names(p_idxs)
                return {
                    "kind": "finite_deadlock_path",
                    "path": p_names,
                    "deadlock_state": p_names[-1],
                    "length": len(p_names),
                    "verified": kripke.verify_finite_path(p_names, require_initial=False)
                    and all(not bool(q_sat[i]) for i in p_idxs),
                    "reason": "AU fails along finite deadlocked path where RHS never holds",
                }
            p_names = _names(p_idxs)
            c_names = _names(c_idxs)
            return {
                "kind": "lasso",
                "prefix": p_names,
                "cycle": c_names,
                "length": len(p_names) + len(c_names),
                "verified": kripke.verify_lasso(p_names, c_names, require_initial=False)
                and all(not bool(q_sat[i]) for i in p_idxs)
                and all(not bool(q_sat[i]) for i in c_idxs),
                "reason": "AU fails along infinite lasso where RHS never holds",
            }

    # Case 5: Not(inner) violated -> inner holds -> witness for inner
    if isinstance(formula, CTLNot):
        wit = _extract_ctl_witness(kripke, formula.sub, sources, memo, fp_stats)
        if wit is not None:
            wit["reason"] = f"Negated formula fails because ({formula.sub.pretty()}) holds: {wit.get('reason', '')}"
            return wit

    # Case 6: Implies(lhs, rhs) violated -> lhs holds and rhs fails
    if isinstance(formula, CTLImplies):
        return _extract_ctl_counterexample(kripke, formula.right, sources, memo, fp_stats, depth=depth + 1)

    # Case 7: And(lhs, rhs) violated -> pick failing conjunct
    if isinstance(formula, CTLAnd):
        l_sat = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)
        l_fail = [s for s in sources if not bool(l_sat[s])]
        if l_fail:
            return _extract_ctl_counterexample(kripke, formula.left, l_fail, memo, fp_stats, depth=depth + 1)
        return _extract_ctl_counterexample(kripke, formula.right, sources, memo, fp_stats, depth=depth + 1)

    # Fallback: failing initial state witness
    s0 = sources[0]
    return {
        "kind": "state",
        "path": [kripke.states[s0]],
        "violating_state": kripke.states[s0],
        "length": 1,
        "verified": True,
        "reason": f"State '{kripke.states[s0]}' violates ({formula.pretty()})",
    }


def _extract_ctl_witness(
    kripke: KripkeStructure,
    formula: CTLFormula,
    satisfying_sources: Sequence[int],
    memo: dict[CTLFormula, np.ndarray],
    fp_stats: dict[str, int],
) -> dict[str, Any] | None:
    """Extract globally minimal-length witness path/lasso for existential CTL formulas (EF, EU, EG, EX)."""
    sources = sorted(set(satisfying_sources))
    if not sources:
        return None

    def _names(idxs: Sequence[int]) -> list[str]:
        return [kripke.states[i] for i in idxs]

    if isinstance(formula, CTLEF):
        sub_sat = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        path_idxs = kripke.shortest_path_to_target(sources, sub_sat)
        if path_idxs is not None:
            p_names = _names(path_idxs)
            return {
                "kind": "finite_path",
                "path": p_names,
                "target_state": p_names[-1],
                "length": len(p_names),
                "verified": kripke.verify_finite_path(p_names, require_initial=False) and bool(sub_sat[path_idxs[-1]]),
                "reason": f"Shortest EF witness reaching '{p_names[-1]}'",
            }
    elif isinstance(formula, CTLEU):
        p_sat = _evaluate_ctl_tarski(kripke, formula.left, memo, fp_stats)
        q_sat = _evaluate_ctl_tarski(kripke, formula.right, memo, fp_stats)
        allowed = p_sat | q_sat
        path_idxs = kripke.shortest_path_to_target(sources, q_sat, allowed_mask=allowed)
        if path_idxs is not None:
            p_names = _names(path_idxs)
            return {
                "kind": "finite_path",
                "path": p_names,
                "target_state": p_names[-1],
                "length": len(p_names),
                "verified": kripke.verify_finite_path(p_names, require_initial=False)
                and bool(q_sat[path_idxs[-1]])
                and all(bool(p_sat[i]) for i in path_idxs[:-1]),
                "reason": f"Shortest EU witness reaching '{p_names[-1]}'",
            }
    elif isinstance(formula, CTLEG):
        eg_sat = _evaluate_ctl_tarski(kripke, formula, memo, fp_stats)
        lasso = kripke.shortest_lasso_in_mask(sources, eg_sat)
        if lasso is not None:
            p_idxs, c_idxs, is_dead = lasso
            if is_dead:
                p_names = _names(p_idxs)
                return {
                    "kind": "finite_deadlock_path",
                    "path": p_names,
                    "length": len(p_names),
                    "verified": kripke.verify_finite_path(p_names, require_initial=False),
                    "reason": "EG witness along maximal deadlocked path",
                }
            p_names = _names(p_idxs)
            c_names = _names(c_idxs)
            return {
                "kind": "lasso",
                "prefix": p_names,
                "cycle": c_names,
                "length": len(p_names) + len(c_names),
                "verified": kripke.verify_lasso(p_names, c_names, require_initial=False),
                "reason": "Shortest EG lasso witness",
            }
    elif isinstance(formula, CTLEX):
        sub_sat = _evaluate_ctl_tarski(kripke, formula.sub, memo, fp_stats)
        for s in sources:
            for t in kripke.succ[s]:
                if bool(sub_sat[t]):
                    p_names = _names([s, t])
                    return {
                        "kind": "finite_path",
                        "path": p_names,
                        "length": 2,
                        "verified": kripke.verify_finite_path(p_names, require_initial=False) and bool(sub_sat[t]),
                        "reason": f"EX witness transition '{p_names[0]}' -> '{p_names[1]}'",
                    }
    return None


def check_ctl_kripke(
    kripke_spec: Mapping[str, Any] | KripkeStructure,
    formula: str | Mapping[str, Any] | CTLFormula,
    *,
    include_witness: bool = True,
) -> dict[str, Any]:
    """Run exact Knaster-Tarski CTL model checking on Kripke structure M with minimal counterexamples."""
    t0 = time.perf_counter()
    kripke = kripke_spec if isinstance(kripke_spec, KripkeStructure) else build_kripke_structure(kripke_spec)
    ast_node = parse_ctl_formula(formula)

    memo: dict[CTLFormula, np.ndarray] = {}
    fp_stats: dict[str, int] = {"lfp_iterations": 0, "gfp_iterations": 0}
    sat_mask = _evaluate_ctl_tarski(kripke, ast_node, memo, fp_stats)

    init_failing = [s for s in kripke.initial_indices if not bool(sat_mask[s])]
    holds = len(init_failing) == 0

    reach_mask = kripke.reachable_mask()
    all_deadlocks = kripke.deadlock_indices(reachable_only=False)
    reach_deadlocks = kripke.deadlock_indices(reachable_only=True)
    deadlock_witness: list[str] | None = None
    if reach_deadlocks:
        dead_mask = np.zeros(kripke.num_states, dtype=bool)
        dead_mask[reach_deadlocks] = True
        d_path = kripke.shortest_path_to_target(kripke.initial_indices, dead_mask)
        if d_path is not None:
            deadlock_witness = [kripke.states[i] for i in d_path]

    counterexample: dict[str, Any] | None = None
    witness: dict[str, Any] | None = None
    if not holds:
        counterexample = _extract_ctl_counterexample(kripke, ast_node, init_failing, memo, fp_stats)
        # Re-confirm initial state membership for top-level counterexample
        if counterexample.get("kind") == "lasso":
            counterexample["verified"] = bool(
                counterexample.get("verified")
                and kripke.verify_lasso(
                    counterexample.get("prefix", []),
                    counterexample.get("cycle", []),
                    require_initial=True,
                )
            )
        elif counterexample.get("kind") in ("finite_path", "finite_deadlock_path"):
            counterexample["verified"] = bool(
                counterexample.get("verified")
                and kripke.verify_finite_path(counterexample.get("path", []), require_initial=True)
            )
    elif include_witness:
        witness = _extract_ctl_witness(kripke, ast_node, kripke.initial_indices, memo, fp_stats)

    sat_states = [kripke.states[i] for i in np.flatnonzero(sat_mask)]
    unsat_states = [kripke.states[i] for i in np.flatnonzero(~sat_mask)]

    return _finalize_result({
        "ok": True,
        "engine": "ctl_tarski_fixed_point",
        "formula": ast_node.pretty(),
        "holds": holds,
        "num_states": kripke.num_states,
        "num_reachable_states": int(reach_mask.sum()),
        "num_transitions": kripke.num_transitions,
        "initial_states": [kripke.states[i] for i in kripke.initial_indices],
        "failing_initial_states": [kripke.states[i] for i in init_failing],
        "satisfying_states_count": len(sat_states),
        "satisfying_states": sat_states if len(sat_states) <= 64 else sat_states[:64],
        "unsatisfying_states_count": len(unsat_states),
        "deadlock_free": len(reach_deadlocks) == 0,
        "reachable_deadlock_states": [kripke.states[i] for i in reach_deadlocks],
        "all_deadlock_states_count": len(all_deadlocks),
        "deadlock_witness_path": deadlock_witness,
        "fixed_point_stats": fp_stats,
        "counterexample": counterexample,
        "witness": witness,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


def build_peterson_mutex_kripke(
    *,
    fair_scheduler: bool = True,
    max_streak: int = 2,
) -> KripkeStructure:
    """Programmatically construct the exact explicit-state Kripke structure for
    Peterson's 2-process mutual exclusion algorithm.

    Process locations:
      0 = idle       (non-critical section: stay idle OR request entry -> set_flag)
      1 = set_flag   (try: sets flag[i]=True -> set_turn)
      2 = set_turn   (try: sets turn=1-i     -> wait)
      3 = wait       (try+wait: guard !flag[1-i] or turn==i -> crit)
      4 = crit       (critical section: sets flag[i]=False -> idle)

    When `fair_scheduler=True`, adds an explicit bounded-streak weak-fairness
    scheduler state `(last_proc, streak)` so no progress-enabled process can
    be starved indefinitely while preserving full concurrent interleaving.
    When `fair_scheduler=False`, models pure unfair asynchronous interleaving.
    """
    # State tuple: (pc0, pc1, flag0, flag1, turn, last_proc, streak)
    init_state = (0, 0, False, False, 0, 0, 0)
    visited: dict[tuple[int, int, bool, bool, int, int, int], int] = {init_state: 0}
    state_order: list[tuple[int, int, bool, bool, int, int, int]] = [init_state]
    edges: list[tuple[int, int]] = []

    def _is_progress_enabled(pc_i: int, flag_j: bool, turn: int, proc_i: int) -> bool:
        if pc_i in (1, 2, 4):
            return True
        if pc_i == 3:
            return (not flag_j) or (turn == proc_i)
        return False

    def _step_proc(
        st: tuple[int, int, bool, bool, int, int, int], proc: int
    ) -> list[tuple[int, int, bool, bool, int, int, int]]:
        pc0, pc1, f0, f1, turn, last_p, streak = st
        pcs = [pc0, pc1]
        flags = [f0, f1]
        other = 1 - proc

        other_prog = _is_progress_enabled(pcs[other], flags[proc], turn, other)
        if fair_scheduler:
            if last_p == proc and streak >= max_streak and other_prog:
                return []
            if other_prog:
                next_streak = (streak + 1) if last_p == proc else 1
            else:
                next_streak = 0
            next_last = proc
        else:
            next_last = 0
            next_streak = 0

        out: list[tuple[int, int, bool, bool, int, int, int]] = []
        pc = pcs[proc]
        if pc == 0:
            # Non-critical section: stay idle OR request entry into critical section
            out.append((pcs[0], pcs[1], flags[0], flags[1], turn, next_last, next_streak))
            n_pcs = list(pcs)
            n_pcs[proc] = 1
            out.append((n_pcs[0], n_pcs[1], flags[0], flags[1], turn, next_last, next_streak))
        elif pc == 1:  # set_flag -> flag[proc] = True, go to set_turn
            n_pcs = list(pcs)
            n_flags = list(flags)
            n_pcs[proc] = 2
            n_flags[proc] = True
            out.append((n_pcs[0], n_pcs[1], n_flags[0], n_flags[1], turn, next_last, next_streak))
        elif pc == 2:  # set_turn -> turn = other, go to wait
            n_pcs = list(pcs)
            n_pcs[proc] = 3
            out.append((n_pcs[0], n_pcs[1], flags[0], flags[1], other, next_last, next_streak))
        elif pc == 3:  # wait -> crit if guard holds
            if (not flags[other]) or (turn == proc):
                n_pcs = list(pcs)
                n_pcs[proc] = 4
                out.append((n_pcs[0], n_pcs[1], flags[0], flags[1], turn, next_last, next_streak))
        elif pc == 4:  # crit -> idle, flag[proc]=False
            n_pcs = list(pcs)
            n_flags = list(flags)
            n_pcs[proc] = 0
            n_flags[proc] = False
            out.append((n_pcs[0], n_pcs[1], n_flags[0], n_flags[1], turn, next_last, next_streak))
        return out

    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        st = state_order[u]
        nxt_states = _step_proc(st, 0) + _step_proc(st, 1)
        for ns in nxt_states:
            if ns not in visited:
                visited[ns] = len(state_order)
                state_order.append(ns)
                q.append(visited[ns])
            edges.append((u, visited[ns]))

    pc_names = ("idle", "req", "set", "wait", "crit")
    state_names: list[str] = []
    labels_dict: dict[str, list[str]] = {}
    for idx, (pc0, pc1, f0, f1, turn, last_p, streak) in enumerate(state_order):
        sname = (
            f"p1_{pc_names[pc0]}_p2_{pc_names[pc1]}_t{turn + 1}_f{int(f0)}{int(f1)}"
            + (f"_l{last_p + 1}s{streak}" if fair_scheduler else "")
        )
        state_names.append(sname)
        props: list[str] = []
        if pc0 == 0:
            props.append("idle1")
        if pc0 in (1, 2, 3):
            props.append("try1")
        if pc0 == 3:
            props.append("wait1")
        if pc0 == 4:
            props.append("crit1")
        if f0:
            props.append("flag1")
        if pc1 == 0:
            props.append("idle2")
        if pc1 in (1, 2, 3):
            props.append("try2")
        if pc1 == 3:
            props.append("wait2")
        if pc1 == 4:
            props.append("crit2")
        if f1:
            props.append("flag2")
        props.append("turn1" if turn == 0 else "turn2")
        labels_dict[sname] = props

    return build_kripke_structure({
        "states": state_names,
        "initial_states": [state_names[0]],
        "transitions": [[state_names[u], state_names[v]] for u, v in edges],
        "labels": labels_dict,
    })


def build_broken_mutex_kripke() -> KripkeStructure:
    """Naive check-then-set mutex with a classic TOCTOU race violating `AG !(crit1 & crit2)`."""
    # Process states: 0=idle, 1=checked_free (saw lock==0), 2=crit (lock set to 1)
    # State tuple: (pc0, pc1, lock)
    init_state = (0, 0, 0)
    visited: dict[tuple[int, int, int], int] = {init_state: 0}
    order: list[tuple[int, int, int]] = [init_state]
    edges: list[tuple[int, int]] = []
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        pc0, pc1, lock = order[u]
        nxts: list[tuple[int, int, int]] = []
        # Process 0
        if pc0 == 0 and lock == 0:
            nxts.append((1, pc1, lock))
        elif pc0 == 1:
            nxts.append((2, pc1, 1))
        elif pc0 == 2:
            nxts.append((0, pc1, 0))
        # Process 1
        if pc1 == 0 and lock == 0:
            nxts.append((pc0, 1, lock))
        elif pc1 == 1:
            nxts.append((pc0, 2, 1))
        elif pc1 == 2:
            nxts.append((pc0, 0, 0))
        for ns in nxts:
            if ns not in visited:
                visited[ns] = len(order)
                order.append(ns)
                q.append(visited[ns])
            edges.append((u, visited[ns]))

    pc_names = ("idle", "chk", "crit")
    names = [f"p1_{pc_names[a]}_p2_{pc_names[b]}_lk{lk}" for a, b, lk in order]
    labels: dict[str, list[str]] = {}
    for nm, (a, b, lk) in zip(names, order):
        props: list[str] = []
        if a == 0:
            props.append("idle1")
        elif a == 1:
            props.append("try1")
        elif a == 2:
            props.append("crit1")
        if b == 0:
            props.append("idle2")
        elif b == 1:
            props.append("try2")
        elif b == 2:
            props.append("crit2")
        if lk == 1:
            props.append("locked")
        labels[nm] = props

    return build_kripke_structure({
        "states": names,
        "initial_states": [names[0]],
        "transitions": [[names[u], names[v]] for u, v in edges],
        "labels": labels,
    })


# ---------------------------------------------------------------------------
# SECTION 4: EXACT LTL AST, PARSER, LASSO EVALUATOR & GBA MODEL CHECKER
# ---------------------------------------------------------------------------


class LTLFormula(ABC):
    """Base class for exact LTL AST nodes."""

    @abstractmethod
    def pretty(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class LTLBool(LTLFormula):
    value: bool

    def pretty(self) -> str:
        return "true" if self.value else "false"


@dataclass(frozen=True)
class LTLAtom(LTLFormula):
    name: str

    def pretty(self) -> str:
        return self.name


@dataclass(frozen=True)
class LTLNot(LTLFormula):
    sub: LTLFormula

    def pretty(self) -> str:
        return f"!{self.sub.pretty()}" if isinstance(self.sub, (LTLAtom, LTLBool)) else f"!({self.sub.pretty()})"


@dataclass(frozen=True)
class LTLAnd(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} & {self.right.pretty()})"


@dataclass(frozen=True)
class LTLOr(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} | {self.right.pretty()})"


@dataclass(frozen=True)
class LTLImplies(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} -> {self.right.pretty()})"


@dataclass(frozen=True)
class LTLIff(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} <-> {self.right.pretty()})"


@dataclass(frozen=True)
class LTLNext(LTLFormula):
    sub: LTLFormula

    def pretty(self) -> str:
        return f"X ({self.sub.pretty()})"


@dataclass(frozen=True)
class LTLEventually(LTLFormula):
    sub: LTLFormula

    def pretty(self) -> str:
        return f"F ({self.sub.pretty()})"


@dataclass(frozen=True)
class LTLAlways(LTLFormula):
    sub: LTLFormula

    def pretty(self) -> str:
        return f"G ({self.sub.pretty()})"


@dataclass(frozen=True)
class LTLUntil(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} U {self.right.pretty()})"


@dataclass(frozen=True)
class LTLRelease(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} R {self.right.pretty()})"


class _LTLParser:
    """Recursive-descent parser for full LTL (X, F, G, U, R, W)."""

    def __init__(self, lexemes: list[tuple[str, str]]) -> None:
        self.lexemes = lexemes
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.lexemes[self.pos] if self.pos < len(self.lexemes) else None

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of LTL formula")
        if expected_kind is not None and cur[0] != expected_kind:
            raise FormalVerifierValidationError(f"Expected {expected_kind}, got {cur[1]!r}")
        self.pos += 1
        return cur

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise FormalVerifierValidationError(
                f"LTL formula AST depth exceeds cap {MAX_AST_DEPTH}",
                error_code="DOS_LIMIT_EXCEEDED",
            )

    def parse(self) -> LTLFormula:
        node = self._parse_iff(0)
        if self.pos != len(self.lexemes):
            raise FormalVerifierValidationError(f"Unexpected trailing symbol {self.lexemes[self.pos][1]!r} in LTL formula")
        return node

    def _parse_iff(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        left = self._parse_implies(depth + 1)
        while self._peek() is not None and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            right = self._parse_implies(depth + 1)
            left = LTLIff(left, right)
        return left

    def _parse_implies(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        left = self._parse_or(depth + 1)
        if self._peek() is not None and self._peek()[0] == "IMP":  # type: ignore[index]
            self._consume("IMP")
            right = self._parse_implies(depth + 1)
            return LTLImplies(left, right)
        return left

    def _parse_or(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        left = self._parse_and(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "OR" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "or")  # type: ignore[index]
        ):
            self._consume()
            right = self._parse_and(depth + 1)
            left = LTLOr(left, right)
        return left

    def _parse_and(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        left = self._parse_temporal_binary(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "AND" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "and")  # type: ignore[index]
        ):
            self._consume()
            right = self._parse_temporal_binary(depth + 1)
            left = LTLAnd(left, right)
        return left

    def _parse_temporal_binary(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        left = self._parse_unary(depth + 1)
        cur = self._peek()
        if cur is not None and cur[0] == "IDENT" and cur[1] in ("U", "R", "W"):
            op = self._consume()[1]
            right = self._parse_temporal_binary(depth + 1)  # right-associative
            if op == "U":
                return LTLUntil(left, right)
            if op == "R":
                return LTLRelease(left, right)
            # Weak Until: p W q == (p U q) | G p == q R (p | q)
            return LTLOr(LTLUntil(left, right), LTLAlways(left))
        return left

    def _parse_unary(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of LTL formula")
        kind, val = cur
        if kind == "NOT" or (kind == "IDENT" and val.lower() == "not"):
            self._consume()
            return LTLNot(self._parse_unary(depth + 1))
        if kind == "IDENT" and val == "X":
            self._consume()
            return LTLNext(self._parse_unary(depth + 1))
        if kind == "IDENT" and val == "F":
            self._consume()
            return LTLEventually(self._parse_unary(depth + 1))
        if kind == "IDENT" and val == "G":
            self._consume()
            return LTLAlways(self._parse_unary(depth + 1))
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> LTLFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of LTL formula")
        kind, val = cur
        if kind == "(":
            self._consume("(")
            inner = self._parse_iff(depth + 1)
            self._consume(")")
            return inner
        if kind == "BOOL":
            self._consume("BOOL")
            return LTLBool(val == "true")
        if kind == "IDENT":
            if val in ("true", "True", "TRUE"):
                self._consume()
                return LTLBool(True)
            if val in ("false", "False", "FALSE"):
                self._consume()
                return LTLBool(False)
            if val in ("U", "R", "W", "and", "or", "not"):
                raise FormalVerifierValidationError(f"Unexpected operator keyword {val!r} in LTL formula")
            self._consume()
            return LTLAtom(val)
        raise FormalVerifierValidationError(f"Unexpected symbol {val!r} in LTL formula")


def parse_ltl_formula(formula: str | Mapping[str, Any] | LTLFormula, *, _depth: int = 0) -> LTLFormula:
    """Parse LTL formula from string, structured dict AST, or existing LTLFormula."""
    if _depth > MAX_AST_DEPTH:
        raise FormalVerifierValidationError(
            f"LTL AST nesting depth exceeds cap {MAX_AST_DEPTH}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if isinstance(formula, LTLFormula):
        return formula
    if isinstance(formula, str):
        return _LTLParser(_lex_logic_formula(formula)).parse()
    if isinstance(formula, Mapping):
        op = str(formula.get("op", "")).strip()
        if op in ("Bool", "Const"):
            return LTLBool(bool(formula.get("value")))
        if op == "Atom":
            name = formula.get("name")
            if not isinstance(name, str) or not name.strip():
                raise FormalVerifierValidationError("LTL Atom requires non-empty string 'name'")
            return LTLAtom(name.strip())
        u_map: dict[str, Callable[[LTLFormula], LTLFormula]] = {
            "Not": LTLNot,
            "X": LTLNext,
            "Next": LTLNext,
            "F": LTLEventually,
            "Eventually": LTLEventually,
            "G": LTLAlways,
            "Always": LTLAlways,
        }
        if op in u_map:
            return u_map[op](parse_ltl_formula(formula.get("sub", formula.get("arg")), _depth=_depth + 1))
        b_map: dict[str, Callable[[LTLFormula, LTLFormula], LTLFormula]] = {
            "And": LTLAnd,
            "Or": LTLOr,
            "Implies": LTLImplies,
            "Iff": LTLIff,
            "U": LTLUntil,
            "Until": LTLUntil,
            "R": LTLRelease,
            "Release": LTLRelease,
        }
        if op in b_map:
            return b_map[op](
                parse_ltl_formula(formula.get("left"), _depth=_depth + 1),
                parse_ltl_formula(formula.get("right"), _depth=_depth + 1),
            )
        raise FormalVerifierValidationError(f"Unknown LTL AST op {op!r}")
    raise FormalVerifierValidationError(f"LTL formula must be str, dict, or LTLFormula, got {type(formula).__name__}")


def _normalize_lasso_labels(
    prefix: Sequence[Any],
    cycle: Sequence[Any],
    kripke: KripkeStructure | None = None,
) -> tuple[list[frozenset[str]], list[frozenset[str]]]:
    """Normalize prefix and cycle elements into sequences of atomic-proposition frozensets."""
    if not isinstance(prefix, (list, tuple)):
        raise FormalVerifierValidationError("Lasso 'prefix' must be a list")
    if not isinstance(cycle, (list, tuple)) or not cycle:
        raise FormalVerifierValidationError("Lasso 'cycle' must be a non-empty list")
    if len(prefix) + len(cycle) > MAX_LASSO_LEN:
        raise FormalVerifierValidationError(
            f"Lasso length {len(prefix) + len(cycle)} exceeds cap {MAX_LASSO_LEN}",
            error_code="DOS_LIMIT_EXCEEDED",
        )

    def _one(item: Any) -> frozenset[str]:
        if isinstance(item, str):
            if kripke is not None and item in kripke.state_to_idx:
                return kripke.labels[kripke.state_to_idx[item]]
            return frozenset({item}) if item.strip() else frozenset()
        if isinstance(item, (list, tuple, set, frozenset)):
            out: set[str] = set()
            for p in item:
                if not isinstance(p, str) or not p.strip():
                    raise FormalVerifierValidationError("Each proposition in a lasso state must be a non-empty string")
                out.add(p.strip())
            return frozenset(out)
        if isinstance(item, Mapping):
            # Support {"labels": [...]} or {"p": true, "q": false}
            if "labels" in item and isinstance(item["labels"], (list, tuple, set, frozenset)):
                return frozenset(str(x) for x in item["labels"])
            return frozenset(str(k) for k, v in item.items() if bool(v))
        raise FormalVerifierValidationError(f"Unsupported lasso state element type: {type(item).__name__}")

    return [_one(x) for x in prefix], [_one(x) for x in cycle]


def evaluate_ltl_on_lasso(
    formula: str | Mapping[str, Any] | LTLFormula,
    prefix: Sequence[Any],
    cycle: Sequence[Any],
    *,
    kripke: KripkeStructure | None = None,
) -> dict[str, Any]:
    """Exact LTL semantics over arbitrary finite lasso trace u . v^omega."""
    ast_node = parse_ltl_formula(formula)
    pref_labels, cyc_labels = _normalize_lasso_labels(prefix, cycle, kripke=kripke)
    k = len(pref_labels)
    m = len(cyc_labels)
    total = k + m
    all_labels = pref_labels + cyc_labels
    nxt_idx = np.array([i + 1 if i + 1 < total else k for i in range(total)], dtype=np.int64)

    memo: dict[LTLFormula, np.ndarray] = {}

    def _eval(node: LTLFormula) -> np.ndarray:
        if node in memo:
            return memo[node]
        if isinstance(node, LTLBool):
            val = np.full(total, node.value, dtype=bool)
        elif isinstance(node, LTLAtom):
            val = np.array([node.name in all_labels[i] for i in range(total)], dtype=bool)
        elif isinstance(node, LTLNot):
            val = ~_eval(node.sub)
        elif isinstance(node, LTLAnd):
            val = _eval(node.left) & _eval(node.right)
        elif isinstance(node, LTLOr):
            val = _eval(node.left) | _eval(node.right)
        elif isinstance(node, LTLImplies):
            val = (~_eval(node.left)) | _eval(node.right)
        elif isinstance(node, LTLIff):
            val = _eval(node.left) == _eval(node.right)
        elif isinstance(node, LTLNext):
            sub_v = _eval(node.sub)
            val = sub_v[nxt_idx]
        elif isinstance(node, LTLEventually):
            sub_v = _eval(node.sub)
            val = np.zeros(total, dtype=bool)
            cyc_any = bool(sub_v[k:].any())
            val[k:] = cyc_any
            for i in range(k - 1, -1, -1):
                val[i] = bool(sub_v[i]) or bool(val[i + 1])
        elif isinstance(node, LTLAlways):
            sub_v = _eval(node.sub)
            val = np.zeros(total, dtype=bool)
            cyc_all = bool(sub_v[k:].all())
            val[k:] = cyc_all
            for i in range(k - 1, -1, -1):
                val[i] = bool(sub_v[i]) and bool(val[i + 1])
        elif isinstance(node, LTLUntil):
            # Exact least fixed point: val = right | (left & val[nxt])
            lv = _eval(node.left)
            rv = _eval(node.right)
            val = rv.copy()
            for _ in range(total + 1):
                val_next = rv | (lv & val[nxt_idx])
                if np.array_equal(val_next, val):
                    break
                val = val_next
        elif isinstance(node, LTLRelease):
            # Exact greatest fixed point: val = right & (left | val[nxt]) == ~((~left) U (~right))
            lv = _eval(node.left)
            rv = _eval(node.right)
            val = np.ones(total, dtype=bool)
            for _ in range(total + 1):
                val_next = rv & (lv | val[nxt_idx])
                if np.array_equal(val_next, val):
                    break
                val = val_next
        else:
            raise FormalVerifierValidationError(f"Unsupported LTL node: {type(node).__name__}")
        memo[node] = val
        return val

    top_val = _eval(ast_node)
    return _finalize_result({
        "ok": True,
        "engine": "ltl_exact_lasso_dp",
        "formula": ast_node.pretty(),
        "holds": bool(top_val[0]),
        "prefix_len": k,
        "cycle_len": m,
        "lasso_len": total,
        "position_truth": [bool(x) for x in top_val.tolist()],
        "subformula_count": len(memo),
    })


def _ltl_to_nnf(node: LTLFormula, negate: bool = False) -> LTLFormula:
    """Convert any LTL formula (optionally negated) into Negation Normal Form (NNF)
    over {Bool, Atom, Not(Atom), And, Or, X, U, R}.
    """
    if isinstance(node, LTLBool):
        return LTLBool(not node.value if negate else node.value)
    if isinstance(node, LTLAtom):
        return LTLNot(node) if negate else node
    if isinstance(node, LTLNot):
        return _ltl_to_nnf(node.sub, negate=not negate)
    if isinstance(node, LTLAnd):
        if negate:
            return LTLOr(_ltl_to_nnf(node.left, True), _ltl_to_nnf(node.right, True))
        return LTLAnd(_ltl_to_nnf(node.left, False), _ltl_to_nnf(node.right, False))
    if isinstance(node, LTLOr):
        if negate:
            return LTLAnd(_ltl_to_nnf(node.left, True), _ltl_to_nnf(node.right, True))
        return LTLOr(_ltl_to_nnf(node.left, False), _ltl_to_nnf(node.right, False))
    if isinstance(node, LTLImplies):
        # a -> b == ~a | b
        return _ltl_to_nnf(LTLOr(LTLNot(node.left), node.right), negate=negate)
    if isinstance(node, LTLIff):
        # a <-> b == (a & b) | (~a & ~b)
        equiv = LTLOr(LTLAnd(node.left, node.right), LTLAnd(LTLNot(node.left), LTLNot(node.right)))
        return _ltl_to_nnf(equiv, negate=negate)
    if isinstance(node, LTLNext):
        return LTLNext(_ltl_to_nnf(node.sub, negate=negate))
    if isinstance(node, LTLEventually):
        # F p == true U p; ~(F p) == false R ~p
        if negate:
            return LTLRelease(LTLBool(False), _ltl_to_nnf(node.sub, True))
        return LTLUntil(LTLBool(True), _ltl_to_nnf(node.sub, False))
    if isinstance(node, LTLAlways):
        # G p == false R p; ~(G p) == true U ~p
        if negate:
            return LTLUntil(LTLBool(True), _ltl_to_nnf(node.sub, True))
        return LTLRelease(LTLBool(False), _ltl_to_nnf(node.sub, False))
    if isinstance(node, LTLUntil):
        # ~(a U b) == (~a) R (~b)
        if negate:
            return LTLRelease(_ltl_to_nnf(node.left, True), _ltl_to_nnf(node.right, True))
        return LTLUntil(_ltl_to_nnf(node.left, False), _ltl_to_nnf(node.right, False))
    if isinstance(node, LTLRelease):
        # ~(a R b) == (~a) U (~b)
        if negate:
            return LTLUntil(_ltl_to_nnf(node.left, True), _ltl_to_nnf(node.right, True))
        return LTLRelease(_ltl_to_nnf(node.left, False), _ltl_to_nnf(node.right, False))
    raise FormalVerifierValidationError(f"Unsupported LTL node in NNF: {type(node).__name__}")


def _collect_ltl_subformulas(node: LTLFormula, acc: set[LTLFormula]) -> None:
    if node in acc:
        return
    acc.add(node)
    if isinstance(node, (LTLNot, LTLNext, LTLEventually, LTLAlways)):
        _collect_ltl_subformulas(node.sub, acc)
    elif isinstance(node, (LTLAnd, LTLOr, LTLImplies, LTLIff, LTLUntil, LTLRelease)):
        _collect_ltl_subformulas(node.left, acc)
        _collect_ltl_subformulas(node.right, acc)


def _expand_ltl_obligations(
    obligations: frozenset[LTLFormula],
    state_labels: frozenset[str],
    cache: dict[tuple[frozenset[LTLFormula], frozenset[str]], tuple[frozenset[LTLFormula], ...]],
) -> tuple[frozenset[LTLFormula], ...]:
    """On-the-fly Gerth-Peled-Vardi-Wolper tableau expansion consistent with state_labels."""
    key = (obligations, state_labels)
    if key in cache:
        return cache[key]

    results: set[frozenset[LTLFormula]] = set()
    # Iterative work stack: (pending_tuple, accepted_set)
    stack: list[tuple[list[LTLFormula], set[LTLFormula]]] = [(list(obligations), set())]

    while stack:
        pending, accepted = stack.pop()
        if not pending:
            results.add(frozenset(accepted))
            continue
        f = pending.pop()
        if f in accepted:
            stack.append((pending, accepted))
            continue

        if isinstance(f, LTLBool):
            if not f.value:
                continue  # contradiction: prune
            accepted.add(f)
            stack.append((pending, accepted))
        elif isinstance(f, LTLAtom):
            if f.name not in state_labels:
                continue  # inconsistent with Kripke state label
            accepted.add(f)
            stack.append((pending, accepted))
        elif isinstance(f, LTLNot) and isinstance(f.sub, LTLAtom):
            if f.sub.name in state_labels:
                continue  # inconsistent with Kripke state label
            accepted.add(f)
            stack.append((pending, accepted))
        elif isinstance(f, LTLNext):
            accepted.add(f)
            stack.append((pending, accepted))
        elif isinstance(f, LTLAnd):
            accepted.add(f)
            pending.append(f.right)
            pending.append(f.left)
            stack.append((pending, accepted))
        elif isinstance(f, LTLOr):
            accepted.add(f)
            p1 = list(pending)
            p1.append(f.left)
            a1 = set(accepted)
            p2 = list(pending)
            p2.append(f.right)
            a2 = set(accepted)
            stack.append((p2, a2))
            stack.append((p1, a1))
        elif isinstance(f, LTLUntil):
            accepted.add(f)
            # Branch 1 (fulfill now): right
            p1 = list(pending)
            p1.append(f.right)
            a1 = set(accepted)
            # Branch 2 (defer): left & X(left U right)
            p2 = list(pending)
            p2.append(LTLNext(f))
            p2.append(f.left)
            a2 = set(accepted)
            stack.append((p2, a2))
            stack.append((p1, a1))
        elif isinstance(f, LTLRelease):
            accepted.add(f)
            # Branch 1 (release now): left & right
            p1 = list(pending)
            p1.append(f.right)
            p1.append(f.left)
            a1 = set(accepted)
            # Branch 2 (hold and defer): right & X(left R right)
            p2 = list(pending)
            p2.append(LTLNext(f))
            p2.append(f.right)
            a2 = set(accepted)
            stack.append((p2, a2))
            stack.append((p1, a1))
        else:
            raise FormalVerifierValidationError(f"Non-NNF node in LTL tableau: {type(f).__name__}")

    out = tuple(sorted(results, key=lambda fs: (len(fs), sorted(x.pretty() for x in fs))))
    cache[key] = out
    return out


def _tarjan_sccs_adj(adj_list: list[list[int]]) -> list[list[int]]:
    """Iterative Tarjan SCCs on a general adjacency list."""
    n = len(adj_list)
    idx_ctr = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    t_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        c_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = idx_ctr
        idx_ctr += 1
        t_stack.append(start)
        on_stack[start] = True
        while c_stack:
            u, pos = c_stack[-1]
            nbrs = adj_list[u]
            if pos < len(nbrs):
                c_stack[-1] = (u, pos + 1)
                v = nbrs[pos]
                if indices[v] == -1:
                    indices[v] = lowlink[v] = idx_ctr
                    idx_ctr += 1
                    t_stack.append(v)
                    on_stack[v] = True
                    c_stack.append((v, 0))
                elif on_stack[v]:
                    if indices[v] < lowlink[u]:
                        lowlink[u] = indices[v]
            else:
                c_stack.pop()
                if c_stack:
                    pu = c_stack[-1][0]
                    if lowlink[u] < lowlink[pu]:
                        lowlink[pu] = lowlink[u]
                if lowlink[u] == indices[u]:
                    comp: list[int] = []
                    while True:
                        w = t_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    comp.sort()
                    sccs.append(comp)
    return sccs


def _bfs_shortest_in_subgraph(
    adj_list: list[list[int]],
    start: int,
    target_predicate: Callable[[int], bool],
    allowed: set[int],
    *,
    non_empty: bool = False,
) -> list[int] | None:
    """BFS shortest path inside `allowed` from `start` to any node satisfying `target_predicate`."""
    if not non_empty and target_predicate(start):
        return [start]
    parent: dict[int, int] = {}
    visited: set[int] = set() if non_empty else {start}
    q: deque[int] = deque()

    if non_empty:
        for v in adj_list[start]:
            if v not in allowed:
                continue
            if target_predicate(v):
                return [start, v]
            if v not in visited:
                visited.add(v)
                parent[v] = start
                q.append(v)
    else:
        q.append(start)

    while q:
        u = q.popleft()
        for v in adj_list[u]:
            if v not in allowed or v in visited:
                continue
            visited.add(v)
            parent[v] = u
            if target_predicate(v):
                path = [v]
                cur = u
                while cur != start:
                    path.append(cur)
                    cur = parent[cur]
                path.append(start)
                path.reverse()
                return path
            q.append(v)
    return None


def _bounded_ltl_lasso_bfs(
    kripke: KripkeStructure,
    formula: LTLFormula,
    max_bound: int,
    *,
    max_nodes_visited: int = 25_000,
) -> tuple[list[str], list[str]] | None:
    """Exact bounded BFS search for any counterexample lasso u . v^omega of total length <= max_bound.

    Used when exact GBA finds a counterexample longer than `max_bound` and caller asks for
    strict bounded reachability (`strict_bound=True`), ensuring we never miss a shorter lasso
    of length <= max_bound.
    """
    # Queue of finite paths [s_0, ..., s_t]; whenever s_t has an edge back to some s_j in path,
    # prefix=path[:j], cycle=path[j:] is a valid lasso of length len(path) <= max_bound!
    q: deque[tuple[int, ...]] = deque((s0,) for s0 in kripke.initial_indices)
    visited_count = 0

    while q and visited_count < max_nodes_visited:
        path = q.popleft()
        visited_count += 1
        last = path[-1]
        # Test closing a lasso at any earlier position j in path
        for j, anchor in enumerate(path):
            if bool(kripke.adj[last, anchor]):
                pref_names = [kripke.states[i] for i in path[:j]]
                cyc_names = [kripke.states[i] for i in path[j:]]
                res = evaluate_ltl_on_lasso(formula, pref_names, cyc_names, kripke=kripke)
                if not res["holds"]:
                    return pref_names, cyc_names
        if len(path) < max_bound:
            for nxt in kripke.succ[last]:
                q.append(path + (nxt,))
    return None


def check_ltl_on_kripke(
    kripke_spec: Mapping[str, Any] | KripkeStructure,
    formula: str | Mapping[str, Any] | LTLFormula,
    *,
    max_bound: int | None = None,
    strict_bound: bool = False,
) -> dict[str, Any]:
    """Exact LTL model checking over Kripke structure M via on-the-fly NNF + GBA product
    automaton + Tarjan accepting-SCC lasso extraction + independent lasso verification.

    If `max_bound` is provided and `strict_bound=True`, evaluates exact bounded
    counterexample existence within total lasso length <= `max_bound` (and also reports
    the exact unbounded ground truth honestly).
    """
    t0 = time.perf_counter()
    kripke = kripke_spec if isinstance(kripke_spec, KripkeStructure) else build_kripke_structure(kripke_spec)
    ast_node = parse_ltl_formula(formula)

    if max_bound is not None:
        if not isinstance(max_bound, int) or max_bound < 1 or max_bound > MAX_LTL_BOUND:
            raise FormalVerifierValidationError(
                f"max_bound must be an integer in [1, {MAX_LTL_BOUND}]",
                error_code="INVALID_INPUT",
            )

    neg_nnf = _ltl_to_nnf(ast_node, negate=True)
    subformulas: set[LTLFormula] = set()
    _collect_ltl_subformulas(neg_nnf, subformulas)
    if len(subformulas) > MAX_LTL_SUBFORMULAS:
        raise FormalVerifierValidationError(
            f"LTL formula closure has {len(subformulas)} subformulas, exceeding cap {MAX_LTL_SUBFORMULAS}",
            error_code="DOS_LIMIT_EXCEEDED",
        )

    until_subformulas = sorted(
        [sf for sf in subformulas if isinstance(sf, LTLUntil)],
        key=lambda x: x.pretty(),
    )
    num_acc = len(until_subformulas)
    full_acc_mask = (1 << num_acc) - 1

    # Build reachable product automaton: nodes are (kripke_idx, expanded_atom_frozenset)
    expand_cache: dict[tuple[frozenset[LTLFormula], frozenset[str]], tuple[frozenset[LTLFormula], ...]] = {}
    node_to_id: dict[tuple[int, frozenset[LTLFormula]], int] = {}
    id_to_node: list[tuple[int, frozenset[LTLFormula]]] = []
    node_acc_bits: list[int] = []
    adj_list: list[list[int]] = []
    init_ids: list[int] = []

    def _acc_bits(atom_set: frozenset[LTLFormula]) -> int:
        bits = 0
        for bit_idx, u_form in enumerate(until_subformulas):
            if (u_form not in atom_set) or (u_form.right in atom_set):
                bits |= 1 << bit_idx
        return bits

    def _get_or_add(k_idx: int, atom_set: frozenset[LTLFormula]) -> int:
        key = (k_idx, atom_set)
        existing = node_to_id.get(key)
        if existing is not None:
            return existing
        if len(id_to_node) >= MAX_LTL_PRODUCT_STATES:
            raise FormalVerifierValidationError(
                f"LTL product automaton exceeded {MAX_LTL_PRODUCT_STATES} states",
                error_code="DOS_LIMIT_EXCEEDED",
            )
        nid = len(id_to_node)
        node_to_id[key] = nid
        id_to_node.append(key)
        node_acc_bits.append(_acc_bits(atom_set))
        adj_list.append([])
        return nid

    q: deque[int] = deque()
    init_oblig = frozenset({neg_nnf})
    for s0 in kripke.initial_indices:
        for atom_set in _expand_ltl_obligations(init_oblig, kripke.labels[s0], expand_cache):
            nid = _get_or_add(s0, atom_set)
            if nid not in init_ids:
                init_ids.append(nid)
                q.append(nid)

    # BFS over product automaton to record shortest distance and parents from init_ids
    dist: dict[int, int] = {nid: 0 for nid in init_ids}
    parent: dict[int, int] = {}

    while q:
        uid = q.popleft()
        k_u, atom_u = id_to_node[uid]
        next_oblig = frozenset(f.sub for f in atom_u if isinstance(f, LTLNext))
        nbrs_set: set[int] = set()
        for k_v in kripke.succ[k_u]:
            for atom_v in _expand_ltl_obligations(next_oblig, kripke.labels[k_v], expand_cache):
                vid = _get_or_add(k_v, atom_v)
                if vid not in nbrs_set:
                    nbrs_set.add(vid)
                    adj_list[uid].append(vid)
                if vid not in dist:
                    dist[vid] = dist[uid] + 1
                    parent[vid] = uid
                    q.append(vid)

    # Find accepting non-trivial SCCs via Tarjan
    sccs = _tarjan_sccs_adj(adj_list)
    best_lasso: tuple[list[str], list[str]] | None = None

    for comp in sccs:
        # Check non-triviality
        if len(comp) == 1:
            u = comp[0]
            if u not in adj_list[u]:
                continue
        # Check generalized Buchi acceptance: union of acc_bits in comp must cover full_acc_mask
        union_bits = 0
        for u in comp:
            union_bits |= node_acc_bits[u]
        if (union_bits & full_acc_mask) != full_acc_mask:
            continue

        comp_set = set(comp)
        # Pick entry node closest to initial states
        entry = min(comp, key=lambda u: (dist.get(u, 10**9), u))

        # Reconstruct prefix from init to entry (excluding entry)
        pref_ids: list[int] = []
        cur = entry
        while cur in parent:
            cur = parent[cur]
            pref_ids.append(cur)
        pref_ids.reverse()

        # Construct accepting cycle starting and ending at entry covering all acceptance sets
        cycle_ids: list[int] = [entry]
        covered = node_acc_bits[entry]
        walker = entry
        while (covered & full_acc_mask) != full_acc_mask:
            missing = full_acc_mask & (~covered)
            seg = _bfs_shortest_in_subgraph(
                adj_list,
                walker,
                lambda v, m=missing: bool(node_acc_bits[v] & m),
                comp_set,
                non_empty=True,
            )
            if seg is None:
                break
            for v in seg[1:]:
                cycle_ids.append(v)
                covered |= node_acc_bits[v]
            walker = seg[-1]

        # Close cycle back to entry
        if walker == entry and len(cycle_ids) == 1:
            back = _bfs_shortest_in_subgraph(
                adj_list,
                entry,
                lambda v, e=entry: v == e,
                comp_set,
                non_empty=True,
            )
            if back is None:
                continue
            cycle_ids = back[:-1]
        elif walker != entry:
            back = _bfs_shortest_in_subgraph(
                adj_list,
                walker,
                lambda v, e=entry: v == e,
                comp_set,
                non_empty=True,
            )
            if back is None:
                continue
            cycle_ids.extend(back[1:-1])
        else:
            # walker == entry and len(cycle_ids) > 1 means entry was appended at end; drop duplicate closing entry
            cycle_ids = cycle_ids[:-1]

        pref_names = [kripke.states[id_to_node[nid][0]] for nid in pref_ids]
        cyc_names = [kripke.states[id_to_node[nid][0]] for nid in cycle_ids]

        cand_len = len(pref_names) + len(cyc_names)
        if best_lasso is None or cand_len < (len(best_lasso[0]) + len(best_lasso[1])):
            best_lasso = (pref_names, cyc_names)

    unbounded_holds = best_lasso is None
    counterexample: dict[str, Any] | None = None
    within_bound_holds = unbounded_holds
    bounded_note = "exact_unbounded"

    if best_lasso is not None:
        p_names, c_names = best_lasso
        lasso_len = len(p_names) + len(c_names)
        if max_bound is not None and strict_bound and lasso_len > max_bound:
            # Check explicitly if ANY shorter counterexample lasso exists within max_bound
            shorter = _bounded_ltl_lasso_bfs(kripke, ast_node, max_bound)
            if shorter is not None:
                p_names, c_names = shorter
                lasso_len = len(p_names) + len(c_names)
                within_bound_holds = False
                bounded_note = f"counterexample_found_within_bound_{max_bound}"
            else:
                within_bound_holds = True
                bounded_note = f"no_counterexample_within_bound_{max_bound}_but_unbounded_violation_at_len_{lasso_len}"
        else:
            within_bound_holds = False
            bounded_note = (
                f"counterexample_found_within_bound_{max_bound}"
                if max_bound is not None
                else "exact_unbounded_counterexample"
            )

        if not within_bound_holds:
            # Independent double-check of both transition validity and exact lasso semantics!
            edge_ok = kripke.verify_lasso(p_names, c_names, require_initial=True)
            dp_check = evaluate_ltl_on_lasso(ast_node, p_names, c_names, kripke=kripke)
            ce_verified = bool(edge_ok and (dp_check["holds"] is False))
            counterexample = {
                "kind": "lasso",
                "prefix": p_names,
                "cycle": c_names,
                "prefix_len": len(p_names),
                "cycle_len": len(c_names),
                "length": lasso_len,
                "edges_verified": edge_ok,
                "independent_lasso_eval_holds": dp_check["holds"],
                "verified": ce_verified,
            }

    final_holds = within_bound_holds if (max_bound is not None and strict_bound) else unbounded_holds
    return _finalize_result({
        "ok": True,
        "engine": "ltl_gba_product_and_bounded_lasso",
        "formula": ast_node.pretty(),
        "holds": final_holds,
        "unbounded_holds": unbounded_holds,
        "within_bound_holds": within_bound_holds,
        "max_bound": max_bound,
        "strict_bound": strict_bound,
        "verification_mode": bounded_note,
        "product_states_explored": len(id_to_node),
        "acceptance_sets": num_acc,
        "counterexample": counterexample,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ---------------------------------------------------------------------------
# SECTION 5: STANDARD DEONTIC LOGIC (SDL / KD), KANT & HOHFELDIAN VERIFIER
# ---------------------------------------------------------------------------


class PropFormula(ABC):
    """Base class for exact propositional AST nodes used in SDL / Deontic verification."""

    @abstractmethod
    def pretty(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class PropBool(PropFormula):
    value: bool

    def pretty(self) -> str:
        return "true" if self.value else "false"


@dataclass(frozen=True)
class PropAtom(PropFormula):
    name: str

    def pretty(self) -> str:
        return self.name


@dataclass(frozen=True)
class PropNot(PropFormula):
    sub: PropFormula

    def pretty(self) -> str:
        return f"!{self.sub.pretty()}" if isinstance(self.sub, (PropAtom, PropBool)) else f"!({self.sub.pretty()})"


@dataclass(frozen=True)
class PropAnd(PropFormula):
    left: PropFormula
    right: PropFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} & {self.right.pretty()})"


@dataclass(frozen=True)
class PropOr(PropFormula):
    left: PropFormula
    right: PropFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} | {self.right.pretty()})"


@dataclass(frozen=True)
class PropImplies(PropFormula):
    left: PropFormula
    right: PropFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} -> {self.right.pretty()})"


@dataclass(frozen=True)
class PropIff(PropFormula):
    left: PropFormula
    right: PropFormula

    def pretty(self) -> str:
        return f"({self.left.pretty()} <-> {self.right.pretty()})"


class _PropParser:
    def __init__(self, lexemes: list[tuple[str, str]]) -> None:
        self.lexemes = lexemes
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.lexemes[self.pos] if self.pos < len(self.lexemes) else None

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of propositional formula")
        if expected_kind is not None and cur[0] != expected_kind:
            raise FormalVerifierValidationError(f"Expected {expected_kind}, got {cur[1]!r}")
        self.pos += 1
        return cur

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise FormalVerifierValidationError(
                f"Propositional AST depth exceeds cap {MAX_AST_DEPTH}",
                error_code="DOS_LIMIT_EXCEEDED",
            )

    def parse(self) -> PropFormula:
        node = self._parse_iff(0)
        if self.pos != len(self.lexemes):
            raise FormalVerifierValidationError(
                f"Unexpected trailing symbol {self.lexemes[self.pos][1]!r} in propositional formula"
            )
        return node

    def _parse_iff(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        left = self._parse_implies(depth + 1)
        while self._peek() is not None and self._peek()[0] == "IFF":  # type: ignore[index]
            self._consume("IFF")
            left = PropIff(left, self._parse_implies(depth + 1))
        return left

    def _parse_implies(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        left = self._parse_or(depth + 1)
        if self._peek() is not None and self._peek()[0] == "IMP":  # type: ignore[index]
            self._consume("IMP")
            return PropImplies(left, self._parse_implies(depth + 1))
        return left

    def _parse_or(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        left = self._parse_and(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "OR" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "or")  # type: ignore[index]
        ):
            self._consume()
            left = PropOr(left, self._parse_and(depth + 1))
        return left

    def _parse_and(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        left = self._parse_unary(depth + 1)
        while self._peek() is not None and (
            self._peek()[0] == "AND" or (self._peek()[0] == "IDENT" and self._peek()[1].lower() == "and")  # type: ignore[index]
        ):
            self._consume()
            left = PropAnd(left, self._parse_unary(depth + 1))
        return left

    def _parse_unary(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of propositional formula")
        if cur[0] == "NOT" or (cur[0] == "IDENT" and cur[1].lower() == "not"):
            self._consume()
            return PropNot(self._parse_unary(depth + 1))
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> PropFormula:
        self._check_depth(depth)
        cur = self._peek()
        if cur is None:
            raise FormalVerifierValidationError("Unexpected end of propositional formula")
        kind, val = cur
        if kind == "(":
            self._consume("(")
            inner = self._parse_iff(depth + 1)
            self._consume(")")
            return inner
        if kind == "BOOL":
            self._consume("BOOL")
            return PropBool(val == "true")
        if kind == "IDENT":
            if val in ("true", "True", "TRUE"):
                self._consume()
                return PropBool(True)
            if val in ("false", "False", "FALSE"):
                self._consume()
                return PropBool(False)
            self._consume()
            return PropAtom(val)
        raise FormalVerifierValidationError(f"Unexpected symbol {val!r} in propositional formula")


def parse_prop_formula(text: str | PropFormula) -> PropFormula:
    if isinstance(text, PropFormula):
        return text
    return _PropParser(_lex_logic_formula(text)).parse()


def _collect_prop_atoms(node: PropFormula, out: set[str]) -> None:
    if isinstance(node, PropAtom):
        out.add(node.name)
    elif isinstance(node, PropNot):
        _collect_prop_atoms(node.sub, out)
    elif isinstance(node, (PropAnd, PropOr, PropImplies, PropIff)):
        _collect_prop_atoms(node.left, out)
        _collect_prop_atoms(node.right, out)


def _eval_prop_assignment(node: PropFormula, env: Mapping[str, bool]) -> bool:
    if isinstance(node, PropBool):
        return node.value
    if isinstance(node, PropAtom):
        return bool(env.get(node.name, False))
    if isinstance(node, PropNot):
        return not _eval_prop_assignment(node.sub, env)
    if isinstance(node, PropAnd):
        return _eval_prop_assignment(node.left, env) and _eval_prop_assignment(node.right, env)
    if isinstance(node, PropOr):
        return _eval_prop_assignment(node.left, env) or _eval_prop_assignment(node.right, env)
    if isinstance(node, PropImplies):
        return (not _eval_prop_assignment(node.left, env)) or _eval_prop_assignment(node.right, env)
    if isinstance(node, PropIff):
        return _eval_prop_assignment(node.left, env) == _eval_prop_assignment(node.right, env)
    raise FormalVerifierValidationError(f"Unsupported PropFormula node: {type(node).__name__}")


def _eval_prop_numpy(node: PropFormula, var_vecs: Mapping[str, np.ndarray], num_worlds: int) -> np.ndarray:
    if isinstance(node, PropBool):
        return np.full(num_worlds, node.value, dtype=bool)
    if isinstance(node, PropAtom):
        return var_vecs[node.name]
    if isinstance(node, PropNot):
        return ~_eval_prop_numpy(node.sub, var_vecs, num_worlds)
    if isinstance(node, PropAnd):
        return _eval_prop_numpy(node.left, var_vecs, num_worlds) & _eval_prop_numpy(node.right, var_vecs, num_worlds)
    if isinstance(node, PropOr):
        return _eval_prop_numpy(node.left, var_vecs, num_worlds) | _eval_prop_numpy(node.right, var_vecs, num_worlds)
    if isinstance(node, PropImplies):
        return (~_eval_prop_numpy(node.left, var_vecs, num_worlds)) | _eval_prop_numpy(node.right, var_vecs, num_worlds)
    if isinstance(node, PropIff):
        return _eval_prop_numpy(node.left, var_vecs, num_worlds) == _eval_prop_numpy(node.right, var_vecs, num_worlds)
    raise FormalVerifierValidationError(f"Unsupported PropFormula node: {type(node).__name__}")


def _tseitin_cnf(formulas: Sequence[PropFormula], var_order: Sequence[str]) -> tuple[list[list[int]], dict[str, int]]:
    """Exact Tseitin equisatisfiable CNF encoding for DPLL fallback (> 14 propositions)."""
    var_to_id: dict[str, int] = {name: i + 1 for i, name in enumerate(var_order)}
    next_id = len(var_order) + 1
    clauses: list[list[int]] = []

    def _encode(node: PropFormula) -> int:
        nonlocal next_id
        if isinstance(node, PropBool):
            v = next_id
            next_id += 1
            clauses.append([v if node.value else -v])
            return v
        if isinstance(node, PropAtom):
            return var_to_id[node.name]
        if isinstance(node, PropNot):
            return -_encode(node.sub)
        if isinstance(node, PropAnd):
            a = _encode(node.left)
            b = _encode(node.right)
            v = next_id
            next_id += 1
            clauses.append([-v, a])
            clauses.append([-v, b])
            clauses.append([v, -a, -b])
            return v
        if isinstance(node, PropOr):
            a = _encode(node.left)
            b = _encode(node.right)
            v = next_id
            next_id += 1
            clauses.append([v, -a])
            clauses.append([v, -b])
            clauses.append([-v, a, b])
            return v
        if isinstance(node, PropImplies):
            return _encode(PropOr(PropNot(node.left), node.right))
        if isinstance(node, PropIff):
            a = _encode(node.left)
            b = _encode(node.right)
            v = next_id
            next_id += 1
            clauses.append([-v, -a, b])
            clauses.append([-v, a, -b])
            clauses.append([v, a, b])
            clauses.append([v, -a, -b])
            return v
        raise FormalVerifierValidationError(f"Unsupported PropFormula in Tseitin: {type(node).__name__}")

    for f in formulas:
        top = _encode(f)
        clauses.append([top])
    return clauses, var_to_id


def _dpll_sat(clauses: list[list[int]], num_orig_vars: int) -> dict[int, bool] | None:
    """Exact deterministic DPLL SAT solver with unit propagation."""
    nodes = 0

    def _solve(cls_list: list[list[int]], assign: dict[int, bool]) -> dict[int, bool] | None:
        nonlocal nodes
        nodes += 1
        if nodes > MAX_DPLL_NODES:
            raise FormalVerifierValidationError(
                f"Deontic DPLL SAT solver exceeded {MAX_DPLL_NODES} search nodes",
                error_code="DOS_LIMIT_EXCEEDED",
            )
        # Unit propagation loop
        local_assign = dict(assign)
        cur_clauses = cls_list
        while True:
            simplified: list[list[int]] = []
            unit_lit: int | None = None
            for c in cur_clauses:
                sat_c = False
                rem: list[int] = []
                for lit in c:
                    var = abs(lit)
                    if var in local_assign:
                        if local_assign[var] == (lit > 0):
                            sat_c = True
                            break
                    else:
                        rem.append(lit)
                if sat_c:
                    continue
                if not rem:
                    return None  # conflict
                if len(rem) == 1 and unit_lit is None:
                    unit_lit = rem[0]
                simplified.append(rem)
            if not simplified:
                return local_assign
            if unit_lit is not None:
                local_assign[abs(unit_lit)] = unit_lit > 0
                cur_clauses = simplified
                continue
            cur_clauses = simplified
            break

        # Choose smallest unassigned clause literal
        cur_clauses.sort(key=len)
        branch_lit = cur_clauses[0][0]
        branch_var = abs(branch_lit)
        for val in (branch_lit > 0, not (branch_lit > 0)):
            a_next = dict(local_assign)
            a_next[branch_var] = val
            res = _solve(cur_clauses, a_next)
            if res is not None:
                return res
        return None

    sol = _solve(clauses, {})
    if sol is None:
        return None
    return {v: bool(sol.get(v, False)) for v in range(1, num_orig_vars + 1)}


def _solve_prop_conjunction(
    formulas: Sequence[PropFormula],
    all_vars: Sequence[str],
) -> tuple[bool, dict[str, bool] | None]:
    """Exact SAT decision + verified witness assignment for a conjunction of PropFormulas."""
    if not formulas:
        return True, {v: False for v in all_vars}
    n = len(all_vars)
    if n > MAX_DEONTIC_PROPS:
        raise FormalVerifierValidationError(
            f"Deontic proposition count {n} exceeds cap {MAX_DEONTIC_PROPS}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if n <= NUMPY_TRUTH_TABLE_PROP_LIMIT:
        num_worlds = 1 << n
        world_ids = np.arange(num_worlds, dtype=np.uint32)
        var_vecs = {name: ((world_ids >> i) & 1).astype(bool) for i, name in enumerate(all_vars)}
        mask = np.ones(num_worlds, dtype=bool)
        for f in formulas:
            mask &= _eval_prop_numpy(f, var_vecs, num_worlds)
            if not bool(mask.any()):
                return False, None
        first_idx = int(np.flatnonzero(mask)[0])
        model = {name: bool((first_idx >> i) & 1) for i, name in enumerate(all_vars)}
        # Independent check
        if not all(_eval_prop_assignment(f, model) for f in formulas):
            raise RuntimeError("Internal propositional witness verification failed")
        return True, model

    clauses, var_to_id = _tseitin_cnf(formulas, all_vars)
    sol = _dpll_sat(clauses, n)
    if sol is None:
        return False, None
    model = {name: bool(sol[var_to_id[name]]) for name in all_vars}
    if not all(_eval_prop_assignment(f, model) for f in formulas):
        raise RuntimeError("Internal DPLL witness verification failed")
    return True, model


_DEONTIC_NORM_RE = re.compile(r"^\s*([OPF])\s*\((.*)\)\s*$")
_DEONTIC_COND_RE = re.compile(r"^\s*(.+?)\s*(?:->|=>)\s*([OPF])\s*\((.*)\)\s*$")


@dataclass(frozen=True)
class ParsedDeonticNorm:
    norm_id: str
    modality: str  # "O", "P", or "F"
    formula: PropFormula
    condition: PropFormula | None
    agent: str | None
    raw: str


def _parse_deontic_norm_entry(entry: Any, idx: int) -> ParsedDeonticNorm:
    """Parse either a deontic string ('O(deliver)', 'F(double_spend)', 'paid -> O(ship)')
    or structured dict ({'modality': 'O', 'formula': 'deliver', 'condition': 'paid', 'agent': 'seller'}).
    """
    if isinstance(entry, str):
        s = entry.strip()
        m_direct = _DEONTIC_NORM_RE.match(s)
        if m_direct:
            mod = m_direct.group(1)
            body = m_direct.group(2).strip()
            # Support dyadic O(p | cond)
            if "|" in body and "||" not in body:
                # Split only on single top-level '|' if formatted as dyadic "p | cond" when explicitly marked?
                # No: '|' is propositional OR! Only parse explicit 'cond -> O(p)' for string conditionals.
                pass
            return ParsedDeonticNorm(
                norm_id=f"norm_{idx}",
                modality=mod,
                formula=parse_prop_formula(body),
                condition=None,
                agent=None,
                raw=s,
            )
        m_cond = _DEONTIC_COND_RE.match(s)
        if m_cond:
            cond_str, mod, body = m_cond.group(1), m_cond.group(2), m_cond.group(3)
            return ParsedDeonticNorm(
                norm_id=f"norm_{idx}",
                modality=mod,
                formula=parse_prop_formula(body),
                condition=parse_prop_formula(cond_str),
                agent=None,
                raw=s,
            )
        raise FormalVerifierValidationError(
            f"Deontic norm string must have form 'O(p)', 'P(p)', 'F(p)', or 'cond -> O(p)'; got {s!r}"
        )

    if isinstance(entry, Mapping):
        raw_mod = str(entry.get("modality", entry.get("op", entry.get("kind", "")))).strip().upper()
        mod_aliases = {
            "O": "O",
            "OBLIGATION": "O",
            "OBLIGATORY": "O",
            "MUST": "O",
            "P": "P",
            "PERMISSION": "P",
            "PERMITTED": "P",
            "MAY": "P",
            "F": "F",
            "FORBIDDEN": "F",
            "PROHIBITION": "F",
            "PROHIBITED": "F",
            "MUST_NOT": "F",
        }
        if raw_mod not in mod_aliases:
            raise FormalVerifierValidationError(f"Unknown deontic modality {raw_mod!r}; expected O, P, or F")
        mod = mod_aliases[raw_mod]
        f_raw = entry.get("formula", entry.get("proposition", entry.get("action")))
        if not isinstance(f_raw, str) or not f_raw.strip():
            raise FormalVerifierValidationError("Deontic norm object requires non-empty string 'formula'")
        cond_raw = entry.get("condition", entry.get("when"))
        cond_ast = parse_prop_formula(cond_raw) if isinstance(cond_raw, str) and cond_raw.strip() else None
        agent_raw = entry.get("agent", entry.get("bearer"))
        agent = str(agent_raw).strip() if isinstance(agent_raw, str) and agent_raw.strip() else None
        nid = str(entry.get("id", f"norm_{idx}")).strip() or f"norm_{idx}"
        return ParsedDeonticNorm(
            norm_id=nid,
            modality=mod,
            formula=parse_prop_formula(f_raw),
            condition=cond_ast,
            agent=agent,
            raw=f"{mod}({f_raw})" + (f" when {cond_raw}" if cond_raw else ""),
        )

    raise FormalVerifierValidationError(f"Unsupported deontic norm entry type: {type(entry).__name__}")


_HOHFELD_CORRELATIVES: dict[str, str] = {
    "claim": "duty",
    "duty": "claim",
    "privilege": "no_right",
    "no_right": "privilege",
    "power": "liability",
    "liability": "power",
    "immunity": "disability",
    "disability": "immunity",
}

_HOHFELD_ALIASES: dict[str, str] = {
    "claim": "claim",
    "claim_right": "claim",
    "right": "claim",
    "duty": "duty",
    "obligation": "duty",
    "privilege": "privilege",
    "liberty": "privilege",
    "no_right": "no_right",
    "noright": "no_right",
    "no-right": "no_right",
    "power": "power",
    "liability": "liability",
    "immunity": "immunity",
    "disability": "disability",
}


def _normalize_hohfeld_relation(rel: Mapping[str, Any], idx: int) -> dict[str, str]:
    if not isinstance(rel, Mapping):
        raise FormalVerifierValidationError("Each Hohfeldian relation must be an object")
    raw_kind = str(rel.get("kind", rel.get("relation", rel.get("type", "")))).strip().lower()
    if raw_kind not in _HOHFELD_ALIASES:
        raise FormalVerifierValidationError(
            f"Unknown Hohfeldian relation kind {raw_kind!r}; expected one of {sorted(_HOHFELD_CORRELATIVES)}"
        )
    kind = _HOHFELD_ALIASES[raw_kind]
    holder = str(rel.get("holder", rel.get("bearer", rel.get("party", rel.get("subject", ""))))).strip()
    counterparty = str(rel.get("counterparty", rel.get("beneficiary", rel.get("against", rel.get("other", ""))))).strip()
    action = str(rel.get("action", rel.get("formula", rel.get("proposition", "")))).strip()
    if not holder or not counterparty or not action:
        raise FormalVerifierValidationError(
            f"Hohfeldian relation #{idx} requires non-empty 'holder', 'counterparty', and 'action'"
        )
    # Canonicalize action via propositional parser so '!ship' and '~ship' match identically!
    action_ast = parse_prop_formula(action)
    return {
        "id": str(rel.get("id", f"hohfeld_{idx}")),
        "kind": kind,
        "holder": holder,
        "counterparty": counterparty,
        "action": action_ast.pretty(),
        "raw_action": action,
    }


def verify_deontic_contract(
    norms: Sequence[Any] = (),
    *,
    physical_constraints: Sequence[str] = (),
    impossible_actions: Sequence[str] = (),
    active_facts: Mapping[str, bool] | None = None,
    hohfeld_relations: Sequence[Mapping[str, Any]] = (),
    candidate_scenario: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Verify Standard Deontic Logic (SDL / KD) consistency, Kant's 'ought implies can',
    Hohfeldian claim-duty symmetry & jural opposites, and optional scenario compliance.
    """
    t0 = time.perf_counter()

    if len(norms) > MAX_DEONTIC_NORMS:
        raise FormalVerifierValidationError(
            f"Norm count {len(norms)} exceeds cap {MAX_DEONTIC_NORMS}",
            error_code="DOS_LIMIT_EXCEEDED",
        )
    if len(hohfeld_relations) > MAX_HOHFELD_RELATIONS:
        raise FormalVerifierValidationError(
            f"Hohfeld relation count {len(hohfeld_relations)} exceeds cap {MAX_HOHFELD_RELATIONS}",
            error_code="DOS_LIMIT_EXCEEDED",
        )

    parsed_norms: list[ParsedDeonticNorm] = [_parse_deontic_norm_entry(n, i) for i, n in enumerate(norms)]
    phys_asts: list[PropFormula] = [parse_prop_formula(c) for c in physical_constraints]
    for imp in impossible_actions:
        if not isinstance(imp, str) or not imp.strip():
            raise FormalVerifierValidationError("Each entry in 'impossible_actions' must be a non-empty string")
        phys_asts.append(PropNot(parse_prop_formula(imp)))

    # Normalize Hohfeldian relations and check correlative symmetry + jural opposites
    norm_hohfeld = [_normalize_hohfeld_relation(r, i) for i, r in enumerate(hohfeld_relations)]
    hohfeld_asymmetry_violations: list[dict[str, Any]] = []
    hohfeld_opposite_violations: list[dict[str, Any]] = []

    rel_index: set[tuple[str, str, str, str]] = {
        (r["kind"], r["holder"], r["counterparty"], r["action"]) for r in norm_hohfeld
    }
    for r in norm_hohfeld:
        correlative = _HOHFELD_CORRELATIVES[r["kind"]]
        # Correlative swaps holder <-> counterparty on the same action!
        expected_tuple = (correlative, r["counterparty"], r["holder"], r["action"])
        if expected_tuple not in rel_index:
            hohfeld_asymmetry_violations.append({
                "rule": "HOHFELD_CORRELATIVE_ASYMMETRY",
                "present": {
                    "kind": r["kind"],
                    "holder": r["holder"],
                    "counterparty": r["counterparty"],
                    "action": r["action"],
                },
                "missing_correlative": {
                    "kind": correlative,
                    "holder": r["counterparty"],
                    "counterparty": r["holder"],
                    "action": r["action"],
                },
                "detail": (
                    f"{r['kind']}({r['holder']}, {r['counterparty']}, {r['action']}) lacks matching "
                    f"correlative {correlative}({r['counterparty']}, {r['holder']}, {r['action']})"
                ),
            })

    # Check Hohfeldian jural opposites on same (holder, counterparty)
    # 1. Direct opposites on same action: Claim vs NoRight, Power vs Disability, Immunity vs Liability
    direct_opposites = (("claim", "no_right"), ("power", "disability"), ("immunity", "liability"))
    for a_kind, b_kind in direct_opposites:
        for r in norm_hohfeld:
            if r["kind"] == a_kind and (b_kind, r["holder"], r["counterparty"], r["action"]) in rel_index:
                hohfeld_opposite_violations.append({
                    "rule": "HOHFELD_JURAL_OPPOSITE_CONTRADICTION",
                    "holder": r["holder"],
                    "counterparty": r["counterparty"],
                    "action": r["action"],
                    "conflicting_kinds": [a_kind, b_kind],
                    "detail": (
                        f"Jural opposite contradiction: {r['holder']} simultaneously holds '{a_kind}' "
                        f"and '{b_kind}' against {r['counterparty']} for '{r['action']}'"
                    ),
                })

    # 2. Privilege(A, B, alpha) vs Duty(A, B, ~alpha) (semantic propositional negation check!)
    all_atoms: set[str] = set()
    for p in phys_asts:
        _collect_prop_atoms(p, all_atoms)
    for n in parsed_norms:
        _collect_prop_atoms(n.formula, all_atoms)
        if n.condition is not None:
            _collect_prop_atoms(n.condition, all_atoms)
    for r in norm_hohfeld:
        _collect_prop_atoms(parse_prop_formula(r["action"]), all_atoms)
    if active_facts:
        all_atoms.update(str(k) for k in active_facts.keys())
    if candidate_scenario:
        all_atoms.update(str(k) for k in candidate_scenario.keys())
    var_order = sorted(all_atoms)

    # Check Privilege(A, B, alpha) vs Duty(A, B, beta) where alpha & beta is UNSAT (e.g. beta == !alpha)
    privileges = [r for r in norm_hohfeld if r["kind"] == "privilege"]
    duties = [r for r in norm_hohfeld if r["kind"] == "duty"]
    for priv in privileges:
        p_ast = parse_prop_formula(priv["action"])
        for duty in duties:
            if priv["holder"] == duty["holder"] and priv["counterparty"] == duty["counterparty"]:
                d_ast = parse_prop_formula(duty["action"])
                sat_pd, _ = _solve_prop_conjunction([p_ast, d_ast], var_order)
                if not sat_pd:
                    hohfeld_opposite_violations.append({
                        "rule": "HOHFELD_PRIVILEGE_DUTY_OPPOSITE",
                        "holder": priv["holder"],
                        "counterparty": priv["counterparty"],
                        "privilege_action": priv["action"],
                        "duty_action": duty["action"],
                        "detail": (
                            f"Jural opposite: {priv['holder']} has Privilege({priv['action']}) toward "
                            f"{priv['counterparty']} while bearing contradictory Duty({duty['action']})"
                        ),
                    })

    # Bridge Hohfeldian duties -> O(action) and privileges -> P(action) into SDL checks!
    bridged_norms: list[ParsedDeonticNorm] = list(parsed_norms)
    for d in duties:
        bridged_norms.append(
            ParsedDeonticNorm(
                norm_id=f"hohfeld_duty:{d['id']}",
                modality="O",
                formula=parse_prop_formula(d["action"]),
                condition=None,
                agent=d["holder"],
                raw=f"O({d['action']}) [from Duty({d['holder']}->{d['counterparty']})]",
            )
        )
    for p in privileges:
        bridged_norms.append(
            ParsedDeonticNorm(
                norm_id=f"hohfeld_privilege:{p['id']}",
                modality="P",
                formula=parse_prop_formula(p["action"]),
                condition=None,
                agent=p["holder"],
                raw=f"P({p['action']}) [from Privilege({p['holder']}->{p['counterparty']})]",
            )
        )

    # Filter active norms under active_facts (if conditional norm has a condition, activate iff active_facts |= condition,
    # or if active_facts is None, activate unconditional norms AND conditional norms whose condition is satisfiable?
    # Better: when active_facts is provided, evaluate condition on active_facts; when active_facts is None,
    # treat unconditional norms as active and conditional norms `c -> O(p)` as active only if `c` is a tautology or
    # explicitly check conditional norms separately—wait: if someone passes `paid -> O(deliver)` with `active_facts={"paid": True}`,
    # it activates! If `active_facts` is None, conditional norms are recorded as `conditional_inactive` unless `c` is tautologically true.)
    active_obligations: list[tuple[ParsedDeonticNorm, PropFormula]] = []
    active_permissions: list[tuple[ParsedDeonticNorm, PropFormula]] = []
    inactive_conditional_ids: list[str] = []

    for n in bridged_norms:
        is_active = True
        if n.condition is not None:
            if active_facts is not None:
                is_active = _eval_prop_assignment(n.condition, active_facts)
            else:
                # Active only if condition is tautologically true (i.e. ~condition is UNSAT)
                neg_sat, _ = _solve_prop_conjunction([PropNot(n.condition)], var_order)
                is_active = not neg_sat
        if not is_active:
            inactive_conditional_ids.append(n.norm_id)
            continue
        if n.modality == "O":
            active_obligations.append((n, n.formula))
        elif n.modality == "F":
            # Standard Deontic Logic definition: F(phi) := O(!phi)
            active_obligations.append((n, PropNot(n.formula)))
        elif n.modality == "P":
            active_permissions.append((n, n.formula))

    # 1. Check physical world feasibility (Gamma_phys satisfiable?)
    phys_sat, _ = _solve_prop_conjunction(phys_asts, var_order)

    # 2. Kant's Principle ("Ought Implies Can": O(phi) -> Diamond phi)
    kant_violations: list[dict[str, Any]] = []
    for norm, oblig_f in active_obligations:
        can_logical, _ = _solve_prop_conjunction([oblig_f], var_order)
        can_physical, _ = _solve_prop_conjunction(phys_asts + [oblig_f], var_order)
        if not can_logical or not can_physical:
            kant_violations.append({
                "rule": "KANT_OUGHT_IMPLIES_CAN_VIOLATION",
                "norm_id": norm.norm_id,
                "modality": norm.modality,
                "obligation_formula": oblig_f.pretty(),
                "raw": norm.raw,
                "logically_possible": can_logical,
                "physically_possible": can_physical,
                "detail": (
                    f"Norm '{norm.raw}' violates Kant's principle (O(phi) -> Diamond phi): "
                    + ("logically contradictory" if not can_logical else "impossible under physical/domain constraints")
                ),
            })

    # 3. Pairwise Deontic Conflicts: O(phi) & O(psi) where phi & psi is UNSAT (includes O(p) & F(p) and O(p) & O(!p))
    pairwise_conflicts: list[dict[str, Any]] = []
    num_ob = len(active_obligations)
    for i in range(num_ob):
        n_i, f_i = active_obligations[i]
        for j in range(i + 1, num_ob):
            n_j, f_j = active_obligations[j]
            pair_sat, _ = _solve_prop_conjunction(phys_asts + [f_i, f_j], var_order)
            if not pair_sat:
                pairwise_conflicts.append({
                    "rule": "DEONTIC_OBLIGATION_CONFLICT",
                    "norm_a": n_i.norm_id,
                    "norm_b": n_j.norm_id,
                    "raw_a": n_i.raw,
                    "raw_b": n_j.raw,
                    "detail": f"Conflicting obligations/prohibitions: '{n_i.raw}' and '{n_j.raw}' cannot jointly hold",
                })

    # 4. Joint SDL Axiom D Consistency (Seriality: exists ideal world satisfying all obligations & Gamma_phys)
    all_ob_formulas = [f for _, f in active_obligations]
    joint_ob_sat, base_ideal_world = _solve_prop_conjunction(phys_asts + all_ob_formulas, var_order)

    # Extract Minimal Unsatisfiable Subset (MUS) if jointly unsatisfiable (even if pairwise consistent!)
    mus_conflicts: list[dict[str, Any]] = []
    if not joint_ob_sat and phys_sat and num_ob > 0:
        mus_indices = list(range(num_ob))
        for idx in list(mus_indices):
            trial = [k for k in mus_indices if k != idx]
            sat_trial, _ = _solve_prop_conjunction(phys_asts + [all_ob_formulas[k] for k in trial], var_order)
            if not sat_trial:
                mus_indices = trial
        mus_conflicts.append({
            "rule": "DEONTIC_JOINT_CONFLICT_MUS",
            "norm_ids": [active_obligations[k][0].norm_id for k in mus_indices],
            "raw_norms": [active_obligations[k][0].raw for k in mus_indices],
            "mus_size": len(mus_indices),
            "detail": (
                f"Minimal Unsatisfiable Subset of {len(mus_indices)} obligation(s) violates SDL Axiom D "
                "(no deontically ideal world exists)"
            ),
        })

    # 5. Permission-Obligation Compatibility (KD semantics: P(psi) requires an ideal world satisfying all O & psi)
    permission_conflicts: list[dict[str, Any]] = []
    kd_ideal_worlds: list[dict[str, Any]] = []
    if joint_ob_sat and base_ideal_world is not None:
        kd_ideal_worlds.append({"witness_for": "base_ideal_world", "assignment": base_ideal_world})

    for perm_norm, perm_f in active_permissions:
        # Check if permission is physically possible AND compatible with all active obligations
        perm_sat, perm_world = _solve_prop_conjunction(phys_asts + all_ob_formulas + [perm_f], var_order)
        if not perm_sat:
            permission_conflicts.append({
                "rule": "DEONTIC_PERMISSION_OBLIGATION_CONFLICT",
                "norm_id": perm_norm.norm_id,
                "raw": perm_norm.raw,
                "detail": (
                    f"Permission '{perm_norm.raw}' is incompatible with active obligations/prohibitions "
                    "(no KD ideal world can realize this permission)"
                ),
            })
        elif perm_world is not None:
            kd_ideal_worlds.append({"witness_for": perm_norm.norm_id, "assignment": perm_world})

    # 6. Optional Candidate Scenario Compliance Check
    scenario_report: dict[str, Any] | None = None
    if candidate_scenario is not None:
        breached_obligations: list[dict[str, Any]] = []
        for norm, oblig_f in active_obligations:
            if not _eval_prop_assignment(oblig_f, candidate_scenario):
                breached_obligations.append({
                    "norm_id": norm.norm_id,
                    "modality": norm.modality,
                    "raw": norm.raw,
                })
        phys_violated = [p.pretty() for p in phys_asts if not _eval_prop_assignment(p, candidate_scenario)]
        scenario_report = {
            "compliant": len(breached_obligations) == 0 and len(phys_violated) == 0,
            "breached_obligations": breached_obligations,
            "violated_physical_constraints": phys_violated,
        }

    sdl_consistent = bool(
        phys_sat
        and joint_ob_sat
        and len(kant_violations) == 0
        and len(permission_conflicts) == 0
    )
    hohfeld_symmetric = len(hohfeld_asymmetry_violations) == 0 and len(hohfeld_opposite_violations) == 0
    contract_valid = bool(sdl_consistent and hohfeld_symmetric)

    # Deduplicate witness worlds in the verified KD Kripke model
    seen_worlds: set[tuple[tuple[str, bool], ...]] = set()
    unique_kd_worlds: list[dict[str, Any]] = []
    for w in kd_ideal_worlds:
        key = tuple(sorted(w["assignment"].items()))
        if key not in seen_worlds:
            seen_worlds.add(key)
            unique_kd_worlds.append(w)

    return _finalize_result({
        "ok": True,
        "engine": "sdl_kd_kant_hohfeld_verifier",
        "contract_valid": contract_valid,
        "sdl_consistent": sdl_consistent,
        "kant_ought_implies_can_satisfied": len(kant_violations) == 0,
        "hohfeld_symmetry_satisfied": hohfeld_symmetric,
        "physical_constraints_satisfiable": phys_sat,
        "num_propositions": len(var_order),
        "propositions": var_order,
        "active_obligations_count": len(active_obligations),
        "active_permissions_count": len(active_permissions),
        "inactive_conditional_norms": inactive_conditional_ids,
        "pairwise_conflicts": pairwise_conflicts,
        "mus_conflicts": mus_conflicts,
        "permission_conflicts": permission_conflicts,
        "kant_violations": kant_violations,
        "hohfeld_asymmetry_violations": hohfeld_asymmetry_violations,
        "hohfeld_opposite_violations": hohfeld_opposite_violations,
        "kd_kripke_witness_model": {
            "serial": len(unique_kd_worlds) > 0,
            "ideal_worlds_count": len(unique_kd_worlds),
            "ideal_worlds": unique_kd_worlds[:16],
        }
        if sdl_consistent
        else None,
        "scenario_compliance": scenario_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ---------------------------------------------------------------------------
# SECTION 6: SYMBOLIC FINITE-STATE SMART-CONTRACT & ESCROW REENTRANCY VERIFIER
# ---------------------------------------------------------------------------


def audit_state_machine_reentrancy(
    *,
    pattern: str = "vulnerable_cie",
    initial_deposits: Mapping[str, int] | None = None,
    initial_wallets: Mapping[str, int] | None = None,
    attacker: str = "attacker",
    max_call_depth: int = 2,
    escrow_amount: int = 100,
    include_ctl_verification: bool = True,
) -> dict[str, Any]:
    """Exhaustive finite-state smart-contract & escrow verifier using exact integer arithmetic.

    Supported patterns:
      - `vulnerable_cie`: Checks-Interactions-Effects vault (updates ledger AFTER external transfer;
        vulnerable to reentrancy double-withdraw draining victim funds!).
      - `cei_patched`: Checks-Effects-Interactions vault (zeros ledger BEFORE external transfer;
        immune to reentrancy even when attacker invokes malicious callback!).
      - `reentrancy_guard`: Vault protected by a mutex `nonReentrant` lock (certified 0 exploits!).
      - `escrow_vulnerable`: Multi-party Buyer-Seller-Arbiter escrow whose release/withdraw step
        uses Checks-Interactions-Effects (catches reentrancy theft on escrow payout!).
      - `escrow_cei`: Multi-party Buyer-Seller-Arbiter escrow with full lifecycle
        (`INIT -> FUNDED -> DELIVERED/DISPUTED -> RELEASED/REFUNDED -> SETTLED`) using strict CEI
        (proves balance conservation, solvency, and 0 reentrancy violations across 100% of states!).
    """
    t0 = time.perf_counter()
    valid_patterns = ("vulnerable_cie", "cei_patched", "reentrancy_guard", "escrow_vulnerable", "escrow_cei")
    pat = str(pattern).strip().lower()
    if pat not in valid_patterns:
        raise FormalVerifierValidationError(
            f"Unknown smart-contract pattern {pat!r}; expected one of {list(valid_patterns)}"
        )
    if not isinstance(max_call_depth, int) or max_call_depth < 1 or max_call_depth > MAX_CONTRACT_CALL_DEPTH:
        raise FormalVerifierValidationError(
            f"max_call_depth must be an integer in [1, {MAX_CONTRACT_CALL_DEPTH}]"
        )
    if not isinstance(escrow_amount, int) or escrow_amount <= 0:
        raise FormalVerifierValidationError("escrow_amount must be a positive integer")

    is_escrow = pat.startswith("escrow_")
    use_cei = pat in ("cei_patched", "escrow_cei")
    use_guard = pat == "reentrancy_guard"

    if is_escrow:
        # Multi-party Escrow: buyer funds escrow, seller delivers (or buyer disputes -> arbiter resolves),
        # winner withdraws payout (alongside a second concurrent escrow pool held in the same contract
        # so reentrancy theft drains the other escrow's locked funds!).
        deposits_map: dict[str, int] = (
            {str(k): int(v) for k, v in initial_deposits.items()}
            if initial_deposits is not None
            else {"other_escrow_pool": escrow_amount}
        )
        wallets_map: dict[str, int] = (
            {str(k): int(v) for k, v in initial_wallets.items()}
            if initial_wallets is not None
            else {"buyer": escrow_amount, "seller": 0, "arbiter": 0}
        )
        accounts = sorted(set(deposits_map.keys()) | set(wallets_map.keys()) | {"buyer", "seller", "arbiter"})
        # In escrow mode, attacker defaults to 'seller' (or explicit attacker if in accounts)
        eff_attacker = attacker if attacker in accounts else "seller"
    else:
        deposits_map = (
            {str(k): int(v) for k, v in initial_deposits.items()}
            if initial_deposits is not None
            else {"victim": 100, "attacker": 100}
        )
        wallets_map = (
            {str(k): int(v) for k, v in initial_wallets.items()}
            if initial_wallets is not None
            else {u: 0 for u in deposits_map}
        )
        accounts = sorted(set(deposits_map.keys()) | set(wallets_map.keys()))
        eff_attacker = attacker if attacker in accounts else accounts[0]

    for u in accounts:
        d_val = deposits_map.get(u, 0)
        w_val = wallets_map.get(u, 0)
        if not isinstance(d_val, int) or not isinstance(w_val, int) or d_val < 0 or w_val < 0:
            raise FormalVerifierValidationError(f"Balances for account '{u}' must be non-negative integers")

    acc_idx = {u: i for i, u in enumerate(accounts)}
    n_acc = len(accounts)

    init_ledger = tuple(deposits_map.get(u, 0) for u in accounts)
    init_wallets = tuple(wallets_map.get(u, 0) for u in accounts)
    init_contract_bal = sum(init_ledger)
    initial_escrow_pot = 0
    total_supply = init_contract_bal + sum(init_wallets)

    # Maximum legitimate entitlement each user could ever extract into their external wallet:
    # initial wallet + initial deposit + (escrow_amount if escrow mode and user in {buyer, seller})
    max_entitled = tuple(
        init_wallets[i]
        + init_ledger[i]
        + (escrow_amount if (is_escrow and accounts[i] in ("buyer", "seller")) else 0)
        for i in range(n_acc)
    )

    # Exact state tuple:
    # (phase, contract_bal, escrow_pot, ledger_tuple, wallets_tuple, call_stack, guard_locked, reentrant_entered)
    # Call stack frame: (caller_idx, amt, stage)
    #   stage 0 = checked_before_transfer (vulnerable CIE / guard)
    #   stage 1 = in_external_callback (after transfer, before effect in vulnerable; after effect+transfer in CEI)
    init_phase = "INIT" if is_escrow else "ACTIVE"
    init_state = (init_phase, init_contract_bal, initial_escrow_pot, init_ledger, init_wallets, (), False, False)

    state_to_id: dict[Any, int] = {init_state: 0}
    id_to_state: list[Any] = [init_state]
    parent_edge: dict[int, tuple[int, str]] = {}
    transitions: list[tuple[int, int, str]] = []

    def _next_transitions(st: Any) -> list[tuple[str, Any]]:
        phase, cbal, pot, ledger, wallets, stack, locked, re_flag = st
        out: list[tuple[str, Any]] = []

        # If currently inside an external callback (top of stack has stage == 1)
        if stack:
            caller_i, amt, stage = stack[-1]
            caller_name = accounts[caller_i]
            if stage == 0:
                # Execute external transfer (INTERACTION)
                if cbal >= amt:
                    new_cbal = cbal - amt
                    new_w = list(wallets)
                    new_w[caller_i] += amt
                    new_stack = stack[:-1] + ((caller_i, amt, 1),)
                    out.append((
                        f"external_transfer({caller_name}, {amt})",
                        (phase, new_cbal, pot, ledger, tuple(new_w), new_stack, locked, re_flag),
                    ))
                else:
                    # Transfer reverts due to insufficient contract ETH -> unwind frame
                    new_locked = False if (use_guard and len(stack) == 1) else locked
                    out.append((
                        f"revert_insufficient_balance({caller_name}, {amt})",
                        (phase, cbal, pot, ledger, wallets, stack[:-1], new_locked, re_flag),
                    ))
                return out

            # stage == 1: inside untrusted external callback!
            # Option A: Attacker attempts malicious reentrant call to withdraw()
            if caller_name == eff_attacker and len(stack) < max_call_depth:
                if use_guard and locked:
                    # Reentrancy guard blocks nested call (explicitly modeled as revert -> return)
                    pass
                elif ledger[caller_i] > 0:
                    re_amt = ledger[caller_i]
                    if use_cei:
                        # CEI would already have zeroed ledger[caller_i], so this branch is unreachable in CEI!
                        new_ledger = list(ledger)
                        new_ledger[caller_i] = 0
                        new_stack = stack + ((caller_i, re_amt, 0),)
                        out.append((
                            f"reenter_withdraw_cei({caller_name}, {re_amt})",
                            (phase, cbal, pot, tuple(new_ledger), wallets, new_stack, locked, True),
                        ))
                    else:
                        new_stack = stack + ((caller_i, re_amt, 0),)
                        out.append((
                            f"reenter_withdraw_begin({caller_name}, {re_amt})",
                            (phase, cbal, pot, ledger, wallets, new_stack, locked, True),
                        ))

            # Option B: External callback returns -> execute deferred effect (in CIE) or finish frame (in CEI)
            if use_cei:
                new_locked = False if (use_guard and len(stack) == 1) else locked
                out.append((
                    f"withdraw_return({caller_name})",
                    (phase, cbal, pot, ledger, wallets, stack[:-1], new_locked, re_flag),
                ))
            else:
                # Vulnerable CIE deferred EFFECT: sets ledger[caller_i] = 0 AFTER external transfer!
                new_ledger = list(ledger)
                new_ledger[caller_i] = 0
                new_locked = False if (use_guard and len(stack) == 1) else locked
                out.append((
                    f"withdraw_deferred_effect({caller_name}, set_zero)",
                    (phase, cbal, pot, tuple(new_ledger), wallets, stack[:-1], new_locked, re_flag),
                ))
            return out

        # Quiescent state (call_stack is empty):
        # 1. Escrow lifecycle transitions
        if is_escrow:
            b_i = acc_idx["buyer"]
            s_i = acc_idx["seller"]
            if phase == "INIT" and wallets[b_i] >= escrow_amount:
                nw = list(wallets)
                nw[b_i] -= escrow_amount
                out.append((
                    f"escrow_fund(buyer, {escrow_amount})",
                    ("FUNDED", cbal + escrow_amount, escrow_amount, ledger, tuple(nw), (), False, re_flag),
                ))
            elif phase == "FUNDED":
                out.append((
                    "escrow_deliver(seller)",
                    ("DELIVERED", cbal, pot, ledger, wallets, (), False, re_flag),
                ))
                out.append((
                    "escrow_open_dispute(buyer)",
                    ("DISPUTED", cbal, pot, ledger, wallets, (), False, re_flag),
                ))
            elif phase == "DELIVERED":
                # Buyer approves release -> credits seller ledger from escrow pot
                nl = list(ledger)
                nl[s_i] += pot
                out.append((
                    f"escrow_release_to_seller({pot})",
                    ("RELEASED", cbal, 0, tuple(nl), wallets, (), False, re_flag),
                ))
            elif phase == "DISPUTED":
                # Arbiter resolves either to seller or refund to buyer
                nl_s = list(ledger)
                nl_s[s_i] += pot
                out.append((
                    f"arbiter_award_seller({pot})",
                    ("RELEASED", cbal, 0, tuple(nl_s), wallets, (), False, re_flag),
                ))
                nl_b = list(ledger)
                nl_b[b_i] += pot
                out.append((
                    f"arbiter_refund_buyer({pot})",
                    ("REFUNDED", cbal, 0, tuple(nl_b), wallets, (), False, re_flag),
                ))

        # 2. Withdraw initiation for any account with positive ledger balance (except locked escrow_pool in escrow mode)
        for i, uname in enumerate(accounts):
            if is_escrow and uname == "other_escrow_pool":
                continue
            if ledger[i] > 0:
                amt = ledger[i]
                if use_cei:
                    # CHECK + EFFECT BEFORE INTERACTION!
                    nl = list(ledger)
                    nl[i] = 0
                    out.append((
                        f"withdraw_cei_effect_first({uname}, {amt})",
                        (phase, cbal, pot, tuple(nl), wallets, ((i, amt, 0),), True if use_guard else False, re_flag),
                    ))
                else:
                    # CHECK ONLY (EFFECT DEFERRED UNTIL AFTER EXTERNAL CALL!)
                    out.append((
                        f"withdraw_begin({uname}, {amt})",
                        (phase, cbal, pot, ledger, wallets, ((i, amt, 0),), True if use_guard else False, re_flag),
                    ))

        # Keep quiescent terminal states total with a no-op idle self-loop for CTL Kripke totality
        if not out:
            out.append(("idle_settled", st))
        return out

    q: deque[int] = deque([0])
    while q:
        uid = q.popleft()
        st = id_to_state[uid]
        for act_label, nxt_st in _next_transitions(st):
            vid = state_to_id.get(nxt_st)
            if vid is None:
                if len(id_to_state) >= MAX_CONTRACT_STATES:
                    raise FormalVerifierValidationError(
                        f"Contract state space exceeded cap {MAX_CONTRACT_STATES}",
                        error_code="DOS_LIMIT_EXCEEDED",
                    )
                vid = len(id_to_state)
                state_to_id[nxt_st] = vid
                id_to_state.append(nxt_st)
                parent_edge[vid] = (uid, act_label)
                q.append(vid)
            transitions.append((uid, vid, act_label))

    # Evaluate formal invariants across 100% of reachable states
    conservation_violations: list[int] = []
    nonneg_violations: list[int] = []
    solvency_violations: list[int] = []
    theft_violations: list[int] = []
    reentrant_success_states: list[int] = []

    max_attacker_wallet = 0
    max_stolen_amount = 0
    att_i = acc_idx[eff_attacker]

    for sid, st in enumerate(id_to_state):
        phase, cbal, pot, ledger, wallets, stack, locked, re_flag = st
        cur_supply = cbal + sum(wallets)
        if cur_supply != total_supply:
            conservation_violations.append(sid)
        if cbal < 0 or pot < 0 or any(x < 0 for x in ledger) or any(x < 0 for x in wallets):
            nonneg_violations.append(sid)
        # Quiescent solvency: contract balance must equal pot + sum(user_balances)
        if len(stack) == 0 and cbal != (pot + sum(ledger)):
            solvency_violations.append(sid)
        # Theft / double-withdraw: any account extracting strictly more than max_entitled
        stolen_here = wallets[att_i] - max_entitled[att_i]
        if wallets[att_i] > max_attacker_wallet:
            max_attacker_wallet = wallets[att_i]
        if stolen_here > max_stolen_amount:
            max_stolen_amount = stolen_here
        if any(wallets[i] > max_entitled[i] for i in range(n_acc)):
            theft_violations.append(sid)
        if re_flag:
            reentrant_success_states.append(sid)

    def _trace_to_state(target_id: int) -> list[dict[str, Any]]:
        chain: list[tuple[int, str]] = []
        cur = target_id
        while cur in parent_edge:
            prev_id, act = parent_edge[cur]
            chain.append((cur, act))
            cur = prev_id
        chain.reverse()
        steps: list[dict[str, Any]] = []
        # Step 0: initial state
        p0, cb0, pot0, l0, w0, st0, lk0, _ = id_to_state[0]
        steps.append({
            "step": 0,
            "action": "INITIAL_STATE",
            "phase": p0,
            "contract_balance": cb0,
            "escrow_pot": pot0,
            "ledger": {accounts[i]: l0[i] for i in range(n_acc)},
            "wallets": {accounts[i]: w0[i] for i in range(n_acc)},
            "call_depth": len(st0),
            "guard_locked": lk0,
        })
        for step_num, (sid, act) in enumerate(chain, start=1):
            p, cb, pot_v, led, wal, stk, lk, _ = id_to_state[sid]
            steps.append({
                "step": step_num,
                "action": act,
                "phase": p,
                "contract_balance": cb,
                "escrow_pot": pot_v,
                "ledger": {accounts[i]: led[i] for i in range(n_acc)},
                "wallets": {accounts[i]: wal[i] for i in range(n_acc)},
                "call_depth": len(stk),
                "guard_locked": lk,
            })
        return steps

    # Pick shortest exploit witness (prefer quiescent insolvent/theft state if available, else earliest theft state)
    exploit_trace: list[dict[str, Any]] | None = None
    exploit_target_id: int | None = None
    if solvency_violations:
        # Shortest path to quiescent insolvency + theft
        both = [sid for sid in solvency_violations if sid in set(theft_violations)]
        exploit_target_id = both[0] if both else solvency_violations[0]
    elif theft_violations:
        exploit_target_id = theft_violations[0]
    elif conservation_violations:
        exploit_target_id = conservation_violations[0]

    if exploit_target_id is not None:
        exploit_trace = _trace_to_state(exploit_target_id)

    # Optional direct CTL Kripke verification over the explored contract automaton!
    ctl_report: dict[str, Any] | None = None
    if include_ctl_verification and len(id_to_state) <= MAX_KRIPKE_STATES:
        k_states = [f"cs_{i}" for i in range(len(id_to_state))]
        k_trans = [[f"cs_{u}", f"cs_{v}"] for u, v, _ in transitions]
        cons_set = set(conservation_violations)
        solv_set = set(solvency_violations)
        theft_set = set(theft_violations)
        re_set = set(reentrant_success_states)
        k_labels: dict[str, list[str]] = {}
        for i in range(len(id_to_state)):
            props: list[str] = []
            if i not in cons_set:
                props.append("conserved")
            if i not in solv_set:
                props.append("solvent")
            if i in theft_set:
                props.append("theft")
            if i in re_set:
                props.append("reentered")
            if len(id_to_state[i][5]) == 0:
                props.append("quiescent")
            k_labels[f"cs_{i}"] = props
        k_struct = build_kripke_structure({
            "states": k_states,
            "initial_states": ["cs_0"],
            "transitions": k_trans,
            "labels": k_labels,
        })
        ctl_cons = check_ctl_kripke(k_struct, "AG conserved", include_witness=False)
        ctl_safe = check_ctl_kripke(k_struct, "AG (conserved & solvent & !theft)", include_witness=False)
        ctl_report = {
            "ctl_balance_conservation_holds": ctl_cons["holds"],
            "ctl_full_safety_holds": ctl_safe["holds"],
            "ctl_safety_counterexample": ctl_safe["counterexample"],
        }

    total_violations = (
        len(conservation_violations)
        + len(nonneg_violations)
        + len(solvency_violations)
        + len(theft_violations)
    )
    safe_certified = (total_violations == 0) and (len(reentrant_success_states) == 0)

    return _finalize_result({
        "ok": True,
        "engine": "smart_contract_reentrancy_and_conservation_verifier",
        "pattern": pat,
        "accounts": accounts,
        "attacker": eff_attacker,
        "initial_total_supply": total_supply,
        "initial_contract_balance": init_contract_bal,
        "states_explored": len(id_to_state),
        "transitions_explored": len(transitions),
        "safe_certified": safe_certified,
        "total_violation_states": total_violations,
        "balance_conservation_holds": len(conservation_violations) == 0,
        "non_negative_balances_hold": len(nonneg_violations) == 0,
        "quiescent_solvency_holds": len(solvency_violations) == 0,
        "no_double_withdraw_theft_holds": len(theft_violations) == 0,
        "reentrancy_detected": len(reentrant_success_states) > 0,
        "reentrant_states_count": len(reentrant_success_states),
        "solvency_violation_states_count": len(solvency_violations),
        "theft_violation_states_count": len(theft_violations),
        "attacker_max_wallet": max_attacker_wallet,
        "attacker_entitled_max": max_entitled[att_i],
        "attacker_stolen_amount": max_stolen_amount,
        "exploit_trace": exploit_trace,
        "ctl_verification": ctl_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    })


# ---------------------------------------------------------------------------
# SECTION 7: 14-INVARIANT CERTIFICATION SUITE & SEALED SHA-256 RECEIPT
# ---------------------------------------------------------------------------


def run_canonical_certification_suite() -> dict[str, Any]:
    """Run all 14 real, non-vacuous certification invariants across CTL, LTL, SDL/Kant/Hohfeld,
    and Smart-Contract Reentrancy/Escrow Conservation."""
    t0 = time.perf_counter()
    invariants: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # INV-01: Exact CTL Knaster-Tarski Fixed-Points & All Operators + Dualities
    # -----------------------------------------------------------------------
    k_ops = build_kripke_structure({
        "states": ["s0", "s1", "s2", "s3"],
        "initial_states": ["s0"],
        "transitions": [["s0", "s1"], ["s0", "s2"], ["s1", "s2"], ["s2", "s3"], ["s3", "s3"], ["s1", "s1"]],
        "labels": {"s0": ["p"], "s1": ["p", "q"], "s2": ["q"], "s3": ["r"]},
    })
    dual_checks = [
        ("AX (p | q) <-> !EX !(p | q)", True),
        ("AG (p | q | r) <-> !EF !(p | q | r)", True),
        ("AF r <-> !EG !r", True),
        ("A[p U q] <-> (!E[!q U (!p & !q)] & !EG !q)", True),
        ("EX q", True),
        ("AX q", False),  # Wait: s0 -> s1 (q), s0 -> s2 (q) -> AX q is True! Test AX p (False because s2 lacks p!)
    ]
    dual_checks[-1] = ("AX p", False)
    ctl_op_cases = [
        ("EF r", True),
        ("AF r", False),  # s0 -> s1 -> s1 loop avoids r!
        ("EG p", True),  # s0 -> s1 -> s1 loop stays in p!
        ("AG (p | q | r)", True),
        ("E[p U r]", False),  # s0(p) -> s2(q, not p) -> s3(r), cannot maintain p until r!
        ("E[(p | q) U r]", True),
        ("A[p U q]", True),  # s0(p) -> s1(q) or s2(q)
    ] + dual_checks
    inv01_pass = 0
    for f_str, expected in ctl_op_cases:
        res = check_ctl_kripke(k_ops, f_str)
        if res["ok"] and res["holds"] is expected:
            inv01_pass += 1
    invariants["inv_01_ctl_tarski_fixed_points_and_all_operators_exact"] = inv01_pass == len(ctl_op_cases)
    metrics["ctl_operator_cases"] = f"{inv01_pass}/{len(ctl_op_cases)}"

    # -----------------------------------------------------------------------
    # INV-02: Minimal-Length Finite (AG) & Lasso (AF) Counterexample Traces
    # -----------------------------------------------------------------------
    # Graph has both a length-2 path s0->s_bad and a length-4 path s0->a->b->s_bad; BFS must return length 2!
    k_short = build_kripke_structure({
        "states": ["s0", "a", "b", "s_bad", "loop1", "loop2"],
        "initial_states": ["s0"],
        "transitions": [
            ["s0", "a"], ["a", "b"], ["b", "s_bad"], ["s0", "s_bad"],
            ["s_bad", "s_bad"], ["s0", "loop1"], ["loop1", "loop2"], ["loop2", "loop1"],
        ],
        "labels": {"s0": ["ok"], "a": ["ok"], "b": ["ok"], "s_bad": ["err"], "loop1": ["ok"], "loop2": ["ok"]},
    })
    r_ag = check_ctl_kripke(k_short, "AG !err")
    r_af = check_ctl_kripke(k_short, "AF err")
    ag_ok = (
        (not r_ag["holds"])
        and r_ag["counterexample"] is not None
        and r_ag["counterexample"]["kind"] == "finite_path"
        and r_ag["counterexample"]["path"] == ["s0", "s_bad"]
        and r_ag["counterexample"]["verified"] is True
    )
    af_ok = (
        (not r_af["holds"])
        and r_af["counterexample"] is not None
        and r_af["counterexample"]["kind"] == "lasso"
        and r_af["counterexample"]["prefix"] == ["s0"]
        and r_af["counterexample"]["cycle"] == ["loop1", "loop2"]
        and r_af["counterexample"]["verified"] is True
    )
    invariants["inv_02_ctl_shortest_counterexample_finite_and_lasso"] = bool(ag_ok and af_ok)

    # -----------------------------------------------------------------------
    # INV-03: Peterson 2-Process Mutex (Safety, Starvation-Freedom, Deadlock-Freedom)
    # -----------------------------------------------------------------------
    pet_fair = build_peterson_mutex_kripke(fair_scheduler=True, max_streak=2)
    pet_mutex = check_ctl_kripke(pet_fair, "AG !(crit1 & crit2)")
    pet_starve1 = check_ctl_kripke(pet_fair, "AG (try1 -> AF crit1)")
    pet_starve2 = check_ctl_kripke(pet_fair, "AG (try2 -> AF crit2)")
    pet_deadlock = check_ctl_kripke(pet_fair, "AG EX true")

    # Unfair Peterson still preserves mutual exclusion, but catches starvation lasso!
    pet_unfair = build_peterson_mutex_kripke(fair_scheduler=False)
    pet_unfair_mutex = check_ctl_kripke(pet_unfair, "AG !(crit1 & crit2)")
    pet_unfair_starve = check_ctl_kripke(pet_unfair, "AG (try1 -> AF crit1)")

    # Broken TOCTOU mutex catches exact mutual exclusion violation!
    broken_mx = build_broken_mutex_kripke()
    broken_res = check_ctl_kripke(broken_mx, "AG !(crit1 & crit2)")

    invariants["inv_03_peterson_mutex_safety_liveness_and_deadlock_freedom"] = bool(
        pet_mutex["holds"]
        and pet_starve1["holds"]
        and pet_starve2["holds"]
        and pet_deadlock["holds"]
        and pet_deadlock["deadlock_free"]
        and pet_unfair_mutex["holds"]
        and (not pet_unfair_starve["holds"])
        and pet_unfair_starve["counterexample"] is not None
        and pet_unfair_starve["counterexample"]["kind"] == "lasso"
        and pet_unfair_starve["counterexample"]["verified"] is True
        and (not broken_res["holds"])
        and broken_res["counterexample"] is not None
        and broken_res["counterexample"]["verified"] is True
    )
    metrics["peterson_fair_states"] = pet_fair.num_states
    metrics["peterson_fair_transitions"] = pet_fair.num_transitions
    metrics["peterson_unfair_starve_lasso_len"] = pet_unfair_starve["counterexample"]["length"]
    metrics["broken_mutex_counterexample_len"] = broken_res["counterexample"]["length"]

    # -----------------------------------------------------------------------
    # INV-04: Exact LTL Periodic Lasso Semantics (X, F, G, U, R & Duality)
    # -----------------------------------------------------------------------
    ltl_lasso_cases = [
        ("G !bad", [["req"], ["wait"]], [["grant"], ["idle"]], True),
        ("G !bad", [["req"]], [["ok"], ["bad"]], False),
        ("G (req -> F grant)", [["req"]], [["wait"], ["grant"]], True),
        ("G (req -> F grant)", [["req"]], [["wait"], ["idle"]], False),
        ("X wait", [["init"]], [["wait"], ["done"]], True),
        ("req U grant", [["req"], ["req"]], [["grant"]], True),
        ("req U grant", [["req"]], [["req"]], False),  # strong until fails when grant never occurs!
        ("grant R !abort", [["init"]], [["ok"]], True),  # !abort holds forever -> release holds!
        ("grant R !abort", [["grant"]], [["abort"]], True),  # grant releases !abort at pos 0 (where !abort also holds)!
        ("grant R !abort", [["ok"]], [["abort"]], False),  # abort occurs before grant releases it!
        ("(grant R !abort) <-> !(!grant U abort)", [["ok"], ["grant"]], [["abort"], ["ok"]], True),
        ("F G stable", [["init"], ["unstable"]], [["stable"]], True),
        ("G F ping", [["init"]], [["ping"], ["pong"]], True),
    ]
    ltl_lasso_pass = 0
    for f_str, pref, cyc, expected in ltl_lasso_cases:
        res = evaluate_ltl_on_lasso(f_str, pref, cyc)
        if res["ok"] and res["holds"] is expected:
            ltl_lasso_pass += 1
    invariants["inv_04_ltl_exact_lasso_semantics_all_operators"] = ltl_lasso_pass == len(ltl_lasso_cases)
    metrics["ltl_lasso_cases"] = f"{ltl_lasso_pass}/{len(ltl_lasso_cases)}"

    # -----------------------------------------------------------------------
    # INV-05: Exact LTL GBA Product Model Checking (Safety, Liveness, Response)
    # -----------------------------------------------------------------------
    # Good arbiter: req always leads to grant in 1-2 steps, never bad
    k_good_arb = build_kripke_structure({
        "states": ["idle", "req_s", "grant_s"],
        "initial_states": ["idle"],
        "transitions": [["idle", "idle"], ["idle", "req_s"], ["req_s", "grant_s"], ["grant_s", "idle"]],
        "labels": {"idle": ["ok"], "req_s": ["ok", "req"], "grant_s": ["ok", "grant"]},
    })
    # Buggy arbiter: req_s can loop forever in stall avoiding grant, and has a bad branch
    k_bug_arb = build_kripke_structure({
        "states": ["idle", "req_s", "stall", "grant_s", "bad_s"],
        "initial_states": ["idle"],
        "transitions": [
            ["idle", "req_s"], ["req_s", "grant_s"], ["req_s", "stall"],
            ["stall", "stall"], ["grant_s", "idle"], ["idle", "bad_s"], ["bad_s", "bad_s"],
        ],
        "labels": {
            "idle": ["ok"],
            "req_s": ["ok", "req"],
            "stall": ["ok", "wait"],
            "grant_s": ["ok", "grant"],
            "bad_s": ["bad"],
        },
    })
    r_g_safe = check_ltl_on_kripke(k_good_arb, "G !bad")
    r_g_resp = check_ltl_on_kripke(k_good_arb, "G (req -> F grant)")
    r_b_safe = check_ltl_on_kripke(k_bug_arb, "G !bad")
    r_b_resp = check_ltl_on_kripke(k_bug_arb, "G (req -> F grant)")
    invariants["inv_05_ltl_kripke_model_checking_safety_liveness_response"] = bool(
        r_g_safe["holds"]
        and r_g_resp["holds"]
        and (not r_b_safe["holds"])
        and r_b_safe["counterexample"]["verified"] is True
        and (not r_b_resp["holds"])
        and r_b_resp["counterexample"]["verified"] is True
    )

    # -----------------------------------------------------------------------
    # INV-06: LTL Bounded vs Unbounded Precision (Deep Bug Beyond Bound k)
    # -----------------------------------------------------------------------
    # Chain c0 -> c1 -> c2 -> c3 -> c4 -> c5(bad) -> c5(bad)
    k_chain = build_kripke_structure({
        "states": [f"c{i}" for i in range(6)],
        "initial_states": ["c0"],
        "transitions": [[f"c{i}", f"c{i + 1}"] for i in range(5)] + [["c5", "c5"]],
        "labels": {**{f"c{i}": ["ok"] for i in range(5)}, "c5": ["bad"]},
    })
    r_k3 = check_ltl_on_kripke(k_chain, "G !bad", max_bound=3, strict_bound=True)
    r_k6 = check_ltl_on_kripke(k_chain, "G !bad", max_bound=6, strict_bound=True)
    invariants["inv_06_ltl_bounded_vs_unbounded_precision"] = bool(
        r_k3["holds"] is True
        and r_k3["within_bound_holds"] is True
        and r_k3["unbounded_holds"] is False
        and r_k6["holds"] is False
        and r_k6["counterexample"]["verified"] is True
        and r_k6["counterexample"]["length"] == 6
    )

    # -----------------------------------------------------------------------
    # INV-07: Standard Deontic Logic (SDL / KD) Consistency, Conflicts & MUS
    # -----------------------------------------------------------------------
    sdl_direct = verify_deontic_contract(["O(deliver)", "O(!deliver)"])
    sdl_perm_forb = verify_deontic_contract(["F(double_spend)", "P(double_spend)"])
    sdl_3way = verify_deontic_contract(["O(a)", "O(b)", "O(!(a & b))"])
    sdl_consistent = verify_deontic_contract(
        ["O(deliver)", "F(fraud)", "P(expedite)", "P(!expedite)"],
        physical_constraints=["expedite -> deliver"],
    )
    invariants["inv_07_sdl_deontic_consistency_conflict_and_mus"] = bool(
        (not sdl_direct["sdl_consistent"])
        and len(sdl_direct["pairwise_conflicts"]) >= 1
        and (not sdl_perm_forb["sdl_consistent"])
        and len(sdl_perm_forb["permission_conflicts"]) >= 1
        and (not sdl_3way["sdl_consistent"])
        and len(sdl_3way["pairwise_conflicts"]) == 0  # pairwise consistent!
        and len(sdl_3way["mus_conflicts"]) == 1
        and sdl_3way["mus_conflicts"][0]["mus_size"] == 3
        and sdl_consistent["sdl_consistent"] is True
        and sdl_consistent["kd_kripke_witness_model"]["serial"] is True
        and sdl_consistent["kd_kripke_witness_model"]["ideal_worlds_count"] >= 2
    )

    # -----------------------------------------------------------------------
    # INV-08: Kant's "Ought Implies Can" Impossibility Detection
    # -----------------------------------------------------------------------
    kant_logic = verify_deontic_contract(["O(ship & !ship)"])
    kant_phys = verify_deontic_contract(
        ["O(instant_teleport)"],
        impossible_actions=["instant_teleport"],
    )
    kant_ok = verify_deontic_contract(
        ["O(deliver_within_24h)"],
        physical_constraints=["deliver_within_24h -> courier_available"],
    )
    invariants["inv_08_kant_ought_implies_can_impossibility_detection"] = bool(
        (not kant_logic["kant_ought_implies_can_satisfied"])
        and len(kant_logic["kant_violations"]) == 1
        and (not kant_phys["kant_ought_implies_can_satisfied"])
        and len(kant_phys["kant_violations"]) == 1
        and kant_ok["kant_ought_implies_can_satisfied"] is True
        and kant_ok["sdl_consistent"] is True
    )

    # -----------------------------------------------------------------------
    # INV-09: Hohfeldian Claim-Duty Symmetry & Jural Opposite Contradictions
    # -----------------------------------------------------------------------
    hoh_sym = verify_deontic_contract(
        hohfeld_relations=[
            {"kind": "claim", "holder": "buyer", "counterparty": "seller", "action": "deliver_goods"},
            {"kind": "duty", "holder": "seller", "counterparty": "buyer", "action": "deliver_goods"},
            {"kind": "privilege", "holder": "buyer", "counterparty": "seller", "action": "inspect_goods"},
            {"kind": "no_right", "holder": "seller", "counterparty": "buyer", "action": "inspect_goods"},
        ]
    )
    hoh_asym = verify_deontic_contract(
        hohfeld_relations=[
            {"kind": "claim", "holder": "buyer", "counterparty": "seller", "action": "deliver_goods"},
            # Missing matching Duty(seller, buyer, deliver_goods)!
        ]
    )
    hoh_opp = verify_deontic_contract(
        hohfeld_relations=[
            {"kind": "privilege", "holder": "seller", "counterparty": "buyer", "action": "cancel"},
            {"kind": "no_right", "holder": "buyer", "counterparty": "seller", "action": "cancel"},
            {"kind": "duty", "holder": "seller", "counterparty": "buyer", "action": "!cancel"},
            {"kind": "claim", "holder": "buyer", "counterparty": "seller", "action": "!cancel"},
        ]
    )
    invariants["inv_09_hohfeldian_claim_duty_symmetry_and_opposites"] = bool(
        hoh_sym["hohfeld_symmetry_satisfied"] is True
        and hoh_sym["contract_valid"] is True
        and hoh_asym["hohfeld_symmetry_satisfied"] is False
        and len(hoh_asym["hohfeld_asymmetry_violations"]) == 1
        and hoh_opp["hohfeld_symmetry_satisfied"] is False
        and len(hoh_opp["hohfeld_opposite_violations"]) >= 1
    )

    # -----------------------------------------------------------------------
    # INV-10: Vulnerable Vault & Escrow Reentrancy Double-Withdraw Exploit Discovery
    # -----------------------------------------------------------------------
    vuln_vault = audit_state_machine_reentrancy(pattern="vulnerable_cie")
    vuln_escrow = audit_state_machine_reentrancy(pattern="escrow_vulnerable")
    invariants["inv_10_smart_contract_reentrancy_exploit_discovery"] = bool(
        vuln_vault["balance_conservation_holds"] is True
        and vuln_vault["safe_certified"] is False
        and vuln_vault["reentrancy_detected"] is True
        and vuln_vault["quiescent_solvency_holds"] is False
        and vuln_vault["no_double_withdraw_theft_holds"] is False
        and vuln_vault["attacker_stolen_amount"] == 100
        and vuln_vault["exploit_trace"] is not None
        and len(vuln_vault["exploit_trace"]) >= 4
        and vuln_vault["ctl_verification"]["ctl_full_safety_holds"] is False
        and vuln_escrow["reentrancy_detected"] is True
        and vuln_escrow["attacker_stolen_amount"] == 100
        and vuln_escrow["exploit_trace"] is not None
    )
    metrics["vuln_vault_states"] = vuln_vault["states_explored"]
    metrics["vuln_vault_stolen"] = vuln_vault["attacker_stolen_amount"]
    metrics["vuln_vault_exploit_steps"] = len(vuln_vault["exploit_trace"]) - 1

    # -----------------------------------------------------------------------
    # INV-11: CEI-Patched Vault, Guarded Vault & CEI Escrow: 0 Violations & Conservation
    # -----------------------------------------------------------------------
    cei_vault = audit_state_machine_reentrancy(pattern="cei_patched")
    guard_vault = audit_state_machine_reentrancy(pattern="reentrancy_guard")
    cei_escrow = audit_state_machine_reentrancy(pattern="escrow_cei")
    invariants["inv_11_cei_patched_and_escrow_conservation_zero_violations"] = bool(
        cei_vault["safe_certified"] is True
        and cei_vault["total_violation_states"] == 0
        and cei_vault["balance_conservation_holds"] is True
        and cei_vault["quiescent_solvency_holds"] is True
        and cei_vault["attacker_stolen_amount"] == 0
        and cei_vault["ctl_verification"]["ctl_full_safety_holds"] is True
        and guard_vault["safe_certified"] is True
        and guard_vault["total_violation_states"] == 0
        and cei_escrow["safe_certified"] is True
        and cei_escrow["total_violation_states"] == 0
        and cei_escrow["balance_conservation_holds"] is True
        and cei_escrow["ctl_verification"]["ctl_full_safety_holds"] is True
    )
    metrics["cei_vault_states"] = cei_vault["states_explored"]
    metrics["cei_escrow_states"] = cei_escrow["states_explored"]

    # -----------------------------------------------------------------------
    # INV-12: Fail-Closed Security, Finite JSON, Path Traversal & DoS Guards
    # -----------------------------------------------------------------------
    r_nan = run_tool({"action": "check_ctl_kripke", "params": {"formula": "AG p", "extra": float("nan")}})
    r_null = run_tool({"action": "check_ctl_kripke", "params": {"formula": "AG p\x00"}})
    r_bad_act = run_tool({"action": "nonexistent_action", "params": {}})
    r_bad_path = run_tool({"action": "certify_formal_temporal_suite", "params": {"out_path": "/tmp/escape_mac_hd.json"}})
    r_deep = run_tool({"action": "check_ltl_lasso", "params": {"formula": "(" * 80 + "p" + ")" * 80, "prefix": [], "cycle": [["p"]]}})
    invariants["inv_12_fail_closed_security_finite_json_and_dos_guards"] = bool(
        (not r_nan["ok"])
        and (not r_null["ok"])
        and (not r_bad_act["ok"])
        and (not r_bad_path["ok"])
        and (not r_deep["ok"])
    )

    # -----------------------------------------------------------------------
    # INV-13: OpenAI Tool Schema, Dispatcher & All 5 Actions End-to-End
    # -----------------------------------------------------------------------
    sch = get_openai_tool_schema()
    schema_ok = (
        sch.get("type") == "function"
        and sch["function"]["name"] == TOOL_NAME
        and set(sch["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )
    d1 = dispatch_temporal_ltl_ctl_deontic({"action": "check_ctl_kripke", "params": {"preset": "peterson_fair", "formula": "AG !(crit1 & crit2)"}})
    d2 = dispatch_temporal_ltl_ctl_deontic({"action": "check_ltl_lasso", "params": {"formula": "G (req -> F grant)", "prefix": [["req"]], "cycle": [["grant"]]}})
    d3 = dispatch_temporal_ltl_ctl_deontic({"action": "verify_deontic_contract", "params": {"norms": ["O(pay)", "F(!pay)"]}})
    d4 = dispatch_temporal_ltl_ctl_deontic({"action": "audit_state_machine_reentrancy", "params": {"pattern": "cei_patched"}})
    invariants["inv_13_openai_tool_schema_dispatcher_and_all_5_actions"] = bool(
        schema_ok
        and d1.get("ok") and d1.get("holds") is True
        and d2.get("ok") and d2.get("holds") is True
        and d3.get("ok") and d3.get("sdl_consistent") is True
        and d4.get("ok") and d4.get("safe_certified") is True
    )

    # -----------------------------------------------------------------------
    # INV-14: Owner-Sovereign Policy & Receipt Tamper Resistance
    # -----------------------------------------------------------------------
    dummy_payload = {
        "all_invariants_passed": True,
        "invariants_passed": 10,
        "invariants_total": 10,
        "probe": "tamper_self_test",
    }
    dummy_receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "payload": dummy_payload,
        "payload_sha256": _sha256_canonical(dummy_payload),
    }
    dummy_receipt["receipt_sha256"] = _sha256_canonical(dummy_receipt)
    v_clean = verify_receipt(dummy_receipt)
    tampered = copy.deepcopy(dummy_receipt)
    tampered["payload"]["probe"] = "tampered_value"
    v_tampered = verify_receipt(tampered)
    invariants["inv_14_owner_sovereign_policy_and_receipt_tamper_resistance"] = bool(
        OWNER_SOVEREIGN_POLICY["owner_sovereign_mode"] is True
        and OWNER_SOVEREIGN_POLICY["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_POLICY["zero_mac_hd_writes"] is True
        and OWNER_SOVEREIGN_POLICY["dynamic_code_exec_disabled"] is True
        and v_clean["valid"] is True
        and v_tampered["valid"] is False
    )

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


def certify_formal_temporal_suite(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run full 14-invariant certification suite, seal SHA-256 receipt, and optionally write to disk."""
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


# ---------------------------------------------------------------------------
# SECTION 8: OPENAI TOOL SCHEMA, FAIL-CLOSED DISPATCHER & CLI
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-37F Tool #108 / Super-Engine #62: Formal Temporal Logic (CTL / LTL) "
            "Kripke Model Checker (Knaster-Tarski fixed-points & minimal finite/lasso "
            "counterexample witnesses, Peterson mutex safety/liveness/deadlock proofs, "
            "exact LTL lasso DP & GBA product automaton), Standard Deontic Logic (SDL / KD) "
            "+ Kant's ought-implies-can + Hohfeldian claim-duty symmetry verifier, and "
            "symbolic finite-state smart-contract / escrow reentrancy & balance conservation verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation: `check_ctl_kripke`, `check_ltl_lasso`, "
                        "`verify_deontic_contract`, `audit_state_machine_reentrancy`, "
                        "or `certify_formal_temporal_suite`."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`check_ctl_kripke` -> {kripke | preset ('peterson_fair'|'peterson_unfair'|'broken_mutex'), formula, include_witness}; "
                        "`check_ltl_lasso` -> {formula, prefix, cycle} OR {kripke | preset, formula, max_bound, strict_bound}; "
                        "`verify_deontic_contract` -> {norms, physical_constraints, impossible_actions, active_facts, hohfeld_relations, candidate_scenario}; "
                        "`audit_state_machine_reentrancy` -> {pattern ('vulnerable_cie'|'cei_patched'|'reentrancy_guard'|'escrow_vulnerable'|'escrow_cei'), initial_deposits, initial_wallets, attacker, max_call_depth, escrow_amount, include_ctl_verification}; "
                        "`certify_formal_temporal_suite` -> {out_path}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TEMPORAL_LTL_CTL_DEONTIC_TOOL_SCHEMA = OPENAI_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


def _resolve_kripke_from_params(params: Mapping[str, Any]) -> KripkeStructure:
    preset = params.get("preset")
    if isinstance(preset, str) and preset.strip():
        p_key = preset.strip().lower()
        if p_key in ("peterson", "peterson_fair"):
            return build_peterson_mutex_kripke(fair_scheduler=True)
        if p_key == "peterson_unfair":
            return build_peterson_mutex_kripke(fair_scheduler=False)
        if p_key == "broken_mutex":
            return build_broken_mutex_kripke()
        raise FormalVerifierValidationError(
            f"Unknown Kripke preset {p_key!r}; expected 'peterson_fair', 'peterson_unfair', or 'broken_mutex'"
        )
    k_spec = params.get("kripke", params.get("model"))
    if k_spec is None and "states" in params:
        k_spec = params
    if not isinstance(k_spec, Mapping):
        raise FormalVerifierValidationError("Requires 'kripke' model object or 'preset' name")
    return build_kripke_structure(k_spec)


def dispatch_temporal_ltl_ctl_deontic(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #108 / Super-Engine #62."""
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

        if action == "check_ctl_kripke":
            formula = params.get("formula")
            if formula is None:
                raise FormalVerifierValidationError("Action 'check_ctl_kripke' requires 'formula'")
            kripke = _resolve_kripke_from_params(params)
            res = check_ctl_kripke(
                kripke,
                formula,
                include_witness=bool(params.get("include_witness", True)),
            )
            res["action"] = action
            return _finalize_result(res)

        if action == "check_ltl_lasso":
            formula = params.get("formula")
            if formula is None:
                raise FormalVerifierValidationError("Action 'check_ltl_lasso' requires 'formula'")
            if "cycle" in params:
                k_opt = _resolve_kripke_from_params(params) if ("kripke" in params or "preset" in params) else None
                res = evaluate_ltl_on_lasso(
                    formula,
                    params.get("prefix", []),
                    params["cycle"],
                    kripke=k_opt,
                )
            else:
                kripke = _resolve_kripke_from_params(params)
                res = check_ltl_on_kripke(
                    kripke,
                    formula,
                    max_bound=params.get("max_bound"),
                    strict_bound=bool(params.get("strict_bound", False)),
                )
            res["action"] = action
            return _finalize_result(res)

        if action == "verify_deontic_contract":
            res = verify_deontic_contract(
                norms=params.get("norms", ()),
                physical_constraints=params.get("physical_constraints", ()),
                impossible_actions=params.get("impossible_actions", ()),
                active_facts=params.get("active_facts"),
                hohfeld_relations=params.get("hohfeld_relations", ()),
                candidate_scenario=params.get("candidate_scenario"),
            )
            res["action"] = action
            return _finalize_result(res)

        if action == "audit_state_machine_reentrancy":
            res = audit_state_machine_reentrancy(
                pattern=str(params.get("pattern", "vulnerable_cie")),
                initial_deposits=params.get("initial_deposits"),
                initial_wallets=params.get("initial_wallets"),
                attacker=str(params.get("attacker", "attacker")),
                max_call_depth=int(params.get("max_call_depth", 2)),
                escrow_amount=int(params.get("escrow_amount", 100)),
                include_ctl_verification=bool(params.get("include_ctl_verification", True)),
            )
            res["action"] = action
            return _finalize_result(res)

        if action == "certify_formal_temporal_suite":
            out_path = params.get("out_path")
            receipt = certify_formal_temporal_suite(out_path=out_path)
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
    except FormalVerifierValidationError as exc:
        return _fail(str(exc), action=action, error_code=exc.error_code)
    except Exception as exc:
        return _fail(f"Execution error: {exc}", action=action, error_code="EXECUTION_ERROR")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Standard lab entrypoint for OpenAI function-calling tool invocation."""
    return dispatch_temporal_ltl_ctl_deontic(args)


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
            "Wave-37F Tool #108 / Super-Engine #62: Formal Temporal Logic (CTL / LTL) "
            "Kripke Model Checker, Counterexample Witness Generator & Deontic / "
            "Smart-Contract State-Machine Verifier Super-Engine."
        ),
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run 14-invariant certification suite and seal SHA-256 receipt.",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help=f"Verify SHA-256 integrity of receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Emit OpenAI function-calling schema as JSON.",
    )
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
        receipt = certify_formal_temporal_suite(out_path=args.out)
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
    "OPENAI_TOOL_SCHEMA",
    "TEMPORAL_LTL_CTL_DEONTIC_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "FormalVerifierValidationError",
    "KripkeStructure",
    "build_kripke_structure",
    "CTLFormula",
    "CTLBool",
    "CTLAtom",
    "CTLNot",
    "CTLAnd",
    "CTLOr",
    "CTLImplies",
    "CTLIff",
    "CTLEX",
    "CTLAX",
    "CTLEF",
    "CTLAF",
    "CTLEG",
    "CTLAG",
    "CTLEU",
    "CTLAU",
    "parse_ctl_formula",
    "check_ctl_kripke",
    "build_peterson_mutex_kripke",
    "build_broken_mutex_kripke",
    "LTLFormula",
    "LTLBool",
    "LTLAtom",
    "LTLNot",
    "LTLAnd",
    "LTLOr",
    "LTLImplies",
    "LTLIff",
    "LTLNext",
    "LTLEventually",
    "LTLAlways",
    "LTLUntil",
    "LTLRelease",
    "parse_ltl_formula",
    "evaluate_ltl_on_lasso",
    "check_ltl_on_kripke",
    "PropFormula",
    "parse_prop_formula",
    "verify_deontic_contract",
    "audit_state_machine_reentrancy",
    "run_canonical_certification_suite",
    "certify_formal_temporal_suite",
    "verify_receipt",
    "get_openai_tool_schema",
    "dispatch_temporal_ltl_ctl_deontic",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
