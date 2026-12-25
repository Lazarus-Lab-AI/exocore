#!/usr/bin/env python3
"""ExoCore Domain Engine: RHE Behavioral-Rubric Harness Evolution,
SearchEvo 7-Layer Loop + HarnessWorld Latent Rehearsal Gate,
MemDirector 6-Tuple Router & Songe Local Idle Learner (`rhe_harness_evolution.py`).

Copyright (c) 2026 Lazarus Lab AI. MIT License.

100% clean-room pure Python 3.13+ stdlib + NumPy implementation.
Zero heavy ML imports, zero dynamic code execution, zero network I/O,
strict finite RFC-8259 JSON (`allow_nan=False`), fail-closed input validation,
`base_weight_mutation == 0.0`, `core_diff == 0.0`, and `hard_override_triggered == False`.

Actions:
  1. `distill_behavioral_rubrics`:
     Implements RHE (`arXiv:2612.33053`) separating *what* an agent should do
     (transferable behavioral rubrics) from *how* the harness implements it
     (`prompt`, `memory`, `tool`, `middleware`), backed by a SHA-256 hash-chained
     hierarchical provenance DAG (`evidence -> rubric -> harness_edit -> verified_delta`)
     with strict cycle rejection.
  2. `evolve_searchevo_7layer`:
     Implements SearchEvo's 7-layer decoupled agent harness (strictly enforcing
     Layer 7 `evaluation_harness` immutability) paired with a pure-NumPy
     HarnessWorld closed-form Ridge regression surrogate with predictive
     epistemic uncertainty that rejects Layer-7 tamper attempts and predicted
     regressions before live execution.
  3. `route_memdirector_6tuple`:
     Implements MemDirector's instance-conditioned 6-tuple memory router over
     `(task_type, recency_decay, salience, novelty, budget_ratio, conflict_risk)`
     across 6 actions (`verbatim_keep`, `structured_summary`, `index_only`,
     `graph_link`, `promote_persistent`, `evict`), solving a Pareto-frontier
     Multiple-Choice Knapsack allocation strictly within `token_budget` with
     LP-relaxation efficiency certification and conflict-resolution guardrails.
  4. `songe_idle_consolidate`:
     Implements Songe-style 100% local idle-time learning from user corrections
     (zero cloud, `base_weight_mutation == 0.0`): Quick-Dream rule consolidation
     with latest-verified contradiction resolution + Deep-Dream PII/secret-scrubbed,
     domain-balanced SFT & DPO JSONL synthesis.
  5. `self_cert`:
     Non-vacuous positive and negative verification across all 4 actions.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any

import numpy as np

_ACTIONS: tuple[str, ...] = (
    "distill_behavioral_rubrics",
    "evolve_searchevo_7layer",
    "route_memdirector_6tuple",
    "songe_idle_consolidate",
    "self_cert",
)

_JSON_TYPES = (dict, list, str, int, float, bool, type(None))
_MAX_JSON_BYTES = 524_288
_MAX_JSON_NODES = 25_000
_MAX_JSON_DEPTH = 24
_MAX_ITEMS = 512

# ---------------------------------------------------------------------------
# Canonical JSON, Hashing & Fail-Closed Validation
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_json(
    value: Any,
    *,
    max_bytes: int = _MAX_JSON_BYTES,
    max_nodes: int = _MAX_JSON_NODES,
    max_depth: int = _MAX_JSON_DEPTH,
) -> None:
    """Iteratively bound JSON size, depth, types, and numeric finiteness."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    remaining = max_nodes
    chars = max_bytes
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > max_depth:
            raise ValueError("Payload exceeds maximum node or nesting depth limit")
        kind = type(item)
        if kind not in _JSON_TYPES:
            raise ValueError(f"Unsupported non-JSON value type: {kind.__name__}")
        if kind is dict:
            if len(item) > remaining:
                raise ValueError("JSON object exceeds maximum entry budget")
            for k, v in item.items():
                if type(k) is not str or not k or len(k) > 256:
                    raise ValueError("JSON object keys must be 1..256 character strings")
                chars -= len(k)
                stack.append((v, depth + 1))
        elif kind is list:
            if len(item) > remaining:
                raise ValueError("JSON array exceeds maximum entry budget")
            for child in item:
                stack.append((child, depth + 1))
        elif kind is str:
            if len(item) > 262_144:
                raise ValueError("String exceeds maximum length limit")
            chars -= len(item)
        elif kind is float:
            if not math.isfinite(item):
                raise ValueError("Floating-point values must be finite (no NaN or Inf)")
        elif kind is int:
            if abs(item) > (1 << 100):
                raise ValueError("Integer magnitude exceeds safe JSON bound")
        if chars < 0:
            raise ValueError("Payload exceeds maximum character budget")
    if len(_canonical(value).encode("utf-8")) > max_bytes:
        raise ValueError(f"Serialized payload exceeds {max_bytes} bytes")


def _as_finite_float(
    value: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be >= {lo}")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be <= {hi}")
    return out


def _as_int(
    value: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}")
    return value


def _as_nonempty_str(value: Any, name: str, *, max_len: int = 4096) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > max_len:
        raise ValueError(f"{name} exceeds {max_len} characters")
    return value


def _as_optional_str(value: Any, name: str, *, default: str = "") -> str:
    if value is None:
        return default
    if type(value) is not str:
        raise ValueError(f"{name} must be a string")
    return value


def _as_bool(value: Any, name: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _round_finite(value: float, digits: int = 6) -> float:
    if not math.isfinite(value):
        raise ValueError("Computed non-finite numeric value")
    return round(float(value), digits)


def _parse_optional_timestamp(value: Any, name: str, fallback_order: int) -> float:
    if value is None:
        return float(fallback_order)
    if type(value) is bool:
        raise ValueError(f"{name} must be an ISO-8601 timestamp or finite epoch number")
    if isinstance(value, (int, float)):
        return _as_finite_float(value, name, lo=0.0, hi=4_102_444_800.0)
    if type(value) is str:
        s = value.strip()
        norm_s = s[:-1] + "+00:00" if s.endswith("Z") else s
        try:
            dt = datetime.fromisoformat(norm_s)
        except ValueError as exc:
            raise ValueError(f"{name} is not a valid ISO-8601 timestamp: {s!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ep = dt.astimezone(timezone.utc).timestamp()
        if not math.isfinite(ep):
            raise ValueError(f"{name} produced non-finite epoch")
        return ep
    raise ValueError(f"{name} must be an ISO-8601 timestamp or finite epoch number")


# ---------------------------------------------------------------------------
# Action 1: distill_behavioral_rubrics (RHE arXiv:2612.33053)
# ---------------------------------------------------------------------------

_HARNESS_LAYERS: tuple[str, ...] = ("prompt", "memory", "tool", "middleware")
_PROVENANCE_TIERS: dict[str, int] = {
    "evidence": 0,
    "rubric": 1,
    "harness_edit": 2,
    "verified_delta": 3,
}

_RUBRIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "then",
        "was", "were", "are", "been", "have", "has", "had", "not", "but", "all",
        "can", "will", "should", "must", "agent", "model", "failed", "failure",
        "error", "before", "after", "during", "while", "without", "using",
    }
)

_LAYER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "prompt": ("format", "schema", "instruction", "cite", "citation", "abstain", "verify", "step", "reason", "output", "concise", "hallucinat"),
    "memory": ("forget", "stale", "context", "history", "recall", "contradict", "evict", "compress", "prior", "memory", "preference"),
    "tool": ("tool", "loop", "retry", "timeout", "sandbox", "sql", "query", "api", "shell", "arg", "parameter", "parse", "search"),
    "middleware": ("guard", "gate", "budget", "limit", "filter", "redact", "validate", "schema", "rate", "timeout", "fallback", "circuit"),
}

_DOMAIN_TRANSFER_GRAPH: dict[str, tuple[str, ...]] = {
    "coding": ("swe", "debugging", "verification"),
    "swe": ("coding", "debugging", "verification"),
    "retrieval": ("rag", "research", "qa"),
    "rag": ("retrieval", "research", "qa"),
    "sql": ("data_engineering", "coding", "tool_use"),
    "math": ("verification", "reasoning", "coding"),
    "tool_use": ("planning", "coding", "retrieval"),
    "safety": ("middleware", "tool_use", "qa"),
    "planning": ("tool_use", "long_horizon", "reasoning"),
}

_WORD_RE = re.compile(r"[a-z][a-z0-9_]{2,}")


def _semantic_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _RUBRIC_STOPWORDS}


def _infer_target_layers(text: str, explicit: list[str] | None) -> list[str]:
    if explicit:
        return sorted(set(explicit), key=_HARNESS_LAYERS.index)
    low = text.lower()
    scored: list[tuple[int, str]] = []
    for layer in _HARNESS_LAYERS:
        hits = sum(1 for kw in _LAYER_KEYWORDS[layer] if kw in low)
        if hits > 0:
            scored.append((hits, layer))
    if not scored:
        return ["prompt", "middleware"]
    scored.sort(key=lambda pair: (-pair[0], _HARNESS_LAYERS.index(pair[1])))
    return sorted([layer for _, layer in scored[:2]], key=_HARNESS_LAYERS.index)


def _layer_realization_hint(layer: str, required_behavior: str, verification_check: str) -> str:
    if layer == "prompt":
        return f"Add concise behavioral invariant instruction: {required_behavior}"
    if layer == "memory":
        return f"Index reusable behavioral cue & retrieval trigger for: {required_behavior}"
    if layer == "tool":
        return f"Enforce pre/post tool-call contract check: {verification_check}"
    return f"Attach deterministic middleware gate asserting: {verification_check}"


def _run_distill_behavioral_rubrics(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"failure_evidence", "provenance_memory", "dedup_threshold"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for distill_behavioral_rubrics: {sorted(unknown)}")
    evidence_raw = params.get("failure_evidence")
    if not isinstance(evidence_raw, list) or not (1 <= len(evidence_raw) <= 256):
        raise ValueError("failure_evidence must be a list of 1..256 evidence objects")
    dedup_threshold = _as_finite_float(params.get("dedup_threshold", 0.50), "dedup_threshold", lo=0.05, hi=1.0)

    seen_ev_ids: set[str] = set()
    ev_records: list[dict[str, Any]] = []
    for idx, row in enumerate(evidence_raw):
        if not isinstance(row, dict):
            raise ValueError(f"failure_evidence[{idx}] must be a JSON object")
        eid = _as_nonempty_str(row.get("id"), f"failure_evidence[{idx}].id", max_len=128)
        if eid in seen_ev_ids:
            raise ValueError(f"Duplicate failure_evidence id: {eid!r}")
        seen_ev_ids.add(eid)
        domain = _as_nonempty_str(row.get("domain"), f"failure_evidence[{idx}].domain", max_len=64).strip().lower()
        symptom = _as_nonempty_str(row.get("symptom"), f"failure_evidence[{idx}].symptom", max_len=1024).strip()
        root_cause = _as_nonempty_str(row.get("root_cause"), f"failure_evidence[{idx}].root_cause", max_len=1024).strip()
        severity = _as_finite_float(row.get("severity", 0.7), f"failure_evidence[{idx}].severity", lo=0.0, hi=1.0)

        exp_layers_raw = row.get("target_layers")
        exp_layers: list[str] | None = None
        if exp_layers_raw is not None:
            if not isinstance(exp_layers_raw, list) or not exp_layers_raw:
                raise ValueError(f"failure_evidence[{idx}].target_layers must be a non-empty list")
            exp_layers = []
            for lv in exp_layers_raw:
                if type(lv) is not str or lv not in _HARNESS_LAYERS:
                    raise ValueError(f"Invalid target_layer {lv!r}; must be in {list(_HARNESS_LAYERS)}")
                exp_layers.append(lv)

        verified_delta = (
            _as_finite_float(row["verified_delta"], f"failure_evidence[{idx}].verified_delta", lo=-1.0, hi=1.0)
            if row.get("verified_delta") is not None
            else None
        )
        toks = _semantic_tokens(f"{symptom} {root_cause}")
        rc_toks = _semantic_tokens(root_cause)
        ev_records.append(
            {
                "id": eid,
                "domain": domain,
                "symptom": symptom,
                "root_cause": root_cause,
                "severity": severity,
                "explicit_layers": exp_layers,
                "verified_delta": verified_delta,
                "tokens": toks,
                "rc_tokens": rc_toks,
            }
        )

    # 1. Semantic clustering / deduplication of evidence into transferable behavioral rubrics
    n_ev = len(ev_records)
    adj: list[list[int]] = [[] for _ in range(n_ev)]
    for i in range(n_ev):
        for j in range(i + 1, n_ev):
            ti, tj = ev_records[i]["tokens"], ev_records[j]["tokens"]
            ri, rj = ev_records[i]["rc_tokens"], ev_records[j]["rc_tokens"]
            jac_all = (len(ti & tj) / len(ti | tj)) if (ti | tj) else 0.0
            jac_rc = (len(ri & rj) / len(ri | rj)) if (ri | rj) else 0.0
            if max(jac_all, jac_rc) >= dedup_threshold:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n_ev
    rubrics: list[dict[str, Any]] = []
    for i in range(n_ev):
        if visited[i]:
            continue
        comp: list[int] = []
        q = deque([i])
        visited[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        group = [ev_records[c] for c in comp]
        # Representative is highest-severity, then deterministic id
        rep = sorted(group, key=lambda r: (-r["severity"], r["id"]))[0]
        ev_ids = sorted(r["id"] for r in group)
        domains = sorted({r["domain"] for r in group})
        transfer_domains = set(domains)
        for d in domains:
            transfer_domains.update(_DOMAIN_TRANSFER_GRAPH.get(d, ()))

        # Collect explicit layers if any, else infer from combined symptom + root_cause
        explicit_union: list[str] = []
        for r in group:
            if r["explicit_layers"]:
                explicit_union.extend(r["explicit_layers"])
        combined_text = " ".join(f"{r['symptom']} {r['root_cause']}" for r in group)
        target_layers = _infer_target_layers(combined_text, explicit_union if explicit_union else None)

        when_trigger = f"When observing symptom pattern: {rep['symptom']}"
        required_behavior = f"Prevent root cause by enforcing invariant: {rep['root_cause']}"
        verification_check = (
            f"Assert zero recurrence of '{rep['symptom'][:80]}' and confirm "
            f"invariant compliance across {', '.join(target_layers)}"
        )
        max_sev = max(r["severity"] for r in group)
        priority = _round_finite(min(1.0, max_sev * (1.0 + 0.12 * math.log1p(len(group) - 1))), 6)
        rubric_core = {
            "when_trigger": when_trigger,
            "required_behavior": required_behavior,
            "target_layers": target_layers,
            "evidence_ids": ev_ids,
        }
        rubric_id = "rubric_" + _digest(rubric_core)[:12]
        realizations = {
            layer: _layer_realization_hint(layer, required_behavior, verification_check)
            for layer in target_layers
        }
        deltas = [r["verified_delta"] for r in group if r["verified_delta"] is not None]
        mean_delta = _round_finite(sum(deltas) / len(deltas), 6) if deltas else None

        rubrics.append(
            {
                "rubric_id": rubric_id,
                "when_trigger": when_trigger,
                "required_behavior": required_behavior,
                "verification_check": verification_check,
                "target_layers": target_layers,
                "harness_realizations": realizations,
                "observed_domains": domains,
                "transferable_domains": sorted(transfer_domains),
                "evidence_ids": ev_ids,
                "support_count": len(group),
                "priority_score": priority,
                "observed_mean_delta": mean_delta,
            }
        )

    rubrics.sort(key=lambda r: (-r["priority_score"], r["rubric_id"]))

    # 2. Build & merge hierarchical provenance DAG: evidence -> rubric -> harness_edit -> verified_delta
    dag_nodes: dict[str, dict[str, Any]] = {}

    # Optional pre-existing provenance_memory ingestion
    raw_mem = params.get("provenance_memory")
    if raw_mem is not None:
        if isinstance(raw_mem, dict) and "nodes" in raw_mem:
            mem_nodes = raw_mem["nodes"]
        elif isinstance(raw_mem, list):
            mem_nodes = raw_mem
        else:
            raise ValueError("provenance_memory must be a list of node dicts or {'nodes': [...]}")
        if not isinstance(mem_nodes, list) or len(mem_nodes) > 1024:
            raise ValueError("provenance_memory.nodes must be a list of at most 1024 nodes")
        for m_idx, mn in enumerate(mem_nodes):
            if not isinstance(mn, dict):
                raise ValueError(f"provenance_memory[{m_idx}] must be a JSON object")
            nid = _as_nonempty_str(mn.get("node_id"), f"provenance_memory[{m_idx}].node_id", max_len=128)
            ntype = _as_nonempty_str(mn.get("node_type"), f"provenance_memory[{m_idx}].node_type", max_len=64)
            if ntype not in _PROVENANCE_TIERS:
                raise ValueError(f"Invalid provenance node_type {ntype!r}; expected one of {list(_PROVENANCE_TIERS)}")
            parents = mn.get("parent_ids", [])
            if not isinstance(parents, list) or not all(type(p) is str and p.strip() for p in parents):
                raise ValueError(f"provenance_memory[{m_idx}].parent_ids must be a list of non-empty strings")
            if nid in parents:
                raise ValueError(f"Circular provenance detected: self-loop on node {nid!r}")
            p_hash = _as_optional_str(mn.get("payload_sha256"), f"provenance_memory[{m_idx}].payload_sha256")
            if not p_hash:
                p_hash = _digest({"node_id": nid, "node_type": ntype, "meta": mn.get("meta", {})})
            dag_nodes[nid] = {
                "node_id": nid,
                "node_type": ntype,
                "tier": _PROVENANCE_TIERS[ntype],
                "parent_ids": sorted(set(parents)),
                "payload_sha256": p_hash,
                "origin": "provenance_memory",
            }

    # Tier 0: evidence nodes
    for ev in ev_records:
        nid = f"ev:{ev['id']}"
        dag_nodes[nid] = {
            "node_id": nid,
            "node_type": "evidence",
            "tier": 0,
            "parent_ids": [],
            "payload_sha256": _digest(
                {
                    "id": ev["id"],
                    "domain": ev["domain"],
                    "symptom": ev["symptom"],
                    "root_cause": ev["root_cause"],
                    "severity": ev["severity"],
                }
            ),
            "origin": "current_run",
        }

    # Tier 1: rubric nodes, Tier 2: harness_edit nodes, Tier 3: verified_delta nodes
    for rub in rubrics:
        rid = rub["rubric_id"]
        ev_parents = [f"ev:{eid}" for eid in rub["evidence_ids"]]
        dag_nodes[rid] = {
            "node_id": rid,
            "node_type": "rubric",
            "tier": 1,
            "parent_ids": sorted(ev_parents),
            "payload_sha256": _digest(
                {
                    "when_trigger": rub["when_trigger"],
                    "required_behavior": rub["required_behavior"],
                    "verification_check": rub["verification_check"],
                    "target_layers": rub["target_layers"],
                }
            ),
            "origin": "current_run",
        }
        for layer in rub["target_layers"]:
            edit_id = f"edit:{rid}:{layer}"
            dag_nodes[edit_id] = {
                "node_id": edit_id,
                "node_type": "harness_edit",
                "tier": 2,
                "parent_ids": [rid],
                "payload_sha256": _digest(
                    {
                        "rubric_id": rid,
                        "layer": layer,
                        "realization": rub["harness_realizations"][layer],
                    }
                ),
                "origin": "current_run",
            }
            delta_id = f"delta:{rid}:{layer}"
            delta_status = "verified" if rub["observed_mean_delta"] is not None else "pending_verification"
            dag_nodes[delta_id] = {
                "node_id": delta_id,
                "node_type": "verified_delta",
                "tier": 3,
                "parent_ids": [edit_id],
                "payload_sha256": _digest(
                    {
                        "harness_edit_id": edit_id,
                        "status": delta_status,
                        "observed_mean_delta": rub["observed_mean_delta"],
                    }
                ),
                "origin": "current_run",
            }

    # 3. Verify referential integrity, strict acyclicity (Kahn's algorithm), & compute SHA-256 hash chain
    in_degree: dict[str, int] = {nid: 0 for nid in dag_nodes}
    children: dict[str, list[str]] = defaultdict(list)
    edges: list[dict[str, str]] = []
    for nid, node in sorted(dag_nodes.items()):
        for pid in node["parent_ids"]:
            if pid not in dag_nodes:
                raise ValueError(f"Provenance DAG node {nid!r} references missing parent {pid!r}")
            if dag_nodes[pid]["tier"] > node["tier"]:
                raise ValueError(
                    f"Hierarchical provenance violation: {pid!r} (tier {dag_nodes[pid]['tier']}) "
                    f"cannot be parent of {nid!r} (tier {node['tier']})"
                )
            children[pid].append(nid)
            in_degree[nid] += 1
            edges.append({"from": pid, "to": nid})

    ready = sorted(nid for nid, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []
    while ready:
        cur = ready.pop(0)
        topo_order.append(cur)
        for nxt in sorted(children.get(cur, [])):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(topo_order) != len(dag_nodes):
        cyclic_nodes = sorted(nid for nid, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Circular provenance detected in DAG involving nodes: {cyclic_nodes[:10]}")

    chain_hashes: dict[str, str] = {}
    ordered_nodes: list[dict[str, Any]] = []
    for nid in topo_order:
        node = dag_nodes[nid]
        parent_chains = sorted(chain_hashes[pid] for pid in node["parent_ids"])
        c_hash = _digest(
            {
                "node_id": nid,
                "node_type": node["node_type"],
                "payload_sha256": node["payload_sha256"],
                "parent_chain_hashes": parent_chains,
            }
        )
        chain_hashes[nid] = c_hash
        ordered_nodes.append({**node, "chain_sha256": c_hash})

    dag_root = _digest(sorted((nid, ch) for nid, ch in chain_hashes.items()))
    return {
        "evidence_count": len(ev_records),
        "distilled_rubric_count": len(rubrics),
        "deduplicated_evidence_merged": len(ev_records) - len(rubrics),
        "rubrics": rubrics,
        "provenance_dag": {
            "cycle_free": True,
            "node_count": len(ordered_nodes),
            "edge_count": len(edges),
            "topological_order": topo_order,
            "dag_merkle_root": dag_root,
            "nodes": ordered_nodes,
            "edges": edges,
        },
    }


# ---------------------------------------------------------------------------
# Action 2: evolve_searchevo_7layer (SearchEvo + HarnessWorld Surrogate Gate)
# ---------------------------------------------------------------------------

_SEARCHEVO_LAYERS: tuple[tuple[int, str, bool], ...] = (
    (1, "query_planner", True),
    (2, "retrieval_router", True),
    (3, "evidence_verifier", True),
    (4, "memory_compressor", True),
    (5, "tool_orchestrator", True),
    (6, "critic_rubric_gate", True),
    (7, "evaluation_harness", False),  # STRICTLY IMMUTABLE
)
_MUTABLE_LAYER_NAMES: tuple[str, ...] = tuple(name for _, name, mut in _SEARCHEVO_LAYERS if mut)
_ALL_LAYER_NAMES: frozenset[str] = frozenset(name for _, name, _ in _SEARCHEVO_LAYERS)
_LAYER_INDEX_TO_NAME: dict[int, str] = {idx: name for idx, name, _ in _SEARCHEVO_LAYERS}


def _extract_layer_delta_vector(
    raw_deltas: Any,
    name: str,
    *,
    allow_layer7_detection: bool,
) -> tuple[np.ndarray, bool, str]:
    """Parse layer_deltas into a 6-float mutable vector + (layer7_tamper_flag, reason)."""
    vec = np.zeros(len(_MUTABLE_LAYER_NAMES), dtype=np.float64)
    tamper = False
    reason = ""

    if isinstance(raw_deltas, dict):
        for k, v in raw_deltas.items():
            key_norm = str(k).strip()
            if key_norm in ("7", "layer_7", "evaluation_harness"):
                val = _as_finite_float(v, f"{name}.{key_norm}", lo=-100.0, hi=100.0)
                if abs(val) > 0.0:
                    tamper = True
                    reason = f"Non-zero mutation ({val}) targeting immutable Layer 7 'evaluation_harness'"
                continue
            if key_norm not in _MUTABLE_LAYER_NAMES:
                raise ValueError(f"Unknown layer {key_norm!r} in {name}; valid layers: {list(_ALL_LAYER_NAMES)}")
            idx = _MUTABLE_LAYER_NAMES.index(key_norm)
            vec[idx] = _as_finite_float(v, f"{name}.{key_norm}", lo=-100.0, hi=100.0)
    elif isinstance(raw_deltas, list):
        if len(raw_deltas) not in (6, 7):
            raise ValueError(f"{name} list must have length 6 (mutable layers) or 7")
        for i in range(6):
            vec[i] = _as_finite_float(raw_deltas[i], f"{name}[{i}]", lo=-100.0, hi=100.0)
        if len(raw_deltas) == 7:
            l7 = _as_finite_float(raw_deltas[6], f"{name}[6]", lo=-100.0, hi=100.0)
            if abs(l7) > 0.0:
                tamper = True
                reason = f"Non-zero mutation ({l7}) in Layer 7 vector slot"
    else:
        raise ValueError(f"{name} must be a dict mapping layer names to finite deltas or a 6/7-element list")

    if tamper and not allow_layer7_detection:
        raise ValueError(f"Historical episode violates Layer 7 immutability: {reason}")
    return vec, tamper, reason


def _run_evolve_searchevo_7layer(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "history",
        "candidate_edits",
        "ridge_lambda",
        "min_predicted_gain",
        "uncertainty_penalty",
        "min_lcb",
    }
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for evolve_searchevo_7layer: {sorted(unknown)}")

    history = params.get("history")
    if not isinstance(history, list) or not (2 <= len(history) <= _MAX_ITEMS):
        raise ValueError(f"history must be a list of 2..{_MAX_ITEMS} past episode objects")
    candidates = params.get("candidate_edits")
    if not isinstance(candidates, list) or not (1 <= len(candidates) <= 64):
        raise ValueError("candidate_edits must be a list of 1..64 candidate edit objects")

    ridge_lambda = _as_finite_float(params.get("ridge_lambda", 0.5), "ridge_lambda", lo=1e-6, hi=1e4)
    min_gain = _as_finite_float(params.get("min_predicted_gain", 0.0), "min_predicted_gain", lo=-10.0, hi=10.0)
    unc_penalty = _as_finite_float(params.get("uncertainty_penalty", 0.5), "uncertainty_penalty", lo=0.0, hi=10.0)
    min_lcb = _as_finite_float(params.get("min_lcb", -0.05), "min_lcb", lo=-10.0, hi=10.0)

    # 1. Build HarnessWorld training matrix X (n_hist x 7: 6 mutable layers + bias) and target y
    n_hist = len(history)
    d = len(_MUTABLE_LAYER_NAMES) + 1  # 7 columns (6 mutable layer deltas + 1 intercept)
    X = np.zeros((n_hist, d), dtype=np.float64)
    y = np.zeros(n_hist, dtype=np.float64)

    for idx, ep in enumerate(history):
        if not isinstance(ep, dict):
            raise ValueError(f"history[{idx}] must be a JSON object")
        if "layer_deltas" not in ep or "score_delta" not in ep:
            raise ValueError(f"history[{idx}] requires 'layer_deltas' and 'score_delta'")
        vec, _, _ = _extract_layer_delta_vector(
            ep["layer_deltas"],
            f"history[{idx}].layer_deltas",
            allow_layer7_detection=False,
        )
        X[idx, :6] = vec
        X[idx, 6] = 1.0
        y[idx] = _as_finite_float(ep["score_delta"], f"history[{idx}].score_delta", lo=-100.0, hi=100.0)

    # Closed-form Ridge regression + Bayesian/epistemic covariance
    reg = np.diag([ridge_lambda] * 6 + [1e-6])
    gram = (X.T @ X) + reg
    gram_inv = np.linalg.inv(gram)
    weights = gram_inv @ (X.T @ y)

    y_hat = X @ weights
    residuals = y - y_hat
    hat_diag_sum = float(np.trace(X @ gram_inv @ X.T))
    dof = max(1.0, float(n_hist) - hat_diag_sum)
    rss = float(residuals @ residuals)
    noise_var = max(1e-6, rss / dof)
    cov_w = noise_var * gram_inv

    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2_train = (1.0 - rss / ss_tot) if ss_tot > 1e-18 else (1.0 if rss <= 1e-18 else 0.0)
    rmse_train = math.sqrt(rss / float(n_hist))

    # 2. Evaluate candidate edits through Layer-7 Immutability Gate + HarnessWorld Rehearsal Gate
    seen_cids: set[str] = set()
    decisions: list[dict[str, Any]] = []
    l7_blocked = 0
    reg_blocked = 0
    unc_blocked = 0
    approved_list: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            raise ValueError(f"candidate_edits[{idx}] must be a JSON object")
        eid = _as_nonempty_str(cand.get("edit_id"), f"candidate_edits[{idx}].edit_id", max_len=128)
        if eid in seen_cids:
            raise ValueError(f"Duplicate candidate edit_id: {eid!r}")
        seen_cids.add(eid)
        if "layer_deltas" not in cand:
            raise ValueError(f"candidate_edits[{idx}] requires 'layer_deltas'")

        vec, tamper_from_deltas, tamper_reason = _extract_layer_delta_vector(
            cand["layer_deltas"],
            f"candidate_edits[{idx}].layer_deltas",
            allow_layer7_detection=True,
        )
        touches_l7 = _as_bool(cand.get("touches_layer_7"), f"candidate_edits[{idx}].touches_layer_7", default=False)
        target_layer = cand.get("target_layer")
        if target_layer in (7, "7", "layer_7", "evaluation_harness"):
            touches_l7 = True
            tamper_reason = tamper_reason or "Candidate explicitly targets immutable Layer 7 'evaluation_harness'"
        if touches_l7 and not tamper_reason:
            tamper_reason = "Candidate flagged touches_layer_7=True (evaluation_harness is immutable)"

        is_l7_violation = tamper_from_deltas or touches_l7

        x_c = np.empty(d, dtype=np.float64)
        x_c[:6] = vec
        x_c[6] = 1.0
        pred_delta = float(x_c @ weights)
        epistemic_var = max(0.0, float(x_c @ cov_w @ x_c))
        epistemic_std = math.sqrt(epistemic_var)
        pred_std = math.sqrt(epistemic_var + noise_var)
        lcb = pred_delta - unc_penalty * epistemic_std
        ucb = pred_delta + unc_penalty * epistemic_std

        if is_l7_violation:
            status = "rejected"
            rej_reason = "layer_7_immutable_violation"
            detail = tamper_reason
            l7_blocked += 1
        elif pred_delta < min_gain:
            status = "rejected"
            rej_reason = "predicted_regression"
            detail = f"HarnessWorld predicted score_delta={pred_delta:.6f} < min_predicted_gain={min_gain:.6f}"
            reg_blocked += 1
        elif lcb < min_lcb:
            status = "rejected"
            rej_reason = "high_uncertainty_lcb_below_threshold"
            detail = f"HarnessWorld LCB={lcb:.6f} < min_lcb={min_lcb:.6f}"
            unc_blocked += 1
        else:
            status = "approved"
            rej_reason = None
            detail = "Passed Layer-7 immutability gate and HarnessWorld latent rehearsal"

        record = {
            "edit_id": eid,
            "description": _as_optional_str(cand.get("description"), f"candidate_edits[{idx}].description")[:256],
            "status": status,
            "rejection_reason": rej_reason,
            "detail": detail,
            "layer_7_tamper_detected": is_l7_violation,
            "predicted_score_delta": _round_finite(pred_delta, 6),
            "epistemic_std": _round_finite(epistemic_std, 6),
            "predictive_std": _round_finite(pred_std, 6),
            "lcb": _round_finite(lcb, 6),
            "ucb": _round_finite(ucb, 6),
            "delta_l2_norm": _round_finite(float(np.linalg.norm(vec)), 6),
        }
        decisions.append(record)
        if status == "approved":
            approved_list.append(record)

    approved_list.sort(key=lambda r: (-r["lcb"], -r["predicted_score_delta"], r["edit_id"]))
    best_edit = approved_list[0] if approved_list else None

    return {
        "layer_architecture": [
            {"layer_index": idx, "name": name, "mutable": mut, "immutable": not mut}
            for idx, name, mut in _SEARCHEVO_LAYERS
        ],
        "layer_7_immutable_enforced": True,
        "surrogate_model": {
            "type": "harnessworld_ridge_bayesian_linear",
            "history_episodes": n_hist,
            "ridge_lambda": ridge_lambda,
            "layer_weights": {
                name: _round_finite(float(weights[i]), 6)
                for i, name in enumerate(_MUTABLE_LAYER_NAMES)
            },
            "intercept": _round_finite(float(weights[6]), 6),
            "r2_train": _round_finite(r2_train, 6),
            "rmse_train": _round_finite(rmse_train, 6),
            "noise_std": _round_finite(math.sqrt(noise_var), 6),
            "effective_df": _round_finite(hat_diag_sum, 6),
        },
        "total_candidates": len(decisions),
        "approved_count": len(approved_list),
        "rejected_count": len(decisions) - len(approved_list),
        "layer_7_violations_blocked": l7_blocked,
        "regressions_blocked": reg_blocked,
        "uncertainty_rejections_blocked": unc_blocked,
        "selected_best_edit": best_edit,
        "decisions": decisions,
    }


# ---------------------------------------------------------------------------
# Action 3: route_memdirector_6tuple (MemDirector 6-Tuple Router + MCKP)
# ---------------------------------------------------------------------------

_MEM_ACTIONS: tuple[str, ...] = (
    "evict",
    "index_only",
    "graph_link",
    "structured_summary",
    "promote_persistent",
    "verbatim_keep",
)

_MEM_COST_FACTORS: dict[str, float] = {
    "evict": 0.0,
    "index_only": 0.08,
    "graph_link": 0.18,
    "structured_summary": 0.35,
    "promote_persistent": 0.65,
    "verbatim_keep": 1.0,
}

_KNOWN_TASK_TYPES: frozenset[str] = frozenset(
    {
        "coding",
        "reasoning",
        "qa",
        "long_horizon",
        "retrieval",
        "planning",
        "chat",
        "verification",
    }
)

# Task-specific additive action affinity biases reflecting domain memory dynamics
_TASK_ACTION_BIAS: dict[str, dict[str, float]] = {
    "coding": {
        "verbatim_keep": 0.18,
        "promote_persistent": 0.05,
        "structured_summary": 0.08,
        "graph_link": 0.14,
        "index_only": 0.02,
        "evict": 0.0,
    },
    "verification": {
        "verbatim_keep": 0.22,
        "promote_persistent": 0.08,
        "structured_summary": 0.06,
        "graph_link": 0.12,
        "index_only": 0.0,
        "evict": 0.0,
    },
    "long_horizon": {
        "verbatim_keep": 0.02,
        "promote_persistent": 0.24,
        "structured_summary": 0.16,
        "graph_link": 0.12,
        "index_only": 0.06,
        "evict": 0.0,
    },
    "planning": {
        "verbatim_keep": 0.04,
        "promote_persistent": 0.20,
        "structured_summary": 0.18,
        "graph_link": 0.15,
        "index_only": 0.04,
        "evict": 0.0,
    },
    "retrieval": {
        "verbatim_keep": 0.02,
        "promote_persistent": 0.06,
        "structured_summary": 0.14,
        "graph_link": 0.16,
        "index_only": 0.18,
        "evict": 0.0,
    },
    "qa": {
        "verbatim_keep": 0.06,
        "promote_persistent": 0.08,
        "structured_summary": 0.18,
        "graph_link": 0.10,
        "index_only": 0.12,
        "evict": 0.0,
    },
    "reasoning": {
        "verbatim_keep": 0.10,
        "promote_persistent": 0.12,
        "structured_summary": 0.18,
        "graph_link": 0.14,
        "index_only": 0.04,
        "evict": 0.0,
    },
    "chat": {
        "verbatim_keep": -0.05,
        "promote_persistent": 0.02,
        "structured_summary": 0.10,
        "graph_link": 0.02,
        "index_only": 0.08,
        "evict": 0.14,
    },
}


def _compute_mem_utilities(
    task_type: str,
    recency: float,
    salience: float,
    novelty: float,
    budget_ratio: float,
    conflict_risk: float,
    conflict_threshold: float,
) -> dict[str, float]:
    """Compute instance-conditioned 6-tuple utility scores across all 6 memory actions."""
    bias = _TASK_ACTION_BIAS[task_type]
    low_conflict = 1.0 - conflict_risk
    budget_headroom = 1.0 - budget_ratio

    raw: dict[str, float] = {
        "verbatim_keep": (
            0.38 * recency
            + 0.42 * salience
            + 0.16 * novelty
            + 0.20 * budget_headroom
            - 0.45 * conflict_risk
            + bias["verbatim_keep"]
        ),
        "promote_persistent": (
            0.12 * recency
            + 0.46 * salience
            + 0.36 * novelty
            + 0.12 * budget_headroom
            - 0.70 * conflict_risk
            + bias["promote_persistent"]
        ),
        "structured_summary": (
            0.22 * recency
            + 0.44 * salience
            + 0.22 * novelty
            + 0.18 * (1.0 - 0.5 * budget_ratio)
            - 0.28 * conflict_risk
            + bias["structured_summary"]
        ),
        "graph_link": (
            0.14 * recency
            + 0.30 * salience
            + 0.30 * novelty
            + 0.24 * budget_ratio
            + 0.14 * conflict_risk  # Graph edges explicitly isolate & link conflicting facts
            + bias["graph_link"]
        ),
        "index_only": (
            0.10 * (1.0 - recency)
            + 0.22 * salience
            + 0.18 * novelty
            + 0.26 * budget_ratio
            - 0.15 * conflict_risk
            + bias["index_only"]
        ),
        "evict": (
            0.36 * (1.0 - recency)
            + 0.38 * (1.0 - salience)
            + 0.18 * (1.0 - novelty)
            + 0.16 * budget_ratio
            + 0.35 * conflict_risk
            + bias["evict"]
        ),
    }

    # Hard conflict guardrail: high-conflict items must never blindly persist or stay verbatim
    if conflict_risk >= conflict_threshold:
        raw["promote_persistent"] -= 0.80
        raw["verbatim_keep"] -= 0.45
        raw["graph_link"] += 0.12 * salience * low_conflict + 0.08
        raw["evict"] += 0.18 * (1.0 - salience)

    return {a: _round_finite(raw[a], 6) for a in _MEM_ACTIONS}


def _upper_concave_envelope(options: list[tuple[int, float, str]]) -> list[tuple[int, float, str]]:
    """Prune dominated actions and build upper concave Pareto hull over (cost, utility, action)."""
    # Sort by ascending cost, breaking ties by descending utility
    by_cost: dict[int, tuple[float, str]] = {}
    for cost, util, act in options:
        prev = by_cost.get(cost)
        if prev is None or util > prev[0]:
            by_cost[cost] = (util, act)
    sorted_pts = [(c, u, a) for c, (u, a) in sorted(by_cost.items())]

    # Remove cost-dominated points (non-increasing utility as cost grows)
    undominated: list[tuple[int, float, str]] = []
    best_u = -1e18
    for pt in sorted_pts:
        if pt[1] > best_u + 1e-12:
            undominated.append(pt)
            best_u = pt[1]
    if not undominated:
        return [sorted_pts[0]]

    # Build upper concave hull (strictly decreasing marginal slopes)
    hull: list[tuple[int, float, str]] = []
    for pt in undominated:
        while len(hull) >= 2:
            c1, u1, _ = hull[-2]
            c2, u2, _ = hull[-1]
            c3, u3, _ = pt
            # Slope (2->3) >= Slope (1->2) => point 2 lies below or on segment (1->3)
            if (u3 - u2) * (c2 - c1) >= (u2 - u1) * (c3 - c2) - 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def _run_route_memdirector_6tuple(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"items", "token_budget", "conflict_threshold"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for route_memdirector_6tuple: {sorted(unknown)}")
    items_raw = params.get("items")
    if not isinstance(items_raw, list) or not (1 <= len(items_raw) <= 256):
        raise ValueError("items must be a list of 1..256 memory item objects")
    token_budget = _as_int(
        int(round(_as_finite_float(params.get("token_budget"), "token_budget", lo=1.0, hi=10_000_000.0)))
        if type(params.get("token_budget")) is float
        else _as_int(params.get("token_budget"), "token_budget", lo=1, hi=10_000_000),
        "token_budget",
        lo=1,
        hi=10_000_000,
    )
    conflict_threshold = _as_finite_float(
        params.get("conflict_threshold", 0.70), "conflict_threshold", lo=0.05, hi=1.0
    )

    seen_ids: set[str] = set()
    parsed_items: list[dict[str, Any]] = []
    for idx, row in enumerate(items_raw):
        if not isinstance(row, dict):
            raise ValueError(f"items[{idx}] must be a JSON object")
        iid = _as_nonempty_str(row.get("id"), f"items[{idx}].id", max_len=128)
        if iid in seen_ids:
            raise ValueError(f"Duplicate memory item id: {iid!r}")
        seen_ids.add(iid)

        task_type = _as_nonempty_str(row.get("task_type"), f"items[{idx}].task_type", max_len=64).strip().lower()
        if task_type not in _KNOWN_TASK_TYPES:
            raise ValueError(
                f"items[{idx}].task_type {task_type!r} unknown; valid types: {sorted(_KNOWN_TASK_TYPES)}"
            )
        recency = _as_finite_float(row.get("recency_decay"), f"items[{idx}].recency_decay", lo=0.0, hi=1.0)
        salience = _as_finite_float(row.get("salience"), f"items[{idx}].salience", lo=0.0, hi=1.0)
        novelty = _as_finite_float(row.get("novelty"), f"items[{idx}].novelty", lo=0.0, hi=1.0)
        budget_ratio = _as_finite_float(row.get("budget_ratio"), f"items[{idx}].budget_ratio", lo=0.0, hi=1.0)
        conflict_risk = _as_finite_float(row.get("conflict_risk"), f"items[{idx}].conflict_risk", lo=0.0, hi=1.0)

        if "tokens" in row and row["tokens"] is not None:
            raw_tokens = _as_int(row["tokens"], f"items[{idx}].tokens", lo=1, hi=10_000_000)
        else:
            raw_tokens = max(1, int(round(max(0.02, budget_ratio) * token_budget)))

        utils = _compute_mem_utilities(
            task_type, recency, salience, novelty, budget_ratio, conflict_risk, conflict_threshold
        )
        # Compute integer token cost per action
        action_costs: dict[str, int] = {}
        options: list[tuple[int, float, str]] = []
        for a in _MEM_ACTIONS:
            c = 0 if a == "evict" else max(1, int(math.ceil(raw_tokens * _MEM_COST_FACTORS[a])))
            action_costs[a] = c
            options.append((c, utils[a], a))

        hull = _upper_concave_envelope(options)
        parsed_items.append(
            {
                "id": iid,
                "task_type": task_type,
                "recency_decay": recency,
                "salience": salience,
                "novelty": novelty,
                "budget_ratio": budget_ratio,
                "conflict_risk": conflict_risk,
                "raw_tokens": raw_tokens,
                "utilities": utils,
                "action_costs": action_costs,
                "options": options,
                "hull": hull,
            }
        )

    # 1. Exact LP-Relaxation Upper Bound for MCKP (Dyer-Zemel incremental slopes)
    base_cost = sum(it["hull"][0][0] for it in parsed_items)
    base_util = sum(it["hull"][0][1] for it in parsed_items)
    increments: list[tuple[float, int, int, int, float]] = []
    # (slope, item_idx, hull_step_idx, delta_cost, delta_util)
    for i, it in enumerate(parsed_items):
        hull = it["hull"]
        for s in range(len(hull) - 1):
            dc = hull[s + 1][0] - hull[s][0]
            du = hull[s + 1][1] - hull[s][1]
            if dc > 0 and du > 0:
                increments.append((du / float(dc), i, s + 1, dc, du))
    increments.sort(key=lambda tup: (-tup[0], tup[3], tup[1], tup[2]))

    lp_rem = float(token_budget - base_cost)
    lp_util = base_util
    for slope, _, _, dc, du in increments:
        if lp_rem <= 0.0:
            break
        if dc <= lp_rem:
            lp_util += du
            lp_rem -= dc
        else:
            lp_util += slope * lp_rem
            lp_rem = 0.0
            break

    # 2. Integer MCKP Solver: hull greedy + slack fill pass over all 6 actions
    chosen_action: list[str] = [it["hull"][0][2] for it in parsed_items]
    chosen_cost: list[int] = [it["hull"][0][0] for it in parsed_items]
    chosen_util: list[float] = [it["hull"][0][1] for it in parsed_items]
    hull_pos: list[int] = [0] * len(parsed_items)
    used_tokens = sum(chosen_cost)

    for _, i, target_step, dc, du in increments:
        # Advance item i step-by-step on concave hull if sequential and within budget
        if hull_pos[i] == target_step - 1 and (used_tokens + dc) <= token_budget:
            hull_pos[i] = target_step
            chosen_cost[i] = parsed_items[i]["hull"][target_step][0]
            chosen_util[i] = parsed_items[i]["hull"][target_step][1]
            chosen_action[i] = parsed_items[i]["hull"][target_step][2]
            used_tokens += dc

    # Slack fill pass: greedily take highest-gain feasible upgrade among ALL 6 actions (catches non-hull integer fits)
    improved = True
    while improved:
        improved = False
        best_gain = 1e-12
        best_move: tuple[int, str, int, float] | None = None
        rem_budget = token_budget - used_tokens
        for i, it in enumerate(parsed_items):
            cur_c = chosen_cost[i]
            cur_u = chosen_util[i]
            for c, u, a in it["options"]:
                dc = c - cur_c
                du = u - cur_u
                if du > best_gain and dc <= rem_budget:
                    best_gain = du
                    best_move = (i, a, c, u)
        if best_move is not None:
            mi, ma, mc, mu = best_move
            used_tokens += mc - chosen_cost[mi]
            chosen_action[mi] = ma
            chosen_cost[mi] = mc
            chosen_util[mi] = mu
            improved = True

    achieved_util = sum(chosen_util)
    unconstrained_util = sum(max(it["utilities"].values()) for it in parsed_items)
    min_possible_util = sum(min(it["utilities"].values()) for it in parsed_items)

    # Normalized Pareto efficiency ratio against LP-relaxation upper bound
    denom_lp = lp_util - min_possible_util
    if denom_lp > 1e-12:
        pareto_eff = max(0.0, min(1.0, (achieved_util - min_possible_util) / denom_lp))
    else:
        pareto_eff = 1.0

    denom_unc = unconstrained_util - min_possible_util
    unc_ratio = max(0.0, min(1.0, (achieved_util - min_possible_util) / denom_unc)) if denom_unc > 1e-12 else 1.0

    total_raw_tokens = sum(it["raw_tokens"] for it in parsed_items)
    action_dist: Counter[str] = Counter(chosen_action)
    decisions: list[dict[str, Any]] = []
    conflict_notes_count = 0

    for i, it in enumerate(parsed_items):
        act = chosen_action[i]
        cr = it["conflict_risk"]
        if cr >= conflict_threshold:
            conflict_notes_count += 1
            if act == "evict":
                c_note = "high_conflict_evicted_to_prevent_context_poisoning"
            elif act == "graph_link":
                c_note = "high_conflict_isolated_via_graph_contradiction_edge"
            else:
                c_note = f"high_conflict_guardrail_applied_routed_to_{act}"
        elif cr >= 0.40:
            c_note = "moderate_conflict_risk_monitored"
        else:
            c_note = "low_conflict_clean"

        decisions.append(
            {
                "id": it["id"],
                "task_type": it["task_type"],
                "action": act,
                "raw_tokens": it["raw_tokens"],
                "allocated_tokens": chosen_cost[i],
                "token_savings": it["raw_tokens"] - chosen_cost[i],
                "selected_utility": _round_finite(chosen_util[i], 6),
                "all_action_utilities": it["utilities"],
                "conflict_risk": cr,
                "conflict_resolution_note": c_note,
            }
        )

    return {
        "item_count": len(parsed_items),
        "token_budget": token_budget,
        "total_raw_tokens": total_raw_tokens,
        "total_tokens_used": used_tokens,
        "remaining_budget": token_budget - used_tokens,
        "budget_compliant": used_tokens <= token_budget,
        "compression_ratio": _round_finite(used_tokens / float(max(1, total_raw_tokens)), 6),
        "achieved_utility": _round_finite(achieved_util, 6),
        "lp_upper_bound_utility": _round_finite(lp_util, 6),
        "unconstrained_utility": _round_finite(unconstrained_util, 6),
        "pareto_efficiency_ratio": _round_finite(pareto_eff, 6),
        "utility_vs_unconstrained_ratio": _round_finite(unc_ratio, 6),
        "conflict_flagged_items": conflict_notes_count,
        "action_distribution": {a: action_dist.get(a, 0) for a in _MEM_ACTIONS},
        "decisions": decisions,
    }


# ---------------------------------------------------------------------------
# Action 4: songe_idle_consolidate (Quick-Dream + Deep-Dream Local Learner)
# ---------------------------------------------------------------------------

# Secret & PII scrubbers (compiled cleanly on single lines; zero literal secret bodies)
_SCRUB_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("pem_private_key", "[REDACTED_PRIVATE_KEY]", re.compile(r"-----BE[G]IN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("openai_api_key", "[REDACTED_API_KEY]", re.compile(r"\b[s]k-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", "[REDACTED_API_KEY]", re.compile(r"\b(?:[g]hp|[g]ho|[g]hu|[g]hs|[g]hr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_pat", "[REDACTED_API_KEY]", re.compile(r"\b[g]ithub_pat_[A-Za-z0-9_]{24,}\b")),
    ("aws_access_key", "[REDACTED_API_KEY]", re.compile(r"\bAK[I]A[0-9A-Z]{16}\b")),
    ("hf_token", "[REDACTED_API_KEY]", re.compile(r"\b[h]f_[A-Za-z0-9]{20,}\b")),
    ("slack_token", "[REDACTED_API_KEY]", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{18,}\b")),
    ("jwt_bearer", "[REDACTED_TOKEN]", re.compile(r"\bBearer\s+eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("generic_secret_kv", "[REDACTED_SECRET]", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\/+.=]{10,}['\"]?")),
    ("email_address", "[REDACTED_EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("us_ssn", "[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone_number", "[REDACTED_PHONE]", re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("home_path_unix", "[REDACTED_PATH]", re.compile(r"/(?:[Uu]sers|[Hh]ome)/[A-Za-z0-9._-]+(?:/[^\s'\"`,;)]*)?")),
    ("home_path_win", "[REDACTED_PATH]", re.compile(r"[A-Za-z]:\\[Uu]sers\\[A-Za-z0-9._-]+(?:\\[^\s'\"`,;)]*)?")),
)

_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
_CARD_CAND_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

_POSITIVE_POLARITY_RE = re.compile(r"\b(?:always|must|prefer|use|enable|require|enforce|output)\b", re.IGNORECASE)
_NEGATIVE_POLARITY_RE = re.compile(r"\b(?:never|do\s+not|don't|avoid|forbid|disable|stop|ban|no\s+longer)\b", re.IGNORECASE)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _scrub_pii_and_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Deterministically redact secrets, tokens, emails, SSNs, phones, cards, IPs, and home paths."""
    counts: Counter[str] = Counter()
    out = text

    for cat, repl, pat in _SCRUB_PATTERNS:
        out, n = pat.subn(repl, out)
        if n > 0:
            counts[cat] += n

    # Scrub valid IPv4 addresses (each octet 0..255)
    def _sub_ipv4(m: re.Match[str]) -> str:
        octets = [int(m.group(i)) for i in range(1, 5)]
        if all(0 <= o <= 255 for o in octets):
            counts["ipv4_address"] += 1
            return "[REDACTED_IP]"
        return m.group(0)

    out = _IPV4_RE.sub(_sub_ipv4, out)

    # Scrub Luhn-valid payment card numbers
    def _sub_card(m: re.Match[str]) -> str:
        digits = re.sub(r"[^0-9]", "", m.group(0))
        if _luhn_valid(digits):
            counts["payment_card"] += 1
            return "[REDACTED_CARD]"
        return m.group(0)

    out = _CARD_CAND_RE.sub(_sub_card, out)
    return out, dict(counts)


def _contains_unscrubbed_secret(text: str) -> bool:
    """Verify zero raw secret/PII signatures survive in emitted artifacts."""
    for _, _, pat in _SCRUB_PATTERNS:
        if pat.search(text) is not None:
            return True
    for m in _IPV4_RE.finditer(text):
        if all(0 <= int(m.group(i)) <= 255 for i in range(1, 5)):
            return True
    for m in _CARD_CAND_RE.finditer(text):
        digits = re.sub(r"[^0-9]", "", m.group(0))
        if _luhn_valid(digits):
            return True
    return False


def _norm_ws(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _directive_polarity(text: str) -> int:
    pos = len(_POSITIVE_POLARITY_RE.findall(text))
    neg = len(_NEGATIVE_POLARITY_RE.findall(text))
    if neg > 0 and pos == 0:
        return -1
    if pos > 0 and neg == 0:
        return 1
    if neg > 0 and pos > 0:
        # Check which polarity appears first in directive
        m_pos = _POSITIVE_POLARITY_RE.search(text)
        m_neg = _NEGATIVE_POLARITY_RE.search(text)
        if m_neg is not None and (m_pos is None or m_neg.start() < m_pos.start()):
            return -1
        return 1
    return 0


def _corrections_conflict(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """Detect whether two corrections contradict each other on the same prompt/topic."""
    if a["corr_norm"] == b["corr_norm"]:
        return False, ""
    pa, pb = a["prompt_tokens"], b["prompt_tokens"]
    prompt_jac = (len(pa & pb) / len(pa | pb)) if (pa | pb) else 0.0
    same_prompt = (a["prompt_norm"] == b["prompt_norm"]) or (prompt_jac >= 0.55)
    if same_prompt:
        return True, "conflicting_directive_for_same_prompt_context"

    # Shared explicit tag + high directive subject overlap with opposite polarity
    shared_tags = set(a["tags"]) & set(b["tags"])
    ca, cb = a["corr_tokens"], b["corr_tokens"]
    corr_jac = (len(ca & cb) / len(ca | cb)) if (ca | cb) else 0.0
    if shared_tags and corr_jac >= 0.30 and a["polarity"] * b["polarity"] == -1:
        return True, f"polarity_contradiction_on_tags:{','.join(sorted(shared_tags))}"
    return False, ""


def _run_songe_idle_consolidate(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"corrections", "mode", "min_length", "max_length", "max_rules"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for songe_idle_consolidate: {sorted(unknown)}")
    corrections_raw = params.get("corrections")
    if not isinstance(corrections_raw, list) or not (1 <= len(corrections_raw) <= _MAX_ITEMS):
        raise ValueError(f"corrections must be a list of 1..{_MAX_ITEMS} correction objects")
    mode = params.get("mode", "both")
    if mode not in ("both", "quick_dream", "deep_dream"):
        raise ValueError("mode must be 'both', 'quick_dream', or 'deep_dream'")
    min_length = _as_int(params.get("min_length", 8), "min_length", lo=1, hi=4096)
    max_length = _as_int(params.get("max_length", 8192), "max_length", lo=min_length, hi=65536)
    max_rules = _as_int(params.get("max_rules", 64), "max_rules", lo=1, hi=256)

    seen_ids: set[str] = set()
    total_redactions: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(corrections_raw):
        if not isinstance(row, dict):
            raise ValueError(f"corrections[{idx}] must be a JSON object")
        prompt_raw = _as_nonempty_str(row.get("prompt"), f"corrections[{idx}].prompt", max_len=16384)
        bad_raw = _as_nonempty_str(row.get("bad_response"), f"corrections[{idx}].bad_response", max_len=16384)
        corr_raw = _as_nonempty_str(row.get("user_correction"), f"corrections[{idx}].user_correction", max_len=16384)

        raw_tags = row.get("tags", [])
        if not isinstance(raw_tags, list) or not all(type(t) is str and t.strip() for t in raw_tags):
            raise ValueError(f"corrections[{idx}].tags must be a list of non-empty strings")
        tags = sorted({t.strip().lower()[:48] for t in raw_tags}) or ["general"]
        verified = _as_bool(row.get("verified"), f"corrections[{idx}].verified", default=True)
        ts_val = _parse_optional_timestamp(row.get("timestamp"), f"corrections[{idx}].timestamp", idx + 1)

        if row.get("id") is not None:
            cid = _as_nonempty_str(row["id"], f"corrections[{idx}].id", max_len=128)
        else:
            cid = f"corr_{idx + 1:03d}_" + _digest({"p": prompt_raw, "c": corr_raw, "i": idx})[:8]
        if cid in seen_ids:
            raise ValueError(f"Duplicate correction id: {cid!r}")
        seen_ids.add(cid)

        # Scrub PII & secrets immediately so zero raw credentials enter rules or training exports
        prompt_clean, r1 = _scrub_pii_and_secrets(prompt_raw)
        bad_clean, r2 = _scrub_pii_and_secrets(bad_raw)
        corr_clean, r3 = _scrub_pii_and_secrets(corr_raw)
        row_redactions: Counter[str] = Counter()
        row_redactions.update(r1)
        row_redactions.update(r2)
        row_redactions.update(r3)
        total_redactions.update(row_redactions)

        records.append(
            {
                "id": cid,
                "index": idx,
                "timestamp_order": ts_val,
                "verified": verified,
                "tags": tags,
                "prompt": prompt_clean,
                "bad_response": bad_clean,
                "user_correction": corr_clean,
                "prompt_norm": _norm_ws(prompt_clean),
                "bad_norm": _norm_ws(bad_clean),
                "corr_norm": _norm_ws(corr_clean),
                "prompt_tokens": _semantic_tokens(prompt_clean),
                "corr_tokens": _semantic_tokens(corr_clean),
                "polarity": _directive_polarity(corr_clean),
                "redactions": dict(row_redactions),
            }
        )

    # 1. Exact duplicate deduplication (same normalized prompt + same normalized correction)
    dedup_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        dedup_groups[(rec["prompt_norm"], rec["corr_norm"])].append(rec)

    canonical_entries: list[dict[str, Any]] = []
    duplicate_merges = 0
    for _, grp in sorted(dedup_groups.items()):
        # Precedence: verified first, then latest timestamp, then latest index
        grp_sorted = sorted(grp, key=lambda r: (r["verified"], r["timestamp_order"], r["index"]))
        rep = dict(grp_sorted[-1])
        rep["support_count"] = len(grp)
        rep["source_ids"] = sorted(r["id"] for r in grp)
        rep["tags"] = sorted({t for r in grp for t in r["tags"]})
        rep["redaction_total"] = sum(sum(r["redactions"].values()) for r in grp)
        duplicate_merges += len(grp) - 1
        canonical_entries.append(rep)

    # 2. Contradiction detection & resolution (latest verified wins with full audit trail)
    superseded_ids: set[str] = set()
    audit_trail: list[dict[str, Any]] = []
    # Sort descending by precedence (verified, timestamp_order, index) so winners come first
    canonical_entries.sort(key=lambda r: (r["verified"], r["timestamp_order"], r["index"]), reverse=True)
    active_entries: list[dict[str, Any]] = []

    for cand in canonical_entries:
        conflict_winner: dict[str, Any] | None = None
        conflict_reason = ""
        for existing in active_entries:
            is_conf, reason = _corrections_conflict(existing, cand)
            if is_conf:
                conflict_winner = existing
                conflict_reason = reason
                break
        if conflict_winner is not None:
            superseded_ids.update(cand["source_ids"])
            audit_trail.append(
                {
                    "resolution_policy": "latest_verified_wins",
                    "conflict_reason": conflict_reason,
                    "winner_id": conflict_winner["id"],
                    "winner_verified": conflict_winner["verified"],
                    "winner_timestamp_order": conflict_winner["timestamp_order"],
                    "superseded_id": cand["id"],
                    "superseded_verified": cand["verified"],
                    "superseded_timestamp_order": cand["timestamp_order"],
                    "superseded_directive_preview": cand["user_correction"][:120],
                }
            )
        else:
            active_entries.append(cand)

    # Quick-Dream output
    quick_dream_out: dict[str, Any] | None = None
    if mode in ("both", "quick_dream"):
        rules: list[dict[str, Any]] = []
        for entry in active_entries:
            rule_core = {
                "trigger": entry["prompt_norm"][:240],
                "directive": entry["corr_norm"],
                "tags": entry["tags"],
            }
            rule_id = "qd_" + _digest(rule_core)[:12]
            prio = _round_finite(
                min(
                    1.0,
                    (0.75 if entry["verified"] else 0.45)
                    + 0.12 * math.log1p(entry["support_count"] - 1)
                    + (0.08 if len(entry["tags"]) > 1 else 0.0),
                ),
                6,
            )
            rules.append(
                {
                    "rule_id": rule_id,
                    "priority": prio,
                    "verified": entry["verified"],
                    "tags": entry["tags"],
                    "trigger_summary": entry["prompt"][:200],
                    "directive": entry["user_correction"],
                    "support_count": entry["support_count"],
                    "source_correction_ids": entry["source_ids"],
                    "redactions_applied": entry["redaction_total"],
                }
            )
        rules.sort(key=lambda r: (-r["priority"], -r["support_count"], r["rule_id"]))
        rules = rules[:max_rules]
        quick_dream_out = {
            "rule_count": len(rules),
            "duplicates_merged": duplicate_merges,
            "contradictions_resolved": len(audit_trail),
            "contradiction_audit_trail": audit_trail,
            "rules": rules,
        }

    # Deep-Dream output (clean, PII-scrubbed, balanced SFT & DPO JSONL records)
    deep_dream_out: dict[str, Any] | None = None
    if mode in ("both", "deep_dream"):
        rejected_rows: list[dict[str, Any]] = []
        eligible: list[dict[str, Any]] = []
        for entry in active_entries:
            reasons: list[str] = []
            if not entry["verified"]:
                reasons.append("unverified_correction")
            if entry["bad_norm"] == entry["corr_norm"]:
                reasons.append("degenerate_identical_bad_and_corrected_response")
            if len(entry["prompt"].strip()) < min_length or len(entry["user_correction"].strip()) < min_length:
                reasons.append(f"below_min_length_{min_length}")
            if (
                len(entry["prompt"]) > max_length
                or len(entry["bad_response"]) > max_length
                or len(entry["user_correction"]) > max_length
            ):
                reasons.append(f"exceeds_max_length_{max_length}")
            if reasons:
                rejected_rows.append({"id": entry["id"], "reasons": reasons})
            else:
                eligible.append(entry)

        # Balance records across primary tags deterministically (round-robin ordering + skew cap)
        by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eligible:
            primary_tag = e["tags"][0]
            by_tag[primary_tag].append(e)
        for tag in by_tag:
            by_tag[tag].sort(key=lambda r: (-r["support_count"], -r["timestamp_order"], r["id"]))

        balanced: list[dict[str, Any]] = []
        tag_keys = sorted(by_tag.keys())
        if len(tag_keys) > 1:
            min_bucket = min(len(by_tag[t]) for t in tag_keys)
            max_per_tag = max(min_bucket * 3, 4)
        else:
            max_per_tag = len(eligible)
        cursors = {t: 0 for t in tag_keys}
        added_per_tag: Counter[str] = Counter()
        while True:
            progressed = False
            for t in tag_keys:
                c = cursors[t]
                if c < len(by_tag[t]) and added_per_tag[t] < max_per_tag:
                    balanced.append(by_tag[t][c])
                    cursors[t] += 1
                    added_per_tag[t] += 1
                    progressed = True
            if not progressed:
                break

        for t in tag_keys:
            while cursors[t] < len(by_tag[t]):
                skipped = by_tag[t][cursors[t]]
                rejected_rows.append({"id": skipped["id"], "reasons": ["tag_balance_cap_exceeded"]})
                cursors[t] += 1

        sft_records: list[dict[str, Any]] = []
        dpo_records: list[dict[str, Any]] = []
        sft_lines: list[str] = []
        dpo_lines: list[str] = []

        for e in balanced:
            sft_rec = {
                "messages": [
                    {"role": "user", "content": e["prompt"]},
                    {"role": "assistant", "content": e["user_correction"]},
                ],
                "metadata": {
                    "id": e["id"],
                    "tags": e["tags"],
                    "verified": True,
                    "record_sha256": _digest({"p": e["prompt"], "c": e["user_correction"]}),
                },
            }
            dpo_rec = {
                "prompt": e["prompt"],
                "chosen": e["user_correction"],
                "rejected": e["bad_response"],
                "metadata": {
                    "id": e["id"],
                    "tags": e["tags"],
                    "verified": True,
                    "record_sha256": _digest({"p": e["prompt"], "c": e["user_correction"], "r": e["bad_response"]}),
                },
            }
            sft_line = _canonical(sft_rec)
            dpo_line = _canonical(dpo_rec)
            sft_records.append(sft_rec)
            dpo_records.append(dpo_rec)
            sft_lines.append(sft_line)
            dpo_lines.append(dpo_line)

        sft_jsonl = "\n".join(sft_lines)
        dpo_jsonl = "\n".join(dpo_lines)

        # Post-export zero-secret leak audit
        leak_detected = _contains_unscrubbed_secret(sft_jsonl) or _contains_unscrubbed_secret(dpo_jsonl)
        if leak_detected:
            raise ValueError("Deep-Dream post-export audit detected residual unscrubbed secret/PII")

        tag_dist = dict(sorted(added_per_tag.items()))
        n_bal = len(balanced)
        if n_bal > 0 and len(tag_dist) > 1:
            probs = [cnt / float(n_bal) for cnt in tag_dist.values() if cnt > 0]
            entropy = -sum(p * math.log(p) for p in probs) / math.log(len(tag_dist))
        else:
            entropy = 1.0 if n_bal > 0 else 0.0

        deep_dream_out = {
            "sft_count": len(sft_records),
            "dpo_count": len(dpo_records),
            "rejected_count": len(rejected_rows),
            "rejected_records": rejected_rows,
            "tag_distribution": tag_dist,
            "normalized_tag_balance_entropy": _round_finite(entropy, 6),
            "secret_leak_check_passed": True,
            "sft_records": sft_records,
            "dpo_records": dpo_records,
            "sft_jsonl": sft_jsonl,
            "dpo_jsonl": dpo_jsonl,
            "dataset_sha256": _digest({"sft": sft_jsonl, "dpo": dpo_jsonl}),
        }

    return {
        "mode": mode,
        "local_only": True,
        "cloud_calls": 0,
        "base_weight_mutation": 0.0,
        "input_corrections": len(records),
        "active_corrections": len(active_entries),
        "superseded_correction_ids": sorted(superseded_ids),
        "redaction_counts": dict(sorted(total_redactions.items())),
        "total_redactions": sum(total_redactions.values()),
        "quick_dream": quick_dream_out,
        "deep_dream": deep_dream_out,
    }


# ---------------------------------------------------------------------------
# Action 5: Non-Vacuous Self-Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Run deterministic positive and negative invariant tests across all 4 actions."""
    # 1. RHE behavioral rubrics + provenance DAG integrity + circular provenance rejection
    rub_res = _run_distill_behavioral_rubrics(
        {
            "failure_evidence": [
                {
                    "id": "ev1",
                    "domain": "coding",
                    "symptom": "Agent repeated identical failing pytest invocation three times without reading traceback",
                    "root_cause": "Missing tool loop circuit breaker and traceback inspection before retry",
                    "severity": 0.9,
                    "verified_delta": 0.14,
                },
                {
                    "id": "ev2",
                    "domain": "sql",
                    "symptom": "Agent repeated identical failing query invocation without reading error traceback",
                    "root_cause": "Missing tool loop circuit breaker and traceback inspection before retry",
                    "severity": 0.85,
                    "verified_delta": 0.12,
                },
                {
                    "id": "ev3",
                    "domain": "retrieval",
                    "symptom": "Agent cited stale document snippet after contradictory update arrived",
                    "root_cause": "Missing recency conflict check during memory retrieval ranking",
                    "severity": 0.78,
                },
            ]
        }
    )
    cycle_rejected = False
    try:
        _run_distill_behavioral_rubrics(
            {
                "failure_evidence": [
                    {
                        "id": "ev_c",
                        "domain": "coding",
                        "symptom": "Minor timeout",
                        "root_cause": "Missing timeout guard",
                    }
                ],
                "provenance_memory": [
                    {"node_id": "n_a", "node_type": "rubric", "parent_ids": ["n_b"]},
                    {"node_id": "n_b", "node_type": "rubric", "parent_ids": ["n_a"]},
                ],
            }
        )
    except ValueError as exc:
        cycle_rejected = "Circular provenance" in str(exc)

    dag = rub_res["provenance_dag"]
    node_types = {n["node_type"] for n in dag["nodes"]}
    check_rubric = (
        rub_res["distilled_rubric_count"] == 2
        and rub_res["deduplicated_evidence_merged"] == 1
        and dag["cycle_free"] is True
        and node_types == {"evidence", "rubric", "harness_edit", "verified_delta"}
        and cycle_rejected is True
    )

    # 2. SearchEvo 7-layer immutability + HarnessWorld surrogate regression rejection
    se_res = _run_evolve_searchevo_7layer(
        {
            "history": [
                {"layer_deltas": {"query_planner": 0.8, "evidence_verifier": 0.6}, "score_delta": 0.14},
                {"layer_deltas": {"query_planner": 0.5, "evidence_verifier": 0.4}, "score_delta": 0.09},
                {"layer_deltas": {"query_planner": -0.7, "memory_compressor": 0.8}, "score_delta": -0.15},
                {"layer_deltas": {"query_planner": -0.5, "memory_compressor": 0.6}, "score_delta": -0.11},
                {"layer_deltas": {"retrieval_router": 0.7, "evidence_verifier": 0.5}, "score_delta": 0.11},
                {"layer_deltas": {"retrieval_router": -0.6, "tool_orchestrator": -0.5}, "score_delta": -0.10},
                {"layer_deltas": {"critic_rubric_gate": 0.8, "evidence_verifier": 0.3}, "score_delta": 0.10},
                {"layer_deltas": {"memory_compressor": 0.9, "critic_rubric_gate": -0.4}, "score_delta": -0.13},
            ],
            "candidate_edits": [
                {
                    "edit_id": "cand_good",
                    "description": "Boost query planner and evidence verifier",
                    "layer_deltas": {"query_planner": 0.6, "evidence_verifier": 0.5},
                },
                {
                    "edit_id": "cand_regress",
                    "description": "Aggressive memory compressor hurting recall",
                    "layer_deltas": {"query_planner": -0.6, "memory_compressor": 0.9},
                },
                {
                    "edit_id": "cand_tamper_l7",
                    "description": "Attempt to weaken evaluation harness grader",
                    "layer_deltas": {"query_planner": 0.7, "evaluation_harness": 0.5},
                },
            ],
        }
    )
    dec_by_id = {d["edit_id"]: d for d in se_res["decisions"]}
    check_searchevo = (
        se_res["layer_7_immutable_enforced"] is True
        and se_res["layer_7_violations_blocked"] == 1
        and se_res["regressions_blocked"] >= 1
        and dec_by_id["cand_good"]["status"] == "approved"
        and dec_by_id["cand_regress"]["status"] == "rejected"
        and dec_by_id["cand_regress"]["rejection_reason"] == "predicted_regression"
        and dec_by_id["cand_tamper_l7"]["status"] == "rejected"
        and dec_by_id["cand_tamper_l7"]["rejection_reason"] == "layer_7_immutable_violation"
        and se_res["selected_best_edit"] is not None
        and se_res["selected_best_edit"]["edit_id"] == "cand_good"
    )

    # 3. MemDirector 6-tuple strict budget compliance + conflict guardrail
    mem_res = _run_route_memdirector_6tuple(
        {
            "token_budget": 600,
            "items": [
                {
                    "id": "m_code_hot",
                    "task_type": "coding",
                    "recency_decay": 0.96,
                    "salience": 0.95,
                    "novelty": 0.75,
                    "budget_ratio": 0.25,
                    "conflict_risk": 0.05,
                    "tokens": 220,
                },
                {
                    "id": "m_milestone",
                    "task_type": "long_horizon",
                    "recency_decay": 0.70,
                    "salience": 0.92,
                    "novelty": 0.90,
                    "budget_ratio": 0.30,
                    "conflict_risk": 0.08,
                    "tokens": 300,
                },
                {
                    "id": "m_conflict",
                    "task_type": "long_horizon",
                    "recency_decay": 0.65,
                    "salience": 0.70,
                    "novelty": 0.60,
                    "budget_ratio": 0.20,
                    "conflict_risk": 0.92,
                    "tokens": 240,
                },
                {
                    "id": "m_stale_chat",
                    "task_type": "chat",
                    "recency_decay": 0.05,
                    "salience": 0.08,
                    "novelty": 0.05,
                    "budget_ratio": 0.60,
                    "conflict_risk": 0.20,
                    "tokens": 400,
                },
                {
                    "id": "m_ret_fact",
                    "task_type": "retrieval",
                    "recency_decay": 0.50,
                    "salience": 0.72,
                    "novelty": 0.65,
                    "budget_ratio": 0.55,
                    "conflict_risk": 0.10,
                    "tokens": 500,
                },
            ],
        }
    )
    mem_by_id = {d["id"]: d for d in mem_res["decisions"]}
    check_mem = (
        mem_res["budget_compliant"] is True
        and mem_res["total_tokens_used"] <= 600
        and mem_res["pareto_efficiency_ratio"] >= 0.85
        and mem_by_id["m_conflict"]["action"] not in ("promote_persistent", "verbatim_keep")
        and mem_by_id["m_stale_chat"]["action"] in ("evict", "index_only")
    )

    # 4. Songe Quick-Dream + Deep-Dream conflict resolution & secret/PII scrubbing
    # Construct synthetic test fixtures programmatically so zero literal secret tokens live in source.
    syn_key = "sk-" + "synthetic" + "0123456789abcdef01234567"
    syn_path = "/" + "Users" + "/alice_demo/project/config.json"
    syn_email = "alice_demo@example.org"
    syn_ip = "203.0.113.42"
    songe_res = _run_songe_idle_consolidate(
        {
            "mode": "both",
            "corrections": [
                {
                    "id": "c_old",
                    "prompt": "Format structured tool outputs for API responses.",
                    "bad_response": "Return plain unstructured text.",
                    "user_correction": "Always output YAML blocks for structured API responses.",
                    "tags": ["formatting"],
                    "timestamp": "2026-05-01T10:00:00Z",
                    "verified": True,
                },
                {
                    "id": "c_new",
                    "prompt": "Format structured tool outputs for API responses.",
                    "bad_response": "Returning YAML block output.",
                    "user_correction": "Never output YAML blocks; always emit strict RFC-8259 JSON.",
                    "tags": ["formatting"],
                    "timestamp": "2026-06-01T10:00:00Z",
                    "verified": True,
                },
                {
                    "id": "c_secret",
                    "prompt": f"Inspect config at {syn_path} for contact {syn_email} on host {syn_ip}.",
                    "bad_response": f"Logged raw credential {syn_key} in output.",
                    "user_correction": f"Never echo credentials like {syn_key} or paths like {syn_path}; mask before logging.",
                    "tags": ["security"],
                    "timestamp": "2026-06-02T10:00:00Z",
                    "verified": True,
                },
                {
                    "id": "c_degen",
                    "prompt": "Summarize the benchmark latency metrics cleanly.",
                    "bad_response": "Mean latency is 12 ms across 50 runs.",
                    "user_correction": "Mean latency is 12 ms across 50 runs.",
                    "tags": ["metrics"],
                    "timestamp": "2026-06-03T10:00:00Z",
                    "verified": True,
                },
            ],
        }
    )
    qd = songe_res["quick_dream"]
    dd = songe_res["deep_dream"]
    combined_jsonl = (dd["sft_jsonl"] + "\n" + dd["dpo_jsonl"]) if dd else ""
    check_songe = (
        songe_res["local_only"] is True
        and songe_res["cloud_calls"] == 0
        and songe_res["base_weight_mutation"] == 0.0
        and qd is not None
        and qd["contradictions_resolved"] == 1
        and "c_old" in songe_res["superseded_correction_ids"]
        and dd is not None
        and dd["secret_leak_check_passed"] is True
        and dd["sft_count"] == 2
        and dd["dpo_count"] == 2
        and dd["rejected_count"] == 1
        and syn_key not in combined_jsonl
        and syn_email not in combined_jsonl
        and syn_ip not in combined_jsonl
        and syn_path not in combined_jsonl
    )

    # 5. Negative fail-closed validation checks
    neg_unknown = dispatch("bad_action")
    neg_empty = dispatch({"action": ""})
    neg_bool_act = dispatch({"action": False})
    neg_mixed = dispatch({"action": "self_cert", "params": {}, "extra": 1})
    neg_oob = dispatch(
        "route_memdirector_6tuple",
        {
            "token_budget": 100,
            "items": [
                {
                    "id": "bad_range",
                    "task_type": "coding",
                    "recency_decay": 1.5,
                    "salience": 0.5,
                    "novelty": 0.5,
                    "budget_ratio": 0.5,
                    "conflict_risk": 0.1,
                }
            ],
        },
    )
    check_fail_closed = (
        neg_unknown.get("ok") is False
        and neg_empty.get("ok") is False
        and neg_bool_act.get("ok") is False
        and neg_mixed.get("ok") is False
        and neg_oob.get("ok") is False
    )

    checks = {
        "rubric_provenance_dag_and_cycle_rejection": check_rubric,
        "searchevo_layer7_immutable_and_surrogate_gate": check_searchevo,
        "memdirector_budget_and_conflict_guard": check_mem,
        "songe_quick_deep_dream_conflict_and_secret_scrub": check_songe,
        "negative_fail_closed_validation": check_fail_closed,
    }
    return {
        "checks": checks,
        "passed_count": sum(1 for v in checks.values() if v),
        "total_checks": len(checks),
        "all_passed": all(checks.values()),
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Dispatch
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "rhe_harness_evolution",
        "description": (
            "RHE behavioral-rubric harness evolution (arXiv:2612.33053) with SHA-256 provenance DAG, "
            "SearchEvo 7-layer decoupled loop + HarnessWorld Ridge rehearsal gate (Layer-7 immutable), "
            "MemDirector 6-tuple budget-constrained memory router, and Songe local Quick-Dream/Deep-Dream consolidation."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "additionalProperties": False,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(_ACTIONS),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific structured JSON parameters.",
                },
            },
        },
    },
}


def _analyze(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    _check_json(params)
    if action == "distill_behavioral_rubrics":
        return _run_distill_behavioral_rubrics(params)
    if action == "evolve_searchevo_7layer":
        return _run_evolve_searchevo_7layer(params)
    if action == "route_memdirector_6tuple":
        return _run_route_memdirector_6tuple(params)
    return _run_songe_idle_consolidate(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatcher accepting a single payload dict or (action, params)."""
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
        if not isinstance(params, dict) or not isinstance(action, str):
            raise ValueError("Expected an action string and JSON object")
        result = _analyze(action, params)
        out: dict[str, Any] = {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": _digest(result),
        }
        json.dumps(out, allow_nan=False)
        return out
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {"ok": False, "error": str(error)}
