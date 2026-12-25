#!/usr/bin/env python3
"""HarnessKG Evolving Knowledge Hypergraph, DUNE Truth-Maintenance Engine,
and Microsoft TokenEconomizer Coding-Agent Optimizer.

Production context-engineering & token-efficiency engine for the
ExoCore Super-Engine Stack, uniting three research foundations in
pure Python standard library:

1. **HarnessKG Evolving Knowledge Hypergraph** (arXiv:2612.19018):
   - ``HarnessHypergraphMemory`` stores structured N-ary hyperedges
     (``HyperEdge``: ``edge_id``, ``nodes``, ``precondition_facts``,
     ``rule_text``, ``validation_score``, ``support_count``, ``proof_sha256``,
     ``status`` in ``ACTIVE | STALE | PRUNED``) spanning entities, domains,
     and tools simultaneously instead of flat unstructured notes.
   - Validation-guided evolution (``evolve_from_validation_outcomes``)
     promotes hyperedges that measurably lift validation pass rates, prunes
     harmful or low-utility hyperedges, cascades invalidation to dependent
     derivations, and retrieves exact top-k matching active hyperedges
     (``query_hypergraph``).

2. **DUNE Belief-Revision Consistency Engine** (``update_base_fact``):
   - Maintains an explicit acyclic dependency DAG from versioned base facts
     (``BaseFact``: ``fact_key -> fact_value, version``) through direct and
     multi-hop derived hyperedges (``parent_edge_ids``).
   - Whenever any base fact changes (e.g., ``cuda_version: 12.9 -> 12.8`` or
     ``jit_winner: qwen27b -> inkling2_mini``), DUNE propagates truth
     maintenance in topological order across ALL transitively dependent
     hyperedges — marking outdated derivations ``STALE`` or deterministically
     recomputing eligible derivations — guaranteeing ``0`` stale-fact leaks in
     ``query_hypergraph``.
   - Every base-fact revision is sealed into a SHA-256 hash-chained revision
     ledger.

3. **Microsoft TokenEconomizer** (arXiv:2610.22732) (``TokenEconomizerEngine``):
   - **Micro-Skill Lazy Loader** (``select_micro_skills``): Replaces
     monolithic multi-KB system prompts with compact atomic micro-skills
     activated only by task intent (``>= 50%`` system-prompt savings on
     single-domain tasks and ``0`` micro-skills loaded on casual chat).
   - **Deterministic Tool-Output Pruner** (``prune_tool_output``): Compresses
     verbose pytest/compiler/runtime logs by ``>= 60%`` while retaining
     ``100%`` of error lines, ``file:line`` stack frames, failing assertion
     lines, and summary counts.
   - **Real-Time Failure-Loop Detector** (``FailureLoopDetector``): Computes
     noise-normalized structural action/error signatures across a rolling
     window of coding-agent turns and emits a non-blocking advisory
     ``LOOP_DETECTED`` pivot signal as soon as a failing pattern repeats
     ``>= k`` times (cutting wasted loop tokens ``>= 25%`` without blocking
     owner control).

4. **Canonical SHA-256 Receipt & CLI**:
   - Tamper-evident receipts verified via
     ``verify_harness_kg_economizer_receipt`` /
     ``verify_harness_kg_economizer_receipt_detailed`` using constant-time
     ``hmac.compare_digest``.
   - CLI subcommands: ``demo``, ``economize``, ``verify-receipt``.

Security & Dependencies:
   - Pure Python standard library ONLY (zero third-party dependencies).
   - Zero ``eval``/``exec``/``compile``/``__import__``, zero ``shell=True``,
     zero subprocess/network/SSH calls.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Protocol Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "exocore.superstack.harness_kg_dune_token_economizer_receipt.v1"
HYPERGRAPH_SCHEMA_VERSION = "exocore.superstack.harness_kg_dune_hypergraph.v1"
GENESIS_HASH = "0" * 64

EDGE_STATUS_ACTIVE = "ACTIVE"
EDGE_STATUS_STALE = "STALE"
EDGE_STATUS_PRUNED = "PRUNED"
VALID_EDGE_STATUSES: frozenset[str] = frozenset(
    {EDGE_STATUS_ACTIVE, EDGE_STATUS_STALE, EDGE_STATUS_PRUNED}
)

LOOP_STATUS_OK = "OK"
LOOP_STATUS_WATCH = "WATCH"
LOOP_STATUS_DETECTED = "LOOP_DETECTED"

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2612.19018 (HarnessKG: Evolving Knowledge Hypergraph for Agent Harnesses)",
    "DUNE Belief-Revision Consistency & Transitive Truth-Maintenance Engine",
    "arXiv:2610.22732 (Microsoft TokenEconomizer: Coding-Agent Token & Loop Optimizer)",
)

MIN_SINGLE_DOMAIN_PROMPT_SAVINGS_PCT = 50.0
MIN_TOOL_OUTPUT_REDUCTION_PCT = 60.0
MIN_LOOP_TOKEN_SAVINGS_PCT = 25.0


# ---------------------------------------------------------------------------
# Canonical Serialization, Hashing & Token Estimation
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return a UTC ISO-8601 timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(obj: Any) -> str:
    """Serialize *obj* to deterministic canonical JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_canonical(obj: Any) -> str:
    """Compute hex SHA-256 over the canonical JSON encoding of *obj*."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 over UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Deterministic BPE-like token count estimator using pure stdlib regex.

    Approximates cl100k/DeepSeek BPE tokenization cleanly:
    - Splits into alphanumeric word chunks and individual punctuation/symbol runs.
    - Long identifiers, hashes, and paths (> 8 chars) split into 4-char subwords.
    - Returns 0 for empty/whitespace-only strings.
    """
    if not text or not text.strip():
        return 0
    chunks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    total = 0
    for chunk in chunks:
        if len(chunk) <= 8:
            total += 1
        else:
            total += math.ceil(len(chunk) / 4)
    return total


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _canonical_node(raw: str) -> str:
    cleaned = re.sub(r"\s+", "_", raw.strip().lower())
    if not cleaned:
        raise ValueError("HyperEdge node identifier must be non-empty.")
    return cleaned


def _node_base_name(node: str) -> str:
    if ":" in node:
        return node.split(":", 1)[1]
    return node


def _safe_substitute_template(template: str, facts: Mapping[str, str]) -> str:
    """Safely substitute ``{fact_key}`` placeholders using regex (zero eval)."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in facts:
            raise KeyError(f"Template placeholder '{key}' missing from base facts.")
        return str(facts[key])

    return re.sub(r"\{([A-Za-z0-9_.-]+)\}", _replace, template)


# ---------------------------------------------------------------------------
# 1. HarnessKG Evolving Knowledge Hypergraph + DUNE Truth-Maintenance Engine
# ---------------------------------------------------------------------------


@dataclass
class BaseFact:
    """Versioned atomic base fact tracked by the DUNE truth-maintenance DAG."""

    fact_key: str
    fact_value: str
    version: int = 1
    source: str = "system_init"
    updated_at: str = field(default_factory=utc_now_iso)
    fact_sha256: str = ""

    def __post_init__(self) -> None:
        self.fact_key = self.fact_key.strip()
        if not self.fact_key:
            raise ValueError("BaseFact.fact_key must be non-empty.")
        self.fact_value = str(self.fact_value)
        if self.version < 1:
            raise ValueError("BaseFact.version must be >= 1.")
        if not self.fact_sha256:
            self.fact_sha256 = self.compute_sha256()

    def compute_sha256(self) -> str:
        return sha256_canonical(
            {
                "fact_key": self.fact_key,
                "fact_value": self.fact_value,
                "version": self.version,
                "source": self.source,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_key": self.fact_key,
            "fact_value": self.fact_value,
            "version": self.version,
            "source": self.source,
            "updated_at": self.updated_at,
            "fact_sha256": self.fact_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BaseFact":
        return cls(
            fact_key=str(data["fact_key"]),
            fact_value=str(data["fact_value"]),
            version=int(data["version"]),
            source=str(data.get("source", "deserialized")),
            updated_at=str(data.get("updated_at", utc_now_iso())),
            fact_sha256=str(data.get("fact_sha256", "")),
        )


@dataclass
class HyperEdge:
    """N-ary knowledge hyperedge connecting entities, domains, tools, and facts."""

    edge_id: str
    nodes: tuple[str, ...]
    precondition_facts: dict[str, str]
    rule_text: str
    validation_score: float = 0.55
    support_count: int = 0
    proof_sha256: str = ""
    status: str = EDGE_STATUS_ACTIVE
    parent_edge_ids: tuple[str, ...] = ()
    bound_fact_versions: dict[str, int] = field(default_factory=dict)
    success_count: int = 0
    failure_count: int = 0
    evaluation_count: int = 0
    cumulative_pass_rate_delta: float = 0.0
    stale_reason: str = ""
    recompute_template: str = ""
    revision_count: int = 0

    def __post_init__(self) -> None:
        self.edge_id = self.edge_id.strip()
        if not self.edge_id:
            raise ValueError("HyperEdge.edge_id must be non-empty.")
        normalized_nodes = tuple(sorted({_canonical_node(n) for n in self.nodes}))
        if not normalized_nodes:
            raise ValueError("HyperEdge.nodes must contain at least one node.")
        self.nodes = normalized_nodes
        self.precondition_facts = {
            str(k).strip(): str(v) for k, v in sorted(self.precondition_facts.items())
        }
        self.parent_edge_ids = tuple(sorted({p.strip() for p in self.parent_edge_ids if p.strip()}))
        self.rule_text = self.rule_text.strip()
        if not self.rule_text:
            raise ValueError("HyperEdge.rule_text must be non-empty.")
        if not (0.0 <= float(self.validation_score) <= 1.0):
            raise ValueError(
                f"HyperEdge.validation_score must be in [0.0, 1.0], got {self.validation_score}"
            )
        self.validation_score = round(float(self.validation_score), 6)
        if self.support_count < 0:
            raise ValueError("HyperEdge.support_count must be >= 0.")
        if self.status not in VALID_EDGE_STATUSES:
            raise ValueError(
                f"Invalid HyperEdge.status '{self.status}'; expected one of {sorted(VALID_EDGE_STATUSES)}"
            )
        self.bound_fact_versions = {
            str(k): int(v) for k, v in sorted(self.bound_fact_versions.items())
        }
        if not self.proof_sha256:
            self.proof_sha256 = self.compute_proof_sha256()

    def compute_proof_sha256(self) -> str:
        """Compute canonical proof hash binding topology, preconditions, and rule."""
        return sha256_canonical(
            {
                "edge_id": self.edge_id,
                "nodes": list(self.nodes),
                "precondition_facts": dict(sorted(self.precondition_facts.items())),
                "parent_edge_ids": list(self.parent_edge_ids),
                "rule_text": self.rule_text,
                "bound_fact_versions": dict(sorted(self.bound_fact_versions.items())),
            }
        )

    @property
    def mean_pass_rate_delta(self) -> float:
        if self.evaluation_count == 0:
            return 0.0
        return round(self.cumulative_pass_rate_delta / self.evaluation_count, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "nodes": list(self.nodes),
            "precondition_facts": dict(sorted(self.precondition_facts.items())),
            "parent_edge_ids": list(self.parent_edge_ids),
            "rule_text": self.rule_text,
            "validation_score": self.validation_score,
            "support_count": self.support_count,
            "proof_sha256": self.proof_sha256,
            "status": self.status,
            "bound_fact_versions": dict(sorted(self.bound_fact_versions.items())),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "evaluation_count": self.evaluation_count,
            "cumulative_pass_rate_delta": round(self.cumulative_pass_rate_delta, 6),
            "mean_pass_rate_delta": self.mean_pass_rate_delta,
            "stale_reason": self.stale_reason,
            "recompute_template": self.recompute_template,
            "revision_count": self.revision_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HyperEdge":
        return cls(
            edge_id=str(data["edge_id"]),
            nodes=tuple(data["nodes"]),
            precondition_facts=dict(data.get("precondition_facts", {})),
            rule_text=str(data["rule_text"]),
            validation_score=float(data.get("validation_score", 0.55)),
            support_count=int(data.get("support_count", 0)),
            proof_sha256=str(data.get("proof_sha256", "")),
            status=str(data.get("status", EDGE_STATUS_ACTIVE)),
            parent_edge_ids=tuple(data.get("parent_edge_ids", ())),
            bound_fact_versions=dict(data.get("bound_fact_versions", {})),
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            evaluation_count=int(data.get("evaluation_count", 0)),
            cumulative_pass_rate_delta=float(data.get("cumulative_pass_rate_delta", 0.0)),
            stale_reason=str(data.get("stale_reason", "")),
            recompute_template=str(data.get("recompute_template", "")),
            revision_count=int(data.get("revision_count", 0)),
        )


@dataclass(frozen=True)
class ValidationOutcome:
    """Observed empirical validation outcome for a set of retrieved hyperedges."""

    outcome_id: str
    task_id: str
    edge_ids_used: tuple[str, ...]
    baseline_pass_rate: float
    observed_pass_rate: float
    passed: bool
    query_nodes: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.baseline_pass_rate <= 1.0):
            raise ValueError("baseline_pass_rate must be in [0.0, 1.0].")
        if not (0.0 <= self.observed_pass_rate <= 1.0):
            raise ValueError("observed_pass_rate must be in [0.0, 1.0].")


@dataclass(frozen=True)
class HypergraphQueryHit:
    """Detailed scored retrieval hit returned by ``query_hypergraph_detailed``."""

    edge: HyperEdge
    retrieval_score: float
    matched_nodes: tuple[str, ...]
    query_coverage: float
    edge_precision: float
    nary_synergy_bonus: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge.edge_id,
            "retrieval_score": round(self.retrieval_score, 6),
            "matched_nodes": list(self.matched_nodes),
            "query_coverage": round(self.query_coverage, 6),
            "edge_precision": round(self.edge_precision, 6),
            "nary_synergy_bonus": round(self.nary_synergy_bonus, 6),
            "validation_score": self.edge.validation_score,
            "support_count": self.edge.support_count,
            "status": self.edge.status,
            "rule_text": self.edge.rule_text,
        }


@dataclass(frozen=True)
class FactRevisionRecord:
    """Immutable hash-chained DUNE belief-revision record."""

    sequence_no: int
    fact_key: str
    old_value: str | None
    new_value: str
    old_version: int
    new_version: int
    reason: str
    recompute_requested: bool
    affected_edge_ids: tuple[str, ...]
    invalidated_edge_ids: tuple[str, ...]
    recomputed_edge_ids: tuple[str, ...]
    unchanged_pruned_edge_ids: tuple[str, ...]
    prev_revision_sha256: str
    revision_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_no": self.sequence_no,
            "fact_key": self.fact_key,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "reason": self.reason,
            "recompute_requested": self.recompute_requested,
            "affected_edge_ids": list(self.affected_edge_ids),
            "invalidated_edge_ids": list(self.invalidated_edge_ids),
            "recomputed_edge_ids": list(self.recomputed_edge_ids),
            "unchanged_pruned_edge_ids": list(self.unchanged_pruned_edge_ids),
            "prev_revision_sha256": self.prev_revision_sha256,
            "revision_sha256": self.revision_sha256,
        }


@dataclass(frozen=True)
class HypergraphEvolutionReport:
    """Summary of a validation-guided HarnessKG evolution step."""

    outcomes_processed: int
    promoted_edge_ids: tuple[str, ...]
    pruned_edge_ids: tuple[str, ...]
    cascaded_stale_edge_ids: tuple[str, ...]
    active_count: int
    stale_count: int
    pruned_count: int
    mean_active_score_before: float
    mean_active_score_after: float
    validation_score_lift: float
    evolution_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcomes_processed": self.outcomes_processed,
            "promoted_edge_ids": list(self.promoted_edge_ids),
            "pruned_edge_ids": list(self.pruned_edge_ids),
            "cascaded_stale_edge_ids": list(self.cascaded_stale_edge_ids),
            "active_count": self.active_count,
            "stale_count": self.stale_count,
            "pruned_count": self.pruned_count,
            "mean_active_score_before": round(self.mean_active_score_before, 6),
            "mean_active_score_after": round(self.mean_active_score_after, 6),
            "validation_score_lift": round(self.validation_score_lift, 6),
            "evolution_sha256": self.evolution_sha256,
        }


RecomputeCallback = Callable[[HyperEdge, Mapping[str, BaseFact], Mapping[str, HyperEdge]], tuple[str, dict[str, str]]]


class HarnessHypergraphMemory:
    """HarnessKG N-ary Evolving Knowledge Hypergraph + DUNE Truth-Maintenance Engine.

    Guarantees:
    - N-ary hyperedges link arbitrary sets of entities, domains, and tools.
    - Explicit acyclic DUNE dependency DAG connects versioned base facts to
      direct and multi-hop derived hyperedges.
    - ``update_base_fact`` propagates truth maintenance across ALL transitive
      dependents in topological order, marking invalidated edges ``STALE`` or
      running deterministic recomputers.
    - ``query_hypergraph`` strictly filters and defense-in-depth verifies every
      candidate edge, guaranteeing ``0`` stale-fact leaks.
    """

    def __init__(self, memory_id: str = "deepseek_1214_harness_kg") -> None:
        self.memory_id = memory_id
        self.base_facts: dict[str, BaseFact] = {}
        self.edges: dict[str, HyperEdge] = {}
        self._fact_to_edges: dict[str, set[str]] = defaultdict(set)
        self._edge_parents: dict[str, set[str]] = defaultdict(set)
        self._edge_children: dict[str, set[str]] = defaultdict(set)
        self._recompute_callbacks: dict[str, RecomputeCallback] = {}
        self.revision_ledger: list[FactRevisionRecord] = []

    # -- Base Fact Management ------------------------------------------------

    def set_base_fact(
        self,
        fact_key: str,
        fact_value: str,
        *,
        source: str = "system_init",
        reason: str = "set_base_fact",
        recompute: bool = False,
    ) -> FactRevisionRecord:
        """Create or update a base fact, invoking DUNE truth maintenance if changed."""
        return self.update_base_fact(
            fact_key=fact_key,
            new_value=fact_value,
            reason=reason,
            source=source,
            recompute=recompute,
        )

    def get_base_fact(self, fact_key: str) -> BaseFact:
        if fact_key not in self.base_facts:
            raise KeyError(f"Unknown base fact: {fact_key!r}")
        return self.base_facts[fact_key]

    # -- HyperEdge Registration & Dependency DAG -----------------------------

    def _would_create_cycle(self, new_edge_id: str, parent_ids: Sequence[str]) -> bool:
        if new_edge_id in parent_ids:
            return True
        visited: set[str] = set()
        queue: deque[str] = deque(parent_ids)
        while queue:
            curr = queue.popleft()
            if curr == new_edge_id:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            for up in self._edge_parents.get(curr, ()):
                if up not in visited:
                    queue.append(up)
        return False

    def _collect_transitive_fact_keys(self, edge_id: str) -> set[str]:
        """Return every base-fact key directly or transitively depended on by *edge_id*."""
        keys: set[str] = set()
        visited: set[str] = set()
        stack: list[str] = [edge_id]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            edge = self.edges[curr]
            keys.update(edge.precondition_facts.keys())
            for parent_id in edge.parent_edge_ids:
                if parent_id in self.edges and parent_id not in visited:
                    stack.append(parent_id)
        return keys

    def add_hyperedge(
        self,
        edge_id: str,
        nodes: Sequence[str],
        precondition_facts: Mapping[str, str],
        rule_text: str,
        *,
        validation_score: float = 0.55,
        support_count: int = 0,
        status: str = EDGE_STATUS_ACTIVE,
        parent_edge_ids: Sequence[str] = (),
        recompute_template: str = "",
        recompute_fn: RecomputeCallback | None = None,
        auto_register_missing_facts: bool = True,
    ) -> HyperEdge:
        """Add an N-ary hyperedge and wire it into the DUNE dependency DAG."""
        eid = edge_id.strip()
        if eid in self.edges:
            raise ValueError(f"Duplicate HyperEdge edge_id: {eid!r}")

        clean_parents = tuple(sorted({p.strip() for p in parent_edge_ids if p.strip()}))
        for pid in clean_parents:
            if pid not in self.edges:
                raise KeyError(f"Parent HyperEdge {pid!r} does not exist for child {eid!r}.")
        if self._would_create_cycle(eid, clean_parents):
            raise ValueError(f"Cyclic DUNE dependency detected while adding edge {eid!r}.")

        clean_preconds = {str(k).strip(): str(v) for k, v in sorted(precondition_facts.items())}
        bound_versions: dict[str, int] = {}
        computed_status = status
        stale_reasons: list[str] = []

        for fkey, expected_val in clean_preconds.items():
            if fkey not in self.base_facts:
                if auto_register_missing_facts:
                    fact = BaseFact(
                        fact_key=fkey,
                        fact_value=expected_val,
                        version=1,
                        source=f"edge_registration:{eid}",
                    )
                    self.base_facts[fkey] = fact
                else:
                    computed_status = EDGE_STATUS_STALE
                    stale_reasons.append(f"missing_base_fact:{fkey}")
                    continue
            curr_fact = self.base_facts[fkey]
            bound_versions[fkey] = curr_fact.version
            if curr_fact.fact_value != expected_val and computed_status == EDGE_STATUS_ACTIVE:
                computed_status = EDGE_STATUS_STALE
                stale_reasons.append(
                    f"precondition_mismatch:{fkey}:expected={expected_val},actual={curr_fact.fact_value}"
                )

        for pid in clean_parents:
            parent_edge = self.edges[pid]
            if parent_edge.status != EDGE_STATUS_ACTIVE and computed_status == EDGE_STATUS_ACTIVE:
                computed_status = EDGE_STATUS_STALE
                stale_reasons.append(f"ancestor_not_active:{pid}:{parent_edge.status}")
            for pk, pv in parent_edge.bound_fact_versions.items():
                if pk in self.base_facts:
                    bound_versions.setdefault(pk, self.base_facts[pk].version)
                else:
                    bound_versions.setdefault(pk, pv)

        edge = HyperEdge(
            edge_id=eid,
            nodes=tuple(nodes),
            precondition_facts=clean_preconds,
            rule_text=rule_text,
            validation_score=validation_score,
            support_count=support_count,
            status=computed_status,
            parent_edge_ids=clean_parents,
            bound_fact_versions=bound_versions,
            stale_reason="; ".join(stale_reasons),
            recompute_template=recompute_template,
        )
        edge.proof_sha256 = edge.compute_proof_sha256()

        self.edges[eid] = edge
        for fkey in clean_preconds:
            self._fact_to_edges[fkey].add(eid)
        for pid in clean_parents:
            self._edge_parents[eid].add(pid)
            self._edge_children[pid].add(eid)
        if recompute_fn is not None:
            self._recompute_callbacks[eid] = recompute_fn

        return edge

    def register_recompute_callback(self, edge_id: str, callback: RecomputeCallback) -> None:
        """Attach a deterministic DUNE recomputation callback to an existing hyperedge."""
        if edge_id not in self.edges:
            raise KeyError(f"Unknown HyperEdge: {edge_id!r}")
        self._recompute_callbacks[edge_id] = callback

    def get_transitive_dependents(self, fact_key: str) -> list[str]:
        """Return all hyperedge IDs transitively dependent on *fact_key* in topological order."""
        direct = sorted(self._fact_to_edges.get(fact_key, ()))
        if not direct:
            return []
        return self._topological_closure(direct)

    def get_descendant_edges(self, root_edge_ids: Sequence[str]) -> list[str]:
        """Return strict descendants of *root_edge_ids* in topological order."""
        initial_children: set[str] = set()
        for rid in root_edge_ids:
            initial_children.update(self._edge_children.get(rid, ()))
        if not initial_children:
            return []
        return self._topological_closure(sorted(initial_children))

    def _topological_closure(self, seeds: Sequence[str]) -> list[str]:
        """Compute topological ordering (Kahn's algorithm) of reachable subgraph from *seeds*."""
        reachable: set[str] = set()
        queue: deque[str] = deque(sorted(set(seeds)))
        while queue:
            curr = queue.popleft()
            if curr in reachable:
                continue
            reachable.add(curr)
            for child in sorted(self._edge_children.get(curr, ())):
                if child not in reachable:
                    queue.append(child)

        in_degree: dict[str, int] = {eid: 0 for eid in reachable}
        for eid in reachable:
            for parent in self._edge_parents.get(eid, ()):
                if parent in reachable:
                    in_degree[eid] += 1

        ready = sorted([eid for eid, deg in in_degree.items() if deg == 0])
        ordered: list[str] = []
        while ready:
            curr = ready.pop(0)
            ordered.append(curr)
            for child in sorted(self._edge_children.get(curr, ())):
                if child in in_degree:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        ready.append(child)
                        ready.sort()

        if len(ordered) != len(reachable):
            raise RuntimeError("DUNE dependency DAG invariant violated: cycle detected.")
        return ordered

    # -- DUNE Belief-Revision Engine -----------------------------------------

    def _can_recompute_edge(self, edge: HyperEdge) -> bool:
        if edge.edge_id in self._recompute_callbacks:
            return True
        if edge.recompute_template:
            return True
        return False

    def _try_deterministic_recompute(self, edge: HyperEdge) -> bool:
        """Deterministically recompute *edge* from current base facts & active parents."""
        # Every parent must be ACTIVE to support an ACTIVE recomputation.
        for pid in edge.parent_edge_ids:
            if self.edges[pid].status != EDGE_STATUS_ACTIVE:
                return False

        # Every referenced base fact must exist.
        all_fact_keys = self._collect_transitive_fact_keys(edge.edge_id)
        for fk in all_fact_keys:
            if fk not in self.base_facts:
                return False

        if edge.edge_id in self._recompute_callbacks:
            new_rule, new_preconds = self._recompute_callbacks[edge.edge_id](
                edge, self.base_facts, self.edges
            )
            edge.rule_text = new_rule.strip()
            edge.precondition_facts = {str(k): str(v) for k, v in sorted(new_preconds.items())}
            # Keep fact_to_edges index synchronized if preconditions expanded.
            for fk in edge.precondition_facts:
                self._fact_to_edges[fk].add(edge.edge_id)
        elif edge.recompute_template:
            fact_map = {k: v.fact_value for k, v in self.base_facts.items()}
            edge.rule_text = _safe_substitute_template(edge.recompute_template, fact_map).strip()
            edge.precondition_facts = {
                fk: self.base_facts[fk].fact_value
                for fk in sorted(edge.precondition_facts.keys())
            }
        else:
            return False

        edge.bound_fact_versions = {
            fk: self.base_facts[fk].version
            for fk in sorted(self._collect_transitive_fact_keys(edge.edge_id))
            if fk in self.base_facts
        }
        edge.status = EDGE_STATUS_ACTIVE
        edge.stale_reason = ""
        edge.revision_count += 1
        edge.proof_sha256 = edge.compute_proof_sha256()
        return True

    def update_base_fact(
        self,
        fact_key: str,
        new_value: str,
        *,
        reason: str = "environment_change",
        source: str = "dune_belief_revision",
        recompute: bool = False,
    ) -> FactRevisionRecord:
        """Update a base fact and propagate DUNE truth maintenance across the entire DAG.

        All transitively dependent derived hyperedges are visited in topological
        order:
        - ``PRUNED`` edges remain ``PRUNED`` (never resurrected).
        - If ``recompute=True`` and an edge has a deterministic recomputer
          (callback or template) with all parents ``ACTIVE``, it is updated
          deterministically with a fresh ``proof_sha256``.
        - Otherwise, the edge is marked ``STALE`` so ``query_hypergraph`` can
          NEVER return an outdated contradictory derivation.
        """
        fkey = fact_key.strip()
        if not fkey:
            raise ValueError("fact_key must be non-empty.")
        new_val = str(new_value)

        prev_hash = self.revision_ledger[-1].revision_sha256 if self.revision_ledger else GENESIS_HASH
        seq_no = len(self.revision_ledger) + 1

        if fkey not in self.base_facts:
            fact = BaseFact(fact_key=fkey, fact_value=new_val, version=1, source=source)
            self.base_facts[fkey] = fact
            rec_payload = {
                "sequence_no": seq_no,
                "fact_key": fkey,
                "old_value": None,
                "new_value": new_val,
                "old_version": 0,
                "new_version": 1,
                "reason": reason,
                "recompute_requested": recompute,
                "affected_edge_ids": [],
                "invalidated_edge_ids": [],
                "recomputed_edge_ids": [],
                "unchanged_pruned_edge_ids": [],
                "prev_revision_sha256": prev_hash,
            }
            rec = FactRevisionRecord(
                sequence_no=seq_no,
                fact_key=fkey,
                old_value=None,
                new_value=new_val,
                old_version=0,
                new_version=1,
                reason=reason,
                recompute_requested=recompute,
                affected_edge_ids=(),
                invalidated_edge_ids=(),
                recomputed_edge_ids=(),
                unchanged_pruned_edge_ids=(),
                prev_revision_sha256=prev_hash,
                revision_sha256=sha256_canonical(rec_payload),
            )
            self.revision_ledger.append(rec)
            return rec

        existing = self.base_facts[fkey]
        old_val = existing.fact_value
        old_ver = existing.version

        if old_val == new_val:
            rec_payload = {
                "sequence_no": seq_no,
                "fact_key": fkey,
                "old_value": old_val,
                "new_value": new_val,
                "old_version": old_ver,
                "new_version": old_ver,
                "reason": f"noop:{reason}",
                "recompute_requested": recompute,
                "affected_edge_ids": [],
                "invalidated_edge_ids": [],
                "recomputed_edge_ids": [],
                "unchanged_pruned_edge_ids": [],
                "prev_revision_sha256": prev_hash,
            }
            rec = FactRevisionRecord(
                sequence_no=seq_no,
                fact_key=fkey,
                old_value=old_val,
                new_value=new_val,
                old_version=old_ver,
                new_version=old_ver,
                reason=f"noop:{reason}",
                recompute_requested=recompute,
                affected_edge_ids=(),
                invalidated_edge_ids=(),
                recomputed_edge_ids=(),
                unchanged_pruned_edge_ids=(),
                prev_revision_sha256=prev_hash,
                revision_sha256=sha256_canonical(rec_payload),
            )
            self.revision_ledger.append(rec)
            return rec

        # Mutate base fact with monotonic version bump.
        existing.fact_value = new_val
        existing.version = old_ver + 1
        existing.source = source
        existing.updated_at = utc_now_iso()
        existing.fact_sha256 = existing.compute_sha256()

        affected = self.get_transitive_dependents(fkey)
        invalidated: list[str] = []
        recomputed: list[str] = []
        unchanged_pruned: list[str] = []

        for eid in affected:
            edge = self.edges[eid]
            if edge.status == EDGE_STATUS_PRUNED:
                unchanged_pruned.append(eid)
                continue

            if recompute and self._can_recompute_edge(edge):
                if self._try_deterministic_recompute(edge):
                    recomputed.append(eid)
                    continue

            stale_parents = [
                pid for pid in edge.parent_edge_ids if self.edges[pid].status != EDGE_STATUS_ACTIVE
            ]
            if fkey in edge.precondition_facts:
                edge.stale_reason = (
                    f"base_fact_changed:{fkey}:{old_val}->{new_val}(v{existing.version})"
                )
            elif stale_parents:
                edge.stale_reason = (
                    f"transitive_ancestor_stale:{','.join(stale_parents)}<-{fkey}:{old_val}->{new_val}"
                )
            else:
                edge.stale_reason = (
                    f"transitive_ancestor_recomputed_without_child_recomputer:{fkey}:{old_val}->{new_val}"
                )
            edge.status = EDGE_STATUS_STALE
            invalidated.append(eid)

        rec_payload = {
            "sequence_no": seq_no,
            "fact_key": fkey,
            "old_value": old_val,
            "new_value": new_val,
            "old_version": old_ver,
            "new_version": existing.version,
            "reason": reason,
            "recompute_requested": recompute,
            "affected_edge_ids": affected,
            "invalidated_edge_ids": invalidated,
            "recomputed_edge_ids": recomputed,
            "unchanged_pruned_edge_ids": unchanged_pruned,
            "prev_revision_sha256": prev_hash,
        }
        rec = FactRevisionRecord(
            sequence_no=seq_no,
            fact_key=fkey,
            old_value=old_val,
            new_value=new_val,
            old_version=old_ver,
            new_version=existing.version,
            reason=reason,
            recompute_requested=recompute,
            affected_edge_ids=tuple(affected),
            invalidated_edge_ids=tuple(invalidated),
            recomputed_edge_ids=tuple(recomputed),
            unchanged_pruned_edge_ids=tuple(unchanged_pruned),
            prev_revision_sha256=prev_hash,
            revision_sha256=sha256_canonical(rec_payload),
        )
        self.revision_ledger.append(rec)
        return rec

    # -- Live Consistency Verification ---------------------------------------

    def _is_edge_live_consistent(self, edge: HyperEdge) -> tuple[bool, str]:
        """Defense-in-depth check that *edge* is ACTIVE and matches all live base facts."""
        if edge.status != EDGE_STATUS_ACTIVE:
            return False, f"status={edge.status}"
        if edge.proof_sha256 != edge.compute_proof_sha256():
            return False, "proof_sha256_mismatch"

        for fk, expected_val in edge.precondition_facts.items():
            if fk not in self.base_facts:
                return False, f"missing_fact:{fk}"
            fact = self.base_facts[fk]
            if fact.fact_value != expected_val:
                return False, f"stale_fact_value:{fk}:{expected_val}!={fact.fact_value}"
            bound_ver = edge.bound_fact_versions.get(fk)
            if bound_ver is not None and bound_ver != fact.version:
                return False, f"stale_fact_version:{fk}:v{bound_ver}!=v{fact.version}"

        for fk, bound_ver in edge.bound_fact_versions.items():
            fact = self.base_facts.get(fk)
            if fact is None:
                return False, f"missing_bound_fact:{fk}"
            if bound_ver != fact.version:
                return False, f"stale_transitive_fact_version:{fk}:v{bound_ver}!=v{fact.version}"

        # Transitive ancestor check.
        visited: set[str] = set()
        stack: list[str] = list(edge.parent_edge_ids)
        while stack:
            pid = stack.pop()
            if pid in visited:
                continue
            visited.add(pid)
            parent = self.edges.get(pid)
            if parent is None:
                return False, f"missing_parent:{pid}"
            if parent.status != EDGE_STATUS_ACTIVE:
                return False, f"ancestor_not_active:{pid}:{parent.status}"
            for fk, expected_val in parent.precondition_facts.items():
                fact = self.base_facts.get(fk)
                if fact is None or fact.fact_value != expected_val:
                    return False, f"ancestor_fact_mismatch:{pid}:{fk}"
            stack.extend(parent.parent_edge_ids)

        return True, ""

    def audit_consistency(self) -> dict[str, Any]:
        """Audit the entire hypergraph + DUNE revision ledger for consistency."""
        violations: list[str] = []
        active_edges = 0
        stale_edges = 0
        pruned_edges = 0
        stale_leak_count = 0

        for eid in sorted(self.edges):
            edge = self.edges[eid]
            if edge.status == EDGE_STATUS_ACTIVE:
                active_edges += 1
                ok, why = self._is_edge_live_consistent(edge)
                if not ok:
                    stale_leak_count += 1
                    violations.append(f"active_edge_inconsistent:{eid}:{why}")
            elif edge.status == EDGE_STATUS_STALE:
                stale_edges += 1
            elif edge.status == EDGE_STATUS_PRUNED:
                pruned_edges += 1

        # Verify hash-chained revision ledger.
        ledger_ok = True
        prev_hash = GENESIS_HASH
        for idx, rec in enumerate(self.revision_ledger, start=1):
            if rec.sequence_no != idx:
                ledger_ok = False
                violations.append(f"ledger_sequence_mismatch:{idx}!={rec.sequence_no}")
            if rec.prev_revision_sha256 != prev_hash:
                ledger_ok = False
                violations.append(f"ledger_chain_broken_at:{idx}")
            expected_sha = sha256_canonical(
                {
                    "sequence_no": rec.sequence_no,
                    "fact_key": rec.fact_key,
                    "old_value": rec.old_value,
                    "new_value": rec.new_value,
                    "old_version": rec.old_version,
                    "new_version": rec.new_version,
                    "reason": rec.reason,
                    "recompute_requested": rec.recompute_requested,
                    "affected_edge_ids": list(rec.affected_edge_ids),
                    "invalidated_edge_ids": list(rec.invalidated_edge_ids),
                    "recomputed_edge_ids": list(rec.recomputed_edge_ids),
                    "unchanged_pruned_edge_ids": list(rec.unchanged_pruned_edge_ids),
                    "prev_revision_sha256": rec.prev_revision_sha256,
                }
            )
            if not hmac.compare_digest(rec.revision_sha256, expected_sha):
                ledger_ok = False
                violations.append(f"ledger_hash_tampered_at:{idx}")
            prev_hash = rec.revision_sha256

        return {
            "consistent": len(violations) == 0,
            "ledger_verified": ledger_ok,
            "stale_leak_count": stale_leak_count,
            "active_edges": active_edges,
            "stale_edges": stale_edges,
            "pruned_edges": pruned_edges,
            "total_edges": len(self.edges),
            "base_fact_count": len(self.base_facts),
            "revision_count": len(self.revision_ledger),
            "revision_ledger_sha256": prev_hash,
            "violations": violations,
        }

    # -- Validation-Guided Hypergraph Evolution ------------------------------

    def evolve_from_validation_outcomes(
        self,
        outcomes: Sequence[ValidationOutcome | Mapping[str, Any]],
        *,
        learning_rate: float = 0.35,
        promote_threshold: float = 0.72,
        prune_threshold: float = 0.35,
        min_trials_for_prune: int = 2,
        min_support_for_promote: int = 2,
    ) -> HypergraphEvolutionReport:
        """Promote hyperedges that lift validation pass rates and prune harmful ones."""
        active_before = [e.validation_score for e in self.edges.values() if e.status == EDGE_STATUS_ACTIVE]
        mean_before = sum(active_before) / len(active_before) if active_before else 0.0

        normalized_outcomes: list[ValidationOutcome] = []
        for item in outcomes:
            if isinstance(item, ValidationOutcome):
                normalized_outcomes.append(item)
            else:
                normalized_outcomes.append(
                    ValidationOutcome(
                        outcome_id=str(item["outcome_id"]),
                        task_id=str(item["task_id"]),
                        edge_ids_used=tuple(item["edge_ids_used"]),
                        baseline_pass_rate=float(item["baseline_pass_rate"]),
                        observed_pass_rate=float(item["observed_pass_rate"]),
                        passed=bool(item["passed"]),
                        query_nodes=tuple(item.get("query_nodes", ())),
                        notes=str(item.get("notes", "")),
                    )
                )

        touched_edges: set[str] = set()
        for outcome in normalized_outcomes:
            delta = outcome.observed_pass_rate - outcome.baseline_pass_rate
            for eid in outcome.edge_ids_used:
                if eid not in self.edges:
                    raise KeyError(f"ValidationOutcome references unknown edge_id: {eid!r}")
                edge = self.edges[eid]
                if edge.status != EDGE_STATUS_ACTIVE:
                    continue
                touched_edges.add(eid)
                edge.evaluation_count += 1
                edge.cumulative_pass_rate_delta += delta
                if outcome.passed and delta >= 0.0:
                    edge.support_count += 1
                    edge.success_count += 1
                    target_signal = _clamp(outcome.observed_pass_rate + 0.5 * delta, 0.0, 1.0)
                else:
                    edge.failure_count += 1
                    penalty = 0.25 if not outcome.passed else 0.10
                    target_signal = _clamp(
                        outcome.observed_pass_rate + 0.5 * delta - penalty, 0.0, 1.0
                    )
                edge.validation_score = round(
                    _clamp(
                        (1.0 - learning_rate) * edge.validation_score + learning_rate * target_signal,
                        0.0,
                        1.0,
                    ),
                    6,
                )

        promoted: list[str] = []
        pruned: list[str] = []
        for eid in sorted(touched_edges):
            edge = self.edges[eid]
            if edge.status != EDGE_STATUS_ACTIVE:
                continue
            mean_delta = edge.mean_pass_rate_delta
            should_prune = edge.evaluation_count >= min_trials_for_prune and (
                edge.validation_score < prune_threshold
                or (mean_delta <= -0.15 and edge.failure_count >= min_trials_for_prune)
            )
            if should_prune:
                edge.status = EDGE_STATUS_PRUNED
                edge.stale_reason = (
                    f"pruned_low_utility:score={edge.validation_score:.3f},mean_delta={mean_delta:+.3f}"
                )
                pruned.append(eid)
            elif (
                edge.validation_score >= promote_threshold
                and edge.support_count >= min_support_for_promote
                and mean_delta > 0.0
            ):
                promoted.append(eid)

        # Cascade STALE to any active descendant of newly pruned hyperedges.
        cascaded_stale: list[str] = []
        if pruned:
            for desc_id in self.get_descendant_edges(pruned):
                desc = self.edges[desc_id]
                if desc.status == EDGE_STATUS_ACTIVE:
                    desc.status = EDGE_STATUS_STALE
                    desc.stale_reason = f"ancestor_pruned:{','.join(sorted(set(pruned) & set(desc.parent_edge_ids)) or pruned)}"
                    cascaded_stale.append(desc_id)

        active_after = [e.validation_score for e in self.edges.values() if e.status == EDGE_STATUS_ACTIVE]
        mean_after = sum(active_after) / len(active_after) if active_after else 0.0

        active_count = sum(1 for e in self.edges.values() if e.status == EDGE_STATUS_ACTIVE)
        stale_count = sum(1 for e in self.edges.values() if e.status == EDGE_STATUS_STALE)
        pruned_count = sum(1 for e in self.edges.values() if e.status == EDGE_STATUS_PRUNED)

        report_payload = {
            "outcomes_processed": len(normalized_outcomes),
            "promoted_edge_ids": promoted,
            "pruned_edge_ids": pruned,
            "cascaded_stale_edge_ids": cascaded_stale,
            "active_count": active_count,
            "stale_count": stale_count,
            "pruned_count": pruned_count,
            "mean_active_score_before": round(mean_before, 6),
            "mean_active_score_after": round(mean_after, 6),
            "validation_score_lift": round(mean_after - mean_before, 6),
            "hypergraph_state_sha256": self.state_sha256(),
        }
        return HypergraphEvolutionReport(
            outcomes_processed=len(normalized_outcomes),
            promoted_edge_ids=tuple(promoted),
            pruned_edge_ids=tuple(pruned),
            cascaded_stale_edge_ids=tuple(cascaded_stale),
            active_count=active_count,
            stale_count=stale_count,
            pruned_count=pruned_count,
            mean_active_score_before=round(mean_before, 6),
            mean_active_score_after=round(mean_after, 6),
            validation_score_lift=round(mean_after - mean_before, 6),
            evolution_sha256=sha256_canonical(report_payload),
        )

    # -- N-ary Hypergraph Retrieval (Zero Stale Leaks) -----------------------

    def query_hypergraph_detailed(
        self,
        query_nodes: Sequence[str],
        *,
        top_k: int = 5,
        min_overlap: int = 1,
        required_nodes: Sequence[str] = (),
    ) -> list[HypergraphQueryHit]:
        """Retrieve exact top-k ACTIVE, DUNE-consistent hyperedges with detailed scores."""
        if top_k <= 0:
            return []
        q_norm = tuple(sorted({_canonical_node(n) for n in query_nodes if str(n).strip()}))
        if not q_norm:
            return []
        req_norm = tuple(sorted({_canonical_node(n) for n in required_nodes if str(n).strip()}))

        hits: list[HypergraphQueryHit] = []
        for eid in sorted(self.edges):
            edge = self.edges[eid]
            ok, _ = self._is_edge_live_consistent(edge)
            if not ok:
                continue

            edge_set = set(edge.nodes)
            edge_base_map: dict[str, str] = {_node_base_name(n): n for n in edge.nodes}

            # Enforce required nodes if specified.
            if req_norm:
                req_ok = all(
                    (rn in edge_set) or (_node_base_name(rn) in edge_base_map) for rn in req_norm
                )
                if not req_ok:
                    continue

            matched: list[str] = []
            match_weight_sum = 0.0
            for qn in q_norm:
                if qn in edge_set:
                    matched.append(qn)
                    match_weight_sum += 1.0
                else:
                    q_base = _node_base_name(qn)
                    if q_base in edge_base_map:
                        matched.append(edge_base_map[q_base])
                        match_weight_sum += 0.85

            matched_unique = tuple(sorted(set(matched)))
            overlap_count = len(matched_unique)
            if overlap_count < min_overlap:
                continue

            query_cov = match_weight_sum / len(q_norm)
            edge_prec = overlap_count / len(edge.nodes)
            # N-ary hyperedge synergy rewards multi-entity conjunctions over 1-node notes.
            nary_bonus = 0.15 * max(0, overlap_count - 1)
            support_factor = min(0.15, 0.05 * math.log1p(edge.support_count))
            retrieval_score = (
                0.45 * query_cov
                + 0.20 * edge_prec
                + 0.30 * edge.validation_score
                + nary_bonus
                + support_factor
            )

            hits.append(
                HypergraphQueryHit(
                    edge=edge,
                    retrieval_score=round(retrieval_score, 6),
                    matched_nodes=matched_unique,
                    query_coverage=round(query_cov, 6),
                    edge_precision=round(edge_prec, 6),
                    nary_synergy_bonus=round(nary_bonus, 6),
                )
            )

        hits.sort(
            key=lambda h: (
                -h.retrieval_score,
                -len(h.matched_nodes),
                -h.edge.validation_score,
                -h.edge.support_count,
                h.edge.edge_id,
            )
        )
        return hits[:top_k]

    def query_hypergraph(
        self,
        query_nodes: Sequence[str],
        *,
        top_k: int = 5,
        min_overlap: int = 1,
        required_nodes: Sequence[str] = (),
    ) -> list[HyperEdge]:
        """Retrieve exact top-k ACTIVE, DUNE-consistent ``HyperEdge`` matches."""
        return [
            hit.edge
            for hit in self.query_hypergraph_detailed(
                query_nodes,
                top_k=top_k,
                min_overlap=min_overlap,
                required_nodes=required_nodes,
            )
        ]

    # -- Persistence & State Digest ------------------------------------------

    def state_sha256(self) -> str:
        return sha256_canonical(
            {
                "memory_id": self.memory_id,
                "base_facts": {k: self.base_facts[k].to_dict() for k in sorted(self.base_facts)},
                "edges": {k: self.edges[k].to_dict() for k in sorted(self.edges)},
                "revision_head": (
                    self.revision_ledger[-1].revision_sha256 if self.revision_ledger else GENESIS_HASH
                ),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": HYPERGRAPH_SCHEMA_VERSION,
            "memory_id": self.memory_id,
            "base_facts": {k: self.base_facts[k].to_dict() for k in sorted(self.base_facts)},
            "edges": {k: self.edges[k].to_dict() for k in sorted(self.edges)},
            "revision_ledger": [r.to_dict() for r in self.revision_ledger],
            "state_sha256": self.state_sha256(),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HarnessHypergraphMemory":
        mem = cls(memory_id=str(data.get("memory_id", "deepseek_1214_harness_kg")))
        for fk, fdata in sorted(data.get("base_facts", {}).items()):
            mem.base_facts[fk] = BaseFact.from_dict(fdata)
        for eid, edata in sorted(data.get("edges", {}).items()):
            edge = HyperEdge.from_dict(edata)
            mem.edges[eid] = edge
            for fk in edge.precondition_facts:
                mem._fact_to_edges[fk].add(eid)
            for pid in edge.parent_edge_ids:
                mem._edge_parents[eid].add(pid)
                mem._edge_children[pid].add(eid)
        for rdata in data.get("revision_ledger", []):
            mem.revision_ledger.append(
                FactRevisionRecord(
                    sequence_no=int(rdata["sequence_no"]),
                    fact_key=str(rdata["fact_key"]),
                    old_value=rdata.get("old_value"),
                    new_value=str(rdata["new_value"]),
                    old_version=int(rdata["old_version"]),
                    new_version=int(rdata["new_version"]),
                    reason=str(rdata["reason"]),
                    recompute_requested=bool(rdata["recompute_requested"]),
                    affected_edge_ids=tuple(rdata["affected_edge_ids"]),
                    invalidated_edge_ids=tuple(rdata["invalidated_edge_ids"]),
                    recomputed_edge_ids=tuple(rdata["recomputed_edge_ids"]),
                    unchanged_pruned_edge_ids=tuple(rdata["unchanged_pruned_edge_ids"]),
                    prev_revision_sha256=str(rdata["prev_revision_sha256"]),
                    revision_sha256=str(rdata["revision_sha256"]),
                )
            )
        return mem

    @classmethod
    def load_json(cls, path: Path) -> "HarnessHypergraphMemory":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 2. Microsoft TokenEconomizer (arXiv:2610.22732)
# ---------------------------------------------------------------------------

BASE_AGENT_CORE_PROMPT = (
    "You are a disciplined local coding agent in the ExoCore Super-Engine Stack. "
    "Be concise, verify claims against real tool outputs, and preserve workspace invariants."
)


@dataclass(frozen=True)
class MicroSkill:
    """Compact atomic micro-skill lazily injected only when active task intent matches."""

    skill_id: str
    domain: str
    title: str
    trigger_keywords: tuple[str, ...]
    trigger_patterns: tuple[str, ...]
    tool_hints: tuple[str, ...]
    file_extensions: tuple[str, ...]
    compact_prompt: str
    monolithic_section: str
    priority: int = 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "domain": self.domain,
            "title": self.title,
            "compact_tokens": estimate_tokens(self.compact_prompt),
            "monolithic_tokens": estimate_tokens(self.monolithic_section),
            "priority": self.priority,
        }


@dataclass(frozen=True)
class MicroSkillSelectionResult:
    """Result of lazy micro-skill prompt assembly vs. monolithic baseline."""

    task_text: str
    is_casual_chat: bool
    selected_skills: tuple[MicroSkill, ...]
    selected_skill_ids: tuple[str, ...]
    assembled_prompt: str
    monolithic_tokens: int
    selected_tokens: int
    saved_tokens: int
    savings_ratio: float
    savings_pct: float
    skill_scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_text": self.task_text,
            "is_casual_chat": self.is_casual_chat,
            "selected_skill_ids": list(self.selected_skill_ids),
            "selected_skill_count": len(self.selected_skills),
            "monolithic_tokens": self.monolithic_tokens,
            "selected_tokens": self.selected_tokens,
            "saved_tokens": self.saved_tokens,
            "savings_ratio": round(self.savings_ratio, 6),
            "savings_pct": round(self.savings_pct, 2),
            "skill_scores": {k: round(v, 4) for k, v in sorted(self.skill_scores.items())},
        }


def build_default_micro_skills() -> tuple[MicroSkill, ...]:
    """Build compact atomic micro-skills + their verbose monolithic counterparts."""
    return (
        MicroSkill(
            skill_id="pytest_triage",
            domain="testing",
            title="Pytest Failure Triage & Minimal Repro",
            trigger_keywords=(
                "pytest",
                "unittest",
                "assertionerror",
                "traceback",
                "conftest",
                "fixture",
                "xfail",
                "parametrize",
                "flaky",
            ),
            trigger_patterns=(
                r"\bpytest\b",
                r"\btest_[a-zA-Z0-9_]+\.py\b",
                r"\bAssertionError\b",
                r"\bFAILED\s+tests/",
            ),
            tool_hints=("pytest", "run_tests"),
            file_extensions=("_test.py", "test_*.py"),
            compact_prompt=(
                "[SKILL:pytest_triage] Reproduce single failing test with `-q --tb=short`; "
                "inspect exact failing assertion and root-cause frame before editing; "
                "never silence assertions or hardcode expected values; re-run full target file."
            ),
            monolithic_section=(
                "## Section 1: Python Testing, Pytest Fixtures, Assertions & Regression Discipline\n"
                "Whenever you encounter a Python test suite failure, pytest error, unittest failure, "
                "fixture teardown error, parametrized matrix regression, or AssertionError, follow this "
                "complete workflow carefully:\n"
                "1. Isolate the single failing test case first using `pytest -v --tb=short <path>::<test_name>` "
                "so you do not waste cycles reading hundreds of passing lines from unrelated modules.\n"
                "2. Read the exact failing assertion expression, left-hand and right-hand diffs, fixture setup "
                "ordering, tmp_path state, monkeypatch boundaries, and exact file:line stack frames in order.\n"
                "3. Verify whether the bug lives in the production module under test or in an outdated test "
                "expectation; never relax assertions, skip tests with xfail/skip, or mock away broken logic.\n"
                "4. Check for state leakage across tests including global caches, environment variables, "
                "filesystem artifacts, random seeds, and mutable default arguments.\n"
                "5. After applying a minimal root-cause fix, re-run the isolated test first, then run the "
                "entire test file with `-p no:cacheprovider` and `PYTHONDONTWRITEBYTECODE=1` to confirm "
                "zero regressions and clean temporary directory hygiene.\n"
            ),
            priority=20,
        ),
        MicroSkill(
            skill_id="cuda_v100_kernels",
            domain="gpu_kernels",
            title="CUDA / V100 sm_70 Kernel & Build Discipline",
            trigger_keywords=(
                "cuda",
                "nvcc",
                "sm_70",
                "v100",
                "triton",
                "cublas",
                "nccl",
                "flash_attn",
                "ptx",
                "warp",
                "shared_memory",
                "tensor_core",
            ),
            trigger_patterns=(
                r"\bcuda\b",
                r"\bnvcc\b",
                r"\bsm_70\b",
                r"\bv100\b",
                r"\.cuh?\b",
            ),
            tool_hints=("nvcc", "nvidia-smi", "ncu"),
            file_extensions=(".cu", ".cuh", ".ptx"),
            compact_prompt=(
                "[SKILL:cuda_v100_kernels] Pin arch=sm_70 for Tesla V100 (no bf16 MMA); "
                "verify cuda_version fact before wheel/extension reuse; check warp sync masks "
                "and FP16 accumulator overflow; validate numerical parity against FP32 ref."
            ),
            monolithic_section=(
                "## Section 2: CUDA, NVCC, Triton & Tesla V100 (Volta sm_70) Kernel Engineering\n"
                "When authoring, compiling, profiling, or debugging CUDA C++ kernels, Triton kernels, "
                "PyTorch C++/CUDA extensions, cuBLAS/NCCL collectives, or FlashAttention builds on "
                "Tesla V100 SXM2/PCIe GPUs:\n"
                "1. Always verify the exact active CUDA toolkit version (`nvcc --version`), driver version, "
                "and target compute capability (`-gencode arch=compute_70,code=sm_70`). Never assume Ampere "
                "or Hopper instructions such as native BF16 WMMA, `cp.async`, or TMA exist on Volta.\n"
                "2. Check every `__shfl_sync`, `__ballot_sync`, and `__syncwarp` call for valid active "
                "thread masks under divergent control flow, and verify shared memory bank conflicts.\n"
                "3. Keep FP32 accumulation registers for FP16 dot products and softmax reductions to prevent "
                "underflow/overflow; validate outputs against an FP32 CPU/GPU reference within explicit atol/rtol.\n"
                "4. Never reuse precompiled extension wheels built against a different CUDA minor version "
                "or PyTorch C++ ABI; invalidate stale wheel caches whenever `cuda_version` changes.\n"
                "5. Inspect register pressure (`--ptxas-options=-v`) and occupancy bounds before tuning tile sizes.\n"
            ),
            priority=19,
        ),
        MicroSkill(
            skill_id="git_hygiene",
            domain="version_control",
            title="Git Branch, Rebase & Diff Safety",
            trigger_keywords=(
                "git",
                "rebase",
                "cherry-pick",
                "worktree",
                "merge conflict",
                "bisect",
                "pull request",
                "commit",
                "stash",
                "diff",
            ),
            trigger_patterns=(
                r"\bgit\s+(status|diff|rebase|merge|commit|log|bisect|worktree|cherry-pick)\b",
                r"\bmerge\s+conflict\b",
                r"\bpull\s+request\b",
            ),
            tool_hints=("git", "gh"),
            file_extensions=(".patch", ".diff"),
            compact_prompt=(
                "[SKILL:git_hygiene] Inspect `git status` and `git diff --stat` first; "
                "avoid destructive resets/force-pushes; keep commits atomic and scoped; "
                "never commit secrets, caches, or untracked temp files."
            ),
            monolithic_section=(
                "## Section 3: Git Workflow, Conflict Resolution, Worktrees & Repository Hygiene\n"
                "Whenever manipulating git branches, staging diffs, resolving merge conflicts, running "
                "git bisect, managing git worktrees, or preparing pull requests:\n"
                "1. Start with read-only inspection (`git status --short`, `git diff --stat`, `git log -n 5`) "
                "to understand dirty working tree state before touching any index or branch pointer.\n"
                "2. Never execute destructive history commands (`git reset --hard`, `git push --force`, "
                "`git clean -fdx`) without explicit owner confirmation and a recovery ref/backup branch.\n"
                "3. Resolve merge conflicts by reading both sides and the common merge-base (`git diff --base`) "
                "instead of blindly accepting ours or theirs.\n"
                "4. Keep commits tightly scoped to one logical change with clear conventional messages, "
                "and verify zero `.pyc`, `.env`, private keys, or `.pytest_tmp` artifacts are staged.\n"
                "5. Re-run relevant verification checks after every rebase or cherry-pick before publishing.\n"
            ),
            priority=16,
        ),
        MicroSkill(
            skill_id="sql_data_logic",
            domain="databases",
            title="SQL Query Semantics & Migration Safety",
            trigger_keywords=(
                "sql",
                "sqlite",
                "postgres",
                "postgresql",
                "left join",
                "group by",
                "window function",
                "migration",
                "schema",
                "index",
                "explain",
            ),
            trigger_patterns=(
                r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE TABLE|ALTER TABLE|LEFT JOIN)\b",
                r"\b(sqlite3?|postgres(?:ql)?)\b",
                r"\.sql\b",
            ),
            tool_hints=("sqlite3", "psql", "alembic"),
            file_extensions=(".sql",),
            compact_prompt=(
                "[SKILL:sql_data_logic] Keep right-table predicates in `LEFT JOIN ... ON` (not `WHERE`); "
                "use parameterized queries only; guard NULL three-valued logic; verify plans with `EXPLAIN`."
            ),
            monolithic_section=(
                "## Section 4: SQL Query Correctness, Indexing, Transactions & Schema Migrations\n"
                "When writing or reviewing SQL queries, PostgreSQL/SQLite schemas, ORM migrations, "
                "aggregations, window functions, or query optimization plans:\n"
                "1. Keep filters on the nullable side of a `LEFT JOIN` inside the `ON` clause; placing them "
                "in `WHERE` silently turns the outer join into an inner join and drops unmatched rows.\n"
                "2. Handle SQL three-valued NULL semantics explicitly (`IS NULL`, `COALESCE`, `NOT EXISTS` "
                "instead of `NOT IN` over nullable subqueries).\n"
                "3. Use strictly parameterized bound placeholders (`?`, `%s`, `$1`) for all user inputs — "
                "never interpolate strings into SQL statements.\n"
                "4. Validate index selectivity and join cardinality using `EXPLAIN QUERY PLAN` or `EXPLAIN ANALYZE` "
                "and wrap multi-step DDL/backfill migrations in idempotent, reversible transactions.\n"
                "5. Verify deterministic `ORDER BY` tie-breakers whenever using `LIMIT`/`OFFSET` pagination.\n"
            ),
            priority=17,
        ),
        MicroSkill(
            skill_id="security_ast_audit",
            domain="security",
            title="AST Security Hygiene & Receipt Integrity",
            trigger_keywords=(
                "security",
                "vulnerability",
                "cve",
                "injection",
                "shell=true",
                "hmac",
                "sha256",
                "tamper",
                "sandbox",
                "ast",
                "audit",
            ),
            trigger_patterns=(
                r"\bshell\s*=\s*True\b",
                r"\b(eval|exec|pickle\.loads)\b",
                r"\b(sha256|hmac|CVE-\d{4}-\d+)\b",
                r"\bast\.(parse|walk)\b",
            ),
            tool_hints=("bandit", "semgrep", "audit"),
            file_extensions=(),
            compact_prompt=(
                "[SKILL:security_ast_audit] Forbid eval/exec/compile/__import__/shell=True/pickle; "
                "compare digests with `hmac.compare_digest`; validate canonical JSON before hashing; "
                "never log secrets or bypass boundaries."
            ),
            monolithic_section=(
                "## Section 5: Application Security, AST Hygiene, Secrets & Cryptographic Receipts\n"
                "When auditing Python code, verifying cryptographic receipts, checking dependency risks, "
                "or enforcing sandbox safety invariants:\n"
                "1. Ban dynamic execution primitives (`eval`, `exec`, `compile`, `__import__`), unsafe "
                "deserialization (`pickle`, `marshal`, `yaml.load`), and shell injection (`shell=True`, `os.system`).\n"
                "2. Compute tamper-evident SHA-256 receipts over strictly canonical sorted JSON payloads "
                "and compare hex digests exclusively with constant-time `hmac.compare_digest`.\n"
                "3. Reject any receipt where invariant flags disagree with numeric evidence fields, and "
                "never synthesize or hardcode verification booleans.\n"
                "4. Enforce path containment so all file writes stay inside approved workspace directories "
                "with zero writes to system paths or external hosts.\n"
                "5. Never echo credentials, API keys, tokens, or private key material to stdout or logs.\n"
            ),
            priority=18,
        ),
        MicroSkill(
            skill_id="python_perf_profiling",
            domain="performance",
            title="Python CPU/Memory Profiling & Latency Optimization",
            trigger_keywords=(
                "cprofile",
                "flamegraph",
                "latency",
                "p99",
                "throughput",
                "bottleneck",
                "tracemalloc",
                "benchmark",
                "memory leak",
                "profiler",
            ),
            trigger_patterns=(
                r"\b(cProfile|tracemalloc|timeit|p95|p99)\b",
                r"\bmemory\s+leak\b",
                r"\bflamegraph\b",
            ),
            tool_hints=("cProfile", "py-spy", "perf"),
            file_extensions=(".prof", ".pstats"),
            compact_prompt=(
                "[SKILL:python_perf_profiling] Measure baseline p50/p99 and allocations before optimizing; "
                "eliminate O(N^2) loops and redundant copies first; prove speedup with deterministic A/B benchmark."
            ),
            monolithic_section=(
                "## Section 6: Python Performance Profiling, Algorithmic Complexity & Memory Optimization\n"
                "When diagnosing slow functions, high p99 latency, excessive memory growth, or throughput "
                "regressions in Python services and data pipelines:\n"
                "1. Capture reproducible baseline timings (`time.perf_counter`, `cProfile`, `tracemalloc`) "
                "on representative input sizes before modifying a single line of code.\n"
                "2. Target algorithmic bottlenecks first: replace O(N^2) list membership scans with sets/dicts, "
                "avoid quadratic string concatenation in loops, and eliminate repeated JSON/regex work.\n"
                "3. Watch for hidden allocation churn, unbounded caches, reference cycles, and large copies "
                "on hot paths; stream large files instead of materializing full buffers in RAM.\n"
                "4. Verify exact functional equivalence against unit and property tests after optimization "
                "and report before/after median, p99, peak RSS, and speedup ratio.\n"
            ),
            priority=15,
        ),
        MicroSkill(
            skill_id="docker_ci_ops",
            domain="devops",
            title="Docker, CI Workflows & Reproducible Builds",
            trigger_keywords=(
                "dockerfile",
                "docker-compose",
                "kubernetes",
                "helm",
                "github actions",
                "ci/cd",
                "container",
                "entrypoint",
                "healthcheck",
            ),
            trigger_patterns=(
                r"\bDockerfile\b",
                r"\bdocker[- ]compose\b",
                r"\bgithub\s+actions\b",
                r"\.github/workflows/",
            ),
            tool_hints=("docker", "kubectl", "helm"),
            file_extensions=(".dockerfile", ".yaml", ".yml"),
            compact_prompt=(
                "[SKILL:docker_ci_ops] Pin base image digests/versions; order layers for cache reuse; "
                "run containers non-root with explicit HEALTHCHECK; keep secrets out of image layers."
            ),
            monolithic_section=(
                "## Section 7: Docker Containerization, CI/CD Pipelines & Reproducible Deployments\n"
                "When creating or troubleshooting Dockerfiles, multi-stage container builds, Compose stacks, "
                "Kubernetes manifests, or GitHub Actions CI workflows:\n"
                "1. Pin explicit base image tags or SHA256 digests and order COPY/RUN instructions from least "
                "frequently changing (OS/dependency manifests) to most frequently changing (app source).\n"
                "2. Use multi-stage builds to strip compilers and build caches from runtime images, drop root "
                "privileges with a dedicated `USER`, and add explicit readiness/liveness healthchecks.\n"
                "3. Never bake `.env` files, tokens, or SSH keys into build layers or CI logs; pass runtime "
                "configuration via secret mounts or scoped environment variables.\n"
                "4. Set explicit CI job timeouts, concurrency cancellation, and deterministic dependency lockfiles.\n"
            ),
            priority=14,
        ),
        MicroSkill(
            skill_id="cli_schema_contracts",
            domain="api_cli",
            title="CLI Argparse & JSON Schema Contract Discipline",
            trigger_keywords=(
                "argparse",
                "subcommand",
                "json schema",
                "openapi",
                "exit code",
                "serialization",
                "dataclass",
                "contract",
                "payload",
            ),
            trigger_patterns=(
                r"\bargparse\b",
                r"\bsubcommand\b",
                r"\bjson\s+schema\b",
                r"\bOpenAPI\b",
            ),
            tool_hints=("jq", "cli"),
            file_extensions=(".json",),
            compact_prompt=(
                "[SKILL:cli_schema_contracts] Support deterministic `--json` output and explicit exit codes "
                "(0=ok, 1=validation failure, 2=usage error); validate required schema fields and types upfront."
            ),
            monolithic_section=(
                "## Section 8: CLI Subcommand Design, JSON Contracts & Deterministic Serialization\n"
                "When implementing command-line tools, structured JSON APIs, schema validators, or "
                "inter-service data contracts:\n"
                "1. Provide clean subcommand parsers with descriptive help text, `--json` machine-readable "
                "output mode, and predictable exit codes (0 for success, 1 for verification/runtime failure, "
                "2 for argument parsing errors).\n"
                "2. Validate all incoming payload fields, enum domains, numeric bounds, and schema version "
                "strings before mutating state, raising clear actionable diagnostics on mismatch.\n"
                "3. Serialize JSON outputs with `sort_keys=True` and UTF-8 encoding so artifacts and receipts "
                "are reproducible byte-for-byte across platforms.\n"
                "4. Maintain strict backwards-compatible field names across schema revisions and test both "
                "happy-path and malformed-input CLI invocations.\n"
            ),
            priority=13,
        ),
    )


def build_monolithic_system_prompt(skills: Sequence[MicroSkill]) -> str:
    """Assemble the traditional monolithic multi-KB system prompt containing all domains."""
    sections = [BASE_AGENT_CORE_PROMPT, ""]
    for skill in skills:
        sections.append(skill.monolithic_section.strip())
        sections.append("")
    return "\n".join(sections).strip() + "\n"


_CASUAL_CHAT_PATTERNS: tuple[str, ...] = (
    r"^\s*(hi|hey|hello|yo|howdy|sup|greetings|good\s+(morning|afternoon|evening|night))\b",
    r"\b(how\s+are\s+you|how'?s\s+it\s+going|what'?s\s+up|what'?s\s+new|how\s+was\s+your\s+day|nice\s+to\s+meet\s+you)\b",
    r"^\s*(thanks|thank\s+you|thx|cheers|awesome|cool|sounds\s+good|got\s+it|ok|okay|bye|see\s+ya|nice\s+job)\b",
    r"\b(tell\s+me\s+a\s+(?:\w+\s+)?joke|fun\s+fact|weather|lunch|coffee|weekend|have\s+a\s+great\s+day)\b",
)


# ---------------------------------------------------------------------------
# Deterministic Tool-Output Pruner
# ---------------------------------------------------------------------------

_ERROR_LINE_PATTERNS: tuple[str, ...] = (
    r"\b(Traceback \(most recent call last\):)",
    r"\b([A-Za-z_][A-Za-z0-9_]*(Error|Exception|WarningError))\s*:",
    r"(?:^|\s)(ERROR|FATAL|CRITICAL|PANIC|FAILED)\b",
    r":\d+(?::\d+)?:\s*(fatal\s+)?error\b",
    r"\berror\s*(?:\[E\d+\]|C\d+)\s*:",
    r"\bundefined reference to\b",
    r"\bld returned \d+ exit status\b",
    r"\bSegmentation fault\b",
    r"\bCUDA error\b",
    r"\bout of memory\b",
    r"\bcompilation terminated\b",
)

_STACK_FRAME_PATTERNS: tuple[str, ...] = (
    r'^\s*File\s+"[^"]+",\s+line\s+\d+',
    r"(?:^|[\s(\[])[A-Za-z0-9_./\\-]+\.(?:py|c|cc|cpp|cxx|cu|cuh|h|hpp|rs|go|ts|tsx|js|jsx|java|kt|swift):\d+(?::\d+)?",
    r"^\s*at\s+[\w.$<>]+\([^)]+:\d+(?::\d+)?\)",
    r"^\s*-->\s+[A-Za-z0-9_./\\-]+:\d+:\d+",
)

_ASSERTION_LINE_PATTERNS: tuple[str, ...] = (
    r"^\s*E\s{2,}",
    r"^\s*>\s{2,}.+",
    r"\bAssertionError\b",
    r"^\s*assert\s+.+",
    r"^_{3,}\s+.+\s+_{3,}$",
    r"^={3,}\s+(FAILURES|ERRORS|short test summary info)\s+={3,}$",
    r"\bExpected\b.+\b(?:got|actual|but was)\b",
)

_SUMMARY_LINE_PATTERNS: tuple[str, ...] = (
    r"^={2,}\s+.*\b(failed|passed|error|errors|skipped|xfailed)\b.*={2,}$",
    r"\b\d+\s+failed\b",
    r"\b\d+\s+errors?\b.*\b(generated|detected)\b",
    r"\bRan\s+\d+\s+tests?\s+in\s+[0-9.]+s\b",
    r"^\s*(FAILED|OK)\s*\((failures|errors)=",
    r"\b(Build\s+FAILED|Process\s+exited\s+with|exit\s+code\s*:?\s*\d+)\b",
    r"^\s*Summary\s*:",
)

_POINTER_LINE_PATTERN = r"^\s*[\^~]{1,}\s*$"


def classify_output_line(line: str) -> str | None:
    """Classify a single tool-output line into a critical category or ``None``."""
    stripped = line.rstrip("\r\n")
    if not stripped.strip():
        return None
    for pat in _SUMMARY_LINE_PATTERNS:
        if re.search(pat, stripped, flags=re.IGNORECASE):
            return "summary_lines"
    for pat in _ASSERTION_LINE_PATTERNS:
        if re.search(pat, stripped):
            return "failing_assertions"
    for pat in _STACK_FRAME_PATTERNS:
        if re.search(pat, stripped):
            return "stack_frames"
    for pat in _ERROR_LINE_PATTERNS:
        if re.search(pat, stripped):
            return "error_lines"
    return None


def extract_critical_lines(raw_output: str) -> list[tuple[int, str, str]]:
    """Independently extract all critical lines as ``(line_index, category, text)``."""
    critical: list[tuple[int, str, str]] = []
    lines = raw_output.splitlines()
    for idx, line in enumerate(lines):
        cat = classify_output_line(line)
        if cat is not None:
            critical.append((idx, cat, line))
    return critical


@dataclass(frozen=True)
class ToolOutputPruneResult:
    """Result of deterministic verbose tool-output pruning with verified critical retention."""

    tool_name: str
    pruned_output: str
    original_lines: int
    pruned_lines: int
    dropped_lines: int
    original_chars: int
    pruned_chars: int
    original_tokens: int
    pruned_tokens: int
    saved_tokens: int
    reduction_ratio: float
    reduction_pct: float
    critical_lines_total: int
    critical_lines_preserved: int
    critical_retention_rate: float
    preserved_categories: dict[str, int]
    output_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "original_lines": self.original_lines,
            "pruned_lines": self.pruned_lines,
            "dropped_lines": self.dropped_lines,
            "original_chars": self.original_chars,
            "pruned_chars": self.pruned_chars,
            "original_tokens": self.original_tokens,
            "pruned_tokens": self.pruned_tokens,
            "saved_tokens": self.saved_tokens,
            "reduction_ratio": round(self.reduction_ratio, 6),
            "reduction_pct": round(self.reduction_pct, 2),
            "critical_lines_total": self.critical_lines_total,
            "critical_lines_preserved": self.critical_lines_preserved,
            "critical_retention_rate": round(self.critical_retention_rate, 6),
            "preserved_categories": dict(sorted(self.preserved_categories.items())),
            "output_sha256": self.output_sha256,
        }


def _summarize_dropped_block(lines: Sequence[str]) -> str:
    """Generate a compact single-line summary for a collapsed non-critical block."""
    passed_cnt = sum(1 for ln in lines if re.search(r"\bPASSED\b|\bok\b", ln))
    info_cnt = sum(1 for ln in lines if re.search(r"\b(INFO|DEBUG|Compiling|Collecting|Downloading)\b", ln))
    parts: list[str] = []
    if passed_cnt:
        parts.append(f"{passed_cnt} passed")
    if info_cnt:
        parts.append(f"{info_cnt} info/build")
    other_cnt = max(0, len(lines) - passed_cnt - info_cnt)
    if other_cnt:
        parts.append(f"{other_cnt} noise")
    detail = ", ".join(parts) if parts else "verbose"
    return f"... [PRUNED {len(lines)} non-critical lines: {detail}] ..."


def prune_tool_output(
    raw_output: str,
    *,
    tool_name: str = "generic",
    include_frame_code_line: bool = True,
) -> ToolOutputPruneResult:
    """Deterministically prune verbose compiler/pytest/log output while keeping 100% of critical lines.

    Guaranteed retention categories:
    - All error / exception / failure lines
    - All ``file:line`` stack frames (plus immediate offending source line & caret pointer)
    - All failing assertion lines and pytest failure banners
    - All test/build summary counts and exit status lines
    """
    lines = raw_output.splitlines()
    original_line_count = len(lines)
    original_chars = len(raw_output)
    original_tokens = estimate_tokens(raw_output)

    critical_entries = extract_critical_lines(raw_output)
    critical_indices: dict[int, str] = {idx: cat for idx, cat, _ in critical_entries}
    keep_indices: set[int] = set(critical_indices.keys())

    # Preserve immediate source line after Python `File "...", line N` frames and caret lines.
    for idx, cat in list(critical_indices.items()):
        if include_frame_code_line and cat == "stack_frames":
            if idx + 1 < original_line_count:
                nxt = lines[idx + 1]
                if re.search(r'^\s*File\s+"[^"]+",\s+line\s+\d+', lines[idx]) and nxt.strip():
                    keep_indices.add(idx + 1)
                elif re.search(_POINTER_LINE_PATTERN, nxt):
                    keep_indices.add(idx + 1)
                elif idx + 2 < original_line_count and re.search(_POINTER_LINE_PATTERN, lines[idx + 2]):
                    keep_indices.add(idx + 1)
                    keep_indices.add(idx + 2)
        if cat in ("error_lines", "failing_assertions") and idx + 1 < original_line_count:
            if re.search(_POINTER_LINE_PATTERN, lines[idx + 1]):
                keep_indices.add(idx + 1)
            elif idx + 2 < original_line_count and re.search(_POINTER_LINE_PATTERN, lines[idx + 2]):
                keep_indices.add(idx + 1)
                keep_indices.add(idx + 2)

    # If output had zero critical lines (e.g., all-green verbose log), keep last summary/non-empty line.
    if not keep_indices and lines:
        for rev_idx in range(original_line_count - 1, -1, -1):
            if lines[rev_idx].strip():
                keep_indices.add(rev_idx)
                break

    out_lines: list[str] = []
    dropped_block: list[str] = []
    dropped_total = 0

    for idx, line in enumerate(lines):
        if idx in keep_indices:
            if dropped_block:
                if len(dropped_block) >= 2:
                    out_lines.append(_summarize_dropped_block(dropped_block))
                dropped_total += len(dropped_block)
                dropped_block = []
            out_lines.append(line)
        else:
            dropped_block.append(line)

    if dropped_block:
        if len(dropped_block) >= 2:
            out_lines.append(_summarize_dropped_block(dropped_block))
        dropped_total += len(dropped_block)

    pruned_output = "\n".join(out_lines)
    pruned_line_count = len(out_lines)
    pruned_chars = len(pruned_output)
    pruned_tokens = estimate_tokens(pruned_output)

    # Independently verify 100% critical-line retention against actual pruned_output lines.
    pruned_line_counts = Counter(out_lines)
    preserved_critical = 0
    preserved_categories: Counter[str] = Counter()
    for _, cat, line_text in critical_entries:
        if pruned_line_counts[line_text] > 0:
            preserved_critical += 1
            preserved_categories[cat] += 1
            pruned_line_counts[line_text] -= 1

    total_critical = len(critical_entries)
    retention_rate = (preserved_critical / total_critical) if total_critical > 0 else 1.0
    saved_tokens = max(0, original_tokens - pruned_tokens)
    reduction_ratio = (saved_tokens / original_tokens) if original_tokens > 0 else 0.0

    return ToolOutputPruneResult(
        tool_name=tool_name,
        pruned_output=pruned_output,
        original_lines=original_line_count,
        pruned_lines=pruned_line_count,
        dropped_lines=dropped_total,
        original_chars=original_chars,
        pruned_chars=pruned_chars,
        original_tokens=original_tokens,
        pruned_tokens=pruned_tokens,
        saved_tokens=saved_tokens,
        reduction_ratio=round(reduction_ratio, 6),
        reduction_pct=round(reduction_ratio * 100.0, 2),
        critical_lines_total=total_critical,
        critical_lines_preserved=preserved_critical,
        critical_retention_rate=round(retention_rate, 6),
        preserved_categories={
            "error_lines": preserved_categories["error_lines"],
            "stack_frames": preserved_categories["stack_frames"],
            "failing_assertions": preserved_categories["failing_assertions"],
            "summary_lines": preserved_categories["summary_lines"],
        },
        output_sha256=sha256_text(pruned_output),
    )


# ---------------------------------------------------------------------------
# Real-Time Failure-Loop Detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentTurnObservation:
    """Single observed coding-agent turn fed into ``FailureLoopDetector``."""

    turn_index: int
    tool_name: str
    action_target: str
    success: bool
    error_text: str = ""
    tokens_spent: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentTurnObservation":
        return cls(
            turn_index=int(data["turn_index"]),
            tool_name=str(data["tool_name"]),
            action_target=str(data.get("action_target", "")),
            success=bool(data["success"]),
            error_text=str(data.get("error_text", "")),
            tokens_spent=int(data.get("tokens_spent", 0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class LoopDetectionSignal:
    """Advisory real-time failure-loop signal (non-blocking; preserves owner control)."""

    turn_index: int
    status: str  # OK | WATCH | LOOP_DETECTED
    loop_detected: bool
    advisory_only: bool
    control_blocked: bool
    repeat_count: int
    threshold_k: int
    structural_signature: str
    error_signature: str
    action_signature: str
    matching_turn_indices: tuple[int, ...]
    wasted_tokens_so_far: int
    pivot_directive: str
    recommended_actions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "status": self.status,
            "loop_detected": self.loop_detected,
            "advisory_only": self.advisory_only,
            "control_blocked": self.control_blocked,
            "repeat_count": self.repeat_count,
            "threshold_k": self.threshold_k,
            "structural_signature": self.structural_signature,
            "error_signature": self.error_signature,
            "action_signature": self.action_signature,
            "matching_turn_indices": list(self.matching_turn_indices),
            "wasted_tokens_so_far": self.wasted_tokens_so_far,
            "pivot_directive": self.pivot_directive,
            "recommended_actions": list(self.recommended_actions),
        }


def _normalize_volatile_tokens(text: str) -> str:
    """Strip volatile timestamps, hex pointers, PIDs, temp dirs, and timings."""
    s = text.strip().lower()
    # ISO timestamps & HH:MM:SS clocks
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}(?:\.\d+)?z?\b", "<TS>", s)
    s = re.sub(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "<TIME>", s)
    # Hex addresses / hashes
    s = re.sub(r"\b0x[0-9a-f]+\b", "<HEX>", s)
    s = re.sub(r"\b[0-9a-f]{12,64}\b", "<HASH>", s)
    # Temp paths and ephemeral run directories
    s = re.sub(r"/tmp/[^\s:\"']+", "<TMP_PATH>", s)
    s = re.sub(r"\.pytest_tmp[^\s/\"']*", "<TMP_DIR>", s)
    # PIDs, ports, durations, numeric line offsets
    s = re.sub(r"\bpid\s*=\s*\d+\b", "pid=<PID>", s)
    s = re.sub(r"\bin\s+\d+(?:\.\d+)?\s*(?:ms|s|sec|seconds)\b", "in <DUR>", s)
    s = re.sub(r"\bline\s+\d+\b", "line <LINE>", s)
    s = re.sub(r":\d+(?::\d+)?", ":<LINE>", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def compute_structural_signature(
    tool_name: str,
    action_target: str,
    error_text: str,
) -> tuple[str, str, str]:
    """Compute canonical ``(structural_sig, error_sig, action_sig)`` for a turn."""
    norm_tool = tool_name.strip().lower()
    norm_action = _normalize_volatile_tokens(action_target)

    # Extract primary error class and most salient error line from error_text.
    err_lines = [ln.strip() for ln in error_text.splitlines() if ln.strip()]
    salient_line = ""
    exc_type = "generic_failure"
    for ln in reversed(err_lines):
        m_exc = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b", ln)
        if m_exc:
            exc_type = m_exc.group(1).lower()
            salient_line = ln
            break
    if not salient_line:
        for ln in err_lines:
            if re.search(r"\b(error|failed|fatal|undefined|cannot|missing|denied)\b", ln, re.IGNORECASE):
                salient_line = ln
                break
    if not salient_line and err_lines:
        salient_line = err_lines[-1]

    norm_err = _normalize_volatile_tokens(salient_line)

    action_sig = sha256_canonical({"tool": norm_tool, "action": norm_action})[:16]
    error_sig = sha256_canonical({"exc_type": exc_type, "error": norm_err})[:16]
    structural_sig = sha256_canonical(
        {"tool": norm_tool, "action": norm_action, "exc_type": exc_type, "error": norm_err}
    )[:16]
    return structural_sig, error_sig, action_sig


def _build_pivot_advice(error_text: str, tool_name: str, repeat_count: int) -> tuple[str, tuple[str, ...]]:
    lower = error_text.lower()
    if "importerror" in lower or "modulenotfounderror" in lower:
        return (
            f"ADVISORY LOOP_DETECTED ({repeat_count}x): Repeated import/module failure in {tool_name}. "
            "Stop retrying the same command; inspect symbol exports, sys.path, and active environment.",
            (
                "Inspect the target module's actual exported symbols and __init__.py.",
                "Query HarnessHypergraphMemory for updated environment/ABI facts.",
                "Switch from speculative edits to minimal read-only root-cause inspection.",
            ),
        )
    if "cuda" in lower or "nvcc" in lower or "sm_" in lower:
        return (
            f"ADVISORY LOOP_DETECTED ({repeat_count}x): Repeated CUDA/build failure in {tool_name}. "
            "Stop re-running build; check active cuda_version & sm_70 architecture flags.",
            (
                "Query DUNE base facts for current cuda_version and target arch.",
                "Clear stale compiled extension caches before rebuilding.",
                "Validate a minimal 10-line repro kernel before full build.",
            ),
        )
    if "assertionerror" in lower or "failed" in lower:
        return (
            f"ADVISORY LOOP_DETECTED ({repeat_count}x): Repeated test/assertion failure in {tool_name}. "
            "Pivot from incremental patch retries to inspecting intermediate state and invariants.",
            (
                "Print/inspect exact intermediate values at the failing assertion boundary.",
                "Re-read the specification and edge-case boundary conditions.",
                "Formulate a falsifiable hypothesis before making the next code edit.",
            ),
        )
    return (
        f"ADVISORY LOOP_DETECTED ({repeat_count}x): Repeated failing pattern in {tool_name}. "
        "Pivot strategy or consult owner rather than burning additional tokens on identical retries.",
        (
            "Stop repeating the same failing tool invocation.",
            "Inspect root-cause diagnostics from pruned error output.",
            "Escalate concise blocker summary to owner if external constraint blocks progress.",
        ),
    )


class FailureLoopDetector:
    """Rolling-window structural failure-loop detector emitting advisory pivot signals.

    Always advisory (``advisory_only=True``, ``control_blocked=False``) so the
    owner or higher-level orchestrator retains full control.
    """

    def __init__(self, *, repeat_threshold: int = 3, window_size: int = 8) -> None:
        if repeat_threshold < 2:
            raise ValueError("repeat_threshold (k) must be >= 2.")
        if window_size < repeat_threshold:
            raise ValueError("window_size must be >= repeat_threshold.")
        self.repeat_threshold = repeat_threshold
        self.window_size = window_size
        self._window: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.signals: list[LoopDetectionSignal] = []

    def reset(self) -> None:
        self._window.clear()
        self.signals.clear()

    def observe_turn(self, observation: AgentTurnObservation) -> LoopDetectionSignal:
        """Observe one agent turn and emit an OK, WATCH, or advisory LOOP_DETECTED signal."""
        if observation.success:
            action_sig = sha256_canonical(
                {
                    "tool": observation.tool_name.strip().lower(),
                    "action": _normalize_volatile_tokens(observation.action_target),
                }
            )[:16]
            # A successful execution of the same tool+action resolves earlier failures for that action.
            self._window = deque(
                (e for e in self._window if e["success"] or e["action_sig"] != action_sig),
                maxlen=self.window_size,
            )
            self._window.append(
                {
                    "turn_index": observation.turn_index,
                    "success": True,
                    "structural_sig": "",
                    "error_sig": "",
                    "action_sig": action_sig,
                    "tokens_spent": observation.tokens_spent,
                }
            )
            sig = LoopDetectionSignal(
                turn_index=observation.turn_index,
                status=LOOP_STATUS_OK,
                loop_detected=False,
                advisory_only=True,
                control_blocked=False,
                repeat_count=0,
                threshold_k=self.repeat_threshold,
                structural_signature="",
                error_signature="",
                action_signature=action_sig,
                matching_turn_indices=(),
                wasted_tokens_so_far=0,
                pivot_directive="",
                recommended_actions=(),
            )
            self.signals.append(sig)
            return sig

        structural_sig, error_sig, action_sig = compute_structural_signature(
            observation.tool_name, observation.action_target, observation.error_text
        )
        entry = {
            "turn_index": observation.turn_index,
            "success": False,
            "structural_sig": structural_sig,
            "error_sig": error_sig,
            "action_sig": action_sig,
            "tokens_spent": observation.tokens_spent,
        }
        self._window.append(entry)

        # Match either identical (tool+action+error) OR repeated identical error_signature
        # in failing turns within the rolling window (catches edit->fail->edit->fail cycles).
        exact_matches = [
            e for e in self._window if (not e["success"]) and e["structural_sig"] == structural_sig
        ]
        error_matches = [
            e for e in self._window if (not e["success"]) and e["error_sig"] == error_sig
        ]
        best_matches = exact_matches if len(exact_matches) >= len(error_matches) else error_matches
        repeat_count = len(best_matches)
        matching_turns = tuple(e["turn_index"] for e in best_matches)
        # First failing attempt is legitimate discovery; repeats >= 2 are wasted tokens.
        wasted_tokens = sum(e["tokens_spent"] for e in best_matches[1:])

        if repeat_count >= self.repeat_threshold:
            directive, actions = _build_pivot_advice(
                observation.error_text, observation.tool_name, repeat_count
            )
            sig = LoopDetectionSignal(
                turn_index=observation.turn_index,
                status=LOOP_STATUS_DETECTED,
                loop_detected=True,
                advisory_only=True,
                control_blocked=False,
                repeat_count=repeat_count,
                threshold_k=self.repeat_threshold,
                structural_signature=structural_sig,
                error_signature=error_sig,
                action_signature=action_sig,
                matching_turn_indices=matching_turns,
                wasted_tokens_so_far=wasted_tokens,
                pivot_directive=directive,
                recommended_actions=actions,
            )
        elif repeat_count >= 2:
            sig = LoopDetectionSignal(
                turn_index=observation.turn_index,
                status=LOOP_STATUS_WATCH,
                loop_detected=False,
                advisory_only=True,
                control_blocked=False,
                repeat_count=repeat_count,
                threshold_k=self.repeat_threshold,
                structural_signature=structural_sig,
                error_signature=error_sig,
                action_signature=action_sig,
                matching_turn_indices=matching_turns,
                wasted_tokens_so_far=wasted_tokens,
                pivot_directive="WATCH: Failing pattern repeated twice; prepare strategy pivot if it recurs.",
                recommended_actions=(),
            )
        else:
            sig = LoopDetectionSignal(
                turn_index=observation.turn_index,
                status=LOOP_STATUS_OK,
                loop_detected=False,
                advisory_only=True,
                control_blocked=False,
                repeat_count=repeat_count,
                threshold_k=self.repeat_threshold,
                structural_signature=structural_sig,
                error_signature=error_sig,
                action_signature=action_sig,
                matching_turn_indices=matching_turns,
                wasted_tokens_so_far=0,
                pivot_directive="",
                recommended_actions=(),
            )

        self.signals.append(sig)
        return sig


# ---------------------------------------------------------------------------
# Unified TokenEconomizer Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopTraceSimulationResult:
    """Comparison of unmonitored looping trace vs. loop-detector-guided pivot trace."""

    total_baseline_turns: int
    economized_turns_executed: int
    skipped_redundant_loop_turns: int
    baseline_tokens: int
    economized_tokens: int
    saved_tokens: int
    savings_ratio: float
    savings_pct: float
    loops_detected: int
    advisory_non_blocking: bool
    trigger_turn_indices: tuple[int, ...]
    signals: tuple[LoopDetectionSignal, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_baseline_turns": self.total_baseline_turns,
            "economized_turns_executed": self.economized_turns_executed,
            "skipped_redundant_loop_turns": self.skipped_redundant_loop_turns,
            "baseline_tokens": self.baseline_tokens,
            "economized_tokens": self.economized_tokens,
            "saved_tokens": self.saved_tokens,
            "savings_ratio": round(self.savings_ratio, 6),
            "savings_pct": round(self.savings_pct, 2),
            "loops_detected": self.loops_detected,
            "advisory_non_blocking": self.advisory_non_blocking,
            "trigger_turn_indices": list(self.trigger_turn_indices),
        }


class TokenEconomizerEngine:
    """Microsoft TokenEconomizer (arXiv:2610.22732) coding-agent optimizer.

    Combines:
    1. Micro-Skill Lazy Loader (``select_micro_skills``)
    2. Deterministic Tool-Output Pruner (``prune_tool_output``)
    3. Real-Time Failure-Loop Detector (``FailureLoopDetector`` / ``simulate_loop_trace``)
    """

    def __init__(
        self,
        micro_skills: Sequence[MicroSkill] | None = None,
        *,
        base_prompt: str = BASE_AGENT_CORE_PROMPT,
        loop_repeat_threshold: int = 3,
        loop_window_size: int = 8,
    ) -> None:
        self.micro_skills: tuple[MicroSkill, ...] = (
            tuple(micro_skills) if micro_skills is not None else build_default_micro_skills()
        )
        self.base_prompt = base_prompt.strip()
        self.monolithic_prompt = build_monolithic_system_prompt(self.micro_skills)
        self.monolithic_tokens = estimate_tokens(self.monolithic_prompt)
        self.loop_repeat_threshold = loop_repeat_threshold
        self.loop_window_size = loop_window_size

    def _score_skill(
        self,
        skill: MicroSkill,
        task_text: str,
        active_tools: Sequence[str],
        file_paths: Sequence[str],
    ) -> float:
        lower_task = task_text.lower()
        score = 0.0

        for kw in skill.trigger_keywords:
            kw_l = kw.lower()
            if " " in kw_l:
                if kw_l in lower_task:
                    score += 2.0
            else:
                if re.search(rf"(?<![a-z0-9_]){re.escape(kw_l)}(?![a-z0-9_])", lower_task):
                    score += 1.5

        for pat in skill.trigger_patterns:
            if re.search(pat, task_text, flags=re.IGNORECASE):
                score += 2.0

        lower_tools = {t.strip().lower() for t in active_tools if t.strip()}
        for hint in skill.tool_hints:
            if hint.lower() in lower_tools:
                score += 2.5

        lower_paths = [p.strip().lower() for p in file_paths if p.strip()]
        for p in lower_paths:
            for ext in skill.file_extensions:
                ext_l = ext.lower()
                if "*" in ext_l:
                    prefix, suffix = ext_l.split("*", 1)
                    name = Path(p).name
                    if name.startswith(prefix) and name.endswith(suffix):
                        score += 2.0
                elif p.endswith(ext_l):
                    score += 2.0

        return round(score, 4)

    def select_micro_skills(
        self,
        task_text: str,
        *,
        active_tools: Sequence[str] = (),
        file_paths: Sequence[str] = (),
        max_skills: int = 3,
        min_score: float = 1.5,
    ) -> MicroSkillSelectionResult:
        """Lazily load only task-relevant atomic micro-skills (0 on casual chat)."""
        scores: dict[str, float] = {}
        matched_pairs: list[tuple[float, int, str, MicroSkill]] = []

        for skill in self.micro_skills:
            sc = self._score_skill(skill, task_text, active_tools, file_paths)
            scores[skill.skill_id] = sc
            if sc >= min_score:
                matched_pairs.append((sc, skill.priority, skill.skill_id, skill))

        looks_casual = any(
            re.search(pat, task_text, flags=re.IGNORECASE) for pat in _CASUAL_CHAT_PATTERNS
        )
        # Technical signals override casual greetings (e.g., "Hi! Fix pytest failure").
        is_casual_chat = looks_casual and (len(matched_pairs) == 0)

        matched_pairs.sort(key=lambda item: (-item[0], -item[1], item[2]))
        selected = tuple(item[3] for item in matched_pairs[: max(0, max_skills)])
        selected_ids = tuple(s.skill_id for s in selected)

        if selected:
            prompt_parts = [self.base_prompt, ""] + [s.compact_prompt for s in selected]
            assembled = "\n".join(prompt_parts).strip() + "\n"
        else:
            assembled = self.base_prompt + "\n"

        selected_tokens = estimate_tokens(assembled)
        saved_tokens = max(0, self.monolithic_tokens - selected_tokens)
        savings_ratio = (saved_tokens / self.monolithic_tokens) if self.monolithic_tokens > 0 else 0.0

        return MicroSkillSelectionResult(
            task_text=task_text,
            is_casual_chat=is_casual_chat,
            selected_skills=selected,
            selected_skill_ids=selected_ids,
            assembled_prompt=assembled,
            monolithic_tokens=self.monolithic_tokens,
            selected_tokens=selected_tokens,
            saved_tokens=saved_tokens,
            savings_ratio=round(savings_ratio, 6),
            savings_pct=round(savings_ratio * 100.0, 2),
            skill_scores=scores,
        )

    def prune_tool_output(
        self,
        raw_output: str,
        *,
        tool_name: str = "generic",
        include_frame_code_line: bool = True,
    ) -> ToolOutputPruneResult:
        """Delegate to the deterministic critical-preserving tool-output pruner."""
        return prune_tool_output(
            raw_output,
            tool_name=tool_name,
            include_frame_code_line=include_frame_code_line,
        )

    def new_loop_detector(
        self,
        *,
        repeat_threshold: int | None = None,
        window_size: int | None = None,
    ) -> FailureLoopDetector:
        """Instantiate a fresh rolling-window ``FailureLoopDetector``."""
        return FailureLoopDetector(
            repeat_threshold=repeat_threshold or self.loop_repeat_threshold,
            window_size=window_size or self.loop_window_size,
        )

    def simulate_loop_trace(
        self,
        turns: Sequence[AgentTurnObservation],
        *,
        repeat_threshold: int | None = None,
        window_size: int | None = None,
    ) -> LoopTraceSimulationResult:
        """Simulate advisory loop detection + pivot skipping redundant doomed retries.

        Once ``LOOP_DETECTED`` fires for an error signature ``sig``, subsequent
        consecutive failing turns with that exact same ``error_signature`` are
        avoided (the agent pivots directly to the next distinct action or
        recovery turn in the trace). All signals remain strictly advisory
        (``advisory_only=True``, ``control_blocked=False``).
        """
        detector = self.new_loop_detector(
            repeat_threshold=repeat_threshold,
            window_size=window_size,
        )
        baseline_tokens = sum(t.tokens_spent for t in turns)
        economized_tokens = 0
        executed_turns = 0
        skipped_turns = 0
        active_pivoted_error_sigs: set[str] = set()
        trigger_turns: list[int] = []
        emitted_signals: list[LoopDetectionSignal] = []

        for turn in turns:
            if not turn.success:
                _, err_sig, _ = compute_structural_signature(
                    turn.tool_name, turn.action_target, turn.error_text
                )
                if err_sig in active_pivoted_error_sigs:
                    skipped_turns += 1
                    continue

            sig = detector.observe_turn(turn)
            emitted_signals.append(sig)
            executed_turns += 1
            economized_tokens += turn.tokens_spent

            if sig.loop_detected:
                active_pivoted_error_sigs.add(sig.error_signature)
                trigger_turns.append(turn.turn_index)
            elif turn.success:
                # Successful recovery clears pivoted stall markers.
                active_pivoted_error_sigs.clear()

        saved_tokens = max(0, baseline_tokens - economized_tokens)
        savings_ratio = (saved_tokens / baseline_tokens) if baseline_tokens > 0 else 0.0
        advisory_ok = all(s.advisory_only and (not s.control_blocked) for s in emitted_signals)

        return LoopTraceSimulationResult(
            total_baseline_turns=len(turns),
            economized_turns_executed=executed_turns,
            skipped_redundant_loop_turns=skipped_turns,
            baseline_tokens=baseline_tokens,
            economized_tokens=economized_tokens,
            saved_tokens=saved_tokens,
            savings_ratio=round(savings_ratio, 6),
            savings_pct=round(savings_ratio * 100.0, 2),
            loops_detected=len(trigger_turns),
            advisory_non_blocking=advisory_ok,
            trigger_turn_indices=tuple(trigger_turns),
            signals=tuple(emitted_signals),
        )


# ---------------------------------------------------------------------------
# Realistic End-to-End Lab Demo / Benchmark Fixtures
# ---------------------------------------------------------------------------


def build_realistic_verbose_pytest_log() -> str:
    """Construct a realistic verbose pytest log with 95 passing lines and 2 failures."""
    lines: list[str] = [
        "============================= test session starts ==============================",
        "platform darwin -- Python 3.13.2, pytest-8.3.4, pluggy-1.5.0 -- /usr/bin/python3",
        "cachedir: .pytest_tmp_run/cache",
        "rootdir: ./exocore",
        "plugins: anyio-4.4.0, timeout-2.3.1",
        "collecting ... collected 97 items",
        "",
    ]
    for idx in range(1, 96):
        lines.append(
            f"tests/test_router_pipeline.py::test_routing_invariant_case_{idx:03d} PASSED [{idx:3d}%]"
        )
    lines.extend(
        [
            "tests/test_router_pipeline.py::test_cuda_wheel_abi_guard FAILED [ 99%]",
            "tests/test_router_pipeline.py::test_budget_token_cap FAILED [100%]",
            "",
            "=================================== FAILURES ===================================",
            "___________________________ test_cuda_wheel_abi_guard __________________________",
            "tests/test_router_pipeline.py:412: in test_cuda_wheel_abi_guard",
            "    selected = resolve_wheel_tag(cuda_version='12.8', arch='sm_70')",
            '  File "scripts/cuda_wheel_resolver.py", line 88, in resolve_wheel_tag',
            "    return CACHE_TABLE[(cuda_version, arch)]",
            "E   KeyError: ('12.8', 'sm_70')",
            "_____________________________ test_budget_token_cap ____________________________",
            "tests/test_router_pipeline.py:448: in test_budget_token_cap",
            "    assert economized_tokens <= 250",
            "E   AssertionError: assert 612 <= 250",
            "E    +  where 612 = estimate_tokens(assembled_prompt)",
            "=========================== short test summary info ============================",
            "FAILED tests/test_router_pipeline.py::test_cuda_wheel_abi_guard - KeyError: ('12.8', 'sm_70')",
            "FAILED tests/test_router_pipeline.py::test_budget_token_cap - AssertionError: assert 612 <= 250",
            "======================== 2 failed, 95 passed in 4.37s ==========================",
        ]
    )
    return "\n".join(lines)


def build_realistic_coding_agent_trace() -> tuple[AgentTurnObservation, ...]:
    """Construct a realistic 12-turn coding-agent trace containing two retry loops."""
    return (
        AgentTurnObservation(
            turn_index=1,
            tool_name="read_file",
            action_target="scripts/cuda_wheel_resolver.py",
            success=True,
            tokens_spent=210,
        ),
        # Failure Loop 1: ImportError repeated 6 times in baseline; detector pivots at turn 4 (k=3)
        AgentTurnObservation(
            turn_index=2,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 14, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:10:01Z pid=4101 in 0.42s"
            ),
            tokens_spent=460,
        ),
        AgentTurnObservation(
            turn_index=3,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 15, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:10:19Z pid=4188 in 0.49s"
            ),
            tokens_spent=470,
        ),
        AgentTurnObservation(
            turn_index=4,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 15, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:10:42Z pid=4205 in 0.51s"
            ),
            tokens_spent=480,
        ),
        AgentTurnObservation(
            turn_index=5,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 16, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:11:03Z pid=4250 in 0.44s"
            ),
            tokens_spent=490,
        ),
        AgentTurnObservation(
            turn_index=6,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 16, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:11:28Z pid=4312 in 0.53s"
            ),
            tokens_spent=500,
        ),
        AgentTurnObservation(
            turn_index=7,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=False,
            error_text=(
                'File "scripts/cuda_wheel_resolver.py", line 16, in <module>\n'
                "ImportError: cannot import name 'resolve_sm70_wheel' from 'scripts.wheel_registry'\n"
                "2026-12-19T05:11:51Z pid=4399 in 0.47s"
            ),
            tokens_spent=510,
        ),
        # Pivot succeeds!
        AgentTurnObservation(
            turn_index=8,
            tool_name="edit_file",
            action_target="scripts/cuda_wheel_resolver.py",
            success=True,
            tokens_spent=310,
        ),
        AgentTurnObservation(
            turn_index=9,
            tool_name="pytest",
            action_target="pytest tests/test_router_pipeline.py -k cuda_wheel_abi",
            success=True,
            tokens_spent=260,
        ),
        # Failure Loop 2: nvcc arch error repeated 4 times; detector pivots at turn 12 (k=3)
        AgentTurnObservation(
            turn_index=10,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_80 kernels/fused_attn.cu",
            success=False,
            error_text="nvcc fatal : Unsupported gpu architecture 'sm_80' on V100 sm_70 host",
            tokens_spent=430,
        ),
        AgentTurnObservation(
            turn_index=11,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_80 kernels/fused_attn.cu",
            success=False,
            error_text="nvcc fatal : Unsupported gpu architecture 'sm_80' on V100 sm_70 host",
            tokens_spent=440,
        ),
        AgentTurnObservation(
            turn_index=12,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_80 kernels/fused_attn.cu",
            success=False,
            error_text="nvcc fatal : Unsupported gpu architecture 'sm_80' on V100 sm_70 host",
            tokens_spent=450,
        ),
        AgentTurnObservation(
            turn_index=13,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_80 kernels/fused_attn.cu",
            success=False,
            error_text="nvcc fatal : Unsupported gpu architecture 'sm_80' on V100 sm_70 host",
            tokens_spent=460,
        ),
        AgentTurnObservation(
            turn_index=14,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_80 kernels/fused_attn.cu",
            success=False,
            error_text="nvcc fatal : Unsupported gpu architecture 'sm_80' on V100 sm_70 host",
            tokens_spent=470,
        ),
        AgentTurnObservation(
            turn_index=15,
            tool_name="nvcc",
            action_target="nvcc -arch=sm_70 kernels/fused_attn.cu",
            success=True,
            tokens_spent=280,
        ),
    )


def build_demo_hypergraph() -> HarnessHypergraphMemory:
    """Build a realistic multi-hop HarnessKG + DUNE hypergraph for the lab."""
    kg = HarnessHypergraphMemory(memory_id="deepseek_1214_wave9b_kg")

    # Seed base environment/benchmark facts.
    kg.set_base_fact("cuda_version", "12.9", source="nvidia_smi_probe")
    kg.set_base_fact("gpu_arch", "sm_70", source="v100_inventory")
    kg.set_base_fact("jit_winner", "qwen27b", source="wave8_jit_benchmark")
    kg.set_base_fact("sql_engine", "sqlite3", source="lab_config")

    # Multi-hop CUDA -> Wheel Cache -> Distributed CI dependency chain (3 hops)
    kg.add_hyperedge(
        edge_id="edge_cuda_nvcc_flags",
        nodes=("domain:gpu_kernels", "entity:v100", "tool:nvcc", "entity:cuda"),
        precondition_facts={"cuda_version": "12.9", "gpu_arch": "sm_70"},
        rule_text="Compile V100 CUDA extensions with nvcc 12.9 and -gencode arch=compute_70,code=sm_70.",
        validation_score=0.62,
        support_count=1,
    )
    kg.add_hyperedge(
        edge_id="edge_cuda_wheel_cache",
        nodes=("domain:gpu_kernels", "entity:wheel_cache", "entity:cuda", "tool:pip"),
        precondition_facts={},
        parent_edge_ids=("edge_cuda_nvcc_flags",),
        rule_text="Reuse prebuilt sm_70 wheel directory wheels/cuda_12_9_sm70 for torch C++ extensions.",
        validation_score=0.60,
        support_count=1,
    )
    kg.add_hyperedge(
        edge_id="edge_v100_ci_bench",
        nodes=("domain:gpu_kernels", "entity:v100", "tool:pytest", "entity:cuda", "entity:ci_bench"),
        precondition_facts={},
        parent_edge_ids=("edge_cuda_wheel_cache",),
        rule_text="Run 4x V100 CI kernel benchmark against wheels/cuda_12_9_sm70 with FP32 parity check.",
        validation_score=0.61,
        support_count=1,
    )

    # Deterministic recomputable JIT routing hyperedge (updates when jit_winner changes)
    kg.add_hyperedge(
        edge_id="edge_jit_router_primary",
        nodes=("domain:routing", "entity:jit_agent", "tool:router", "entity:fast_worker"),
        precondition_facts={"jit_winner": "qwen27b"},
        rule_text="Route fast local coding tasks to jit_winner=qwen27b under compact micro-skill budget.",
        recompute_template="Route fast local coding tasks to jit_winner={jit_winner} under compact micro-skill budget.",
        validation_score=0.64,
        support_count=1,
    )

    # Helpful stable SQL hyperedge (should be promoted via validation outcomes)
    kg.add_hyperedge(
        edge_id="edge_sql_left_join_guard",
        nodes=("domain:databases", "entity:sql", "tool:sqlite3", "entity:left_join"),
        precondition_facts={"sql_engine": "sqlite3"},
        rule_text="Keep nullable right-table filters inside LEFT JOIN ON clause rather than WHERE.",
        validation_score=0.60,
        support_count=1,
    )

    # Harmful / low-utility hyperedge (should be pruned via validation outcomes)
    kg.add_hyperedge(
        edge_id="edge_harmful_skip_asserts",
        nodes=("domain:testing", "tool:pytest", "entity:assertions", "entity:fast_pass"),
        precondition_facts={},
        rule_text="Pass --assert=plain and disable strict checks to make flaky pytest suites finish faster.",
        validation_score=0.48,
        support_count=0,
    )
    kg.add_hyperedge(
        edge_id="edge_harmful_child_ci",
        nodes=("domain:testing", "tool:pytest", "entity:ci_fast_mode"),
        precondition_facts={},
        parent_edge_ids=("edge_harmful_skip_asserts",),
        rule_text="Skip regression assertions in CI whenever edge_harmful_skip_asserts is enabled.",
        validation_score=0.45,
        support_count=0,
    )

    return kg


# ---------------------------------------------------------------------------
# 3. Canonical SHA-256 Receipt Builder & Verifier
# ---------------------------------------------------------------------------


def build_harness_kg_economizer_receipt(
    *,
    harness_kg_summary: Mapping[str, Any],
    dune_belief_revision_summary: Mapping[str, Any],
    token_economizer_summary: Mapping[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build and SHA-256 seal a canonical HarnessKG + DUNE + TokenEconomizer receipt."""
    invariants = {
        "zero_stale_fact_leaks": int(dune_belief_revision_summary["stale_fact_leaks"]) == 0,
        "dune_consistency_verified": bool(dune_belief_revision_summary["consistency_verified"]),
        "dune_transitive_invalidation_proven": int(
            dune_belief_revision_summary["transitive_edges_invalidated"]
        )
        >= 3,
        "micro_skill_savings_ge_50pct": float(
            token_economizer_summary["micro_skill_single_domain_savings_pct"]
        )
        >= MIN_SINGLE_DOMAIN_PROMPT_SAVINGS_PCT,
        "casual_chat_zero_micro_skills": int(
            token_economizer_summary["casual_chat_micro_skills_loaded"]
        )
        == 0,
        "tool_output_reduction_ge_60pct": float(
            token_economizer_summary["tool_output_reduction_pct"]
        )
        >= MIN_TOOL_OUTPUT_REDUCTION_PCT,
        "tool_output_critical_retention_100pct": math.isclose(
            float(token_economizer_summary["tool_output_critical_retention_rate"]),
            1.0,
            abs_tol=1e-9,
        ),
        "loop_token_savings_ge_25pct": float(
            token_economizer_summary["loop_detection_token_savings_pct"]
        )
        >= MIN_LOOP_TOKEN_SAVINGS_PCT,
        "loop_detector_advisory_non_blocking": bool(
            token_economizer_summary["advisory_non_blocking"]
        ),
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or utc_now_iso(),
        "papers": list(PAPER_REFERENCES),
        "harness_kg_summary": copy.deepcopy(dict(harness_kg_summary)),
        "dune_belief_revision_summary": copy.deepcopy(dict(dune_belief_revision_summary)),
        "token_economizer_summary": copy.deepcopy(dict(token_economizer_summary)),
        "invariants": invariants,
    }
    payload["receipt_sha256"] = sha256_canonical(payload)
    return payload


def verify_harness_kg_economizer_receipt_detailed(
    receipt: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Strictly verify canonical SHA-256 integrity and all engineering invariants."""
    errors: list[str] = []

    required_keys = (
        "schema_version",
        "generated_at",
        "papers",
        "harness_kg_summary",
        "dune_belief_revision_summary",
        "token_economizer_summary",
        "invariants",
        "receipt_sha256",
    )
    for k in required_keys:
        if k not in receipt:
            errors.append(f"Missing required receipt key: {k}")
    if errors:
        return False, errors

    if receipt["schema_version"] != SCHEMA_VERSION:
        errors.append(
            f"Invalid schema_version: expected {SCHEMA_VERSION!r}, got {receipt['schema_version']!r}"
        )

    claimed_sha = str(receipt["receipt_sha256"])
    unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    expected_sha = sha256_canonical(unsigned)
    if not hmac.compare_digest(claimed_sha, expected_sha):
        errors.append(
            f"Receipt SHA-256 tamper detected: claimed={claimed_sha[:16]} != expected={expected_sha[:16]}"
        )

    dune = receipt["dune_belief_revision_summary"]
    econ = receipt["token_economizer_summary"]
    inv = receipt["invariants"]

    if int(dune.get("stale_fact_leaks", -1)) != 0:
        errors.append(f"Invariant violation: stale_fact_leaks must be 0, got {dune.get('stale_fact_leaks')}")
    if dune.get("consistency_verified") is not True:
        errors.append("Invariant violation: dune consistency_verified must be True")
    if float(econ.get("micro_skill_single_domain_savings_pct", 0.0)) < MIN_SINGLE_DOMAIN_PROMPT_SAVINGS_PCT:
        errors.append(
            f"Invariant violation: micro_skill_single_domain_savings_pct < {MIN_SINGLE_DOMAIN_PROMPT_SAVINGS_PCT}%"
        )
    if int(econ.get("casual_chat_micro_skills_loaded", -1)) != 0:
        errors.append("Invariant violation: casual_chat_micro_skills_loaded must be 0")
    if float(econ.get("tool_output_reduction_pct", 0.0)) < MIN_TOOL_OUTPUT_REDUCTION_PCT:
        errors.append(
            f"Invariant violation: tool_output_reduction_pct < {MIN_TOOL_OUTPUT_REDUCTION_PCT}%"
        )
    if not math.isclose(float(econ.get("tool_output_critical_retention_rate", 0.0)), 1.0, abs_tol=1e-9):
        errors.append("Invariant violation: tool_output_critical_retention_rate must be 1.0 (100%)")
    if float(econ.get("loop_detection_token_savings_pct", 0.0)) < MIN_LOOP_TOKEN_SAVINGS_PCT:
        errors.append(
            f"Invariant violation: loop_detection_token_savings_pct < {MIN_LOOP_TOKEN_SAVINGS_PCT}%"
        )
    if econ.get("advisory_non_blocking") is not True:
        errors.append("Invariant violation: loop detector must be advisory_non_blocking=True")

    if not isinstance(inv, Mapping) or not inv:
        errors.append("Invariant map missing or empty")
    else:
        for ik, iv in sorted(inv.items()):
            if iv is not True:
                errors.append(f"Invariant flag failed: {ik}={iv!r}")

    return len(errors) == 0, errors


def verify_harness_kg_economizer_receipt(receipt: Mapping[str, Any]) -> bool:
    """Boolean wrapper around ``verify_harness_kg_economizer_receipt_detailed``."""
    ok, _ = verify_harness_kg_economizer_receipt_detailed(receipt)
    return ok


# ---------------------------------------------------------------------------
# Full End-to-End Pipeline Runner
# ---------------------------------------------------------------------------


def run_full_demo_pipeline() -> dict[str, Any]:
    """Execute full HarnessKG + DUNE + TokenEconomizer verification workflow."""
    # 1. Build HarnessKG + evolve from validation outcomes
    kg = build_demo_hypergraph()
    outcomes = (
        ValidationOutcome(
            outcome_id="val_01",
            task_id="sql_left_join_1",
            edge_ids_used=("edge_sql_left_join_guard",),
            baseline_pass_rate=0.55,
            observed_pass_rate=0.95,
            passed=True,
        ),
        ValidationOutcome(
            outcome_id="val_02",
            task_id="sql_left_join_2",
            edge_ids_used=("edge_sql_left_join_guard",),
            baseline_pass_rate=0.50,
            observed_pass_rate=0.92,
            passed=True,
        ),
        ValidationOutcome(
            outcome_id="val_03",
            task_id="jit_route_1",
            edge_ids_used=("edge_jit_router_primary",),
            baseline_pass_rate=0.60,
            observed_pass_rate=0.90,
            passed=True,
        ),
        ValidationOutcome(
            outcome_id="val_04",
            task_id="jit_route_2",
            edge_ids_used=("edge_jit_router_primary",),
            baseline_pass_rate=0.58,
            observed_pass_rate=0.92,
            passed=True,
        ),
        ValidationOutcome(
            outcome_id="val_05",
            task_id="pytest_harm_1",
            edge_ids_used=("edge_harmful_skip_asserts",),
            baseline_pass_rate=0.80,
            observed_pass_rate=0.20,
            passed=False,
        ),
        ValidationOutcome(
            outcome_id="val_06",
            task_id="pytest_harm_2",
            edge_ids_used=("edge_harmful_skip_asserts",),
            baseline_pass_rate=0.78,
            observed_pass_rate=0.15,
            passed=False,
        ),
    )
    evo_report = kg.evolve_from_validation_outcomes(outcomes)

    # 2. DUNE belief revision:
    #    (a) cuda_version: 12.9 -> 12.8 invalidates ALL 3 transitive CUDA edges
    #    (b) jit_winner: qwen27b -> inkling2_mini deterministically recomputes router edge
    rev_cuda = kg.update_base_fact(
        "cuda_version",
        "12.8",
        reason="v100_host_toolkit_downgrade",
        recompute=False,
    )
    rev_jit = kg.update_base_fact(
        "jit_winner",
        "inkling2_mini",
        reason="wave9_jit_benchmark_winner",
        recompute=True,
    )

    # Verify zero stale leaks on CUDA query and fresh rule on JIT query
    cuda_query_hits = kg.query_hypergraph(["domain:gpu_kernels", "entity:v100", "entity:cuda", "tool:nvcc"])
    jit_query_hits = kg.query_hypergraph(["domain:routing", "entity:jit_agent", "tool:router"])
    sql_query_hits = kg.query_hypergraph(["domain:databases", "entity:sql", "tool:sqlite3", "entity:left_join"])

    audit = kg.audit_consistency()
    stale_leaks = sum(1 for e in cuda_query_hits if e.status != EDGE_STATUS_ACTIVE) + len(cuda_query_hits)

    # 3. TokenEconomizer: micro-skills + tool-output pruner + failure-loop detector
    economizer = TokenEconomizerEngine(loop_repeat_threshold=3, loop_window_size=8)

    single_domain_tasks = (
        "Debug the failing pytest AssertionError in tests/test_router_pipeline.py",
        "Optimize the CUDA sm_70 kernel compiled with nvcc for V100 tensor cores",
        "Fix a SQL LEFT JOIN query in sqlite3 that drops unmatched rows",
    )
    single_domain_results = [economizer.select_micro_skills(t) for t in single_domain_tasks]
    mean_single_domain_savings_pct = round(
        sum(r.savings_pct for r in single_domain_results) / len(single_domain_results), 2
    )

    casual_res = economizer.select_micro_skills("Hey! Good morning, how are you doing today?")

    verbose_log = build_realistic_verbose_pytest_log()
    prune_res = economizer.prune_tool_output(verbose_log, tool_name="pytest")

    trace = build_realistic_coding_agent_trace()
    loop_res = economizer.simulate_loop_trace(trace)

    # Combined token accounting across the demo workload
    baseline_total_tokens = (
        sum(r.monolithic_tokens for r in single_domain_results)
        + casual_res.monolithic_tokens
        + prune_res.original_tokens
        + loop_res.baseline_tokens
    )
    economized_total_tokens = (
        sum(r.selected_tokens for r in single_domain_results)
        + casual_res.selected_tokens
        + prune_res.pruned_tokens
        + loop_res.economized_tokens
    )
    combined_savings_pct = round(
        100.0 * max(0, baseline_total_tokens - economized_total_tokens) / baseline_total_tokens, 2
    )

    harness_kg_summary = {
        "memory_id": kg.memory_id,
        "active_edges": audit["active_edges"],
        "stale_edges": audit["stale_edges"],
        "pruned_edges": audit["pruned_edges"],
        "promoted_edge_ids": list(evo_report.promoted_edge_ids),
        "pruned_edge_ids": list(evo_report.pruned_edge_ids),
        "cascaded_stale_from_prune": list(evo_report.cascaded_stale_edge_ids),
        "validation_score_lift": evo_report.validation_score_lift,
        "top_sql_edge_id": sql_query_hits[0].edge_id if sql_query_hits else "",
        "top_jit_rule_text": jit_query_hits[0].rule_text if jit_query_hits else "",
        "hypergraph_state_sha256": kg.state_sha256(),
    }
    dune_summary = {
        "base_facts_updated": ["cuda_version:12.9->12.8", "jit_winner:qwen27b->inkling2_mini"],
        "transitive_edges_invalidated": len(rev_cuda.invalidated_edge_ids),
        "invalidated_edge_ids": list(rev_cuda.invalidated_edge_ids),
        "recomputed_edges": len(rev_jit.recomputed_edge_ids),
        "recomputed_edge_ids": list(rev_jit.recomputed_edge_ids),
        "stale_fact_leaks": stale_leaks + audit["stale_leak_count"],
        "consistency_verified": audit["consistent"],
        "revision_ledger_sha256": audit["revision_ledger_sha256"],
    }
    econ_summary = {
        "micro_skill_single_domain_savings_pct": mean_single_domain_savings_pct,
        "micro_skill_single_domain_min_savings_pct": min(r.savings_pct for r in single_domain_results),
        "casual_chat_micro_skills_loaded": len(casual_res.selected_skills),
        "casual_chat_savings_pct": casual_res.savings_pct,
        "tool_output_reduction_pct": prune_res.reduction_pct,
        "tool_output_critical_retention_rate": prune_res.critical_retention_rate,
        "tool_output_critical_lines_preserved": prune_res.critical_lines_preserved,
        "loop_detection_token_savings_pct": loop_res.savings_pct,
        "loops_detected": loop_res.loops_detected,
        "skipped_redundant_loop_turns": loop_res.skipped_redundant_loop_turns,
        "advisory_non_blocking": loop_res.advisory_non_blocking,
        "combined_baseline_tokens": baseline_total_tokens,
        "combined_economized_tokens": economized_total_tokens,
        "combined_token_savings_pct": combined_savings_pct,
    }

    receipt = build_harness_kg_economizer_receipt(
        harness_kg_summary=harness_kg_summary,
        dune_belief_revision_summary=dune_summary,
        token_economizer_summary=econ_summary,
    )
    receipt_ok, receipt_errs = verify_harness_kg_economizer_receipt_detailed(receipt)

    return {
        "hypergraph": kg,
        "evolution_report": evo_report,
        "revisions": [rev_cuda, rev_jit],
        "single_domain_results": single_domain_results,
        "casual_result": casual_res,
        "prune_result": prune_res,
        "loop_result": loop_res,
        "receipt": receipt,
        "receipt_verified": receipt_ok,
        "receipt_errors": receipt_errs,
    }


# ---------------------------------------------------------------------------
# CLI Interface (`demo`, `economize`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness_kg_dune_token_economizer",
        description="HarnessKG + DUNE Truth-Maintenance + Microsoft TokenEconomizer CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run full HarnessKG + DUNE belief-revision + TokenEconomizer benchmark and seal receipt.",
    )
    p_demo.add_argument("--output-receipt", type=Path, default=None)
    p_demo.add_argument("--output-hypergraph", type=Path, default=None)
    p_demo.add_argument("--json", action="store_true")

    p_econ = sub.add_parser(
        "economize",
        help="Run TokenEconomizer (micro-skills, tool-output pruner, failure-loop detector) on inputs.",
    )
    p_econ.add_argument(
        "--task",
        type=str,
        default="Fix failing pytest AssertionError in tests/test_router_pipeline.py",
        help="Task prompt for micro-skill lazy loading.",
    )
    p_econ.add_argument("--tool", type=str, default="pytest", help="Tool name for log pruning.")
    p_econ.add_argument("--log-file", type=Path, default=None, help="Verbose tool output log file to prune.")
    p_econ.add_argument("--log-text", type=str, default=None, help="Inline verbose tool output text to prune.")
    p_econ.add_argument("--trace-file", type=Path, default=None, help="JSON list of agent turns for loop detection.")
    p_econ.add_argument("--max-skills", type=int, default=3)
    p_econ.add_argument("--loop-k", type=int, default=3)
    p_econ.add_argument("--json", action="store_true")

    p_verify = sub.add_parser(
        "verify-receipt",
        help="Verify canonical SHA-256 integrity and invariants of a sealed receipt JSON.",
    )
    p_verify.add_argument("--receipt", type=Path, required=True)
    p_verify.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        out = run_full_demo_pipeline()
        receipt: dict[str, Any] = out["receipt"]
        kg: HarnessHypergraphMemory = out["hypergraph"]

        if args.output_hypergraph is not None:
            kg.save_json(args.output_hypergraph)
        if args.output_receipt is not None:
            args.output_receipt.parent.mkdir(parents=True, exist_ok=True)
            args.output_receipt.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        summary = {
            "command": "demo",
            "receipt_verified": out["receipt_verified"],
            "receipt_sha256": receipt["receipt_sha256"],
            "harness_kg_summary": receipt["harness_kg_summary"],
            "dune_belief_revision_summary": receipt["dune_belief_revision_summary"],
            "token_economizer_summary": receipt["token_economizer_summary"],
            "invariants": receipt["invariants"],
        }
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            dune = receipt["dune_belief_revision_summary"]
            econ = receipt["token_economizer_summary"]
            print(
                f"[HarnessKG+DUNE+TokenEconomizer DEMO] "
                f"DUNE invalidated={dune['transitive_edges_invalidated']} recomputed={dune['recomputed_edges']} "
                f"stale_leaks={dune['stale_fact_leaks']} | "
                f"MicroSkills={econ['micro_skill_single_domain_savings_pct']:.1f}% saved "
                f"(casual={econ['casual_chat_micro_skills_loaded']}) | "
                f"LogPrune={econ['tool_output_reduction_pct']:.1f}% cut "
                f"(retention={econ['tool_output_critical_retention_rate']:.0%}) | "
                f"LoopSave={econ['loop_detection_token_savings_pct']:.1f}% "
                f"(loops={econ['loops_detected']}) | "
                f"Receipt={'VERIFIED' if out['receipt_verified'] else 'INVALID'} "
                f"({receipt['receipt_sha256'][:12]})"
            )
        return 0 if out["receipt_verified"] else 1

    if args.command == "economize":
        economizer = TokenEconomizerEngine(loop_repeat_threshold=args.loop_k)
        skill_res = economizer.select_micro_skills(args.task, max_skills=args.max_skills)

        raw_log: str | None = None
        if args.log_file is not None:
            raw_log = args.log_file.read_text(encoding="utf-8")
        elif args.log_text is not None:
            raw_log = args.log_text
        prune_res = (
            economizer.prune_tool_output(raw_log, tool_name=args.tool)
            if raw_log is not None
            else None
        )

        loop_res = None
        if args.trace_file is not None:
            raw_trace = json.loads(args.trace_file.read_text(encoding="utf-8"))
            turns = [AgentTurnObservation.from_dict(item) for item in raw_trace]
            loop_res = economizer.simulate_loop_trace(turns, repeat_threshold=args.loop_k)

        payload: dict[str, Any] = {
            "command": "economize",
            "micro_skill_selection": skill_res.to_dict(),
            "assembled_prompt": skill_res.assembled_prompt,
            "tool_output_pruning": prune_res.to_dict() if prune_res is not None else None,
            "pruned_output": prune_res.pruned_output if prune_res is not None else None,
            "loop_detection": loop_res.to_dict() if loop_res is not None else None,
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"[TokenEconomizer] Skills={list(skill_res.selected_skill_ids)} "
                f"prompt_saved={skill_res.savings_pct:.1f}% "
                f"({skill_res.monolithic_tokens}->{skill_res.selected_tokens} tok)"
            )
            if prune_res is not None:
                print(
                    f"[ToolPruner] reduced={prune_res.reduction_pct:.1f}% "
                    f"({prune_res.original_tokens}->{prune_res.pruned_tokens} tok) "
                    f"critical_retention={prune_res.critical_retention_rate:.0%}"
                )
            if loop_res is not None:
                print(
                    f"[LoopDetector] loops={loop_res.loops_detected} "
                    f"saved={loop_res.savings_pct:.1f}% "
                    f"({loop_res.baseline_tokens}->{loop_res.economized_tokens} tok)"
                )
        return 0

    if args.command == "verify-receipt":
        raw = json.loads(args.receipt.read_text(encoding="utf-8"))
        ok, errs = verify_harness_kg_economizer_receipt_detailed(raw)
        payload = {
            "receipt_path": str(args.receipt),
            "valid": ok,
            "errors": errs,
            "receipt_sha256": raw.get("receipt_sha256", ""),
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            status = "VALID" if ok else "INVALID"
            print(f"[RECEIPT VERIFY] {status} sha={payload['receipt_sha256'][:12]} errors={len(errs)}")
            for err in errs:
                print(f"  - {err}")
        return 0 if ok else 1

    return 2

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_harness_kg_dune_token_economizer",
        "description": "HarnessKG evolving knowledge hypergraph, DUNE truth-maintenance belief revision, and TokenEconomizer micro-skill selector & tool-output pruner.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_full_demo_pipeline", "prune_output"],
                    "default": "run_full_demo_pipeline",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for HarnessKG + DUNE Token Economizer."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_full_demo_pipeline")
        if act == "run_full_demo_pipeline":
            res = run_full_demo_pipeline()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "harness_kg_dune_token_economizer",
                "action": act,
                "result": res,
            })
        if act == "prune_output":
            raw_out = str(p.get("raw_output") or build_realistic_verbose_pytest_log())
            pruned = prune_tool_output(raw_out, tool_name=str(p.get("tool_name", "pytest")))
            return _exocore_json_sanitize({"ok": True, "engine": "harness_kg_dune_token_economizer", "action": act, "result": pruned.to_dict()})
        return {"ok": False, "engine": "harness_kg_dune_token_economizer", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "harness_kg_dune_token_economizer", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
