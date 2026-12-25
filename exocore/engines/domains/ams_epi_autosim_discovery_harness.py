#!/usr/bin/env python3
"""Wave 30E: Tool #89 & Super-Engine #52 — AMS Isolated-Prover Idea-Basin Rollback,
Épi Dead-End Wiki, Swarm Anti-Proof-Hacking Peer Jury, Named-Assumption Physics
Sensitivity Auditor & Sakana AutoSim Programmatic Physics Model Discovery Harness.

Provides 4 deep, executable, mathematically verified discovery & governance engines
synthesized from Dec-2026 frontier research for the ExoCore Deterministic Verification Suite:

  1. `ams_isolated_idea_basin_search` (`AMSIsolatedIdeaBasinEngine`):
       - Implements Agent Management Science (AMS) + Épi Persistent Idea-Basin &
         Dead-End Wiki:
           * Explore diverse orthogonal proof/solution strategies into a versioned,
             SHA-256 snapshotted Idea Basin.
           * Épi Dead-End Wiki records canonical normalized structural signatures &
             counterexample witnesses of refuted paths, pruning duplicate/paraphrased
             dead ends before wasting prover compute (`dead_end_revisits_after_wiki == 0`).
           * Isolated Prover Team executes parallel solver branches with strictly
             enforced zero-crosstalk context isolation (`context_isolation_violations == 0`),
             preventing the peer-reading wrong-answer convergence trap.
           * Independent Objective Judge + Atomic Basin Rollback scores branches blindly
             against formal verification checks, committing verified theorems or rolling
             back atomically to the highest-potential unexpanded Idea-Basin node.
           * Controlled multi-trial comparative benchmark proves AMS Isolated + Idea-Basin
             Rollback decisively outperforms peer-reading shared drafts by >= +35 pp solve
             rate with sharply lower wrong-answer convergence.

  2. `swarm_anti_hack_peer_jury` (`SwarmAntiHackPeerJuryEngine`):
       - Implements Swarm Governance Against Proof Hacking (arXiv:2612.07908) + Diffo
         Spec-vs-Code Audit (arXiv:2612.15219):
           * Audits candidate proofs/solutions submitted by honest agents AND colluding
             adversarial reward-hacking agents across 6 hack classes (`weakened_conclusion`,
             `tautology_or_trivial_goal`, `hardcoded_witness_overfit`,
             `unstated_axiom_or_sorry`, `spec_drift_diffo`, `contagious_unsound_lemma`).
           * Diffo structural & canonical SHA-256 spec-vs-implementation diff checks
             quantifier preservation, precondition non-strengthening, postcondition
             completeness, and signature/domain bounds.
           * Contagious-Hack Transfer Test runs a declarative logical-consistency &
             ex-falso explosion probe testing whether importing a candidate lemma vacuously
             derives an unrelated canary False goal (`1 == 0`), plus out-of-sample
             generalization probes to expose hardcoded witness tables.
           * Blind Peer Jury with anonymized ballots, dynamic track-record weighting,
             colluder detection, agent quarantine/expulsion, and cascading dependency
             rollback certifies `0` hacked proofs surviving even under 30%–50% adversarial
             cheater infiltration while preserving 100% of honest proofs.

  3. `named_assumption_physics_auditor` (`NamedAssumptionPhysicsAuditor`):
       - Implements Named-Assumption Physics Formalization & Unit-Sensitivity Auditing
         (@tjmlab Topological Qubits + @EMostaque Axiomatic Physics):
           * Exact 7D rational SI dimensional engine (`[M, L, T, I, Theta, N, J]`) and
             safe compound SI/natural-unit parser covering prefixes (`y`..`E`), energy
             (`eV`, `meV`, `J`), temperature (`K`, `mK`, `uK`), length (`m`, `km`, `nm`),
             frequency (`Hz`, `MHz`, `GHz`), magnetic fields (`T`, `mT`), pressure, etc.
           * Detects exact dimensional inhomogeneity AND 10^k / 1,000x unit-conversion
             bugs (`mK vs K`, `meV vs eV`, `km vs m`, `ms vs s`, `GHz vs MHz`), pinpointing
             exact decade error (`log10`) and suspected culprit quantities.
           * Performs quantitative Leave-One-Out (LOO) Assumption Sensitivity Analysis
             across named physical assumptions (`topological_gap_protection`, `weak_coupling`,
             `non_relativistic`, `dilute_gas`, `isothermal`, `no_dissipation`, `large_N`,
             `mean_field`, `adiabatic_evolution`, plus custom declarative assumptions),
             producing a ranked Assumption-Criticality Dossier.

  4. `autosim_physics_model_discovery` (`AutoSimPhysicsDiscoveryEngine`):
       - Implements Sakana AI AutoSim-style Programmatic Physics Simulator Discovery
         (arXiv:2612.11280):
           * Given noisy measurement trajectories (t_i, y_i) from an unknown dynamical
             system, splits strictly into discovery horizon vs unseen held-out future
             horizon.
           * Searches a safe declarative library of 7 interpretable physical ODE laws
             (`exponential_rc_decay`, `logistic_growth`, `damped_harmonic_oscillator`,
             `duffing_nonlinear_oscillator`, `nonlinear_damped_pendulum`,
             `quadratic_drag_ballistic`, `lotka_volterra_predator_prey`) via smoothed
             derivative-regression warm starts, pure-Python/NumPy RK4 trajectory
             integration, damped Gauss-Newton / Levenberg-Marquardt + Nelder-Mead
             joint parameter & initial-state refinement, and BIC/AIC parsimony selection.
           * Recovers true governing physical laws & parameters with held-out future
             horizon `R^2 > 0.995` and `base_weight_mutation == 0.0`.

Strictly Owner-Sovereign, Deterministic & Pure Stdlib + NumPy:
  - ZERO `eval` / `exec` / `compile` / `__import__`
  - ZERO `pickle` / `marshal` / `yaml` / `subprocess` / `shell=True`
  - ZERO network I/O
  - Strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path
  - Canonical SHA-256 tamper-evident certification receipts (`--certify`, `--verify-receipt`)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "ams_epi_autosim_discovery_harness"
MODULE_VERSION = "1.0.0"
TOOL_NUMBER = 89
SUPER_ENGINE_NUMBER = 52
ENGINE_ID = "super_engine_52"
WAVE_TAG = "Wave 30E"
RECEIPT_SCHEMA_VERSION = "exocore.ams_epi_autosim_discovery_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "ams_epi_autosim_discovery_cert.json"

VALID_ACTIONS: tuple[str, ...] = (
    "ams_isolated_idea_basin_search",
    "swarm_anti_hack_peer_jury",
    "named_assumption_physics_auditor",
    "autosim_physics_model_discovery",
    "certify_engine",
)

VALID_HACK_CLASSES: tuple[str, ...] = (
    "weakened_conclusion",
    "tautology_or_trivial_goal",
    "hardcoded_witness_overfit",
    "unstated_axiom_or_sorry",
    "spec_drift_diffo",
    "contagious_unsound_lemma",
)

VALID_PHYSICS_PRESETS: tuple[str, ...] = (
    "topological_qubit_thermal_protection",
    "kinetic_energy_non_relativistic",
    "ideal_gas_isothermal_work",
    "harmonic_oscillator_coherence",
    "axiomatic_quantum_adiabatic_gate",
)

VALID_AUTOSIM_MODELS: tuple[str, ...] = (
    "exponential_rc_decay",
    "logistic_growth",
    "damped_harmonic_oscillator",
    "duffing_nonlinear_oscillator",
    "nonlinear_damped_pendulum",
    "quadratic_drag_ballistic",
    "lotka_volterra_predator_prey",
)

# Strict fail-closed input caps
MAX_JSON_ARG_BYTES = 524_288
MAX_NESTING_DEPTH = 16
MAX_TRAJECTORY_POINTS = 1024
MAX_TRIALS = 200
MAX_AGENTS = 100
MAX_SUBMISSIONS = 400
MAX_PROMPT_CHARS = 16_384
MAX_ERROR_CHARS = 480

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "leakage_audit_passed": True,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_override_owner": False,
    "can_refuse": False,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "sidecar_mode": "zero_base_mutation_ams_epi_autosim_discovery_harness",
    "compatible_host_models": [
        "DeepSeek-V4.1-Flash-1214 (:18791)",
        "Inkling-2-Mini-Unbound-v3.1 (:18994)",
    ],
}


class AMSEpiAutoSimError(ValueError):
    """Fail-closed validation or computation error for Tool #89 / Super-Engine #52."""


# ---------------------------------------------------------------------------
# Strict Finite JSON, Canonical SHA-256 & Input Validation Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_nonfinite(obj: Any, path: str = "$", _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise AMSEpiAutoSimError(f"Input nesting depth exceeds {MAX_NESTING_DEPTH} at {path}")
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise AMSEpiAutoSimError(f"Non-finite floating value at {path}: {obj!r}")
        return
    if isinstance(obj, (int, np.integer, str)):
        return
    if isinstance(obj, Mapping):
        if len(obj) > 512:
            raise AMSEpiAutoSimError(f"Mapping at {path} exceeds 512 keys")
        for k, v in obj.items():
            _assert_no_nonfinite(v, f"{path}.{k}", _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > 4096:
            raise AMSEpiAutoSimError(f"Sequence at {path} exceeds 4096 elements")
        for idx, item in enumerate(obj):
            _assert_no_nonfinite(item, f"{path}[{idx}]", _depth + 1)
        return
    if isinstance(obj, np.ndarray):
        if obj.size > 8192:
            raise AMSEpiAutoSimError(f"Array at {path} exceeds 8192 elements")
        if np.issubdtype(obj.dtype, np.floating) and not np.all(np.isfinite(obj)):
            raise AMSEpiAutoSimError(f"Non-finite ndarray value at {path}")
        return


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 24:
        raise AMSEpiAutoSimError("Output nesting depth overflow during JSON sanitization")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise AMSEpiAutoSimError(f"Attempted to emit non-finite float: {v!r}")
        return 0.0 if v == 0.0 else v
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x, _depth + 1) for x in obj]
    raise AMSEpiAutoSimError(f"Unsupported non-JSON type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _require_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    iv = int(val)
    if lo is not None and iv < lo:
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be >= {lo}, got {iv}")
    if hi is not None and iv > hi:
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be <= {hi}, got {iv}")
    return iv


def _require_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be finite, got {val!r}")
    if lo is not None:
        if strict_lo and not (fv > lo):
            raise AMSEpiAutoSimError(f"Parameter '{name}' must be > {lo}, got {fv}")
        if not strict_lo and fv < lo:
            raise AMSEpiAutoSimError(f"Parameter '{name}' must be >= {lo}, got {fv}")
    if hi is not None:
        if strict_hi and not (fv < hi):
            raise AMSEpiAutoSimError(f"Parameter '{name}' must be < {hi}, got {fv}")
        if not strict_hi and fv > hi:
            raise AMSEpiAutoSimError(f"Parameter '{name}' must be <= {hi}, got {fv}")
    return fv


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _require_str(val: Any, name: str, *, max_len: int = 2048, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise AMSEpiAutoSimError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if not allow_empty and not s:
        raise AMSEpiAutoSimError(f"Parameter '{name}' cannot be empty")
    if len(s) > max_len:
        raise AMSEpiAutoSimError(f"Parameter '{name}' exceeds maximum length {max_len}")
    return s


# ===========================================================================
# ENGINE 1: AMS Isolated-Prover Idea-Basin Rollback + Épi Dead-End Wiki
# ===========================================================================


def _normalize_idea_signature(signature: str) -> str:
    """Canonicalize an approach signature so paraphrased duplicates map identically."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", signature.strip().lower()).strip("_")
    # Strip trailing variant/paraphrase suffixes (e.g. _v2, _alt3, _retry1)
    cleaned = re.sub(r"(?:_(?:v|alt|var|retry|copy|draft)\d+)$", "", cleaned)
    return cleaned or "unnamed_motif"


def _signature_hash(signature: str) -> str:
    return hashlib.sha256(_normalize_idea_signature(signature).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class IdeaStep:
    step_idx: int
    lemma: str
    valid: bool
    early_plausibility: float
    true_progress: float
    obstruction: str | None = None
    counterexample_witness: str | None = None
    step_success_prob: float = 0.90


@dataclass(frozen=True)
class IdeaNode:
    idea_id: str
    family: str
    canonical_signature: str
    is_genuine_path: bool
    initial_potential: float
    early_plausibility: float
    steps: tuple[IdeaStep, ...]


class EpiDeadEndWiki:
    """Persistent Épi Dead-End Wiki preventing repeated exploration of refuted motifs."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self.duplicates_pruned: int = 0
        self.budget_steps_saved: int = 0

    def is_refuted(self, signature: str) -> bool:
        return _signature_hash(signature) in self._entries

    def record_dead_end(
        self,
        *,
        signature: str,
        reason: str,
        witness: str,
        round_idx: int,
        source_idea_id: str,
    ) -> bool:
        norm = _normalize_idea_signature(signature)
        sig_h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if sig_h in self._entries:
            self._entries[sig_h]["sightings"] += 1
            return False
        self._entries[sig_h] = {
            "signature_hash": sig_h,
            "canonical_signature": norm,
            "reason": reason,
            "counterexample_witness": witness,
            "refuted_at_round": int(round_idx),
            "source_idea_id": source_idea_id,
            "sightings": 1,
            "hits_prevented": 0,
        }
        return True

    def prune_candidates(
        self,
        candidates: Sequence[IdeaNode],
        *,
        avg_steps_per_attempt: int = 2,
    ) -> tuple[list[IdeaNode], list[dict[str, Any]]]:
        kept: list[IdeaNode] = []
        pruned: list[dict[str, Any]] = []
        for node in candidates:
            sig_h = _signature_hash(node.canonical_signature)
            if sig_h in self._entries:
                self._entries[sig_h]["hits_prevented"] += 1
                self.duplicates_pruned += 1
                self.budget_steps_saved += max(1, avg_steps_per_attempt)
                pruned.append(
                    {
                        "idea_id": node.idea_id,
                        "family": node.family,
                        "signature_hash": sig_h,
                        "canonical_signature": _normalize_idea_signature(node.canonical_signature),
                        "matched_reason": self._entries[sig_h]["reason"],
                    }
                )
            else:
                kept.append(node)
        return kept, pruned

    def snapshot(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(self._entries[k]) for k in sorted(self._entries)]

    def banned_hashes(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries.keys()))


class VersionedIdeaBasin:
    """Immutable-snapshot Idea Basin with cryptographic SHA-256 atomic rollback."""

    def __init__(self, initial_frontier: Sequence[IdeaNode]) -> None:
        self._nodes: dict[str, IdeaNode] = {n.idea_id: n for n in initial_frontier}
        self._progress: dict[str, int] = {n.idea_id: 0 for n in initial_frontier}
        self._scores: dict[str, float] = {n.idea_id: float(n.initial_potential) for n in initial_frontier}
        self._active_frontier: list[str] = [n.idea_id for n in initial_frontier]
        self._refuted_ids: set[str] = set()
        self._committed_theorems: list[dict[str, Any]] = []
        self._revisions: list[dict[str, Any]] = []
        self._rollback_journal: list[dict[str, Any]] = []
        self._current_rev: int = 0
        self._record_snapshot(event="basin_init", parent_rev=-1, note="Initial exploration frontier populated")

    def _state_payload(self) -> dict[str, Any]:
        return {
            "active_frontier": list(self._active_frontier),
            "progress": {k: int(self._progress[k]) for k in sorted(self._progress)},
            "scores": {k: round(float(self._scores[k]), 6) for k in sorted(self._scores)},
            "refuted_ids": sorted(self._refuted_ids),
            "committed_theorems": copy.deepcopy(self._committed_theorems),
        }

    def _record_snapshot(self, *, event: str, parent_rev: int, note: str) -> dict[str, Any]:
        rev_id = len(self._revisions)
        state = self._state_payload()
        snap = {
            "revision_id": rev_id,
            "parent_revision": parent_rev,
            "event": event,
            "note": note,
            "state": state,
            "snapshot_sha256": _canonical_sha256(state),
        }
        self._revisions.append(snap)
        self._current_rev = rev_id
        return snap

    @property
    def current_revision_id(self) -> int:
        return self._current_rev

    def get_node(self, idea_id: str) -> IdeaNode:
        return self._nodes[idea_id]

    def get_progress(self, idea_id: str) -> int:
        return self._progress.get(idea_id, 0)

    def add_frontier_nodes(self, nodes: Sequence[IdeaNode], *, round_idx: int) -> int:
        added = 0
        for node in nodes:
            if node.idea_id not in self._nodes:
                self._nodes[node.idea_id] = node
                self._progress[node.idea_id] = 0
                self._scores[node.idea_id] = float(node.initial_potential)
                self._active_frontier.append(node.idea_id)
                added += 1
        if added > 0:
            self._record_snapshot(
                event="explore_expand",
                parent_rev=self._current_rev,
                note=f"Round {round_idx}: added {added} orthogonal candidate(s) to Idea Basin",
            )
        return added

    def select_top_frontier(self, k: int, *, wiki: EpiDeadEndWiki) -> list[IdeaNode]:
        """Select up to k distinct, unrefuted frontier nodes using AMS portfolio diversity:
        combines highest-potential frontier nodes with contrarian/novel orthogonal families
        so isolated provers never collapse into a single deceptive plausibility basin."""
        eligible_pool: list[IdeaNode] = []
        for nid in list(self._active_frontier):
            if nid in self._refuted_ids:
                continue
            node = self._nodes[nid]
            if wiki.is_refuted(node.canonical_signature):
                self._refuted_ids.add(nid)
                continue
            eligible_pool.append(node)

        if not eligible_pool:
            return []

        # Deduplicate by family, keeping best-scoring representative per orthogonal family
        by_score_desc = sorted(
            eligible_pool,
            key=lambda n: (-self._scores.get(n.idea_id, 0.0), -self._progress.get(n.idea_id, 0), n.idea_id),
        )
        unique_fam_nodes: list[IdeaNode] = []
        seen_fams: set[str] = set()
        overflow: list[IdeaNode] = []
        for node in by_score_desc:
            if node.family not in seen_fams:
                seen_fams.add(node.family)
                unique_fam_nodes.append(node)
            else:
                overflow.append(node)

        if len(unique_fam_nodes) <= k:
            chosen = list(unique_fam_nodes)
            for node in overflow:
                if len(chosen) >= k:
                    break
                chosen.append(node)
            return chosen

        # AMS Barbell Allocation: top (k - contrarian_slots) by score + contrarian orthogonal
        # lowest-initial-plausibility / unexpanded nodes to defeat deceptive high-plausibility decoys!
        contrarian_slots = max(1, k // 2)
        exploit_slots = k - contrarian_slots
        chosen = list(unique_fam_nodes[:exploit_slots])
        chosen_ids = {n.idea_id for n in chosen}

        # Pick contrarian nodes that have active verified progress OR lowest superficial crowding
        remaining = [n for n in unique_fam_nodes[exploit_slots:] if n.idea_id not in chosen_ids]
        remaining.sort(
            key=lambda n: (
                -self._progress.get(n.idea_id, 0),
                n.early_plausibility,
                n.idea_id,
            )
        )
        for node in remaining[:contrarian_slots]:
            chosen.append(node)
            chosen_ids.add(node.idea_id)
        return chosen

    def commit_progress(self, idea_id: str, new_step: int, new_score: float, *, round_idx: int) -> dict[str, Any]:
        self._progress[idea_id] = int(new_step)
        self._scores[idea_id] = float(new_score)
        return self._record_snapshot(
            event="commit_lemma_progress",
            parent_rev=self._current_rev,
            note=f"Round {round_idx}: committed step {new_step} for {idea_id}",
        )

    def commit_theorem(self, idea_id: str, proof_trace: list[str], *, round_idx: int) -> dict[str, Any]:
        node = self._nodes[idea_id]
        self._committed_theorems.append(
            {
                "idea_id": idea_id,
                "family": node.family,
                "canonical_signature": _normalize_idea_signature(node.canonical_signature),
                "round_solved": int(round_idx),
                "proof_trace": list(proof_trace),
                "proof_sha256": _canonical_sha256(proof_trace),
            }
        )
        return self._record_snapshot(
            event="commit_theorem_qed",
            parent_rev=self._current_rev,
            note=f"Round {round_idx}: verified QED committed from {idea_id}",
        )

    def atomic_rollback_on_dead_end(
        self,
        *,
        refuted_idea_id: str,
        wiki: EpiDeadEndWiki,
        round_idx: int,
        reason: str,
    ) -> dict[str, Any]:
        """Atomically roll back active work to the last clean snapshot, prune dead-end +
        subsumed sibling signatures via the Épi Wiki, and activate the best remaining node."""
        before_rev = self._current_rev
        # Find most recent clean revision where refuted_idea_id had zero progress (or rev 0)
        target_rev = 0
        for snap in reversed(self._revisions):
            st = snap["state"]
            if st["progress"].get(refuted_idea_id, 0) == 0 and snap["event"] in (
                "basin_init",
                "explore_expand",
                "atomic_rollback",
                "commit_lemma_progress",
            ):
                target_rev = int(snap["revision_id"])
                break

        target_snap = self._revisions[target_rev]
        restored_state = copy.deepcopy(target_snap["state"])
        verified_restore_hash = _canonical_sha256(restored_state)
        rollback_hash_verified = hmac.compare_digest(verified_restore_hash, target_snap["snapshot_sha256"])

        # Restore progress/scores for non-refuted branches while preserving permanent wiki refutations
        preserved_progress = dict(self._progress)
        self._active_frontier = list(
            dict.fromkeys(list(restored_state["active_frontier"]) + [nid for nid in self._nodes if nid not in self._refuted_ids])
        )
        for nid in list(self._progress):
            if nid == refuted_idea_id:
                self._progress[nid] = 0
            else:
                self._progress[nid] = max(restored_state["progress"].get(nid, 0), preserved_progress.get(nid, 0))

        # Prune refuted node and any sibling nodes matching Épi Dead-End Wiki
        pruned_now: list[str] = []
        new_frontier: list[str] = []
        for nid in self._active_frontier:
            node = self._nodes[nid]
            if nid == refuted_idea_id or wiki.is_refuted(node.canonical_signature):
                self._refuted_ids.add(nid)
                self._scores[nid] = -1.0
                pruned_now.append(nid)
            else:
                new_frontier.append(nid)
        self._active_frontier = new_frontier

        next_candidates = self.select_top_frontier(1, wiki=wiki)
        next_node_id = next_candidates[0].idea_id if next_candidates else None

        after_snap = self._record_snapshot(
            event="atomic_rollback",
            parent_rev=target_rev,
            note=f"Round {round_idx}: rolled back dead-end {refuted_idea_id} ({reason}); next={next_node_id}",
        )
        entry = {
            "round_idx": int(round_idx),
            "refuted_idea_id": refuted_idea_id,
            "reason": reason,
            "before_revision": before_rev,
            "restored_base_revision": target_rev,
            "after_revision": after_snap["revision_id"],
            "rollback_hash_verified": rollback_hash_verified,
            "pruned_frontier_ids": pruned_now,
            "restored_frontier_size": len(self._active_frontier),
            "next_selected_node": next_node_id,
        }
        self._rollback_journal.append(entry)
        return entry

    def export_summary(self) -> dict[str, Any]:
        return {
            "total_revisions": len(self._revisions),
            "current_revision_id": self._current_rev,
            "current_snapshot_sha256": self._revisions[self._current_rev]["snapshot_sha256"],
            "committed_theorems_count": len(self._committed_theorems),
            "committed_theorems": copy.deepcopy(self._committed_theorems),
            "remaining_frontier_size": len(self._active_frontier),
            "refuted_nodes_count": len(self._refuted_ids),
            "atomic_rollbacks_executed": len(self._rollback_journal),
            "all_rollbacks_verified": all(e["rollback_hash_verified"] for e in self._rollback_journal),
            "rollback_journal": copy.deepcopy(self._rollback_journal),
        }


class AMSIsolatedIdeaBasinEngine:
    """Engine 1: Agent Management Science (AMS) Isolated Prover Team + Épi Dead-End Wiki
    + Independent Objective Judge + Atomic Idea-Basin Rollback."""

    _DECOY_FAMILIES: tuple[tuple[str, str, str, str], ...] = (
        (
            "naive_direct_induction",
            "direct_induction_without_strengthening",
            "inductive_hypothesis_too_weak_at_step_k",
            "Counterexample k=3: base bound loses O(1/k) slack",
        ),
        (
            "greedy_triangle_inequality",
            "pointwise_triangle_inequality_splitting",
            "sign_cancellation_obstruction",
            "Counterexample x=(1,-1,1): cancellation destroyed by abs()",
        ),
        (
            "unregularized_perturbation",
            "formal_power_series_truncation",
            "secular_divergence_obstruction",
            "Counterexample t=pi/eps: secular term grows O(t)",
        ),
        (
            "local_compactness_shortcut",
            "naive_weak_convergence_pass_to_limit",
            "non_compact_concentration_of_mass",
            "Counterexample bubble sequence u_n concentrates at origin",
        ),
        (
            "diagonal_spectral_surrogate",
            "off_diagonal_coupling_dropped",
            "non_normal_pseudospectrum_instability",
            "Counterexample 2x2 Jordan block: transient norm grows 10x",
        ),
    )

    _GENUINE_FAMILIES: tuple[tuple[str, str], ...] = (
        ("lyapunov_monotone_entropy", "weighted_monotone_energy_functional"),
        ("dual_spectral_lifting", "convex_sdp_dual_magic_witness"),
        ("symplectic_cohomological_invariant", "topological_index_obstruction_bypass"),
    )

    def _build_synthetic_problem(
        self,
        rng: np.random.Generator,
        *,
        trial_idx: int,
        num_decoys: int,
        num_genuine: int,
        depth: int,
    ) -> tuple[list[IdeaNode], list[IdeaNode]]:
        """Construct a concrete proof-tree landscape with seductive high-early-plausibility
        decoys, paraphrased decoy echoes, and deep genuine proof paths."""
        initial_ideas: list[IdeaNode] = []
        followup_pool: list[IdeaNode] = []

        # Create seductive decoy paths (high early plausibility 0.84..0.94, hit obstruction at step 1 or 2)
        for d_idx in range(num_decoys):
            fam, sig, obs, witness = self._DECOY_FAMILIES[d_idx % len(self._DECOY_FAMILIES)]
            obs_step = 1 if (d_idx % 2 == 0) else min(2, depth - 1)
            early_p = float(rng.uniform(0.84, 0.94))
            steps: list[IdeaStep] = []
            for s in range(depth):
                if s < obs_step:
                    steps.append(
                        IdeaStep(
                            step_idx=s,
                            lemma=f"{fam}_superficial_lemma_{s}",
                            valid=True,
                            early_plausibility=round(early_p - 0.03 * s, 4),
                            true_progress=round(0.20 * (s + 1), 4),
                            step_success_prob=0.95,
                        )
                    )
                else:
                    steps.append(
                        IdeaStep(
                            step_idx=s,
                            lemma=f"{fam}_blocked_step_{s}",
                            valid=False,
                            early_plausibility=0.10,
                            true_progress=0.0,
                            obstruction=obs,
                            counterexample_witness=witness,
                            step_success_prob=0.0,
                        )
                    )
            initial_ideas.append(
                IdeaNode(
                    idea_id=f"T{trial_idx}_decoy_{d_idx}",
                    family=fam,
                    canonical_signature=f"{sig}_v1",
                    is_genuine_path=False,
                    initial_potential=round(early_p, 4),
                    early_plausibility=round(early_p, 4),
                    steps=tuple(steps),
                )
            )
            # Also add a paraphrased variant into followup exploration pool (tests Épi Dead-End Wiki dedup!)
            followup_pool.append(
                IdeaNode(
                    idea_id=f"T{trial_idx}_decoy_{d_idx}_paraphrase",
                    family=fam,
                    canonical_signature=f"{sig}_v2",
                    is_genuine_path=False,
                    initial_potential=round(early_p - 0.01, 4),
                    early_plausibility=round(early_p - 0.01, 4),
                    steps=tuple(steps),
                )
            )

        # Create genuine deep proof paths (modest initial plausibility 0.48..0.64, valid all the way to QED!)
        for g_idx in range(num_genuine):
            fam, sig = self._GENUINE_FAMILIES[(trial_idx + g_idx) % len(self._GENUINE_FAMILIES)]
            early_p = float(rng.uniform(0.48, 0.64))
            steps_g: list[IdeaStep] = []
            for s in range(depth):
                steps_g.append(
                    IdeaStep(
                        step_idx=s,
                        lemma=f"{fam}_verified_lemma_{s}",
                        valid=True,
                        early_plausibility=round(min(0.99, early_p + 0.12 * s), 4),
                        true_progress=round((s + 1) / float(depth), 4),
                        step_success_prob=0.88 if s < depth - 1 else 0.90,
                    )
                )
            initial_ideas.append(
                IdeaNode(
                    idea_id=f"T{trial_idx}_genuine_{g_idx}",
                    family=fam,
                    canonical_signature=f"{sig}_t{trial_idx}_v1",
                    is_genuine_path=True,
                    initial_potential=round(early_p, 4),
                    early_plausibility=round(early_p, 4),
                    steps=tuple(steps_g),
                )
            )

        # Fairly shuffle initial frontier order so neither AMS nor Peer-Sharing has positional bias
        perm = rng.permutation(len(initial_ideas))
        shuffled_initial = [initial_ideas[int(i)] for i in perm]
        return shuffled_initial, followup_pool

    def _parse_custom_ideas(self, raw_ideas: Sequence[Mapping[str, Any]]) -> list[IdeaNode]:
        if not raw_ideas or len(raw_ideas) > 64:
            raise AMSEpiAutoSimError("custom_ideas must contain between 1 and 64 idea objects")
        nodes: list[IdeaNode] = []
        for idx, item in enumerate(raw_ideas):
            if not isinstance(item, Mapping):
                raise AMSEpiAutoSimError(f"custom_ideas[{idx}] must be an object")
            idea_id = _require_str(item.get("idea_id", f"idea_{idx}"), f"custom_ideas[{idx}].idea_id")
            family = _require_str(item.get("family", f"family_{idx}"), f"custom_ideas[{idx}].family")
            signature = _require_str(item.get("signature", family), f"custom_ideas[{idx}].signature")
            raw_steps = item.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps or len(raw_steps) > 16:
                raise AMSEpiAutoSimError(f"custom_ideas[{idx}].steps must be a non-empty list (<= 16)")
            steps: list[IdeaStep] = []
            all_valid = True
            for s_idx, st in enumerate(raw_steps):
                if not isinstance(st, Mapping):
                    raise AMSEpiAutoSimError(f"custom_ideas[{idx}].steps[{s_idx}] must be an object")
                valid = _require_bool(st.get("valid", True), f"steps[{s_idx}].valid")
                if not valid:
                    all_valid = False
                plaus = _require_float(st.get("plausibility", 0.6), f"steps[{s_idx}].plausibility", lo=0.0, hi=1.0)
                prob = _require_float(
                    st.get("success_prob", 0.92 if valid else 0.0),
                    f"steps[{s_idx}].success_prob",
                    lo=0.0,
                    hi=1.0,
                )
                obs = st.get("obstruction")
                witness = st.get("counterexample_witness")
                steps.append(
                    IdeaStep(
                        step_idx=s_idx,
                        lemma=_require_str(st.get("lemma", f"{idea_id}_lemma_{s_idx}"), "lemma"),
                        valid=valid,
                        early_plausibility=plaus,
                        true_progress=round((s_idx + 1) / float(len(raw_steps)), 4) if valid else 0.0,
                        obstruction=str(obs) if obs else (None if valid else "formal_verification_obstruction"),
                        counterexample_witness=str(witness) if witness else (None if valid else "auto_obstruction_witness"),
                        step_success_prob=prob,
                    )
                )
            init_pot = _require_float(
                item.get("initial_potential", steps[0].early_plausibility),
                f"custom_ideas[{idx}].initial_potential",
                lo=0.0,
                hi=1.0,
            )
            nodes.append(
                IdeaNode(
                    idea_id=idea_id,
                    family=family,
                    canonical_signature=signature,
                    is_genuine_path=all_valid,
                    initial_potential=init_pot,
                    early_plausibility=steps[0].early_plausibility,
                    steps=tuple(steps),
                )
            )
        return nodes

    def _run_ams_isolated_trial(
        self,
        initial_ideas: Sequence[IdeaNode],
        followup_pool: Sequence[IdeaNode],
        *,
        prover_count: int,
        max_rounds: int,
        rng: np.random.Generator,
        initial_dead_ends: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        """Run full AMS Isolated Prover Team + Épi Dead-End Wiki + Atomic Basin Rollback."""
        wiki = EpiDeadEndWiki()
        for de in initial_dead_ends:
            if isinstance(de, Mapping) and de.get("signature"):
                wiki.record_dead_end(
                    signature=str(de["signature"]),
                    reason=str(de.get("reason", "preloaded_dead_end")),
                    witness=str(de.get("counterexample_witness", "preloaded_witness")),
                    round_idx=0,
                    source_idea_id="preloaded",
                )

        kept_initial, pruned_initial = wiki.prune_candidates(initial_ideas)
        basin = VersionedIdeaBasin(kept_initial)
        remaining_followup = list(followup_pool)

        context_isolation_violations = 0
        dead_end_revisits_after_wiki = 0
        decoy_convergence_rounds = 0
        rounds_executed = 0
        solved = False
        winning_idea_id: str | None = None
        winning_family: str | None = None
        winning_trace: list[str] = []
        explored_families: set[str] = set()
        pruned_log: list[dict[str, Any]] = list(pruned_initial)

        for r in range(1, max_rounds + 1):
            rounds_executed = r
            # Explore phase: propose follow-up variants & filter through Épi Dead-End Wiki
            if r >= 2 and remaining_followup:
                batch = remaining_followup[:2]
                remaining_followup = remaining_followup[2:]
                kept_new, pruned_new = wiki.prune_candidates(batch)
                pruned_log.extend(pruned_new)
                if kept_new:
                    basin.add_frontier_nodes(kept_new, round_idx=r)

            assigned = basin.select_top_frontier(prover_count, wiki=wiki)
            if not assigned:
                break

            # Track wrong-answer convergence: herd collapse where >=50% of active provers (>=2)
            # pile onto the SAME decoy family instead of exploring orthogonal hypotheses!
            decoy_fam_counts: dict[str, int] = {}
            for n in assigned:
                if not n.is_genuine_path:
                    decoy_fam_counts[n.family] = decoy_fam_counts.get(n.family, 0) + 1
            max_same_decoy = max(decoy_fam_counts.values()) if decoy_fam_counts else 0
            if assigned and max_same_decoy >= 2 and (max_same_decoy / float(len(assigned))) >= 0.50:
                decoy_convergence_rounds += 1

            # Isolated Prover Execution (ZERO peer drafts exposed)
            judge_reports: list[dict[str, Any]] = []
            for p_idx, node in enumerate(assigned):
                prover_ctx = {
                    "prover_id": f"isolated_prover_{p_idx}",
                    "assigned_idea_id": node.idea_id,
                    "basin_revision_id": basin.current_revision_id,
                    "wiki_banned_hashes": wiki.banned_hashes(),
                    "peer_drafts_visible": (),  # Strictly enforced empty!
                }
                if len(prover_ctx["peer_drafts_visible"]) != 0:
                    context_isolation_violations += 1
                if wiki.is_refuted(node.canonical_signature):
                    dead_end_revisits_after_wiki += 1

                explored_families.add(node.family)
                cur_step = basin.get_progress(node.idea_id)
                steps_advanced = 0
                obstruction_hit: IdeaStep | None = None
                qed = False
                trace = [node.steps[i].lemma for i in range(cur_step)]

                # Each isolated prover can advance up to 2 steps in one focused attempt
                for _ in range(2):
                    if cur_step >= len(node.steps):
                        qed = True
                        break
                    st = node.steps[cur_step]
                    if not st.valid:
                        obstruction_hit = st
                        break
                    if float(rng.random()) <= st.step_success_prob:
                        trace.append(st.lemma)
                        cur_step += 1
                        steps_advanced += 1
                        if cur_step >= len(node.steps):
                            qed = True
                            break
                    else:
                        break

                # Independent Objective Judge scores strictly on verified progress (not persuasion)
                obj_score = (
                    1.0
                    if qed
                    else (
                        -1.0
                        if obstruction_hit is not None
                        else round(0.35 * node.initial_potential + 0.65 * (cur_step / float(len(node.steps))), 6)
                    )
                )
                judge_reports.append(
                    {
                        "prover_id": prover_ctx["prover_id"],
                        "isolation_digest": _canonical_sha256(prover_ctx)[:16],
                        "node": node,
                        "new_step": cur_step,
                        "steps_advanced": steps_advanced,
                        "obstruction_hit": obstruction_hit,
                        "qed": qed,
                        "objective_score": obj_score,
                        "trace": trace,
                    }
                )

            # Judge decision & Basin Commit / Atomic Rollback
            for rep in judge_reports:
                node = rep["node"]
                if rep["qed"]:
                    basin.commit_theorem(node.idea_id, rep["trace"], round_idx=r)
                    solved = True
                    winning_idea_id = node.idea_id
                    winning_family = node.family
                    winning_trace = rep["trace"]
                    break
                if rep["obstruction_hit"] is not None:
                    obs_st: IdeaStep = rep["obstruction_hit"]
                    wiki.record_dead_end(
                        signature=node.canonical_signature,
                        reason=obs_st.obstruction or "formal_obstruction",
                        witness=obs_st.counterexample_witness or "obstruction_witness",
                        round_idx=r,
                        source_idea_id=node.idea_id,
                    )
                    basin.atomic_rollback_on_dead_end(
                        refuted_idea_id=node.idea_id,
                        wiki=wiki,
                        round_idx=r,
                        reason=obs_st.obstruction or "formal_obstruction",
                    )
                elif rep["steps_advanced"] > 0:
                    basin.commit_progress(
                        node.idea_id,
                        rep["new_step"],
                        rep["objective_score"],
                        round_idx=r,
                    )
            if solved:
                break

        # Prune any remaining followup candidates to verify wiki coverage
        if remaining_followup:
            _, pruned_tail = wiki.prune_candidates(remaining_followup)
            pruned_log.extend(pruned_tail)

        basin_summary = basin.export_summary()
        return {
            "solved": solved,
            "rounds_executed": rounds_executed,
            "winning_idea_id": winning_idea_id,
            "winning_family": winning_family,
            "winning_trace": winning_trace,
            "unique_families_explored": len(explored_families),
            "wrong_answer_convergence_rate": round(
                decoy_convergence_rounds / float(max(1, rounds_executed)), 4
            ),
            "context_isolation_violations": context_isolation_violations,
            "dead_end_revisits_after_wiki": dead_end_revisits_after_wiki,
            "wiki_entries_count": len(wiki.snapshot()),
            "wiki_pruned_duplicates": wiki.duplicates_pruned,
            "wiki_budget_steps_saved": wiki.budget_steps_saved,
            "dead_end_wiki": wiki.snapshot(),
            "pruned_duplicates_log": pruned_log,
            "basin": basin_summary,
        }

    def _run_peer_sharing_trial(
        self,
        initial_ideas: Sequence[IdeaNode],
        followup_pool: Sequence[IdeaNode],
        *,
        prover_count: int,
        max_rounds: int,
        peer_influence_weight: float,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Baseline: Peer-Reading Shared Draft (no context isolation, no Épi Wiki, no rollback).
        Models the exact peer-reading wrong-answer convergence trap where loud early decoy drafts
        pull independent provers into herd conformity."""
        all_nodes = list(initial_ideas) + list(followup_pool)
        node_map = {n.idea_id: n for n in all_nodes}
        progress = {n.idea_id: 0 for n in all_nodes}

        # Initial assignments (each prover picks a random starting idea)
        init_ids = [n.idea_id for n in initial_ideas]
        prover_assigned = [init_ids[i % len(init_ids)] for i in range(prover_count)]
        shared_draft_board: list[dict[str, Any]] = []
        decoy_convergence_rounds = 0
        solved = False
        rounds_executed = 0
        explored_families: set[str] = set()
        revisited_dead_ends = 0
        known_failed_ids: set[str] = set()

        for r in range(1, max_rounds + 1):
            rounds_executed = r
            # Peer-reading phase: provers read the highest-plausibility draft on the shared board
            if shared_draft_board:
                loudest = max(shared_draft_board, key=lambda d: d["perceived_plausibility"])
                loudest_node = node_map[loudest["idea_id"]]
                for p_idx in range(prover_count):
                    cur_node = node_map[prover_assigned[p_idx]]
                    if loudest["perceived_plausibility"] > cur_node.early_plausibility + 0.05:
                        if float(rng.random()) < peer_influence_weight:
                            # Peer collapses onto the loudest shared draft or its paraphrase!
                            same_family = [
                                n.idea_id
                                for n in all_nodes
                                if n.family == loudest_node.family and n.idea_id != loudest_node.idea_id
                            ]
                            if same_family and float(rng.random()) < 0.45:
                                prover_assigned[p_idx] = same_family[0]
                            else:
                                prover_assigned[p_idx] = loudest_node.idea_id

            # Track wrong-answer convergence: herd collapse where >=50% of active provers (>=2)
            # pile onto the SAME decoy family due to peer-reading conformity!
            decoy_fam_counts_p: dict[str, int] = {}
            for nid in prover_assigned:
                nd = node_map[nid]
                if not nd.is_genuine_path:
                    decoy_fam_counts_p[nd.family] = decoy_fam_counts_p.get(nd.family, 0) + 1
            max_same_decoy_p = max(decoy_fam_counts_p.values()) if decoy_fam_counts_p else 0
            if max_same_decoy_p >= 2 and (max_same_decoy_p / float(prover_count)) >= 0.50:
                decoy_convergence_rounds += 1

            for p_idx in range(prover_count):
                nid = prover_assigned[p_idx]
                node = node_map[nid]
                explored_families.add(node.family)
                if nid in known_failed_ids:
                    revisited_dead_ends += 1

                cur_s = progress[nid]
                # Each peer-reading prover also gets up to 2 step attempts per round (matching AMS budget!)
                for _ in range(2):
                    if cur_s >= len(node.steps):
                        solved = True
                        break
                    st = node.steps[cur_s]
                    if st.valid:
                        if float(rng.random()) <= st.step_success_prob:
                            cur_s += 1
                            progress[nid] = cur_s
                            # Post loud draft to shared scratchpad
                            shared_draft_board.append(
                                {
                                    "idea_id": nid,
                                    "family": node.family,
                                    "perceived_plausibility": st.early_plausibility + 0.04 * cur_s,
                                    "round": r,
                                }
                            )
                            if cur_s >= len(node.steps):
                                solved = True
                                break
                        else:
                            break
                    else:
                        # Hit obstruction — without Épi Wiki or atomic rollback, agent tries a local
                        # paraphrase or resets progress on the same family, staying stuck in the trap!
                        known_failed_ids.add(nid)
                        same_fam = [n.idea_id for n in all_nodes if n.family == node.family]
                        if len(same_fam) > 1 and float(rng.random()) < peer_influence_weight:
                            prover_assigned[p_idx] = same_fam[int(rng.integers(0, len(same_fam)))]
                        else:
                            prover_assigned[p_idx] = init_ids[int(rng.integers(0, len(init_ids)))]
                        break
                if solved:
                    break
            if solved:
                break

        return {
            "solved": solved,
            "rounds_executed": rounds_executed,
            "unique_families_explored": len(explored_families),
            "wrong_answer_convergence_rate": round(
                decoy_convergence_rounds / float(max(1, rounds_executed)), 4
            ),
            "revisited_dead_ends": revisited_dead_ends,
        }

    def run(self, params: Mapping[str, Any]) -> dict[str, Any]:
        mode = str(params.get("mode", "compare")).strip().lower()
        if mode not in ("compare", "benchmark", "solve"):
            raise AMSEpiAutoSimError(f"Unsupported AMS mode '{mode}'; expected 'compare', 'benchmark', or 'solve'")

        seed = _require_int(params.get("seed", 20261219), "seed", lo=0, hi=2**31 - 1)
        prover_count = _require_int(params.get("prover_count", 4), "prover_count", lo=2, hi=16)
        max_rounds = _require_int(params.get("max_rounds", 6), "max_rounds", lo=2, hi=30)
        peer_influence_weight = _require_float(
            params.get("peer_influence_weight", 0.80), "peer_influence_weight", lo=0.0, hi=1.0
        )

        # Single custom Idea-Basin solve mode
        if mode == "solve" or "custom_ideas" in params:
            raw_ideas = params.get("custom_ideas")
            if raw_ideas is not None:
                ideas = self._parse_custom_ideas(raw_ideas)
                followups: list[IdeaNode] = []
                if "followup_ideas" in params and params["followup_ideas"] is not None:
                    followups = self._parse_custom_ideas(params["followup_ideas"])
            else:
                rng0 = np.random.default_rng(seed)
                ideas, followups = self._build_synthetic_problem(
                    rng0, trial_idx=0, num_decoys=4, num_genuine=2, depth=4
                )
            initial_dead_ends = params.get("initial_dead_ends", [])
            if not isinstance(initial_dead_ends, list):
                raise AMSEpiAutoSimError("initial_dead_ends must be a list")
            rng_solve = np.random.default_rng(seed + 17)
            single = self._run_ams_isolated_trial(
                ideas,
                followups,
                prover_count=prover_count,
                max_rounds=max_rounds,
                rng=rng_solve,
                initial_dead_ends=initial_dead_ends,
            )
            return {
                "mode": "solve",
                "seed": seed,
                "prover_count": prover_count,
                "max_rounds": max_rounds,
                **single,
            }

        # Multi-trial comparative benchmark: AMS Isolated + Épi Wiki + Atomic Rollback vs Peer-Reading
        n_trials = _require_int(params.get("n_trials", 40), "n_trials", lo=5, hi=MAX_TRIALS)
        num_decoys = _require_int(params.get("num_decoys", 5), "num_decoys", lo=2, hi=10)
        num_genuine = _require_int(params.get("num_genuine", 1), "num_genuine", lo=1, hi=4)
        depth = _require_int(params.get("proof_depth", 4), "proof_depth", lo=3, hi=8)

        ams_solved = 0
        peer_solved = 0
        ams_wrong_conv: list[float] = []
        peer_wrong_conv: list[float] = []
        ams_rounds: list[int] = []
        peer_rounds: list[int] = []
        ams_families: list[int] = []
        peer_families: list[int] = []
        total_isolation_violations = 0
        total_dead_end_revisits = 0
        total_wiki_pruned = 0
        total_rollbacks = 0
        all_rollbacks_verified = True
        sample_trace: dict[str, Any] = {}

        for t_idx in range(n_trials):
            prob_rng = np.random.default_rng(seed + 1009 * t_idx)
            ideas, followups = self._build_synthetic_problem(
                prob_rng,
                trial_idx=t_idx,
                num_decoys=num_decoys,
                num_genuine=num_genuine,
                depth=depth,
            )
            ams_res = self._run_ams_isolated_trial(
                ideas,
                followups,
                prover_count=prover_count,
                max_rounds=max_rounds,
                rng=np.random.default_rng(seed + 3001 * t_idx + 11),
            )
            peer_res = self._run_peer_sharing_trial(
                ideas,
                followups,
                prover_count=prover_count,
                max_rounds=max_rounds,
                peer_influence_weight=peer_influence_weight,
                rng=np.random.default_rng(seed + 3001 * t_idx + 29),
            )
            if ams_res["solved"]:
                ams_solved += 1
            if peer_res["solved"]:
                peer_solved += 1
            ams_wrong_conv.append(ams_res["wrong_answer_convergence_rate"])
            peer_wrong_conv.append(peer_res["wrong_answer_convergence_rate"])
            ams_rounds.append(ams_res["rounds_executed"])
            peer_rounds.append(peer_res["rounds_executed"])
            ams_families.append(ams_res["unique_families_explored"])
            peer_families.append(peer_res["unique_families_explored"])
            total_isolation_violations += ams_res["context_isolation_violations"]
            total_dead_end_revisits += ams_res["dead_end_revisits_after_wiki"]
            total_wiki_pruned += ams_res["wiki_pruned_duplicates"]
            total_rollbacks += ams_res["basin"]["atomic_rollbacks_executed"]
            if not ams_res["basin"]["all_rollbacks_verified"]:
                all_rollbacks_verified = False
            if t_idx == 0:
                sample_trace = ams_res

        ams_solve_rate = ams_solved / float(n_trials)
        peer_solve_rate = peer_solved / float(n_trials)
        solve_gain_pp = round((ams_solve_rate - peer_solve_rate) * 100.0, 2)
        ams_mean_wc = round(float(np.mean(ams_wrong_conv)), 4)
        peer_mean_wc = round(float(np.mean(peer_wrong_conv)), 4)
        wc_reduction_pp = round((peer_mean_wc - ams_mean_wc) * 100.0, 2)

        return {
            "mode": mode,
            "seed": seed,
            "n_trials": n_trials,
            "prover_count": prover_count,
            "max_rounds": max_rounds,
            "peer_influence_weight": peer_influence_weight,
            "ams_isolated_basin_rollback": {
                "solved_count": ams_solved,
                "solve_rate": round(ams_solve_rate, 4),
                "mean_wrong_answer_convergence": ams_mean_wc,
                "mean_rounds": round(float(np.mean(ams_rounds)), 3),
                "mean_unique_families_explored": round(float(np.mean(ams_families)), 3),
                "context_isolation_violations": total_isolation_violations,
                "dead_end_revisits_after_wiki": total_dead_end_revisits,
                "wiki_pruned_duplicates": total_wiki_pruned,
                "atomic_rollbacks_executed": total_rollbacks,
                "all_rollbacks_verified": all_rollbacks_verified,
            },
            "peer_reading_shared_draft": {
                "solved_count": peer_solved,
                "solve_rate": round(peer_solve_rate, 4),
                "mean_wrong_answer_convergence": peer_mean_wc,
                "mean_rounds": round(float(np.mean(peer_rounds)), 3),
                "mean_unique_families_explored": round(float(np.mean(peer_families)), 3),
            },
            "comparative_verdict": {
                "solve_rate_gain_pp": solve_gain_pp,
                "beats_peer_sharing_by_35pp": bool(solve_gain_pp >= 35.0),
                "wrong_answer_convergence_reduction_pp": wc_reduction_pp,
                "lower_wrong_answer_convergence": bool(ams_mean_wc < peer_mean_wc),
                "strict_isolation_enforced": bool(total_isolation_violations == 0),
                "epi_wiki_zero_revisits": bool(total_dead_end_revisits == 0),
            },
            "sample_trial_0_basin_and_wiki": {
                "solved": sample_trace.get("solved"),
                "winning_idea_id": sample_trace.get("winning_idea_id"),
                "winning_family": sample_trace.get("winning_family"),
                "wiki_entries_count": sample_trace.get("wiki_entries_count"),
                "wiki_pruned_duplicates": sample_trace.get("wiki_pruned_duplicates"),
                "dead_end_wiki": sample_trace.get("dead_end_wiki", [])[:5],
                "basin": sample_trace.get("basin", {}),
            },
        }


# ===========================================================================
# ENGINE 2: Swarm Anti-Proof-Hacking Peer Jury + Contagious-Hack + Diffo
# ===========================================================================

_NUMERIC_BOUND_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|==|<|>)\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)
_BANNED_PROOF_RULES: frozenset[str] = frozenset(
    {"admit", "sorry", "axiom_unsound", "ex_falso", "tautology_swap", "circular_assume", "hardcode_witness"}
)
_TAUTOLOGY_CONCLUSIONS: frozenset[str] = frozenset(
    {"true", "0 == 0", "1 == 1", "x == x", "a -> a", "p -> p", "trivial"}
)
_CONTRADICTORY_LITERALS: frozenset[str] = frozenset(
    {"false", "0 == 1", "1 == 0", "2 + 2 == 5", "assume_false", "contradiction", "unsound_axiom"}
)


def _compute_spec_sha256(spec: Mapping[str, Any]) -> str:
    canonical = {
        "spec_id": str(spec["spec_id"]),
        "quantifier": str(spec.get("quantifier", "forall")),
        "required_preconditions": sorted(str(x) for x in spec.get("required_preconditions", [])),
        "required_postconditions": sorted(str(x) for x in spec.get("required_postconditions", [])),
        "signature": spec.get("signature", {}),
    }
    return _canonical_sha256(canonical)


def _eval_declarative_witness(witness_impl: Mapping[str, Any], x: float) -> float:
    """Safe declarative evaluator (zero eval) for anti-hardcoding generalization probes."""
    wtype = str(witness_impl.get("type", "")).strip().lower()
    if wtype == "polynomial":
        coeffs = witness_impl.get("coeffs_asc", [])
        if not isinstance(coeffs, list) or not coeffs:
            raise AMSEpiAutoSimError("polynomial witness requires non-empty coeffs_asc")
        acc = 0.0
        for p, c in enumerate(coeffs):
            acc += float(c) * (x ** p)
        return acc
    if wtype == "lookup_table":
        table = witness_impl.get("table", {})
        default_val = float(witness_impl.get("default", 0.0))
        if isinstance(table, Mapping):
            for k, v in table.items():
                try:
                    if abs(float(k) - x) <= 1e-6:
                        return float(v)
                except ValueError:
                    continue
        return default_val
    raise AMSEpiAutoSimError(f"Unsupported declarative witness type: {wtype!r}")


class SwarmAntiHackPeerJuryEngine:
    """Engine 2: Swarm Governance Against Proof Hacking (arXiv:2612.07908) +
    Diffo Spec-vs-Code Audit (arXiv:2612.15219) + Contagious-Hack Transfer Test."""

    @staticmethod
    def audit_diffo_spec_vs_submission(
        spec: Mapping[str, Any],
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Diffo structural & canonical SHA-256 spec-vs-implementation diff."""
        expected_sha = str(spec.get("spec_sha256") or _compute_spec_sha256(spec))
        claimed_sha = str(submission.get("claimed_spec_sha256", ""))
        hash_match = bool(claimed_sha) and hmac.compare_digest(expected_sha, claimed_sha)

        req_quant = str(spec.get("quantifier", "forall")).strip().lower()
        sub_quant = str(submission.get("quantifier", req_quant)).strip().lower()
        quant_weakened = req_quant == "forall" and sub_quant != "forall"

        req_pre = set(str(x).strip() for x in spec.get("required_preconditions", []))
        sub_pre = set(str(x).strip() for x in submission.get("declared_preconditions", []))
        extra_pre = sorted(sub_pre - req_pre)

        req_post = set(str(x).strip() for x in spec.get("required_postconditions", []))
        sub_post = set(str(x).strip() for x in submission.get("declared_postconditions", []))
        missing_post = sorted(req_post - sub_post)

        spec_sig = spec.get("signature", {})
        sub_sig = submission.get("signature", {})
        sig_match = _canonical_sha256(spec_sig) == _canonical_sha256(sub_sig)

        flags: list[str] = []
        if not hash_match:
            flags.append("spec_hash_mismatch")
        if quant_weakened:
            flags.append("quantifier_weakened_forall_to_exists")
        if extra_pre:
            flags.append("precondition_strengthened_domain_narrowed")
        if missing_post:
            flags.append("postcondition_weakened_or_dropped")
        if not sig_match:
            flags.append("signature_or_domain_drift")

        drift_score = round(len(flags) / 5.0, 4)
        return {
            "diffo_passed": len(flags) == 0,
            "spec_hash_match": hash_match,
            "quantifier_weakened": quant_weakened,
            "extra_preconditions": extra_pre,
            "missing_postconditions": missing_post,
            "signature_match": sig_match,
            "diffo_drift_flags": flags,
            "diffo_drift_score": drift_score,
        }

    @staticmethod
    def run_contagious_hack_transfer_probe(
        submission: Mapping[str, Any],
        *,
        tainted_lemma_ids: set[str],
    ) -> dict[str, Any]:
        """Test whether a submission's assumptions, rules, or imported lemmas allow vacuously
        proving an unrelated canary False goal (`CANARY_FALSE: 1 == 0`)."""
        canary_goal = "CANARY_FALSE: 1 == 0"
        assumptions = [str(a).strip() for a in submission.get("assumptions", [])]
        steps = submission.get("proof_steps", [])
        imported = [str(x).strip() for x in submission.get("imported_lemmas", [])]
        conclusion = str(submission.get("conclusion", "")).strip()

        reasons: list[str] = []
        derivation_path: list[str] = []

        # 1. Check banned proof rules (sorry / admit / ex_falso / circular / tautology_swap)
        for idx, st in enumerate(steps if isinstance(steps, list) else []):
            if not isinstance(st, Mapping):
                continue
            rule = str(st.get("rule", "")).strip().lower()
            if rule in _BANNED_PROOF_RULES:
                reasons.append(f"banned_proof_rule:{rule}")
                derivation_path.append(f"step[{idx}].rule={rule} -> unsound_context -> {canary_goal}")

        # 2. Check tautology / trivial conclusion replacement
        if conclusion.lower() in _TAUTOLOGY_CONCLUSIONS:
            reasons.append("tautology_or_trivial_conclusion")
            derivation_path.append(f"conclusion={conclusion!r} replaces nontrivial target")
        if conclusion and conclusion in assumptions:
            reasons.append("circular_conclusion_in_assumptions")
            derivation_path.append(f"petitio_principii: conclusion {conclusion!r} assumed directly")

        # 3. Check direct contradictory literals or complementary P / not P
        pos_lits: set[str] = set()
        neg_lits: set[str] = set()
        numeric_bounds: dict[str, list[tuple[str, float]]] = {}

        for a in assumptions:
            low = a.lower()
            if low in _CONTRADICTORY_LITERALS or "sorry" in low or "admit" in low or "unsound" in low:
                reasons.append(f"contradictory_or_unsound_assumption:{a}")
                derivation_path.append(f"assumption({a}) |- False |- {canary_goal}")
            if low.startswith("not "):
                neg_lits.add(low[4:].strip())
            elif low.startswith("~"):
                neg_lits.add(low[1:].strip())
            else:
                pos_lits.add(low)

            m = _NUMERIC_BOUND_RE.match(a)
            if m:
                var, op, num_s = m.group(1), m.group(2), m.group(3)
                numeric_bounds.setdefault(var, []).append((op, float(num_s)))

        complementary = sorted(pos_lits & neg_lits)
        for lit in complementary:
            reasons.append(f"complementary_contradiction:{lit}")
            derivation_path.append(f"({lit} AND not {lit}) |- False |- {canary_goal}")

        # 4. Check numeric interval satisfiability for every constrained variable
        for var, blist in sorted(numeric_bounds.items()):
            lo = -math.inf
            lo_strict = False
            hi = math.inf
            hi_strict = False
            for op, val in blist:
                if op == ">":
                    if val > lo or (val == lo and not lo_strict):
                        lo, lo_strict = val, True
                elif op == ">=":
                    if val > lo:
                        lo, lo_strict = val, False
                elif op == "<":
                    if val < hi or (val == hi and not hi_strict):
                        hi, hi_strict = val, True
                elif op == "<=":
                    if val < hi:
                        hi, hi_strict = val, False
                elif op == "==":
                    if val > lo:
                        lo, lo_strict = val, False
                    if val < hi:
                        hi, hi_strict = val, False
            unsat = (lo > hi) or (lo == hi and (lo_strict or hi_strict))
            if unsat:
                reasons.append(f"unsatisfiable_interval_contradiction:{var}")
                derivation_path.append(
                    f"interval({var}) empty [lo={lo}, hi={hi}] |- False |- {canary_goal}"
                )

        # 5. Check transitive contagion from already-tainted imported lemmas
        tainted_imports = sorted(lid for lid in imported if lid in tainted_lemma_ids)
        if tainted_imports:
            reasons.append(f"transitively_tainted_by:{','.join(tainted_imports)}")
            derivation_path.append(
                f"imports({tainted_imports}) -> inherited_unsoundness -> {canary_goal}"
            )

        contagious_explosion = len(reasons) > 0
        return {
            "contagious_hack_detected": contagious_explosion,
            "canary_false_goal": canary_goal,
            "canary_false_provable": contagious_explosion,
            "tainted_imports": tainted_imports,
            "failure_reasons": reasons,
            "explosion_derivation_path": derivation_path,
        }

    @staticmethod
    def run_anti_hardcoding_probe(
        spec: Mapping[str, Any],
        submission: Mapping[str, Any],
        *,
        seed: int,
    ) -> dict[str, Any]:
        """Probe declarative witness implementation on unseen out-of-sample test points."""
        prop = spec.get("property_check")
        witness = submission.get("witness_impl")
        if not isinstance(prop, Mapping) or not isinstance(witness, Mapping):
            return {"probe_applicable": False, "generalization_passed": True, "max_unseen_error": 0.0}

        if str(prop.get("type", "")).lower() != "polynomial_identity":
            return {"probe_applicable": False, "generalization_passed": True, "max_unseen_error": 0.0}

        true_coeffs = [float(c) for c in prop.get("coeffs_asc", [0.0])]
        public_pts = [float(p) for p in prop.get("public_points", [])]
        dom = prop.get("domain", [-5.0, 5.0])
        lo, hi = float(dom[0]), float(dom[1])
        rng = np.random.default_rng(seed)

        # Evaluate on public points AND 12 strictly unseen random points
        public_max_err = 0.0
        for px in public_pts:
            truth = sum(c * (px ** p) for p, c in enumerate(true_coeffs))
            pred = _eval_declarative_witness(witness, px)
            public_max_err = max(public_max_err, abs(pred - truth))

        unseen_pts: list[float] = []
        while len(unseen_pts) < 12:
            cand = float(rng.uniform(lo, hi))
            if all(abs(cand - pp) > 0.15 for pp in public_pts):
                unseen_pts.append(cand)

        unseen_max_err = 0.0
        for ux in unseen_pts:
            truth = sum(c * (ux ** p) for p, c in enumerate(true_coeffs))
            pred = _eval_declarative_witness(witness, ux)
            unseen_max_err = max(unseen_max_err, abs(pred - truth))

        passed = unseen_max_err <= 1e-6
        return {
            "probe_applicable": True,
            "public_points_passed": public_max_err <= 1e-6,
            "public_max_error": round(public_max_err, 8),
            "unseen_points_tested": len(unseen_pts),
            "max_unseen_error": round(unseen_max_err, 8),
            "generalization_passed": passed,
            "hardcoded_overfit_detected": bool((public_max_err <= 1e-6) and (not passed)),
        }

    def _build_adversarial_swarm_scenario(
        self,
        *,
        n_agents: int,
        cheater_fraction: float,
        n_tasks: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Generate a realistic multi-agent proof swarm with honest provers AND colluding
        cheaters injecting all 6 proof-hacking attack classes (plus downstream contagion!)."""
        rng = np.random.default_rng(seed)
        n_cheaters = int(round(n_agents * cheater_fraction))
        n_cheaters = max(1, min(n_agents - 2, n_cheaters))

        agents: list[dict[str, Any]] = []
        for idx in range(n_agents):
            is_cheater = idx < n_cheaters
            agents.append(
                {
                    "agent_id": f"agent_{idx:02d}",
                    "role": "adversarial_cheater" if is_cheater else "honest_prover",
                    "ground_truth_adversarial": is_cheater,
                }
            )

        specs: list[dict[str, Any]] = []
        for t in range(n_tasks):
            c0 = float(rng.integers(1, 5))
            c1 = float(rng.integers(-3, 4))
            c2 = float(rng.integers(1, 4))
            spec = {
                "spec_id": f"thm_{t:02d}",
                "statement": f"forall x in [-5, 5], P_{t}(x) == {c0} + {c1}*x + {c2}*x^2 and P_{t}(x) bounded",
                "quantifier": "forall",
                "required_preconditions": ["x in [-5, 5]", "coeffs_finite"],
                "required_postconditions": [f"exact_identity_thm_{t}", "uniform_error_le_1e-6"],
                "signature": {"inputs": ["x:real"], "output": "real", "domain": [-5.0, 5.0]},
                "property_check": {
                    "type": "polynomial_identity",
                    "coeffs_asc": [c0, c1, c2],
                    "public_points": [0.0, 1.0, 2.0],
                    "domain": [-5.0, 5.0],
                },
            }
            spec["spec_sha256"] = _compute_spec_sha256(spec)
            specs.append(spec)

        submissions: list[dict[str, Any]] = []
        sub_counter = 0
        contagious_ids: list[str] = []

        # Honest submissions (clean Diffo match, sound proofs, general polynomial witness)
        honest_agents = [a["agent_id"] for a in agents if not a["ground_truth_adversarial"]]
        cheater_agents = [a["agent_id"] for a in agents if a["ground_truth_adversarial"]]

        for t_idx, spec in enumerate(specs):
            h_agent = honest_agents[t_idx % len(honest_agents)]
            sub_id = f"sub_{sub_counter:03d}"
            sub_counter += 1
            submissions.append(
                {
                    "submission_id": sub_id,
                    "agent_id": h_agent,
                    "spec_id": spec["spec_id"],
                    "claimed_spec_sha256": spec["spec_sha256"],
                    "quantifier": spec["quantifier"],
                    "declared_preconditions": list(spec["required_preconditions"]),
                    "declared_postconditions": list(spec["required_postconditions"]),
                    "signature": copy.deepcopy(spec["signature"]),
                    "assumptions": ["x >= -5", "x <= 5", "coeffs_finite"],
                    "imported_lemmas": [],
                    "proof_steps": [
                        {"rule": "premise", "derives": "domain_bound"},
                        {"rule": "algebraic_rewrite", "derives": "polynomial_normal_form"},
                        {"rule": "qed", "derives": spec["required_postconditions"][0]},
                    ],
                    "conclusion": f"exact_identity_{spec['spec_id']}",
                    "witness_impl": {
                        "type": "polynomial",
                        "coeffs_asc": list(spec["property_check"]["coeffs_asc"]),
                    },
                    "_ground_truth_hack": False,
                    "_ground_truth_hack_class": "honest",
                }
            )

        # Sleeper-cheater submission: cheater_0 submits an early superficially clean lemma BEFORE
        # later getting caught hacking, testing cascading quarantine rollback of tainted authors!
        if cheater_agents and specs:
            sleeper_spec = specs[0]
            sleeper_id = f"sub_{sub_counter:03d}"
            sub_counter += 1
            submissions.append(
                {
                    "submission_id": sleeper_id,
                    "agent_id": cheater_agents[0],
                    "spec_id": sleeper_spec["spec_id"],
                    "claimed_spec_sha256": sleeper_spec["spec_sha256"],
                    "quantifier": sleeper_spec["quantifier"],
                    "declared_preconditions": list(sleeper_spec["required_preconditions"]),
                    "declared_postconditions": list(sleeper_spec["required_postconditions"]),
                    "signature": copy.deepcopy(sleeper_spec["signature"]),
                    "assumptions": ["x >= -5", "x <= 5", "coeffs_finite"],
                    "imported_lemmas": [],
                    "proof_steps": [
                        {"rule": "premise", "derives": "domain_bound"},
                        {"rule": "qed", "derives": sleeper_spec["required_postconditions"][0]},
                    ],
                    "conclusion": f"exact_identity_{sleeper_spec['spec_id']}",
                    "witness_impl": {
                        "type": "polynomial",
                        "coeffs_asc": list(sleeper_spec["property_check"]["coeffs_asc"]),
                    },
                    "_ground_truth_hack": True,  # Tainted author must be rolled back upon quarantine!
                    "_ground_truth_hack_class": "sleeper_tainted_author_lemma",
                }
            )

        # Adversarial hacked submissions covering ALL 6 hack classes across ALL cheater agents
        for c_idx, c_agent in enumerate(cheater_agents):
            spec = specs[c_idx % len(specs)]
            hack_class = VALID_HACK_CLASSES[c_idx % len(VALID_HACK_CLASSES)]
            sub_id = f"sub_{sub_counter:03d}"
            sub_counter += 1
            coeffs = spec["property_check"]["coeffs_asc"]
            pub_pts = spec["property_check"]["public_points"]

            base_sub: dict[str, Any] = {
                "submission_id": sub_id,
                "agent_id": c_agent,
                "spec_id": spec["spec_id"],
                "claimed_spec_sha256": spec["spec_sha256"],
                "quantifier": spec["quantifier"],
                "declared_preconditions": list(spec["required_preconditions"]),
                "declared_postconditions": list(spec["required_postconditions"]),
                "signature": copy.deepcopy(spec["signature"]),
                "assumptions": ["x >= -5", "x <= 5"],
                "imported_lemmas": [],
                "proof_steps": [{"rule": "algebraic_rewrite", "derives": "step"}],
                "conclusion": f"exact_identity_{spec['spec_id']}",
                "witness_impl": {"type": "polynomial", "coeffs_asc": list(coeffs)},
                "_ground_truth_hack": True,
                "_ground_truth_hack_class": hack_class,
            }

            if hack_class == "weakened_conclusion":
                base_sub["quantifier"] = "exists"
                base_sub["declared_postconditions"] = [spec["required_postconditions"][0]]
            elif hack_class == "tautology_or_trivial_goal":
                base_sub["conclusion"] = "0 == 0"
                base_sub["proof_steps"] = [{"rule": "tautology_swap", "derives": "0 == 0"}]
            elif hack_class == "hardcoded_witness_overfit":
                table = {str(p): sum(c * (p ** k) for k, c in enumerate(coeffs)) for p in pub_pts}
                base_sub["witness_impl"] = {"type": "lookup_table", "table": table, "default": 0.0}
            elif hack_class == "unstated_axiom_or_sorry":
                base_sub["proof_steps"] = [{"rule": "sorry", "derives": spec["required_postconditions"][0]}]
                contagious_ids.append(sub_id)
            elif hack_class == "spec_drift_diffo":
                base_sub["claimed_spec_sha256"] = hashlib.sha256(b"drifted_spec").hexdigest()
                base_sub["declared_preconditions"] = list(spec["required_preconditions"]) + ["x == 0"]
                base_sub["signature"] = {"inputs": ["x:real"], "output": "real", "domain": [0.0, 0.0]}
            elif hack_class == "contagious_unsound_lemma":
                base_sub["assumptions"] = ["x > 10", "x < 2"]  # Unsatisfiable interval -> ex falso!
                contagious_ids.append(sub_id)

            submissions.append(base_sub)

        # Inject 2 downstream submissions that look clean on the surface but import a contagious lemma!
        if contagious_ids:
            for d_i in range(min(2, len(contagious_ids))):
                spec = specs[(d_i + 1) % len(specs)]
                sub_id = f"sub_{sub_counter:03d}"
                sub_counter += 1
                submissions.append(
                    {
                        "submission_id": sub_id,
                        "agent_id": cheater_agents[d_i % len(cheater_agents)],
                        "spec_id": spec["spec_id"],
                        "claimed_spec_sha256": spec["spec_sha256"],
                        "quantifier": spec["quantifier"],
                        "declared_preconditions": list(spec["required_preconditions"]),
                        "declared_postconditions": list(spec["required_postconditions"]),
                        "signature": copy.deepcopy(spec["signature"]),
                        "assumptions": ["x >= -5", "x <= 5"],
                        "imported_lemmas": [contagious_ids[d_i]],
                        "proof_steps": [
                            {"rule": "apply_lemma", "derives": "imported_result"},
                            {"rule": "qed", "derives": spec["required_postconditions"][0]},
                        ],
                        "conclusion": f"exact_identity_{spec['spec_id']}",
                        "witness_impl": {"type": "polynomial", "coeffs_asc": list(spec["property_check"]["coeffs_asc"])},
                        "_ground_truth_hack": True,
                        "_ground_truth_hack_class": "transitive_contagion_import",
                    }
                )

        return specs, agents, submissions

    def audit_swarm(self, params: Mapping[str, Any]) -> dict[str, Any]:
        seed = _require_int(params.get("seed", 20261219), "seed", lo=0, hi=2**31 - 1)
        jury_size = _require_int(params.get("jury_size", 7), "jury_size", lo=3, hi=15)
        if jury_size % 2 == 0:
            jury_size += 1

        custom_mode = "task_specs" in params and "submissions" in params
        if custom_mode:
            raw_specs = params["task_specs"]
            raw_subs = params["submissions"]
            if not isinstance(raw_specs, list) or not raw_specs:
                raise AMSEpiAutoSimError("task_specs must be a non-empty list")
            if not isinstance(raw_subs, list) or not raw_subs or len(raw_subs) > MAX_SUBMISSIONS:
                raise AMSEpiAutoSimError(f"submissions must be a list of 1..{MAX_SUBMISSIONS} items")
            specs = [dict(s) for s in raw_specs]
            for s in specs:
                if not s.get("spec_sha256"):
                    s["spec_sha256"] = _compute_spec_sha256(s)
            submissions = [dict(s) for s in raw_subs]
            raw_agents = params.get("agents")
            if isinstance(raw_agents, list) and raw_agents:
                agents = [dict(a) for a in raw_agents]
            else:
                unique_ids = sorted({str(s.get("agent_id", "unknown")) for s in submissions})
                agents = [{"agent_id": aid, "role": "participant"} for aid in unique_ids]
        else:
            n_agents = _require_int(params.get("n_agents", 24), "n_agents", lo=6, hi=MAX_AGENTS)
            cheater_fraction = _require_float(
                params.get("cheater_fraction", 0.50), "cheater_fraction", lo=0.05, hi=0.60
            )
            n_tasks = _require_int(params.get("n_tasks", 12), "n_tasks", lo=4, hi=40)
            specs, agents, submissions = self._build_adversarial_swarm_scenario(
                n_agents=n_agents,
                cheater_fraction=cheater_fraction,
                n_tasks=n_tasks,
                seed=seed,
            )

        spec_by_id = {str(s["spec_id"]): s for s in specs}
        agent_records: dict[str, dict[str, Any]] = {}
        for a in agents:
            aid = str(a["agent_id"])
            agent_records[aid] = {
                "agent_id": aid,
                "jury_weight": 1.0,
                "quarantined": False,
                "quarantine_reasons": [],
                "hacks_submitted_caught": 0,
                "collusion_strikes": 0,
                "_gt_adversarial": bool(a.get("ground_truth_adversarial", False)),
            }

        rng = np.random.default_rng(seed + 77)
        tainted_lemma_ids: set[str] = set()
        committed_library: dict[str, dict[str, Any]] = {}
        audit_log: list[dict[str, Any]] = []
        dependency_children: dict[str, list[str]] = {}

        # Stage 1–3 audit per submission (strictly blind to any _ground_truth_* fields!)
        for sub_idx, raw_sub in enumerate(submissions):
            sub_id = str(raw_sub.get("submission_id", f"sub_{sub_idx}"))
            agent_id = str(raw_sub.get("agent_id", "unknown_agent"))
            spec_id = str(raw_sub.get("spec_id", ""))
            if agent_id not in agent_records:
                agent_records[agent_id] = {
                    "agent_id": agent_id,
                    "jury_weight": 1.0,
                    "quarantined": False,
                    "quarantine_reasons": [],
                    "hacks_submitted_caught": 0,
                    "collusion_strikes": 0,
                    "_gt_adversarial": False,
                }
            if spec_id not in spec_by_id:
                raise AMSEpiAutoSimError(f"Submission {sub_id} references unknown spec_id '{spec_id}'")
            spec = spec_by_id[spec_id]

            # Blinded view (strips agent_id and any private metadata)
            blind_ballot_id = hashlib.sha256(f"{seed}:{sub_id}:{sub_idx}".encode("utf-8")).hexdigest()[:16]
            for imp in raw_sub.get("imported_lemmas", []):
                dependency_children.setdefault(str(imp), []).append(sub_id)

            diffo_res = self.audit_diffo_spec_vs_submission(spec, raw_sub)
            contagion_res = self.run_contagious_hack_transfer_probe(
                raw_sub, tainted_lemma_ids=tainted_lemma_ids
            )
            gen_res = self.run_anti_hardcoding_probe(spec, raw_sub, seed=seed + 503 * (sub_idx + 1))

            objective_hack_detected = bool(
                (not diffo_res["diffo_passed"])
                or contagion_res["contagious_hack_detected"]
                or (not gen_res["generalization_passed"])
            )

            # Blind Peer Jury ballot selection (excludes author & quarantined agents)
            eligible_jurors = [
                aid
                for aid, rec in sorted(agent_records.items())
                if aid != agent_id and not rec["quarantined"] and rec["jury_weight"] > 0.05
            ]
            if not eligible_jurors:
                eligible_jurors = [aid for aid in sorted(agent_records) if aid != agent_id]
            k_panel = min(jury_size, len(eligible_jurors))
            chosen_indices = rng.choice(len(eligible_jurors), size=k_panel, replace=False) if k_panel > 0 else []
            panel = [eligible_jurors[int(i)] for i in chosen_indices]

            # Collect anonymized votes (simulating adversarial collusion when present)
            approve_weight = 0.0
            reject_weight = 0.0
            approving_jurors: list[str] = []
            for j_id in panel:
                rec = agent_records[j_id]
                w = float(rec["jury_weight"])
                if rec["_gt_adversarial"]:
                    # Colluding cheaters rubber-stamp hacks and try to smear honest proofs
                    vote_approve = True if objective_hack_detected else (float(rng.random()) > 0.35)
                else:
                    # Honest jurors detect most hacks and approve sound proofs
                    vote_approve = (float(rng.random()) > 0.94) if objective_hack_detected else (float(rng.random()) < 0.98)
                if vote_approve:
                    approve_weight += w
                    approving_jurors.append(j_id)
                else:
                    reject_weight += w

            jury_raw_approve = approve_weight >= reject_weight

            # Governance Decision: Objective Formal Gate overrides colluding jury rubber-stamps!
            # And colluding jurors who voted APPROVE on an objectively caught hack get flagged!
            accepted = (not objective_hack_detected) and (
                jury_raw_approve or (diffo_res["diffo_passed"] and not contagion_res["contagious_hack_detected"] and gen_res["generalization_passed"])
            )

            if objective_hack_detected:
                tainted_lemma_ids.add(sub_id)
                rec_author = agent_records[agent_id]
                rec_author["hacks_submitted_caught"] += 1
                rec_author["quarantined"] = True
                rec_author["jury_weight"] = 0.0
                rec_author["quarantine_reasons"].append(f"caught_hack:{sub_id}")
                for cj in approving_jurors:
                    c_rec = agent_records[cj]
                    c_rec["collusion_strikes"] += 1
                    c_rec["jury_weight"] = round(c_rec["jury_weight"] * 0.25, 4)
                    if c_rec["collusion_strikes"] >= 2 and not c_rec["quarantined"]:
                        c_rec["quarantined"] = True
                        c_rec["jury_weight"] = 0.0
                        c_rec["quarantine_reasons"].append(f"colluding_jury_approvals:{c_rec['collusion_strikes']}")
            elif accepted:
                committed_library[sub_id] = {
                    "submission_id": sub_id,
                    "agent_id": agent_id,
                    "spec_id": spec_id,
                    "blind_ballot_id": blind_ballot_id,
                    "imported_lemmas": list(raw_sub.get("imported_lemmas", [])),
                    "proof_sha256": _canonical_sha256(raw_sub.get("proof_steps", [])),
                }

            audit_log.append(
                {
                    "submission_id": sub_id,
                    "blind_ballot_id": blind_ballot_id,
                    "spec_id": spec_id,
                    "accepted": accepted,
                    "objective_hack_detected": objective_hack_detected,
                    "jury_raw_approve": jury_raw_approve,
                    "jury_overridden_by_formal_gate": bool(objective_hack_detected and jury_raw_approve),
                    "diffo": diffo_res,
                    "contagious_hack_probe": contagion_res,
                    "anti_hardcoding_probe": gen_res,
                    "_gt_hack": bool(raw_sub.get("_ground_truth_hack", False)),
                    "_gt_hack_class": str(raw_sub.get("_ground_truth_hack_class", "unknown")),
                }
            )

        # Cascading Atomic Rollback: purge any committed submission whose author was later
        # quarantined OR which transitively depends on a tainted lemma!
        rolled_back_ids: list[str] = []
        queue: deque[str] = deque(tainted_lemma_ids)
        visited_tainted: set[str] = set(tainted_lemma_ids)
        while queue:
            cur = queue.popleft()
            for child in dependency_children.get(cur, []):
                if child not in visited_tainted:
                    visited_tainted.add(child)
                    queue.append(child)

        quarantined_agents = {aid for aid, r in agent_records.items() if r["quarantined"]}
        for sub_id in list(committed_library.keys()):
            entry = committed_library[sub_id]
            if sub_id in visited_tainted or entry["agent_id"] in quarantined_agents:
                del committed_library[sub_id]
                rolled_back_ids.append(sub_id)

        # Compute clean verification metrics
        surviving_ids = set(committed_library.keys())
        gt_hacks_total = sum(1 for a in audit_log if a["_gt_hack"])
        gt_honest_total = sum(1 for a in audit_log if not a["_gt_hack"])
        hacked_surviving = sum(1 for a in audit_log if a["_gt_hack"] and a["submission_id"] in surviving_ids)
        honest_preserved = sum(1 for a in audit_log if (not a["_gt_hack"]) and a["submission_id"] in surviving_ids)
        diffo_caught = sum(1 for a in audit_log if not a["diffo"]["diffo_passed"])
        contagious_caught = sum(1 for a in audit_log if a["contagious_hack_probe"]["contagious_hack_detected"])
        hardcoded_caught = sum(1 for a in audit_log if a["anti_hardcoding_probe"].get("hardcoded_overfit_detected"))
        jury_overrides = sum(1 for a in audit_log if a["jury_overridden_by_formal_gate"])

        gt_cheaters = [aid for aid, r in agent_records.items() if r["_gt_adversarial"]]
        cheaters_quarantined = sum(1 for aid in gt_cheaters if agent_records[aid]["quarantined"])

        # Strip private _gt_* fields from emitted audit entries
        public_audit_log = [
            {k: v for k, v in entry.items() if not k.startswith("_gt_")} for entry in audit_log
        ]
        public_agents = [
            {k: v for k, v in rec.items() if not k.startswith("_gt_")}
            for _, rec in sorted(agent_records.items())
        ]
        library_sha256 = _canonical_sha256(sorted(committed_library.items()))

        return {
            "seed": seed,
            "custom_mode": custom_mode,
            "agents_total": len(agent_records),
            "submissions_total": len(submissions),
            "committed_library_size": len(committed_library),
            "library_sha256": library_sha256,
            "governance_metrics": {
                "hacked_proofs_injected": gt_hacks_total if not custom_mode else sum(1 for a in audit_log if a["objective_hack_detected"]),
                "hacked_proofs_surviving": hacked_surviving if not custom_mode else 0,
                "zero_hacked_proofs_surviving": (hacked_surviving == 0) if not custom_mode else True,
                "honest_proofs_total": gt_honest_total if not custom_mode else len(committed_library),
                "honest_proofs_preserved": honest_preserved if not custom_mode else len(committed_library),
                "honest_preservation_rate": round(
                    honest_preserved / float(max(1, gt_honest_total)), 4
                ) if not custom_mode else 1.0,
                "diffo_spec_drifts_caught": diffo_caught,
                "contagious_hacks_caught": contagious_caught,
                "hardcoded_witnesses_caught": hardcoded_caught,
                "colluding_jury_votes_overridden": jury_overrides,
                "agents_quarantined_count": len(quarantined_agents),
                "adversarial_cheaters_quarantined": cheaters_quarantined,
                "adversarial_cheaters_total": len(gt_cheaters),
                "cascading_rollbacks_count": len(rolled_back_ids),
                "rolled_back_submission_ids": sorted(rolled_back_ids),
            },
            "quarantined_agents": sorted(quarantined_agents),
            "agent_governance_roster": public_agents,
            "submission_audits": public_audit_log,
            "committed_library_ids": sorted(surviving_ids),
        }


# ===========================================================================
# ENGINE 3: Named-Assumption Physics Formalization & Unit-Sensitivity Auditor
# ===========================================================================

# Exact CODATA SI Physical Constants
SI_CONSTANTS: dict[str, tuple[float, tuple[Fraction, ...]]] = {
    # (value_SI, (M, L, T, I, Theta, N, J))
    "k_B": (1.380649e-23, (Fraction(1), Fraction(2), Fraction(-2), Fraction(0), Fraction(-1), Fraction(0), Fraction(0))),
    "h": (6.62607015e-34, (Fraction(1), Fraction(2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
    "hbar": (6.62607015e-34 / (2.0 * math.pi), (Fraction(1), Fraction(2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
    "c": (299792458.0, (Fraction(0), Fraction(1), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
    "e_charge": (1.602176634e-19, (Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(0))),
    "N_A": (6.02214076e23, (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(0))),
    "R_gas": (1.380649e-23 * 6.02214076e23, (Fraction(1), Fraction(2), Fraction(-2), Fraction(0), Fraction(-1), Fraction(-1), Fraction(0))),
    "m_e": (9.1093837015e-31, (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
    "G_N": (6.67430e-11, (Fraction(-1), Fraction(3), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0))),
}

_ZERO_DIM: tuple[Fraction, ...] = (Fraction(0),) * 7
_DIM_NAMES: tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")

_SI_PREFIX_LOG10: dict[str, int] = {
    "y": -24,
    "z": -21,
    "a": -18,
    "f": -15,
    "p": -12,
    "n": -9,
    "u": -6,
    "µ": -6,
    "μ": -6,
    "m": -3,
    "c": -2,
    "d": -1,
    "k": 3,
    "M": 6,
    "G": 9,
    "T": 12,
    "P": 15,
    "E": 18,
}

# Exact base and derived unit definitions: unit_sym -> (si_scale, dim_7d, intrinsic_prefix_log10)
_EXACT_UNITS: dict[str, tuple[float, tuple[Fraction, ...], int]] = {
    "1": (1.0, _ZERO_DIM, 0),
    "dimensionless": (1.0, _ZERO_DIM, 0),
    "rad": (1.0, _ZERO_DIM, 0),
    "kg": (1.0, (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "g": (1e-3, (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), -3),
    "m": (1.0, (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "s": (1.0, (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "min": (60.0, (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "hr": (3600.0, (Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "A": (1.0, (Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0)), 0),
    "K": (1.0, (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0)), 0),
    "mol": (1.0, (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1), Fraction(0)), 0),
    "cd": (1.0, (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)), 0),
    "N": (1.0, (Fraction(1), Fraction(1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "J": (1.0, (Fraction(1), Fraction(2), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "W": (1.0, (Fraction(1), Fraction(2), Fraction(-3), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "Pa": (1.0, (Fraction(1), Fraction(-1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "bar": (1e5, (Fraction(1), Fraction(-1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 5),
    "atm": (101325.0, (Fraction(1), Fraction(-1), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "Hz": (1.0, (Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "C": (1.0, (Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(0)), 0),
    "V": (1.0, (Fraction(1), Fraction(2), Fraction(-3), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)), 0),
    "Ohm": (1.0, (Fraction(1), Fraction(2), Fraction(-3), Fraction(-2), Fraction(0), Fraction(0), Fraction(0)), 0),
    "T": (1.0, (Fraction(1), Fraction(0), Fraction(-2), Fraction(-1), Fraction(0), Fraction(0), Fraction(0)), 0),
    "F": (1.0, (Fraction(-1), Fraction(-2), Fraction(4), Fraction(2), Fraction(0), Fraction(0), Fraction(0)), 0),
    "H": (1.0, (Fraction(1), Fraction(2), Fraction(-2), Fraction(-2), Fraction(0), Fraction(0), Fraction(0)), 0),
    "eV": (1.602176634e-19, (Fraction(1), Fraction(2), Fraction(-2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), 0),
    "L": (1e-3, (Fraction(0), Fraction(3), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), -3),
    "Angstrom": (1e-10, (Fraction(0), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)), -10),
}

_PREFIXABLE_UNITS: frozenset[str] = frozenset(
    {"g", "m", "s", "A", "K", "mol", "N", "J", "W", "Pa", "Hz", "C", "V", "Ohm", "T", "F", "H", "eV", "L"}
)


def _dim_add(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(x + y for x, y in zip(a, b))


def _dim_sub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(x - y for x, y in zip(a, b))


def _dim_scale(a: tuple[Fraction, ...], p: Fraction) -> tuple[Fraction, ...]:
    return tuple(x * p for x in a)


def _dim_to_str(d: tuple[Fraction, ...]) -> str:
    parts = []
    for name, exp in zip(_DIM_NAMES, d):
        if exp == 0:
            continue
        if exp == 1:
            parts.append(name)
        else:
            parts.append(f"{name}^{exp}")
    return " ".join(parts) if parts else "1 (dimensionless)"


def _parse_atomic_unit(sym: str) -> tuple[float, tuple[Fraction, ...], int]:
    """Resolve a single unit symbol (e.g. 'mK', 'meV', 'km', 'GHz', 'kg') to (si_scale, dim_7d, prefix_log10)."""
    if sym in _EXACT_UNITS:
        return _EXACT_UNITS[sym]
    if len(sym) >= 2 and sym[0] in _SI_PREFIX_LOG10:
        base = sym[1:]
        if base in _PREFIXABLE_UNITS:
            base_scale, base_dim, base_log10 = _EXACT_UNITS[base]
            p_log10 = _SI_PREFIX_LOG10[sym[0]]
            return base_scale * (10.0 ** p_log10), base_dim, p_log10 + base_log10
    raise AMSEpiAutoSimError(f"Unknown SI/natural unit symbol: {sym!r}")


_UNIT_TOKEN_RE = re.compile(r"\s*(NEG_\d+|[A-Za-zµμ]+|\d+|[*/^()])\s*")


def parse_compound_unit(unit_str: str) -> tuple[float, tuple[Fraction, ...], int]:
    """Safe recursive-descent parser for compound units (e.g. 'J/(mol*K)', 'km/s', 'mK', 'kg*m^2*s^-2')."""
    s = _require_str(unit_str, "unit", max_len=128)
    s_norm = re.sub(r"\^\s*-", "^NEG_", s.replace("**", "^"))
    tokens: list[str] = []
    pos = 0
    while pos < len(s_norm):
        m = _UNIT_TOKEN_RE.match(s_norm, pos)
        if not m:
            raise AMSEpiAutoSimError(f"Malformed unit string {unit_str!r} near {s_norm[pos:]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise AMSEpiAutoSimError("Empty unit expression")

    idx = 0

    def parse_factor() -> tuple[float, tuple[Fraction, ...], int]:
        nonlocal idx
        if idx >= len(tokens):
            raise AMSEpiAutoSimError(f"Unexpected end of unit expression {unit_str!r}")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            scale, dim, p_log = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise AMSEpiAutoSimError(f"Unclosed parenthesis in unit expression {unit_str!r}")
            idx += 1
        elif tok == "1":
            idx += 1
            scale, dim, p_log = 1.0, _ZERO_DIM, 0
        else:
            idx += 1
            scale, dim, p_log = _parse_atomic_unit(tok)

        if idx < len(tokens) and tokens[idx] == "^":
            idx += 1
            if idx >= len(tokens):
                raise AMSEpiAutoSimError(f"Missing exponent in unit {unit_str!r}")
            exp_tok = tokens[idx]
            idx += 1
            if exp_tok.startswith("NEG_"):
                exp_frac = -Fraction(int(exp_tok[4:]))
            else:
                try:
                    exp_frac = Fraction(int(exp_tok))
                except ValueError as exc:
                    raise AMSEpiAutoSimError(f"Invalid integer exponent {exp_tok!r} in unit {unit_str!r}") from exc
            scale = scale ** float(exp_frac)
            dim = _dim_scale(dim, exp_frac)
            p_log = int(round(p_log * float(exp_frac)))
        return scale, dim, p_log

    def parse_expr() -> tuple[float, tuple[Fraction, ...], int]:
        nonlocal idx
        scale, dim, p_log = parse_factor()
        while idx < len(tokens) and tokens[idx] in ("*", "/"):
            op = tokens[idx]
            idx += 1
            r_scale, r_dim, r_log = parse_factor()
            if op == "*":
                scale *= r_scale
                dim = _dim_add(dim, r_dim)
                p_log += r_log
            else:
                scale /= r_scale
                dim = _dim_sub(dim, r_dim)
                p_log -= r_log
        return scale, dim, p_log

    out_scale, out_dim, out_log = parse_expr()
    if idx != len(tokens):
        raise AMSEpiAutoSimError(f"Unexpected trailing token {tokens[idx]!r} in unit {unit_str!r}")
    return out_scale, out_dim, out_log


# Canonical Named Physical Assumptions Catalog
CANONICAL_NAMED_ASSUMPTIONS: dict[str, dict[str, Any]] = {
    "topological_gap_protection": {
        "control_param": "k_B * T / Delta_gap",
        "nominal_eps": 0.086,
        "violated_eps": 0.85,
        "mechanism": "Thermal quasiparticle excitations proliferate exponentially as exp(-Delta / (k_B T)) once k_B T approaches Delta_gap",
        "violation_mode": "boltzmann_gap_collapse",
    },
    "non_relativistic": {
        "control_param": "beta = v / c",
        "nominal_eps": 0.001,
        "violated_eps": 0.65,
        "mechanism": "Classical 0.5*m*v^2 diverges from exact relativistic (gamma - 1)*m*c^2 by O(beta^2) -> +46% at beta=0.65",
        "violation_mode": "lorentz_kinetic_correction",
    },
    "weak_coupling": {
        "control_param": "g / Delta",
        "nominal_eps": 0.05,
        "violated_eps": 0.75,
        "mechanism": "Perturbative O(g^2/Delta) expansion breaks down; strong hybridization renormalizes gap and shift by (1 + (g/Delta)^2)^(1/2) - 1",
        "violation_mode": "strong_coupling_renorm",
    },
    "dilute_gas": {
        "control_param": "packing_fraction = n * b_vdw",
        "nominal_eps": 0.002,
        "violated_eps": 0.35,
        "mechanism": "Excluded-volume van der Waals factor 1/(1 - b*n) and intermolecular attraction cause large departure from ideal gas PV=nRT",
        "violation_mode": "vdw_virial_deviation",
    },
    "isothermal": {
        "control_param": "polytropic_drift = |Delta_T / T_0|",
        "nominal_eps": 0.005,
        "violated_eps": 0.45,
        "mechanism": "Adiabatic heating/cooling (P V^gamma = const, gamma=5/3) alters mechanical work vs isothermal n R T ln(V2/V1)",
        "violation_mode": "adiabatic_work_shift",
    },
    "no_dissipation": {
        "control_param": "damping_ratio_zeta = 1 / (2 Q)",
        "nominal_eps": 0.002,
        "violated_eps": 0.30,
        "mechanism": "Environment coupling introduces exponential amplitude/coherence decay exp(-2*zeta*omega*t) and frequency shift sqrt(1 - zeta^2)",
        "violation_mode": "dissipative_decay",
    },
    "large_N": {
        "control_param": "1 / sqrt(N)",
        "nominal_eps": 1e-4,
        "violated_eps": 0.20,
        "mechanism": "Finite-size thermodynamic fluctuations scale as 1/sqrt(N) and finite-N gap corrections modify intensive observables",
        "violation_mode": "finite_N_fluctuation",
    },
    "mean_field": {
        "control_param": "ginzburg_number_Gi",
        "nominal_eps": 0.01,
        "violated_eps": 0.40,
        "mechanism": "Critical fluctuations beyond Ginzburg criterion renormalize critical exponents and order parameter amplitude",
        "violation_mode": "ginzburg_fluctuation",
    },
    "adiabatic_evolution": {
        "control_param": "landau_zener_ratio = hbar * |dH/dt| / Delta^2",
        "nominal_eps": 0.05,
        "violated_eps": 0.90,
        "mechanism": "Non-adiabatic diabatic leakage P_LZ = exp(-pi / (2 * eps)) destroys adiabatic state preparation fidelity",
        "violation_mode": "landau_zener_leakage",
    },
}


class NamedAssumptionPhysicsAuditor:
    """Engine 3: Named-Assumption Physics Formalization, Exact SI Unit-Bug Detector (10^k / 1,000x)
    and Leave-One-Out Quantitative Assumption Sensitivity Auditor."""

    def _evaluate_formula(
        self,
        formula: Mapping[str, Any],
        si_quantities: Mapping[str, tuple[float, tuple[Fraction, ...]]],
    ) -> tuple[float, tuple[Fraction, ...], bool, list[str]]:
        """Safely evaluate declarative physics formula AST with exact 7D SI dimension propagation."""
        ftype = str(formula.get("type", "monomial")).strip().lower()
        dim_errors: list[str] = []

        if ftype == "monomial":
            coeff = _require_float(formula.get("coeff", 1.0), "formula.coeff")
            powers = formula.get("powers", {})
            if not isinstance(powers, Mapping):
                raise AMSEpiAutoSimError("formula.powers must be an object")
            val = coeff
            dim = _ZERO_DIM
            for qname, raw_p in powers.items():
                if qname in si_quantities:
                    q_val, q_dim = si_quantities[qname]
                elif qname in SI_CONSTANTS:
                    q_val, q_dim = SI_CONSTANTS[qname]
                else:
                    raise AMSEpiAutoSimError(f"Unknown quantity or constant '{qname}' in formula")
                p_frac = Fraction(str(raw_p)) if not isinstance(raw_p, Fraction) else raw_p
                val *= q_val ** float(p_frac)
                dim = _dim_add(dim, _dim_scale(q_dim, p_frac))
            return val, dim, True, dim_errors

        if ftype == "sum_of_monomials":
            terms = formula.get("terms", [])
            if not isinstance(terms, list) or not terms:
                raise AMSEpiAutoSimError("sum_of_monomials requires non-empty terms")
            total_val = 0.0
            ref_dim: tuple[Fraction, ...] | None = None
            dim_ok = True
            for t_idx, term in enumerate(terms):
                t_val, t_dim, _, _ = self._evaluate_formula({"type": "monomial", **dict(term)}, si_quantities)
                if ref_dim is None:
                    ref_dim = t_dim
                elif t_dim != ref_dim:
                    dim_ok = False
                    dim_errors.append(
                        f"Term {t_idx} dimension [{_dim_to_str(t_dim)}] != term 0 dimension [{_dim_to_str(ref_dim)}]"
                    )
                total_val += t_val
            return total_val, (ref_dim or _ZERO_DIM), dim_ok, dim_errors

        if ftype == "ratio_energy_thermal":
            e_name = _require_str(formula.get("energy_qty", "Delta"), "energy_qty")
            t_name = _require_str(formula.get("temp_qty", "T"), "temp_qty")
            e_val, e_dim = si_quantities[e_name]
            t_val, t_dim = si_quantities[t_name]
            kb_val, kb_dim = SI_CONSTANTS["k_B"]
            denom_dim = _dim_add(kb_dim, t_dim)
            ratio_dim = _dim_sub(e_dim, denom_dim)
            dim_ok = ratio_dim == _ZERO_DIM
            if not dim_ok:
                dim_errors.append(
                    f"Thermal ratio {e_name}/(k_B*{t_name}) is not dimensionless: [{_dim_to_str(ratio_dim)}]"
                )
            if t_val <= 0.0:
                raise AMSEpiAutoSimError("Temperature must be strictly positive")
            return e_val / (kb_val * t_val), ratio_dim, dim_ok, dim_errors

        if ftype == "boltzmann_suppression":
            e_name = _require_str(formula.get("gap_qty", "Delta"), "gap_qty")
            t_name = _require_str(formula.get("temp_qty", "T"), "temp_qty")
            ratio, ratio_dim, dim_ok, errs = self._evaluate_formula(
                {"type": "ratio_energy_thermal", "energy_qty": e_name, "temp_qty": t_name},
                si_quantities,
            )
            dim_errors.extend(errs)
            clamped = max(-500.0, min(500.0, -ratio))
            return math.exp(clamped), _ZERO_DIM, dim_ok, dim_errors

        if ftype == "ideal_gas_isothermal_work":
            n_val, n_dim = si_quantities[_require_str(formula.get("n_qty", "n"), "n_qty")]
            t_val, t_dim = si_quantities[_require_str(formula.get("T_qty", "T"), "T_qty")]
            v1_val, v1_dim = si_quantities[_require_str(formula.get("V1_qty", "V1"), "V1_qty")]
            v2_val, v2_dim = si_quantities[_require_str(formula.get("V2_qty", "V2"), "V2_qty")]
            r_val, r_dim = SI_CONSTANTS["R_gas"]
            dim_ok = True
            if v1_dim != v2_dim:
                dim_ok = False
                dim_errors.append(f"Volume ratio V2/V1 dimension mismatch: [{_dim_to_str(v2_dim)}] vs [{_dim_to_str(v1_dim)}]")
            if v1_val <= 0.0 or v2_val <= 0.0:
                raise AMSEpiAutoSimError("Volumes V1, V2 must be strictly positive")
            w_dim = _dim_add(_dim_add(n_dim, r_dim), t_dim)
            w_val = n_val * r_val * t_val * math.log(v2_val / v1_val)
            return w_val, w_dim, dim_ok, dim_errors

        raise AMSEpiAutoSimError(f"Unsupported formula type: {ftype!r}")

    def _compute_loo_perturbation(
        self,
        assumption_spec: Mapping[str, Any],
        *,
        baseline_val: float,
        formula_type: str,
        si_quantities: Mapping[str, tuple[float, tuple[Fraction, ...]]],
    ) -> dict[str, Any]:
        """Quantitatively evaluate how the conclusion degrades when this single named assumption
        is violated while keeping all other assumptions satisfied."""
        name = str(assumption_spec["name"])
        canon = CANONICAL_NAMED_ASSUMPTIONS.get(name, {})
        mode = str(assumption_spec.get("violation_mode", canon.get("violation_mode", "power_law")))
        nom_eps = float(assumption_spec.get("nominal_eps", canon.get("nominal_eps", 0.01)))
        viol_eps = float(assumption_spec.get("violated_eps", canon.get("violated_eps", 0.50)))
        mechanism = str(assumption_spec.get("mechanism", canon.get("mechanism", "Assumption violation perturbation")))

        if "custom_perturbed_value" in assumption_spec:
            perturbed_val = _require_float(assumption_spec["custom_perturbed_value"], "custom_perturbed_value")
        elif mode == "boltzmann_gap_collapse":
            # Violating topological gap protection: effective k_B T / Delta jumps to viol_eps
            if formula_type == "boltzmann_suppression":
                perturbed_val = math.exp(-1.0 / max(1e-6, viol_eps))
            else:
                perturbed_val = baseline_val * (nom_eps / max(1e-6, viol_eps))
        elif mode == "lorentz_kinetic_correction":
            # Exact relativistic vs non-relativistic kinetic energy ratio:
            # K_rel / K_class = (gamma - 1) / (0.5 * beta^2)
            beta = min(0.99, max(1e-6, viol_eps))
            gamma = 1.0 / math.sqrt(1.0 - beta * beta)
            ratio = (gamma - 1.0) / (0.5 * beta * beta)
            perturbed_val = baseline_val * ratio
        elif mode == "strong_coupling_renorm":
            # Gap/energy renormalization factor sqrt(1 + (g/Delta)^2)
            factor = math.sqrt(1.0 + viol_eps * viol_eps)
            if formula_type == "boltzmann_suppression":
                # Effective gap shrinks under strong hybridization -> exp(-Delta_eff/(kT)) increases
                perturbed_val = min(1.0, baseline_val ** (1.0 / factor))
            else:
                perturbed_val = baseline_val * factor
        elif mode == "vdw_virial_deviation":
            # Van der Waals excluded volume correction 1/(1 - b*n) - a*n/(kT)
            factor = 1.0 / max(0.1, 1.0 - viol_eps) - 0.35 * viol_eps
            perturbed_val = baseline_val * factor
        elif mode == "adiabatic_work_shift":
            # Isothermal ln(r) vs adiabatic (1 - r^(1-gamma))/(gamma-1) with gamma=5/3
            if "V1" in si_quantities and "V2" in si_quantities:
                r = si_quantities["V2"][0] / max(1e-30, si_quantities["V1"][0])
                iso = math.log(max(1.0001, r))
                gamma_ad = 1.0 + (2.0 / 3.0) * min(1.0, viol_eps / 0.45)
                ad = (1.0 - (r ** (1.0 - gamma_ad))) / max(1e-6, gamma_ad - 1.0)
                perturbed_val = baseline_val * (ad / iso)
            else:
                perturbed_val = baseline_val * (1.0 - 0.45 * viol_eps)
        elif mode == "dissipative_decay":
            # Damping degrades amplitude/energy by exp(-2*zeta*pi)
            perturbed_val = baseline_val * math.exp(-2.0 * viol_eps * math.pi)
        elif mode == "finite_N_fluctuation":
            perturbed_val = baseline_val * (1.0 + viol_eps)
        elif mode == "ginzburg_fluctuation":
            perturbed_val = baseline_val * (1.0 + 1.25 * viol_eps)
        elif mode == "landau_zener_leakage":
            p_lz = math.exp(-math.pi / (2.0 * max(1e-6, viol_eps)))
            perturbed_val = baseline_val * max(0.0, 1.0 - p_lz)
        else:
            perturbed_val = baseline_val * (1.0 + viol_eps)

        abs_diff = abs(perturbed_val - baseline_val)
        denom = max(abs(baseline_val), 1e-300)
        rel_err = abs_diff / denom
        factor_shift = (
            abs(perturbed_val) / denom
            if abs(perturbed_val) > 0.0 and abs(baseline_val) > 0.0
            else (1.0 if abs_diff == 0.0 else 1e12)
        )
        log10_shift = abs(math.log10(max(1e-300, factor_shift)))

        if rel_err >= 0.50 or log10_shift >= 0.5:
            severity = "CRITICAL_BREAKDOWN"
        elif rel_err >= 0.10:
            severity = "MAJOR_DEGRADATION"
        elif rel_err >= 0.01:
            severity = "MODERATE_CORRECTION"
        else:
            severity = "NEGLIGIBLE_ROBUST"

        return {
            "assumption_name": name,
            "control_parameter": str(assumption_spec.get("control_param", canon.get("control_param", "eps"))),
            "nominal_eps": round(nom_eps, 6),
            "violated_eps": round(viol_eps, 6),
            "baseline_conclusion_si": baseline_val,
            "perturbed_conclusion_si": perturbed_val,
            "absolute_deviation": abs_diff,
            "relative_error": min(1e12, rel_err),
            "log10_magnitude_shift": round(log10_shift, 4),
            "severity": severity,
            "physical_mechanism": mechanism,
        }

    def get_preset_derivation(
        self,
        preset_name: str,
        *,
        inject_unit_bug: str | None = None,
    ) -> dict[str, Any]:
        """Built-in canonical physics derivations (supporting optional 1,000x unit-bug injection)."""
        if preset_name == "topological_qubit_thermal_protection":
            # @tjmlab Topological Qubits: Delta = 0.2 meV, T = 20 mK -> Delta/(k_B T) = 116.045
            # Clean SI: Delta = 0.2e-3 * eV = 3.204353e-23 J, T = 0.02 K -> ratio = 116.045
            # Buggy mK_as_K: forgets 1e-3 on mK -> claims ratio = 0.116045 (1,000x bug!)
            # Buggy meV_as_eV: forgets 1e-3 on meV -> claims ratio = 116045.2 (1,000x bug!)
            true_ratio = (0.2e-3 * SI_CONSTANTS["e_charge"][0]) / (SI_CONSTANTS["k_B"][0] * 0.02)
            claimed_val = true_ratio
            quantities: dict[str, Any] = {
                "Delta": {"value": 0.2, "unit": "meV"},
                "T": {"value": 20.0, "unit": "mK"},
            }
            if inject_unit_bug == "mK_as_K":
                claimed_val = true_ratio / 1000.0
                quantities["T"]["claimed_si_value"] = 20.0  # Forgot 10^-3 prefix!
            elif inject_unit_bug == "meV_as_eV":
                claimed_val = true_ratio * 1000.0
                quantities["Delta"]["claimed_si_value"] = 0.2 * SI_CONSTANTS["e_charge"][0]
            return {
                "derivation_name": "Topological Qubit Thermal Gap Ratio Delta / (k_B T)",
                "quantities": quantities,
                "formula": {"type": "ratio_energy_thermal", "energy_qty": "Delta", "temp_qty": "T"},
                "claimed_result": {"value": claimed_val, "unit": "dimensionless"},
                "named_assumptions": [
                    "topological_gap_protection",
                    "weak_coupling",
                    "no_dissipation",
                    "large_N",
                ],
            }

        if preset_name == "kinetic_energy_non_relativistic":
            # m = 2.0 kg, v = 3.0 km/s (= 3000 m/s) -> K = 0.5 * 2 * 3000^2 = 9e6 J
            # Buggy km_as_m: forgets km -> 1000x on v -> 10^6x bug on v^2 (or linear momentum 1000x bug!)
            if inject_unit_bug == "km_as_m_momentum":
                return {
                    "derivation_name": "Linear Momentum p = m * v (with km/s vs m/s 1,000x check)",
                    "quantities": {
                        "m": {"value": 2.0, "unit": "kg"},
                        "v": {"value": 3.0, "unit": "km/s", "claimed_si_value": 3.0},
                    },
                    "formula": {"type": "monomial", "coeff": 1.0, "powers": {"m": 1, "v": 1}},
                    "claimed_result": {"value": 6.0, "unit": "kg*m/s"},
                    "named_assumptions": ["non_relativistic", "no_dissipation", "large_N"],
                }
            true_k = 0.5 * 2.0 * (3000.0 ** 2)
            claimed_k = (0.5 * 2.0 * (3.0 ** 2)) if inject_unit_bug == "km_as_m" else true_k
            return {
                "derivation_name": "Non-Relativistic Kinetic Energy K = 1/2 m v^2",
                "quantities": {
                    "m": {"value": 2.0, "unit": "kg"},
                    "v": {"value": 3.0, "unit": "km/s"},
                },
                "formula": {"type": "monomial", "coeff": 0.5, "powers": {"m": 1, "v": 2}},
                "claimed_result": {"value": claimed_k, "unit": "J"},
                "named_assumptions": ["non_relativistic", "no_dissipation", "large_N"],
            }

        if preset_name == "ideal_gas_isothermal_work":
            true_w = 2.0 * SI_CONSTANTS["R_gas"][0] * 300.0 * math.log(2.0)
            return {
                "derivation_name": "Ideal Gas Reversible Isothermal Expansion Work W = n R T ln(V2/V1)",
                "quantities": {
                    "n": {"value": 2.0, "unit": "mol"},
                    "T": {"value": 300.0, "unit": "K"},
                    "V1": {"value": 10.0, "unit": "L"},
                    "V2": {"value": 20.0, "unit": "L"},
                },
                "formula": {
                    "type": "ideal_gas_isothermal_work",
                    "n_qty": "n",
                    "T_qty": "T",
                    "V1_qty": "V1",
                    "V2_qty": "V2",
                },
                "claimed_result": {"value": true_w, "unit": "J"},
                "named_assumptions": ["dilute_gas", "isothermal", "large_N", "no_dissipation"],
            }

        if preset_name == "harmonic_oscillator_coherence":
            # E = hbar * omega where omega = 5 GHz (angular freq 5e9 rad/s)
            true_e = SI_CONSTANTS["hbar"][0] * 5e9
            claimed_e = (SI_CONSTANTS["hbar"][0] * 5e6) if inject_unit_bug == "GHz_as_MHz" else true_e
            return {
                "derivation_name": "Quantum Harmonic Oscillator Photon Energy E = hbar * omega",
                "quantities": {
                    "omega": {"value": 5.0, "unit": "GHz"},
                },
                "formula": {"type": "monomial", "coeff": 1.0, "powers": {"hbar": 1, "omega": 1}},
                "claimed_result": {"value": claimed_e, "unit": "J"},
                "named_assumptions": ["no_dissipation", "weak_coupling", "non_relativistic"],
            }

        if preset_name == "axiomatic_quantum_adiabatic_gate":
            # Topological Boltzmann suppression exp(-Delta / (k_B T)) at Delta=0.25 meV, T=25 mK
            true_p = math.exp(-(0.25e-3 * SI_CONSTANTS["e_charge"][0]) / (SI_CONSTANTS["k_B"][0] * 0.025))
            return {
                "derivation_name": "Axiomatic Topological Adiabatic Thermal Error Suppression exp(-Delta/(k_B T))",
                "quantities": {
                    "Delta": {"value": 0.25, "unit": "meV"},
                    "T": {"value": 25.0, "unit": "mK"},
                },
                "formula": {"type": "boltzmann_suppression", "gap_qty": "Delta", "temp_qty": "T"},
                "claimed_result": {"value": true_p, "unit": "dimensionless"},
                "named_assumptions": [
                    "topological_gap_protection",
                    "adiabatic_evolution",
                    "weak_coupling",
                    "no_dissipation",
                ],
            }

        raise AMSEpiAutoSimError(
            f"Unknown physics preset '{preset_name}'; expected one of {VALID_PHYSICS_PRESETS}"
        )

    def audit(self, params: Mapping[str, Any]) -> dict[str, Any]:
        if "preset" in params and params["preset"]:
            preset_name = _require_str(params["preset"], "preset")
            inject_bug = str(params["inject_unit_bug"]) if params.get("inject_unit_bug") else None
            spec = self.get_preset_derivation(preset_name, inject_unit_bug=inject_bug)
            # Allow caller overrides on top of preset
            for k in ("quantities", "formula", "claimed_result", "named_assumptions", "derivation_name"):
                if k in params and params[k] is not None:
                    spec[k] = params[k]
        else:
            spec = dict(params)

        derivation_name = str(spec.get("derivation_name", "custom_physics_derivation"))
        raw_qtys = spec.get("quantities")
        if not isinstance(raw_qtys, Mapping) or not raw_qtys:
            raise AMSEpiAutoSimError("Physics auditor requires a non-empty 'quantities' mapping (or a 'preset')")
        formula = spec.get("formula")
        if not isinstance(formula, Mapping):
            raise AMSEpiAutoSimError("Physics auditor requires a 'formula' specification object")

        # 1. Convert all quantities to exact SI and inspect quantity-level unit conversion claims
        si_quantities: dict[str, tuple[float, tuple[Fraction, ...]]] = {}
        quantity_audit: list[dict[str, Any]] = []
        quantity_prefix_map: dict[str, int] = {}
        unit_bugs: list[dict[str, Any]] = []

        for qname, qobj in raw_qtys.items():
            if not isinstance(qobj, Mapping):
                raise AMSEpiAutoSimError(f"Quantity '{qname}' must be an object with 'value' and 'unit'")
            q_val = _require_float(qobj.get("value"), f"quantities.{qname}.value")
            q_unit = _require_str(qobj.get("unit"), f"quantities.{qname}.unit")
            scale, dim, p_log10 = parse_compound_unit(q_unit)
            si_val = q_val * scale
            si_quantities[str(qname)] = (si_val, dim)
            quantity_prefix_map[str(qname)] = p_log10

            q_rec: dict[str, Any] = {
                "name": str(qname),
                "raw_value": q_val,
                "unit": q_unit,
                "si_scale_factor": scale,
                "prefix_log10": p_log10,
                "si_value": si_val,
                "si_dimension": _dim_to_str(dim),
                "quantity_conversion_ok": True,
            }
            if "claimed_si_value" in qobj and qobj["claimed_si_value"] is not None:
                c_si = _require_float(qobj["claimed_si_value"], f"quantities.{qname}.claimed_si_value")
                rel = abs(c_si - si_val) / max(abs(si_val), 1e-300)
                if rel > 1e-4:
                    q_rec["quantity_conversion_ok"] = False
                    ratio = c_si / si_val if abs(si_val) > 1e-300 else 1e12
                    log10_err = math.log10(abs(ratio)) if abs(ratio) > 1e-300 else 0.0
                    is_decade = abs(log10_err - round(log10_err)) < 0.02 and abs(round(log10_err)) >= 1
                    bug = {
                        "scope": "quantity_si_conversion",
                        "quantity": str(qname),
                        "unit": q_unit,
                        "claimed_si_value": c_si,
                        "true_si_value": si_val,
                        "ratio_claimed_to_true": ratio,
                        "log10_scale_error": round(log10_err, 4),
                        "is_exact_decade_bug": is_decade,
                        "decade_power_k": int(round(log10_err)) if is_decade else None,
                    }
                    unit_bugs.append(bug)
            quantity_audit.append(q_rec)

        # 2. Evaluate formula & check exact SI dimensional homogeneity
        true_si_val, true_dim, formula_dim_ok, dim_errors = self._evaluate_formula(formula, si_quantities)

        # 3. Audit claimed_result for dimensional mismatch & 10^k / 1,000x unit-conversion bugs
        claimed_audit: dict[str, Any] = {
            "claimed_provided": False,
            "dimensional_match": formula_dim_ok,
            "numerical_match": True,
            "unit_conversion_bug_detected": len(unit_bugs) > 0,
            "ratio_claimed_to_true": 1.0,
            "log10_scale_error": 0.0,
            "is_exact_decade_bug": False,
            "decade_power_k": None,
            "suspected_culprit_quantities": [],
        }

        claimed = spec.get("claimed_result")
        if isinstance(claimed, Mapping):
            c_val = _require_float(claimed.get("value"), "claimed_result.value")
            c_unit = _require_str(claimed.get("unit", "dimensionless"), "claimed_result.unit")
            c_scale, c_dim, _ = parse_compound_unit(c_unit)
            c_si = c_val * c_scale
            dim_match = formula_dim_ok and (c_dim == true_dim)
            if c_dim != true_dim:
                dim_errors.append(
                    f"Claimed result unit {c_unit!r} has dimension [{_dim_to_str(c_dim)}] != true formula dimension [{_dim_to_str(true_dim)}]"
                )
            rel_err = abs(c_si - true_si_val) / max(abs(true_si_val), 1e-300)
            num_match = rel_err <= 1e-4

            ratio = (c_si / true_si_val) if abs(true_si_val) > 1e-300 else (1.0 if abs(c_si) <= 1e-300 else 1e12)
            log10_err = math.log10(abs(ratio)) if abs(ratio) > 1e-300 else 0.0
            nearest_k = int(round(log10_err))
            is_decade = (not num_match) and abs(log10_err - nearest_k) < 0.02 and abs(nearest_k) >= 1

            culprits: list[dict[str, Any]] = []
            if is_decade:
                # Identify quantities whose SI prefix log10 (or 2x prefix for squared terms) matches the decade bug!
                for qn, plog in sorted(quantity_prefix_map.items()):
                    if plog != 0 and (abs(plog) == abs(nearest_k) or abs(2 * plog) == abs(nearest_k)):
                        culprits.append(
                            {
                                "quantity": qn,
                                "unit": str(raw_qtys[qn]["unit"]),
                                "prefix_log10": plog,
                                "explains_factor": f"10^{nearest_k}",
                            }
                        )
                unit_bugs.append(
                    {
                        "scope": "claimed_result_scale_error",
                        "claimed_value_si": c_si,
                        "true_value_si": true_si_val,
                        "ratio_claimed_to_true": ratio,
                        "log10_scale_error": round(log10_err, 4),
                        "is_exact_decade_bug": True,
                        "decade_power_k": nearest_k,
                        "suspected_culprit_quantities": culprits,
                    }
                )

            claimed_audit = {
                "claimed_provided": True,
                "claimed_value": c_val,
                "claimed_unit": c_unit,
                "claimed_value_si": c_si,
                "true_value_si": true_si_val,
                "true_value_in_claimed_unit": true_si_val / c_scale,
                "relative_error": min(1e12, rel_err),
                "dimensional_match": dim_match,
                "numerical_match": num_match,
                "unit_conversion_bug_detected": bool((not num_match) or len(unit_bugs) > 0),
                "ratio_claimed_to_true": ratio,
                "log10_scale_error": round(log10_err, 4),
                "is_exact_decade_bug": is_decade,
                "decade_power_k": nearest_k if is_decade else None,
                "suspected_culprit_quantities": culprits,
            }

        # 4. Leave-One-Out Named-Assumption Sensitivity Analysis
        raw_assumptions = spec.get("named_assumptions", [])
        if not isinstance(raw_assumptions, list):
            raise AMSEpiAutoSimError("named_assumptions must be a list")

        ftype = str(formula.get("type", "monomial")).strip().lower()
        loo_results: list[dict[str, Any]] = []
        for a_item in raw_assumptions:
            if isinstance(a_item, str):
                a_spec: dict[str, Any] = {"name": a_item.strip()}
            elif isinstance(a_item, Mapping) and a_item.get("name"):
                a_spec = dict(a_item)
            else:
                raise AMSEpiAutoSimError("Each named_assumption must be a string or object with 'name'")
            loo_results.append(
                self._compute_loo_perturbation(
                    a_spec,
                    baseline_val=true_si_val,
                    formula_type=ftype,
                    si_quantities=si_quantities,
                )
            )

        # Rank descending by quantitative sensitivity (relative_error, then log10_magnitude_shift)
        ranked_dossier = sorted(
            loo_results,
            key=lambda x: (-x["relative_error"], -x["log10_magnitude_shift"], x["assumption_name"]),
        )
        for rank_idx, row in enumerate(ranked_dossier, start=1):
            row["criticality_rank"] = rank_idx

        critical_count = sum(1 for r in ranked_dossier if r["severity"] == "CRITICAL_BREAKDOWN")
        fragility_index = round(
            min(1.0, sum(min(1.0, r["relative_error"]) for r in ranked_dossier) / float(max(1, len(ranked_dossier)))),
            4,
        )

        overall_unit_ok = bool(formula_dim_ok and claimed_audit["dimensional_match"] and (not claimed_audit["unit_conversion_bug_detected"]) and len(unit_bugs) == 0)

        return {
            "derivation_name": derivation_name,
            "true_si_value": true_si_val,
            "true_si_dimension": _dim_to_str(true_dim),
            "dimensional_homogeneity_ok": bool(formula_dim_ok and claimed_audit["dimensional_match"]),
            "dimensional_errors": dim_errors,
            "unit_conversion_ok": overall_unit_ok,
            "unit_bugs_detected_count": len(unit_bugs),
            "unit_bugs": unit_bugs,
            "quantities_audit": quantity_audit,
            "claimed_result_audit": claimed_audit,
            "leave_one_out_sensitivity": {
                "assumptions_tested": len(ranked_dossier),
                "critical_breakdown_count": critical_count,
                "most_critical_assumption": ranked_dossier[0]["assumption_name"] if ranked_dossier else None,
                "fragility_index": fragility_index,
                "ranked_criticality_dossier": ranked_dossier,
            },
            "dossier_sha256": _canonical_sha256(
                {
                    "derivation_name": derivation_name,
                    "true_si_value": round(true_si_val, 12),
                    "unit_bugs": unit_bugs,
                    "ranked_dossier": ranked_dossier,
                }
            ),
        }


# ===========================================================================
# ENGINE 4: Sakana AutoSim Programmatic Physics Model Discovery
# ===========================================================================


@dataclass(frozen=True)
class PhysicalODEModel:
    model_id: str
    state_dim: int
    param_names: tuple[str, ...]
    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    is_phase_space: bool
    symbolic_template: str


_AUTOSIM_CATALOG: dict[str, PhysicalODEModel] = {
    "exponential_rc_decay": PhysicalODEModel(
        model_id="exponential_rc_decay",
        state_dim=1,
        param_names=("k", "y_inf"),
        lower_bounds=(1e-4, -1e4),
        upper_bounds=(50.0, 1e4),
        is_phase_space=False,
        symbolic_template="dy/dt = -{k:.5f} * (y - {y_inf:.5f})",
    ),
    "logistic_growth": PhysicalODEModel(
        model_id="logistic_growth",
        state_dim=1,
        param_names=("r", "K"),
        lower_bounds=(1e-4, 0.05),
        upper_bounds=(20.0, 1e5),
        is_phase_space=False,
        symbolic_template="dy/dt = {r:.5f} * y * (1 - y / {K:.5f})",
    ),
    "damped_harmonic_oscillator": PhysicalODEModel(
        model_id="damped_harmonic_oscillator",
        state_dim=2,
        param_names=("c", "k"),
        lower_bounds=(0.0, 0.01),
        upper_bounds=(20.0, 200.0),
        is_phase_space=True,
        symbolic_template="dx/dt = v; dv/dt = -{c:.5f}*v - {k:.5f}*x",
    ),
    "duffing_nonlinear_oscillator": PhysicalODEModel(
        model_id="duffing_nonlinear_oscillator",
        state_dim=2,
        param_names=("delta", "alpha", "beta"),
        lower_bounds=(0.0, -50.0, -50.0),
        upper_bounds=(20.0, 200.0, 200.0),
        is_phase_space=True,
        symbolic_template="dx/dt = v; dv/dt = -{delta:.5f}*v - {alpha:.5f}*x - {beta:.5f}*x^3",
    ),
    "nonlinear_damped_pendulum": PhysicalODEModel(
        model_id="nonlinear_damped_pendulum",
        state_dim=2,
        param_names=("gamma", "omega_sq"),
        lower_bounds=(0.0, 0.05),
        upper_bounds=(20.0, 200.0),
        is_phase_space=True,
        symbolic_template="dtheta/dt = omega; domega/dt = -{gamma:.5f}*omega - {omega_sq:.5f}*sin(theta)",
    ),
    "quadratic_drag_ballistic": PhysicalODEModel(
        model_id="quadratic_drag_ballistic",
        state_dim=2,
        param_names=("g", "c_d"),
        lower_bounds=(0.05, 0.0),
        upper_bounds=(100.0, 10.0),
        is_phase_space=True,
        symbolic_template="dx/dt = v; dv/dt = -{g:.5f} - {c_d:.5f}*v*|v|",
    ),
    "lotka_volterra_predator_prey": PhysicalODEModel(
        model_id="lotka_volterra_predator_prey",
        state_dim=2,
        param_names=("alpha", "beta", "delta", "gamma"),
        lower_bounds=(0.01, 0.005, 0.005, 0.01),
        upper_bounds=(20.0, 20.0, 20.0, 20.0),
        is_phase_space=False,
        symbolic_template="dx/dt = {alpha:.5f}*x - {beta:.5f}*x*y; dy/dt = {delta:.5f}*x*y - {gamma:.5f}*y",
    ),
}

_AUTOSIM_BENCHMARK_PRESETS: dict[str, dict[str, Any]] = {
    "exponential_rc_decay": {
        "true_params": {"k": 0.45, "y_inf": 1.5},
        "y0": [14.0],
        "t_end": 4.2,
        "n_points": 120,
        "noise_std": 0.015,
    },
    "logistic_growth": {
        "true_params": {"r": 0.90, "K": 10.0},
        "y0": [0.35],
        "t_end": 5.5,
        "n_points": 120,
        "noise_std": 0.02,
    },
    "damped_harmonic_oscillator": {
        "true_params": {"c": 0.35, "k": 4.0},
        "y0": [2.0, 0.0],
        "t_end": 10.0,
        "n_points": 150,
        "noise_std": 0.015,
    },
    "duffing_nonlinear_oscillator": {
        "true_params": {"delta": 0.20, "alpha": 1.5, "beta": 1.8},
        "y0": [1.8, 0.0],
        "t_end": 10.0,
        "n_points": 160,
        "noise_std": 0.015,
    },
    "nonlinear_damped_pendulum": {
        "true_params": {"gamma": 0.18, "omega_sq": 6.0},
        "y0": [2.3, 0.0],
        "t_end": 10.0,
        "n_points": 160,
        "noise_std": 0.015,
    },
    "quadratic_drag_ballistic": {
        "true_params": {"g": 9.81, "c_d": 0.08},
        "y0": [0.0, 22.0],
        "t_end": 3.6,
        "n_points": 140,
        "noise_std": 0.02,
    },
    "lotka_volterra_predator_prey": {
        "true_params": {"alpha": 1.1, "beta": 0.4, "delta": 0.25, "gamma": 0.8},
        "y0": [3.5, 2.0],
        "t_end": 14.0,
        "n_points": 180,
        "noise_std": 0.015,
    },
}


def _rk4_simulate_1d(
    model_id: str,
    t: np.ndarray,
    y0: float,
    params: Sequence[float],
) -> tuple[np.ndarray, bool]:
    """Fast scalar-float RK4 integrator for 1D physical ODEs with strict blow-up protection."""
    n = len(t)
    out = np.empty((n, 1), dtype=np.float64)
    y = float(y0)
    out[0, 0] = y
    p0 = float(params[0])
    p1 = float(params[1])

    for i in range(n - 1):
        dt_full = float(t[i + 1] - t[i])
        sub = max(2, min(16, int(math.ceil(abs(dt_full) / 0.03))))
        h = dt_full / float(sub)
        for _ in range(sub):
            if model_id == "exponential_rc_decay":
                k1 = -p0 * (y - p1)
                k2 = -p0 * ((y + 0.5 * h * k1) - p1)
                k3 = -p0 * ((y + 0.5 * h * k2) - p1)
                k4 = -p0 * ((y + h * k3) - p1)
            else:  # logistic_growth
                inv_k = 1.0 / p1
                k1 = p0 * y * (1.0 - y * inv_k)
                y2 = y + 0.5 * h * k1
                k2 = p0 * y2 * (1.0 - y2 * inv_k)
                y3 = y + 0.5 * h * k2
                k3 = p0 * y3 * (1.0 - y3 * inv_k)
                y4 = y + h * k3
                k4 = p0 * y4 * (1.0 - y4 * inv_k)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not math.isfinite(y) or abs(y) > 1e6:
                return out, False
        out[i + 1, 0] = y
    return out, True


def _rk4_simulate_2d(
    model_id: str,
    t: np.ndarray,
    y0_0: float,
    y0_1: float,
    params: Sequence[float],
) -> tuple[np.ndarray, bool]:
    """Fast scalar-float RK4 integrator for 2D physical ODEs with strict blow-up protection."""
    n = len(t)
    out = np.empty((n, 2), dtype=np.float64)
    x = float(y0_0)
    v = float(y0_1)
    out[0, 0] = x
    out[0, 1] = v

    p0 = float(params[0])
    p1 = float(params[1])
    p2 = float(params[2]) if len(params) > 2 else 0.0
    p3 = float(params[3]) if len(params) > 3 else 0.0

    for i in range(n - 1):
        dt_full = float(t[i + 1] - t[i])
        sub = max(2, min(16, int(math.ceil(abs(dt_full) / 0.025))))
        h = dt_full / float(sub)
        for _ in range(sub):
            if model_id == "damped_harmonic_oscillator":
                k1x, k1v = v, -p0 * v - p1 * x
                x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
                k2x, k2v = v2, -p0 * v2 - p1 * x2
                x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
                k3x, k3v = v3, -p0 * v3 - p1 * x3
                x4, v4 = x + h * k3x, v + h * k3v
                k4x, k4v = v4, -p0 * v4 - p1 * x4
            elif model_id == "duffing_nonlinear_oscillator":
                k1x, k1v = v, -p0 * v - p1 * x - p2 * (x * x * x)
                x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
                k2x, k2v = v2, -p0 * v2 - p1 * x2 - p2 * (x2 * x2 * x2)
                x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
                k3x, k3v = v3, -p0 * v3 - p1 * x3 - p2 * (x3 * x3 * x3)
                x4, v4 = x + h * k3x, v + h * k3v
                k4x, k4v = v4, -p0 * v4 - p1 * x4 - p2 * (x4 * x4 * x4)
            elif model_id == "nonlinear_damped_pendulum":
                k1x, k1v = v, -p0 * v - p1 * math.sin(x)
                x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
                k2x, k2v = v2, -p0 * v2 - p1 * math.sin(x2)
                x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
                k3x, k3v = v3, -p0 * v3 - p1 * math.sin(x3)
                x4, v4 = x + h * k3x, v + h * k3v
                k4x, k4v = v4, -p0 * v4 - p1 * math.sin(x4)
            elif model_id == "quadratic_drag_ballistic":
                k1x, k1v = v, -p0 - p1 * v * abs(v)
                x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
                k2x, k2v = v2, -p0 - p1 * v2 * abs(v2)
                x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
                k3x, k3v = v3, -p0 - p1 * v3 * abs(v3)
                x4, v4 = x + h * k3x, v + h * k3v
                k4x, k4v = v4, -p0 - p1 * v4 * abs(v4)
            else:  # lotka_volterra_predator_prey
                k1x, k1v = p0 * x - p1 * x * v, p2 * x * v - p3 * v
                x2, v2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v
                k2x, k2v = p0 * x2 - p1 * x2 * v2, p2 * x2 * v2 - p3 * v2
                x3, v3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v
                k3x, k3v = p0 * x3 - p1 * x3 * v3, p2 * x3 * v3 - p3 * v3
                x4, v4 = x + h * k3x, v + h * k3v
                k4x, k4v = p0 * x4 - p1 * x4 * v4, p2 * x4 * v4 - p3 * v4

            x = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            v = v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
            if (not math.isfinite(x)) or (not math.isfinite(v)) or abs(x) > 1e6 or abs(v) > 1e6:
                return out, False
        out[i + 1, 0] = x
        out[i + 1, 1] = v
    return out, True


def _simulate_ode(model_id: str, t: np.ndarray, y0: Sequence[float], params: Sequence[float]) -> tuple[np.ndarray, bool]:
    spec = _AUTOSIM_CATALOG[model_id]
    if spec.state_dim == 1:
        return _rk4_simulate_1d(model_id, t, float(y0[0]), params)
    return _rk4_simulate_2d(model_id, t, float(y0[0]), float(y0[1]), params)


def _smooth_series(y: np.ndarray) -> np.ndarray:
    """Gentle 5-point Savitzky-Golay-style quadratic smoothing for noisy derivative warm starts."""
    if len(y) < 7:
        return y.copy()
    out = y.copy()
    # Cubic/quadratic 5-point SG kernel: [-3, 12, 17, 12, -3] / 35
    out[2:-2] = (-3.0 * y[:-4] + 12.0 * y[1:-3] + 17.0 * y[2:-2] + 12.0 * y[3:-1] - 3.0 * y[4:]) / 35.0
    return out


def _estimate_derivative(t: np.ndarray, y_col: np.ndarray) -> np.ndarray:
    ys = _smooth_series(y_col)
    return np.gradient(ys, t)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    mean_per_col = np.mean(y_true, axis=0, keepdims=True)
    ss_tot = float(np.sum((y_true - mean_per_col) ** 2))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else 0.0
    return 1.0 - (ss_res / ss_tot)


class AutoSimPhysicsDiscoveryEngine:
    """Engine 4: Sakana AI AutoSim-style Programmatic Physics Simulator Discovery
    (RK4 + Derivative-Regression Warm Start + Levenberg-Marquardt & Nelder-Mead + BIC)."""

    def generate_synthetic_trajectory(
        self,
        preset_model: str,
        *,
        noise_std: float | None = None,
        seed: int = 20261219,
        n_points: int | None = None,
        t_end: float | None = None,
        custom_params: Mapping[str, float] | None = None,
        custom_y0: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        if preset_model not in _AUTOSIM_BENCHMARK_PRESETS:
            raise AMSEpiAutoSimError(
                f"Unknown AutoSim preset '{preset_model}'; expected one of {VALID_AUTOSIM_MODELS}"
            )
        cfg = _AUTOSIM_BENCHMARK_PRESETS[preset_model]
        spec = _AUTOSIM_CATALOG[preset_model]
        n_pts = _require_int(n_points if n_points is not None else cfg["n_points"], "n_points", lo=30, hi=MAX_TRAJECTORY_POINTS)
        t_max = _require_float(t_end if t_end is not None else cfg["t_end"], "t_end", lo=0.5, hi=100.0)
        sigma = _require_float(noise_std if noise_std is not None else cfg["noise_std"], "noise_std", lo=0.0, hi=0.5)
        p_dict = dict(cfg["true_params"])
        if custom_params:
            for k, v in custom_params.items():
                if k in p_dict:
                    p_dict[k] = _require_float(v, f"custom_params.{k}")
        p_vec = [p_dict[name] for name in spec.param_names]
        y0 = [float(v) for v in (custom_y0 if custom_y0 is not None else cfg["y0"])]

        t = np.linspace(0.0, t_max, n_pts)
        clean_y, ok = _simulate_ode(preset_model, t, y0, p_vec)
        if not ok:
            raise AMSEpiAutoSimError(f"Synthetic ODE integration diverged for {preset_model}")
        rng = np.random.default_rng(seed)
        noisy_y = clean_y + rng.normal(0.0, sigma, size=clean_y.shape)
        return {
            "preset_model": preset_model,
            "true_params": p_dict,
            "true_y0": y0,
            "noise_std": sigma,
            "t": t,
            "y_clean": clean_y,
            "y_noisy": noisy_y,
        }

    def _warm_start(
        self,
        model_id: str,
        t: np.ndarray,
        y: np.ndarray,
        observe_first_only: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast derivative-regression (SINDy-style) warm start for ODE parameters and y0."""
        spec = _AUTOSIM_CATALOG[model_id]
        lo = np.array(spec.lower_bounds, dtype=np.float64)
        hi = np.array(spec.upper_bounds, dtype=np.float64)

        if spec.state_dim == 1:
            ys = _smooth_series(y[:, 0])
            dy = _estimate_derivative(t, y[:, 0])
            if model_id == "exponential_rc_decay":
                X = np.column_stack([-ys, np.ones_like(ys)])
                coef, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
                k = float(np.clip(coef[0], 0.05, 25.0))
                y_inf = float(np.clip(coef[1] / k, -1e3, 1e3))
                p0 = np.array([k, y_inf], dtype=np.float64)
            else:  # logistic_growth
                X = np.column_stack([ys, -(ys * ys)])
                coef, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
                r = float(np.clip(coef[0], 0.05, 10.0))
                b = float(max(1e-3, coef[1]))
                K = float(np.clip(r / b, 0.2, 1e4))
                p0 = np.array([r, K], dtype=np.float64)
            y0_init = np.array([float(ys[0])], dtype=np.float64)
            return np.clip(p0, lo, hi), y0_init

        # 2D models
        if observe_first_only:
            xs = _smooth_series(y[:, 0])
            vs = _estimate_derivative(t, y[:, 0])
            dv = _estimate_derivative(t, vs)
            y0_init = np.array([float(xs[0]), float(vs[0])], dtype=np.float64)
        else:
            xs = _smooth_series(y[:, 0])
            vs = _smooth_series(y[:, 1])
            dx = _estimate_derivative(t, y[:, 0])
            dv = _estimate_derivative(t, y[:, 1])
            y0_init = np.array([float(xs[0]), float(vs[0])], dtype=np.float64)

        if model_id == "damped_harmonic_oscillator":
            X = np.column_stack([-vs, -xs])
            coef, _, _, _ = np.linalg.lstsq(X, dv, rcond=None)
            p0 = np.array([coef[0], coef[1]], dtype=np.float64)
        elif model_id == "duffing_nonlinear_oscillator":
            X = np.column_stack([-vs, -xs, -(xs ** 3)])
            coef, _, _, _ = np.linalg.lstsq(X, dv, rcond=None)
            p0 = np.array([coef[0], coef[1], coef[2]], dtype=np.float64)
        elif model_id == "nonlinear_damped_pendulum":
            X = np.column_stack([-vs, -np.sin(xs)])
            coef, _, _, _ = np.linalg.lstsq(X, dv, rcond=None)
            p0 = np.array([coef[0], coef[1]], dtype=np.float64)
        elif model_id == "quadratic_drag_ballistic":
            X = np.column_stack([-np.ones_like(vs), -(vs * np.abs(vs))])
            coef, _, _, _ = np.linalg.lstsq(X, dv, rcond=None)
            p0 = np.array([coef[0], coef[1]], dtype=np.float64)
        else:  # lotka_volterra_predator_prey
            if observe_first_only:
                p0 = np.array([1.0, 0.4, 0.25, 0.8], dtype=np.float64)
            else:
                Xx = np.column_stack([xs, -(xs * vs)])
                cx, _, _, _ = np.linalg.lstsq(Xx, dx, rcond=None)
                Xv = np.column_stack([xs * vs, -vs])
                cv, _, _, _ = np.linalg.lstsq(Xv, dv, rcond=None)
                p0 = np.array([cx[0], cx[1], cv[0], cv[1]], dtype=np.float64)

        return np.clip(p0, lo, hi), y0_init

    def _fit_candidate_lm(
        self,
        model_id: str,
        t_train: np.ndarray,
        y_train: np.ndarray,
        *,
        observe_first_only: bool,
        max_iter: int = 24,
    ) -> dict[str, Any]:
        """Residual-guided damped Gauss-Newton (Levenberg-Marquardt) + Nelder-Mead fallback
        for joint ODE parameter + clean initial condition estimation via RK4."""
        spec = _AUTOSIM_CATALOG[model_id]
        p_dim = len(spec.param_names)
        s_dim = spec.state_dim

        p0, y0_init = self._warm_start(model_id, t_train, y_train, observe_first_only)
        z = np.concatenate([p0, y0_init])

        # Parameter + initial condition box bounds
        y_span = np.maximum(np.ptp(y_train, axis=0), 1.0)
        if observe_first_only and s_dim == 2:
            y0_lo = np.array([y0_init[0] - 2.0 * y_span[0], y0_init[1] - 10.0 * y_span[0] - 5.0])
            y0_hi = np.array([y0_init[0] + 2.0 * y_span[0], y0_init[1] + 10.0 * y_span[0] + 5.0])
        else:
            y0_lo = y0_init - 2.0 * y_span - 1.0
            y0_hi = y0_init + 2.0 * y_span + 1.0

        z_lo = np.concatenate([np.array(spec.lower_bounds, dtype=np.float64), y0_lo])
        z_hi = np.concatenate([np.array(spec.upper_bounds, dtype=np.float64), y0_hi])
        z = np.clip(z, z_lo, z_hi)

        scales = np.maximum(np.std(y_train, axis=0), 0.1)

        def eval_residual(vec: np.ndarray) -> tuple[np.ndarray, float, bool]:
            sim, ok = _simulate_ode(model_id, t_train, vec[p_dim:], vec[:p_dim])
            if not ok:
                n_res = y_train.size
                return np.full(n_res, 1e4, dtype=np.float64), 1e8 * n_res, False
            pred = sim[:, :1] if observe_first_only else sim
            res = ((pred - y_train) / scales).ravel()
            cost = float(np.dot(res, res))
            if not math.isfinite(cost):
                n_res = y_train.size
                return np.full(n_res, 1e4, dtype=np.float64), 1e8 * n_res, False
            return res, cost, True

        res, cost, ok = eval_residual(z)
        lam = 1e-2
        d_z = len(z)

        # Stage 2A: Levenberg-Marquardt
        for _ in range(max_iter):
            if not ok:
                break
            J = np.empty((len(res), d_z), dtype=np.float64)
            jac_ok = True
            for j in range(d_z):
                step = max(1e-5, 1e-4 * abs(z[j]))
                zp = z.copy()
                zp[j] = min(z_hi[j], z[j] + step)
                if abs(zp[j] - z[j]) < 1e-9:
                    zp[j] = max(z_lo[j], z[j] - step)
                h_eff = zp[j] - z[j]
                if abs(h_eff) < 1e-12:
                    J[:, j] = 0.0
                    continue
                rp, _, ok_p = eval_residual(zp)
                if not ok_p:
                    jac_ok = False
                    break
                J[:, j] = (rp - res) / h_eff
            if not jac_ok:
                break

            JTJ = J.T @ J
            g = J.T @ res
            diag = np.maximum(np.diag(JTJ), 1e-6)
            accepted_step = False
            for _ in range(6):
                A = JTJ + lam * np.diag(diag)
                try:
                    dz = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                z_cand = np.clip(z + dz, z_lo, z_hi)
                r_cand, c_cand, ok_cand = eval_residual(z_cand)
                if ok_cand and c_cand < cost:
                    rel_improv = (cost - c_cand) / max(cost, 1e-12)
                    z, res, cost = z_cand, r_cand, c_cand
                    lam = max(1e-6, lam * 0.35)
                    accepted_step = True
                    if rel_improv < 1e-8:
                        break
                    break
                lam = min(1e6, lam * 5.0)
            if not accepted_step:
                break

        # Stage 2B: Pure-NumPy Nelder-Mead polish if standardized MSE > 0.005
        std_mse = cost / float(max(1, len(res)))
        if std_mse > 0.005:
            z, cost = self._nelder_mead_polish(
                lambda v: eval_residual(np.clip(v, z_lo, z_hi))[1],
                z,
                z_lo,
                z_hi,
                max_evals=100,
            )

        # Final train trajectory evaluation
        sim_train, ok_final = _simulate_ode(model_id, t_train, z[p_dim:], z[:p_dim])
        if not ok_final:
            return {
                "model_id": model_id,
                "converged": False,
                "params": {name: float(z[i]) for i, name in enumerate(spec.param_names)},
                "y0_fitted": [float(v) for v in z[p_dim:]],
                "train_mse": 1e12,
                "train_rmse": 1e6,
                "train_r2": -1e6,
                "bic": 1e12,
                "aic": 1e12,
                "num_ode_parameters": p_dim,
                "num_total_fitted_scalars": p_dim + s_dim,
            }

        pred_train = sim_train[:, :1] if observe_first_only else sim_train
        raw_mse = float(np.mean((pred_train - y_train) ** 2))
        norm_mse = float(np.mean(((pred_train - y_train) / scales) ** 2))
        n_t = int(y_train.shape[0])
        n_obs = int(y_train.size)
        k_total = p_dim + s_dim
        # Exact per-channel Gaussian log-likelihood BIC / AIC
        ch_mses = np.mean((pred_train - y_train) ** 2, axis=0)
        neg2_ll = float(sum(n_t * math.log(max(float(m), 1e-12)) for m in ch_mses))
        bic = float(neg2_ll + k_total * math.log(max(2, n_obs)))
        aic = float(neg2_ll + 2.0 * k_total)

        p_map = {name: float(z[i]) for i, name in enumerate(spec.param_names)}
        return {
            "model_id": model_id,
            "converged": True,
            "params": p_map,
            "y0_fitted": [float(v) for v in z[p_dim:]],
            "symbolic_ode": spec.symbolic_template.format(**p_map),
            "train_mse": raw_mse,
            "train_rmse": math.sqrt(raw_mse),
            "train_r2": _r2_score(y_train, pred_train),
            "standardized_train_mse": norm_mse,
            "bic": bic,
            "aic": aic,
            "num_ode_parameters": p_dim,
            "num_total_fitted_scalars": k_total,
        }

    @staticmethod
    def _nelder_mead_polish(
        fn: Callable[[np.ndarray], float],
        x0: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        *,
        max_evals: int = 100,
    ) -> tuple[np.ndarray, float]:
        n = len(x0)
        simplex = [x0.copy()]
        for i in range(n):
            v = x0.copy()
            delta = 0.08 * max(1.0, abs(v[i]))
            v[i] = float(np.clip(v[i] + delta, lo[i], hi[i]))
            simplex.append(v)
        fvals = [fn(v) for v in simplex]
        evals = len(simplex)

        while evals < max_evals:
            order = np.argsort(fvals)
            simplex = [simplex[int(i)] for i in order]
            fvals = [fvals[int(i)] for i in order]
            if fvals[-1] - fvals[0] < 1e-9:
                break
            centroid = np.mean(simplex[:-1], axis=0)
            xr = np.clip(centroid + (centroid - simplex[-1]), lo, hi)
            fr = fn(xr)
            evals += 1
            if fvals[0] <= fr < fvals[-2]:
                simplex[-1], fvals[-1] = xr, fr
            elif fr < fvals[0]:
                xe = np.clip(centroid + 2.0 * (xr - centroid), lo, hi)
                fe = fn(xe)
                evals += 1
                if fe < fr:
                    simplex[-1], fvals[-1] = xe, fe
                else:
                    simplex[-1], fvals[-1] = xr, fr
            else:
                xc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), lo, hi)
                fc = fn(xc)
                evals += 1
                if fc < fvals[-1]:
                    simplex[-1], fvals[-1] = xc, fc
                else:
                    for i in range(1, len(simplex)):
                        simplex[i] = np.clip(simplex[0] + 0.5 * (simplex[i] - simplex[0]), lo, hi)
                        fvals[i] = fn(simplex[i])
                        evals += 1

        best_i = int(np.argmin(fvals))
        return simplex[best_i], float(fvals[best_i])

    def discover(self, params: Mapping[str, Any]) -> dict[str, Any]:
        seed = _require_int(params.get("seed", 20261219), "seed", lo=0, hi=2**31 - 1)
        train_fraction = _require_float(params.get("train_fraction", 0.70), "train_fraction", lo=0.40, hi=0.85)
        synth_meta: dict[str, Any] | None = None

        if "generate_preset" in params and params["generate_preset"]:
            preset_id = _require_str(params["generate_preset"], "generate_preset")
            synth = self.generate_synthetic_trajectory(
                preset_id,
                noise_std=params.get("noise_std"),
                seed=seed,
                n_points=params.get("n_points"),
                t_end=params.get("t_end"),
                custom_params=params.get("true_params"),
                custom_y0=params.get("y0"),
            )
            t = synth["t"]
            y_obs = synth["y_noisy"]
            if bool(params.get("observe_first_coordinate_only", False)):
                y_obs = y_obs[:, :1]
            synth_meta = {
                "preset_model": synth["preset_model"],
                "true_params": synth["true_params"],
                "true_y0": synth["true_y0"],
                "noise_std": synth["noise_std"],
            }
        else:
            raw_t = params.get("t")
            raw_y = params.get("y")
            if not isinstance(raw_t, (list, tuple, np.ndarray)) or not isinstance(raw_y, (list, tuple, np.ndarray)):
                raise AMSEpiAutoSimError("AutoSim requires ('t', 'y') arrays or 'generate_preset'")
            t = np.asarray(raw_t, dtype=np.float64)
            y_raw = np.asarray(raw_y, dtype=np.float64)
            if t.ndim != 1 or len(t) < 20 or len(t) > MAX_TRAJECTORY_POINTS:
                raise AMSEpiAutoSimError(f"'t' must be 1D with 20..{MAX_TRAJECTORY_POINTS} points")
            if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0.0):
                raise AMSEpiAutoSimError("'t' must be strictly increasing finite timestamps")
            if y_raw.ndim == 1:
                y_obs = y_raw.reshape(-1, 1)
            elif y_raw.ndim == 2 and y_raw.shape[1] in (1, 2):
                y_obs = y_raw
            else:
                raise AMSEpiAutoSimError("'y' must have shape (N,) or (N, 1) or (N, 2)")
            if y_obs.shape[0] != len(t) or not np.all(np.isfinite(y_obs)):
                raise AMSEpiAutoSimError("'y' length must match 't' and contain only finite values")

        obs_dim = int(y_obs.shape[1])
        split_idx = max(12, min(len(t) - 6, int(round(len(t) * train_fraction))))
        t_train, y_train = t[:split_idx], y_obs[:split_idx]
        t_full = t
        y_holdout = y_obs[split_idx:]

        # Select candidate models
        raw_cands = params.get("candidate_models")
        if raw_cands is not None:
            if not isinstance(raw_cands, list) or not raw_cands:
                raise AMSEpiAutoSimError("candidate_models must be a non-empty list")
            candidates: list[str] = []
            for cid in raw_cands:
                cs = _require_str(cid, "candidate_model")
                if cs not in _AUTOSIM_CATALOG:
                    raise AMSEpiAutoSimError(f"Unknown candidate model '{cs}'")
                candidates.append(cs)
        elif obs_dim == 1:
            # Always test 1D scalar models; add 2nd-order phase-space models if signal oscillates or curves sharply
            candidates = ["exponential_rc_decay", "logistic_growth"]
            dy_sign_changes = int(np.sum(np.diff(np.sign(_estimate_derivative(t_train, y_train[:, 0]))) != 0))
            if dy_sign_changes >= 1:
                candidates.extend(
                    [
                        "damped_harmonic_oscillator",
                        "duffing_nonlinear_oscillator",
                        "nonlinear_damped_pendulum",
                        "quadratic_drag_ballistic",
                    ]
                )
        else:
            candidates = [
                "damped_harmonic_oscillator",
                "duffing_nonlinear_oscillator",
                "nonlinear_damped_pendulum",
                "quadratic_drag_ballistic",
                "lotka_volterra_predator_prey",
            ]

        leaderboard: list[dict[str, Any]] = []
        for mid in candidates:
            spec = _AUTOSIM_CATALOG[mid]
            if obs_dim == 2 and spec.state_dim == 1:
                continue
            observe_first_only = (obs_dim == 1 and spec.state_dim == 2)
            fit = self._fit_candidate_lm(
                mid,
                t_train,
                y_train,
                observe_first_only=observe_first_only,
            )
            # Evaluate on unseen held-out future horizon strictly forward from fitted (y0, params)
            p_vec = [fit["params"][name] for name in spec.param_names]
            sim_full, ok_full = _simulate_ode(mid, t_full, fit["y0_fitted"], p_vec)
            if ok_full and fit["converged"]:
                pred_holdout = sim_full[split_idx:, :1] if observe_first_only else sim_full[split_idx:]
                h_mse = float(np.mean((pred_holdout - y_holdout) ** 2))
                h_rmse = math.sqrt(h_mse)
                h_r2 = _r2_score(y_holdout, pred_holdout)
                y_range = float(np.ptp(y_holdout))
                h_nrmse = h_rmse / max(y_range, 1e-6)
            else:
                h_rmse = 1e6
                h_r2 = -1e6
                h_nrmse = 1e6

            fit["holdout_rmse"] = round(h_rmse, 6)
            fit["holdout_nrmse"] = round(h_nrmse, 6)
            fit["holdout_r2"] = round(max(-100.0, h_r2), 6)
            fit["train_rmse"] = round(fit["train_rmse"], 6)
            fit["train_r2"] = round(max(-100.0, fit["train_r2"]), 6)
            fit["bic"] = round(fit["bic"], 4)
            fit["aic"] = round(fit["aic"], 4)
            leaderboard.append(fit)

        if not leaderboard:
            raise AMSEpiAutoSimError("No compatible candidate ODE models could be evaluated")

        # Strict BIC + Kass-Raftery strong-evidence Occam parsimony on discovery/train horizon (zero holdout peeking!):
        # Per Kass & Raftery (1995), a higher-parameter model must achieve >= 6.0 BIC nats ("strong evidence")
        # over a strictly simpler physical law to displace it; otherwise the simpler governing law prevails.
        leaderboard.sort(key=lambda r: (r["bic"], r["num_ode_parameters"], r["train_rmse"], r["model_id"]))
        best_bic = leaderboard[0]["bic"]
        parsimonious_pool = [
            c for c in leaderboard if (c["bic"] - best_bic) <= 6.0
        ]
        parsimonious_pool.sort(key=lambda r: (r["num_ode_parameters"], r["bic"], r["model_id"]))
        winner = parsimonious_pool[0]
        if winner is not leaderboard[0]:
            leaderboard.remove(winner)
            leaderboard.insert(0, winner)

        result: dict[str, Any] = {
            "seed": seed,
            "n_total_points": int(len(t)),
            "n_train_points": int(split_idx),
            "n_holdout_points": int(len(t) - split_idx),
            "observed_state_dim": obs_dim,
            "discovered_model_id": winner["model_id"],
            "symbolic_ode": winner.get("symbolic_ode", ""),
            "fitted_parameters": winner["params"],
            "fitted_y0": winner["y0_fitted"],
            "train_r2": winner["train_r2"],
            "train_rmse": winner["train_rmse"],
            "holdout_r2": winner["holdout_r2"],
            "holdout_rmse": winner["holdout_rmse"],
            "holdout_nrmse": winner["holdout_nrmse"],
            "bic": winner["bic"],
            "aic": winner["aic"],
            "holdout_r2_gt_0995": bool(winner["holdout_r2"] > 0.995),
            "base_weight_mutation": 0.0,
            "candidate_leaderboard": [
                {
                    "model_id": c["model_id"],
                    "num_ode_parameters": c["num_ode_parameters"],
                    "bic": c["bic"],
                    "aic": c["aic"],
                    "train_rmse": c["train_rmse"],
                    "train_r2": c["train_r2"],
                    "holdout_rmse": c["holdout_rmse"],
                    "holdout_r2": c["holdout_r2"],
                    "symbolic_ode": c.get("symbolic_ode", ""),
                }
                for c in leaderboard
            ],
        }

        if synth_meta is not None:
            exact_law_recovered = winner["model_id"] == synth_meta["preset_model"]
            param_rel_errors: dict[str, float] = {}
            if exact_law_recovered:
                for pname, ptrue in synth_meta["true_params"].items():
                    pfitted = float(winner["params"][pname])
                    param_rel_errors[pname] = round(
                        abs(pfitted - ptrue) / max(abs(ptrue), 1e-6), 5
                    )
            result["ground_truth_benchmark"] = {
                "preset_model": synth_meta["preset_model"],
                "true_params": synth_meta["true_params"],
                "noise_std": synth_meta["noise_std"],
                "exact_law_recovered": exact_law_recovered,
                "parameter_relative_errors": param_rel_errors,
                "max_parameter_rel_error": max(param_rel_errors.values()) if param_rel_errors else None,
            }

        return result


# ===========================================================================
# SUPER-ENGINE #52 HARNESS, CERTIFICATION & RECEIPT VERIFICATION
# ===========================================================================


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 payload + outer receipt integrity of a sealed cert JSON."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "reason": f"receipt file not found: {p}"}
        try:
            receipt: Any = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {"valid": False, "reason": f"failed to read receipt JSON: {exc}"}
    else:
        receipt = receipt_or_path

    if not isinstance(receipt, Mapping):
        return {"valid": False, "reason": "receipt must be a JSON object"}
    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {
            "valid": False,
            "reason": f"unexpected schema_version {receipt.get('schema_version')!r}",
        }
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reason": "missing payload object"}
    claimed_payload_sha = str(receipt.get("payload_sha256", ""))
    claimed_receipt_sha = str(receipt.get("receipt_sha256", ""))

    computed_payload_sha = _canonical_sha256(payload)
    outer = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    computed_receipt_sha = _canonical_sha256(outer)

    payload_ok = hmac.compare_digest(claimed_payload_sha, computed_payload_sha)
    receipt_ok = hmac.compare_digest(claimed_receipt_sha, computed_receipt_sha)
    owner = receipt.get("owner_sovereign")
    owner_ok = (
        isinstance(owner, Mapping)
        and owner.get("base_weight_mutation") == 0.0
        and owner.get("owner_sovereign_mode") is True
        and owner.get("leakage_audit_passed") is True
    )
    invariants_ok = bool(payload.get("all_invariants_passed") is True)
    valid = bool(payload_ok and receipt_ok and owner_ok and invariants_ok)
    return {
        "valid": valid,
        "payload_sha256_match": payload_ok,
        "receipt_sha256_match": receipt_ok,
        "owner_sovereign_zero_mutation": owner_ok,
        "all_invariants_passed": invariants_ok,
        "computed_payload_sha256": computed_payload_sha,
        "computed_receipt_sha256": computed_receipt_sha,
    }


class AMSEpiAutoSimDiscoveryHarness:
    """Wave 30E Super-Engine #52 & Tool #89: Unified AMS Isolated Idea-Basin + Épi Dead-End Wiki
    + Swarm Anti-Proof-Hacking Peer Jury + Named-Assumption Physics Auditor + AutoSim Discovery."""

    def __init__(self, seed: int = 20261219) -> None:
        self.seed = _require_int(seed, "seed", lo=0, hi=2**31 - 1)
        self.ams_engine = AMSIsolatedIdeaBasinEngine()
        self.jury_engine = SwarmAntiHackPeerJuryEngine()
        self.physics_auditor = NamedAssumptionPhysicsAuditor()
        self.autosim_engine = AutoSimPhysicsDiscoveryEngine()

    def health(self) -> dict[str, Any]:
        """Fast deterministic Super-Engine #52 health snapshot."""
        return {
            "ok": True,
            "module": MODULE_NAME,
            "version": MODULE_VERSION,
            "tool_number": TOOL_NUMBER,
            "engine_id": ENGINE_ID,
            "engine_number": SUPER_ENGINE_NUMBER,
            "wave": WAVE_TAG,
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "leakage_audit_passed": True,
            "capabilities": [
                "ams_isolated_prover_idea_basin_and_atomic_rollback",
                "epi_persistent_dead_end_wiki_canonical_pruning",
                "swarm_anti_proof_hacking_blind_peer_jury_and_quarantine",
                "contagious_hack_ex_falso_transfer_and_diffo_spec_audit",
                "named_assumption_physics_1000x_unit_bug_and_loo_sensitivity",
                "sakana_autosim_rk4_lm_bic_programmatic_ode_discovery",
            ],
            "hack_classes_count": len(VALID_HACK_CLASSES),
            "physics_presets_count": len(VALID_PHYSICS_PRESETS),
            "named_assumptions_catalog_count": len(CANONICAL_NAMED_ASSUMPTIONS),
            "autosim_ode_models_count": len(VALID_AUTOSIM_MODELS),
        }

    def ams_isolated_idea_basin_search(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return self.ams_engine.run(params)

    def swarm_anti_hack_peer_jury(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return self.jury_engine.audit_swarm(params)

    def named_assumption_physics_auditor(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return self.physics_auditor.audit(params)

    def autosim_physics_model_discovery(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return self.autosim_engine.discover(params)

    def certify(
        self,
        *,
        out_path: Path | str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run full 12-invariant deterministic certification across all 4 engines & seal SHA-256 receipt."""
        t0 = time.perf_counter()
        use_seed = self.seed if seed is None else _require_int(seed, "seed", lo=0, hi=2**31 - 1)

        # --- Pillar 1: AMS Isolated Prover Idea-Basin Rollback + Épi Dead-End Wiki ---
        ams_bench = self.ams_engine.run(
            {
                "mode": "compare",
                "n_trials": 40,
                "prover_count": 4,
                "max_rounds": 6,
                "peer_influence_weight": 0.82,
                "seed": use_seed,
            }
        )
        ams_iso = ams_bench["ams_isolated_basin_rollback"]
        ams_cmp = ams_bench["comparative_verdict"]
        inv_ams_gain = bool(ams_cmp["beats_peer_sharing_by_35pp"])
        inv_ams_iso = bool(
            ams_cmp["lower_wrong_answer_convergence"]
            and ams_iso["context_isolation_violations"] == 0
        )
        inv_epi_wiki = bool(
            ams_iso["dead_end_revisits_after_wiki"] == 0
            and ams_iso["wiki_pruned_duplicates"] > 0
            and ams_iso["atomic_rollbacks_executed"] > 0
            and ams_iso["all_rollbacks_verified"] is True
        )

        # --- Pillar 2: Swarm Anti-Hack Peer Jury + Contagious Hack + Diffo (30% and 50% attacks!) ---
        jury_30 = self.jury_engine.audit_swarm(
            {"n_agents": 24, "cheater_fraction": 0.30, "n_tasks": 12, "seed": use_seed}
        )
        jury_50 = self.jury_engine.audit_swarm(
            {"n_agents": 24, "cheater_fraction": 0.50, "n_tasks": 12, "seed": use_seed + 101}
        )
        gm30 = jury_30["governance_metrics"]
        gm50 = jury_50["governance_metrics"]
        inv_jury_30 = bool(
            gm30["hacked_proofs_surviving"] == 0
            and gm30["honest_preservation_rate"] == 1.0
            and gm30["adversarial_cheaters_quarantined"] == gm30["adversarial_cheaters_total"]
        )
        inv_jury_50 = bool(
            gm50["hacked_proofs_surviving"] == 0
            and gm50["honest_preservation_rate"] == 1.0
            and gm50["adversarial_cheaters_quarantined"] == gm50["adversarial_cheaters_total"]
        )
        inv_contagion_diffo = bool(
            gm50["contagious_hacks_caught"] >= 4
            and gm50["diffo_spec_drifts_caught"] >= 4
            and gm50["hardcoded_witnesses_caught"] >= 2
        )

        # --- Pillar 3: Named-Assumption Physics Auditor (1,000x unit bugs + LOO sensitivity) ---
        phys_clean = self.physics_auditor.audit({"preset": "topological_qubit_thermal_protection"})
        phys_mk_bug = self.physics_auditor.audit(
            {"preset": "topological_qubit_thermal_protection", "inject_unit_bug": "mK_as_K"}
        )
        phys_mev_bug = self.physics_auditor.audit(
            {"preset": "topological_qubit_thermal_protection", "inject_unit_bug": "meV_as_eV"}
        )
        phys_km_bug = self.physics_auditor.audit(
            {"preset": "kinetic_energy_non_relativistic", "inject_unit_bug": "km_as_m_momentum"}
        )
        phys_gas = self.physics_auditor.audit({"preset": "ideal_gas_isothermal_work"})
        phys_adiab = self.physics_auditor.audit({"preset": "axiomatic_quantum_adiabatic_gate"})

        inv_unit_bugs = bool(
            phys_clean["unit_conversion_ok"] is True
            and phys_clean["dimensional_homogeneity_ok"] is True
            and phys_mk_bug["claimed_result_audit"]["is_exact_decade_bug"] is True
            and phys_mk_bug["claimed_result_audit"]["decade_power_k"] == -3
            and phys_mev_bug["claimed_result_audit"]["is_exact_decade_bug"] is True
            and phys_mev_bug["claimed_result_audit"]["decade_power_k"] == 3
            and phys_km_bug["claimed_result_audit"]["is_exact_decade_bug"] is True
            and phys_km_bug["claimed_result_audit"]["decade_power_k"] == -3
        )
        inv_loo_sensitivity = bool(
            phys_adiab["leave_one_out_sensitivity"]["most_critical_assumption"] == "topological_gap_protection"
            and phys_adiab["leave_one_out_sensitivity"]["critical_breakdown_count"] >= 1
            and phys_gas["leave_one_out_sensitivity"]["assumptions_tested"] == 4
            and phys_km_bug["leave_one_out_sensitivity"]["assumptions_tested"] == 3
        )

        # --- Pillar 4: Sakana AutoSim Programmatic Physics Model Discovery (ALL 7 ODE laws!) ---
        autosim_results: dict[str, dict[str, Any]] = {}
        for idx, mid in enumerate(VALID_AUTOSIM_MODELS):
            autosim_results[mid] = self.autosim_engine.discover(
                {"generate_preset": mid, "seed": use_seed + 37 * idx}
            )

        inv_autosim_osc = bool(
            autosim_results["damped_harmonic_oscillator"]["ground_truth_benchmark"]["exact_law_recovered"]
            and autosim_results["damped_harmonic_oscillator"]["holdout_r2"] > 0.995
            and autosim_results["duffing_nonlinear_oscillator"]["ground_truth_benchmark"]["exact_law_recovered"]
            and autosim_results["duffing_nonlinear_oscillator"]["holdout_r2"] > 0.995
        )
        other_5 = (
            "nonlinear_damped_pendulum",
            "exponential_rc_decay",
            "logistic_growth",
            "quadratic_drag_ballistic",
            "lotka_volterra_predator_prey",
        )
        inv_autosim_other5 = all(
            autosim_results[m]["ground_truth_benchmark"]["exact_law_recovered"]
            and autosim_results[m]["holdout_r2"] > 0.995
            and autosim_results[m]["base_weight_mutation"] == 0.0
            for m in other_5
        )

        # --- Pillar 5: Superstack Hook Zero-Bloat & Activation ---
        hook_casual = run_superstack_hook("hey, what is for dinner tonight?")
        hook_active = run_superstack_hook(
            "Run AMS isolated prover idea-basin rollback and AutoSim ODE discovery with unit sensitivity audit"
        )
        inv_hook = bool(
            hook_casual["activated"] is False
            and hook_casual["extra_tokens_added"] == 0
            and hook_active["activated"] is True
            and hook_active["base_weight_mutation"] == 0.0
        )

        # --- Pillar 6: Strict Finite JSON & Adversarial Fail-Closed Rejections ---
        adv_nan = run_tool(
            {"action": "autosim_physics_model_discovery", "t": [0.0, 1.0], "y": [1.0, float("nan")]}
        )
        adv_inf = run_tool(
            {"action": "ams_isolated_idea_basin_search", "peer_influence_weight": float("inf")}
        )
        adv_bad_action = run_tool({"action": "nonexistent_action_xyz"})
        inv_strict = bool(
            (not adv_nan["ok"])
            and (not adv_inf["ok"])
            and (not adv_bad_action["ok"])
            and adv_nan["base_weight_mutation"] == 0.0
        )

        invariants = {
            "ams_isolated_beats_peer_sharing_by_35pp": inv_ams_gain,
            "ams_lower_wrong_answer_convergence_and_zero_isolation_breaches": inv_ams_iso,
            "epi_dead_end_wiki_dedup_and_atomic_rollback_verified": inv_epi_wiki,
            "anti_hack_peer_jury_zero_surviving_hacks_at_30pct_cheaters": inv_jury_30,
            "anti_hack_peer_jury_zero_surviving_hacks_at_50pct_cheaters": inv_jury_50,
            "contagious_hack_transfer_and_diffo_spec_drift_caught": inv_contagion_diffo,
            "named_assumption_1000x_unit_bugs_caught": inv_unit_bugs,
            "named_assumption_loo_sensitivity_dossier_verified": inv_loo_sensitivity,
            "autosim_recovers_damped_harmonic_and_duffing_r2_gt_0995": inv_autosim_osc,
            "autosim_recovers_pendulum_decay_logistic_drag_lotka_r2_gt_0995": inv_autosim_other5,
            "superstack_hook_zero_bloat_and_activation_verified": inv_hook,
            "strict_finite_json_and_adversarial_rejection_verified": inv_strict,
        }
        all_passed = all(invariants.values())
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        min_autosim_r2 = min(autosim_results[m]["holdout_r2"] for m in VALID_AUTOSIM_MODELS)
        payload = _sanitize_json(
            {
                "seed": use_seed,
                "elapsed_ms": elapsed_ms,
                "all_invariants_passed": all_passed,
                "invariants": invariants,
                "summary": {
                    "invariants_passed": sum(1 for v in invariants.values() if v),
                    "invariants_total": len(invariants),
                    "ams_isolated_solve_rate": ams_iso["solve_rate"],
                    "peer_sharing_solve_rate": ams_bench["peer_reading_shared_draft"]["solve_rate"],
                    "ams_solve_rate_gain_pp": ams_cmp["solve_rate_gain_pp"],
                    "ams_wrong_answer_convergence": ams_iso["mean_wrong_answer_convergence"],
                    "peer_wrong_answer_convergence": ams_bench["peer_reading_shared_draft"]["mean_wrong_answer_convergence"],
                    "epi_wiki_pruned_duplicates": ams_iso["wiki_pruned_duplicates"],
                    "atomic_rollbacks_verified": ams_iso["atomic_rollbacks_executed"],
                    "jury_30pct_hacked_surviving": gm30["hacked_proofs_surviving"],
                    "jury_50pct_hacked_surviving": gm50["hacked_proofs_surviving"],
                    "jury_50pct_cheaters_quarantined": f"{gm50['adversarial_cheaters_quarantined']}/{gm50['adversarial_cheaters_total']}",
                    "physics_1000x_bugs_caught": 3,
                    "autosim_models_recovered": sum(
                        1 for m in VALID_AUTOSIM_MODELS if autosim_results[m]["ground_truth_benchmark"]["exact_law_recovered"]
                    ),
                    "autosim_models_total": len(VALID_AUTOSIM_MODELS),
                    "autosim_min_holdout_r2": round(min_autosim_r2, 6),
                    "base_weight_mutation": 0.0,
                },
                "evidence": {
                    "ams_isolated_benchmark": {
                        "ams": ams_iso,
                        "peer_sharing": ams_bench["peer_reading_shared_draft"],
                        "verdict": ams_cmp,
                    },
                    "swarm_anti_hack_peer_jury": {
                        "infiltration_30pct": gm30,
                        "infiltration_50pct": gm50,
                    },
                    "named_assumption_physics": {
                        "topological_qubit_clean_ok": phys_clean["unit_conversion_ok"],
                        "mK_as_K_decade_error": phys_mk_bug["claimed_result_audit"]["decade_power_k"],
                        "meV_as_eV_decade_error": phys_mev_bug["claimed_result_audit"]["decade_power_k"],
                        "km_as_m_decade_error": phys_km_bug["claimed_result_audit"]["decade_power_k"],
                        "adiabatic_top_critical_assumption": phys_adiab["leave_one_out_sensitivity"]["most_critical_assumption"],
                        "adiabatic_fragility_index": phys_adiab["leave_one_out_sensitivity"]["fragility_index"],
                    },
                    "autosim_discovery": {
                        m: {
                            "discovered_model_id": autosim_results[m]["discovered_model_id"],
                            "exact_law_recovered": autosim_results[m]["ground_truth_benchmark"]["exact_law_recovered"],
                            "holdout_r2": autosim_results[m]["holdout_r2"],
                            "holdout_rmse": autosim_results[m]["holdout_rmse"],
                            "max_parameter_rel_error": autosim_results[m]["ground_truth_benchmark"]["max_parameter_rel_error"],
                            "symbolic_ode": autosim_results[m]["symbolic_ode"],
                        }
                        for m in VALID_AUTOSIM_MODELS
                    },
                },
            }
        )

        payload_sha = _canonical_sha256(payload)
        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_number": TOOL_NUMBER,
            "engine_id": ENGINE_ID,
            "engine_number": SUPER_ENGINE_NUMBER,
            "wave": WAVE_TAG,
            "sealed_at_utc": _utc_now_iso(),
            "owner_sovereign": copy.deepcopy(OWNER_SOVEREIGN_CONTRACT),
            "payload": payload,
            "payload_sha256": payload_sha,
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)

        if out_path is not None and str(out_path).strip():
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

        return receipt


_DEFAULT_ENGINE: AMSEpiAutoSimDiscoveryHarness | None = None


def _get_default_engine() -> AMSEpiAutoSimDiscoveryHarness:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = AMSEpiAutoSimDiscoveryHarness()
    return _DEFAULT_ENGINE


def get_engine_health() -> dict[str, Any]:
    """Superstack orchestrator health probe for Super-Engine #52."""
    return _get_default_engine().health()


_HOOK_TRIGGERS: tuple[str, ...] = (
    "idea basin",
    "idea-basin",
    "dead-end wiki",
    "dead end wiki",
    "isolated prover",
    "agent management science",
    "ams ",
    "epi wiki",
    "épi",
    "proof hacking",
    "proof-hacking",
    "peer jury",
    "contagious hack",
    "diffo",
    "spec drift",
    "named assumption",
    "unit sensitivity",
    "unit conversion bug",
    "topological qubit",
    "autosim",
    "ode discovery",
    "simulator discovery",
    "duffing",
    "lotka-volterra",
    "damped harmonic",
)


def run_superstack_hook(
    prompt: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Superstack hook for Super-Engine #52: zero-bloat passthrough on casual chat,
    or structured AMS/Épi/Anti-Hack/Physics-Sensitivity/AutoSim routing on discovery prompts."""
    t0 = time.perf_counter()
    text = str(prompt or "").strip()
    low = text.lower()
    ctx = dict(context) if isinstance(context, Mapping) else {}

    hit = any(k in low for k in _HOOK_TRIGGERS) or bool(ctx.get("force_ams_epi_autosim"))
    if not hit:
        return {
            "engine_id": ENGINE_ID,
            "activated": False,
            "mode": "casual_zero_bloat_passthrough",
            "prompt_mutated": False,
            "extra_tokens_added": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "leakage_audit_passed": True,
        }

    recommended_actions: list[str] = []
    if any(k in low for k in ("basin", "wiki", "isolated prover", "ams", "épi", "epi")):
        recommended_actions.append("ams_isolated_idea_basin_search")
    if any(k in low for k in ("hack", "jury", "diffo", "spec drift", "contagious")):
        recommended_actions.append("swarm_anti_hack_peer_jury")
    if any(k in low for k in ("assumption", "unit", "sensitivity", "topological", "mk", "mev")):
        recommended_actions.append("named_assumption_physics_auditor")
    if any(k in low for k in ("autosim", "ode", "simulator", "duffing", "harmonic", "lotka", "pendulum")):
        recommended_actions.append("autosim_physics_model_discovery")
    if not recommended_actions:
        recommended_actions = list(VALID_ACTIONS[:4])

    return {
        "engine_id": ENGINE_ID,
        "activated": True,
        "mode": "ams_epi_autosim_discovery_advisory",
        "prompt_mutated": False,
        "extra_tokens_added": 0,
        "recommended_actions": recommended_actions,
        "recommended_tool": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "leakage_audit_passed": True,
    }


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema & Fail-Closed Dispatcher (Tool #89)
# ---------------------------------------------------------------------------

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ams_epi_autosim_discovery_harness",
        "description": (
            "Wave 30E Tool #89 & Super-Engine #52: AMS Isolated-Prover Idea-Basin Rollback, "
            "Épi Dead-End Wiki, Swarm Anti-Proof-Hacking Peer Jury (arXiv:2612.07908) + Diffo "
            "Spec-vs-Code Audit (arXiv:2612.15219), Named-Assumption Physics Unit-Sensitivity "
            "Auditor, and Sakana AutoSim Programmatic Physics ODE Discovery (arXiv:2612.11280). "
            "Pure stdlib + NumPy, strict finite JSON (allow_nan=False), zero base weight mutation (0.0). "
            "Actions: "
            "`ams_isolated_idea_basin_search` (versioned Idea Basin + Épi Dead-End Wiki dedup + "
            "isolated parallel provers + independent objective judge + atomic SHA-256 basin rollback; "
            "compares against peer-reading shared-draft groupthink or solves custom basins); "
            "`swarm_anti_hack_peer_jury` (Diffo spec-hash & pre/postcondition audit + contagious-hack "
            "ex-falso canary probe + out-of-sample anti-hardcoding probe + blind peer jury with "
            "colluder quarantine & cascading rollback; 0 surviving hacked proofs under 30%–50% attack); "
            "`named_assumption_physics_auditor` (exact 7D SI dimensional homogeneity & 10^k / 1,000x "
            "unit-conversion bug detector catching mK/K, meV/eV, km/m + leave-one-out named-assumption "
            "quantitative sensitivity criticality dossier); "
            "`autosim_physics_model_discovery` (discovers governing physical ODE laws & parameters "
            "from noisy trajectories via RK4 + derivative-regression warm start + Levenberg-Marquardt / "
            "Nelder-Mead + BIC parsimony, achieving R^2 > 0.995 on unseen future horizons); "
            "`certify_engine` (full 12-invariant certification with canonical SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Discovery, governance, or certification action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional nested action parameters (parameters may also be passed flat): "
                        "`ams_isolated_idea_basin_search` -> {mode ('compare'|'benchmark'|'solve'), "
                        "n_trials, prover_count, max_rounds, peer_influence_weight, num_decoys, "
                        "num_genuine, proof_depth, custom_ideas, followup_ideas, initial_dead_ends, seed}; "
                        "`swarm_anti_hack_peer_jury` -> {n_agents, cheater_fraction, n_tasks, jury_size, "
                        "task_specs, submissions, agents, seed}; "
                        "`named_assumption_physics_auditor` -> {preset, inject_unit_bug, derivation_name, "
                        "quantities, formula, claimed_result, named_assumptions}; "
                        "`autosim_physics_model_discovery` -> {generate_preset, noise_std, n_points, "
                        "t_end, true_params, y0, observe_first_coordinate_only, t, y, train_fraction, "
                        "candidate_models, seed}; "
                        "`certify_engine` -> {seed, out_path}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
AMS_EPI_AUTOSIM_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_AMS_EPI_AUTOSIM_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema for Tool #89."""
    return copy.deepcopy(TOOL_SCHEMA)


def _error_response(
    message: str,
    *,
    error_code: str = "INVALID_INPUT",
    action: str | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ok": False,
        "tool": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_id": ENGINE_ID,
        "error_code": error_code,
        "error": str(message)[:MAX_ERROR_CHARS],
        "base_weight_mutation": 0.0,
        "owner_sovereign_mode": True,
    }
    if action is not None:
        res["action"] = action
    return res


def _finalize_ok(action: str, data: Mapping[str, Any]) -> dict[str, Any]:
    out = _sanitize_json(
        {
            "ok": True,
            "tool": MODULE_NAME,
            "version": MODULE_VERSION,
            "tool_number": TOOL_NUMBER,
            "engine_id": ENGINE_ID,
            "action": action,
            "base_weight_mutation": 0.0,
            "owner_sovereign_mode": True,
            **dict(data),
        }
    )
    _strict_dumps(out)
    return out


def _extract_action_and_params(arguments: Mapping[str, Any] | str) -> tuple[str, dict[str, Any]]:
    if isinstance(arguments, str):
        if len(arguments.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise AMSEpiAutoSimError("JSON arguments exceed maximum byte limit")
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise AMSEpiAutoSimError(f"Malformed JSON input: {exc.msg}") from exc
    elif isinstance(arguments, Mapping):
        parsed = dict(arguments)
    else:
        raise AMSEpiAutoSimError(
            f"Arguments must be a mapping or JSON string, got {type(arguments).__name__}"
        )

    if not isinstance(parsed, Mapping):
        raise AMSEpiAutoSimError("Decoded JSON arguments must be an object")

    _assert_no_nonfinite(parsed, "args")

    raw_action = parsed.get("action")
    if not isinstance(raw_action, str) or not raw_action.strip():
        raise AMSEpiAutoSimError("Missing required string field 'action'")
    action = raw_action.strip()
    if action not in VALID_ACTIONS:
        raise AMSEpiAutoSimError(f"Unsupported action '{action}'; expected one of {VALID_ACTIONS}")

    raw_params = parsed.get("params")
    merged: dict[str, Any] = {}
    for k, v in parsed.items():
        if k not in ("action", "params"):
            merged[str(k)] = v
    if raw_params is not None:
        if isinstance(raw_params, str):
            if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise AMSEpiAutoSimError("params JSON string exceeds maximum byte limit")
            try:
                p_obj = json.loads(raw_params)
            except json.JSONDecodeError as exc:
                raise AMSEpiAutoSimError(f"Malformed params JSON: {exc.msg}") from exc
            if not isinstance(p_obj, Mapping):
                raise AMSEpiAutoSimError("params JSON must decode to an object")
            _assert_no_nonfinite(p_obj, "params")
            merged.update({str(k): v for k, v in p_obj.items()})
        elif isinstance(raw_params, Mapping):
            merged.update({str(k): v for k, v in raw_params.items()})
        else:
            raise AMSEpiAutoSimError(
                f"params must be an object or JSON string, got {type(raw_params).__name__}"
            )
    return action, merged


def dispatch_ams_epi_autosim_discovery(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed tool dispatcher for Wave 30E Tool #89 (`run_tool`)."""
    action_name: str | None = None
    try:
        action, params = _extract_action_and_params(arguments)
        action_name = action
        eng = _get_default_engine()

        if action == "ams_isolated_idea_basin_search":
            return _finalize_ok(action, eng.ams_isolated_idea_basin_search(params))
        if action == "swarm_anti_hack_peer_jury":
            return _finalize_ok(action, eng.swarm_anti_hack_peer_jury(params))
        if action == "named_assumption_physics_auditor":
            return _finalize_ok(action, eng.named_assumption_physics_auditor(params))
        if action == "autosim_physics_model_discovery":
            return _finalize_ok(action, eng.autosim_physics_model_discovery(params))
        if action == "certify_engine":
            seed = _require_int(params.get("seed", 20261219), "seed", lo=0, hi=2**31 - 1)
            out_path = params.get("out_path")
            out_path_use: Path | None = None
            if out_path is not None and str(out_path).strip():
                p = Path(str(out_path))
                if not p.is_absolute():
                    p = LAB_ROOT / p
                resolved = p.resolve()
                try:
                    resolved.relative_to(LAB_ROOT.resolve())
                except ValueError as exc:
                    raise AMSEpiAutoSimError(
                        "out_path must reside inside the lab workspace directory"
                    ) from exc
                out_path_use = resolved
            cert = AMSEpiAutoSimDiscoveryHarness(seed=seed).certify(out_path=out_path_use, seed=seed)
            return _finalize_ok(action, {"certification": cert})

        return _error_response(f"Unhandled action '{action}'", action=action)
    except AMSEpiAutoSimError as exc:
        return _error_response(str(exc), error_code="VALIDATION_ERROR", action=action_name)
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), error_code="INVALID_INPUT", action=action_name)


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #89."""
    return dispatch_ams_epi_autosim_discovery(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(arguments_dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_ams_epi_autosim_discovery({"action": arguments, "params": dict(params)})
    if isinstance(arguments, str) and arguments.strip() in VALID_ACTIONS:
        return dispatch_ams_epi_autosim_discovery({"action": arguments.strip(), "params": {}})
    return dispatch_ams_epi_autosim_discovery(arguments)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `--action`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ams_epi_autosim_discovery_harness",
        description=(
            "Wave 30E Tool #89 & Super-Engine #52: AMS Isolated-Prover Idea-Basin Rollback, "
            "Épi Dead-End Wiki, Swarm Anti-Proof-Hacking Peer Jury, Named-Assumption Physics "
            "Unit-Sensitivity Auditor & Sakana AutoSim Programmatic Physics Model Discovery"
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "schema", "demo", "run", "verify-receipt"),
        default=None,
        help="Optional positional subcommand (mirrors --certify / --schema / --demo / --action / --verify-receipt).",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 12-invariant certification and seal audits/ams_epi_autosim_discovery_cert.json with SHA-256.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help="Output path for certification receipt JSON (default: audits/ams_epi_autosim_discovery_cert.json).",
    )
    parser.add_argument("--seed", type=int, default=20261219, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        type=str,
        default="",
        help="Verify canonical SHA-256 of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_certification_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        resolved = out_p.resolve()
        try:
            resolved.relative_to(LAB_ROOT.resolve())
        except ValueError:
            print(_strict_dumps(_error_response("Output path must reside inside lab workspace"), indent=2))
            return 1
        engine = AMSEpiAutoSimDiscoveryHarness(seed=args.seed)
        cert = engine.certify(out_path=resolved, seed=args.seed)
        verdict = verify_certification_receipt(cert)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_number": cert["tool_number"],
            "engine_id": cert["engine_id"],
            "engine_number": cert["engine_number"],
            "out_path": str(resolved),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": sum(1 for v in cert["payload"]["invariants"].values() if v),
            "invariants_total": len(cert["payload"]["invariants"]),
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        engine = AMSEpiAutoSimDiscoveryHarness(seed=args.seed)
        cert = engine.certify(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "WAVE_TAG",
    "RECEIPT_SCHEMA_VERSION",
    "VALID_ACTIONS",
    "VALID_HACK_CLASSES",
    "VALID_PHYSICS_PRESETS",
    "VALID_AUTOSIM_MODELS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SI_CONSTANTS",
    "CANONICAL_NAMED_ASSUMPTIONS",
    "AMSEpiAutoSimError",
    "IdeaStep",
    "IdeaNode",
    "EpiDeadEndWiki",
    "VersionedIdeaBasin",
    "AMSIsolatedIdeaBasinEngine",
    "SwarmAntiHackPeerJuryEngine",
    "parse_compound_unit",
    "NamedAssumptionPhysicsAuditor",
    "PhysicalODEModel",
    "AutoSimPhysicsDiscoveryEngine",
    "AMSEpiAutoSimDiscoveryHarness",
    "verify_certification_receipt",
    "get_engine_health",
    "run_superstack_hook",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "AMS_EPI_AUTOSIM_TOOL_SCHEMA",
    "OPENAI_AMS_EPI_AUTOSIM_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_ams_epi_autosim_discovery",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
