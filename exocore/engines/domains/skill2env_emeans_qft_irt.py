"""ExoCore Wave-107 Pack 8: Skill2Env + Recursive Task Evolution + Web2LongTraj + Meta e-means + Linear O(n) QFT + GF(p) Factoring + IRT Scaling Ladder.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine implementing:
  1. `compile_skill2env_and_graft`: Skill2Env (arXiv:2612.31936) Markdown-to-sandbox task
     compiler + Recursive Task Evolution (arXiv:2612.10994) Skill Grafting, State Grafting,
     and leakage-free blind verifier checklists.
  2. `synthesize_web2longtraj`: Web2LongTraj (arXiv:2612.29491) AnchorStretch long-range
     dependency stretching and ArtifactStitch shared-artifact DAG lineage stitching.
  3. `run_meta_emeans_clustering`: Pure-NumPy Meta FAIR e-means (EMeans) EMA mini-batch
     K-means with scaling-law learning rate vs deterministic Lloyd K-means comparison.
  4. `verify_linear_qft_and_gf_factor`: Linear-gate O(n) approximate QFT (arXiv:2612.35432)
     exact unitary fidelity & operator-norm verification + deterministic Cantor-Zassenhaus /
     Berlekamp / Frobenius-trace polynomial factorization over GF(p) with Rabin irreducibility
     and exact product verification.
  5. `estimate_irt_scaling_ladder`: 2-Parameter Logistic (2PL) Item Response Theory
     (arXiv:2612.36051) via alternating regularized Newton-Raphson + log-compute scaling
     ladder fit and capability extrapolation.
  6. `self_cert`: Non-vacuous deterministic invariant verification across all 5 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Any

import numpy as np

ENGINE_ID = "skill2env_emeans_qft_irt"
_ACTIONS = (
    "compile_skill2env_and_graft",
    "synthesize_web2longtraj",
    "run_meta_emeans_clustering",
    "verify_linear_qft_and_gf_factor",
    "estimate_irt_scaling_ladder",
    "self_cert",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 80000) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    seen = 0
    while stack:
        item, depth = stack.pop()
        seen += 1
        if seen > max_nodes or depth > max_depth:
            raise ValueError("Payload exceeds maximum structural depth or node budget")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected")
        elif kind in (int, str, bool, type(None)):
            continue
        elif kind is dict:
            for k, v in item.items():
                if type(k) is not str:
                    raise ValueError("JSON object keys must be strings")
                stack.append((v, depth + 1))
        elif kind in (list, tuple):
            for child in item:
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported payload value type: {kind.__name__}")


def _sanitize_json(value: Any) -> Any:
    if value is None or type(value) is bool or type(value) is str:
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if type(value) is int or isinstance(value, np.integer):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Computed non-finite numeric output")
        return fval
    if isinstance(value, np.ndarray):
        return [_sanitize_json(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(x) for x in value]
    raise ValueError(f"Non-serializable output type: {type(value).__name__}")


def _check_allowed_keys(params: dict[str, Any], allowed: set[str], action: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {action}: {unknown}")


def _get_int(
    params: dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if type(raw) is not int:
            raise ValueError(f"Parameter {key!r} must be an integer")
        val = raw
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


def _get_float(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in params:
        val = float(default)
    else:
        raw = params[key]
        if type(raw) not in (int, float):
            raise ValueError(f"Parameter {key!r} must be a finite number")
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Parameter {key!r} must be finite")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"Parameter {key!r} must be > 0")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


# =============================================================================
# Action 1: Skill2Env + Recursive Task Evolution (Skill & State Grafting)
# =============================================================================


_DEFAULT_SKILL_MD = """# Deploy Schema Migration Safely
## Workflow
1. Inspect pending migrations with `migrate status --json`.
2. Take a transactional snapshot with `db snapshot create --tag pre_mig`.
3. Apply migrations using `migrate up --strict`.
4. Run smoke checks via `pytest -q tests/test_schema.py`.
## Acceptance Criteria
- Must verify zero pending migrations after upgrade.
- Must ensure snapshot manifest exists before mutation.
- Must verify exit code 0 on schema smoke suite.
"""


def _compile_skill2env_and_graft(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"skill_markdown", "seed_task", "failure_trace"}
    _check_allowed_keys(params, allowed, "compile_skill2env_and_graft")

    skill_md = params.get("skill_markdown", _DEFAULT_SKILL_MD)
    if type(skill_md) is not str or not skill_md.strip():
        raise ValueError("Parameter 'skill_markdown' must be a non-empty string")

    headings: list[dict[str, Any]] = []
    workflow_steps: list[dict[str, Any]] = []
    extracted_commands: list[dict[str, Any]] = []
    acceptance_criteria: list[str] = []

    in_fence = False
    current_section = "root"
    for line in skill_md.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            if stripped and not stripped.startswith("#"):
                extracted_commands.append({
                    "source": "code_fence",
                    "section": current_section,
                    "raw": stripped,
                    "argv_preview": stripped.split(),
                })
            continue
        hm = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if hm:
            current_section = hm.group(2).strip()
            headings.append({"level": len(hm.group(1)), "text": current_section})
            continue
        sm = re.match(r"^(?:(\d+)\.|[-*])\s+(?:\[[ xX]\]\s+)?(.+)$", stripped)
        if sm:
            item_text = sm.group(2).strip()
            sec_low = current_section.lower()
            is_criteria = (
                "accept" in sec_low
                or "criteria" in sec_low
                or "invariant" in sec_low
                or bool(re.match(r"^(?:must|verify|assert|ensure|check)\b", item_text, re.IGNORECASE))
            )
            if is_criteria:
                acceptance_criteria.append(item_text)
            else:
                workflow_steps.append({
                    "step_index": len(workflow_steps) + 1,
                    "section": current_section,
                    "instruction": item_text,
                })
            for cmd in re.findall(r"`([^`]+)`", item_text):
                c_clean = cmd.strip()
                if c_clean:
                    extracted_commands.append({
                        "source": "inline_code",
                        "section": current_section,
                        "raw": c_clean,
                        "argv_preview": c_clean.split(),
                    })

    title = headings[0]["text"] if headings else "Compiled Skill Task"
    rubric: list[dict[str, Any]] = []
    for idx, crit in enumerate(acceptance_criteria):
        rubric.append({
            "assertion_id": f"rubric_crit_{idx + 1:02d}",
            "kind": "acceptance_postcondition",
            "public_spec_clause": crit,
            "required": True,
        })
    for idx, cmd in enumerate(extracted_commands):
        rubric.append({
            "assertion_id": f"rubric_cmd_{idx + 1:02d}",
            "kind": "command_execution_evidence",
            "expected_binary": cmd["argv_preview"][0] if cmd["argv_preview"] else "",
            "expected_command": cmd["raw"],
            "required": True,
        })

    task_id = f"s2e_{hashlib.sha256(skill_md.encode('utf-8')).hexdigest()[:12]}"
    sandbox_task_spec = {
        "task_id": task_id,
        "title": title,
        "evolution_round": 1,
        "headings": headings,
        "workflow_steps": workflow_steps,
        "extracted_commands": extracted_commands,
        "acceptance_criteria": acceptance_criteria,
        "programmatic_rubric": rubric,
    }

    seed_task = params.get("seed_task")
    if seed_task is not None and not isinstance(seed_task, dict):
        raise ValueError("Parameter 'seed_task' must be a JSON object")
    active_seed = dict(sandbox_task_spec)
    if seed_task:
        active_seed.update(seed_task)
    seed_round = int(active_seed.get("evolution_round", 1))

    failure_trace = params.get("failure_trace")
    if failure_trace is None:
        failure_trace = {
            "missed_operation": "db snapshot create --tag pre_mig",
            "reached_state": {"step_completed": 1, "pending_migrations": 2, "snapshot_created": False},
            "internal_debug_hint": "agent skipped step 2 before running migrate up",
        }
    elif not isinstance(failure_trace, dict):
        raise ValueError("Parameter 'failure_trace' must be a JSON object")

    missed_op = str(failure_trace.get("missed_operation", "")).strip()
    reached_state = failure_trace.get("reached_state", {})
    if not missed_op:
        raise ValueError("failure_trace requires non-empty string 'missed_operation'")
    if not isinstance(reached_state, dict):
        raise ValueError("failure_trace.reached_state must be a JSON object")

    # Round-2 Skill Grafting: injects mandatory checkpoint forcing the missed operation
    skill_grafted_task = {
        "task_id": f"{task_id}_r{seed_round + 1}_skill_graft",
        "parent_task_id": active_seed["task_id"],
        "graft_kind": "skill_grafting",
        "evolution_round": seed_round + 1,
        "title": f"{title} [Skill Graft: Enforce Prerequisite]",
        "mandatory_operation": missed_op,
        "workflow_steps": [
            *workflow_steps,
            {
                "step_index": len(workflow_steps) + 1,
                "section": "Grafted Prerequisite Gate",
                "instruction": f"Verify mandatory execution artifact for `{missed_op}` prior to completion.",
            },
        ],
        "negative_control_check": f"Skipping `{missed_op}` must cause verifier assertion failure.",
    }

    # Round-2 State Grafting: starts sandbox directly from intermediate reached_state
    step_cursor = int(reached_state.get("step_completed", 1)) if type(reached_state.get("step_completed")) is int else 1
    remaining_steps = [s for s in workflow_steps if s["step_index"] > step_cursor]
    state_grafted_task = {
        "task_id": f"{task_id}_r{seed_round + 1}_state_graft",
        "parent_task_id": active_seed["task_id"],
        "graft_kind": "state_grafting",
        "evolution_round": seed_round + 1,
        "title": f"{title} [State Graft: Resume Frontier]",
        "initial_sandbox_state": dict(reached_state),
        "resumed_from_step": step_cursor,
        "remaining_workflow_steps": remaining_steps if remaining_steps else workflow_steps,
    }

    # Blind verifier checklist derived STRICTLY from public specs (zero private failure-trace leakage)
    private_hint = str(failure_trace.get("internal_debug_hint", "")).strip()
    blind_checks = [
        {
            "check_id": f"blind_{idx + 1:02d}",
            "source": "public_acceptance_spec",
            "clause": clause,
        }
        for idx, clause in enumerate(acceptance_criteria)
    ]
    if not blind_checks:
        blind_checks = [
            {
                "check_id": f"blind_{idx + 1:02d}",
                "source": "public_workflow_step",
                "clause": st["instruction"],
            }
            for idx, st in enumerate(workflow_steps)
        ]
    blind_text = " ".join(c["clause"] for c in blind_checks)
    leakage_free = (not private_hint) or (private_hint not in blind_text)

    return {
        "sandbox_task_spec": sandbox_task_spec,
        "evolved_tasks": {
            "skill_grafting": skill_grafted_task,
            "state_grafting": state_grafted_task,
        },
        "blind_verifier_checklist": {
            "derived_from": "public_specs_only",
            "leakage_free": leakage_free,
            "check_count": len(blind_checks),
            "checks": blind_checks,
        },
    }


# =============================================================================
# Action 2: Web2LongTraj (AnchorStretch + ArtifactStitch)
# =============================================================================


def _default_episodes() -> list[dict[str, Any]]:
    return [
        {
            "id": "ep_auth",
            "premise": "Workspace API key scope is read-only for staging.",
            "steps": [
                {"action": "read_policy_doc", "tokens": 180, "depends_on_premise": False},
                {"action": "extract_scope_rule", "tokens": 220, "depends_on_premise": False},
                {"action": "verify_staging_endpoint", "tokens": 240, "depends_on_premise": True},
            ],
            "produced_artifacts": ["staging_manifest.json"],
            "consumed_artifacts": [],
            "artifacts": ["staging_manifest.json"],
            "tokens": 640,
        },
        {
            "id": "ep_schema",
            "premise": "Schema v2 requires nullable timestamp column.",
            "steps": [
                {"action": "load_manifest", "tokens": 300, "depends_on_premise": False},
                {"action": "emit_migration_sql", "tokens": 350, "depends_on_premise": True},
            ],
            "produced_artifacts": ["migration_v2.sql"],
            "consumed_artifacts": ["staging_manifest.json"],
            "artifacts": ["staging_manifest.json", "migration_v2.sql"],
            "tokens": 650,
        },
        {
            "id": "ep_bench",
            "premise": "Latency SLA is under 50ms p95.",
            "steps": [
                {"action": "apply_sql_dryrun", "tokens": 410, "depends_on_premise": False},
                {"action": "benchmark_queries", "tokens": 490, "depends_on_premise": True},
            ],
            "produced_artifacts": ["bench_report.json"],
            "consumed_artifacts": ["migration_v2.sql"],
            "artifacts": ["migration_v2.sql", "bench_report.json"],
            "tokens": 900,
        },
        {
            "id": "ep_distractor_a",
            "premise": "Check static docs formatting.",
            "steps": [{"action": "lint_markdown", "tokens": 1200, "depends_on_premise": False}],
            "produced_artifacts": ["docs_lint.log"],
            "consumed_artifacts": [],
            "artifacts": ["docs_lint.log"],
            "tokens": 1200,
        },
        {
            "id": "ep_distractor_b",
            "premise": "Audit icon asset sizes.",
            "steps": [{"action": "check_svg_sizes", "tokens": 1400, "depends_on_premise": False}],
            "produced_artifacts": ["asset_audit.log"],
            "consumed_artifacts": [],
            "artifacts": ["asset_audit.log"],
            "tokens": 1400,
        },
    ]


def _synthesize_web2longtraj(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"episodes", "target_tokens", "anchor_episode_id"}
    _check_allowed_keys(params, allowed, "synthesize_web2longtraj")

    raw_eps = params.get("episodes", _default_episodes())
    if not isinstance(raw_eps, list) or len(raw_eps) < 2:
        raise ValueError("Parameter 'episodes' must be a list of at least 2 episode objects")
    target_tokens = _get_int(params, "target_tokens", 4096, min_val=128, max_val=2_000_000)
    anchor_id = params.get("anchor_episode_id")
    if anchor_id is not None and type(anchor_id) is not str:
        raise ValueError("Parameter 'anchor_episode_id' must be a string")

    episodes: list[dict[str, Any]] = []
    ep_by_id: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(raw_eps):
        if not isinstance(raw, dict):
            raise ValueError(f"episodes[{idx}] must be an object")
        eid = raw.get("id")
        if type(eid) is not str or not eid.strip() or eid in ep_by_id:
            raise ValueError(f"episodes[{idx}] requires a unique non-empty string 'id'")
        premise = str(raw.get("premise", "")).strip()
        steps_raw = raw.get("steps", [])
        if not isinstance(steps_raw, list) or not steps_raw:
            raise ValueError(f"episodes[{idx}].steps must be a non-empty list")
        tok_total = raw.get("tokens")
        if type(tok_total) is not int or tok_total <= 0:
            raise ValueError(f"episodes[{idx}].tokens must be a positive integer")
        norm_steps: list[dict[str, Any]] = []
        default_step_tok = max(1, tok_total // len(steps_raw))
        for s_i, st in enumerate(steps_raw):
            if isinstance(st, str):
                norm_steps.append({
                    "action": st,
                    "tokens": default_step_tok,
                    "depends_on_premise": s_i == len(steps_raw) - 1 and len(steps_raw) > 1,
                })
            elif isinstance(st, dict):
                st_tok = st.get("tokens", default_step_tok)
                if type(st_tok) is not int or st_tok <= 0:
                    raise ValueError(f"episodes[{idx}].steps[{s_i}].tokens must be a positive integer")
                norm_steps.append({
                    "action": str(st.get("action", f"step_{s_i}")),
                    "tokens": st_tok,
                    "depends_on_premise": bool(st.get("depends_on_premise", False)),
                })
            else:
                raise ValueError(f"episodes[{idx}].steps[{s_i}] must be a string or object")

        arts = [str(a) for a in raw.get("artifacts", []) if isinstance(a, str)]
        prod = [str(a) for a in raw.get("produced_artifacts", []) if isinstance(a, str)]
        cons = [str(a) for a in raw.get("consumed_artifacts", []) if isinstance(a, str)]
        ep_obj = {
            "id": eid,
            "index": idx,
            "premise": premise,
            "steps": norm_steps,
            "artifacts": arts,
            "produced_artifacts": prod,
            "consumed_artifacts": cons,
            "tokens": tok_total,
        }
        episodes.append(ep_obj)
        ep_by_id[eid] = ep_obj

    # 1. AnchorStretch
    anchor: dict[str, Any] | None = None
    if anchor_id is not None:
        if anchor_id not in ep_by_id:
            raise ValueError(f"Unknown anchor_episode_id {anchor_id!r}")
        anchor = ep_by_id[anchor_id]
    else:
        for ep in episodes:
            if len(ep["steps"]) >= 2 and any(s["depends_on_premise"] for s in ep["steps"][1:]):
                anchor = ep
                break
        if anchor is None:
            anchor = max(episodes, key=lambda e: len(e["steps"]))

    dep_idx = next(
        (i for i in range(1, len(anchor["steps"])) if anchor["steps"][i]["depends_on_premise"]),
        max(1, len(anchor["steps"]) - 1),
    )
    prefix_steps = anchor["steps"][:dep_idx]
    suffix_steps = anchor["steps"][dep_idx:]
    distractor_pool = [e for e in episodes if e["id"] != anchor["id"]]
    if not distractor_pool:
        raise ValueError("AnchorStretch requires at least one distractor episode")

    prefix_tokens = sum(s["tokens"] for s in prefix_steps)
    suffix_tokens = sum(s["tokens"] for s in suffix_steps)
    premise_offset = 0
    inserted_distractors: list[dict[str, Any]] = []
    distractor_tokens = 0
    cursor = 0
    while (prefix_tokens + distractor_tokens) < target_tokens and len(inserted_distractors) < 256:
        d_ep = distractor_pool[cursor % len(distractor_pool)]
        inst_id = f"{d_ep['id']}#d{cursor + 1:03d}"
        inserted_distractors.append({
            "instance_id": inst_id,
            "source_episode_id": d_ep["id"],
            "tokens": d_ep["tokens"],
            "offset_tokens": prefix_tokens + distractor_tokens,
        })
        distractor_tokens += d_ep["tokens"]
        cursor += 1

    dependent_offset = prefix_tokens + distractor_tokens
    achieved_distance = dependent_offset - premise_offset

    anchor_stretch = {
        "anchor_episode_id": anchor["id"],
        "premise": anchor["premise"],
        "split_before_step_index": dep_idx,
        "dependent_step_action": suffix_steps[0]["action"] if suffix_steps else "",
        "target_tokens": target_tokens,
        "premise_token_offset": premise_offset,
        "dependent_token_offset": dependent_offset,
        "achieved_dependency_distance_tokens": achieved_distance,
        "total_stretched_tokens": dependent_offset + suffix_tokens,
        "inserted_distractor_count": len(inserted_distractors),
        "inserted_distractors": inserted_distractors,
        "meets_target_distance": achieved_distance >= target_tokens,
    }

    # 2. ArtifactStitch: build compatibility DAG & find longest lineage-verified multi-task chain
    adj: dict[str, list[tuple[str, list[str]]]] = {e["id"]: [] for e in episodes}
    edge_records: list[dict[str, Any]] = []
    for u in episodes:
        u_prod = set(u["produced_artifacts"]) if u["produced_artifacts"] else set(u["artifacts"])
        for v in episodes:
            if u["id"] == v["id"]:
                continue
            if u["produced_artifacts"] or v["consumed_artifacts"]:
                v_cons = set(v["consumed_artifacts"])
                shared = sorted(u_prod & v_cons)
            else:
                # Order-respecting DAG edges on generic shared artifacts to guarantee acyclicity
                if u["index"] >= v["index"]:
                    continue
                shared = sorted(set(u["artifacts"]) & set(v["artifacts"]))
            if shared:
                adj[u["id"]].append((v["id"], shared))
                edge_records.append({"from": u["id"], "to": v["id"], "shared_artifacts": shared})

    # Longest acyclic path (DFS with path-visited guard handles both pure DAGs and cycles safely)
    best_path: list[str] = []
    best_score: tuple[int, int] = (0, 0)  # (chain_length, total_tokens)

    def dfs(node_id: str, path: list[str], tok_sum: int) -> None:
        nonlocal best_path, best_score
        score = (len(path), tok_sum)
        if score > best_score:
            best_score = score
            best_path = list(path)
        for nxt_id, _ in adj[node_id]:
            if nxt_id not in path:
                dfs(nxt_id, path + [nxt_id], tok_sum + ep_by_id[nxt_id]["tokens"])

    for ep in episodes:
        dfs(ep["id"], [ep["id"]], ep["tokens"])

    lineage_transitions: list[dict[str, Any]] = []
    available_artifacts: set[str] = set()
    lineage_verified = True
    for step_i, eid in enumerate(best_path):
        ep = ep_by_id[eid]
        if step_i > 0:
            prev_id = best_path[step_i - 1]
            shared = next((sh for nid, sh in adj[prev_id] if nid == eid), [])
            if not shared or not set(shared).issubset(available_artifacts):
                lineage_verified = False
            lineage_transitions.append({
                "from": prev_id,
                "to": eid,
                "shared_artifacts": shared,
                "verified": bool(shared) and set(shared).issubset(available_artifacts),
            })
        produced_now = set(ep["produced_artifacts"]) if ep["produced_artifacts"] else set(ep["artifacts"])
        available_artifacts.update(produced_now)

    artifact_stitch = {
        "graph_node_count": len(episodes),
        "graph_edge_count": len(edge_records),
        "compatibility_edges": edge_records,
        "stitched_chain_ids": best_path,
        "stitched_chain_length": len(best_path),
        "stitched_total_tokens": sum(ep_by_id[eid]["tokens"] for eid in best_path),
        "lineage_transitions": lineage_transitions,
        "lineage_verified": lineage_verified and len(best_path) >= 1,
    }

    return {
        "anchor_stretch": anchor_stretch,
        "artifact_stitch": artifact_stitch,
    }


# =============================================================================
# Action 3: Meta FAIR e-means (EMeans) vs Deterministic Lloyd K-Means
# =============================================================================


def _kmeans_plus_plus_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centroids = np.empty((k, x.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centroids[0] = x[first_idx]
    closest_sq = np.sum((x - centroids[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total = float(np.sum(closest_sq))
        if total <= 1e-18:
            nxt = int(rng.integers(0, n))
        else:
            probs = closest_sq / total
            nxt = int(rng.choice(n, p=probs))
        centroids[c_idx] = x[nxt]
        dist_sq = np.sum((x - centroids[c_idx]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq)
    return centroids


def _assign_and_inertia(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, float]:
    dists_sq = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists_sq, axis=1)
    inertia = float(np.sum(dists_sq[np.arange(x.shape[0]), labels]))
    return labels, inertia


def _silhouette_score(x: np.ndarray, labels: np.ndarray, k: int) -> float:
    n = x.shape[0]
    if n <= k or len(set(labels.tolist())) < 2:
        return 0.0
    # Pairwise Euclidean distance matrix (bounded to N <= 1024; sample deterministically if larger)
    if n > 1024:
        step = max(1, n // 1024)
        x_eval = x[::step]
        l_eval = labels[::step]
    else:
        x_eval = x
        l_eval = labels
    m = x_eval.shape[0]
    diff = x_eval[:, None, :] - x_eval[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=2))

    scores = np.zeros(m, dtype=np.float64)
    unique_labels = np.unique(l_eval)
    for i in range(m):
        ci = l_eval[i]
        same_mask = l_eval == ci
        same_cnt = int(np.sum(same_mask))
        a_i = float(np.sum(dmat[i, same_mask]) / max(same_cnt - 1, 1)) if same_cnt > 1 else 0.0
        b_i = float("inf")
        for cj in unique_labels:
            if cj == ci:
                continue
            other_mask = l_eval == cj
            mean_d = float(np.mean(dmat[i, other_mask]))
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0
    return float(np.mean(scores))


def _default_clusters_dataset(seed: int = 42) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    centers = np.array([[-5.0, -5.0, 0.0], [5.0, -4.0, 3.0], [0.0, 6.0, -3.0]], dtype=np.float64)
    pts = np.vstack([rng.normal(loc=c, scale=0.65, size=(60, 3)) for c in centers])
    return pts.tolist()


def _run_meta_emeans_clustering(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"X", "k", "batch_size", "epochs", "alpha", "c_lr", "beta_decay", "lloyd_max_iter", "seed"}
    _check_allowed_keys(params, allowed, "run_meta_emeans_clustering")

    raw_x = params.get("X", _default_clusters_dataset(42))
    if not isinstance(raw_x, list) or len(raw_x) < 4:
        raise ValueError("Parameter 'X' must be a 2D list of at least 4 finite vectors")
    dim = None
    for idx, row in enumerate(raw_x):
        if not isinstance(row, list) or not row:
            raise ValueError(f"X[{idx}] must be a non-empty numeric list")
        if dim is None:
            dim = len(row)
        elif len(row) != dim:
            raise ValueError(f"X[{idx}] dimension {len(row)} does not match expected {dim}")
        if any(type(v) not in (int, float) for v in row):
            raise ValueError(f"X[{idx}] entries must be numeric")

    x = np.array(raw_x, dtype=np.float64)
    n, d = x.shape
    k = _get_int(params, "k", min(3, n), min_val=2, max_val=min(64, n))
    batch_size = _get_int(params, "batch_size", min(32, n), min_val=1, max_val=n)
    epochs = _get_int(params, "epochs", 25, min_val=1, max_val=500)
    alpha = _get_float(params, "alpha", 0.5, strictly_positive=True, max_val=1.5)
    c_lr = _get_float(params, "c_lr", 0.85, strictly_positive=True, max_val=5.0)
    beta_decay = _get_float(params, "beta_decay", 0.04, min_val=0.0, max_val=2.0)
    lloyd_max_iter = _get_int(params, "lloyd_max_iter", 100, min_val=1, max_val=500)
    seed = _get_int(params, "seed", 42, min_val=0, max_val=2**31 - 1)

    rng = np.random.default_rng(seed)
    init_centroids = _kmeans_plus_plus_init(x, k, rng)

    # 1. Meta FAIR e-means (EMeans): EMA mini-batch K-means with scaling-law LR
    t0 = time.perf_counter()
    c_em = init_centroids.copy()
    step_t = 0
    eta_values: list[float] = []
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = x[perm[start:start + batch_size]]
            b_eff = batch.shape[0]
            eta_t = min(1.0, c_lr * ((b_eff / float(n)) ** alpha) / (1.0 + beta_decay * step_t))
            eta_values.append(eta_t)
            b_dists = np.sum((batch[:, None, :] - c_em[None, :, :]) ** 2, axis=2)
            b_labels = np.argmin(b_dists, axis=1)
            for j in range(k):
                mask = b_labels == j
                if np.any(mask):
                    mu_j = np.mean(batch[mask], axis=0)
                    c_em[j] = (1.0 - eta_t) * c_em[j] + eta_t * mu_j
            step_t += 1
    emeans_ms = (time.perf_counter() - t0) * 1000.0
    em_labels, em_inertia = _assign_and_inertia(x, c_em)
    em_sil = _silhouette_score(x, em_labels, k)

    # 2. Deterministic Lloyd K-means from exact same initial centroids
    t1 = time.perf_counter()
    c_ll = init_centroids.copy()
    ll_iters = 0
    for it in range(1, lloyd_max_iter + 1):
        ll_iters = it
        ll_labels, _ = _assign_and_inertia(x, c_ll)
        c_new = c_ll.copy()
        for j in range(k):
            mask = ll_labels == j
            if np.any(mask):
                c_new[j] = np.mean(x[mask], axis=0)
        shift = float(np.max(np.linalg.norm(c_new - c_ll, axis=1)))
        c_ll = c_new
        if shift < 1e-9:
            break
    lloyd_ms = (time.perf_counter() - t1) * 1000.0
    ll_labels, ll_inertia = _assign_and_inertia(x, c_ll)
    ll_sil = _silhouette_score(x, ll_labels, k)

    rel_gap_pct = 100.0 * (em_inertia - ll_inertia) / max(ll_inertia, 1e-12)
    return {
        "n_samples": n,
        "n_features": d,
        "k": k,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr_formula": "eta_t = c_lr * (B / N)^alpha / (1 + beta_decay * t)",
        "lr_schedule": {
            "eta_start": round(eta_values[0], 6) if eta_values else 0.0,
            "eta_end": round(eta_values[-1], 6) if eta_values else 0.0,
            "total_steps": step_t,
        },
        "emeans": {
            "inertia": round(em_inertia, 6),
            "silhouette_score": round(em_sil, 6),
            "steps": step_t,
            "runtime_ms": round(emeans_ms, 4),
            "centroids": [[round(float(v), 6) for v in row] for row in c_em.tolist()],
        },
        "lloyd": {
            "inertia": round(ll_inertia, 6),
            "silhouette_score": round(ll_sil, 6),
            "iterations": ll_iters,
            "runtime_ms": round(lloyd_ms, 4),
            "centroids": [[round(float(v), 6) for v in row] for row in c_ll.tolist()],
        },
        "comparison": {
            "inertia_ratio": round(em_inertia / max(ll_inertia, 1e-12), 6),
            "relative_inertia_gap_pct": round(rel_gap_pct, 4),
            "silhouette_delta": round(em_sil - ll_sil, 6),
        },
    }


# =============================================================================
# Action 4: Linear-Gate O(n) Approximate QFT + Exact GF(p) Polynomial Factoring
# =============================================================================


def _apply_single_qubit_gate(u: np.ndarray, n: int, target: int, gate: np.ndarray) -> np.ndarray:
    """Left-multiply unitary U (2^n x 2^n) by 2x2 gate acting on MSB-indexed qubit `target`."""
    dim = 1 << n
    bit = 1 << (n - 1 - target)
    out = u.copy()
    g00, g01, g10, g11 = gate[0, 0], gate[0, 1], gate[1, 0], gate[1, 1]
    for idx in range(dim):
        if (idx & bit) == 0:
            j = idx | bit
            r0 = u[idx]
            r1 = u[j]
            out[idx] = g00 * r0 + g01 * r1
            out[j] = g10 * r0 + g11 * r1
    return out


def _apply_controlled_phase(u: np.ndarray, n: int, control: int, target: int, phase: complex) -> np.ndarray:
    c_bit = 1 << (n - 1 - control)
    t_bit = 1 << (n - 1 - target)
    mask = c_bit | t_bit
    out = u.copy()
    indices = np.arange(1 << n)
    hit = (indices & mask) == mask
    out[hit] *= phase
    return out


def _apply_bit_reversal(u: np.ndarray, n: int) -> np.ndarray:
    dim = 1 << n
    perm = np.zeros(dim, dtype=np.int64)
    for x in range(dim):
        rev = 0
        tmp = x
        for _ in range(n):
            rev = (rev << 1) | (tmp & 1)
            tmp >>= 1
        perm[x] = rev
    return u[perm, :]


def _build_qft_unitary(n_qubits: int, cutoff_m: int) -> tuple[np.ndarray, int, int, float]:
    dim = 1 << n_qubits
    u = np.eye(dim, dtype=np.complex128)
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

    cphase_gates = 0
    dropped_phase_sum = 0.0
    for j in range(n_qubits):
        u = _apply_single_qubit_gate(u, n_qubits, j, h_gate)
        for k in range(2, n_qubits - j + 1):
            theta = 2.0 * math.pi / float(1 << k)
            if k <= cutoff_m:
                phase = complex(math.cos(theta), math.sin(theta))
                u = _apply_controlled_phase(u, n_qubits, j + k - 1, j, phase)
                cphase_gates += 1
            else:
                dropped_phase_sum += abs(complex(math.cos(theta) - 1.0, math.sin(theta)))
    u = _apply_bit_reversal(u, n_qubits)
    swap_gates = n_qubits // 2
    total_gates = n_qubits + cphase_gates + swap_gates
    return u, cphase_gates, total_gates, dropped_phase_sum


# Exact GF(p)[x] Polynomial Arithmetic (ascending degree internally: coeffs[i] = coeff of x^i)

def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    if p in (2, 3):
        return True
    if p % 2 == 0 or p % 3 == 0:
        return False
    d = 5
    while d * d <= p:
        if p % d == 0 or p % (d + 2) == 0:
            return False
        d += 6
    return True


def _p_trim(a: list[int], p: int) -> list[int]:
    out = [c % p for c in a]
    while out and out[-1] == 0:
        out.pop()
    return out


def _p_deg(a: list[int]) -> int:
    return len(a) - 1


def _p_monic(a: list[int], p: int) -> list[int]:
    a = _p_trim(a, p)
    if not a:
        return []
    inv_lc = pow(a[-1], p - 2, p)
    return [(c * inv_lc) % p for c in a]


def _p_add(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    res = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return _p_trim(res, p)


def _p_sub(a: list[int], b: list[int], p: int) -> list[int]:
    n = max(len(a), len(b))
    res = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return _p_trim(res, p)


def _p_mul(a: list[int], b: list[int], p: int) -> list[int]:
    if not a or not b:
        return []
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj:
                res[i + j] = (res[i + j] + ai * bj) % p
    return _p_trim(res, p)


def _p_divmod(a: list[int], b: list[int], p: int) -> tuple[list[int], list[int]]:
    a = _p_trim(a, p)
    b = _p_trim(b, p)
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    db = len(b) - 1
    if len(a) - 1 < db:
        return [], a
    rem = list(a)
    q = [0] * (len(a) - db)
    inv_lb = pow(b[-1], p - 2, p)
    for k in range(len(a) - 1, db - 1, -1):
        coeff = rem[k] % p
        if coeff != 0:
            fac = (coeff * inv_lb) % p
            q[k - db] = fac
            for j in range(db + 1):
                rem[k - db + j] = (rem[k - db + j] - fac * b[j]) % p
    return _p_trim(q, p), _p_trim(rem, p)


def _p_mod(a: list[int], mod_poly: list[int], p: int) -> list[int]:
    _, r = _p_divmod(a, mod_poly, p)
    return r


def _p_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    a = _p_trim(a, p)
    b = _p_trim(b, p)
    while b:
        _, r = _p_divmod(a, b, p)
        a, b = b, r
    return _p_monic(a, p)


def _p_powmod(base: list[int], exp: int, mod_poly: list[int], p: int) -> list[int]:
    res = [1]
    b = _p_mod(base, mod_poly, p)
    e = exp
    while e > 0:
        if e & 1:
            res = _p_mod(_p_mul(res, b, p), mod_poly, p)
        b = _p_mod(_p_mul(b, b, p), mod_poly, p)
        e >>= 1
    return res


def _p_deriv(a: list[int], p: int) -> list[int]:
    if len(a) <= 1:
        return []
    return _p_trim([(i * a[i]) % p for i in range(1, len(a))], p)


def _p_square_free_factorization(f: list[int], p: int) -> list[tuple[list[int], int]]:
    """Yun/Musser square-free factorization in GF(p)[x] handling characteristic-p roots."""
    f = _p_monic(f, p)
    if _p_deg(f) <= 0:
        return []
    result: dict[tuple[int, ...], int] = {}

    def rec(poly: list[int], mult_scale: int) -> None:
        poly = _p_monic(poly, p)
        if _p_deg(poly) <= 0:
            return
        df = _p_deriv(poly, p)
        if not df:
            # poly(x) = g(x)^p
            root = [poly[i] for i in range(0, len(poly), p)]
            rec(root, mult_scale * p)
            return
        c = _p_gcd(poly, df, p)
        w, _ = _p_divmod(poly, c, p)
        i = 1
        while _p_deg(w) > 0:
            y = _p_gcd(w, c, p)
            fac, _ = _p_divmod(w, y, p)
            fac = _p_monic(fac, p)
            if _p_deg(fac) > 0:
                key = tuple(fac)
                result[key] = result.get(key, 0) + i * mult_scale
            w = y
            c, _ = _p_divmod(c, y, p)
            i += 1
        if _p_deg(c) > 0:
            root = [c[k] for k in range(0, len(c), p)]
            rec(root, mult_scale * p)

    rec(f, 1)
    return [(list(k), m) for k, m in sorted(result.items())]


def _p_distinct_degree_factorization(f: list[int], p: int) -> list[tuple[list[int], int]]:
    """Distinct-degree factorization of a monic square-free polynomial over GF(p)."""
    f = _p_monic(f, p)
    factors: list[tuple[list[int], int]] = []
    h = [0, 1]  # x
    i = 1
    while _p_deg(f) >= 2 * i:
        h = _p_powmod(h, p, f, p)
        g = _p_gcd(_p_sub(h, [0, 1], p), f, p)
        if _p_deg(g) > 0:
            factors.append((g, i))
            f, _ = _p_divmod(f, g, p)
            f = _p_monic(f, p)
            h = _p_mod(h, f, p) if _p_deg(f) > 0 else []
        i += 1
    if _p_deg(f) > 0:
        factors.append((f, _p_deg(f)))
    return factors


def _p_equal_degree_factorization(g: list[int], d: int, p: int) -> list[list[int]]:
    """Deterministic Cantor-Zassenhaus (odd p) / Frobenius-trace (p=2) splitting."""
    g = _p_monic(g, p)
    if _p_deg(g) == d:
        return [g]
    queue: list[list[int]] = [g]
    irreducibles: list[list[int]] = []
    # Deterministic LCG state for reproducible splitting across runs
    lcg_state = (1337 * p + 97 * d + 17) & 0x7FFFFFFF

    def next_rand_mod(mod_v: int) -> int:
        nonlocal lcg_state
        lcg_state = (1103515245 * lcg_state + 12345) & 0x7FFFFFFF
        return lcg_state % mod_v

    while queue:
        cur = queue.pop()
        deg_cur = _p_deg(cur)
        if deg_cur == d:
            irreducibles.append(_p_monic(cur, p))
            continue

        split_found = False
        for attempt in range(1, 400):
            # Deterministic candidate polynomial a(x) of degree in [1, deg_cur - 1]
            if attempt <= deg_cur:
                a = [0] * attempt + [1]
                a[0] = attempt % p
            else:
                deg_a = 1 + (next_rand_mod(max(1, deg_cur - 1)))
                a = [next_rand_mod(p) for _ in range(deg_a)] + [1]
            a = _p_trim(a, p)
            if _p_deg(a) <= 0:
                continue

            g1 = _p_gcd(a, cur, p)
            if 0 < _p_deg(g1) < deg_cur:
                q_poly, _ = _p_divmod(cur, g1, p)
                queue.append(_p_monic(g1, p))
                queue.append(_p_monic(q_poly, p))
                split_found = True
                break

            if p == 2:
                # Trace polynomial Tr_d(a) = sum_{j=0}^{d-1} a^(2^j) mod cur
                tr = list(a)
                sq = list(a)
                for _ in range(1, d):
                    sq = _p_mod(_p_mul(sq, sq, p), cur, p)
                    tr = _p_add(tr, sq, p)
                g1 = _p_gcd(tr, cur, p)
            else:
                exp = (pow(p, d) - 1) // 2
                b = _p_sub(_p_powmod(a, exp, cur, p), [1], p)
                g1 = _p_gcd(b, cur, p)

            if 0 < _p_deg(g1) < deg_cur:
                q_poly, _ = _p_divmod(cur, g1, p)
                queue.append(_p_monic(g1, p))
                queue.append(_p_monic(q_poly, p))
                split_found = True
                break

        if not split_found:
            raise ValueError("Equal-degree factorization failed to split polynomial")

    irreducibles.sort(key=lambda poly: (len(poly), poly[::-1]))
    return irreducibles


def _rabin_is_irreducible(f: list[int], p: int) -> bool:
    f = _p_monic(f, p)
    d = _p_deg(f)
    if d <= 0:
        return False
    if d == 1:
        return True
    # Distinct prime divisors of d
    primes: list[int] = []
    tmp = d
    q = 2
    while q * q <= tmp:
        if tmp % q == 0:
            primes.append(q)
            while tmp % q == 0:
                tmp //= q
        q += 1
    if tmp > 1:
        primes.append(tmp)

    x_poly = [0, 1]
    if _p_powmod(x_poly, pow(p, d), f, p) != x_poly:
        return False
    for pr in primes:
        h = _p_sub(_p_powmod(x_poly, pow(p, d // pr), f, p), x_poly, p)
        if _p_deg(_p_gcd(h, f, p)) > 0:
            return False
    return True


def _factor_gf_p(coeffs_desc: list[int], p: int) -> dict[str, Any]:
    if not _is_prime(p) or not (2 <= p <= 10007):
        raise ValueError("Parameter 'prime_p' must be a prime integer in [2, 10007]")
    # Convert descending [a_d, ..., a_0] -> ascending [a_0, ..., a_d]
    asc = _p_trim([int(c) % p for c in reversed(coeffs_desc)], p)
    if _p_deg(asc) < 1:
        raise ValueError("Polynomial mod p must have degree >= 1")

    leading_coeff = asc[-1]
    monic_f = _p_monic(asc, p)
    sqf_parts = _p_square_free_factorization(monic_f, p)

    factor_mults: dict[tuple[int, ...], int] = {}
    for sqf_poly, mult in sqf_parts:
        for ddf_poly, deg_d in _p_distinct_degree_factorization(sqf_poly, p):
            for irred in _p_equal_degree_factorization(ddf_poly, deg_d, p):
                key = tuple(irred)
                factor_mults[key] = factor_mults.get(key, 0) + mult

    # Exact product check mod p + Rabin irreducibility check on every factor
    reconstructed = [leading_coeff]
    factors_out: list[dict[str, Any]] = []
    all_irred = True
    for poly_asc_t, mult in sorted(factor_mults.items(), key=lambda kv: (len(kv[0]), kv[0][::-1])):
        poly_asc = list(poly_asc_t)
        irred_ok = _rabin_is_irreducible(poly_asc, p)
        if not irred_ok:
            all_irred = False
        for _ in range(mult):
            reconstructed = _p_mul(reconstructed, poly_asc, p)
        factors_out.append({
            "coeffs_desc": list(reversed(poly_asc)),
            "degree": _p_deg(poly_asc),
            "multiplicity": mult,
            "irreducible_verified": irred_ok,
        })

    reconstructed = _p_trim(reconstructed, p)
    product_matches = reconstructed == asc
    return {
        "prime_p": p,
        "input_reduced_desc": list(reversed(asc)),
        "degree": _p_deg(asc),
        "leading_coeff": leading_coeff,
        "distinct_factor_count": len(factors_out),
        "total_factor_multiplicity": sum(f["multiplicity"] for f in factors_out),
        "factors": factors_out,
        "reconstructed_desc": list(reversed(reconstructed)),
        "product_matches_input": product_matches,
        "all_factors_irreducible": all_irred,
    }


def _verify_linear_qft_and_gf_factor(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"n_qubits", "precision_m", "prime_p", "poly_coeffs", "ascending"}
    _check_allowed_keys(params, allowed, "verify_linear_qft_and_gf_factor")

    n_qubits = _get_int(params, "n_qubits", 5, min_val=2, max_val=7)
    precision_m = _get_int(params, "precision_m", min(3, n_qubits), min_val=1, max_val=n_qubits)
    prime_p = _get_int(params, "prime_p", 7, min_val=2, max_val=10007)
    ascending = params.get("ascending", False)
    if type(ascending) is not bool:
        raise ValueError("Parameter 'ascending' must be a boolean")

    # Default polynomial over GF(7): (x - 1)^2 * (x^2 + 1) = x^4 - 2x^3 + 2x^2 - 2x + 1 = [1, 5, 2, 5, 1] mod 7
    raw_poly = params.get("poly_coeffs", [1, 5, 2, 5, 1])
    if not isinstance(raw_poly, list) or len(raw_poly) < 2 or len(raw_poly) > 48:
        raise ValueError("Parameter 'poly_coeffs' must be a list of 2 to 48 integer coefficients")
    if any(type(c) is not int for c in raw_poly):
        raise ValueError("Parameter 'poly_coeffs' entries must be integers")
    poly_desc = list(reversed(raw_poly)) if ascending else list(raw_poly)

    # 1. Exact vs O(n) Truncated Approximate QFT
    dim = 1 << n_qubits
    u_exact, exact_cphase, exact_total, _ = _build_qft_unitary(n_qubits, n_qubits)
    u_approx, approx_cphase, approx_total, exact_phase_bound = _build_qft_unitary(n_qubits, precision_m)

    # Cross-verify u_exact against closed-form textbook DFT matrix
    idx_vec = np.arange(dim, dtype=np.float64)
    dft_ref = np.exp(2j * math.pi * np.outer(idx_vec, idx_vec) / float(dim)) / math.sqrt(float(dim))
    dft_err = float(np.linalg.norm(u_exact - dft_ref, ord="fro"))

    eye = np.eye(dim, dtype=np.complex128)
    exact_unitary_err = float(np.linalg.norm(u_exact.conj().T @ u_exact - eye, ord="fro"))
    approx_unitary_err = float(np.linalg.norm(u_approx.conj().T @ u_approx - eye, ord="fro"))

    fidelity = float(abs(np.trace(u_exact.conj().T @ u_approx)) / float(dim))
    svals = np.linalg.svd(u_exact - u_approx, compute_uv=False)
    op_norm_err = float(svals[0]) if len(svals) > 0 else 0.0
    asymptotic_bound = (2.0 * math.pi * n_qubits) / float(1 << precision_m)
    gate_reduction_ratio = (
        (exact_cphase - approx_cphase) / float(exact_cphase) if exact_cphase > 0 else 0.0
    )

    # Scaling projection for large n=64 at same precision cutoff m
    n_proj = 64
    proj_exact_cphase = n_proj * (n_proj - 1) // 2
    proj_approx_cphase = sum(min(precision_m - 1, n_proj - 1 - j) for j in range(n_proj))

    qft_report = {
        "n_qubits": n_qubits,
        "hilbert_dim": dim,
        "precision_m": precision_m,
        "exact_dft_frobenius_error": dft_err,
        "exact_unitarity_error": exact_unitary_err,
        "approx_unitarity_error": approx_unitary_err,
        "unitary_fidelity": round(fidelity, 10),
        "operator_norm_error": round(op_norm_err, 10),
        "exact_phase_sum_upper_bound": round(exact_phase_bound, 10),
        "asymptotic_upper_bound_2pi_n_2m": round(asymptotic_bound, 10),
        "within_error_bound": op_norm_err <= exact_phase_bound + 1e-10,
        "exact_cphase_gates": exact_cphase,
        "approx_cphase_gates": approx_cphase,
        "exact_total_gates": exact_total,
        "approx_total_gates": approx_total,
        "cphase_gate_reduction_ratio": round(gate_reduction_ratio, 6),
        "n64_cphase_reduction_ratio": round((proj_exact_cphase - proj_approx_cphase) / float(proj_exact_cphase), 6),
    }

    # 2. Exact Deterministic GF(p) Polynomial Factorization
    gf_report = _factor_gf_p(poly_desc, prime_p)

    return {
        "linear_qft": qft_report,
        "gf_p_factorization": gf_report,
    }


# =============================================================================
# Action 5: 2PL Item Response Theory (IRT) & Log-Compute Scaling Ladder
# =============================================================================


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _default_irt_inputs() -> tuple[list[list[int]], list[str], list[float]]:
    rng = np.random.default_rng(2026)
    true_theta = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    true_b = np.linspace(-2.2, 2.2, 40)
    true_a = np.linspace(0.9, 1.8, 40)
    probs = _sigmoid(true_a[None, :] * (true_theta[:, None] - true_b[None, :]))
    resp = (rng.random(probs.shape) < probs).astype(int).tolist()
    names = ["model_1e20", "model_1e21", "model_1e22", "model_1e23", "model_1e24"]
    budgets = [1e20, 1e21, 1e22, 1e23, 1e24]
    return resp, names, budgets


def _estimate_irt_scaling_ladder(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"response_matrix", "model_names", "compute_budgets", "target_compute", "max_iter", "l2_reg"}
    _check_allowed_keys(params, allowed, "estimate_irt_scaling_ladder")

    if "response_matrix" in params:
        raw_r = params["response_matrix"]
        default_names = None
        default_budgets = None
    else:
        raw_r, default_names, default_budgets = _default_irt_inputs()

    if not isinstance(raw_r, list) or len(raw_r) < 2 or len(raw_r) > 256:
        raise ValueError("Parameter 'response_matrix' must have 2 to 256 model rows")
    n_items = None
    for i, row in enumerate(raw_r):
        if not isinstance(row, list) or len(row) < 3 or len(row) > 2048:
            raise ValueError(f"response_matrix[{i}] must have 3 to 2048 binary items")
        if n_items is None:
            n_items = len(row)
        elif len(row) != n_items:
            raise ValueError(f"response_matrix[{i}] length {len(row)} != expected {n_items}")
        for j, val in enumerate(row):
            if type(val) is not int or val not in (0, 1):
                raise ValueError(f"response_matrix[{i}][{j}] must be integer 0 or 1")

    r_mat = np.array(raw_r, dtype=np.float64)
    m_models, n_items = r_mat.shape

    raw_names = params.get("model_names", default_names)
    if raw_names is None:
        model_names = [f"model_{i}" for i in range(m_models)]
    else:
        if not isinstance(raw_names, list) or len(raw_names) != m_models or any(type(s) is not str for s in raw_names):
            raise ValueError("Parameter 'model_names' must be a list of M strings")
        model_names = list(raw_names)

    max_iter = _get_int(params, "max_iter", 80, min_val=10, max_val=500)
    l2_reg = _get_float(params, "l2_reg", 0.05, strictly_positive=True, max_val=5.0)

    # Regularized logit initialization
    m_rates = (np.sum(r_mat, axis=1) + 0.5) / (n_items + 1.0)
    theta = np.log(m_rates / (1.0 - m_rates))
    theta -= float(np.mean(theta))
    t_std = float(np.std(theta))
    if t_std > 1e-6:
        theta /= t_std

    i_rates = (np.sum(r_mat, axis=0) + 0.5) / (m_models + 1.0)
    b_item = -np.log(i_rates / (1.0 - i_rates))
    b_item = np.clip(b_item, -4.0, 4.0)
    a_item = np.ones(n_items, dtype=np.float64)

    # Alternating regularized Newton-Raphson (Joint MAP 2PL IRT)
    converged_iter = max_iter
    for it in range(1, max_iter + 1):
        max_delta = 0.0

        # Step A: Update model capabilities theta_i
        z = a_item[None, :] * (theta[:, None] - b_item[None, :])
        p = _sigmoid(z)
        w = p * (1.0 - p)
        g_t = np.sum((r_mat - p) * a_item[None, :], axis=1) - l2_reg * theta
        h_t = np.sum(w * (a_item[None, :] ** 2), axis=1) + l2_reg
        step_t = np.clip(g_t / h_t, -0.75, 0.75)
        theta = np.clip(theta + step_t, -6.0, 6.0)
        max_delta = max(max_delta, float(np.max(np.abs(step_t))))

        # Gauge-fix location and scale identifiability (preserving a*(theta - b) identically)
        mean_t = float(np.mean(theta))
        theta -= mean_t
        b_item -= mean_t
        std_t = float(np.std(theta))
        if std_t > 1e-6:
            theta /= std_t
            b_item /= std_t
            a_item = np.clip(a_item * std_t, 0.15, 6.0)

        # Step B: Joint 2x2 Gauss-Newton update for (a_j, b_j) per item
        z = a_item[None, :] * (theta[:, None] - b_item[None, :])
        p = _sigmoid(z)
        w = p * (1.0 - p)
        diff = theta[:, None] - b_item[None, :]
        resid = r_mat - p

        g_a = np.sum(resid * diff, axis=0) - l2_reg * (a_item - 1.0)
        g_b = np.sum(resid * (-a_item[None, :]), axis=0) - l2_reg * b_item

        h_aa = np.sum(w * (diff ** 2), axis=0) + l2_reg
        h_bb = np.sum(w * (a_item[None, :] ** 2), axis=0) + l2_reg
        h_ab = np.sum(-w * a_item[None, :] * diff, axis=0)
        det = np.maximum(h_aa * h_bb - h_ab * h_ab, 1e-9)

        step_a = np.clip((h_bb * g_a - h_ab * g_b) / det, -0.5, 0.5)
        step_b = np.clip((-h_ab * g_a + h_aa * g_b) / det, -0.75, 0.75)
        a_new = np.clip(a_item + step_a, 0.15, 6.0)
        b_new = np.clip(b_item + step_b, -6.0, 6.0)
        max_delta = max(
            max_delta,
            float(np.max(np.abs(a_new - a_item))),
            float(np.max(np.abs(b_new - b_item))),
        )
        a_item, b_item = a_new, b_new

        if max_delta < 1e-6:
            converged_iter = it
            break

    p_final = _sigmoid(a_item[None, :] * (theta[:, None] - b_item[None, :]))
    p_clip = np.clip(p_final, 1e-12, 1.0 - 1e-12)
    log_lik = float(np.sum(r_mat * np.log(p_clip) + (1.0 - r_mat) * np.log(1.0 - p_clip)))
    mean_nll = -log_lik / float(m_models * n_items)
    brier = float(np.mean((r_mat - p_final) ** 2))
    accuracy = float(np.mean((p_final >= 0.5) == (r_mat >= 0.5)))

    ranking = sorted(
        [
            {
                "model": model_names[i],
                "index": i,
                "theta": round(float(theta[i]), 6),
                "empirical_accuracy": round(float(np.mean(r_mat[i])), 6),
            }
            for i in range(m_models)
        ],
        key=lambda row: row["theta"],
        reverse=True,
    )

    # Optional Log-Compute Scaling Ladder Fit: theta(C) = alpha * log10(C) + beta
    raw_budgets = params.get("compute_budgets", default_budgets)
    scaling_ladder: dict[str, Any] | None = None
    if raw_budgets is not None:
        if not isinstance(raw_budgets, list) or len(raw_budgets) != m_models:
            raise ValueError("Parameter 'compute_budgets' must be a list of M positive numbers")
        if any(type(c) not in (int, float) or float(c) <= 0.0 for c in raw_budgets):
            raise ValueError("All 'compute_budgets' values must be > 0")
        c_arr = np.array([float(c) for c in raw_budgets], dtype=np.float64)
        x_log = np.log10(c_arr)
        x_var = float(np.var(x_log))
        if x_var <= 1e-12:
            raise ValueError("Parameter 'compute_budgets' must contain at least 2 distinct compute values")
        x_mean = float(np.mean(x_log))
        y_mean = float(np.mean(theta))
        alpha_slope = float(np.mean((x_log - x_mean) * (theta - y_mean)) / x_var)
        beta_int = y_mean - alpha_slope * x_mean
        y_pred = alpha_slope * x_log + beta_int
        ss_res = float(np.sum((theta - y_pred) ** 2))
        ss_tot = float(np.sum((theta - y_mean) ** 2))
        r_sq = 1.0 - (ss_res / max(ss_tot, 1e-12)) if ss_tot > 1e-12 else 1.0
        rmse = math.sqrt(ss_res / float(m_models))

        c_target = _get_float(params, "target_compute", float(np.max(c_arr)) * 10.0, strictly_positive=True)
        theta_target = alpha_slope * math.log10(c_target) + beta_int
        pred_acc_target = float(np.mean(_sigmoid(a_item * (theta_target - b_item))))
        scaling_ladder = {
            "formula": "theta(C) = alpha * log10(C) + beta",
            "alpha_slope_per_decade": round(alpha_slope, 6),
            "beta_intercept": round(beta_int, 6),
            "r_squared": round(r_sq, 6),
            "rmse_theta": round(rmse, 6),
            "target_compute": c_target,
            "predicted_theta_at_target": round(theta_target, 6),
            "predicted_expected_accuracy_at_target": round(pred_acc_target, 6),
        }

    return {
        "n_models": m_models,
        "n_items": n_items,
        "iterations": converged_iter,
        "model_thetas": [round(float(v), 6) for v in theta.tolist()],
        "item_difficulties_b": [round(float(v), 6) for v in b_item.tolist()],
        "item_discriminations_a": [round(float(v), 6) for v in a_item.tolist()],
        "model_ranking": ranking,
        "calibration": {
            "log_likelihood": round(log_lik, 6),
            "mean_nll": round(mean_nll, 6),
            "brier_score": round(brier, 6),
            "fit_accuracy": round(accuracy, 6),
        },
        "scaling_ladder": scaling_ladder,
    }


def run_self_cert() -> dict[str, Any]:
    # 1. Skill2Env + Recursive Task Evolution
    r_s2e = _compile_skill2env_and_graft({})

    # 2. Web2LongTraj AnchorStretch & ArtifactStitch
    r_traj = _synthesize_web2longtraj({"target_tokens": 4096})

    # 3. Meta FAIR e-means vs Lloyd on separated Gaussian clusters
    r_em = _run_meta_emeans_clustering({
        "X": _default_clusters_dataset(42),
        "k": 3,
        "batch_size": 30,
        "epochs": 30,
        "seed": 42,
    })

    # 4. Linear O(n) QFT + Exact GF(7), GF(11), GF(2) Factorization
    r_qft_gf7 = _verify_linear_qft_and_gf_factor({
        "n_qubits": 7,
        "precision_m": 5,
        "prime_p": 7,
        "poly_coeffs": [1, 5, 2, 5, 1],  # (x-1)^2 * (x^2+1) mod 7
    })
    # GF(11): (x+2)*(x+5)*(x^2+1) = (x^2+7x+10)*(x^2+1) = x^4 + 7x^3 + 11x^2 + 7x + 10 = [1, 7, 0, 7, 10] mod 11
    r_gf11 = _factor_gf_p([1, 7, 0, 7, 10], 11)
    # GF(2): x^4 + x^3 + x + 1 = (x+1)^2 * (x^2+x+1) mod 2 -> [1, 1, 0, 1, 1]
    r_gf2 = _factor_gf_p([1, 1, 0, 1, 1], 2)

    # 5. 2PL IRT + Log-Compute Scaling Ladder
    r_irt = _estimate_irt_scaling_ladder({})
    thetas = r_irt["model_thetas"]
    ordered_true = all(thetas[i] < thetas[i + 1] for i in range(len(thetas) - 1))

    checks = {
        "skill2env_and_grafting_blind": (
            len(r_s2e["sandbox_task_spec"]["programmatic_rubric"]) >= 5
            and r_s2e["evolved_tasks"]["skill_grafting"]["evolution_round"] == 2
            and r_s2e["evolved_tasks"]["state_grafting"]["evolution_round"] == 2
            and r_s2e["blind_verifier_checklist"]["leakage_free"] is True
        ),
        "web2longtraj_stretch_and_stitch": (
            r_traj["anchor_stretch"]["meets_target_distance"] is True
            and r_traj["anchor_stretch"]["achieved_dependency_distance_tokens"] >= 4096
            and r_traj["artifact_stitch"]["stitched_chain_length"] == 3
            and r_traj["artifact_stitch"]["lineage_verified"] is True
        ),
        "meta_emeans_within_5pct_of_lloyd": (
            abs(r_em["comparison"]["relative_inertia_gap_pct"]) <= 5.0
            and r_em["emeans"]["silhouette_score"] > 0.65
        ),
        "linear_qft_high_fidelity_and_gate_savings": (
            r_qft_gf7["linear_qft"]["exact_dft_frobenius_error"] < 1e-11
            and r_qft_gf7["linear_qft"]["unitary_fidelity"] > 0.99
            and r_qft_gf7["linear_qft"]["within_error_bound"] is True
            and r_qft_gf7["linear_qft"]["approx_cphase_gates"] < r_qft_gf7["linear_qft"]["exact_cphase_gates"]
        ),
        "gf_p_factorization_exact_gf7_gf11_gf2": (
            r_qft_gf7["gf_p_factorization"]["product_matches_input"] is True
            and r_qft_gf7["gf_p_factorization"]["all_factors_irreducible"] is True
            and r_qft_gf7["gf_p_factorization"]["distinct_factor_count"] == 2
            and r_gf11["product_matches_input"] is True
            and r_gf11["all_factors_irreducible"] is True
            and r_gf11["distinct_factor_count"] == 3
            and r_gf2["product_matches_input"] is True
            and r_gf2["all_factors_irreducible"] is True
            and r_gf2["distinct_factor_count"] == 2
        ),
        "irt_2pl_recovers_ordering_and_scaling": (
            ordered_true
            and r_irt["calibration"]["brier_score"] < 0.22
            and r_irt["scaling_ladder"] is not None
            and r_irt["scaling_ladder"]["alpha_slope_per_decade"] > 0.0
            and r_irt["scaling_ladder"]["r_squared"] > 0.90
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "anchor_stretch_distance_tokens": r_traj["anchor_stretch"]["achieved_dependency_distance_tokens"],
            "artifact_stitch_chain": r_traj["artifact_stitch"]["stitched_chain_ids"],
            "emeans_relative_gap_pct": r_em["comparison"]["relative_inertia_gap_pct"],
            "qft_n7_m5_fidelity": r_qft_gf7["linear_qft"]["unitary_fidelity"],
            "gf11_factor_count": r_gf11["distinct_factor_count"],
            "irt_thetas": thetas,
            "irt_scaling_r_squared": r_irt["scaling_ladder"]["r_squared"],
        },
    }


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Skill2Env & recursive task grafting, Web2LongTraj AnchorStretch/ArtifactStitch, "
            "Meta FAIR e-means vs Lloyd clustering, O(n) QFT & exact GF(p) factoring, and 2PL IRT scaling ladder."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter object (empty object {} for self_cert).",
                },
            },
        },
    },
}


def _execute(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    _validate_finite_json(params)
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "compile_skill2env_and_graft":
        return _compile_skill2env_and_graft(params)
    if action == "synthesize_web2longtraj":
        return _synthesize_web2longtraj(params)
    if action == "run_meta_emeans_clustering":
        return _run_meta_emeans_clustering(params)
    if action == "verify_linear_qft_and_gf_factor":
        return _verify_linear_qft_and_gf_factor(params)
    return _estimate_irt_scaling_ladder(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting single payload dict or (action, params)."""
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

        raw_result = _execute(action, params)
        result = _sanitize_json(raw_result)
        digest = _digest(result)
        return {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {"ok": False, "error": str(error)}
