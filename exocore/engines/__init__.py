"""Registry of all 265 deterministic ExoCore engines (14 flagship + 197 domain + 54 superstack).

Provides uniform lazy discovery, OpenAI function-tool schema normalization (`<= 64` chars),
signature-adapted deterministic dispatch, and full 14/14 flagship self-certification.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import inspect
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping

from exocore.engines.domain_catalog import DOMAIN_ENGINE_SPECS, DomainEngineSpec
from exocore.engines.superstack_catalog import SUPERSTACK_ENGINE_SPECS, SuperstackEngineSpec

_OPENAI_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_JSON_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")


@dataclasses.dataclass(frozen=True)
class EngineSpec:
    engine_id: str
    module_name: str
    tool_name: str
    title: str
    summary: str
    default_action: str
    action_key: str  # "action" or "mode"
    tier: str = "flagship"  # "flagship", "domain", or "superstack"
    workflow_group: str = "Test-Time Compute, Interpretability & Hot-Swap Infrastructure"
    domain: str = ""
    requires_scipy: bool = False
    schema_attr_candidates: tuple[str, ...] = ("OPENAI_TOOL_SCHEMA", "TOOL_SCHEMA", "get_openai_tool_schema")
    dispatcher_attr_candidates: tuple[str, ...] = ("dispatch", "run_tool", "execute_tool")


UnifiedEngineSpec = EngineSpec


FLAGSHIP_ENGINE_SPECS: tuple[EngineSpec, ...] = (
    EngineSpec(
        engine_id="signal_manifold_bus",
        module_name="exocore.engines.signal_manifold_bus",
        tool_name="exocore_signal_manifold_bus",
        title="Stiefel Signal-Manifold Bus & Native GGUF v2/v3 Inspector",
        summary=(
            "Stiefel orthonormal signal-manifold routing, split-conformal dual-process gate, "
            "native GGUF v2/v3 binary inspector, RFC-6962 Merkle provenance ledger, and clean-room auditor."
        ),
        default_action="lazarus_signal_manifold_router",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="stiefel_signal_manifold_gguf_v3_merkle_provenance_cleanroom_auditor",
    ),
    EngineSpec(
        engine_id="jepa_world_model",
        module_name="exocore.engines.jepa_world_model",
        tool_name="exocore_jepa_world_model",
        title="JEPA Latent World-Model Sidecar & Epistemic-Gate Surprise Sensor",
        summary=(
            "Latent branch pruning, epistemic-gate hallucination/drift surprise detector with 0.0 casual-chat silence, "
            "V-JEPA spatiotemporal physics tracker, conceptual vault reranker, and VICReg verifier."
        ),
        default_action="jepa_epistemic_gate_latent_surprise_detector",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="jepa_latent_world_model_vjepa_epistemic_surprise",
    ),
    EngineSpec(
        engine_id="jev_system1_decisions",
        module_name="exocore.engines.jev_system1_decisions",
        tool_name="exocore_jev_system1_decisions",
        title="JEV System-1 Non-Autoregressive Parallel Typed Decision Engine",
        summary=(
            "Zero-autoregressive-token typed decisions, split-conformal calibration/abstain, "
            "JEPA latent action arbiter, dual-process triage router, and typed schema contract verifier."
        ),
        default_action="jev_parallel_typed_decision",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="jev_system1_non_autoregressive_typed_decision_conformal",
    ),
    EngineSpec(
        engine_id="cinema_usd_comfyui",
        module_name="exocore.engines.cinema_usd_comfyui",
        tool_name="exocore_cinema_usd_comfyui",
        title="Clean-Room ComfyUI, OpenUSD/glTF 3D, Blender/UE5 & FFmpeg Cinema Compiler",
        summary=(
            "ComfyUI DAG compiler with sm_70 Volta FP16 VRAM safety gate, OpenUSD/glTF 3D scene compiler, "
            "loopback Blender/UE5 bridge specs, storyboard continuity planner, and FFmpeg mastering compiler."
        ),
        default_action="comfyui_dag_compiler_and_sm70_gate",
        action_key="action",
        tier="flagship",
        workflow_group="Robotics, CAD & Computational Geometry",
        domain="comfyui_cinema_openusd_gltf_blender_ue5_ffmpeg",
    ),
    EngineSpec(
        engine_id="knowledge_vault_arv",
        module_name="exocore.engines.knowledge_vault_arv",
        tool_name="exocore_knowledge_vault_arv",
        title="Offline Knowledge Vault & Epistemic-ARV Conformal Gate",
        summary=(
            "Zero-Docker SQLite WAL + FTS5 BM25 + deterministic STEM dense vectors + RRF (k=60) hybrid retrieval "
            "with split-conformal Abstain-Retrieve-Verify (ARV) gating."
        ),
        default_action="query",
        action_key="mode",
        tier="flagship",
        workflow_group="Data, Causal, Finance, Law & Grounded RAG",
        domain="offline_knowledge_vault_sqlite_fts5_rrf_arv_gate",
    ),
    EngineSpec(
        engine_id="swe_trace_tournament",
        module_name="exocore.engines.swe_trace_tournament",
        tool_name="exocore_swe_trace_tournament",
        title="SWE Dynamic-Trace CodeGraph & Multi-Branch Worktree Patch Tournament",
        summary=(
            "Execution-traced spectrum fault localization (Ochiai/Tarantula/DStar), pure AST code graphs, "
            "git co-change mining, isolated worktree patch tournaments, and hunk minimization."
        ),
        default_action="trace_and_localize",
        action_key="action",
        tier="flagship",
        workflow_group="Coding & SWE",
        domain="swe_dynamic_trace_sbfl_worktree_patch_tournament",
    ),
    EngineSpec(
        engine_id="swe_pruner_fastcontext",
        module_name="exocore.engines.swe_pruner_fastcontext",
        tool_name="exocore_swe_pruner_fastcontext",
        title="SWE-Pruner, FastContext, MGDebugger & Multi-Agent Echo Consensus",
        summary=(
            "AST+CallGraph+BM25 adaptive context pruner, FastContext repo scout, hierarchical MGDebugger localizer, "
            "Echo consensus, Repo2RL task builder, and hotspot SVG architect."
        ),
        default_action="swe_pruner_adaptive_context",
        action_key="action",
        tier="flagship",
        workflow_group="Coding & SWE",
        domain="swe_pruner_fastcontext_mgdebugger_echo_consensus",
    ),
    EngineSpec(
        engine_id="empirical_proof_tree",
        module_name="exocore.engines.empirical_proof_tree",
        tool_name="exocore_empirical_proof_tree",
        title="Empirical Small-n Discovery, Counterexample Radar & 4-Strategy Proof Tree",
        summary=(
            "Exact Berlekamp-Massey recurrence discovery over Q and F_p, LLL integer relations, "
            "adversarial counterexample radar, 4-strategy proof tree search, and safe AST math evaluation."
        ),
        default_action="discover_small_n",
        action_key="mode",
        tier="flagship",
        workflow_group="Math & Formal Proofs",
        domain="empirical_small_n_berlekamp_massey_lll_proof_tree",
    ),
    EngineSpec(
        engine_id="aftd_lean4_contracts",
        module_name="exocore.engines.aftd_lean4_contracts",
        tool_name="exocore_aftd_lean4_contracts",
        title="AFTD Lean-4 Proof-Progress Judge, Physics EFT & Rattle Contract Verifier",
        summary=(
            "Lean-4 proof-progress Lyapunov judge & cheat-token scanner, proof DAG simplifier, "
            "physics EFT budget auditor, Rattle/crystal contracts, MemCtrl policy gate, and security audit."
        ),
        default_action="aftd_lean4_progress_judge",
        action_key="action",
        tier="flagship",
        workflow_group="Math & Formal Proofs",
        domain="aftd_lean4_lyapunov_judge_physics_eft_rattle_contracts",
    ),
    EngineSpec(
        engine_id="speculative_kv_looped",
        module_name="exocore.engines.speculative_kv_looped",
        tool_name="exocore_speculative_kv_looped",
        title="Zero-Entropy Speculative Decoding, MFlashKV & Phase-Gated Looped-v2",
        summary=(
            "Zero-entropy lossless speculative decoding, phase-gated looped-v2 controller, final-loop mixture branch, "
            "MFlashKV 2-layer NVMe lookahead scheduler, Meta BCA/Tucker attention, and sidecar decoupler."
        ),
        default_action="zero_entropy_spec_decode",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="zero_entropy_speculative_mflashkv_looped_v2_bca",
    ),
    EngineSpec(
        engine_id="sim_rsi_causal_edits",
        module_name="exocore.engines.sim_rsi_causal_edits",
        tool_name="exocore_sim_rsi_causal_edits",
        title="SIM RSI Engineering Memory, Causal Prevention Edits & Cross-Species SSM Sensor",
        summary=(
            "SIM engineering memory notebook, SOS/Shor-SDP causal prevention vs escape edits, "
            "cross-species S6/Mamba SSM disagreement sensor, latent context compressor, and pass@k budget allocator."
        ),
        default_action="sim_engineering_memory",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="sim_rsi_engineering_memory_causal_prevention_sdp_ssm",
    ),
    EngineSpec(
        engine_id="rustxng_bio_multimodal",
        module_name="exocore.engines.rustxng_bio_multimodal",
        tool_name="exocore_rustxng_bio_multimodal",
        title="Loopback Markdown Grounder, Bio-Statistics & Multimodal Audio/SVG/Voice Engine",
        summary=(
            "Loopback-only HTML-to-Markdown grounder, Welch DE/Kaplan-Meier/log-rank/TP53/EGFR genomics verifier, "
            "vector SVG synthesizer, HPSS multistem audio separator, vision patch interpreter, and voice SLA planner."
        ),
        default_action="rustxng_markdown_grounder",
        action_key="action",
        tier="flagship",
        workflow_group="Data, Causal, Finance, Law & Grounded RAG",
        domain="rustxng_markdown_grounder_codar_biostats_deformer_audio_svg",
    ),
    EngineSpec(
        engine_id="kolmogorov_alta_sandbox",
        module_name="exocore.engines.kolmogorov_alta_sandbox",
        tool_name="exocore_kolmogorov_alta_sandbox",
        title="ALTA Kolmogorov Weight Compiler, Rosetta Auditor & OpenShell Sandbox Planner",
        summary=(
            "Zero-gradient ALTA Kolmogorov transformer compiler, linear-CKA Rosetta universality auditor, "
            "env-rl OpenShell sandbox planner, compositional rewrite verifier, and byte-LM MDL evaluator."
        ),
        default_action="alta_kolmogorov_weight_compiler",
        action_key="action",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="alta_kolmogorov_weight_compiler_rosetta_cka_openshell",
    ),
    EngineSpec(
        engine_id="tiered_nvme_moe_runtime",
        module_name="exocore.engines.tiered_nvme_moe_runtime",
        tool_name="exocore_tiered_nvme_moe_runtime",
        title="Tiered NVMe/RAM/HBM2 MoE Offload & Looped-Depth Runtime Planner",
        summary=(
            "Tiered MoE expert placement roofline model, CUDA sm_70/Ampere/Apple Silicon compatibility flags, "
            "Markov-2 vs LRU/LFU prefetch simulation, and looped-depth recurrent truth gate."
        ),
        default_action="optimize_placement",
        action_key="mode",
        tier="flagship",
        workflow_group="Test-Time Compute, Interpretability & Hot-Swap Infrastructure",
        domain="tiered_nvme_moe_offload_markov2_prefetch_looped_depth",
    ),
)


def _domain_to_engine_spec(d: DomainEngineSpec) -> EngineSpec:
    return EngineSpec(
        engine_id=d.engine_id,
        module_name=d.module_name,
        tool_name=d.tool_name,
        title=d.title,
        summary=d.summary,
        default_action=d.default_action,
        action_key=d.action_key,
        tier="domain",
        workflow_group=d.workflow_group,
        domain=d.domain,
        requires_scipy=d.requires_scipy,
        schema_attr_candidates=d.schema_attr_candidates,
        dispatcher_attr_candidates=d.dispatcher_attr_candidates,
    )


def _superstack_to_engine_spec(s: SuperstackEngineSpec) -> EngineSpec:
    return EngineSpec(
        engine_id=s.engine_id,
        module_name=s.module_name,
        tool_name=s.tool_name,
        title=s.title,
        summary=s.summary,
        default_action=s.default_action,
        action_key=s.action_key,
        tier="superstack",
        workflow_group=s.workflow_group,
        domain=s.domain,
        requires_scipy=s.requires_scipy,
        schema_attr_candidates=s.schema_attr_candidates,
        dispatcher_attr_candidates=s.dispatcher_attr_candidates,
    )


DOMAIN_UNIFIED_SPECS: tuple[EngineSpec, ...] = tuple(_domain_to_engine_spec(d) for d in DOMAIN_ENGINE_SPECS)
SUPERSTACK_UNIFIED_SPECS: tuple[EngineSpec, ...] = tuple(
    _superstack_to_engine_spec(s) for s in SUPERSTACK_ENGINE_SPECS
)
ENGINE_SPECS: tuple[EngineSpec, ...] = FLAGSHIP_ENGINE_SPECS + DOMAIN_UNIFIED_SPECS + SUPERSTACK_UNIFIED_SPECS

ENGINE_BY_ID: dict[str, EngineSpec] = {spec.engine_id: spec for spec in ENGINE_SPECS}
ENGINE_BY_TOOL_NAME: dict[str, EngineSpec] = {spec.tool_name: spec for spec in ENGINE_SPECS}
_REGISTRY_LOCK = threading.RLock()
_MODULE_CACHE: dict[str, Any] = {}
_DISPATCHER_CACHE: dict[str, Callable[[dict[str, Any]], Any]] = {}
_SCHEMA_CACHE: dict[str, dict[str, Any]] = {}
_PLUGIN_SPECS: list[EngineSpec] = []
_PLUGIN_BY_ID: dict[str, EngineSpec] = {}
_PLUGIN_BY_TOOL_NAME: dict[str, EngineSpec] = {}
_PLUGIN_MODULES: dict[str, ModuleType] = {}
_PLUGIN_SIGNAL_SPECS: dict[str, Any] = {}

# Clean aliases for flagship underlying module names
_ENGINE_ALIASES: dict[str, str] = {
    "lazarus_sovereign_cleanroom_bus": "signal_manifold_bus",
    "jepa_latent_world_model_sidecar_engine": "jepa_world_model",
    "jev_system1_typed_decision_engine": "jev_system1_decisions",
    "comfyui_cinema_usd_video_production_engine": "cinema_usd_comfyui",
    "sovereign_knowledge_vault_arv_engine": "knowledge_vault_arv",
    "swe_dynamic_trace_codegraph_tournament_engine": "swe_trace_tournament",
    "swe_pruner_fastcontext_mgdebugger_echo_engine": "swe_pruner_fastcontext",
    "empirical_counterexample_4strategy_proof_tree_engine": "empirical_proof_tree",
    "aftd_lean4_judge_and_rattle_crystal_verifier_engine": "aftd_lean4_contracts",
    "zero_entropy_spec_mflashkv_looped_v2_engine": "speculative_kv_looped",
    "sim_rsi_memory_causal_prevention_edits_engine": "sim_rsi_causal_edits",
    "rustxng_local_grounding_and_bio_multimodal_engine": "rustxng_bio_multimodal",
    "kolmogorov_alta_rosetta_env_sandbox_engine": "kolmogorov_alta_sandbox",
    "tiered_nvme_moe_offload_and_looped_depth_engine": "tiered_nvme_moe_runtime",
}


def register_plugin_engine(
    spec: UnifiedEngineSpec,
    module: ModuleType,
    signal_spec: Any | None = None,
) -> UnifiedEngineSpec:
    """Thread-safely register a dynamic plugin engine without mutating core built-in tuples."""
    if not isinstance(spec, EngineSpec):
        raise TypeError(f"Expected EngineSpec/UnifiedEngineSpec, got {type(spec).__name__}")
    if not isinstance(module, ModuleType):
        raise TypeError(f"Expected ModuleType for plugin module, got {type(module).__name__}")
    eid = spec.engine_id.strip() if isinstance(spec.engine_id, str) else ""
    tname = spec.tool_name.strip() if isinstance(spec.tool_name, str) else ""
    if not eid or not _OPENAI_NAME_RE.match(tname):
        raise ValueError(f"Invalid plugin engine_id={spec.engine_id!r} or tool_name={spec.tool_name!r}")
    if spec.tier != "plugin" or eid != spec.engine_id or tname != spec.tool_name:
        spec = dataclasses.replace(spec, engine_id=eid, tool_name=tname, tier="plugin")

    with _REGISTRY_LOCK:
        if eid in ENGINE_BY_ID or eid in _ENGINE_ALIASES or tname in ENGINE_BY_TOOL_NAME:
            raise ValueError(f"Plugin engine {eid!r} ({tname!r}) collides with a built-in ExoCore engine.")
        existing_tool_owner = _PLUGIN_BY_TOOL_NAME.get(tname)
        if existing_tool_owner is not None and existing_tool_owner.engine_id != eid:
            raise ValueError(
                f"Plugin tool_name {tname!r} already registered by plugin {existing_tool_owner.engine_id!r}."
            )
        old_spec = _PLUGIN_BY_ID.get(eid)
        if old_spec is not None:
            _PLUGIN_BY_TOOL_NAME.pop(old_spec.tool_name, None)
            _PLUGIN_SPECS[:] = [s for s in _PLUGIN_SPECS if s.engine_id != eid]
            _MODULE_CACHE.pop(eid, None)
            _DISPATCHER_CACHE.pop(eid, None)
            _SCHEMA_CACHE.pop(eid, None)
        _PLUGIN_SPECS.append(spec)
        _PLUGIN_BY_ID[eid] = spec
        _PLUGIN_BY_TOOL_NAME[tname] = spec
        _PLUGIN_MODULES[eid] = module
        if signal_spec is not None:
            _PLUGIN_SIGNAL_SPECS[eid] = signal_spec
        else:
            _PLUGIN_SIGNAL_SPECS.pop(eid, None)
    return spec


def unregister_plugin_engine(engine_id: str) -> bool:
    """Thread-safely unregister a previously registered plugin engine by engine_id."""
    key = engine_id.strip() if isinstance(engine_id, str) else ""
    if not key:
        return False
    with _REGISTRY_LOCK:
        spec = _PLUGIN_BY_ID.pop(key, None)
        if spec is None:
            return False
        _PLUGIN_BY_TOOL_NAME.pop(spec.tool_name, None)
        _PLUGIN_SPECS[:] = [s for s in _PLUGIN_SPECS if s.engine_id != key]
        _PLUGIN_MODULES.pop(key, None)
        _PLUGIN_SIGNAL_SPECS.pop(key, None)
        _MODULE_CACHE.pop(key, None)
        _DISPATCHER_CACHE.pop(key, None)
        _SCHEMA_CACHE.pop(key, None)
        return True


def clear_plugin_engines() -> None:
    """Thread-safely remove all registered plugin engines and purge their caches."""
    with _REGISTRY_LOCK:
        for eid in list(_PLUGIN_BY_ID):
            _MODULE_CACHE.pop(eid, None)
            _DISPATCHER_CACHE.pop(eid, None)
            _SCHEMA_CACHE.pop(eid, None)
        _PLUGIN_SPECS.clear()
        _PLUGIN_BY_ID.clear()
        _PLUGIN_BY_TOOL_NAME.clear()
        _PLUGIN_MODULES.clear()
        _PLUGIN_SIGNAL_SPECS.clear()


def get_plugin_engine_specs() -> tuple[UnifiedEngineSpec, ...]:
    """Return all currently registered plugin engine specs in registration order."""
    with _REGISTRY_LOCK:
        return tuple(_PLUGIN_SPECS)


def get_all_engine_specs() -> tuple[UnifiedEngineSpec, ...]:
    """Return all built-in (265) plus dynamically registered plugin engine specs."""
    with _REGISTRY_LOCK:
        if not _PLUGIN_SPECS:
            return ENGINE_SPECS
        return ENGINE_SPECS + tuple(_PLUGIN_SPECS)


def get_plugin_signal_specs() -> tuple[Any, ...]:
    """Return Sound-DNF routing signal specs for all registered plugin engines."""
    with _REGISTRY_LOCK:
        return tuple(
            _PLUGIN_SIGNAL_SPECS[s.engine_id]
            for s in _PLUGIN_SPECS
            if s.engine_id in _PLUGIN_SIGNAL_SPECS
        )


def is_registered_engine(name: str) -> bool:
    """Return True iff `name` resolves to any registered ExoCore flagship, domain, superstack, or plugin engine."""
    key = name.strip()
    if key in ENGINE_BY_ID or key in ENGINE_BY_TOOL_NAME or key in _ENGINE_ALIASES:
        return True
    if key.startswith("exocore_") and key[len("exocore_"):] in ENGINE_BY_ID:
        return True
    with _REGISTRY_LOCK:
        if key in _PLUGIN_BY_ID or key in _PLUGIN_BY_TOOL_NAME:
            return True
        if key.startswith("exocore_") and key[len("exocore_"):] in _PLUGIN_BY_ID:
            return True
    return False


def resolve_engine_spec(name: str) -> EngineSpec:
    """Resolve an engine by canonical engine_id, tool_name, exocore_* prefix, alias, or registered plugin."""
    key = name.strip()
    if key in ENGINE_BY_ID:
        return ENGINE_BY_ID[key]
    if key in ENGINE_BY_TOOL_NAME:
        return ENGINE_BY_TOOL_NAME[key]
    if key in _ENGINE_ALIASES:
        return ENGINE_BY_ID[_ENGINE_ALIASES[key]]
    if key.startswith("exocore_") and key[len("exocore_"):] in ENGINE_BY_ID:
        return ENGINE_BY_ID[key[len("exocore_"):]]
    with _REGISTRY_LOCK:
        if key in _PLUGIN_BY_ID:
            return _PLUGIN_BY_ID[key]
        if key in _PLUGIN_BY_TOOL_NAME:
            return _PLUGIN_BY_TOOL_NAME[key]
        if key.startswith("exocore_") and key[len("exocore_"):] in _PLUGIN_BY_ID:
            return _PLUGIN_BY_ID[key[len("exocore_"):]]
    raise KeyError(f"Unknown ExoCore engine: {name!r}")


def get_engine_module(engine_id: str) -> Any:
    """Lazy-load and cache any flagship, domain, superstack, or plugin ExoCore engine module."""
    spec = resolve_engine_spec(engine_id)
    with _REGISTRY_LOCK:
        pmod = _PLUGIN_MODULES.get(spec.engine_id)
        if pmod is not None:
            return pmod
        mod = _MODULE_CACHE.get(spec.engine_id)
        if mod is None:
            mod = importlib.import_module(spec.module_name)
            _MODULE_CACHE[spec.engine_id] = mod
        return mod


def list_engines(
    *,
    tier: str | None = None,
    workflow_group: str | None = None,
) -> list[dict[str, Any]]:
    """Return clean structured metadata for all registered ExoCore engines (or filtered by tier/group)."""
    out: list[dict[str, Any]] = []
    tier_norm = tier.strip().lower() if isinstance(tier, str) and tier.strip() else None
    group_norm = workflow_group.strip().lower() if isinstance(workflow_group, str) and workflow_group.strip() else None
    for spec in get_all_engine_specs():
        if tier_norm and tier_norm != "all" and spec.tier != tier_norm:
            continue
        if group_norm and group_norm not in spec.workflow_group.lower():
            continue
        out.append(
            {
                "engine_id": spec.engine_id,
                "tool_name": spec.tool_name,
                "tier": spec.tier,
                "workflow_group": spec.workflow_group,
                "title": spec.title,
                "summary": spec.summary,
                "default_action": spec.default_action,
                "action_key": spec.action_key,
                "requires_scipy": spec.requires_scipy,
            }
        )
    return out


def _resolve_raw_schema(mod: Any, spec: EngineSpec) -> dict[str, Any]:
    # 1. Explicit schema_attr_candidates (dict constant OR zero-arg callable getter)
    for attr in spec.schema_attr_candidates:
        obj = getattr(mod, attr, None)
        if isinstance(obj, dict) and obj.get("type") == "function":
            return copy.deepcopy(obj)
        if callable(obj):
            try:
                cand = obj()
            except Exception:
                continue
            if isinstance(cand, dict):
                return copy.deepcopy(cand)

    # 2. Well-known getter names
    for getter_name in ("get_openai_tool_schema", "get_tool_schema", "build_openai_tool_schema"):
        getter = getattr(mod, getter_name, None)
        if callable(getter):
            try:
                cand = getter()
            except Exception:
                continue
            if isinstance(cand, dict):
                return copy.deepcopy(cand)

    # 3. Scan exported dict attributes for OpenAI function schema
    best: tuple[int, str, dict[str, Any]] | None = None
    for attr_name, obj in vars(mod).items():
        if attr_name.startswith("_") or not isinstance(obj, dict):
            continue
        if obj.get("type") != "function" or not isinstance(obj.get("function"), dict):
            continue
        prio = 0
        if obj["function"].get("name") in (spec.engine_id, spec.tool_name):
            prio += 10
        if attr_name.endswith("_TOOL_SCHEMA"):
            prio += 5
        elif "SCHEMA" in attr_name.upper():
            prio += 2
        cand_tuple = (prio, attr_name, obj)
        if best is None or (-cand_tuple[0], cand_tuple[1]) < (-best[0], best[1]):
            best = cand_tuple
    if best is not None:
        return copy.deepcopy(best[2])

    return {
        "type": "function",
        "function": {
            "name": spec.tool_name,
            "description": spec.summary,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def get_openai_tool_schema(engine_id: str) -> dict[str, Any]:
    """Return validated OpenAI function-calling schema normalized to canonical <=64-char tool name."""
    spec = resolve_engine_spec(engine_id)
    with _REGISTRY_LOCK:
        cached = _SCHEMA_CACHE.get(spec.engine_id)
        if cached is not None:
            return copy.deepcopy(cached)

    mod = get_engine_module(spec.engine_id)
    raw = _resolve_raw_schema(mod, spec)
    if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
        raw["function"]["name"] = spec.tool_name
        if not str(raw["function"].get("description") or "").strip():
            raw["function"]["description"] = spec.summary
        schema = raw
    else:
        schema = {
            "type": "function",
            "function": {
                "name": spec.tool_name,
                "description": spec.summary,
                "parameters": raw.get("parameters", {"type": "object", "properties": {}}),
            },
        }
    tname = str(schema["function"]["name"])
    if not _OPENAI_NAME_RE.match(tname):
        raise ValueError(f"Invalid OpenAI tool name for {spec.engine_id}: {tname!r}")
    with _REGISTRY_LOCK:
        _SCHEMA_CACHE[spec.engine_id] = schema
    return copy.deepcopy(schema)


def get_all_openai_tool_schemas(engine_ids: list[str] | tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Return OpenAI function schemas for all registered engines (or a selected subset)."""
    ids = [spec.engine_id for spec in get_all_engine_specs()] if engine_ids is None else list(engine_ids)
    return [get_openai_tool_schema(eid) for eid in ids]


def _adapt_dispatcher_callable(
    fn: Callable[..., Any],
    *,
    spec: EngineSpec,
) -> Callable[[dict[str, Any]], Any]:
    """Adapt either 1-arg `(args_dict)` or 2-arg `(mode/action, params)` dispatcher into `(args_dict) -> Any`."""
    try:
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        param_names = [p.name.lower() for p in pos_params]
        required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    except (TypeError, ValueError):
        pos_params = []
        param_names = []
        required_pos = []

    is_mode_params = (
        len(pos_params) >= 2
        and param_names[0] in ("mode", "action", "op", "operation", "task")
        and param_names[1] in ("params", "payload", "parameters", "args")
    ) or (len(required_pos) == 2 and param_names[:2] == ["mode", "params"])

    if is_mode_params:
        def _invoke_two_arg(args_dict: dict[str, Any]) -> Any:
            if spec.action_key in args_dict:
                raw_act = args_dict[spec.action_key]
                act_field = spec.action_key
            elif "action" in args_dict:
                raw_act = args_dict["action"]
                act_field = "action"
            elif "mode" in args_dict:
                raw_act = args_dict["mode"]
                act_field = "mode"
            else:
                return {
                    "ok": False,
                    "engine": spec.engine_id,
                    "error": f"Missing required {spec.action_key!r} field.",
                }
            if not isinstance(raw_act, str) or not raw_act.strip():
                return {
                    "ok": False,
                    "engine": spec.engine_id,
                    "error": f"Field {act_field!r} must be a non-empty string.",
                }
            act = raw_act.strip()
            if "params" in args_dict:
                raw_p = args_dict["params"]
                if raw_p is None:
                    params_obj: dict[str, Any] = {}
                elif isinstance(raw_p, str):
                    try:
                        parsed_p = json.loads(raw_p)
                    except json.JSONDecodeError as exc:
                        return {"ok": False, "engine": spec.engine_id, "error": f"Invalid JSON in 'params': {exc}"}
                    if not isinstance(parsed_p, Mapping):
                        return {"ok": False, "engine": spec.engine_id, "error": "'params' must be a JSON object."}
                    params_obj = dict(parsed_p)
                elif isinstance(raw_p, Mapping):
                    params_obj = dict(raw_p)
                else:
                    return {"ok": False, "engine": spec.engine_id, "error": "'params' must be a JSON object."}
            else:
                params_obj = {k: v for k, v in args_dict.items() if k not in ("mode", "action", spec.action_key)}
            return fn(act, params_obj)

        return _invoke_two_arg

    def _invoke_one_arg(args_dict: dict[str, Any]) -> Any:
        return fn(args_dict)

    return _invoke_one_arg


def _resolve_dispatcher(spec: EngineSpec) -> Callable[[dict[str, Any]], Any]:
    with _REGISTRY_LOCK:
        cached = _DISPATCHER_CACHE.get(spec.engine_id)
        if cached is not None:
            return cached
    mod = get_engine_module(spec.engine_id)
    mod_leaf = spec.module_name.rsplit(".", 1)[-1]
    candidates = list(spec.dispatcher_attr_candidates) + [
        "dispatch",
        f"dispatch_{spec.engine_id}",
        f"dispatch_{mod_leaf}",
        f"run_{spec.engine_id}",
        f"run_{mod_leaf}",
        f"execute_{spec.engine_id}",
        "run_tool",
        "dispatch_tool",
        "execute_tool",
    ]
    seen: set[str] = set()
    for attr in candidates:
        if attr in seen:
            continue
        seen.add(attr)
        fn = getattr(mod, attr, None)
        if callable(fn):
            adapted = _adapt_dispatcher_callable(fn, spec=spec)
            with _REGISTRY_LOCK:
                _DISPATCHER_CACHE[spec.engine_id] = adapted
            return adapted
    raise RuntimeError(f"No callable tool dispatcher found on {spec.module_name}")


def _normalize_dispatch_result(raw: Any, engine_id: str) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            return {"ok": True, "engine": engine_id, "result": parsed}
        except json.JSONDecodeError:
            return {"ok": True, "engine": engine_id, "output": raw}
    if isinstance(raw, Mapping):
        return dict(raw)
    return {"ok": True, "engine": engine_id, "result": raw}


def _validate_and_normalize_mapping_payload(
    raw_map: Mapping[str, Any],
    spec: EngineSpec,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate an explicit mapping payload fail-closed without silent fallback to default_action."""
    payload_dict = dict(raw_map)
    alt = "mode" if spec.action_key == "action" else "action"
    if spec.action_key in payload_dict:
        raw_act = payload_dict[spec.action_key]
        if not isinstance(raw_act, str) or not raw_act.strip():
            return None, {
                "ok": False,
                "engine": spec.engine_id,
                "error": f"Field {spec.action_key!r} must be a non-empty string.",
            }
        payload_dict[spec.action_key] = raw_act.strip()
        return payload_dict, None
    if alt in payload_dict:
        raw_act = payload_dict[alt]
        if not isinstance(raw_act, str) or not raw_act.strip():
            return None, {
                "ok": False,
                "engine": spec.engine_id,
                "error": f"Field {alt!r} must be a non-empty string.",
            }
        payload_dict[spec.action_key] = payload_dict.pop(alt).strip()
        return payload_dict, None
    return None, {
        "ok": False,
        "engine": spec.engine_id,
        "error": f"Missing required {spec.action_key!r} field.",
    }


def _parse_str_action_or_json(
    raw_str: str,
    spec: EngineSpec,
    *,
    has_params: bool,
) -> tuple[str | dict[str, Any] | None, dict[str, Any] | None]:
    """Parse a string argument as either a strict JSON object or a non-empty action name."""
    s = raw_str.strip()
    if not s:
        return None, {
            "ok": False,
            "engine": spec.engine_id,
            "error": "Invalid or empty JSON arguments or action.",
        }
    if not has_params:
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                return None, {
                    "ok": False,
                    "engine": spec.engine_id,
                    "error": "Malformed JSON payload string.",
                }
            if not isinstance(parsed, dict):
                return None, {
                    "ok": False,
                    "engine": spec.engine_id,
                    "error": "JSON arguments must decode to an object.",
                }
            return parsed, None
        if (
            s[0] in ("[", '"')
            or s in ("true", "false", "null")
            or _JSON_NUMBER_RE.match(s) is not None
        ):
            return None, {
                "ok": False,
                "engine": spec.engine_id,
                "error": "Invalid or non-object JSON arguments.",
            }
    return s, None


def dispatch_engine(
    engine_id: str,
    action_or_payload: Any = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch a deterministic call to any registered ExoCore engine (built-in or plugin)."""
    spec = resolve_engine_spec(engine_id)
    if params is not None and not isinstance(params, Mapping):
        return {"ok": False, "engine": spec.engine_id, "error": "'params' must be a JSON object."}

    # Preserve exact calling convention for flagship engines with strict fail-closed validation
    if spec.tier == "flagship":
        mod = get_engine_module(spec.engine_id)
        if action_or_payload is None:
            return _normalize_dispatch_result(
                mod.dispatch(spec.default_action, dict(params) if params is not None else {}),
                spec.engine_id,
            )
        if isinstance(action_or_payload, str):
            parsed_or_act, err = _parse_str_action_or_json(
                action_or_payload, spec, has_params=(params is not None)
            )
            if err is not None:
                return err
            if isinstance(parsed_or_act, str):
                return _normalize_dispatch_result(
                    mod.dispatch(parsed_or_act, dict(params) if params is not None else {}),
                    spec.engine_id,
                )
            action_or_payload = parsed_or_act
        if isinstance(action_or_payload, Mapping):
            payload, err = _validate_and_normalize_mapping_payload(action_or_payload, spec)
            if err is not None:
                return err
            assert payload is not None
            if params is not None:
                if spec.engine_id == "knowledge_vault_arv":
                    payload.update(dict(params))
                else:
                    merged_params = dict(payload.get("params", {})) if isinstance(payload.get("params"), Mapping) else {}
                    merged_params.update(dict(params))
                    payload["params"] = merged_params
            return _normalize_dispatch_result(mod.dispatch(payload), spec.engine_id)
        return {
            "ok": False,
            "engine": spec.engine_id,
            "error": f"Unsupported payload type: {type(action_or_payload).__name__}",
        }

    # Uniform normalized fail-closed payload dispatch for all domain, superstack, and plugin engines
    dispatcher = _resolve_dispatcher(spec)
    if action_or_payload is None:
        payload_dict: dict[str, Any] = {spec.action_key: spec.default_action}
        if params is not None and spec.engine_id == "homelab_security_auditor":
            if any(key in params for key in ("action", "mode", "params")):
                return {"ok": False, "engine": spec.engine_id, "error": "Flat parameters cannot include 'action', 'mode' or 'params'."}
            payload_dict.update(params)
        elif params is not None:
            payload_dict["params"] = dict(params)
    elif isinstance(action_or_payload, str):
        parsed_or_act, err = _parse_str_action_or_json(
            action_or_payload, spec, has_params=(params is not None)
        )
        if err is not None:
            return err
        if isinstance(parsed_or_act, dict):
            payload_dict_opt, map_err = _validate_and_normalize_mapping_payload(parsed_or_act, spec)
            if map_err is not None:
                return map_err
            assert payload_dict_opt is not None
            payload_dict = payload_dict_opt
        else:
            assert isinstance(parsed_or_act, str)
            # A separate parameter mapping must appear exactly once. The legacy
            # homelab schema takes flat fields and has no 'params' property.
            payload_dict = {spec.action_key: parsed_or_act}
            if params is not None and spec.engine_id == "homelab_security_auditor":
                if any(key in params for key in ("action", "mode", "params")):
                    return {"ok": False, "engine": spec.engine_id, "error": "Flat parameters cannot include 'action', 'mode' or 'params'."}
                payload_dict.update(params)
            elif params is not None:
                payload_dict["params"] = dict(params)
    elif isinstance(action_or_payload, Mapping):
        payload_dict_opt, map_err = _validate_and_normalize_mapping_payload(action_or_payload, spec)
        if map_err is not None:
            return map_err
        assert payload_dict_opt is not None
        payload_dict = payload_dict_opt
        if isinstance(params, Mapping):
            existing_p = dict(payload_dict.get("params", {})) if isinstance(payload_dict.get("params"), Mapping) else {}
            existing_p.update(dict(params))
            payload_dict["params"] = existing_p
    else:
        return {
            "ok": False,
            "engine": spec.engine_id,
            "error": f"Unsupported payload type: {type(action_or_payload).__name__}",
        }

    try:
        raw_res = dispatcher(payload_dict)
    except Exception as exc:
        return {"ok": False, "engine": spec.engine_id, "error": f"{type(exc).__name__}: {exc}"}
    return _normalize_dispatch_result(raw_res, spec.engine_id)


def _extract_cert_summary(cert: Mapping[str, Any]) -> tuple[bool, int, int]:
    payload = cert.get("payload", cert)
    if not isinstance(payload, Mapping):
        payload = cert
    checks = payload.get("checks")
    if not isinstance(checks, Mapping):
        checks = payload.get("invariants")
    if not isinstance(checks, Mapping):
        checks = cert.get("checks") or cert.get("invariants") or {}

    total = len(checks) if isinstance(checks, Mapping) else int(payload.get("invariants_total", 0))
    passed_count = 0
    if isinstance(checks, Mapping) and total > 0:
        for val in checks.values():
            if isinstance(val, bool) and val:
                passed_count += 1
            elif isinstance(val, Mapping) and val.get("passed") is True:
                passed_count += 1
    else:
        passed_count = int(payload.get("invariants_passed", 0))

    flag = payload.get("all_invariants_passed")
    if flag is None:
        flag = payload.get("all_passed")
    if flag is None:
        flag = cert.get("all_invariants_passed", cert.get("all_passed"))
    all_ok = bool(flag is True and total > 0 and passed_count == total)
    return all_ok, passed_count, total


def run_all_self_certifications(
    *,
    out_dir: str | Path | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run full machine-verified self-certification across all 14 flagship ExoCore engines."""
    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    engines_passed = 0
    total_invariants = 0
    passed_invariants = 0

    for spec in FLAGSHIP_ENGINE_SPECS:
        et0 = time.perf_counter()
        mod = get_engine_module(spec.engine_id)
        kwargs: dict[str, Any] = {}
        if out_dir is not None:
            out_path = Path(out_dir) / f"{spec.engine_id}_cert.json"
            kwargs["out_path"] = out_path
        if seed is not None:
            kwargs["seed"] = seed
        cert = mod.run_self_certification(**kwargs)
        ok, p_cnt, t_cnt = _extract_cert_summary(cert)
        if ok:
            engines_passed += 1
        passed_invariants += p_cnt
        total_invariants += t_cnt
        results[spec.engine_id] = {
            "passed": ok,
            "invariants_passed": p_cnt,
            "invariants_total": t_cnt,
            "pass_ratio": f"{p_cnt}/{t_cnt}",
            "elapsed_ms": round((time.perf_counter() - et0) * 1000.0, 2),
            "receipt_sha256": cert.get("receipt_sha256") or cert.get("sha256", ""),
        }

    report: dict[str, Any] = {
        "schema_version": "exocore.engines_self_cert.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "flagship_engines_total": len(FLAGSHIP_ENGINE_SPECS),
        "domain_engines_total": len(DOMAIN_UNIFIED_SPECS),
        "superstack_engines_total": len(SUPERSTACK_UNIFIED_SPECS),
        "catalog_engines_total": len(ENGINE_SPECS),
        "engines_total": len(FLAGSHIP_ENGINE_SPECS),
        "engines_passed": engines_passed,
        "engine_pass_ratio": f"{engines_passed}/{len(FLAGSHIP_ENGINE_SPECS)}",
        "invariants_passed": passed_invariants,
        "invariants_total": total_invariants,
        "all_passed": engines_passed == len(FLAGSHIP_ENGINE_SPECS),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "engines": results,
    }
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return report


__all__ = [
    "EngineSpec",
    "UnifiedEngineSpec",
    "FLAGSHIP_ENGINE_SPECS",
    "DOMAIN_ENGINE_SPECS",
    "DOMAIN_UNIFIED_SPECS",
    "SUPERSTACK_ENGINE_SPECS",
    "SUPERSTACK_UNIFIED_SPECS",
    "ENGINE_SPECS",
    "ENGINE_BY_ID",
    "ENGINE_BY_TOOL_NAME",
    "register_plugin_engine",
    "unregister_plugin_engine",
    "clear_plugin_engines",
    "get_all_engine_specs",
    "get_plugin_engine_specs",
    "get_plugin_signal_specs",
    "is_registered_engine",
    "resolve_engine_spec",
    "get_engine_module",
    "list_engines",
    "get_openai_tool_schema",
    "get_all_openai_tool_schemas",
    "dispatch_engine",
    "run_all_self_certifications",
]
