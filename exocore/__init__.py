"""ExoCore — Socketed, zero-mutation dual-process exoskeleton for local LLMs.

Copyright (c) 2026 Lazarus Lab AI / Lance Duncan. MIT License.
"""
from __future__ import annotations

import importlib
from typing import Any

EXOCORE_VERSION = "1.0.0"
__version__ = EXOCORE_VERSION

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "audit_repository": ("exocore.cleanroom_audit", "audit_repository"),
    "DOMAIN_ENGINE_SPECS": ("exocore.engines", "DOMAIN_ENGINE_SPECS"),
    "DOMAIN_UNIFIED_SPECS": ("exocore.engines", "DOMAIN_UNIFIED_SPECS"),
    "ENGINE_SPECS": ("exocore.engines", "ENGINE_SPECS"),
    "FLAGSHIP_ENGINE_SPECS": ("exocore.engines", "FLAGSHIP_ENGINE_SPECS"),
    "SUPERSTACK_ENGINE_SPECS": ("exocore.engines", "SUPERSTACK_ENGINE_SPECS"),
    "SUPERSTACK_UNIFIED_SPECS": ("exocore.engines", "SUPERSTACK_UNIFIED_SPECS"),
    "dispatch_engine": ("exocore.engines", "dispatch_engine"),
    "get_all_openai_tool_schemas": ("exocore.engines", "get_all_openai_tool_schemas"),
    "is_registered_engine": ("exocore.engines", "is_registered_engine"),
    "list_engines": ("exocore.engines", "list_engines"),
    "run_all_self_certifications": ("exocore.engines", "run_all_self_certifications"),
    "BANK_METADATA_86": ("exocore.exonodes", "BANK_METADATA_86"),
    "EXPECTED_BANK_COUNT": ("exocore.exonodes", "EXPECTED_BANK_COUNT"),
    "EXPECTED_EXONODE_COUNT": ("exocore.exonodes", "EXPECTED_EXONODE_COUNT"),
    "EXONODE_IDS": ("exocore.exonodes", "EXONODE_IDS"),
    "EXONODE_NAMES_704_CANONICAL": ("exocore.exonodes", "EXONODE_NAMES_704_CANONICAL"),
    "ExoCore704NodeMesh": ("exocore.exonodes", "ExoCore704NodeMesh"),
    "ExoNodeFusedTrunk704": ("exocore.exonodes", "ExoNodeFusedTrunk704"),
    "certify_mesh_704": ("exocore.exonodes", "certify_mesh_704"),
    "get_default_exonode_mesh_704": ("exocore.exonodes", "get_default_exonode_mesh_704"),
    "run_adversarial_fuzz_suite": ("exocore.fuzzer", "run_adversarial_fuzz_suite"),
    "ExoCoreMCPServer": ("exocore.mcp_server", "ExoCoreMCPServer"),
    "run_mcp_self_test": ("exocore.mcp_server", "run_mcp_self_test"),
    "ExoCoreRouter": ("exocore.router", "ExoCoreRouter"),
    "RouteDecision": ("exocore.router", "RouteDecision"),
    "ExoCoreServer": ("exocore.server", "ExoCoreServer"),
    "audit_directory": ("exocore.static_audit", "audit_directory"),
    "build_and_certify_sovereign_vault": ("exocore.vault_builder", "build_and_certify_sovereign_vault"),
    "build_full_corpus_records": ("exocore.vault_builder", "build_full_corpus_records"),
}

__all__ = [
    "__version__",
    "EXOCORE_VERSION",
    "FLAGSHIP_ENGINE_SPECS",
    "DOMAIN_ENGINE_SPECS",
    "DOMAIN_UNIFIED_SPECS",
    "SUPERSTACK_ENGINE_SPECS",
    "SUPERSTACK_UNIFIED_SPECS",
    "ENGINE_SPECS",
    "EXPECTED_EXONODE_COUNT",
    "EXPECTED_BANK_COUNT",
    "EXONODE_IDS",
    "EXONODE_NAMES_704_CANONICAL",
    "BANK_METADATA_86",
    "ExoNodeFusedTrunk704",
    "ExoCore704NodeMesh",
    "certify_mesh_704",
    "get_default_exonode_mesh_704",
    "run_adversarial_fuzz_suite",
    "ExoCoreMCPServer",
    "run_mcp_self_test",
    "ExoCoreRouter",
    "RouteDecision",
    "ExoCoreServer",
    "audit_directory",
    "audit_repository",
    "build_full_corpus_records",
    "build_and_certify_sovereign_vault",
    "dispatch_engine",
    "get_all_openai_tool_schemas",
    "is_registered_engine",
    "list_engines",
    "run_all_self_certifications",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
