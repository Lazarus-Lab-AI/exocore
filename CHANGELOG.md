# Changelog

All notable changes to **ExoCore** (by **Lazarus Lab AI / Lance Duncan**) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-12-24

Initial production release of **ExoCore** — an MIT-licensed, pure Python stdlib + NumPy cognitive exoskeleton (`1.32M+` LOC, zero PyTorch, zero Docker, zero base-weight mutation) for any OpenAI-compatible local or cloud LLM and any MCP-capable coding agent.

### Added

- **265 Deterministic Engines:**
  - **14 Flagship Super-Engines** (`signal_manifold_bus`, `jepa_world_model`, `jev_system1_decisions`, `cinema_usd_comfyui`, `knowledge_vault_arv`, `swe_trace_tournament`, `swe_pruner_fastcontext`, `empirical_proof_tree`, `aftd_lean4_contracts`, `speculative_kv_looped`, `sim_rsi_causal_edits`, `rustxng_bio_multimodal`, `kolmogorov_alta_sandbox`, `tiered_nvme_moe_runtime`).
  - **197 Domain Engines** spanning Physics/GR/Chemistry/Materials, Math & Formal Proofs, Coding & SWE, Data/Causal/Finance/Law/RAG, Robotics/CAD/Geometry, Security & Cryptography, Electrical/Hardware, UI Design Taste & Motion Physics, Architecture/BIM/MEP & Ashby Materials, 3D Parametric CAD/FEA/CFD/BOM Studio (`cad_3d_builds_studio`), Behavioral Reverse Engineering (`rea_behavior`), Transcranial Ultrasound BCI & Multi-Repo CodeGraph, and Test-Time Compute.
  - **54 Superstack Engines** for constrained grammar decoding, speculative decoding, bitemporal/orbital associative memory, null-space continual editing, test-time LoRA/compute scaling, autonomous SWE repair, and Volta `sm_70` verification.
  - Clear dependency split: **227** core stdlib + NumPy engines (`14` flagship + `161` domain + `52` superstack) with zero SciPy required, plus **38** optional SciPy engines (`36` domain + `2` superstack via `pip install -e ".[full]"`).
- **704-ExoNode / 86-Bank Cognitive Mesh (`exocore/exonodes/`):**
  - Single-matmul fused Kronecker + Butterfly + Clifford `Cl(3,1)` + 704 Tensor-Train MPS trunk (`< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon CPU, `< 1e-12` unfused parity).
  - `HierarchicalBankCentroidRouter` (Cauchy-Schwarz B&B `100%` recall), Löwdin `St(128, 86)` `> 10^13x` cross-bank Gram decoherence, 64-D Parseval tight-frame whitening, online split-conformal + Ville e-value calibration, and bit-exact `0.0` cross-socket transfer (`5120 -> 2304 -> 2688 -> 3072`).
- **Sound-DNF Zero-Drift Router (`exocore/router.py`):**
  - AST-verified literal-conjunction inverted index (`always_on_rules == 0`), achieving **0/100 (0.0%) casual-chat false fires**, **45/45 (100%) natural-language domain recall**, and **265/265 `#1` canonical probe routing**.
- **Open-Ended Zero-Fork Plugin System & Scaffolder (`exocore/plugins.py`, `exocore scaffold-engine`):**
  - Drop-in external engine loading via repeatable `--plugin-dir <dir>` flags and `EXOCORE_PLUGIN_DIRS` environment variable across `serve`, `mcp`, `dispatch`, `list-engines`, `fuzz`, and `self-cert`.
  - Fail-closed 5-gate plugin validator (contract metadata, built-in collision protection, recursive OpenAI schema + array `"items"` validation, `always_on_rules == 0` Sound-DNF AST verification, finite RFC-8259 JSON dispatch).
  - One-command plugin & test scaffolding (`exocore scaffold-engine`) and runnable examples (`examples/custom_plugin_engine.py` and `examples/quickstart_client.py`).
- **Socketed OpenAI-Compatible Proxy & Streamable HTTP MCP Server (`exocore/server.py`):**
  - Full `/v1/chat/completions` (JSON + SSE streaming), `/v1/models`, `/health`, `/mcp` (Streamable HTTP MCP `2025-03-26`), `/v1/exocore/decide` (`0` AR tokens), `/v1/exocore/dispatch`, `/v1/exocore/exonodes`, `/v1/exocore/reload` (zero-restart live reload), and `/v1/exocore/compact` (deterministic trace compaction up to `~88%` reduction).
  - Prefix-stable prompt-cache ordering (`X-ExoCore-Prefix-Hash`, `X-ExoCore-Prefix-Cache`), `X-ExoCore-Mode: raw` byte-identical passthrough, `X-ExoCore-Role` auxiliary upstream offloading (`--aux-upstream` / `--aux-model-name`), and CORS `OPTIONS` `204` preflight support.
- **Zero-Bloat Universal 7-Tool MCP Server (`exocore/mcp_server.py`):**
  - 100% pure Python stdlib at import time (`< 20 ms` cold import), strictly **7** compact tools (`3,735` bytes total schema), dual stdio framing (newline-delimited JSON-RPC 2.0 + LSP `Content-Length`) plus Streamable HTTP (`POST /mcp`).
- **1,539-Entry Offline Knowledge Vault (`exocore/vault_builder.py`):**
  - Zero-Docker SQLite WAL + FTS5 BM25 + deterministic STEM dense vectors + RRF (`k=60`) hybrid search, Epistemic-ARV verification, streaming local-directory/Wikipedia/arXiv ingestion, and strictly `mode=ro` runtime access.
- **Built-In Verification, Fuzzing & Auditing Suite:**
  - `exocore self-cert`, `exocore fuzz` (6 adversarial hazard families), `exocore audit-cleanroom`, and `exocore audit-static`.
- **Comprehensive Human & AI-Agent Documentation:**
  - [`ARCHITECTURE.md`](ARCHITECTURE.md), [`EXTENDING.md`](EXTENDING.md), [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md), [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md) (25+ coding agents, IDEs, local runners & cloud APIs), [`REFERENCES.md`](REFERENCES.md), [`SECURITY.md`](SECURITY.md), and GitHub issue/PR templates + CI workflow.

### Security

- **SSRF & Redirect Hardening:** Loopback-only upstream enforcement by default (`--allow-non-loopback-upstream` opt-in), `_NoRedirectHandler` blocking all HTTP 3xx redirects, and `ProxyHandler({})` disabling ambient OS/env HTTP proxies.
- **Strict Confinement & Auth:** Recursive `--workspace-root` confinement on both stdio `exocore mcp` and HTTP `exocore serve` `/mcp`, constant-time `hmac.compare_digest` Bearer `401` auth on `/v1/*` and `/mcp`, strict HTTP/1.1 framing with close-on-error, `allow_nan=False` finite JSON serialization, `threading.RLock` registry synchronization, and `0` static/hygiene audit findings (`0` `eval`/`exec`/`pickle`/`shell=True`).
