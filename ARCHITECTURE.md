# ExoCore Architecture

**by Lazarus Lab AI / Lance Duncan**

ExoCore is a **socketed, zero-mutation dual-process cognitive exoskeleton** for any OpenAI-compatible local or cloud LLM (`Ollama`, `llama.cpp`, `vLLM`, `SGLang`, `LM Studio`, `MLX-LM`, xAI Grok, OpenRouter, DeepSeek) and any MCP-capable coding agent or IDE. It wraps untrusted or general-purpose language models with a pure **Python stdlib + NumPy** verification and routing substrate (**1.32M+ LOC**, zero PyTorch/TensorFlow/JAX, zero Docker, zero cloud keys) while preserving **0.0% base-weight mutation** and **0/100 (0.0%) casual-chat drift**.

---

## 1. Design Philosophy

ExoCore separates fast intuitive interaction from deterministic technical verification along four principles:

1. **Zero Base-Weight Mutation (`base_weight_mutation == 0.0`, `core_diff == 0.0`):** ExoCore never modifies GGUF/safetensors weights or model checkpoints. Every cognitive component operates out-of-band over OpenAI-compatible HTTP/JSON, MCP JSON-RPC 2.0, or pure in-process NumPy/stdlib calls. You can hot-swap upstream models freely behind `--upstream`.
2. **Dual-Process System-1 / System-2 Separation:**
   - **System-1 Fast Paths:** Everyday conversation bypasses all domain machinery in `< 0.5 ms` (`X-ExoCore-Path: casual-zero-drift`, `0/100` false fires). Typed decisions run directly through `jev_system1_decisions` (`POST /v1/exocore/decide` / `exocore decide`) using **0 autoregressive LLM tokens** with split-conformal abstention and strict JSON schema verification. The **704-ExoNode / 86-Bank Cognitive Mesh** evaluates in a single cache-resident float64 matmul (`< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon CPU).
   - **System-2 Deterministic Verification:** Technical prompts activate only their highest-signal specialist engines via an AST-verified Sound-DNF literal-conjunction inverted index (`always_on_rules == 0`, `45/45` natural-language domain recall, `265/265` `#1` canonical probe rank), optionally augmented by read-only offline Knowledge Vault grounding, small-n empirical math / Lean-4 cross-checks, and SWE context pruning.
3. **Pure Python Stdlib + NumPy Core & Lazy Import Boundary:**
   - **265 built-in deterministic engines** = **14 Flagship Super-Engines** + **197 Domain Engines** + **54 Superstack Engines**.
   - **227** core engines (`14` flagship + `161` domain + `52` superstack) run on pure Python stdlib + NumPy with zero SciPy required; **38** specialized numerical/scientific engines (`36` domain + `2` superstack) opt into SciPy via `pip install -e ".[full]"`.
   - Top-level entrypoints (`exocore/__init__.py`, `exocore/cli.py`, `exocore/mcp_server.py`) stay 100% pure Python stdlib at import time so `exocore mcp` imports in `< 20 ms` (`< 60 ms` cold stdio handshake) with **7** ultra-compact tools totaling **`3,735` bytes** of JSON schema.
4. **Open-Ended Extensibility Without Forking:** Any engineer or AI agent can drop external plugin engines into a local directory (`--plugin-dir` / `EXOCORE_PLUGIN_DIRS`), attach custom offline Knowledge Vault corpora (`--vault-db`, opened strictly `mode=ro`), or hot-reload proxy settings (`POST /v1/exocore/reload`) without touching upstream weights or forking core files.

---

## 2. End-to-End Request Lifecycle

```mermaid
flowchart TD
    REQ["Client / Agent Request (HTTP /v1, /mcp, or stdio MCP)"] --> ENTRY{"Route Surface"}

    ENTRY -- "X-ExoCore-Mode: raw" --> RAW["100% Unmodified Passthrough<br/>(JSON & SSE, 0 added headers/keys)"]
    RAW --> UP["Upstream OpenAI-Compatible LLM"]

    ENTRY -- "POST /v1/exocore/decide" --> JEV["JEV System-1 Typed Decisions<br/>(0 AR tokens, Conformal Abstain + Schema Check)"]
    JEV --> RESP["Strict Finite RFC-8259 JSON / SSE Response<br/>+ SHA-256 Witness"]

    ENTRY -- "POST /v1/exocore/exonodes" --> MESH["704-ExoNode / 86-Bank Cognitive Mesh<br/>(Kronecker + Butterfly + Cl(3,1) + TT-MPS, Lowdin St(128,86))"]
    MESH --> RESP

    ENTRY -- "POST /mcp or stdio exocore mcp" --> MCP["7-Tool Pure-Stdlib MCP Server (3,735 B schema)<br/>(--workspace-root confinement + mode=ro Vault)"]
    MCP --> RESP

    ENTRY -- "POST /v1/chat/completions" --> DNF{"< 0.5 ms Sound-DNF Router<br/>(265 Built-ins + Plugins, always_on=0)"}

    DNF -- "Casual Chat (0/100 false fires)" --> CASUAL["Casual Zero-Drift Fast Path<br/>(X-ExoCore-Path: casual-zero-drift, 0 tools)"]
    CASUAL --> UP

    DNF -- "Utility Role (X-ExoCore-Role)" --> AUX["Optional Auxiliary Upstream<br/>(--aux-upstream / --aux-model-name)"]
    AUX --> RESP

    DNF -- "Technical / Domain Turn" --> PRE["Fail-Open Pre-Flight Enrichment<br/>(mode=ro 1,539-Entry Vault RRF + Small-n/Lean-4 + SWE-Pruner)"]
    PRE --> CACHE["Prefix-Stable Prompt-Cache Ordering<br/>(X-ExoCore-Prefix-Hash + Optional /v1/exocore/compact)"]
    CACHE --> LOOP["Deterministic Multi-Engine Loop<br/>(Stiefel Bus + 704-Mesh + JEPA + JEV + Selected Built-in/Plugin Engines)"]
    LOOP <--> UP
    LOOP --> RESP
    UP --> RESP
```

---

## 3. Open-Ended Plugin & Extensibility Architecture

External plugins are discovered and validated fail-closed before touching the live registry, while the core 265-engine tuples remain immutable:

```mermaid
flowchart LR
    SCAF["exocore scaffold-engine<br/>or Author Custom .py Module"] --> DIR["Plugin Directory<br/>(--plugin-dir or EXOCORE_PLUGIN_DIRS)"]
    DIR --> LOAD["exocore/plugins.py<br/>Fail-Closed Plugin Loader & Validator"]
    LOAD --> CHECKS["5-Gate Validation:<br/>1. EXOCORE_PLUGIN Metadata<br/>2. No Built-in Shadowing<br/>3. OpenAI Schema + Array items<br/>4. Sound-DNF always_on == 0<br/>5. Fail-Closed Finite dispatch()"]
    CHECKS --> REG["exocore/engines/__init__.py<br/>RLock Dynamic _PLUGIN_SPECS Registry"]
    REG --> RTR["exocore/router.py<br/>Sound-DNF Literal-Conjunction Index"]
    RTR --> CLI["CLI (list-engines, dispatch, fuzz, self-cert)"]
    RTR --> HTTP["HTTP Server (/v1/chat/completions, /v1/exocore/dispatch)"]
    RTR --> MCPS["MCP Server (exocore_route, exocore_dispatch)"]
```

See **[EXTENDING.md](EXTENDING.md)** for the 60-second plugin walkthrough, minimal copy-paste template, and AI-agent extension checklist.

---

## 4. Repository & Module Map

| Path | Role & Key Symbols | Dependencies |
| :--- | :--- | :--- |
| [`exocore/__init__.py`](exocore/__init__.py) | Package version (`EXOCORE_VERSION`) and pure-stdlib lazy package boundary. | Pure stdlib |
| [`exocore/cli.py`](exocore/cli.py) | Unified `exocore` CLI (`serve`, `mcp`, `decide`, `dispatch`, `exonodes`, `fuzz`, `list-engines`, `build-vault`, `scaffold-engine`, `compact`, `self-cert`, `audit-cleanroom`, `audit-static`) with lazy imports per subcommand. | Pure stdlib at import |
| [`exocore/server.py`](exocore/server.py) | Drop-in OpenAI-compatible HTTP/1.1 proxy (`ExoCoreServer`) with `/health`, `/v1/models`, `/v1/chat/completions` (JSON + SSE), `/mcp` (Streamable HTTP `2025-03-26`), `/v1/exocore/decide`, `/v1/exocore/dispatch`, `/v1/exocore/exonodes`, `/v1/exocore/reload`, `/v1/exocore/compact`, prefix-stable prompt caching, and `--workspace-root` confinement. | Stdlib + lazy NumPy |
| [`exocore/router.py`](exocore/router.py) | AST-verified Sound-DNF literal-conjunction inverted index (`ExoCoreRouter`, `_SoundDNFSignalIndex`) across all 265 built-in engines + loaded plugins (`always_on_rules == 0`, `0/100` casual drift, `45/45` natural-language recall). | Stdlib + engine specs |
| [`exocore/mcp_server.py`](exocore/mcp_server.py) | Universal zero-bloat 7-tool MCP JSON-RPC 2.0 server (`ExoCoreMCPServer`, `MCP_TOOL_DEFINITIONS`, `3,735` bytes total schema) supporting stdio (newline + LSP `Content-Length`) and Streamable HTTP (`POST /mcp`). | Pure stdlib at import |
| [`exocore/plugins.py`](exocore/plugins.py) | Zero-fork external plugin loader, fail-closed validator, and `exocore scaffold-engine` generator supporting repeatable `--plugin-dir` and `EXOCORE_PLUGIN_DIRS`. | Stdlib + router/registry |
| [`exocore/vault_builder.py`](exocore/vault_builder.py) | Builds and certifies the 1,539-entry offline SQLite WAL+FTS5 Knowledge Vault with BM25 + deterministic STEM dense vectors + RRF (`k=60`), plus streaming local-directory, Wikipedia XML, and arXiv JSONL importers. | Stdlib + NumPy |
| [`exocore/fuzzer.py`](exocore/fuzzer.py) | Pure-stdlib adversarial torture-fuzzer testing 6 hazard families (malformed JSON, hostile actions, type confusion, NaN/Inf numerics, resource caps, SSRF/path/SQL/injection boundaries) with SHA-256 receipts. | Pure stdlib |
| [`exocore/cleanroom_audit.py`](exocore/cleanroom_audit.py) | Full-repository zero-contamination, legacy-terminology, secret/PII, license, heavy-import, and AST purity scanner (`exocore audit-cleanroom`). | Pure stdlib |
| [`exocore/static_audit.py`](exocore/static_audit.py) | Deterministic AST static security and optional shallow-stub auditor (`exocore audit-static`). | Pure stdlib |
| [`exocore/engines/__init__.py`](exocore/engines/__init__.py) | Unified registry of all 265 built-in engines (`FLAGSHIP_ENGINE_SPECS`, `ENGINE_SPECS`), `threading.RLock`-guarded dynamic plugin registry (`register_plugin_engine`, `unregister_plugin_engine`), OpenAI schema normalization, and `run_all_self_certifications()`. | Stdlib + lazy engines |
| [`exocore/engines/`](exocore/engines/) | **14 Flagship Super-Engines** (`signal_manifold_bus.py`, `jepa_world_model.py`, `jev_system1_decisions.py`, `cinema_usd_comfyui.py`, `knowledge_vault_arv.py`, `swe_trace_tournament.py`, `swe_pruner_fastcontext.py`, `empirical_proof_tree.py`, `aftd_lean4_contracts.py`, `speculative_kv_looped.py`, `sim_rsi_causal_edits.py`, `rustxng_bio_multimodal.py`, `kolmogorov_alta_sandbox.py`, `tiered_nvme_moe_runtime.py`). | Stdlib + NumPy (`0` SciPy) |
| [`exocore/engines/domains/`](exocore/engines/domains/) & [`domain_catalog.py`](exocore/engines/domain_catalog.py) | **197 Domain Engines** spanning Physics/GR/Chem/Materials (`48`), Math/Formal Proofs (`44`), Coding/SWE (`24`), Data/Causal/Finance/Law/RAG (`23`), Robotics/CAD/Geometry (`23`), Test-Time Compute/Infra (`14`), Security/Crypto (`12`), Electrical/Hardware (`9`). | `161` Stdlib/NumPy + `36` optional SciPy |
| [`exocore/engines/superstack/`](exocore/engines/superstack/) & [`superstack_catalog.py`](exocore/engines/superstack_catalog.py) | **54 Superstack Engines** for constrained grammar decoding, speculative trees, bitemporal/orbital memory, null-space continual editing, test-time compute, autonomous repair, and Volta `sm_70` verification. | `52` Stdlib/NumPy + `2` optional SciPy |
| [`exocore/exonodes/`](exocore/exonodes/) | **704-ExoNode / 86-Bank Cognitive Mesh** (`mesh_704.py`, `kronecker_clifford_trunk.py`, `structural_upgrade_engine.py`, `banks/`), plus cross-dimension neural PCIe transfer labs (`cascade_socket_adapter.py`, `neural_socket_transfer_lab.py`). | Stdlib + NumPy |
| [`examples/`](examples/) | Runnable reference examples: zero-fork drop-in plugin ([`custom_plugin_engine.py`](examples/custom_plugin_engine.py), `unit_dimensional_converter`) and end-to-end client walkthrough ([`quickstart_client.py`](examples/quickstart_client.py)). | Pure stdlib / NumPy |
| [`tests/`](tests/) | Comprehensive release-gate pytest suites (`test_exocore_full_suite.py`, `test_exocore_interfaces.py`, and extensibility/plugin verification tests). | `pytest` + NumPy (+ SciPy for full) |
| [`docs/`](docs/) | Playbooks and ecosystem references: [`CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md) and [`INTEGRATIONS.md`](docs/INTEGRATIONS.md). | Markdown |

---

## 5. Core Cognitive Subsystems

### 5.1 Sound-DNF Literal-Conjunction Router (`exocore/router.py`)
- Compiles every flagship, domain, superstack, and plugin regex predicate into an AST-verified Disjunctive Normal Form of mandatory lowercase ASCII literal conjunctions.
- Statically proves `always_on_rules == 0`: no engine can fire unconditionally or match empty/casual prompts.
- Evaluates casual prompts in `~0.01 ms` (`0/100` false fires) and ranks all `265/265` canonical domain probes `#1` with `45/45` (`100%`) natural-language domain recall.

### 5.2 704-ExoNode / 86-Bank Cognitive Mesh (`exocore/exonodes/mesh_704.py`)
- **Fused Algebraic Trunk (`ExoNodeFusedTrunk704`):** Kronecker + Butterfly + Clifford `Cl(3,1)` shared stem (`736` shared params) composed with `704` Tensor-Train MPS cores (`85` private params/node -> `821` effective params/node, `< 1,000`), compiled into one read-only float64 matrix multiplication (`< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon CPU, `< 1e-12` unfused parity).
- **Structural Geometry (`ExoNodeStructuralUpgradeLayer704`):** `HierarchicalBankCentroidRouter` (2-stage coarse-bank -> fine-node Cauchy-Schwarz branch-and-bound with `100%` recall), Löwdin `St(128, 86)` symmetric orthogonalization (`> 10^13x` cross-bank Gram decoherence), 64-D Parseval tight-frame whitening hitting the Welch bound, and `OnlineConformalNodeCalibrator` (split-conformal + IRLS Platt + anytime-valid Ville e-value supermartingale + ACI).
- **Bit-Exact Cross-Socket Transfer:** Freezes core buffers (`flags.writeable = False`) and re-fits only linear Neural PCIe adapters across hidden dimensions `5120 -> 2304 -> 2688 -> 3072` with `0.0` core diff and `0.0` output diff.

### 5.3 Prefix-Stable Prompt Caching, Compaction & Zero-Restart Reload (`exocore/server.py`)
- **Prefix Stability:** Keeps static system prompts and prior turns byte-identical at the request head while emitting `X-ExoCore-Prefix-Hash` and `X-ExoCore-Prefix-Cache` (`hit`/`miss`), enabling clean KV prefix reuse on `llama.cpp`, `vLLM`, `SGLang`, and cloud prompt caches.
- **Deterministic Trace Compaction (`POST /v1/exocore/compact` / `exocore compact`):** Compresses stale verbose tool outputs past `--keep-recent` turns into concise summaries with deterministic SHA-256 dedup pointers (preserving read-only vault semantics).
- **Live Runtime Reload (`POST /v1/exocore/reload`):** Thread-safely updates `system_addendum`, `max_selected_tools`, `max_tool_rounds`, `aux_roles`, and `tool_order_override` without restarting `exocore serve` or reloading upstream LLM weights.

### 5.4 Strictly Read-Only Offline Knowledge Vault (`exocore/vault_builder.py`, `exocore/engines/knowledge_vault_arv.py`)
- Compiles **1,539** original, cited STEM reference cards into a single zero-Docker SQLite WAL + FTS5 database with BM25 lexical ranking, deterministic STEM dense vectors, Reciprocal Rank Fusion (`k=60`), and split-conformal Epistemic-ARV claim verification.
- Opened strictly with `mode=ro` URI semantics inside `exocore serve` and `exocore mcp`; zero runtime database writes are permitted.

---

## 6. Security, Concurrency & Protocol Trust Boundaries

| Boundary | Enforcement Mechanism | Primary File(s) |
| :--- | :--- | :--- |
| **SSRF & Redirect Prevention** | Loopback-only upstream validation (`is_loopback_host`: `127.0.0.0/8`, `localhost`, `::1`) by default; `_NoRedirectHandler` blocks all HTTP `301`/`302`/`303`/`307`/`308` redirects; `urllib.request.ProxyHandler({})` disables ambient OS/env proxies; non-loopback forwarding requires explicit `--allow-non-loopback-upstream`. | [`exocore/server.py`](exocore/server.py) |
| **Strict Finite RFC-8259 JSON** | All HTTP, MCP, CLI, and engine responses serialize with `json.dumps(..., allow_nan=False)`. Malformed JSON, `NaN`, `±Infinity`, oversized bodies (`4 MiB` HTTP / `16 MiB` MCP), and excessive nesting (`depth > 32`, `nodes > 20,000`) fail closed. | [`exocore/server.py`](exocore/server.py), [`exocore/mcp_server.py`](exocore/mcp_server.py), [`exocore/fuzzer.py`](exocore/fuzzer.py) |
| **HTTP/1.1 Framing & Close-on-Error** | Explicit `protocol_version = "HTTP/1.1"`, exact `Content-Length`, `OPTIONS` CORS preflight (`204`), and `self.close_connection = True` on malformed headers, body errors, or upstream transport faults. | [`exocore/server.py`](exocore/server.py) |
| **Constant-Time Bearer Auth** | Optional `--api-key-file` / `EXOCORE_API_KEY` verified via `hmac.compare_digest` returning HTTP `401` across all `/v1/*` and `/mcp` endpoints (`/health` remains open; secrets are never logged or echoed). | [`exocore/server.py`](exocore/server.py) |
| **Recursive Workspace Path Confinement** | `--workspace-root` (enforced on BOTH `exocore mcp` AND `exocore serve` for HTTP `/mcp`) resolves canonical real paths (`Path.resolve()`), recursively checks path-like parameter keys, rejects `..` traversal, symlink escapes, and protected OS system roots (`/etc`, `/System`, `/usr`, `/proc`, `/sys`, `/root`). | [`exocore/mcp_server.py`](exocore/mcp_server.py), [`exocore/server.py`](exocore/server.py) |
| **Read-Only Vault Guard** | Knowledge Vault SQLite files are opened strictly `mode=ro` at runtime; mutating vault actions (`ingest_builtin`, `ingest_pack`) are blocked on MCP/HTTP surfaces. | [`exocore/mcp_server.py`](exocore/mcp_server.py), [`exocore/server.py`](exocore/server.py) |
| **Thread-Safe Concurrency** | Dynamic plugin registration, module/dispatcher/schema caches, runtime reload state, prefix-cache LRU tracking, and vault connection caches are guarded by `threading.RLock`. | [`exocore/engines/__init__.py`](exocore/engines/__init__.py), [`exocore/server.py`](exocore/server.py), [`exocore/mcp_server.py`](exocore/mcp_server.py) |
| **Zero Dynamic Code Execution** | Zero `eval()`, `exec()`, `pickle.load`/`loads()`, `marshal.loads()`, unsafe `yaml.load()`, `subprocess(..., shell=True)`, dynamic SQL string interpolation, or heavy ML imports anywhere in the codebase. | [`exocore/static_audit.py`](exocore/static_audit.py), [`exocore/cleanroom_audit.py`](exocore/cleanroom_audit.py) |

---

## 7. The 7 Non-Negotiable Invariants

Every pull request, engine addition, or plugin release must satisfy all 7 invariants:

| # | Invariant | Exact Pass Bar | Automated Verifier Command |
| :-: | :--- | :--- | :--- |
| 1 | **Zero Base-Weight Mutation** | `base_weight_mutation == 0.0`, `core_diff == 0.0`, `hard_override_triggered == False` | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli self-cert` |
| 2 | **Pure Stdlib + NumPy Core** | `227` core engines zero-SciPy (`38` explicitly marked `requires_scipy=True`); zero `torch`/`tensorflow`/`jax` imports | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-cleanroom` |
| 3 | **Zero Casual-Chat Drift & 100% Domain Recall** | `always_on_rules == 0`, `0/100` casual false fires (`0.0%`), `45/45` NL recall, `265/265` `#1` canonical probe rank, `X-ExoCore-Mode: raw` byte-identical | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py` |
| 4 | **Strict Finite JSON & Fail-Closed Resilience** | `allow_nan=False` everywhere, `0` crashes/NaNs/hangs/security breaches across 6 adversarial hazard families | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli fuzz --limit 5 --seed 107` |
| 5 | **Zero-Bloat Pure-Stdlib MCP Boot** | `< 20 ms` cold import (`< 60 ms` handshake), strictly `7` tools (`3,735` bytes total schema `< 6,000`), `ok: true` | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.mcp_server --self-test` |
| 6 | **Static Security & Hygiene Audits** | `0` AST security findings (`eval`/`exec`/`pickle`/`shell=True`/SQLi/secrets) and `0` PII/secret/license hits | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-static && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-cleanroom` |
| 7 | **Plugin Fail-Closed Isolation** | Plugins cannot shadow built-ins, must pass Sound-DNF (`always_on == 0`), declare `"items"` on array schemas, and dispatch finite JSON | `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli list-engines --plugin-dir examples --json` |

---

## Further Reading

- **[EXTENDING.md](EXTENDING.md)** — Grow and customize ExoCore in 5 minutes (zero-fork plugins, custom vaults, cognitive banks, proxy tuning, and AI agent blueprint).
- **[docs/CAPABILITY_LIFECYCLE.md](docs/CAPABILITY_LIFECYCLE.md)** — Step-by-step upstream add/modify/remove playbooks.
- **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)** — Copy-paste configurations for 25+ coding agents, IDEs, local runners, and cloud OpenAI-compatible APIs.
- **[SECURITY.md](SECURITY.md)** — Security model and private vulnerability reporting policy.
- **[REFERENCES.md](REFERENCES.md)** — Academic papers, mathematical foundations, and open standards citations.
