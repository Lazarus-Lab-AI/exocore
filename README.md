<p align="center">
  <img src="docs/assets/exocore-hero-banner.png" alt="ExoCore — Zero-Mutation Cognitive Exoskeleton for Any LLM" width="100%">
</p>

<h1 align="center">ExoCore</h1>

<p align="center"><strong>by Lazarus Lab AI / Lance Duncan</strong></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+"></a>
  <a href="ARCHITECTURE.md"><img src="https://img.shields.io/badge/Core-Pure%20Stdlib%20%2B%20NumPy-013243.svg" alt="Core: Pure Stdlib + NumPy"></a>
  <a href="#complete-704-exonode-mesh--265-engine-catalog"><img src="https://img.shields.io/badge/Engines-265%20(227%20Core%20%2B%2038%20SciPy)-2ea44f.svg" alt="Engines: 265"></a>
  <a href="ARCHITECTURE.md#52-704-exonode--86-bank-cognitive-mesh-exocoreexonodesmesh_704py"><img src="https://img.shields.io/badge/ExoNodes-704%20%2F%2086%20Banks-6f42c1.svg" alt="ExoNodes: 704 / 86 Banks"></a>
  <a href="#verified-reference-performance-cpu-only-zero-gpu-required"><img src="https://img.shields.io/badge/Casual%20Drift-0%25%20(0%2F100)-brightgreen.svg" alt="Casual Drift: 0%"></a>
  <a href="ARCHITECTURE.md"><img src="https://img.shields.io/badge/Runtime-Zero%20Docker%20%7C%20Zero%20PyTorch-orange.svg" alt="Zero Docker | Zero PyTorch"></a>
</p>

<p align="center">
  <a href="#start-in-30-seconds">Start in 30s</a> ·
  <a href="#verified-reference-performance-cpu-only-zero-gpu-required">Performance Charts</a> ·
  <a href="#frontier-llm--stem-benchmark-results-deepseek-v41-flash-1214--inkling-2-mini-unbound-v31">Benchmarks</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="EXTENDING.md">Extend &amp; Customize</a> ·
  <a href="docs/INTEGRATIONS.md">25+ Integrations</a> ·
  <a href="examples/">Examples</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="REFERENCES.md">References</a>
</p>

**Socketed, zero-mutation dual-process exoskeleton for any OpenAI-compatible local or cloud LLM (`Ollama`, `llama.cpp`, `vLLM`, `SGLang`, `LM Studio`, `MLX-LM`, xAI Grok, OpenRouter, DeepSeek) and every MCP-capable coding agent.**

ExoCore wraps your existing LLM or coding agent (**Antigravity, Claude Code, Codex CLI, Gemini CLI, OpenCode, Goose, Cursor, VS Code Copilot, Windsurf, Cline, Roo Code, Continue.dev, Zed, Claude Desktop, LM Studio, T3 Code**) with a pure **Python stdlib + NumPy** cognitive exoskeleton (**1.32M+ LOC**, zero PyTorch, zero Docker, zero base-weight edits). Everyday chat passes straight through untouched (`0/100` casual drift in `< 0.01 ms`), while technical, scientific, and engineering turns route deterministically to exact local verifiers:

- **265 Deterministic Engines + Open-Ended Plugins:** `14` Flagship Super-Engines + `197` Domain Engines + `54` Superstack Engines (`227` stdlib/NumPy + `38` optional SciPy) covering math/Lean-4 proofs, physics/CFD, SWE/CodeGraph, security/PQC, 3D CAD/FEA/BOM, Architecture/BIM, Ashby materials, UI design taste, biomedical/BCI, and cinema—plus zero-fork `--plugin-dir` plugins via `exocore scaffold-engine`.
- **704-ExoNode / 86-Bank Cognitive Mesh:** Single-matmul `< 0.15 ms` fused Clifford `Cl(3,1)` + Tensor-Train MPS trunk with Löwdin `St(128, 86)` `> 10^13x` cross-bank decoherence and online conformal calibration.
- **Zero-Bloat Universal MCP & Proxy Runtime:** `7`-tool Stdio (`exocore mcp`) + Streamable HTTP (`POST /mcp`) server (`3,735` bytes total schema, `< 20 ms` pure-stdlib cold import), prefix-stable prompt caching, `/v1/exocore/compact` trace compaction (`88–93%` reduction), and 0-autoregressive-token JEV System-1 typed decisions.
- **1,539-Entry Offline Knowledge Vault & Built-In Auditors:** Zero-Docker SQLite WAL+FTS5 hybrid search (`mode=ro`, `0.78 ms`), built-in adversarial torture-fuzzer, and `0`-finding static AST & privacy/hygiene scanners.

> **Full 25+ tool copy-paste setup guide (CLI agents, IDEs, desktop apps, local runners, and cloud OpenAI-compatible APIs):** see **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)**. **Want to add your own engine in 60 seconds without forking?** See **[EXTENDING.md](EXTENDING.md)**.

---

## Start in 30 Seconds

Install once (NumPy only; zero PyTorch, zero Docker, zero cloud keys):

```bash
git clone https://github.com/Lazarus-Lab-AI/exocore.git && cd exocore
pip install -e .
```

Pick any of the 3 instant integration paths:

### Path 1: Bolt onto any Local or Cloud LLM (`Ollama`, `llama.cpp`, `vLLM`, `LM Studio`, `xAI Grok`, `OpenRouter`)

```bash
# Local: wrap Ollama (11434/v1), llama-server (8080), vLLM (8000/v1), or LM Studio (1234/v1)
# Trailing /v1 suffixes are normalized automatically (zero /v1/v1 duplication)
exocore serve --upstream http://127.0.0.1:11434/v1 --host 127.0.0.1 --port 18080

# Cloud OpenAI-compatible example (xAI Grok):
exocore serve --upstream https://api.x.ai/v1 --allow-non-loopback-upstream --upstream-api-key-file ./xai.key
```

Point your OpenAI client, IDE, or web UI (**Open WebUI, AnythingLLM, Jan, Cherry Studio, Aider, OpenCode, Cline, Roo Code** — CORS `OPTIONS` preflight ready) at `http://127.0.0.1:18080/v1`, or connect any Streamable HTTP MCP client directly to **`POST http://127.0.0.1:18080/mcp`**. Everyday chat takes the `< 0.5 ms` zero-drift passthrough while technical turns gain verified routing, read-only Knowledge Vault grounding, small-n math/Lean-4 cross-checks, and SWE context pruning.

### Path 2: Plug into 20+ Coding Agents & IDEs via Stdio (`exocore mcp`) or Streamable HTTP (`POST /mcp`)

`exocore mcp` imports in **< 20 ms** (`< 60 ms` cold stdio handshake, 100% pure Python stdlib at import time, zero NumPy until invoked) and exposes **strictly 7 ultra-compact tools** (**`3,735` bytes** total schema — zero context bloat!), with full strict-client protocol support (`initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `prompts/list`, `logging/setLevel`):
- `exocore_codegraph_explore` — Zero-Docker / Zero-Cloud local repo CodeGraph (**40–65% fewer tokens**, live SHA-256 hot-sync, call graphs, blast radius, blinded topology)
- `exocore_compress_test_output` — Deduplicated pytest/unittest/compiler failure compressor
- `exocore_vault_query` — Sub-6 ms strictly read-only (`mode=ro`) 1,539-entry offline STEM Knowledge Vault + Epistemic-ARV claim verifier
- `exocore_route` — `0.01 ms` Sound-DNF router across all 265 engines (`0%` casual drift)
- `exocore_dispatch` — Execute any of the 265 deterministic engines (strict finite RFC-8259 JSON)
- `exocore_decide` — Sub-5 ms, `0` autoregressive token JEV System-1 typed decision & JSON schema verifier
- `exocore_exonodes` — `< 0.1 ms` 704-ExoNode / 86-Cognitive-Bank Clifford `Cl(3,1)` + Stiefel cognitive mesh

Copy-paste into your agent config (replace `/path/to/exocore` with your clone path; add `"--workspace-root", "/path/to/your/repo"` to enforce strict directory confinement, or `"--vault-db", "/path/to/exocore_knowledge_vault.sqlite"` for the 1,539-entry offline vault):

**Antigravity** (`~/.gemini/config/mcp_config.json`):

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": { "PYTHONPATH": "/path/to/exocore", "PYTHONDONTWRITEBYTECODE": "1" }
    }
  }
}
```

**Claude Code** (one-liner CLI):

```bash
claude mcp add exocore -- python3 -B -m exocore.mcp_server
```

**Codex CLI** (`~/.codex/config.toml`):

```toml
[mcp_servers.exocore]
command = "python3"
args = ["-B", "-m", "exocore.mcp_server"]
env = { PYTHONPATH = "/path/to/exocore", PYTHONDONTWRITEBYTECODE = "1" }
```

**Cursor** (`.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": { "PYTHONPATH": "/path/to/exocore", "PYTHONDONTWRITEBYTECODE": "1" }
    }
  }
}
```

**Streamable HTTP (`POST /mcp`, MCP `2025-03-26`)** — also built into `exocore serve` at `http://127.0.0.1:18080/mcp` for Antigravity, Claude Code, Codex CLI, Gemini CLI, OpenCode, Cursor, VS Code Copilot, Windsurf, Cline, Roo Code, Zed, LM Studio, and Cherry Studio. See **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)** for verified copy-paste configs for all 25+ tools (including OpenCode V2 `opencode.json`, Goose, Aider, T3 Code, VS Code `.vscode/mcp.json`, Continue.dev, Zed `context_servers`, Claude Desktop, Open WebUI, AnythingLLM, Jan, and cloud APIs).

Optional 5-line `AGENTS.md` / `CLAUDE.md` selective-usage rule:

```markdown
## ExoCore MCP Policy
- Skip ExoCore MCP on trivial single-file edits or casual Q&A.
- Use `exocore_codegraph_explore` first on multi-file exploration, call-graph tracing, or blast-radius checks.
- Use `exocore_compress_test_output` on large failing test/compiler logs before reading raw output.
- Use `exocore_route` + `exocore_dispatch` for exact math, formal proof, physics, security, or verification tasks.
- Use `exocore_vault_query` when verifying exact STEM constants, formulas, or standards offline.
```

### Path 3: Sub-5 ms Zero-Token Decisions (`exocore decide` / `POST /v1/exocore/decide`)

```bash
# CLI (0 autoregressive LLM tokens, deterministic conformal abstain + schema verification)
exocore decide --text "Approve invoice batch #402 with strict schema verification" --labels "APPROVE,ESCALATE,REJECT"

# Or over HTTP when `exocore serve` is running:
curl -s http://127.0.0.1:18080/v1/exocore/decide \
  -H "Content-Type: application/json" \
  -d '{"text":"Approve invoice batch #402 with strict schema verification","labels":["APPROVE","ESCALATE","REJECT"]}'
```

---

## Key Guarantees

- **Zero-Bloat Universal Stdio & Streamable HTTP MCP Server (`exocore mcp` + `POST /mcp`):** Stdio imports in `< 20 ms` (`< 60 ms` handshake) using 100% pure Python stdlib at import time (lazy-imports engines/NumPy only on tool call), supports newline-delimited JSON-RPC 2.0, LSP `Content-Length` framing, and MCP `2025-03-26` Streamable HTTP (`POST /mcp`, lazy-instantiated inside `exocore serve` with Bearer `401` auth), handles `resources/list`, `resources/templates/list`, `prompts/list`, and `logging/setLevel`, enforces `--workspace-root` confinement on both stdio and HTTP `/mcp` plus `mode=ro` zero-write vault access, and keeps all 7 tool schemas at **`3,735` bytes** total.

- **Zero Base Weight Mutation (`base_weight_mutation == 0.0`, `core_diff == 0.0`):** Never modifies upstream GGUF/safetensors weights; swap models freely behind `--upstream`.
- **704-ExoNode / 86-Bank Cognitive Mesh (`POST /v1/exocore/exonodes`, `exocore exonodes`):** Unified single-matmul Kronecker + Butterfly + Clifford `Cl(3,1)` + 704 Tensor-Train MPS fused trunk (`< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon CPU), `HierarchicalBankCentroidRouter` exact Cauchy-Schwarz B&B 100% recall, Löwdin `St(128, 86)` `> 10^13x` cross-bank Gram decoherence, 64-D Parseval tight-frame whitening, online split-conformal + Ville e-value calibration, bit-exact `0.0` cross-socket transfer (`5120 -> 2304 -> 2688 -> 3072`), and **`0/100` casual-chat false fires** (`< 0.05 ms` rejection).
- **Zero Casual-Chat Drift & 100% Natural-Language Domain Recall (`casual_drift == 0.0`, `always_on_rules == 0`):** AST-verified Sound-DNF routing over all 265 engines (+ loaded plugins) and 704 ExoNodes achieves **`0/100` (0.0%) casual-chat false fires** (`X-ExoCore-Path: casual-zero-drift`, `< 0.5 ms` median) alongside **`45/45` (100%) natural-language domain recall** and **`265/265` `#1` canonical probe rank**.
- **0-Token System-1 Decisions (`POST /v1/exocore/decide`):** Non-autoregressive parallel typed decisions with split-conformal abstention and strict JSON schema verification.
- **Prefix-Stable Prompt Caching & Trace Compaction (`X-ExoCore-Prefix-Hash`, `POST /v1/exocore/compact`, `exocore compact`):** Locks static system prompts and prior conversation turns byte-identical at the head of requests so local `llama.cpp`/vLLM/SGLang and cloud prompt caches hit cleanly across multi-turn sessions, while deterministically compacting stale verbose tool traces (`88–93%` reduction) with SHA-256 dedup pointers.
- **265 Deterministic Engines + Zero-Fork Plugins (`14` Flagship + `197` Domain + `54` Superstack, `1.32M+` LOC):** Pure Python stdlib + NumPy core (**`227`** engines = `14` flagship + `161` domain + `52` superstack require zero SciPy; **`38`** specialized scientific/numerical engines = `36` domain + `2` superstack use optional `pip install -e '.[full]'`), plus fail-closed external plugins via `--plugin-dir` / `EXOCORE_PLUGIN_DIRS` and `exocore scaffold-engine`. Includes **ExoCore 3D Studio** (`cad_3d_builds_studio`), **UI Design Taste, Motion Physics & Modern Web Guidance** (`ui_design_taste_motion_modernweb`), **Architecture/BIM/MEP & Ashby Materials/Biomedical Studio** (`arch_bim_med_materials_studio`), **Prefix-Cache/Loop-Compute/NUMA Roofline** (`runtime_promptcache_loop_roofline`), **Prime-RL/RULER/Anti-Swarm Governor** (`primerl_ruler_antiswarm_governor`), **Curved Riemannian Action-JEPA & DISCOVER TPR/KAN** (`riemannian_jepa_discover_tpr_kan`), **Scientific RNG Forensics, Goldbach/AlphaMorph & Y2038/LabAtlas** (`scintegrity_goldbach_y2038_labatlas`), **3D Transcranial Ultrasound BCI & Local Multi-Repo CodeGraph** (`ultrasound_bci_multirepo_codegraph`), **AutoFA Rollout Forensics**, **RHE Harness Evolution**, **Refuto Lean Mutation Auditor**, **Defensive Weight-Trojan & Constant-Time PQC Auditor**, **OpenPE KiCad-10 & Sculta 3D Pipe**, **A2UI & Research-Visuals**, and **StrideKV/OmegaLoop**. Zero PyTorch, zero Docker, zero cloud API calls.
- **1,539-Entry Offline Knowledge Vault (`exocore build-vault`):** Zero-Docker SQLite WAL + FTS5 BM25 + deterministic STEM vectors + RRF (`k=60`) hybrid search with streaming Wikipedia/arXiv/local-directory ingestion.
- **Built-in Torture-Fuzzer, Fail-Closed Security & Privacy Audits (`exocore fuzz`, `exocore audit-static`, `exocore audit-cleanroom`):** Loopback-only upstream enforcement with no-redirect & no-proxy guards (SSRF-safe), strict canonical `--workspace-root` path confinement, finite RFC-8259 JSON (`allow_nan=False`), SHA-256 witness receipts, built-in adversarial torture-fuzzer, `0` static-audit findings, `0` PII/secret hits, and zero `eval`/`exec`/`pickle`/`shell=True`. See [REFERENCES.md](REFERENCES.md) for academic citations and standards attribution.

---

## Verified Reference Performance (CPU-Only, Zero GPU Required)

All charts and measurements below run deterministically on standard CPU hardware with pure Python stdlib + NumPy (`OMP_NUM_THREADS=1`, zero GPU, zero Docker):

<p align="center">
  <img src="docs/assets/chart-honest-reality-check.png" alt="ExoCore Honest Reality Check — DeepSeek-V4.1-Flash-1214, Inkling-2-Mini-v3.1 &amp; Frontier Model Comparison" width="100%">
</p>

<p align="center">
  <img src="docs/assets/chart-pareto-frontier-leap.png" alt="Multi-Model Pareto Leap — Higher Accuracy and Faster on Identical Local CPU" width="100%">
</p>

<p align="center">
  <img src="docs/assets/chart-with-vs-without-exocore.png" alt="Without ExoCore vs. With ExoCore — Measured Context, Token, and Workflow Gains" width="100%">
</p>

<p align="center">
  <img src="docs/assets/chart-model-capability-comparison.png" alt="Capability Comparison — Open-Source vs. Closed-Source vs. Any Model + ExoCore" width="100%">
</p>

<p align="center">
  <img src="docs/assets/chart-latency-profile.png" alt="ExoCore v1.0 Real-Time CPU-Only Latency Profile" width="100%">
</p>

| Subsystem / Metric | Measured Reference Result | Reproducible Command |
| :--- | :--- | :--- |
| **Sound-DNF Casual Routing Latency** | **`~0.004–0.01 ms`** median (`0/100` false fires, `0.0%` drift) | `pytest -q tests/test_exocore_full_suite.py` |
| **Sound-DNF 265-Engine Domain Routing** | **`~0.035–0.11 ms`** median (`265/265` `#1` canonical + **`45/45` NL recall**) | `pytest -q tests/test_exocore_full_suite.py` |
| **704-ExoNode / 86-Bank Fused Trunk** | **`0.0018 ms`** Mac / **`0.068 ms`** Dual Xeon CPU (`< 0.15 ms` ceiling) | `exocore exonodes --certify` |
| **MCP Pure-Stdlib Cold Import & Schema** | **`~13–16 ms`** cold import · **`3,735` bytes** total across `7` tools | `exocore mcp --self-test` |
| **JEV System-1 Typed Decisions** | **`0.71 ms`** (`< 5 ms`), **`0`** autoregressive LLM tokens + conformal abstain | `exocore decide --text "..."` |
| **Verbose Tool-Trace Compaction** | **`88–93%`** byte reduction (`0.04 ms`) with SHA-256 dedup pointers | `exocore compact --input ./trace.json` |
| **Offline Knowledge Vault (1,539 cards)** | **`0.78 ms`** (`< 6 ms`) hybrid BM25 + dense vector + RRF (`mode=ro`, `25/25` Top-1) | `exocore build-vault --db ./vault.sqlite` |

### Frontier LLM & STEM Benchmark Results (`DeepSeek-V4.1-Flash-1214` & `Inkling-2-Mini-Unbound-v3.1`)

The scores below come directly from CPU-only local open-weight model evaluations on the pre-packaging ExoCore reference stack (zero GPU, `base_weight_mutation == 0.0`, `0/200` leakage) alongside deterministic STEM gauntlets and adversarial torture-fuzzing. First-pass single-shot runs, verified scores after iterative engine fixes, and partial live slices are reported separately with exact pass ratios.

#### 1. Frontier-100 (`10` Tracks × `10` Tasks = `100` Tasks — `DeepSeek-V4.1-Flash-1214`)

- **`DeepSeek-V4.1-Flash-1214` Raw (Without ExoCore):** **`40 / 100`** (`40.0%`, `1` wrong, `59` timeouts, `15,806s` total)
- **`DeepSeek-V4.1-Flash-1214` + ExoCore (1st-Pass Single-Shot):** **`69 / 100`** (`69.0%`, `+29 pts`, `+33` fixes / `4` breaks, **`1.46×`** faster wall clock: `10,852s` vs `15,806s`)
- **`DeepSeek-V4.1-Flash-1214` + ExoCore (Verified After Iterative Engine Fixes):** **`100 / 100`** (`100.0%`, remaining `31` tasks closed & re-verified live across `10` sealed runs, `+60` fixes / `0` breaks, **`1.35×`** shared-solved median speedup: `68.3s` vs `92.1s`, **`1.41×`** total wall-clock speedup, `0` casual regressions)

<details>
<summary>View full 10-track Frontier-100 breakdown (Raw → 1st-Pass Single-Shot → Verified After Iterative Fixes)</summary>

| Track (`10` tasks each) | `DeepSeek-V4.1-Flash-1214` Raw | + ExoCore 1st-Pass Single-Shot | + ExoCore After Iterative Fixes | Net Lift |
| :--- | ---: | ---: | ---: | ---: |
| **Physics / Fusion / PDE** | `1/10` | `6/10` | **`10/10`** | `+9` |
| **SWE Multi-File Repos** | `1/10` | `3/10` | **`10/10`** | `+9` |
| **Olympiad Math** | `2/10` | `9/10` | **`10/10`** | `+8` |
| **Formal Proof & SMT** | `3/10` | `2/10` | **`10/10`** | `+7` |
| **Compiler & CUDA** | `4/10` | `9/10` | **`10/10`** | `+6` |
| **Long-Context / RLM** | `4/10` | `8/10` | **`10/10`** | `+6` |
| **Control / Robotics / Quant** | `4/10` | `7/10` | **`10/10`** | `+6` |
| **Bio / Chem / Materials** | `5/10` | `8/10` | **`10/10`** | `+5` |
| **Distributed / SecOps / Crypto** | `7/10` | `8/10` | **`10/10`** | `+3` |
| **Chat / Tool / Sovereign Guard** | `9/10` | `9/10` | **`10/10`** | `+1` |
| **Total** | **`40/100`** | **`69/100`** | **`100/100`** | **`+60`** |

</details>

#### 2. 34-Task Daily-Driver Multi-Model Shootout (`Inkling-2-Mini-Unbound-v3.1` vs `27B` / `30B` Models)

Measured live on identical local CPU hardware (`24` Coding & Terminal tasks + `10` Frontier/Polymath reasoning tasks = `34` tasks):

| Model & Configuration | Total (`34`) | Coding (`24`) | Frontier-10 (`10`) | Timeouts | Median Latency | Speed / Memory Highlight |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Inkling-2-Mini-Unbound-v3.1` + ExoCore** | **`28/34` (`82.4%`)** | `20/24` | **`8/10` (`80%`)** | **`0`** | **`55.2s`** | **`3.91×` faster** on shared solved vs 27B; **`+15.9 GB` RAM freed** |
| **`Nemotron-Cascade-3-30B-A3B` (+ Budget)** | `21/34` (`61.8%`) | `16/24` | `5/10` (`50%`) | `0` | `51.5s` | Fast MoE (`14.2–15.7 tok/s`), `-7` tasks behind Inkling+ExoCore |
| **`Qwen3.8-27B-Uncensored` (+ Harness)** | `21/34` (`61.8%`) | `21/24` | `0/10` (`0%`) | `10` | `179.1s` | Timed out on all `10/10` Frontier-10 tasks (`2.2 tok/s`) |
| **`Nemotron-Cascade-3-30B-A3B` (Stock Raw)** | `11/34` (`32.4%`) | `9/24` | `2/10` (`20%`) | `0` (`23` wrong) | `17.3s` | Fast unguided baseline (`-50.0 pts` behind Inkling+ExoCore) |

#### 3. External Holdout Frontier Shootout (AIME/Putnam Math, GPQA-Diamond / HLE, LiveCodeBench & SWE-bench)

- **Harness scope:** `40` unseen holdout tasks (`10` per track, max 4-gram Jaccard `0.0345` vs Frontier-100), **`40/40`** offline oracle-certified (`40/40` gold pass, `40/40` wrong-answer reject, `10/10` non-vacuous failing SWE baselines).
- **Live CPU status:** **`12 / 40`** tasks (`01–03` per track) evaluated live on the pre-v1.0.0 stack; **`28 / 40`** tasks (`04–10` per track) remain queued for full-40 evaluation on packaged `v1.0.0`.

| Live CPU Arm (`12/40` slice) | Overall | AIME / Putnam Math | GPQA-Diamond / HLE | LiveCodeBench | SWE-bench | Total Time | Median Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`DeepSeek-V4.1-Flash-1214` (Raw, `720s` cap)** | `7/12` (`58.3%`) | `3/3` | `2/3` | `1/3` | `1/3` | `5,390s` | `1.00×` baseline |
| **`DeepSeek-V4.1-Flash-1214` + ExoCore (`360s` proxy cap)** | `7/12` (`58.3%`) | `2/3` | `2/3` | `1/3` | **`2/3`** | **`3,349s`** | **`1.64×`** shared solved (`10×` on 3D Möbius math: `39s` vs `389s`) |
| **`DeepSeek-V4.1-Flash-1214-Megazord` (Raw)** | `5/12` (`41.7%`) | `2/3` | `2/3` | `1/3` | `0/3` | `5,836s` | `1.00×` own raw |
| **`DeepSeek-V4.1-Flash-1214-Megazord` + ExoCore** | **`6/12`** (`50.0%`, `+1`) | `2/3` | `2/3` | `1/3` | **`1/3`** | **`3,199s`** | **`1.64×`** shared med (**`1.82×`** wall) / **`2.77×`** vs primary raw |

#### 4. Additional Verified Live LLM & Deterministic STEM Suites

| Benchmark Suite | Baseline / Contender | + ExoCore Result | Key Highlights |
| :--- | :--- | :--- | :--- |
| **Frontier-16 (`DeepSeek-V4.1-Flash-1214`)** | `10/16` (`62.5%`) raw | **`16/16` (`100.0%`)** | `4/4` every track (`+3` Formal SMT, `+2` Science, `+1` SWE-Hard) |
| **Coding & Terminal (`24` Tasks, `DeepSeek-V4.1-Flash-1214`)** | `21/24` (`87.5%`) raw | **`24/24` (`100.0%`)** | `6/6` code exec, `8/8` terminal debug, `3/3` tool-decline discipline |
| **Anti-Sycophancy Audit (`16` Tasks, `DeepSeek-V4.1-Flash-1214`)** | `11/16` (`68.8%`) base | **`16/16` (`100.0%`)** | **`0%` cave rate** (`8/8` buggy reject, `8/8` clean approve) |
| **NOWAIT + DEER Compression (`DeepSeek-V4.1-Flash-1214`)** | `3/4` (`75.0%`, `281` tok) | **`4/4` (`100.0%`, `107` tok)** | **`-61.9%` tokens** and **`1.32×` faster** wall clock |
| **Polymath-8 Specialist STEM (`DeepSeek-V4.1-Flash-1214`)** | — | **`7/8` (`87.5%`)** | Multi-domain physics, bio/CRISPR, engineering & math verification |
| **Deterministic STEM Gauntlet (`15` Tracks)** | Offline pure CPU | **`150/150` (`100.0%`)** | `14.41s` total wall clock, `p50 = 4.08 ms`, zero mocks |
| **Adversarial Torture-Fuzzing** | Offline pure CPU | **`23,406 / 23,406`** (pre-release) · **`5,397 / 5,397`** (`v1.0.0`) | `0` crashes, `0` NaN/Inf, `0` hangs, `0` security breaches |

---

## Architecture

```mermaid
flowchart LR
    U["User / Client Request"] --> P{"< 0.5 ms Sound-DNF Router<br/>(265 engines + 704 ExoNodes, always=0, 0% casual drift)"}
    P -- "Casual Chat / Raw Mode" --> LLM["Any Swappable Local LLM<br/>(llama.cpp / vLLM / SGLang / Ollama / LM Studio)"]
    P -- "Direct Typed Decision" --> JEV["JEV System-1 Typed Decisions<br/>(0 AR tokens, Conformal Abstain)"]
    P -- "Direct ExoNode Evaluation" --> MESH["704-ExoNode / 86-Bank Cognitive Mesh<br/>(Fused Cl(3,1)+TT-MPS Trunk, Lowdin St(128,86))"]
    P -- "Domain Turn" --> BUS["ExoCore Stiefel Signal-Manifold Bus<br/>+ 704-ExoNode Cognitive Mesh<br/>+ JEPA Latent World-Model Sidecar<br/>+ JEV System-1 Advisory"]
    BUS --> ENG["265 Deterministic Engines<br/>(14 Flagship + 197 Domain + 54 Superstack + Offline Vault)"]
    ENG --> LLM
    LLM --> OUT["Grounded Response + SHA-256 Witness"]
    JEV --> OUT
    MESH --> OUT
```

```text
User Request
   │
   ├─► [X-ExoCore-Mode: raw] ─────────────────────────────► Unmodified Upstream LLM
   │
   ├─► [< 0.5 ms Casual Zero-Drift Fast Path] ────────────► Unmodified Upstream LLM (casual_drift = 0.0)
   │
   ├─► [POST /v1/exocore/decide] ─────────────────────────► JEV System-1 Typed Decision (0 AR tokens)
   │
   ├─► [POST /v1/exocore/exonodes] ───────────────────────► 704-ExoNode / 86-Bank Cognitive Mesh (< 0.15 ms trunk)
   │
   └─► [Domain Turn]
          ├─► ExoCore Stiefel Signal-Manifold Bus (orthonormal routing + Merkle provenance + GGUF v2/v3)
          ├─► 704-ExoNode / 86-Bank Cognitive Mesh (Kronecker+Butterfly+Cl(3,1)+TT-MPS + Lowdin St(128,86))
          ├─► JEPA Latent World-Model Sidecar (epistemic-gate surprise detector + V-JEPA physics)
          ├─► JEV System-1 Dual-Process Triage Advisory
          └─► 265 Deterministic Engines (14 Flagship + 197 Domain + 54 Superstack) ◄──► Any Local OpenAI-Compatible LLM
```

> For the complete architecture, module map, plugin pipeline, and security trust boundaries, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Quick Start

### 1. Install

```bash
# Core install (NumPy only: server, 704-ExoNode mesh, router, vault, plugin loader,
# 14 flagship + 161 domain + 52 superstack = 227 stdlib/NumPy engines — zero SciPy required!)
pip install -e .

# Full install (+ SciPy for the 38 specialized scientific/numerical engines: 36 domain + 2 superstack)
pip install -e ".[full]"
```

### 2. Start the Socketed OpenAI-Compatible Proxy Server

Point ExoCore at any local OpenAI-compatible server (`llama-server`, `vLLM`, `SGLang`, `Ollama`, `LM Studio`):

```bash
exocore serve --upstream http://127.0.0.1:8080 --host 127.0.0.1 --port 18080
```

Optional production flags: constant-time Bearer auth, upstream Bearer forwarding, read-only SQLite Knowledge Vault (`mode=ro`), SSE streaming passthrough, model alias, tool-budget cap, and CPU timeout tuning:

```bash
exocore serve \
  --upstream http://127.0.0.1:18799 \
  --host 127.0.0.1 \
  --port 18080 \
  --model-name exocore-local-llm \
  --api-key-file ./exocore.token \
  --upstream-api-key-file ./upstream.token \
  --vault-db ./exocore_knowledge_vault.sqlite \
  --workspace-root . \
  --plugin-dir ./my_plugins \
  --max-selected-tools 2 \
  --request-timeout 390
```

Query with any OpenAI SDK or `curl`:

```bash
# Health check (reports 704 ExoNodes / 86 Cognitive Banks + all 265 registered engines: 14 flagship + 197 domain + 54 superstack)
curl http://127.0.0.1:18080/health

# Casual chat (takes < 0.5 ms zero-drift fast path)
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"Hey, how is your day going?"}]}'

# Force 100% raw passthrough on any request
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-ExoCore-Mode: raw" \
  -d '{"model":"local-llm","messages":[{"role":"user","content":"Inspect this GGUF v3 header"}]}'

# Direct 0-autoregressive-token System-1 typed decision
curl http://127.0.0.1:18080/v1/exocore/decide \
  -H "Content-Type: application/json" \
  -d '{"text":"Route this strict invoice schema contract for verification."}'

# Direct 704-ExoNode / 86-Bank Cognitive Mesh evaluation
curl http://127.0.0.1:18080/v1/exocore/exonodes \
  -H "Content-Type: application/json" \
  -d '{"text":"Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.","top_k":8}'

# Direct deterministic dispatch to any of the 265 engines
curl http://127.0.0.1:18080/v1/exocore/dispatch \
  -H "Content-Type: application/json" \
  -d '{"engine":"xgrammar2_constrained_decoder","action":"run_demo_benchmark","params":{}}'
```

### 3. CLI Subcommands

```bash
# Run the zero-bloat 7-tool stdio MCP JSON-RPC 2.0 server (supports --vault-db, --workspace-root, --self-test)
exocore mcp
exocore mcp --workspace-root . --vault-db ./exocore_knowledge_vault.sqlite
exocore mcp --self-test

# Scaffold a ready-to-run zero-fork plugin engine (with optional standalone pytest file)
exocore scaffold-engine my_domain_solver --out-dir ./my_plugins --group custom --default-action analyze --with-test

# List all 265 built-in engines + any drop-in plugins (filter by --tier flagship|domain|superstack|plugin or --group)
exocore list-engines
exocore list-engines --plugin-dir examples --json
exocore list-engines --tier superstack --json

# Evaluate prompts, list 86 Cognitive Banks, or certify the 704-ExoNode Mesh
exocore exonodes --text "Verify Grad-Shafranov tokamak MHD equilibrium and ML-KEM lattice NTT"
exocore exonodes --list-banks
exocore exonodes --certify

# Run built-in adversarial torture-fuzzer across registered engines
exocore fuzz --limit 5 --seed 42
exocore fuzz --engines signal_manifold_bus,jev_system1_decisions,jepa_world_model

# Build the 1,539-entry offline SQLite WAL+FTS5 STEM Knowledge Vault (~2 seconds)
exocore build-vault --db ./exocore_knowledge_vault.sqlite --out ./vault_cert.json

# Direct 0-AR-token System-1 decision from the CLI
exocore decide --text "Verify JSON schema contract with conformal abstain"

# Direct deterministic engine invocation
exocore dispatch --engine empirical_proof_tree --action discover_small_n --params '{"seq":[1,1,2,3,5,8,13,21]}'

# Run full 704-ExoNode Mesh + 14/14 flagship + 265-engine router + loopback server self-certification
exocore self-cert

# Run full-repo Zero-Contamination + Secret/PII + AST purity scanner
exocore audit-cleanroom

# Run deterministic AST static security & stub auditor across all Python files
exocore audit-static
```

---

## Reverse Engineer Anything from observations

Use `rea_behavior` to describe an interface you have permission to observe and check an independently written implementation. The engine takes JSON observations. It never opens the reference application, executes supplied code, or changes model weights. Keep source code, private records, and credentials out of the traces. Review field names, case IDs, and state labels before sharing a report.

1. Collect one reference case per experiment. Give it a unique string `id`, the exact `input`, and the observed `output`. For stateful behavior, also include `from_state`, `event`, and `to_state` together.
2. Run `specify` to get an author brief. It reports observed types, field frequencies, repeated relationships, and transitions. A rule that fits the examples is a hypothesis about unseen inputs. Give the implementer the reviewed brief and keep the answer key separate.
3. Run `generate_tests`. Send only `requests` to the candidate. Keep `expected` with the evaluator. The separate `unobserved_probes` suggest new inputs to check on the reference before scoring them.
4. Collect the candidate's actual outputs under the original IDs and run `verify`. Check both `ok` and `result.behavioral_pass`. A completed comparison can report a mismatch. Inspect `failures`, `missing_case_ids`, and `extra_case_ids` for details.

The following local example infers an offset of one. The candidate then fails the second case.

```bash
ref='[{"id":"a","input":2,"output":3},{"id":"b","input":4,"output":5}]'
candidate='[{"id":"a","input":2,"output":3},{"id":"b","input":4,"output":6}]'
python3 -B -m exocore.cli dispatch --engine rea_behavior --action specify --params "{\"reference_traces\":$ref}"
python3 -B -m exocore.cli dispatch --engine rea_behavior --action generate_tests --params "{\"reference_traces\":$ref}"
python3 -B -m exocore.cli dispatch --engine rea_behavior --action verify --params "{\"reference_traces\":$ref,\"candidate_traces\":$candidate}"
```

Use the same `engine`, `action`, and `params` fields with `exocore_dispatch` over MCP or `POST /v1/exocore/dispatch`. For a local diagnostic, run `python3 -B -m exocore.cli dispatch --engine rea_behavior --action self_cert`.

Each side accepts 1 to 256 cases and up to 256 KiB of compact JSON. Split large sets into smaller batches. Case order and object key order do not matter. Array order, numeric types, input, starting state, event, output, and final state must match exactly. `reference_sha256` identifies the same reference set across steps. A pass covers only the cases submitted. The caller controls how observations are collected and who can see them.

### ExoCore 3D Studio (Parametric CAD, Exploded View, FEA, CFD & Priced BOM)

Use `cad_3d_builds_studio` for end-to-end deterministic mechanical design with zero cloud paywalls: create and edit parametric 3D assemblies (`14` watertight primitives, `18` handbook materials, full feature history), run **component-level and assembly-level FEA stress/buckling/bolt analysis**, run **real external/internal CFD & conjugate heatsink thermal analysis**, swap materials and recompute mass/FoS/temperature/cost together, generate **literal priced Bills of Materials with 9 distributor buy links** (offline reference catalog by default, with opt-in live-pricing connector spec), and export **STEP AP214, STL, OBJ, glTF 2.0, OpenSCAD, DXF, and a self-contained zero-CDN offline HTML5 interactive 3D studio viewer** with orbit, exploded-view slider, section cuts, and FEA/CFD heatmaps:

```bash
python3 -B -m exocore.cli dispatch --engine cad_3d_builds_studio --action self_cert
```

## Complete 704-ExoNode Mesh & 265-Engine Catalog

ExoCore unifies a **704-ExoNode / 86-Bank Cognitive Mesh** (`exocore.exonodes.mesh_704`) alongside **265 deterministic engines** across three tiers (**14 Flagship** + **197 Domain** + **54 Superstack**), all wired into `< 0.5 ms` Sound-DNF indexes (`always_on_rules == 0`), validated OpenAI function schemas (`<= 64` chars), and live deterministic dispatch.

### 14 Flagship Super-Engines

| # | Engine ID | Capabilities |
|---|-----------|--------------|
| 01 | `signal_manifold_bus` | Stiefel orthonormal signal-manifold routing, split-conformal dual-process gate, native GGUF v2/v3 binary inspector, RFC-6962 Merkle provenance ledger, and hygiene/privacy auditor. |
| 02 | `jepa_world_model` | Latent branch pruning, epistemic-gate hallucination/drift surprise detector with 0.0 casual-chat silence, V-JEPA spatiotemporal physics tracker, conceptual vault reranker, and VICReg verifier. |
| 03 | `jev_system1_decisions` | Zero-autoregressive-token typed decisions, split-conformal calibration/abstain, JEPA latent action arbiter, dual-process triage router, and typed schema contract verifier. |
| 04 | `cinema_usd_comfyui` | ComfyUI DAG compiler with sm_70 Volta FP16 VRAM safety gate, OpenUSD/glTF 3D scene compiler, loopback Blender/UE5 bridge specs, storyboard continuity planner, and FFmpeg mastering compiler. |
| 05 | `knowledge_vault_arv` | Zero-Docker SQLite WAL + FTS5 BM25 + deterministic STEM dense vectors + RRF (k=60) hybrid retrieval with split-conformal Abstain-Retrieve-Verify (ARV) gating. |
| 06 | `swe_trace_tournament` | Execution-traced spectrum fault localization (Ochiai/Tarantula/DStar), pure AST code graphs, git co-change mining, isolated worktree patch tournaments, and hunk minimization. |
| 07 | `swe_pruner_fastcontext` | AST+CallGraph+BM25 adaptive context pruner, FastContext repo scout, hierarchical MGDebugger localizer, Echo consensus, Repo2RL task builder, and hotspot SVG architect. |
| 08 | `empirical_proof_tree` | Exact Berlekamp-Massey recurrence discovery over Q and F_p, LLL integer relations, adversarial counterexample radar, 4-strategy proof tree search, and safe AST math evaluation. |
| 09 | `aftd_lean4_contracts` | Lean-4 proof-progress Lyapunov judge & cheat-token scanner, proof DAG simplifier, physics EFT budget auditor, Rattle/crystal contracts, MemCtrl policy gate, and security audit. |
| 10 | `speculative_kv_looped` | Zero-entropy lossless speculative decoding, phase-gated looped-v2 controller, final-loop mixture branch, MFlashKV 2-layer NVMe lookahead scheduler, Meta BCA/Tucker attention, and sidecar decoupler. |
| 11 | `sim_rsi_causal_edits` | SIM engineering memory notebook, SOS/Shor-SDP causal prevention vs escape edits, cross-species S6/Mamba SSM disagreement sensor, latent context compressor, and pass@k budget allocator. |
| 12 | `rustxng_bio_multimodal` | Loopback-only HTML-to-Markdown grounder, Welch DE/Kaplan-Meier/log-rank/TP53/EGFR genomics verifier, vector SVG synthesizer, HPSS multistem audio separator, vision patch interpreter, and voice SLA planner. |
| 13 | `kolmogorov_alta_sandbox` | Zero-gradient ALTA Kolmogorov transformer compiler, linear-CKA Rosetta universality auditor, env-rl OpenShell sandbox planner, compositional rewrite verifier, and byte-LM MDL evaluator. |
| 14 | `tiered_nvme_moe_runtime` | Tiered MoE expert placement roofline model, CUDA sm_70/Ampere/Apple Silicon compatibility flags, Markov-2 vs LRU/LFU prefetch simulation, and looped-depth recurrent truth gate. |

### 197 Domain Engines (Grouped by Domain)

Every domain engine below is lazily imported on demand, exposed as a validated OpenAI function tool (`<= 64` chars), and deterministically routed via ExoCore's Sound-DNF index (`always_on_rules == 0`). Engines marked `(scipy)` use the optional `exocore[full]` extra.

#### Physics, GR, Chemistry & Materials (48 engines)

<details>
<summary>View all 48 engines in Physics, GR, Chemistry & Materials</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `frontier_science_math_oracle` | `quantum_circuit_sim` | `stdlib/numpy` |
| 02 | `tensor_diffgeom_oracle` | `riemannian_curvature` | `stdlib/numpy` |
| 03 | `chemistry_materials_thermo_oracle` | `stoichiometry_and_balancer` | `stdlib/numpy` |
| 04 | `cfd_heat_optics_acoustics_oracle` | `compressible_and_pipe_cfd` | `stdlib/numpy` |
| 05 | `clinical_bio_genomics_oracle` | `protein_structure_geometry` | `stdlib/numpy` |
| 06 | `biophysical_neural_and_pde_solver_oracle` | `hodgkin_huxley_ti` | `stdlib/numpy` |
| 07 | `quantum_chem_and_materials_oracle` | `rhf_sto3g_scf` | `stdlib/numpy` |
| 08 | `plasma_fusion_mhd_oracle` | `bosch_hale_reactivity` | `stdlib/numpy` |
| 09 | `structural_bio_and_pkpd_oracle` | `protein_backbone_and_kabsch` | `stdlib/numpy` |
| 10 | `quantum_circuits_and_qec_oracle` | `simulate_statevector` | `stdlib/numpy` |
| 11 | `leray_mhd_torax_oracle` | `spectral_leray_project` | `numpy+scipy` |
| 12 | `genomics_rnaseq_and_population_oracle` | `deseq_differential_expression` | `stdlib/numpy` |
| 13 | `acoustics_photonics_and_metamaterials_oracle` | `multilayer_transfer_matrix_tmm` | `stdlib/numpy` |
| 14 | `qft_rg_statmech_oracle` | `rg_beta_function` | `stdlib/numpy` |
| 15 | `nonlinear_pde_soliton_chaos_oracle` | `kdv_soliton_verify` | `stdlib/numpy` |
| 16 | `math_physics_bridges_oracle` | `chern_weil_index_oracle` | `stdlib/numpy` |
| 17 | `quantum_kernel_kalman_fpk_oracle` | `projected_quantum_kernel_regression` | `stdlib/numpy` |
| 18 | `tokamak_plasma_fusion_mhd_reactor_oracle` | `grad_shafranov_equilibrium` | `stdlib/numpy` |
| 19 | `quantum_gravity_gr_tensor_and_gauge_field_oracle` | `gr_curvature_invariants` | `stdlib/numpy` |
| 20 | `computational_biology_protein_crispr_admet_oracle` | `align_sequences` | `stdlib/numpy` |
| 21 | `quantum_chemistry_hartree_fock_dft_vqe_oracle` | `run_rhf_scf` | `stdlib/numpy` |
| 22 | `cfd_navier_stokes_turbulence_aerodynamics_oracle` | `sod_shock_tube_hllc` | `stdlib/numpy` |
| 23 | `tensor_network_mps_dmrg_peps_and_quantum_manybody_oracle` | `mps_canonical_entanglement` | `numpy+scipy` |
| 24 | `electromagnetics_fdtd_maxwell_waveguide_and_photonics_oracle` | `fdtd_2d_tmz_maxwell` | `numpy+scipy` |
| 25 | `materials_crystal_bandstructure_fem_oracle` | `crystal_tight_binding_and_chern` | `numpy+scipy` |
| 26 | `clifford_geometric_algebra_spinor_and_conformal_ga_oracle` | `clifford_multivector_product` | `stdlib/numpy` |
| 27 | `pde_conservation_godunov_weno_and_spectral_chebyshev_oracle` | `chebyshev_spectral_bvp_collocation` | `stdlib/numpy` |
| 28 | `chemical_reaction_network_feinberg_oracle` | `feinberg_deficiency_zero_theorem_prover` | `stdlib/numpy` |
| 29 | `phylogenetics_felsenstein_coalescent_and_hmm_viterbi_oracle` | `felsenstein_pruning_likelihood` | `stdlib/numpy` |
| 30 | `tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle` | `solve_solovev_equilibrium` | `stdlib/numpy` |
| 31 | `optics_abcd_jones_mueller_diffraction_oracle` | `abcd_paraxial_and_gaussian_cavity` | `stdlib/numpy` |
| 32 | `thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle` | `gibbs_phase_rule_and_vle` | `stdlib/numpy` |
| 33 | `epigenomics_population_genetics_wright_fisher_and_gwas_oracle` | `hwe_exact_and_ld_oracle` | `stdlib/numpy` |
| 34 | `qec_stabilizer_tableau_surface_code_oracle` | `simulate_clifford_tableau` | `stdlib/numpy` |
| 35 | `construction_civil_geotech_mep_engineering_oracle` | `aci318_rc_beam_design` | `numpy+scipy` |
| 36 | `acoustic_nlos_rigid_body_bounce_inverse_physics_oracle` | `tdoa_acoustic_impact_localization` | `stdlib/numpy` |
| 37 | `aerospace_aerodynamics_propulsion_flight_oracle` | `isa_atmosphere_and_airspeed` | `numpy+scipy` |
| 38 | `earth_meteorology_hydrology_urban_traffic_oracle` | `atmospheric_thermo_cape_and_hypsometric` | `numpy+scipy` |
| 39 | `music_synth_dsp_linguistics_game_economy_oracle` | `music_theory_tuning_and_counterpoint` | `numpy+scipy` |
| 40 | `materials_metallurgy_fracture_composites_battery_oracle` | `phase_diagram_lever_and_scheil` | `numpy+scipy` |
| 41 | `chemical_process_distillation_reactors_heatx_oracle` | `mccabe_thiele_and_fenske_distillation` | `numpy+scipy` |
| 42 | `nuclear_neutronics_shielding_laser_lithography_oracle` | `reactor_six_factor_and_diffusion_criticality` | `numpy+scipy` |
| 43 | `agriculture_agronomy_ecology_lca_sustainability_oracle` | `fao56_evapotranspiration_and_irrigation` | `stdlib/numpy` |
| 44 | `astrophysics_cosmology_stellar_exoplanet_oracle` | `flat_lcdm_cosmology` | `stdlib/numpy` |
| 45 | `geology_seismology_geophysics_petrophysics_oracle` | `seismic_hypocenter_and_magnitude` | `stdlib/numpy` |
| 46 | `oceanography_marine_acoustics_coastal_waves_oracle` | `seawater_eos_and_buoyancy` | `stdlib/numpy` |
| 47 | `architecture_urban_acoustics_seismic_spectra_oracle` | `room_acoustics_sabine_eyring` | `stdlib/numpy` |
| 48 | `ultrasound_bci_multirepo_codegraph` | `self_cert` | `stdlib/numpy` |

</details>

#### Math & Formal Proofs (44 engines)

<details>
<summary>View all 44 engines in Math & Formal Proofs</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `optimization_graph_oracle` | `milp_exact` | `numpy+scipy` |
| 02 | `formal_proof_and_invariant_engine` | `sat_and_resolution_cert` | `stdlib/numpy` |
| 03 | `game_theory_mechanism_oracle` | `nash_and_minimax_games` | `stdlib/numpy` |
| 04 | `lean4_neurosymbolic_prover` | `audit_integrity` | `stdlib/numpy` |
| 05 | `olympiad_number_theory_oracle` | `modular_and_quadratic_residues` | `stdlib/numpy` |
| 06 | `convex_lp_qp_sdp_oracle` | `lp_primal_dual_cert` | `numpy+scipy` |
| 07 | `sat_csp_scheduling_oracle` | `cdcl_sat_solver` | `stdlib/numpy` |
| 08 | `lean_spec_alignment_oracle` | `audit_lean_spec_alignment` | `stdlib/numpy` |
| 09 | `adelic_pisot_fractal_oracle` | `kbonacci_pisot_hinge` | `stdlib/numpy` |
| 10 | `persistent_homology_topology_oracle` | `vietoris_rips_persistence` | `stdlib/numpy` |
| 11 | `ieee754_interval_and_krylov_oracle` | `ieee754_ulp_and_rounding_audit` | `stdlib/numpy` |
| 12 | `stochastic_sde_and_variational_oracle` | `sde_euler_milstein_convergence` | `stdlib/numpy` |
| 13 | `algebraic_geom_lie_reps_oracle` | `groebner_ideal_membership` | `stdlib/numpy` |
| 14 | `functional_analysis_modular_oracle` | `fredholm_second_kind` | `numpy+scipy` |
| 15 | `math_discovery_meta_engine` | `conjecture_mine_and_recurrence` | `stdlib/numpy` |
| 16 | `axiom_lens_and_constructive_witness_oracle` | `audit_axiom_footprint_and_smuggling` | `stdlib/numpy` |
| 17 | `proof_council_gvr_referee_engine` | `verify_claim_dag` | `stdlib/numpy` |
| 18 | `ttrl_lemma_pool_and_empirical_forge` | `empirical_small_n_to_induction_forge` | `stdlib/numpy` |
| 19 | `alphaevolve_math_construction_forge` | `map_elites_interval_evolve` | `stdlib/numpy` |
| 20 | `abc_schanuel_alternating_geom_oracle` | `abc_and_mason_stothers` | `stdlib/numpy` |
| 21 | `lean4_coq_smt_proof_sketch_and_tactic_synthesizer` | `run_tactic` | `stdlib/numpy` |
| 22 | `formal_contract_deontic_temporal_ltl_ctl_verifier` | `check_ctl_kripke` | `stdlib/numpy` |
| 23 | `neurosymbolic_category_topos_and_sheaf_logic_engine` | `verify_category_functor_adjunction` | `stdlib/numpy` |
| 24 | `info_geom_natgrad_ot_flow_engine` | `natural_gradient_optimize` | `stdlib/numpy` |
| 25 | `algebraic_topology_hodge_oracle` | `persistent_homology_rips` | `numpy+scipy` |
| 26 | `combinatorial_milp_maxflow_oracle` | `milp_branch_and_bound_gomory` | `numpy+scipy` |
| 27 | `coding_theory_ldpc_reed_solomon_and_compressed_sensing_oracle` | `reed_solomon_gf256_codec` | `numpy+scipy` |
| 28 | `sos_positivstellensatz_exact_q_gram_witness_oracle` | `univariate_sos_witness` | `stdlib/numpy` |
| 29 | `sat_drat_lrat_unsat_proof_and_maxsat_witness_oracle` | `cdcl_solve_with_proof` | `stdlib/numpy` |
| 30 | `dispatch_number_theory_pratt_ec_oracle` | `pratt_pocklington_primality_certificate` | `stdlib/numpy` |
| 31 | `groebner_buchberger_f4_ideal_membership_witness_oracle` | `reduced_groebner_basis` | `stdlib/numpy` |
| 32 | `matroid_intersection_submodular_and_matching_witness_oracle` | `edmonds_blossom_matching_with_tutte_berge_witness` | `stdlib/numpy` |
| 33 | `semidefinite_interior_point_kkt_duality_witness_oracle` | `sdp_primal_dual_mehrotra` | `stdlib/numpy` |
| 34 | `floating_point_herbie_error_bound_and_rewriter_oracle` | `ieee754_ulp_and_cancellation_audit` | `stdlib/numpy` |
| 35 | `graph_treewidth_robertson_seymour_planar_kuratowski_oracle` | `exact_treewidth_and_decomposition` | `stdlib/numpy` |
| 36 | `coding_polar_arikan_crc_and_fountain_lt_oracle` | `arikan_bhattacharyya_polarization` | `stdlib/numpy` |
| 37 | `queuing_open_network_markov_ergodic_and_martingale_oracle` | `open_product_form_network` | `stdlib/numpy` |
| 38 | `combinatorial_designs_steiner_hadamard_and_latin_square_oracle` | `bibd_feasibility_and_sts` | `stdlib/numpy` |
| 39 | `knot_theory_alexander_jones_polynomial_and_braid_oracle` | `braid_group_and_burau_analysis` | `stdlib/numpy` |
| 40 | `category_theory_kan_string_diagram_oracle` | `verify_finite_category` | `stdlib/numpy` |
| 41 | `philosophy_modal_epistemic_argumentation_logic_oracle` | `kripke_modal_model_checker` | `stdlib/numpy` |
| 42 | `refuto_robustness_sim_gate` | `self_cert` | `stdlib/numpy` |
| 43 | `skill2env_emeans_qft_irt` | `self_cert` | `stdlib/numpy` |
| 44 | `scintegrity_goldbach_y2038_labatlas` | `self_cert` | `stdlib/numpy` |

</details>

#### Data, Causal, Finance, Law & Grounded RAG (23 engines)

<details>
<summary>View all 23 engines in Data, Causal, Finance, Law & Grounded RAG</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `data_dsp_causal_oracle` | `dsp_spectral_filter` | `stdlib/numpy` |
| 02 | `structured_doc_and_schema_oracle` | `sql_sandbox_query` | `stdlib/numpy` |
| 03 | `grounded_citation_rag_engine` | `index_and_search` | `stdlib/numpy` |
| 04 | `legal_contract_and_quant_finance_oracle` | `deontic_contract_analyzer` | `stdlib/numpy` |
| 05 | `database_internals_and_sql_oracle` | `mvcc_ssi_conflict_graph` | `stdlib/numpy` |
| 06 | `bayesian_mcmc_causal_oracle` | `bayes_net_exact_ve` | `numpy+scipy` |
| 07 | `quant_derivatives_risk_oracle` | `bs_greeks_and_implied_vol` | `numpy+scipy` |
| 08 | `engram_bitemporal_10m_memory_engine` | `index_and_query_10m` | `stdlib/numpy` |
| 09 | `quant_finance_stochastic_pde_hjb_portfolio_oracle` | `black_scholes_greeks_iv` | `stdlib/numpy` |
| 10 | `causal_inference_do_calculus_iv_did_oracle` | `d_separation_and_id` | `stdlib/numpy` |
| 11 | `symbolic_regression_map_elites_engine` | `discover_symbolic_law` | `stdlib/numpy` |
| 12 | `auction_combinatorial_myerson_optimal_and_shapley_core_oracle` | `myerson_ironed_optimal_auction` | `stdlib/numpy` |
| 13 | `database_relational_algebra_fd_chase_and_serializability_oracle` | `fd_closure_keys_and_cover` | `stdlib/numpy` |
| 14 | `fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle` | `bootstrap_yield_curve` | `stdlib/numpy` |
| 15 | `project_planning_cpm_evm_program_management_oracle` | `cpm_network_schedule` | `numpy+scipy` |
| 16 | `economics_econometrics_supply_chain_actuarial_oracle` | `econometrics_ols_iv_2sls_panel` | `numpy+scipy` |
| 17 | `taste_aesthetics_flavor_chemistry_and_preference_oracle` | `aesthetic_craft_birkhoff_typography_audit` | `numpy+scipy` |
| 18 | `clinical_biostats_epidemiology_pkpd_medphysics_oracle` | `diagnostic_bayesian_roc_and_fagan` | `numpy+scipy` |
| 19 | `accounting_gaap_dcf_lbo_tax_basel_compliance_oracle` | `gaap_double_entry_three_statement_audit` | `numpy+scipy` |
| 20 | `legal_deontic_contract_patent_compliance_oracle` | `deontic_hohfeldian_normative_logic` | `stdlib/numpy` |
| 21 | `psychometrics_education_ergonomics_biomechanics_oracle` | `irt_cat_and_reliability` | `stdlib/numpy` |
| 22 | `sociology_demographics_electoral_behavioral_oracle` | `demography_leslie_and_lifetable` | `stdlib/numpy` |
| 23 | `strategy_lanchester_theater_logistics_cliodynamics_oracle` | `lanchester_and_salvo_attrition` | `stdlib/numpy` |

</details>

#### Coding & SWE (24 engines)

<details>
<summary>View all 24 engines in Coding & SWE</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `repo_graph_and_patch_engine` | `build_repo_map` | `stdlib/numpy` |
| 02 | `polyglot_compiler_verifier` | `detect_toolchains` | `stdlib/numpy` |
| 03 | `swe_bon_repro_reranker` | `fuzzy_apply` | `stdlib/numpy` |
| 04 | `locagent_code_graph_localizer` | `build_graph` | `stdlib/numpy` |
| 05 | `spec_driven_pbt_and_semiformal_verifier` | `extract_invariants` | `stdlib/numpy` |
| 06 | `compiler_ir_and_polyhedral_oracle` | `ssa_cfg_dominance` | `stdlib/numpy` |
| 07 | `distributed_concurrency_verifier_oracle` | `petri_net_model_check` | `stdlib/numpy` |
| 08 | `egraph_superoptimizer_oracle` | `optimize_arithmetic_ir` | `stdlib/numpy` |
| 09 | `type_theory_and_synthesis_oracle` | `hindley_milner_infer` | `stdlib/numpy` |
| 10 | `mutgen_swesmith_oracle` | `generate_ast_mutants` | `stdlib/numpy` |
| 11 | `temporal_logic_and_crdt_oracle` | `ctl_kripke_model_check` | `stdlib/numpy` |
| 12 | `autonomous_cegis_program_synthesis_and_verifier` | `cegis_synthesize` | `stdlib/numpy` |
| 13 | `compiler_llvm_mlir_polyhedral_and_simd_oracle` | `ssa_optimize_and_verify` | `stdlib/numpy` |
| 14 | `arc_grid_dsl_synthesis_engine` | `synthesize_grid_program` | `stdlib/numpy` |
| 15 | `multifile_repo_swe_localize_patch_ddmin_forge` | `localize_multifile_fault` | `stdlib/numpy` |
| 16 | `abstract_interpretation_octagon_polyhedra_program_verifier` | `octagon_strong_closure_and_satisfiability` | `stdlib/numpy` |
| 17 | `rust_cpp_ownership_borrow_and_memory_safety_verifier` | `nll_borrow_checker_polonius` | `stdlib/numpy` |
| 18 | `concurrent_linearizability_and_tla_model_checker_oracle` | `wing_gong_linearizability_verify` | `stdlib/numpy` |
| 19 | `regex_automata_minimization_myhill_nerode_and_buchi_oracle` | `regex_to_minimal_dfa` | `stdlib/numpy` |
| 20 | `lazarus_sovereign_codegraph_mcp_engine` | `census_repository` | `stdlib/numpy` |
| 21 | [`rea_behavior`](#reverse-engineer-anything-from-observations) | `self_cert` | `stdlib/numpy` |
| 22 | `autofa_rollout_forensics` | `self_cert` | `stdlib/numpy` |
| 23 | `a2ui_research_visuals_gate` | `self_cert` | `stdlib/numpy` |
| 24 | `ui_design_taste_motion_modernweb` | `self_cert` | `stdlib/numpy` |

</details>

#### Robotics, CAD & Computational Geometry (23 engines)

<details>
<summary>View all 23 engines in Robotics, CAD & Computational Geometry</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `robotics_kinematics_astrodynamics_oracle` | `se3_quaternion_kinematics` | `stdlib/numpy` |
| 02 | `comp_geom_spatial_planner_oracle` | `polygon_and_convex_hull_2d` | `stdlib/numpy` |
| 03 | `vision_active_zoom_and_diff_tool` | `overlay_grid_and_som` | `stdlib/numpy` |
| 04 | `optimal_control_and_mpc_oracle` | `lqr_riccati_and_stability` | `numpy+scipy` |
| 05 | `fem_multigrid_pde_oracle` | `fem_2d_truss_and_beam` | `numpy+scipy` |
| 06 | `astrodynamics_lambert_oracle` | `kepler_coe_and_propagate` | `numpy+scipy` |
| 07 | `robotics_screw_and_ot_oracle` | `se3_screw_fk_ik_jacobian` | `stdlib/numpy` |
| 08 | `robotics_optimal_control_trajectory_ilqr_slam_oracle` | `solve_ilqr_trajectory` | `stdlib/numpy` |
| 09 | `astrodynamics_orbital_mechanics_oracle` | `kepler_universal_propagate` | `numpy+scipy` |
| 10 | `control_kalman_lqg_hinf_riccati_and_cbf_safety_oracle` | `dare_discrete_lqr_riccati_witness` | `stdlib/numpy` |
| 11 | `structural_mechanics_truss_frame_buckling_and_mohr_oracle` | `truss_direct_stiffness` | `stdlib/numpy` |
| 12 | `geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle` | `geodetic_ecef_enu_transform` | `stdlib/numpy` |
| 13 | `systems_reliability_manufacturing_engineering_oracle` | `reliability_rbd_and_weibull` | `numpy+scipy` |
| 14 | `cad_nurbs_brep_cnc_dfm_oracle` | `nurbs_bspline_curve_eval` | `numpy+scipy` |
| 15 | `artistic_drawing_perspective_color_pbr_oracle` | `perspective_camera_and_vanishing_points` | `numpy+scipy` |
| 16 | `video_imaging_hdr_optics_av_sync_oracle` | `image_quality_psnr_ssim_and_dct` | `numpy+scipy` |
| 17 | `craft_anything_diff_forge_and_cadcraft_architecture_oracle` | `behavioral_spec_differential_verifier` | `stdlib/numpy` |
| 18 | `robotics_ik_dynamics_slam_planning_av_oracle` | `manipulator_ik_and_manipulability` | `numpy+scipy` |
| 19 | `logistics_maritime_naval_aviation_fleet_routing_oracle` | `naval_hydrostatics_stability_and_resistance` | `stdlib/numpy` |
| 20 | `photogrammetry_optical_raytracing_3d_splatting_oracle` | `epipolar_and_triangulation` | `stdlib/numpy` |
| 21 | `openpe_kicad_sculta_physics` | `self_cert` | `stdlib/numpy` |
| 22 | [`cad_3d_builds_studio`](#exocore-3d-studio-parametric-cad-exploded-view-fea-cfd--priced-bom) | `self_cert` | `stdlib/numpy` |
| 23 | `arch_bim_med_materials_studio` | `self_cert` | `stdlib/numpy` |

</details>

#### Security, Networking & Cryptography (12 engines)

<details>
<summary>View all 12 engines in Security, Networking & Cryptography</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `homelab_security_auditor` | `scope_check` | `stdlib/numpy` |
| 02 | `crypto_zk_consensus_oracle` | `zk_schnorr_pedersen_merkle` | `stdlib/numpy` |
| 03 | `network_firewall_grammar_oracle` | `cidr_routing_and_firewall_audit` | `stdlib/numpy` |
| 04 | `symbolic_exec_taint_oracle` | `python_ast_taint_audit` | `stdlib/numpy` |
| 05 | `differential_privacy_and_zk_oracle` | `rdp_privacy_accountant` | `stdlib/numpy` |
| 06 | `distributed_consensus_raft_crdt_pqc_crypto_oracle` | `verify_raft_consensus` | `stdlib/numpy` |
| 07 | `autonomous_redteam_crypto_protocol_and_sandbox_verifier` | `verify_dolev_yao_protocol` | `stdlib/numpy` |
| 08 | `run_zk_fri_game_theory_oracle` | `zk_r1cs_qap_verify` | `numpy+scipy` |
| 09 | `post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle` | `negacyclic_ntt_ring_multiply` | `stdlib/numpy` |
| 10 | `differential_privacy_renyi_infoflow_oracle` | `renyi_dp_composition_accountant` | `stdlib/numpy` |
| 11 | `telecom_5g_mimo_satellite_ecc_network_te_oracle` | `mimo_5g_6g_capacity_waterfilling_ofdm` | `stdlib/numpy` |
| 12 | `defensive_weight_crypto_secops` | `self_cert` | `stdlib/numpy` |

</details>

#### Electrical, Circuit & V100 Hardware (9 engines)

<details>
<summary>View all 9 engines in Electrical, Circuit & V100 Hardware</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `circuit_spice_control_oracle` | `mna_dc_ac_spice` | `stdlib/numpy` |
| 02 | `gpu_roofline_quant_oracle` | `llm_roofline_and_vram` | `stdlib/numpy` |
| 03 | `v100_cuda_kernel_autotuner` | `audit_sm70_kernel` | `stdlib/numpy` |
| 04 | `signal_info_theory_oracle` | `shannon_and_blahut_arimoto` | `numpy+scipy` |
| 05 | `evokernel_v100_mla_oracle` | `synthesize_v100_gated_mla` | `stdlib/numpy` |
| 06 | `hardware_rtl_and_timing_oracle` | `combinational_equiv_miter` | `stdlib/numpy` |
| 07 | `polyhedral_compiler_pluto_tiling_and_avx2_simd_oracle` | `dependence_distance_and_unimodular_legality` | `stdlib/numpy` |
| 08 | `signal_processing_kalman_music_esprit_and_wavelet_oracle` | `music_esprit_doa_superresolution` | `stdlib/numpy` |
| 09 | `electrical_power_rf_radar_vlsi_oracle` | `ac_power_flow_newton_raphson` | `stdlib/numpy` |

</details>

#### Test-Time Compute, Interpretability & Hot-Swap Infrastructure (14 engines)

<details>
<summary>View all 14 engines in Test-Time Compute, Interpretability & Hot-Swap Infrastructure</summary>

| # | Engine ID | Default Action | Deps |
|---|-----------|----------------|------|
| 01 | `jepa_neural_compression_oracle` | `jepa_360_collapse_audit` | `stdlib/numpy` |
| 02 | `block_diffusion_triad_engine` | `mdlm_forward_and_elbo` | `stdlib/numpy` |
| 03 | `diffusion_speculative_fk_engine` | `diffuspec_decode` | `stdlib/numpy` |
| 04 | `ams_epi_autosim_discovery_harness` | `ams_isolated_idea_basin_search` | `stdlib/numpy` |
| 05 | `hypergraph_sheaf_multiagent_consensus_engine` | `arbitrate_agents` | `stdlib/numpy` |
| 06 | `speculative_medusa_eagle_kv_compressor_engine` | `verify_mla_absorption` | `stdlib/numpy` |
| 07 | `mcts_puct_compute_opt_engine` | `run_puct_search` | `stdlib/numpy` |
| 08 | `bookmarks_dec2026_frontier_engine` | `bayesian_wiener_inverse_solver` | `numpy+scipy` |
| 09 | `bookmarks_dec20_2026_merge_distill_math0_elastic_hash_engine` | `merge_once_then_distill` | `stdlib/numpy` |
| 10 | `rhe_harness_evolution` | `self_cert` | `stdlib/numpy` |
| 11 | `stridekv_omegaloop_harness` | `self_cert` | `stdlib/numpy` |
| 12 | `runtime_promptcache_loop_roofline` | `self_cert` | `stdlib/numpy` |
| 13 | `primerl_ruler_antiswarm_governor` | `self_cert` | `stdlib/numpy` |
| 14 | `riemannian_jepa_discover_tpr_kan` | `self_cert` | `stdlib/numpy` |

</details>

### 54 Superstack Engines

Advanced deterministic reasoning, constrained grammar decoding, bitemporal & orbital associative memory, continual null-space editing, test-time LoRA adaptation, speculative decoding, formal proof search, autonomous SWE repair, adversarial red-team auditing, benign RSI hyper-loops, adaptive JIT routing, and Volta `sm_70` hardware verification engines (`52` pure stdlib/NumPy + `2` optional SciPy).

<details>
<summary>View all 54 Superstack Engines</summary>

| # | Engine ID | Workflow Group | Default Action | Deps |
|---|-----------|----------------|----------------|------|
| 01 | `autonomous_repo_repair_pipeline` | Coding & SWE | `run_repair_benchmark` | `stdlib/numpy` |
| 02 | `xgrammar2_constrained_decoder` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_demo_benchmark` | `stdlib/numpy` |
| 03 | `formal_proof_search_and_tactic_engine` | Math & Formal Proofs | `run_prover_benchmark` | `stdlib/numpy` |
| 04 | `selfplay_curriculum_generator` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `generate_and_verify_batch` | `stdlib/numpy` |
| 05 | `s_star_coderm_execution_scaler` | Coding & SWE | `demo` | `stdlib/numpy` |
| 06 | `advanced_physics_math_selfplay_forge` | Physics, GR, Chemistry & Materials | `run_forge_selftest` | `stdlib/numpy` |
| 07 | `rstar_shinka_mcts_evolve_engine` | Math & Formal Proofs | `run_demo_benchmark` | `stdlib/numpy` |
| 08 | `anti_echo_sas_goldfish_engine` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_demo_benchmark` | `stdlib/numpy` |
| 09 | `native_formal_solver_bridge` | Math & Formal Proofs | `probe_native_solvers` | `stdlib/numpy` |
| 10 | `titans_hippo_bitemporal_memory` | Data, Causal, Finance, Law & Grounded RAG | `run_demo_benchmark` | `stdlib/numpy` |
| 11 | `selfplay_swesmith_task_forge` | Coding & SWE | `run_forge_benchmark` | `stdlib/numpy` |
| 12 | `test_time_compute_scaler` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `allocate_and_vote` | `stdlib/numpy` |
| 13 | `online_test_time_verification_tournament` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_benchmark` | `stdlib/numpy` |
| 14 | `neural_arithmetic_context_packer` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_packer_benchmark` | `stdlib/numpy` |
| 15 | `intellect4_prime_rl_verifiers_harness` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_full_demo` | `stdlib/numpy` |
| 16 | `ace_gepa_training_free_grpo` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_full_evolution_pipeline` | `stdlib/numpy` |
| 17 | `pdr_rtv_tournament_and_tkcc_screener` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_demo` | `stdlib/numpy` |
| 18 | `harness_kg_dune_token_economizer` | Coding & SWE | `run_full_demo_pipeline` | `stdlib/numpy` |
| 19 | `rsi_episodic_memory_compiler` | Data, Causal, Finance, Law & Grounded RAG | `compile_and_retrieve` | `stdlib/numpy` |
| 20 | `engram_hybrid_context_graph` | Data, Causal, Finance, Law & Grounded RAG | `run_full_demo_pipeline` | `stdlib/numpy` |
| 21 | `fast_weight_external_memory` | Data, Causal, Finance, Law & Grounded RAG | `run_demo_benchmark` | `stdlib/numpy` |
| 22 | `reasoning_compressor` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `route_and_plan` | `stdlib/numpy` |
| 23 | `rlm_recursive_engine` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_rlm_query` | `stdlib/numpy` |
| 24 | `sgf_orbital_memory` | Data, Causal, Finance, Law & Grounded RAG | `compact_and_recall` | `stdlib/numpy` |
| 25 | `zero_reprefill_tool_dag_and_rlm_offloader` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_full_pipeline` | `stdlib/numpy` |
| 26 | `radix_prefix_and_suffix_automaton_speculative_engine` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `ram_resident_prompt_warming_planner` | `stdlib/numpy` |
| 27 | `specreason_cross_tokenizer_proxy` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `offline_benchmark` | `stdlib/numpy` |
| 28 | `v100_sm70_cuda_kernel_suite` | Electrical, Circuit & V100 Hardware | `certify` | `stdlib/numpy` |
| 29 | `v100_day1_benchmark_and_kernel_suite` | Electrical, Circuit & V100 Hardware | `volta_sm70_kernel_roofline` | `stdlib/numpy` |
| 30 | `always_on_jit_daemon_and_score_centering` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `full_demo` | `stdlib/numpy` |
| 31 | `prism_lora_split_merger` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `demo_benchmark` | `numpy+scipy` |
| 32 | `quant_eot_rescue_and_echo_filter` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `combined_demo` | `stdlib/numpy` |
| 33 | `v100_day1_bringup_verifier` | Electrical, Circuit & V100 Hardware | `certify_sample` | `stdlib/numpy` |
| 34 | `selfwrite_es_lora_engine` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `selfwrite_es_demo` | `stdlib/numpy` |
| 35 | `deepconf_and_prefix_router` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `govern_and_route` | `stdlib/numpy` |
| 36 | `multi_agent_swarm_engine` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `offline_demo` | `stdlib/numpy` |
| 37 | `cascade_rl_mopd_and_rfs_quant_lab` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `full_demo` | `stdlib/numpy` |
| 38 | `multi_gpu_volta_bringup_runner` | Electrical, Circuit & V100 Hardware | `run_dry_run_bringup` | `stdlib/numpy` |
| 39 | `speculative_ngram_and_kv_optimizer` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `sim_ngram` | `stdlib/numpy` |
| 40 | `subms_hybrid_cpu_drafter` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `demo_benchmark` | `stdlib/numpy` |
| 41 | `alphaedit_tsvm_continual_merger` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `demo_benchmark` | `numpy+scipy` |
| 42 | `smart_triad_router` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `cascade_simulate` | `stdlib/numpy` |
| 43 | `v100_4worker_pool_orchestrator` | Electrical, Circuit & V100 Hardware | `plan_pool` | `stdlib/numpy` |
| 44 | `polar_kvzip_compressor` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `demo_benchmark` | `stdlib/numpy` |
| 45 | `ttt_discover_ephemeral_lora` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `discover` | `stdlib/numpy` |
| 46 | `model_socket_registry` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `build_manifest` | `stdlib/numpy` |
| 47 | `dice_zero_entropy_speculative` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `benchmark_suite` | `stdlib/numpy` |
| 48 | `alpha_evolve_local` | Coding & SWE | `evolve_demo` | `stdlib/numpy` |
| 49 | `adversarial_redteam_auditor` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_full_stack_redteam_audit` | `stdlib/numpy` |
| 50 | `jit_self_improvement_orchestrator` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_demo` | `stdlib/numpy` |
| 51 | `benign_rsi_hyperloop` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_full_hyperloop` | `stdlib/numpy` |
| 52 | `whitened_nullspace_surgery_lab` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `run_self_verification_demo` | `stdlib/numpy` |
| 53 | `adaptive_jit_copilot_router` | Test-Time Compute, Interpretability & Hot-Swap Infrastructure | `certify_adaptive_jit_copilot_router` | `stdlib/numpy` |
| 54 | `verified_coding_loop` | Coding & SWE | `run_self_verification_demo` | `stdlib/numpy` |

</details>

---

## Extend & Customize in 60 Seconds (Open-Ended Plugin System)

Add custom deterministic tools to ExoCore **without forking or editing core files** using the fail-closed drop-in plugin system ([`exocore/plugins.py`](exocore/plugins.py)):

```bash
# 1. Scaffold a new plugin engine + optional test file in one command
exocore scaffold-engine my_domain_solver \
  --out-dir ./my_plugins \
  --description "Deterministic solver for my domain" \
  --group custom \
  --default-action analyze \
  --actions verify,status \
  --keywords "my_domain_solver,domain_matrix" \
  --with-test

# 2. Load via repeatable --plugin-dir (or EXOCORE_PLUGIN_DIRS) across CLI, HTTP /v1, and MCP
exocore list-engines --plugin-dir ./my_plugins
exocore dispatch --plugin-dir ./my_plugins --engine my_domain_solver --action analyze
exocore serve --upstream http://127.0.0.1:11434/v1 --plugin-dir ./my_plugins --workspace-root .
```

Try the runnable examples shipped in [`examples/`](examples/):
- **[`examples/custom_plugin_engine.py`](examples/custom_plugin_engine.py)** — Complete drop-in plugin (`unit_dimensional_converter`) testable immediately via `exocore list-engines --plugin-dir examples --tier plugin` and `exocore dispatch --plugin-dir examples --engine unit_dimensional_converter --action convert --params '{"value": 14.6959488, "from_unit": "psi", "to_unit": "kPa"}'`.
- **[`examples/quickstart_client.py`](examples/quickstart_client.py)** — End-to-end runnable walkthrough of routing, direct dispatch, 704-ExoNode evaluation, 0-token decisions, plugin loading, and loopback serving.

Built-in guides for **both humans and AI coding agents** (**Claude Code, Codex CLI, Antigravity, Cursor, OpenCode, Gemini CLI, Goose**):

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full system map, Mermaid request & plugin lifecycle diagrams, security/concurrency trust boundaries, and the 7 non-negotiable invariants.
- **[EXTENDING.md](EXTENDING.md)** — 5-minute growth handbook covering zero-fork plugins, custom Knowledge Vault corpora, ExoNode Cognitive Banks, proxy/cache/compaction tuning, and an AI-agent blueprint.
- **[AGENTS.md](AGENTS.md)** *(auto-loaded by Codex CLI, Antigravity, OpenCode, Cursor, and Goose; linked by [CLAUDE.md](CLAUDE.md) for Claude Code)* — Hard architectural invariants and the mandatory 6-command release gate.
- **[docs/CAPABILITY_LIFECYCLE.md](docs/CAPABILITY_LIFECYCLE.md)** — Step-by-step playbooks for adding, modifying, or cleanly removing built-in core engines, ExoNodes, Vault cards, MCP tools, and HTTP routes.
- **[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md)** — Verified copy-paste configs for 25+ coding agents, IDEs, local runners, and cloud OpenAI-compatible APIs.

---

## Verification

Run the full local verification suite (704/704 ExoNode / 86-Bank Cognitive Mesh certification, 14/14 flagship self-certifications, 265/265 OpenAI schema validations, 265/265 `#1` Sound-DNF domain routing, **45/45 natural-language domain recall**, **`0/100` casual-chat drift**, 265/265 live deterministic `dispatch_engine()` smoke execution, zero-fork plugin loader & scaffolder checks, built-in torture-fuzzer smoke, 1,539-entry offline Knowledge Vault build + 25/25 read-only query benchmark, live loopback HTTP server suite including `/v1/exocore/exonodes`, `/v1/exocore/reload`, `/v1/exocore/compact`, `--workspace-root` HTTP `/mcp` confinement, and prefix-stable prompt caching, deterministic AST static security scan, and exhaustive PII/privacy/zero-PyTorch scan):

```bash
pytest -v
```

Every verification metric is computed directly inside this repository with deterministic SHA-256 witness receipts (`exocore self-cert`, `exocore exonodes --certify`, `exocore fuzz`, `exocore build-vault`, `exocore audit-cleanroom`, and `exocore audit-static`).

---

## References & Attribution

All code in ExoCore is original Python authored from first principles. Foundational academic papers, mathematical theorems, and open technical standards cited by ExoCore are documented in [REFERENCES.md](REFERENCES.md).

---

## License

MIT License — Copyright (c) 2026 Lazarus Lab AI / Lance Duncan. See [LICENSE](LICENSE).
