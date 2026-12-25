# Extending & Customizing ExoCore in 5 Minutes

**by Lazarus Lab AI / Lance Duncan**

This guide is built for **both human engineers and AI coding agents** (Claude Code, Codex CLI, Antigravity, Cursor, OpenCode, Gemini CLI, Goose, and local LLMs) so you can add new deterministic capabilities, custom knowledge corpora, cognitive banks, or proxy workflows cleanly — **without breaking zero-drift routing, security invariants, or upstream LLM weights**.

---

## Choose Your Extension Path

| Goal | Recommended Path | Core Repo Edits? | Time |
| :--- | :--- | :---: | :---: |
| Add a private, experimental, or domain-specific deterministic tool | **Section 1: Zero-Fork Drop-In Plugin** (`exocore scaffold-engine` + `--plugin-dir`) | **None** | 60 sec |
| Contribute a permanent built-in engine to ExoCore | **Section 2: Upstream Core Engine** (+ [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md)) | Yes | 5 min |
| Add new algebraic cognitive projections to the 704-ExoNode Mesh | **Section 3: Custom ExoNode Cognitive Bank** | Yes | 10 min |
| Ground your LLM on private docs, PDFs/Markdown, Wikipedia, or arXiv offline | **Section 4: Custom Knowledge Vault Corpus** (`exocore build-vault --ingest-dir`) | **None** | 60 sec |
| Tune routing, auxiliary models, prompt caching, trace compaction, or sandboxing | **Section 5: Proxy & Runtime Customization** | **None** | 30 sec |

---

## 1. Zero-Fork Drop-In Plugins (Fastest Path — 60 Seconds)

You never need to fork ExoCore or edit any core catalog file to add new deterministic engines. ExoCore's fail-closed plugin loader ([`exocore/plugins.py`](exocore/plugins.py)) loads external `.py` modules from any directory passed via repeatable `--plugin-dir <dir>` flags or the `EXOCORE_PLUGIN_DIRS` environment variable (`:`-separated on macOS/Linux, `;`-separated on Windows).

### Step 1 — Scaffold a Ready-to-Run Plugin Engine

```bash
exocore scaffold-engine my_domain_solver \
  --out-dir ./my_plugins \
  --description "Deterministic solver for domain matrix invariants" \
  --group custom \
  --default-action analyze \
  --actions verify,status \
  --keywords "my_domain_solver,domain_matrix,invariant_audit" \
  --with-test
```

This generates `./my_plugins/my_domain_solver.py` (with valid `EXOCORE_PLUGIN`, `OPENAI_TOOL_SCHEMA`, Sound-DNF signals, and fail-closed `dispatch()`) plus an optional standalone pytest file when `--with-test` is set.

### Step 2 — Minimal Copy-Paste Plugin Contract

Every plugin module must export exactly three symbols: `EXOCORE_PLUGIN`, `OPENAI_TOOL_SCHEMA`, and `dispatch(action=None, params=None)`.

```python
"""Minimal ExoCore drop-in plugin."""
from __future__ import annotations

import math
from typing import Any, Mapping

EXOCORE_PLUGIN: dict[str, Any] = {
    "engine_id": "beam_deflection_solver",
    "tool_name": "exocore_beam_deflection_solver",  # <= 64 chars, ^[a-zA-Z0-9_-]{1,64}$
    "description": "Deterministic Euler-Bernoulli cantilever beam deflection solver.",
    "action_key": "action",
    "default_action": "cantilever",
    "group": "custom",
    "requires_scipy": False,
    # Sound-DNF literal-anchored (signal_name, weight, regex_pattern) tuples
    # (always_on_rules == 0; never match empty strings or casual chat)
    "signals": [
        ("explicit_id", 3.0, r"\bbeam_deflection_solver\b"),
        ("euler_bernoulli", 3.5, r"\beuler[- ]bernoulli\b.*\bcantilever\b"),
        ("tip_deflection", 3.2, r"\bcantilever\s+tip\s+deflection\b"),
    ],
    "canonical_probe": "Compute Euler-Bernoulli cantilever tip deflection using beam_deflection_solver.",
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": EXOCORE_PLUGIN["tool_name"],
        "description": EXOCORE_PLUGIN["description"],
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["cantilever", "self_cert"],
                    "description": "Operation to run.",
                },
                "load_n": {"type": "number", "description": "Tip point load in Newtons."},
                "length_m": {"type": "number", "description": "Beam length in meters (> 0)."},
                "youngs_modulus_pa": {"type": "number", "description": "Young's modulus E in Pascals (> 0)."},
                "inertia_m4": {"type": "number", "description": "Second moment of area I in m^4 (> 0)."},
                "load_cases": {
                    "type": "array",
                    "items": {"type": "number"},  # Every array MUST declare "items"
                    "description": "Optional batch of point loads in Newtons.",
                },
            },
            "required": [],
        },
    },
}


def dispatch(
    action: str | Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed deterministic plugin dispatcher returning strict finite RFC-8259 JSON."""
    if isinstance(action, Mapping) and params is None:
        payload = dict(action)
        act = str(payload.pop("action", EXOCORE_PLUGIN["default_action"])).strip() or EXOCORE_PLUGIN["default_action"]
    else:
        act = str(action or EXOCORE_PLUGIN["default_action"]).strip() or EXOCORE_PLUGIN["default_action"]
        payload = dict(params or {})

    if act == "cantilever":
        try:
            p = float(payload.get("load_n", 1000.0))
            length = float(payload.get("length_m", 2.0))
            e_mod = float(payload.get("youngs_modulus_pa", 200e9))
            inertia = float(payload.get("inertia_m4", 1e-6))
        except (TypeError, ValueError) as exc:
            return {"ok": False, "action": act, "error": f"Invalid numeric parameter: {exc}"}
        vals = (p, length, e_mod, inertia)
        if not all(math.isfinite(v) for v in vals) or length <= 0.0 or e_mod <= 0.0 or inertia <= 0.0:
            return {"ok": False, "action": act, "error": "Parameters must be finite with length, E, I > 0."}
        deflection_m = (p * (length ** 3)) / (3.0 * e_mod * inertia)
        return {
            "ok": True,
            "engine_id": EXOCORE_PLUGIN["engine_id"],
            "action": act,
            "base_weight_mutation": 0.0,
            "tip_deflection_m": deflection_m,
            "tip_deflection_mm": deflection_m * 1000.0,
        }

    if act == "self_cert":
        sample = dispatch("cantilever", {"load_n": 300.0, "length_m": 1.0, "youngs_modulus_pa": 1e9, "inertia_m4": 1e-4})
        passed = bool(sample.get("ok") and abs(sample["tip_deflection_m"] - 1e-3) < 1e-12)
        return {"ok": passed, "action": act, "base_weight_mutation": 0.0, "sample_tip_deflection_m": sample.get("tip_deflection_m")}

    return {
        "ok": False,
        "action": act,
        "error": f"Unknown action {act!r}. Valid actions: ['cantilever', 'self_cert']",
    }
```

### Step 3 — Load Plugins Across Every ExoCore Surface

Pass `--plugin-dir` (repeatable) or set `EXOCORE_PLUGIN_DIRS`:

```bash
# Discover built-in + plugin engines
exocore list-engines --plugin-dir ./my_plugins

# Direct deterministic execution
exocore dispatch --plugin-dir ./my_plugins --engine my_domain_solver --action analyze --params '{}'

# Serve over OpenAI HTTP (/v1/chat/completions, /v1/exocore/dispatch) + Streamable HTTP (/mcp)
exocore serve --upstream http://127.0.0.1:11434/v1 --plugin-dir ./my_plugins

# Expose through stdio MCP (`exocore_route` + `exocore_dispatch` auto-include loaded plugins)
exocore mcp --plugin-dir ./my_plugins --workspace-root .

# Torture-fuzz & self-certify your plugin alongside core engines
exocore fuzz --plugin-dir ./my_plugins --engines my_domain_solver
exocore self-cert --plugin-dir ./my_plugins

# Or activate automatically via environment variable across all commands
EXOCORE_PLUGIN_DIRS="./my_plugins:./team_plugins" exocore list-engines
```

Try the runnable examples included directly in this repository:
- **[`examples/custom_plugin_engine.py`](examples/custom_plugin_engine.py)** — Complete drop-in plugin (`unit_dimensional_converter`) you can test right now via `exocore list-engines --plugin-dir examples --tier plugin` and `exocore dispatch --plugin-dir examples --engine unit_dimensional_converter --action convert --params '{"value": 14.6959488, "from_unit": "psi", "to_unit": "kPa"}'`.
- **[`examples/quickstart_client.py`](examples/quickstart_client.py)** — Self-contained end-to-end walkthrough of routing, direct dispatch, 704-ExoNode evaluation, 0-token decisions, plugin loading, and loopback HTTP serving.

### Automatic Fail-Closed Plugin Gate (`exocore/plugins.py`)

Before any plugin enters `exocore/engines/__init__.py` (guarded by `threading.RLock`), `exocore/plugins.py` rejects unsafe or malformed plugins fail-closed:
1. **Contract completeness:** Verifies `EXOCORE_PLUGIN` fields, valid `engine_id`, and OpenAI `tool_name` (`^[a-zA-Z0-9_-]{1,64}$`).
2. **Zero built-in shadowing:** Refuses any plugin whose `engine_id` or `tool_name` collides with any of the 265 built-in engines or flagship aliases.
3. **Strict OpenAI tool schema:** Validates `OPENAI_TOOL_SCHEMA` recursively and requires every `"type": "array"` property to declare `"items"`.
4. **Zero-drift Sound-DNF AST verification:** Compiles every signal regex through `_SoundDNFSignalIndex` and requires `always_on_rules == 0` so no plugin can cause casual-chat false fires.
5. **Fail-closed finite JSON dispatch:** Smoke-checks that `dispatch()` returns strict finite RFC-8259 JSON (`allow_nan=False`) and rejects unknown actions with `{"ok": False, ...}`.

---

## 2. Contributing an Upstream Core Engine (5-Step Summary)

When an engine belongs in the core ExoCore distribution (original MIT-licensed code, zero external runtime dependencies beyond stdlib/NumPy or opt-in SciPy):

1. **Choose the tier:** `domain` (`exocore/engines/domains/`, default for most specialists), `superstack` (`exocore/engines/superstack/`, inference/memory/compute acceleration), or `flagship` (`exocore/engines/`, core platform pillars).
2. **Author the engine module:** Implement real deterministic math/logic, unified fail-closed `dispatch(action, params)`, `OPENAI_TOOL_SCHEMA` (`<= 64` chars, `"items"` on every array), and `run_self_cert()`.
3. **Register spec & Sound-DNF signals:** Append to [`exocore/engines/domain_catalog.py`](exocore/engines/domain_catalog.py), [`exocore/engines/superstack_catalog.py`](exocore/engines/superstack_catalog.py), or [`exocore/engines/__init__.py`](exocore/engines/__init__.py) + [`exocore/router.py`](exocore/router.py). Confirm `always_on_rules == 0` and `#1` ranking on its `canonical_probe`.
4. **Update tests, README & citations:** Add a real invariant unit test in [`tests/test_exocore_full_suite.py`](tests/test_exocore_full_suite.py), update engine counts/tables in [`README.md`](README.md), and append academic/standard citations to [`REFERENCES.md`](REFERENCES.md).
5. **Pass the Mandatory 6-Command Release Gate** (Section 6).

For the full add, modify, and clean-removal checklists, see **[`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md)**.

---

## 3. Adding Custom ExoNode Cognitive Banks

The **704-ExoNode / 86-Bank Cognitive Mesh** lives in [`exocore/exonodes/`](exocore/exonodes/):

1. Create a pure-NumPy bank module under `exocore/exonodes/banks/` (e.g., `bank_87_nodes_705_712.py`) reusing algebraic primitives from [`exocore/exonodes/kronecker_clifford_trunk.py`](exocore/exonodes/kronecker_clifford_trunk.py).
2. Export `EXONODE_IDS` (contiguous 1-based integers), `EXONODE_NAMES` (unique `*_node` identifiers), `BANK_METADATA`, and `smoke_verify() -> dict[str, Any]`.
3. Register the bank in `exocore/exonodes/banks/__init__.py` and update [`exocore/exonodes/mesh_704.py`](exocore/exonodes/mesh_704.py) triggers and expected counts.
4. Certify with `exocore exonodes --certify` and verify every structural invariant holds:
   - `always_on_rules == 0` and `0/100` casual-chat false fires
   - Löwdin `St(128, k)` cross-bank Gram decoherence `> 10^13x`
   - `< 1,000` effective parameters/node and `< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon fused trunk latency
   - `0.0` cross-socket transfer diff (`5120 -> 2304 -> 2688 -> 3072`) and `base_weight_mutation == 0.0`.

See [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md#3-playbook-adding-or-removing-exonodes--cognitive-banks) for full registration details.

---

## 4. Building Custom Offline Knowledge Vault Corpora

Build a custom zero-Docker SQLite WAL + FTS5 + dense STEM vector Knowledge Vault from your own documentation, standards, or reference dumps — **with zero repo edits**:

```bash
# 1. Build a custom vault starting from the 1,539 curated STEM cards + your local docs directory
exocore build-vault \
  --db ./my_vault.sqlite \
  --ingest-dir ./my_docs \
  --out ./my_vault_cert.json

# Optional: stream-ingest Wikipedia XML (.xml/.xml.gz/.xml.bz2) or arXiv JSONL dumps
exocore build-vault --db ./my_vault.sqlite --no-overwrite --ingest-wiki ./wiki-dump.xml.bz2 --max-docs 50000
exocore build-vault --db ./my_vault.sqlite --no-overwrite --ingest-arxiv ./arxiv-metadata.jsonl.gz --max-docs 50000

# 2. Attach to `exocore serve` or `exocore mcp` (opened strictly `mode=ro` — zero runtime writes!)
exocore serve --upstream http://127.0.0.1:11434/v1 --vault-db ./my_vault.sqlite
exocore mcp --vault-db ./my_vault.sqlite --workspace-root .
```

All vault queries run sub-6 ms hybrid BM25 + dense vector + RRF (`k=60`) search with optional Epistemic-ARV verification, and runtime code enforces strictly read-only SQLite URI connections (`mode=ro`).

---

## 5. Customizing Proxy Routing, Roles, Prompt Caching, Compaction & Sandboxing

`exocore serve` gives operators and agent frameworks fine-grained control via CLI flags, per-request headers, and live endpoints — without restarting your upstream LLM:

| Feature | How to Use | Effect |
| :--- | :--- | :--- |
| **100% Raw Passthrough** | Header `X-ExoCore-Mode: raw` | Byte-for-byte unmodified upstream forwarding (JSON & SSE, zero added headers or JSON keys). |
| **Auxiliary Utility Model** | Flags `--aux-upstream http://127.0.0.1:8081 --aux-model-name fast-aux` + Header `X-ExoCore-Role: title` (or `translate`, `timeline`, `summarize`) | Offloads lightweight UI utility calls to a fast auxiliary model while preserving primary model KV cache. |
| **Prefix-Stable Prompt Caching** | Automatic on domain turns (`X-ExoCore-Prefix-Hash`, `X-ExoCore-Prefix-Cache`) | Locks static system prompt & history byte-identical at the head so `llama.cpp`/vLLM/SGLang/cloud KV caches hit cleanly. |
| **Trace Compaction** | `POST /v1/exocore/compact` or `exocore compact --input ./trace.json --keep-recent 4 --max-tool-chars 240` | Deterministically compacts stale verbose tool outputs (up to `~88%` reduction) with SHA-256 dedup pointers; zero vault writes. |
| **Zero-Restart Live Reload** | `POST /v1/exocore/reload` with JSON keys `system_addendum`, `max_selected_tools`, `max_tool_rounds`, `aux_roles`, `tool_order_override` | Hot-updates proxy behavior thread-safely without restarting `exocore serve` or reloading upstream LLM weights. |
| **HTTP `/mcp` Filesystem Confinement** | `exocore serve --workspace-root ./my_project` (and `exocore mcp --workspace-root ./my_project`) | Confines all MCP CodeGraph and file-path parameters strictly inside `./my_project`, blocking `..` traversal, symlink escapes, and OS system directories. |
| **Per-Request Timeout Override** | Header `X-ExoCore-Timeout: 600` (clamped `[1, 720]` s) | Overrides `--request-timeout` per request for long formal-proof or deep reasoning runs. |

Example zero-restart reload and trace compaction via `curl`:

```bash
# Hot-update tool budget and system addendum without restarting the proxy or LLM
curl -s http://127.0.0.1:18080/v1/exocore/reload \
  -H "Content-Type: application/json" \
  -d '{"max_selected_tools": 3, "aux_roles": ["title", "summarize", "translate"]}'

# Compact stale verbose tool traces before sending a long session back to an LLM
curl -s http://127.0.0.1:18080/v1/exocore/compact \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role":"user","content":"debug tests"},{"role":"tool","content":"...long output..."}], "keep_recent": 4, "max_tool_chars": 240}'
```

---

## 6. Quick Blueprint for AI Coding Agents

If you are an AI coding agent (**Claude Code, Codex CLI, Antigravity, Cursor, OpenCode, Gemini CLI, Goose**, or a local LLM) asked to extend ExoCore, follow this exact 4-step workflow:

1. **Read only the files you need:**
   - Always check [`AGENTS.md`](AGENTS.md) first (non-negotiable invariants).
   - For architecture & trust boundaries: [`ARCHITECTURE.md`](ARCHITECTURE.md).
   - For a zero-fork plugin: [`examples/custom_plugin_engine.py`](examples/custom_plugin_engine.py) + Section 1 above.
   - For an upstream core engine/bank/vault/MCP change: [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md).
2. **Scaffold instead of guessing boilerplate:**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -B -m exocore.cli scaffold-engine <engine_id> \
     --out-dir ./my_plugins --group custom --default-action analyze --with-test
   ```
3. **Verify zero-drift & plugin loading immediately:**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli list-engines --plugin-dir ./my_plugins --json
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli dispatch --plugin-dir ./my_plugins --engine <engine_id>
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli fuzz --plugin-dir ./my_plugins --engines <engine_id>
   ```
4. **Prove zero regressions with the Mandatory 6-Command Release Gate** (every command MUST exit `0`):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli self-cert
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.mcp_server --self-test
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli fuzz --limit 5 --seed 107
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-cleanroom
   PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-static
   ```
