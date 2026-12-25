# ExoCore Agent Guide (`AGENTS.md`)

**ExoCore** (by **Lazarus Lab AI / Lance Duncan**) is an MIT-licensed, pure Python stdlib + NumPy cognitive exoskeleton (`1.32M+` LOC, zero PyTorch, zero Docker):
- **265 built-in deterministic engines:** `14` Flagship Super-Engines + `197` Domain Engines + `54` Superstack Engines (`227` core stdlib + NumPy engines with zero SciPy required; `38` optional SciPy engines = `36` domain + `2` superstack via `pip install -e ".[full]"`).
- **704 ExoNodes across 86 Cognitive Banks** (`< 0.15 ms` Mac / `< 0.50 ms` Dual Xeon fused CPU trunk, Löwdin `St(128, 86)` `> 10^13x` decoherence, `0.0` cross-socket diff).
- **1,539-entry offline SQLite WAL+FTS5 Knowledge Vault** (`exocore build-vault`, opened strictly `mode=ro` at runtime).
- **7 ultra-compact MCP tools** (`3,735` bytes total schema, `< 20 ms` cold pure-stdlib import) over stdio (`exocore mcp`) and Streamable HTTP (`POST /mcp`).
- **OpenAI-compatible HTTP/1.1 proxy (`exocore serve`)** with `< 0.5 ms` zero-drift casual fast path (`0/100` false fires, `45/45` natural-language domain recall), `X-ExoCore-Mode: raw`, prefix-stable prompt caching, `/v1/exocore/compact`, `/v1/exocore/reload`, and `--workspace-root` HTTP `/mcp` confinement.
- **Open-ended zero-fork plugin system (`exocore/plugins.py`)** via repeatable `--plugin-dir <dir>`, `EXOCORE_PLUGIN_DIRS`, and `exocore scaffold-engine`.

## Context Pointers (Load On Demand)

- **System architecture, module map, request lifecycle & trust boundaries:** read [`ARCHITECTURE.md`](ARCHITECTURE.md).
- **Adding a custom capability in 60 seconds without forking core files (`exocore scaffold-engine`, `--plugin-dir`, custom vaults, proxy tuning):** read [`EXTENDING.md`](EXTENDING.md) and inspect [`examples/custom_plugin_engine.py`](examples/custom_plugin_engine.py) + [`examples/quickstart_client.py`](examples/quickstart_client.py).
- **Adding, editing, or removing core built-in engines, ExoNodes/Cognitive Banks, Knowledge Vault cards, MCP tools, or HTTP endpoints:** read [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md) first and follow its exact branch playbook end to end.
- **Updating client/IDE/LLM integrations or HTTP/MCP protocol compatibility:** read [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md).
- **Adding paper-inspired algorithms, mathematical references, or cited corpus entries:** read [`REFERENCES.md`](REFERENCES.md) and append academic citations there.

## Fast Path for New Capabilities (Zero-Fork First)

Unless explicitly asked to modify core built-ins, scaffold external drop-in plugins instead of editing core catalogs:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m exocore.cli scaffold-engine <engine_id> \
  --out-dir ./my_plugins --group custom --default-action analyze --with-test
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli list-engines --plugin-dir ./my_plugins --json
```

Plugin modules must export `EXOCORE_PLUGIN`, `OPENAI_TOOL_SCHEMA` (every `"type": "array"` MUST declare `"items"`, tool name `<= 64` chars), and fail-closed `dispatch(action=None, params=None)` returning finite RFC-8259 JSON (`allow_nan=False`) with `always_on_rules == 0` signals and zero shadowing of built-in engines.

## Non-Negotiable Architecture Invariants

Every change MUST preserve all 7 invariants before completion:

1. **Zero Base-Weight Mutation:** Keep `base_weight_mutation == 0.0`, `core_diff == 0.0`, and `hard_override_triggered == False` across all runtime, router, and ExoNode telemetry paths.
2. **Pure Python Stdlib + NumPy Core:** Keep all core runtime, ExoNodes, MCP boot, and `227` core engines free of SciPy and heavy ML frameworks (zero `torch`/`tensorflow`/`jax` imports). Mark optional SciPy usage explicitly with `requires_scipy=True`.
3. **Zero-Drift Casual Fast Path & 100% Domain Recall:** Keep Sound-DNF routing at `always_on_rules == 0`, **`0/100` casual-chat false fires (`0.0%` drift)**, **`45/45` (`100%`) natural-language domain recall**, `265/265` `#1` canonical probe rank, and `X-ExoCore-Mode: raw` as 100% unmodified upstream passthrough with zero added headers or JSON keys.
4. **Strict Finite JSON & Fail-Closed Security:** Serialize all outputs with `json.dumps(..., allow_nan=False)`, reject malformed/NaN inputs fail-closed, keep `eval`/`exec`/`pickle`/`marshal`/`shell=True`/SQL interpolation out of code, enforce SSRF loopback + no-redirect + no-proxy guards, enforce `--workspace-root` confinement on stdio & HTTP `/mcp`, enforce `mode=ro` on runtime vault access, and keep Bearer `401` constant-time auth on `/v1/*` and `/mcp`.
5. **Fast Lazy Pure-Stdlib MCP Boot:** Keep `exocore/mcp_server.py`, `exocore/__init__.py`, and `exocore/cli.py` 100% pure Python stdlib at import time (`< 20 ms` cold import / `< 60 ms` handshake, strictly `7` tools totaling `3,735` bytes `< 6,000` bytes).
6. **Thread-Safe Open-Ended Plugins:** Guard dynamic plugin registration and runtime caches with `threading.RLock`, keep built-in engine tuples immutable, and enforce fail-closed validation in `exocore/plugins.py`.
7. **Attribution & Privacy Hygiene:** Keep pure ExoCore naming (`ExoCore`, `ExoNode`, `Cognitive Bank`), `Lazarus Lab AI / Lance Duncan` attribution, zero personal paths/emails/handles/private IPs/secrets, and zero copied third-party code or verbatim books/papers.

## Mandatory 6-Command Release Gate

Run all 6 commands with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1` before claiming any change done; every command MUST exit `0`:

```bash
python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py
python3 -B -m exocore.cli self-cert
python3 -B -m exocore.mcp_server --self-test
python3 -B -m exocore.cli fuzz --limit 5 --seed 107
python3 -B -m exocore.cli audit-cleanroom
python3 -B -m exocore.cli audit-static
```

When touching plugins or examples, also verify plugin discovery & dispatch:

```bash
python3 -B -m exocore.cli list-engines --plugin-dir examples --json
```

Completion bar: `100%` pytest pass, `all_passed: true` on `self-cert`, `ok: true` on MCP self-test, `0` fuzz bugs, `0` findings on `audit-cleanroom`, `0` findings on `audit-static`, and zero leftover `__pycache__` directories.
