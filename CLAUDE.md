# Claude Code Instructions (`CLAUDE.md`)

Follow all architecture invariants, context pointers, and release-gate commands defined in **[`AGENTS.md`](AGENTS.md)** (single source of truth for Claude Code, Codex CLI, Antigravity, Cursor, OpenCode, Gemini CLI, and Goose).

## Quick Map

- **Architecture & trust boundaries:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
- **Zero-fork plugins (`exocore scaffold-engine` / `--plugin-dir` / `EXOCORE_PLUGIN_DIRS`) & customization:** [`EXTENDING.md`](EXTENDING.md)
- **Core built-in engine / ExoNode / Vault / MCP add & remove playbooks:** [`docs/CAPABILITY_LIFECYCLE.md`](docs/CAPABILITY_LIFECYCLE.md)
- **25+ IDE / agent / LLM integrations:** [`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md)
- **Runnable plugin & client examples:** [`examples/custom_plugin_engine.py`](examples/custom_plugin_engine.py), [`examples/quickstart_client.py`](examples/quickstart_client.py)

## Key Numbers & Gate

- `265` built-in engines (`14` flagship + `197` domain + `54` superstack; `227` stdlib/NumPy core + `38` optional SciPy), `704` ExoNodes / `86` Cognitive Banks, `1,539`-entry read-only Knowledge Vault, `7` MCP tools (`3,735` B schema, `< 20 ms` cold pure-stdlib import), `0/100` casual drift, `45/45` natural-language domain recall.
- Before claiming any task complete, run the **Mandatory 6-Command Release Gate** in [`AGENTS.md`](AGENTS.md) with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1` and confirm every command exits `0` with zero leftover `__pycache__` directories.
