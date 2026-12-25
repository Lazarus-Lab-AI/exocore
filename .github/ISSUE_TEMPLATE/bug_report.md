---
name: Bug Report
about: Report a reproducible bug, routing collision, casual-chat false fire, or protocol issue in ExoCore
title: "[Bug]: "
labels: ["bug"]
assignees: []
---

## Summary

<!-- Describe the unexpected behavior clearly and concisely. -->

## Affected Surface

- [ ] OpenAI-compatible HTTP proxy (`exocore serve`)
- [ ] MCP server (`exocore mcp` stdio or `POST /mcp` Streamable HTTP)
- [ ] Sound-DNF router (`exocore/router.py` — false fire or missed recall)
- [ ] Built-in deterministic engine (specify `engine_id`: )
- [ ] External plugin loader / scaffolder (`exocore/plugins.py`, `exocore scaffold-engine`)
- [ ] 704-ExoNode / 86-Bank Cognitive Mesh (`exocore exonodes`)
- [ ] Offline Knowledge Vault (`exocore build-vault` / `exocore_vault_query`)
- [ ] CLI / Fuzzer / Auditor (`exocore/cli.py`, `fuzzer.py`, `audit-*`)

## Minimal Reproduction

```bash
# Exact command(s) or minimal JSON payload to reproduce
```

## Expected vs. Actual Behavior

- **Expected:**
- **Actual:**

## Environment

- **ExoCore version:** (`exocore --version`)
- **Python version:** (`python3 --version`)
- **OS / Architecture:** (e.g., macOS arm64, Linux x86_64, Windows x64)
- **Install extra:** [ ] Core (`pip install -e .`) · [ ] Full (`pip install -e ".[full]"`)
- **Upstream LLM / MCP Client (if relevant):** (e.g., Ollama, llama.cpp, vLLM, Claude Code, Codex CLI, Cursor)

## Logs / JSON Output

```text
Paste sanitized output here (NEVER paste API keys, tokens, credentials, or private paths/IPs).
```
