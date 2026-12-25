# Contributing to ExoCore

Thank you for your interest in contributing to **ExoCore** by **Lazarus Lab AI / Lance Duncan** (MIT License).

Whether you are a human engineer or an AI coding agent (**Claude Code, Codex CLI, Antigravity, Cursor, OpenCode, Gemini CLI, Goose**), start with these four short guides before opening an issue or pull request:

1. **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full system map, dual-process request lifecycle, plugin architecture, security & concurrency trust boundaries, and the 7 non-negotiable invariants.
2. **[EXTENDING.md](EXTENDING.md)** — **Try zero-fork plugins first!** Scaffold and load custom engines in 60 seconds via `exocore scaffold-engine` + `--plugin-dir` / `EXOCORE_PLUGIN_DIRS` without editing core catalogs.
3. **[AGENTS.md](AGENTS.md)** — Machine-scannable invariants (`base_weight_mutation == 0.0`, `227` pure stdlib+NumPy core + `38` optional SciPy engines, `0/100` casual-chat drift, `45/45` natural-language domain recall, strict finite RFC-8259 JSON, `< 20 ms` pure-stdlib MCP import, fail-closed security, attribution & privacy hygiene).
4. **[docs/CAPABILITY_LIFECYCLE.md](docs/CAPABILITY_LIFECYCLE.md)** — Exact step-by-step playbooks for adding, modifying, or cleanly removing built-in engines, ExoNodes/Cognitive Banks, Knowledge Vault entries, MCP tools, and HTTP endpoints.

## Choosing Between a Plugin vs. an Upstream Core PR

- **Zero-fork drop-in plugin (`--plugin-dir`):** Best for custom workflows, proprietary internal logic, domain experiments, or rapid iteration. Start with `exocore scaffold-engine <engine_id> --out-dir ./my_plugins --with-test` and see [EXTENDING.md](EXTENDING.md).
- **Upstream core contribution:** Best for broadly reusable, original MIT-licensed deterministic engines, bug fixes, security hardening, or ecosystem integrations. Open a [New Engine Proposal](.github/ISSUE_TEMPLATE/new_engine_proposal.md) or [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) first if proposing a large core addition.

## Pull Request Checklist

Fill out the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) and run all 6 mandatory release-gate commands from the repository root (every command MUST exit `0`):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli self-cert
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.mcp_server --self-test
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli fuzz --limit 5 --seed 107
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-cleanroom
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-static
```

If your change adds or updates plugins or examples, also verify plugin discovery:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli list-engines --plugin-dir examples --json
```

## Original Code & Licensing Policy

- Submit only original code authored for MIT licensing.
- Never include copied third-party source code, copyleft-licensed code, verbatim copyrighted books/papers, secrets, credentials, or personal paths/hostnames/IPs.
- Append academic and open-standard citations for newly implemented algorithms to [REFERENCES.md](REFERENCES.md).
- For security disclosures, follow [SECURITY.md](SECURITY.md) (private reporting only — do not open public security issues).
