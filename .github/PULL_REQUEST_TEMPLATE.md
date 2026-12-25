## Summary

<!-- Briefly describe what this PR adds, fixes, or removes, and why. -->

- **Change type:** [ ] Bug fix · [ ] New built-in engine · [ ] Plugin / example · [ ] ExoNode / Cognitive Bank · [ ] Knowledge Vault · [ ] Server / MCP / CLI · [ ] Documentation
- **Related issue(s):** Closes #

## Design & Invariant Verification

Before requesting review, confirm every invariant from [`AGENTS.md`](../AGENTS.md) and [`ARCHITECTURE.md`](../ARCHITECTURE.md) holds:

- [ ] **Zero base-weight mutation:** `base_weight_mutation == 0.0`, `core_diff == 0.0`, `hard_override_triggered == False`
- [ ] **Pure Python stdlib + NumPy core:** No heavy ML framework imports (`torch`, `tensorflow`, `jax`); any optional SciPy dependency is marked `requires_scipy=True`
- [ ] **Zero-drift routing & passthrough:** `always_on_rules == 0`, `0/100` casual-chat false fires, `45/45` natural-language domain recall, `X-ExoCore-Mode: raw` byte-identical
- [ ] **Strict finite JSON & fail-closed security:** `allow_nan=False`, no `eval`/`exec`/`pickle`/`shell=True`/SQL interpolation, every array schema declares `"items"`, `--workspace-root` confinement & Bearer `401` auth preserved
- [ ] **Fast pure-stdlib MCP boot:** `exocore/__init__.py`, `exocore/cli.py`, and `exocore/mcp_server.py` remain 100% pure Python stdlib at import time (`< 20 ms` import, total MCP schema `< 6,000` bytes)
- [ ] **Attribution & privacy hygiene:** Original MIT code only, zero copied third-party or copyleft-licensed code, zero secrets/PII/private paths/IPs, citations added to [`REFERENCES.md`](../REFERENCES.md) if applicable

## Mandatory 6-Command Release Gate Output

Run with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1` from the repository root and confirm all 6 commands exit `0`:

- [ ] `python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py`
- [ ] `python3 -B -m exocore.cli self-cert` (`all_passed: true`)
- [ ] `python3 -B -m exocore.mcp_server --self-test` (`ok: true`)
- [ ] `python3 -B -m exocore.cli fuzz --limit 5 --seed 107` (`0` bugs)
- [ ] `python3 -B -m exocore.cli audit-cleanroom` (`0` findings)
- [ ] `python3 -B -m exocore.cli audit-static` (`0` findings)
- [ ] *(If touching plugins/examples)* `python3 -B -m exocore.cli list-engines --plugin-dir examples --json`
- [ ] Zero leftover `__pycache__` directories
