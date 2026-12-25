# ExoCore Capability Lifecycle Playbook (Add, Modify & Remove)

This step-by-step runbook lets any coding agent (Codex CLI, Claude Code, Antigravity, OpenCode, Cursor, Gemini CLI, Goose) or human engineer safely **add**, **edit**, or **remove** built-in capabilities in **ExoCore** while preserving `100%` routing precision (`45/45` natural-language domain recall, `265/265` `#1` canonical probes), **`0/100` (`0.0%`) casual-chat drift**, zero base-weight mutation, and zero security/hygiene audit findings.

> **Want to add a custom capability WITHOUT editing core ExoCore files?** Use the 60-second **Zero-Fork Drop-In Plugin** path (`exocore scaffold-engine` + `--plugin-dir` / `EXOCORE_PLUGIN_DIRS`) documented in **[`EXTENDING.md`](../EXTENDING.md)**. Use this playbook when modifying the upstream core repository itself.

---

## 0. Quick Branch Map (Which Files You Touch)

| Capability Surface | Add New | Remove Existing | Key Verification Gate |
| :--- | :--- | :--- | :--- |
| **Zero-Fork Drop-In Plugin** *(recommended for custom tools)* | 1. Run `exocore scaffold-engine <id> --out-dir ./my_plugins --with-test`<br>2. Load via `--plugin-dir ./my_plugins` or `EXOCORE_PLUGIN_DIRS`<br>*(See [`EXTENDING.md`](../EXTENDING.md))* | Delete plugin `.py` file from your plugin directory | `exocore/plugins.py` 5-gate check: `always_on == 0`, array `"items"`, no built-in collision, finite JSON |
| **Built-In Engine** (`domain` or `superstack` or `flagship`) | 1. Create engine module<br>2. Register spec & Sound-DNF signals in catalog<br>3. Update tests, `README.md`, `REFERENCES.md` | 1. Delete module<br>2. Remove catalog entry (and router entry if `flagship`)<br>3. Update count assertions in tests & `README.md` | `N/N` `#1` rank, `0/100` casual drift, `45/45` NL recall, `N/N` `dispatch_engine()` smoke OK, `<= 64` char OpenAI schema |
| **ExoNode / Cognitive Bank** | 1. Create bank module in `exocore/exonodes/banks/`<br>2. Register IDs, names & bank metadata in `banks/__init__.py` & `mesh_704.py`<br>3. Update tests & `README.md` | 1. Remove bank module & entries in `banks/__init__.py` / `mesh_704.py`<br>2. Re-verify contiguous IDs & bank ranges<br>3. Update tests & `README.md` | Contiguous IDs/banks, `0` duplicates, `< 0.5 ms` fused trunk, `0/100` casual drift, `0.0` cross-socket diff |
| **Offline Knowledge Vault** | Append concise original cited cards in `exocore/vault_builder.py` (or stream-ingest user dumps via `exocore build-vault`) | Delete card(s) in `vault_builder.py`, rebuild vault cleanly (`--db`), update count tests if hardcoded | `25/25` benchmark Top-1, `0` duplicate SHA-256, `15/15` invariants, `mode=ro` zero writes |
| **MCP Tool** (`exocore mcp` & `POST /mcp`) | Add compact schema + lazy handler in `exocore/mcp_server.py`, update `run_mcp_self_test()` & `tests/test_exocore_full_suite.py` | Remove schema, handler & test assertions in `exocore/mcp_server.py` & tests | Pure-stdlib cold import `< 20 ms` (`< 60 ms` handshake), total schema `3,735 B` (`< 6,000` B), MCP self-test `ok: true` |
| **HTTP Endpoint / Server Feature** | Add handler in `exocore/server.py` (with Bearer `401` auth, `--workspace-root` confinement where applicable, & `raw`-mode isolation) + CLI flag in `exocore/cli.py` + `docs/INTEGRATIONS.md` | Remove route, CLI flag, doc block & test assertions | `X-ExoCore-Mode: raw` 0 added headers/keys, Bearer `401` enforced, recursive 0 legacy keys |

---

## 1. Playbook: Adding a New Executable Engine

Choose the tier first:
- **`domain`** (`exocore/engines/domains/<engine_id>.py` + `exocore/engines/domain_catalog.py`): specialized STEM, math, physics, engineering, finance, law, bio, CAD, media, or security oracle. *(Default choice for most new capabilities.)*
- **`superstack`** (`exocore/engines/superstack/<engine_id>.py` + `exocore/engines/superstack_catalog.py`): inference acceleration, KV/speculative decoding, memory, reasoning/search orchestration, coding loops, or kernel suites.
- **`flagship`** (`exocore/engines/<engine_id>.py` + `FLAGSHIP_ENGINE_SPECS` in `exocore/engines/__init__.py` + `_FLAGSHIP_SIGNALS` in `exocore/router.py`): core platform pillars also run in `exocore self-cert`'s deep flagship invariant suite.

### Step 1.1 — Author the Engine Module
Create `<engine_id>.py` in the tier directory with pure Python stdlib + NumPy (set `requires_scipy=True` in the catalog only if importing `scipy`).

Required module contract:
1. **Real deterministic math/logic** — every action computes verified outputs from inputs (zero synthetic stubs or hardcoded `True` assertions).
2. **Unified `dispatch` entrypoint** accepting both `(action, params)` and a single payload dict, returning strict finite RFC-8259 JSON (`allow_nan=False`), fail-closed `{"ok": False, "error": ...}` on unknown action or bad inputs:
   ```python
   def dispatch(
       action: str | Mapping[str, Any] | None = None,
       params: Mapping[str, Any] | None = None,
   ) -> dict[str, Any]:
       if isinstance(action, Mapping) and params is None:
           payload = dict(action)
           act = str(payload.pop("action", DEFAULT_ACTION)).strip() or DEFAULT_ACTION
       else:
           act = str(action or DEFAULT_ACTION).strip() or DEFAULT_ACTION
           payload = dict(params or {})

       if act == "solve_primary":
           res = _run_primary(payload)
           return {"ok": True, "action": act, "base_weight_mutation": 0.0, **res}
       if act == "self_cert":
           return run_self_cert()
       return {
           "ok": False,
           "action": act,
           "error": f"Unknown action {act!r}. Valid actions: ['solve_primary', 'self_cert']",
       }
   ```
3. **OpenAI Tool Schema (`<= 64` chars function name):** Export `OPENAI_TOOL_SCHEMA` (or `TOOL_SCHEMA` / `get_openai_tool_schema()`) matching `^[a-zA-Z0-9_-]{1,64}$`, and ensure every `"type": "array"` property declares `"items"`.
4. **Built-in `run_self_cert()`:** Verify mathematical invariants deterministically with real edge cases and non-vacuous assertions.

**Completion criterion:** Running `python3 -B -c "import json, <module>; r = <module>.dispatch(); assert r['ok'] is True; json.dumps(r, allow_nan=False); bad = <module>.dispatch('__invalid__'); assert bad['ok'] is False"` exits `0`.

### Step 1.2 — Register the Engine & Sound-DNF Signals
Add one entry to the matching catalog:
- For `domain`: append a `DomainEngineSpec(...)` to `DOMAIN_ENGINE_SPECS` in `exocore/engines/domain_catalog.py`.
- For `superstack`: append a `SuperstackEngineSpec(...)` to `SUPERSTACK_ENGINE_SPECS` in `exocore/engines/superstack_catalog.py`.
- For `flagship`: append an `EngineSpec(...)` to `FLAGSHIP_ENGINE_SPECS` in `exocore/engines/__init__.py` AND add its signal tuple to `exocore/router.py`.

Signal design rules (critical for zero casual drift and `#1` ranking):
- Include an explicit engine-name signal `_sig("explicit_name", r"\b<engine_id>\b", re.IGNORECASE, 3.0)` plus 2–4 high-precision domain phrase regexes (multi-word technical phrases or unmistakable domain symbols).
- Keep `always_on_rules == 0` (every regex must contain a concrete literal anchor extractable by `_SoundDNFSignalIndex` and never match empty strings or everyday casual English).
- Write a distinct `canonical_probe` sentence representing a realistic prompt that MUST rank this engine `#1` across the entire catalog without stealing `#1` from any existing engine.
- Keep `tool_name` length `<= 64` characters and unique across `ENGINE_SPECS`.

**Completion criterion:**
```bash
python3 -B -c "
from exocore.router import ExoCoreRouter
from exocore.engines import ENGINE_SPECS, dispatch_engine
r = ExoCoreRouter()
assert r.always_on_rules == 0
res = dispatch_engine('<engine_id>')
assert res.get('ok') is True
"
```
Verify the router domain rank-one tests, natural-language recall tests (`45/45`), and casual-drift tests (`0/100` casual fires) pass `100%` (zero collisions with existing engines, `0.0%` casual drift).

### Step 1.3 — Update Tests, Docs & Citations
1. In `tests/test_exocore_full_suite.py`: update engine count assertions (`len(ENGINE_SPECS)`, tier counts), add a smoke/parameter entry in the catalog smoke map if the engine's `default_action` requires non-empty parameters, and add a targeted unit test for the new engine's core invariant.
2. In `README.md`: update the engine counts and add the engine to the relevant catalog table.
3. In `REFERENCES.md`: if the engine implements published algorithms/standards, add concise academic citations.
4. Run the **Mandatory 6-Command Release Gate** (Section 6).

---

## 2. Playbook: Removing an Executable Engine Cleanly

1. **Locate all references** before deleting:
   ```bash
   python3 -B -c "
   from pathlib import Path
   target = '<engine_id>'
   for p in sorted(Path('.').rglob('*')):
       if p.is_file() and '.git/' not in p.as_posix() and target in p.read_text(errors='ignore'):
           print(p.as_posix())
   "
   ```
2. **Delete the engine file** (`exocore/engines/<tier>/<engine_id>.py`) and remove its spec entry from `domain_catalog.py`, `superstack_catalog.py`, or `exocore/engines/__init__.py` (+ `exocore/router.py` if `flagship`).
3. **Clean up cross-imports & tests:** Remove any smoke-param override or direct test referencing `<engine_id>` in `tests/test_exocore_full_suite.py`, update engine count assertions and `README.md` catalog counts, and check that no remaining engine imports the deleted module.
4. **Run the Mandatory 6-Command Release Gate** (Section 6).

**Completion criterion:** Zero grep hits for `<engine_id>` anywhere in the repo, and all 6 release-gate commands exit `0`.

---

## 3. Playbook: Adding or Removing ExoNodes & Cognitive Banks

ExoNodes live under `exocore/exonodes/`:
- `kronecker_clifford_trunk.py`: Kronecker + Butterfly + Clifford `Cl(3,1)` + Tensor-Train MPS algebraic stem.
- `structural_upgrade_engine.py`: Hierarchical bank centroid router, Löwdin Stiefel orthogonalization, 64-D Parseval tight-frame whitening, and online split-conformal calibrator.
- `banks/bank_*.py`: Pure-NumPy Cognitive Bank modules.
- `banks/__init__.py`: Authoritative registry (`EXPECTED_EXONODE_COUNT`, `EXPECTED_BANK_COUNT`, `EXONODE_IDS`, `EXONODE_NAMES_704_CANONICAL`, `BANK_METADATA_86`, `BANK_RANGES_86`).
- `mesh_704.py`: Unified `ExoCore704NodeMesh`, fused float64 matmul trunk, and `_SoundExoNode704Index`.

### To Add a New Cognitive Bank (e.g., Bank 87, Nodes 705–712)
1. Create `exocore/exonodes/banks/bank_87_nodes_705_712.py` using pure Python stdlib + NumPy (importing algebraic primitives from `exocore.exonodes.kronecker_clifford_trunk`).
2. Export the standardized bank interface at module bottom:
   - `EXONODE_IDS: tuple[int, ...]` (contiguous 1-based IDs with zero gaps/overlaps)
   - `EXONODE_NAMES: tuple[str, ...]` (unique `*_node` names, zero duplicates across all banks)
   - `BANK_METADATA: tuple[dict[str, Any], ...]` (`bank_index`, `bank_id`, `label`, `node_range: [start, end]`)
   - `smoke_verify() -> dict[str, Any]` executing real NumPy forward evaluation and returning `{"ok": True, ...}` strict finite JSON.
3. Register the new bank module, IDs, names, and metadata in `exocore/exonodes/banks/__init__.py` and update `mesh_704.py` counts/triggers.
4. Verify `certify_mesh_704()` passes `100%` (contiguous IDs & bank ranges, `< 1,000` effective params/node, `< 0.15 ms` Mac / `< 0.50 ms` Xeon fused trunk, Löwdin decoherence `> 10^13x`, `0/100` casual drift, `0.0` cross-socket diff, `base_weight_mutation == 0.0`).

### To Remove a Cognitive Bank
1. Delete the bank file from `exocore/exonodes/banks/`.
2. Remove its IDs, names, and metadata from `exocore/exonodes/banks/__init__.py`, re-index remaining IDs/banks contiguously (`1..N` with zero gaps), and update `mesh_704.py`, `exocore/server.py`, `tests/test_exocore_full_suite.py`, and `README.md`.
3. Run `python3 -B -m exocore.cli exonodes --certify` and the full 6-command release gate.

---

## 4. Playbook: Adding or Removing Offline Knowledge Vault Entries

Two clean ways to extend the Vault:
1. **Runtime user data (zero repo edits):** Stream-ingest local docs, Wikipedia XML dumps, or arXiv JSONL dumps directly into a local SQLite file:
   ```bash
   python3 -B -m exocore.cli build-vault --db ./my_vault.sqlite --ingest-dir /path/to/docs
   python3 -B -m exocore.cli build-vault --db ./my_vault.sqlite --ingest-wiki /path/to/wiki.xml.bz2
   python3 -B -m exocore.cli build-vault --db ./my_vault.sqlite --ingest-arxiv /path/to/arxiv.jsonl.gz
   ```
2. **Built-in curated corpus edits (`exocore/vault_builder.py`):**
   - Add or delete `_entry(...)` records cleanly (original 2–4 sentence factual/formula summaries only; include a `canonical_url_or_ref` citation on every record; never paste copyrighted book chapters, verbatim paper bodies, or benchmark test questions).
   - Rebuild and certify:
     ```bash
     python3 -B -m exocore.cli build-vault --db ./test_vault.sqlite --out ./test_vault_cert.json
     ```
   - Verify `duplicate_sha256 == 0`, `single_clean_file == True`, `top1_hit_rate == "25/25"`, and `15/15` invariants PASS. Delete any temporary test `.sqlite` before committing.

---

## 5. Playbook: Adding or Removing MCP Tools or HTTP Endpoints

### MCP Tools (`exocore/mcp_server.py`)
- **Keep `MCP_TOOL_DEFINITIONS` lean (`< 6,000` bytes total schema):** Every added MCP tool consumes context on every host turn. Prefer extending `exocore_dispatch` engines rather than adding new top-level MCP tools unless the capability is a cross-cutting agent primitive.
- **Preserve pure-stdlib cold boot (`< 20 ms` import / `< 60 ms` handshake):** Import NumPy, engines, or ExoNodes strictly *inside* the `_tool_*` method body — never at top level of `exocore/mcp_server.py`, `exocore/cli.py`, or `exocore/__init__.py`.
- **Enforce `--workspace-root` confinement** via `self._confine_path(...)` on any tool parameter accepting a filesystem path (enforced on both stdio `exocore mcp` and HTTP `exocore serve --workspace-root`).
- **Keep Stdio and Streamable HTTP (`POST /mcp`) in lockstep:** Both execute through `ExoCoreMCPServer.handle_message(...)`, so updating `mcp_server.py` updates both automatically.

### HTTP Server Endpoints (`exocore/server.py`)
- Enforce `self._require_auth()` (Bearer `401`) on every `/v1/*` and `/mcp` route.
- Keep `X-ExoCore-Mode: raw` 100% unmodified upstream passthrough (zero added headers or JSON keys).
- Normalize upstream URLs through `self._build_upstream_url(path)` so trailing `/v1` upstreams never double-prefix `/v1/v1`.
- Update `docs/INTEGRATIONS.md` if adding a new endpoint, header, or CLI flag.

---

## 6. Mandatory 6-Command Release Gate (Every Change)

Run from the repository root with zero bytecode generation (`PYTHONDONTWRITEBYTECODE=1`) and single-threaded BLAS (`OMP_NUM_THREADS=1`):

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m pytest -q tests/test_exocore_full_suite.py tests/test_exocore_interfaces.py
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli self-cert
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.mcp_server --self-test
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli fuzz --limit 5 --seed 107
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-cleanroom
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 -B -m exocore.cli audit-static
```

Every gate MUST meet its exact binary pass bar:
1. `pytest`: **`100%` PASSED** (`0` failures, `0` skips).
2. `exocore self-cert`: **`all_passed: true`** (flagship invariants, 704-ExoNode mesh, Sound-DNF router, loopback HTTP `/health` + `/mcp`, stdio MCP smoke).
3. `exocore.mcp_server --self-test`: **`ok: true`** (`100%` checks, `< 20 ms` pure-stdlib import, `3,735`-byte schema `< 6,000` bytes).
4. `exocore fuzz`: **`0` crash, NaN, hang, or security bugs**.
5. `exocore audit-cleanroom`: **`0` total findings** (`0` contamination, `0` legacy terminology, `0` secret/PII, `0` AST security).
6. `exocore audit-static`: **`0` total findings** across all Python files.

---

## 7. Zero-Downtime Reload on Live Inference Servers

Because ExoCore is a stateless proxy sitting in front of your model server (`llama-server`, `Ollama`, `vLLM`, `SGLang`, `LM Studio`), deploying new ExoCore capabilities **never requires restarting or reloading your multi-gigabyte model weights**:

1. Sync updated ExoCore files to the server (excluding `.git/`, `__pycache__/`, `.pytest_cache/`).
2. Restart **only** the lightweight `exocore serve` proxy process (or systemd unit that reuses the already-warm backend port).
3. Verify `GET /health`, `POST /v1/exocore/decide`, `POST /v1/exocore/exonodes`, `POST /v1/exocore/dispatch`, and `POST /mcp` return `200 OK` while confirming the upstream model server PID remained unchanged.
