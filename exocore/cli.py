"""ExoCore Command-Line Interface (`exocore`).

All heavy ExoCore modules (`engines`, `router`, `server`, `vault_builder`,
`exonodes`, `fuzzer`, `plugins`) are imported lazily inside each subcommand
handler so `exocore mcp` boots in pure Python stdlib without importing NumPy.

Subcommands:
- `exocore serve`           Run the OpenAI-compatible socketed proxy server
- `exocore mcp`             Run the zero-bloat 7-tool stdio MCP JSON-RPC 2.0 server
- `exocore decide`          Execute a <2 ms, 0 AR token JEV System-1 typed decision
- `exocore route`           Route a prompt through the <0.5 ms Sound-DNF zero-drift router
- `exocore dispatch`        Dispatch directly to any of the 265+ deterministic engines
- `exocore exonodes`        Evaluate prompts, list 86 Cognitive Banks, or certify the 704-ExoNode Mesh
- `exocore fuzz`            Run the built-in adversarial torture-fuzzer across registered engines
- `exocore list-engines`    List all 265+ flagship, domain, superstack, and plugin engines
- `exocore scaffold-engine` Scaffold a clean, MIT-licensed, Sound-DNF-safe custom plugin engine
- `exocore build-vault`     Build the 1,539-entry offline SQLite WAL+FTS5 Knowledge Vault
- `exocore self-cert`       Run full 704-ExoNode Mesh + 14/14 flagship + 265-engine router + loopback server + MCP self-certification
- `exocore audit-cleanroom` Run full-repo Zero-Contamination + Secret/PII + AST purity scanner
- `exocore audit-static`    Run deterministic AST static security & stub auditor
- `exocore compact`         Deterministically compact stale tool-call traces with SHA-256 dedup pointers
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from exocore import EXOCORE_VERSION

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_SELECTED_TOOLS = 2
DEFAULT_REQUEST_TIMEOUT_SEC = 390.0
DEFAULT_BATCH_SIZE = 250


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant!r}")


def _maybe_load_plugins(plugin_dirs: Sequence[str] | None) -> dict[str, Any] | None:
    """Strictly lazy plugin loader: imports `exocore.plugins` ONLY when dirs or env var are set."""
    has_cli_dirs = bool(plugin_dirs and any(str(d).strip() for d in plugin_dirs))
    has_env_dirs = bool(os.environ.get("EXOCORE_PLUGIN_DIRS", "").strip())
    if not has_cli_dirs and not has_env_dirs:
        return None
    from exocore.plugins import load_plugin_directories

    return load_plugin_directories(plugin_dirs or None, include_env=True, strict=True)


def _add_plugin_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=None,
        dest="plugin_dirs",
        metavar="DIR",
        help="Optional directory of drop-in ExoCore plugin engines (repeatable; or set EXOCORE_PLUGIN_DIRS).",
    )


def _load_api_key(api_key_file: str | None, *, env_var: str = "EXOCORE_API_KEY") -> str | None:
    if api_key_file:
        key_path = Path(api_key_file)
        if not key_path.is_file():
            raise FileNotFoundError(f"API key file not found: {key_path}")
        content = key_path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"API key file is empty: {key_path}")
        return content
    env_key = os.environ.get(env_var, "").strip()
    return env_key or None


def _run_loopback_server_smoke() -> dict[str, Any]:
    """Spin up an ephemeral loopback mock LLM + ExoCoreServer and verify all HTTP endpoints."""
    import http.server
    import urllib.request

    from exocore.engines import (
        DOMAIN_UNIFIED_SPECS,
        ENGINE_SPECS,
        FLAGSHIP_ENGINE_SPECS,
        SUPERSTACK_UNIFIED_SPECS,
        get_plugin_engine_specs,
    )
    from exocore.exonodes import EXPECTED_BANK_COUNT, EXPECTED_EXONODE_COUNT
    from exocore.server import ExoCoreServer

    plugin_specs = get_plugin_engine_specs()
    expected_engines = len(ENGINE_SPECS) + len(plugin_specs)

    class _MockUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-local-llm", "object": "model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            resp = {
                "id": "chatcmpl-exocore-smoke",
                "object": "chat.completion",
                "model": req.get("model", "mock-local-llm"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "smoke-ok"},
                    "finish_reason": "stop",
                }],
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    mock_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    mock_port = mock_srv.server_address[1]
    mock_thread = threading.Thread(target=mock_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    mock_thread.start()
    try:
        with ExoCoreServer(upstream_url=f"http://127.0.0.1:{mock_port}", host="127.0.0.1", port=0) as srv:
            with urllib.request.urlopen(f"{srv.base_url}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
            with urllib.request.urlopen(f"{srv.base_url}/v1/models", timeout=5) as r:
                models = json.loads(r.read().decode("utf-8"))
            chat_req = urllib.request.Request(
                f"{srv.base_url}/v1/chat/completions",
                data=json.dumps({"model": "mock-local-llm", "messages": [{"role": "user", "content": "Hey, how is your day going?"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(chat_req, timeout=5) as r:
                casual_path_hdr = r.headers.get("X-ExoCore-Path", "")
                chat_resp = json.loads(r.read().decode("utf-8"))
            dec_req = urllib.request.Request(
                f"{srv.base_url}/v1/exocore/decide",
                data=json.dumps({"text": "Classify this invoice schema contract strictly."}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(dec_req, timeout=5) as r:
                decide_resp = json.loads(r.read().decode("utf-8"))
            disp_req = urllib.request.Request(
                f"{srv.base_url}/v1/exocore/dispatch",
                data=json.dumps({"engine": "tiered_nvme_moe_runtime", "action": "list_profiles", "params": {}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(disp_req, timeout=5) as r:
                dispatch_resp = json.loads(r.read().decode("utf-8"))
            exo_req = urllib.request.Request(
                f"{srv.base_url}/v1/exocore/exonodes",
                data=json.dumps({"text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor."}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(exo_req, timeout=5) as r:
                exonodes_resp = json.loads(r.read().decode("utf-8"))
            mcp_req = urllib.request.Request(
                f"{srv.base_url}/mcp",
                data=json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/list",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(mcp_req, timeout=5) as r:
                mcp_http_resp = json.loads(r.read().decode("utf-8"))
            mcp_http_tools = mcp_http_resp.get("result", {}).get("tools", [])

            passed = bool(
                health.get("status") == "ok"
                and health.get("exonodes") == EXPECTED_EXONODE_COUNT
                and health.get("exonodes_count") == EXPECTED_EXONODE_COUNT
                and health.get("cognitive_banks") == EXPECTED_BANK_COUNT
                and health.get("exonode_mesh_ready") is True
                and health.get("mcp_http_endpoint") == "/mcp"
                and health.get("mcp_streamable_http_ready") is True
                and health.get("engines") == expected_engines
                and health.get("flagship_engines") == len(FLAGSHIP_ENGINE_SPECS)
                and health.get("domain_engines") == len(DOMAIN_UNIFIED_SPECS)
                and health.get("superstack_engines") == len(SUPERSTACK_UNIFIED_SPECS)
                and health.get("plugin_engines") == len(plugin_specs)
                and health.get("base_weight_mutation") == 0.0
                and health.get("casual_drift") == 0.0
                and isinstance(models.get("data"), list)
                and casual_path_hdr == "casual-zero-drift"
                and "exocore_trace" not in chat_resp
                and decide_resp.get("ok") is True
                and decide_resp.get("autoregressive_tokens") == 0
                and dispatch_resp.get("ok") is True
                and exonodes_resp.get("ok") is True
                and exonodes_resp.get("exonodes_count") == EXPECTED_EXONODE_COUNT
                and exonodes_resp.get("cognitive_banks") == EXPECTED_BANK_COUNT
                and exonodes_resp.get("triggered_count", 0) >= 1
                and isinstance(mcp_http_tools, list)
                and len(mcp_http_tools) == 7
            )
            return {
                "passed": passed,
                "health_ok": health.get("status") == "ok",
                "exonodes_reported": health.get("exonodes_count"),
                "cognitive_banks_reported": health.get("cognitive_banks"),
                "engines_reported": health.get("engines"),
                "plugin_engines_reported": health.get("plugin_engines", 0),
                "casual_fast_path_header": casual_path_hdr,
                "decide_ar_tokens": decide_resp.get("autoregressive_tokens"),
                "dispatch_ok": bool(dispatch_resp.get("ok")),
                "exonodes_ok": bool(exonodes_resp.get("ok")),
                "exonodes_triggered": int(exonodes_resp.get("triggered_count", 0)),
                "mcp_http_ok": isinstance(mcp_http_tools, list) and len(mcp_http_tools) == 7,
            }
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


def _cmd_serve(args: argparse.Namespace) -> int:
    from exocore.engines import (
        DOMAIN_UNIFIED_SPECS,
        FLAGSHIP_ENGINE_SPECS,
        SUPERSTACK_UNIFIED_SPECS,
    )
    from exocore.exonodes import EXPECTED_BANK_COUNT, EXPECTED_EXONODE_COUNT
    from exocore.server import ExoCoreServer

    api_key = _load_api_key(args.api_key_file, env_var="EXOCORE_API_KEY")
    upstream_api_key = _load_api_key(args.upstream_api_key_file, env_var="EXOCORE_UPSTREAM_API_KEY")
    srv = ExoCoreServer(
        upstream_url=args.upstream,
        aux_upstream_url=args.aux_upstream,
        aux_model_name=args.aux_model_name,
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        api_key=api_key,
        upstream_api_key=upstream_api_key,
        upstream_auth_mirror=bool(args.upstream_auth_mirror),
        vault_db=args.vault_db,
        workspace_root=args.workspace_root,
        plugin_dirs=args.plugin_dirs,
        max_selected_tools=args.max_selected_tools,
        allow_non_loopback_upstream=bool(args.allow_non_loopback_upstream),
        upstream_timeout_sec=args.request_timeout,
    )
    health = srv.handle_health()
    plugin_note = f" + {health['plugin_engines']} plugin" if health.get("plugin_engines", 0) > 0 else ""
    sys.stderr.write(
        f"[exocore v{EXOCORE_VERSION}] serving on http://{args.host}:{args.port} "
        f"-> upstream {health['upstream']} (exonodes={EXPECTED_EXONODE_COUNT} [{EXPECTED_BANK_COUNT} banks], "
        f"engines={health['engines']}: "
        f"{len(FLAGSHIP_ENGINE_SPECS)} flagship + {len(DOMAIN_UNIFIED_SPECS)} domain + "
        f"{len(SUPERSTACK_UNIFIED_SPECS)} superstack{plugin_note}, "
        f"vault={health['knowledge_vault_entries']} [ro], "
        f"max_tools={srv.max_selected_tools}, timeout={srv.upstream_timeout_sec:.0f}s, "
        f"auth={'on' if api_key else 'off'}, "
        f"upstream_auth={'on' if health['upstream_auth_configured'] else 'off'})\n"
    )
    srv.start()
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from exocore.mcp_server import ExoCoreMCPServer, run_mcp_self_test

    if args.self_test:
        res = run_mcp_self_test(vault_db=args.vault_db, plugin_dirs=args.plugin_dirs)
        _print_json(res)
        return 0 if res.get("ok") else 1

    srv = ExoCoreMCPServer(
        vault_db=args.vault_db,
        workspace_root=args.workspace_root,
        plugin_dirs=args.plugin_dirs,
    )
    try:
        srv.serve_stdio()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    return 0


def _cmd_decide(args: argparse.Namespace) -> int:
    text = str(args.text or "").strip()
    if not text:
        _print_json({"ok": False, "error": "--text must be a non-empty string."})
        return 2

    params: dict[str, Any] = {"text": text}
    if args.schema_json is not None:
        schema_obj = json.loads(args.schema_json, parse_constant=_reject_non_finite_json)
        if not isinstance(schema_obj, dict):
            _print_json({"ok": False, "error": "--schema-json must decode to a JSON object."})
            return 2
        params["schema"] = schema_obj
    if args.labels:
        params["labels"] = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]

    from exocore.engines import dispatch_engine

    t0 = time.perf_counter()
    res = dispatch_engine("jev_system1_decisions", "jev_parallel_typed_decision", params)
    out = {
        "ok": bool(res.get("ok")),
        "autoregressive_tokens": 0,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "decision": res,
    }
    _print_json(out)
    return 0 if out["ok"] else 1


def _cmd_route(args: argparse.Namespace) -> int:
    text = str(args.text or "").strip()
    if not text:
        _print_json({"ok": False, "error": "--text must be a non-empty string."})
        return 2
    if not (1 <= int(args.top_k) <= 20):
        _print_json({"ok": False, "error": "--top-k must be an integer in [1, 20]."})
        return 2

    _maybe_load_plugins(args.plugin_dirs)
    from exocore.router import ExoCoreRouter

    router = ExoCoreRouter()
    decision = router.route(text, top_k=int(args.top_k))
    out = {
        "ok": True,
        "engine_count": router.engine_count,
        **decision.to_dict(),
    }
    _print_json(out)
    return 0


def _cmd_dispatch(args: argparse.Namespace) -> int:
    params = json.loads(args.params, parse_constant=_reject_non_finite_json)
    if not isinstance(params, dict):
        _print_json({"ok": False, "error": "--params must be a JSON object."})
        return 2

    _maybe_load_plugins(args.plugin_dirs)
    from exocore.engines import dispatch_engine

    res = dispatch_engine(args.engine, args.action, params)
    _print_json(res)
    return 0 if res.get("ok") else 1


def _cmd_exonodes(args: argparse.Namespace) -> int:
    if not (1 <= int(args.top_k) <= 64):
        _print_json({"ok": False, "error": "--top-k must be an integer in [1, 64]."})
        return 2

    from exocore.exonodes import (
        EXPECTED_EXONODE_COUNT,
        certify_mesh_704,
        get_default_exonode_mesh_704,
        list_banks,
    )

    if args.list_banks:
        banks = list_banks()
        doc = {
            "ok": True,
            "exonodes_count": EXPECTED_EXONODE_COUNT,
            "cognitive_banks": len(banks),
            "banks": banks,
        }
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        _print_json(doc)
        return 0

    if args.certify:
        cert = certify_mesh_704()
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(cert, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        _print_json(cert)
        return 0 if cert.get("all_passed") else 1

    text = str(args.text or "").strip()
    if not text:
        _print_json({"ok": False, "error": "Provide --text <prompt>, --certify, or --list-banks."})
        return 2
    res = get_default_exonode_mesh_704().evaluate_prompt(text, top_k=int(args.top_k))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _print_json(res)
    return 0 if res.get("ok") else 1


def _cmd_fuzz(args: argparse.Namespace) -> int:
    if args.limit is not None and int(args.limit) < 1:
        _print_json({"ok": False, "error": "--limit must be an integer >= 1."})
        return 2
    timeout_val = float(args.timeout)
    if not math.isfinite(timeout_val) or timeout_val <= 0.0:
        _print_json({"ok": False, "error": "--timeout must be a finite number > 0."})
        return 2

    _maybe_load_plugins(args.plugin_dirs)
    from exocore.engines import get_all_engine_specs, get_plugin_engine_specs
    from exocore.fuzzer import discover_exocore_engines, run_adversarial_fuzz_suite

    tool_filter: list[str] | None = None
    if args.engines:
        tool_filter = [e.strip() for e in str(args.engines).split(",") if e.strip()]
        if not tool_filter:
            _print_json({"ok": False, "error": "--engines must specify at least one engine ID."})
            return 2
    elif args.limit is not None:
        limit = int(args.limit)
        all_ids = [spec.engine_id for spec in get_all_engine_specs()]
        if args.seed is not None:
            rng = random.Random(int(args.seed))
            shuffled = list(all_ids)
            rng.shuffle(shuffled)
            tool_filter = shuffled[:limit]
        else:
            tool_filter = all_ids[:limit]

    plugin_specs = get_plugin_engine_specs()
    if plugin_specs:
        from exocore.plugins import build_plugin_fuzz_targets

        builtin_targets, _ = discover_exocore_engines(
            tool_filter=tool_filter,
            use_raw_dispatcher=False,
        )
        plugin_targets = build_plugin_fuzz_targets(
            tool_filter=tool_filter,
            use_raw_dispatcher=False,
        )
        combined = builtin_targets + plugin_targets
        receipt = run_adversarial_fuzz_suite(
            lab_root=_DEFAULT_REPO_ROOT,
            custom_tools=combined,
            per_call_timeout_sec=timeout_val,
        )
    else:
        receipt = run_adversarial_fuzz_suite(
            lab_root=_DEFAULT_REPO_ROOT,
            tool_filter=tool_filter,
            per_call_timeout_sec=timeout_val,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    _print_json(receipt)
    return 0 if receipt.get("verdict") == "PASS" else 1


def _cmd_list_engines(args: argparse.Namespace) -> int:
    _maybe_load_plugins(args.plugin_dirs)
    from exocore.engines import list_engines

    items = list_engines(tier=args.tier, workflow_group=args.group)
    flagship_total = sum(1 for x in items if x["tier"] == "flagship")
    domain_total = sum(1 for x in items if x["tier"] == "domain")
    superstack_total = sum(1 for x in items if x["tier"] == "superstack")
    plugin_total = sum(1 for x in items if x["tier"] == "plugin")
    if args.json:
        _print_json({
            "total": len(items),
            "flagship_total": flagship_total,
            "domain_total": domain_total,
            "superstack_total": superstack_total,
            "plugin_total": plugin_total,
            "engines": items,
        })
        return 0
    plugin_part = f", {plugin_total} plugin" if plugin_total > 0 else ""
    print(
        f"ExoCore Registered Engines: {len(items)} "
        f"({flagship_total} flagship, {domain_total} domain, {superstack_total} superstack{plugin_part})"
    )
    for idx, item in enumerate(items, 1):
        scipy_tag = " [scipy]" if item["requires_scipy"] else ""
        print(f"  {idx:3d}. [{item['tier']:10s}] {item['engine_id']} ({item['workflow_group']}){scipy_tag}")
    return 0


def _cmd_scaffold_engine(args: argparse.Namespace) -> int:
    from exocore.plugins import scaffold_engine_file

    extra_actions = (
        tuple(a.strip() for a in str(args.actions).split(",") if a.strip())
        if args.actions is not None
        else ("verify",)
    )
    keywords = (
        tuple(k.strip() for k in str(args.keywords).split(",") if k.strip())
        if args.keywords
        else None
    )
    summary = scaffold_engine_file(
        args.engine_id,
        Path(args.out_dir),
        description=args.description,
        group=args.group,
        default_action=args.default_action,
        extra_actions=extra_actions,
        signal_keywords=keywords,
        with_test=bool(args.with_test),
        overwrite=bool(args.overwrite),
    )
    _print_json(summary)
    return 0


def _cmd_build_vault(args: argparse.Namespace) -> int:
    if int(args.batch_size) < 1:
        _print_json({"ok": False, "error": "--batch-size must be an integer >= 1."})
        return 2
    if args.max_docs is not None and int(args.max_docs) < 1:
        _print_json({"ok": False, "error": "--max-docs must be an integer >= 1."})
        return 2

    # Validate ingest/verify source paths BEFORE opening/creating any SQLite DB file on disk!
    if args.verify_receipt:
        vr_path = Path(args.verify_receipt).expanduser()
        if not vr_path.is_file():
            raise FileNotFoundError(f"Vault receipt file not found: {vr_path}")
    if args.ingest_wiki:
        wiki_path = Path(args.ingest_wiki).expanduser()
        if not wiki_path.is_file():
            raise FileNotFoundError(f"Wikipedia dump file not found: {wiki_path}")
    if args.ingest_arxiv:
        arxiv_path = Path(args.ingest_arxiv).expanduser()
        if not arxiv_path.is_file():
            raise FileNotFoundError(f"arXiv JSONL file not found: {arxiv_path}")
    if args.ingest_dir:
        dir_path = Path(args.ingest_dir).expanduser()
        if not dir_path.is_dir():
            raise FileNotFoundError(f"Ingest directory not found: {dir_path}")

    from exocore.vault_builder import (
        SovereignKnowledgeVault,
        build_and_certify_sovereign_vault,
        checkpoint_and_finalize_vault,
        ingest_arxiv_jsonl_stream,
        ingest_local_directory,
        ingest_wikipedia_xml_dump,
        verify_corpus_receipt,
    )

    if args.verify_receipt:
        verdict = verify_corpus_receipt(Path(args.verify_receipt))
        _print_json(verdict)
        return 0 if verdict.get("valid") else 1

    db_path = Path(args.db).resolve()
    allowed_root = Path(args.allowed_root).resolve() if args.allowed_root else None

    if args.ingest_wiki:
        with SovereignKnowledgeVault(db_path, read_only=False, allowed_root=allowed_root) as vault:
            res = ingest_wikipedia_xml_dump(
                vault,
                args.ingest_wiki,
                allowed_root=allowed_root,
                max_docs=args.max_docs,
                batch_size=args.batch_size,
            )
        cp = checkpoint_and_finalize_vault(db_path, allowed_root=allowed_root)
        res["checkpoint"] = cp
        _print_json(res)
        return 0 if res.get("ok") and cp.get("ok") else 1

    if args.ingest_arxiv:
        with SovereignKnowledgeVault(db_path, read_only=False, allowed_root=allowed_root) as vault:
            res = ingest_arxiv_jsonl_stream(
                vault,
                args.ingest_arxiv,
                allowed_root=allowed_root,
                max_docs=args.max_docs,
                batch_size=args.batch_size,
            )
        cp = checkpoint_and_finalize_vault(db_path, allowed_root=allowed_root)
        res["checkpoint"] = cp
        _print_json(res)
        return 0 if res.get("ok") and cp.get("ok") else 1

    if args.ingest_dir:
        with SovereignKnowledgeVault(db_path, read_only=False, allowed_root=allowed_root) as vault:
            res = ingest_local_directory(
                vault,
                args.ingest_dir,
                allowed_root=allowed_root,
                batch_size=args.batch_size,
            )
        cp = checkpoint_and_finalize_vault(db_path, allowed_root=allowed_root)
        res["checkpoint"] = cp
        _print_json(res)
        return 0 if res.get("ok") and cp.get("ok") else 1

    cert_path = Path(args.out).resolve() if args.out else None
    cert = build_and_certify_sovereign_vault(
        db_path=db_path,
        cert_path=cert_path,
        allowed_root=allowed_root,
        overwrite=not bool(args.no_overwrite),
    )
    verdict = verify_corpus_receipt(cert_path if cert_path is not None else cert)
    p = cert["payload"]
    summary = {
        "ok": bool(p["all_invariants_passed"] and verdict["valid"]),
        "total_docs": p["total_docs"],
        "total_passages": p["total_passages"],
        "db_path": p["db_path"],
        "db_bytes": p["db_bytes"],
        "db_sha256": p["db_sha256"],
        "single_clean_file": p["single_clean_file"],
        "duplicate_sha256": p["duplicate_sha256"],
        "top1_hit_rate": p["benchmark_25_queries"]["top1_hit_rate"],
        "top3_hit_rate": p["benchmark_25_queries"]["top3_hit_rate"],
        "median_query_ms": p["benchmark_25_queries"]["median_query_ms"],
        "elapsed_ms": p["elapsed_ms"],
        "invariants": f"{p['invariants_passed']}/{p['invariants_total']}",
        "receipt_verified": verdict["valid"],
        "receipt_sha256": cert["receipt_sha256"],
        "cert_path": str(cert_path) if cert_path is not None else None,
    }
    _print_json(summary)
    return 0 if summary["ok"] else 1


def _cmd_self_cert(args: argparse.Namespace) -> int:
    _maybe_load_plugins(args.plugin_dirs)
    from exocore.engines import (
        DOMAIN_UNIFIED_SPECS,
        ENGINE_SPECS,
        FLAGSHIP_ENGINE_SPECS,
        SUPERSTACK_UNIFIED_SPECS,
        get_plugin_engine_specs,
        run_all_self_certifications,
    )
    from exocore.exonodes import EXPECTED_BANK_COUNT, EXPECTED_EXONODE_COUNT, certify_mesh_704
    from exocore.mcp_server import run_mcp_self_test
    from exocore.router import ExoCoreRouter

    t0 = time.perf_counter()
    plugin_specs = get_plugin_engine_specs()
    expected_routed_engines = len(ENGINE_SPECS) + len(plugin_specs)

    engines_report = run_all_self_certifications(seed=args.seed)
    mesh_cert = certify_mesh_704(seed=args.seed if args.seed is not None else 20267040)
    router = ExoCoreRouter()
    casual_probe = router.route("Hey there! What is a good recipe for banana pancakes?")
    domain_probe = router.route("Inspect this GGUF v3 header and run Stiefel manifold bus routing.")
    server_smoke = _run_loopback_server_smoke()
    mcp_smoke = run_mcp_self_test()

    report: dict[str, Any] = {
        "schema_version": "exocore.full_self_cert.v2",
        "version": EXOCORE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exonodes_total": EXPECTED_EXONODE_COUNT,
        "cognitive_banks_total": EXPECTED_BANK_COUNT,
        "catalog_engines_total": len(ENGINE_SPECS),
        "flagship_engines_total": len(FLAGSHIP_ENGINE_SPECS),
        "domain_engines_total": len(DOMAIN_UNIFIED_SPECS),
        "superstack_engines_total": len(SUPERSTACK_UNIFIED_SPECS),
        "plugin_engines_total": len(plugin_specs),
        "plugin_engine_ids": [s.engine_id for s in plugin_specs],
        "exonode_mesh_704": {
            "passed": bool(mesh_cert["all_passed"]),
            "exonodes_count": mesh_cert["exonodes_count"],
            "cognitive_banks": mesh_cert["cognitive_banks"],
            "pass_ratio": mesh_cert["pass_ratio"],
            "fused_trunk_mean_ms": mesh_cert["fused_trunk"]["mean_fused_latency_ms"],
            "lowdin_decoherence_factor": mesh_cert["stiefel_decoherence"]["cross_bank_interference_reduction_factor"],
            "casual_false_fires": mesh_cert["casual_chat_benchmark"]["false_fire_ratio"],
            "cross_socket_max_core_diff": mesh_cert["cross_socket_transfer"]["max_core_abs_diff"],
            "receipt_sha256": mesh_cert["receipt_sha256"],
        },
        "engines": engines_report,
        "router_smoke": {
            "passed": bool(
                casual_probe.casual_fast_path
                and domain_probe.top_engine == "signal_manifold_bus"
                and router.always_on_rules == 0
                and router.engine_count == expected_routed_engines
            ),
            "casual_fast_path": casual_probe.casual_fast_path,
            "domain_top_engine": domain_probe.top_engine,
            "always_on_rules": router.always_on_rules,
            "routed_catalog_size": router.engine_count,
        },
        "server_smoke": server_smoke,
        "mcp_smoke": mcp_smoke,
        "all_passed": bool(
            engines_report["all_passed"]
            and mesh_cert["all_passed"]
            and casual_probe.casual_fast_path
            and domain_probe.top_engine == "signal_manifold_bus"
            and router.always_on_rules == 0
            and router.engine_count == expected_routed_engines
            and server_smoke["passed"]
            and mcp_smoke["passed"]
        ),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    report["sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    _print_json(report)
    return 0 if report["all_passed"] else 1


def _cmd_audit_cleanroom(args: argparse.Namespace) -> int:
    from exocore.cleanroom_audit import audit_repository

    root = Path(args.root).resolve() if args.root else _DEFAULT_REPO_ROOT
    receipt = audit_repository(root)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    _print_json(receipt)
    return 0 if receipt["passed"] else 1


def _cmd_audit_static(args: argparse.Namespace) -> int:
    from exocore.static_audit import audit_directory

    root = Path(args.root).resolve() if args.root else _DEFAULT_REPO_ROOT
    report = audit_directory(root, include_stubs=bool(args.include_stubs))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    _print_json(report)
    return 0 if report["passed"] else 1


def _cmd_compact(args: argparse.Namespace) -> int:
    if args.input:
        in_path = Path(args.input)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input messages file not found: {in_path}")
        raw_text = in_path.read_text(encoding="utf-8")
        loaded = json.loads(raw_text, parse_constant=_reject_non_finite_json)
        msgs = loaded.get("messages", loaded) if isinstance(loaded, dict) else loaded
    elif args.messages_json:
        loaded = json.loads(args.messages_json, parse_constant=_reject_non_finite_json)
        msgs = loaded.get("messages", loaded) if isinstance(loaded, dict) else loaded
    else:
        _print_json({"ok": False, "error": "Provide --input <json-file> or --messages-json '<json>'."})
        return 2

    from exocore.server import compact_conversation_traces

    res = compact_conversation_traces(
        msgs,
        keep_recent=args.keep_recent,
        max_tool_chars=args.max_tool_chars,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    _print_json(res)
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exocore",
        description="ExoCore — Socketed, zero-mutation dual-process exoskeleton for local OpenAI-compatible LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"exocore {EXOCORE_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible ExoCore proxy server.")
    p_serve.add_argument("--upstream", default="http://127.0.0.1:8080", help="Upstream OpenAI-compatible LLM server URL.")
    p_serve.add_argument("--aux-upstream", default=None, help="Optional fast auxiliary upstream URL for utility roles (title/translate/timeline/summarize via X-ExoCore-Role).")
    p_serve.add_argument("--aux-model-name", default=None, help="Optional model name override sent to --aux-upstream.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; accepts LAN/Tailscale IP when explicitly passed).")
    p_serve.add_argument("--port", type=int, default=18080, help="Bind port (default: 18080).")
    p_serve.add_argument("--model-name", default=None, help="Optional model alias advertised in /v1/models and /health.")
    p_serve.add_argument("--api-key-file", default=None, help="Optional file containing Bearer API key for client 401 auth.")
    p_serve.add_argument("--upstream-api-key-file", default=None, help="Optional file containing Bearer API key forwarded to upstream LLM server.")
    p_serve.add_argument("--upstream-auth-mirror", action="store_true", help="Mirror --api-key-file as the upstream Bearer token when --upstream-api-key-file is omitted.")
    p_serve.add_argument("--vault-db", default=None, help="Optional path to prebuilt SQLite Knowledge Vault (opened strictly mode=ro, zero writes).")
    p_serve.add_argument("--workspace-root", default=None, help="Optional strict directory confinement boundary for embedded /mcp file & CodeGraph tools.")
    _add_plugin_dir_arg(p_serve)
    p_serve.add_argument("--max-selected-tools", type=int, default=DEFAULT_MAX_SELECTED_TOOLS, help="Maximum ExoCore OpenAI tools injected on domain turns (default: 2; 0 on casual chat).")
    p_serve.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_SEC, help="Upstream request timeout in seconds (default: 390; overridable via X-ExoCore-Timeout up to 720s).")
    p_serve.add_argument("--allow-non-loopback-upstream", action="store_true", help="Allow forwarding to non-loopback upstream URLs.")
    p_serve.set_defaults(func=_cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Run the zero-bloat 7-tool stdio MCP JSON-RPC 2.0 server.")
    p_mcp.add_argument("--vault-db", default=None, help="Optional path to prebuilt SQLite Knowledge Vault (opened strictly mode=ro, zero writes).")
    p_mcp.add_argument("--workspace-root", default=None, help="Optional strict directory confinement boundary for CodeGraph and file paths.")
    _add_plugin_dir_arg(p_mcp)
    p_mcp.add_argument("--self-test", action="store_true", help="Run deterministic MCP protocol + 7-tool self-test and print JSON receipt.")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_decide = sub.add_parser("decide", help="Run a <2 ms, 0 AR token JEV System-1 typed decision.")
    p_decide.add_argument("--text", required=True, help="Input prompt/text to classify or decide.")
    p_decide.add_argument("--schema-json", default=None, help="Optional JSON schema contract string.")
    p_decide.add_argument("--labels", default=None, help="Optional comma-separated candidate labels.")
    p_decide.set_defaults(func=_cmd_decide)

    p_route = sub.add_parser("route", help="Route a prompt through the <0.5 ms Sound-DNF zero-drift router.")
    p_route.add_argument("--text", required=True, help="Prompt text to route.")
    p_route.add_argument("--top-k", type=int, default=5, help="Maximum number of ranked engines to return (1..20, default: 5).")
    _add_plugin_dir_arg(p_route)
    p_route.set_defaults(func=_cmd_route)

    p_disp = sub.add_parser("dispatch", help="Dispatch directly to any of the 265+ deterministic ExoCore engines.")
    p_disp.add_argument("--engine", required=True, help="Engine ID (e.g. signal_manifold_bus, optimization_graph_oracle, xgrammar2_constrained_decoder).")
    p_disp.add_argument("--action", default=None, help="Engine action/mode (defaults to engine default action).")
    p_disp.add_argument("--params", default="{}", help="JSON object of parameters.")
    _add_plugin_dir_arg(p_disp)
    p_disp.set_defaults(func=_cmd_dispatch)

    p_exo = sub.add_parser("exonodes", help="Evaluate prompts, list 86 Cognitive Banks, or certify the 704-ExoNode Mesh.")
    p_exo.add_argument("--text", default=None, help="Prompt text to evaluate across the 704-ExoNode / 86-Bank Cognitive Mesh.")
    p_exo.add_argument("--top-k", type=int, default=8, help="Number of top scored ExoNodes to return (1..64, default: 8).")
    p_exo.add_argument("--certify", action="store_true", help="Run full 704-ExoNode / 86-Bank Mesh self-certification.")
    p_exo.add_argument("--list-banks", action="store_true", help="List all 86 contiguous Cognitive Banks.")
    p_exo.add_argument("--out", default=None, help="Optional output path for JSON receipt.")
    p_exo.set_defaults(func=_cmd_exonodes)

    p_fuzz = sub.add_parser("fuzz", help="Run built-in adversarial torture-fuzzer across ExoCore engines.")
    p_fuzz.add_argument("--limit", type=int, default=None, help="Optional limit on number of engines to fuzz (>= 1).")
    p_fuzz.add_argument("--engines", default=None, help="Optional comma-separated list of engine IDs to fuzz.")
    p_fuzz.add_argument("--seed", type=int, default=None, help="Optional deterministic seed when sampling engines with --limit.")
    p_fuzz.add_argument("--timeout", type=float, default=5.0, help="Per-call timeout bound in seconds (> 0, default: 5.0).")
    _add_plugin_dir_arg(p_fuzz)
    p_fuzz.add_argument("--out", default=None, help="Optional output path for sealed JSON receipt.")
    p_fuzz.set_defaults(func=_cmd_fuzz)

    p_list = sub.add_parser("list-engines", help="List all 265+ registered flagship, domain, superstack, and plugin engines.")
    p_list.add_argument("--tier", choices=("all", "flagship", "domain", "superstack", "plugin"), default="all", help="Filter by engine tier.")
    p_list.add_argument("--group", default=None, help="Optional substring filter on workflow group.")
    _add_plugin_dir_arg(p_list)
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_list.set_defaults(func=_cmd_list_engines)

    p_scaff = sub.add_parser("scaffold-engine", help="Generate a clean, MIT-licensed, Sound-DNF-safe custom plugin engine.")
    p_scaff.add_argument("engine_id", help="Snake_case engine ID (^[a-z][a-z0-9_]{1,62}$).")
    p_scaff.add_argument("--out-dir", required=True, help="Target directory where <engine_id>.py will be written.")
    p_scaff.add_argument("--description", default=None, help="Short description of what the custom engine computes.")
    p_scaff.add_argument("--group", default="custom", help="Workflow group label (default: custom).")
    p_scaff.add_argument("--default-action", default="analyze", help="Default action name (default: analyze).")
    p_scaff.add_argument("--actions", default="verify", help="Comma-separated extra action names (default: verify).")
    p_scaff.add_argument("--keywords", default=None, help="Optional comma-separated Sound-DNF routing keywords.")
    p_scaff.add_argument("--with-test", action="store_true", help="Also generate a companion pytest file test_<engine_id>.py.")
    p_scaff.add_argument("--overwrite", action="store_true", help="Overwrite existing plugin/test file if present.")
    p_scaff.set_defaults(func=_cmd_scaffold_engine)

    p_vault = sub.add_parser("build-vault", help="Build the 1,539-entry offline SQLite WAL+FTS5 Knowledge Vault.")
    p_vault.add_argument("--db", default="./exocore_knowledge_vault.sqlite", help="Output SQLite vault path.")
    p_vault.add_argument("--out", default=None, help="Optional output path for SHA-256 certification JSON.")
    p_vault.add_argument("--allowed-root", default=None, help="Optional strict root confinement boundary.")
    p_vault.add_argument("--no-overwrite", action="store_true", help="Append/merge instead of overwriting existing DB.")
    p_vault.add_argument("--verify-receipt", default=None, help="Verify an existing vault certification receipt.")
    p_vault.add_argument("--ingest-wiki", default=None, help="Stream-ingest Wikipedia .xml/.xml.gz/.xml.bz2 dump.")
    p_vault.add_argument("--ingest-arxiv", default=None, help="Stream-ingest arXiv .jsonl/.jsonl.gz/.jsonl.bz2 stream.")
    p_vault.add_argument("--ingest-dir", default=None, help="Recursively stream-ingest local directory.")
    p_vault.add_argument("--max-docs", type=int, default=None, help="Optional cap on streamed documents.")
    p_vault.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Atomic SQLite batch commit size.")
    p_vault.set_defaults(func=_cmd_build_vault)

    p_cert = sub.add_parser("self-cert", help="Run 704-ExoNode Mesh + 14/14 flagship + 265-engine router + loopback server + MCP self-certification.")
    _add_plugin_dir_arg(p_cert)
    p_cert.add_argument("--out", default=None, help="Optional output path for JSON receipt.")
    p_cert.add_argument("--seed", type=int, default=None, help="Optional deterministic seed override.")
    p_cert.set_defaults(func=_cmd_self_cert)

    p_audit = sub.add_parser("audit-cleanroom", help="Run full-repo Zero-Contamination + Secret/PII + AST purity audit.")
    p_audit.add_argument("--root", default=None, help="Repository root to audit (defaults to ExoCore package root).")
    p_audit.add_argument("--out", default=None, help="Optional output path for JSON audit receipt.")
    p_audit.set_defaults(func=_cmd_audit_cleanroom)

    p_static = sub.add_parser("audit-static", help="Run deterministic AST static security & stub audit across Python files.")
    p_static.add_argument("--root", default=None, help="Repository root to scan (defaults to ExoCore package root).")
    p_static.add_argument("--include-stubs", action="store_true", help="Also flag empty pass/... or NotImplementedError stubs.")
    p_static.add_argument("--out", default=None, help="Optional output path for JSON audit report.")
    p_static.set_defaults(func=_cmd_audit_static)

    p_compact = sub.add_parser("compact", help="Deterministically compact stale verbose tool-call traces (SHA-256 dedup pointers, zero vault writes).")
    p_compact.add_argument("--input", default=None, help="Path to JSON file containing a messages list or {messages:[...]} object.")
    p_compact.add_argument("--messages-json", default=None, help="Inline JSON string of messages list or {messages:[...]} object.")
    p_compact.add_argument("--keep-recent", type=int, default=4, help="Number of most recent turns kept verbatim (default: 4).")
    p_compact.add_argument("--max-tool-chars", type=int, default=240, help="Character threshold above which stale tool outputs are compacted (default: 240).")
    p_compact.add_argument("--out", default=None, help="Optional output path for compacted JSON result.")
    p_compact.set_defaults(func=_cmd_compact)

    return parser


def _emit_cli_error(command: str, exc: BaseException, *, stderr_only: bool) -> None:
    msg = str(exc).strip() or type(exc).__name__
    if stderr_only:
        sys.stderr.write(f"exocore {command} error: {msg}\n")
    else:
        _print_json({"ok": False, "command": command, "error": msg, "error_type": type(exc).__name__})


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = str(getattr(args, "command", "cli"))
    stderr_only = cmd == "serve" or (cmd == "mcp" and not bool(getattr(args, "self_test", False)))

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except (
        ValueError,
        KeyError,
        FileNotFoundError,
        FileExistsError,
        NotADirectoryError,
        IsADirectoryError,
        PermissionError,
        json.JSONDecodeError,
        RecursionError,
    ) as exc:
        _emit_cli_error(cmd, exc, stderr_only=stderr_only)
        return 2
    except OSError as exc:
        _emit_cli_error(cmd, exc, stderr_only=stderr_only)
        return 1
    except Exception as exc:
        err_name = type(exc).__name__
        is_input_err = err_name in ("PluginLoadError", "SovereignVaultError")
        _emit_cli_error(cmd, exc, stderr_only=stderr_only)
        return 2 if is_input_err else 1


if __name__ == "__main__":
    raise SystemExit(main())
