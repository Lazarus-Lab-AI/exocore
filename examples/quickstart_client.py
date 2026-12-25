"""ExoCore Zero-Dependency Stdlib Quickstart Client.

Demonstrates every core ExoCore HTTP endpoint over pure Python stdlib:
1. `GET  /health`
2. Casual Zero-Drift Fast Path (`POST /v1/chat/completions`)
3. Domain-Routed Chat (`POST /v1/chat/completions`)
4. System-1 0-AR-Token Typed Decision (`POST /v1/exocore/decide`)
5. 704-ExoNode / 86-Cognitive-Bank Evaluation (`POST /v1/exocore/exonodes`)
6. Deterministic Tool-Trace Compaction (`POST /v1/exocore/compact`)
7. Built-In Engine Dispatch (`POST /v1/exocore/dispatch`)
8. Custom Plugin Engine Dispatch (`unit_dimensional_converter` with `--plugin-dir examples`)

Usage:
    python3 examples/quickstart_client.py --dry-run
    python3 examples/quickstart_client.py --base-url http://127.0.0.1:18080

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence


def build_quickstart_steps(model: str = "local-llm") -> list[dict[str, Any]]:
    """Return the ordered list of deterministic Quickstart API requests."""
    return [
        {
            "name": "health",
            "method": "GET",
            "path": "/health",
            "payload": None,
        },
        {
            "name": "casual_chat_zero_drift",
            "method": "POST",
            "path": "/v1/chat/completions",
            "payload": {
                "model": model,
                "messages": [{"role": "user", "content": "Hey there! Give me a quick pancake recipe."}],
            },
        },
        {
            "name": "domain_routed_chat",
            "method": "POST",
            "path": "/v1/chat/completions",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Inspect this GGUF v3 header and run Stiefel signal-manifold routing.",
                    }
                ],
            },
        },
        {
            "name": "system1_decide",
            "method": "POST",
            "path": "/v1/exocore/decide",
            "payload": {
                "text": "Approve strict invoice schema contract with conformal abstention.",
                "labels": ["APPROVE", "REVIEW", "REJECT"],
            },
        },
        {
            "name": "exonodes_704",
            "method": "POST",
            "path": "/v1/exocore/exonodes",
            "payload": {
                "text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.",
                "top_k": 4,
            },
        },
        {
            "name": "compact_traces",
            "method": "POST",
            "path": "/v1/exocore/compact",
            "payload": {
                "messages": [
                    {"role": "system", "content": "You are a deterministic assistant."},
                    {"role": "tool", "content": "A" * 600},
                    {"role": "tool", "content": "A" * 600},
                    {"role": "user", "content": "Summarize the latest result."},
                ],
                "keep_recent": 1,
                "max_tool_chars": 120,
            },
        },
        {
            "name": "dispatch_builtin",
            "method": "POST",
            "path": "/v1/exocore/dispatch",
            "payload": {
                "engine": "empirical_proof_tree",
                "action": "discover_small_n",
                "params": {"seq": [1, 1, 2, 3, 5, 8, 13, 21]},
            },
        },
        {
            "name": "dispatch_custom_plugin",
            "method": "POST",
            "path": "/v1/exocore/dispatch",
            "payload": {
                "engine": "unit_dimensional_converter",
                "action": "convert",
                "params": {"value": 100.0, "from_unit": "psi", "to_unit": "MPa"},
            },
            "optional": True,
        },
    ]


def _http_call(
    base_url: str,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None,
    *,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], Any]:
    url = f"{base_url.rstrip('/')}{path}"
    headers: dict[str, str] = {"Accept": "application/json"}
    body_bytes: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url=url, data=body_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            hdrs = {k: v for k, v in resp.headers.items()}
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = raw
            return int(resp.status), hdrs, parsed
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        hdrs = {k: v for k, v in exc.headers.items()} if exc.headers else {}
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        exc.close()
        return int(exc.code), hdrs, parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quickstart_client",
        description="ExoCore zero-dependency stdlib client demonstrating core endpoints and custom plugins.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:18080",
        help="Running ExoCore server base URL (default: http://127.0.0.1:18080).",
    )
    parser.add_argument(
        "--model",
        default="local-llm",
        help="Model name sent to /v1/chat/completions (default: local-llm).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (defaults to EXOCORE_API_KEY env var).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request HTTP timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned JSON requests without making any network calls.",
    )
    args = parser.parse_args(argv)

    steps = build_quickstart_steps(model=args.model)
    if args.dry_run:
        plan = {
            "ok": True,
            "mode": "dry_run",
            "base_url": args.base_url.rstrip("/"),
            "steps_count": len(steps),
            "steps": steps,
        }
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0

    api_key = args.api_key or os.environ.get("EXOCORE_API_KEY", "").strip() or None
    results: list[dict[str, Any]] = []
    all_ok = True

    for step in steps:
        try:
            status, hdrs, body = _http_call(
                args.base_url,
                step["method"],
                step["path"],
                step["payload"],
                api_key=api_key,
                timeout=args.timeout,
            )
            step_ok = 200 <= status < 300
            if not step_ok and not step.get("optional"):
                all_ok = False
            results.append(
                {
                    "name": step["name"],
                    "status": status,
                    "ok": step_ok,
                    "optional": bool(step.get("optional", False)),
                    "exocore_path": hdrs.get("X-ExoCore-Path"),
                    "exocore_top_engine": hdrs.get("X-ExoCore-Top-Engine"),
                    "body": body,
                }
            )
        except Exception as exc:
            if not step.get("optional"):
                all_ok = False
            results.append(
                {
                    "name": step["name"],
                    "status": 0,
                    "ok": False,
                    "optional": bool(step.get("optional", False)),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    print(
        json.dumps(
            {
                "ok": all_ok,
                "base_url": args.base_url.rstrip("/"),
                "results": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
