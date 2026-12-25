"""Exercise nonempty engine arguments through the four public dispatch paths."""

from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import subprocess
import sys

import pytest

from exocore import ExoCoreServer


pytestmark = pytest.mark.parametrize("transport", ["cli", "stdio", "http", "http-mcp"])


def _cli(*args, stdin=""):
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "exocore.cli", *args],
        cwd=Path(__file__).resolve().parents[1],
        input=stdin, text=True, capture_output=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stdout or proc.stderr
    return proc.stdout


def _post(server, path, body, token, expected=200):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with closing(HTTPConnection("127.0.0.1", server.bound_port, timeout=10)) as conn:
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        raw = response.read()
        assert response.status == expected, raw
        return json.loads(raw) if raw else None


def _dispatch(transport, engine, action, params):
    if transport == "cli":
        return json.loads(_cli("dispatch", "--engine", engine, "--action", action,
                               "--params", json.dumps(params)))

    payload = {"engine": engine, "action": action, "params": params}
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "1"}}}
    ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "exocore_dispatch", "arguments": payload}}
    if transport == "stdio":
        wire = "".join(json.dumps(message) + "\n" for message in (init, ready, call))
        hello, reply = map(json.loads, _cli("mcp", stdin=wire).splitlines())
    else:
        token = secrets.token_hex(16)
        with ExoCoreServer(host="127.0.0.1", port=0, api_key=token) as server:
            if transport == "http":
                path = "/v1/exocore/dispatch"
                _post(server, path, payload, None, 401)
                return _post(server, path, payload, token)
            _post(server, "/mcp", call, None, 401)
            hello = _post(server, "/mcp", init, token)
            _post(server, "/mcp", ready, token, 202)
            reply = _post(server, "/mcp", call, token)

    assert hello["id"] == 1 and "result" in hello
    assert reply["id"] == 2 and "result" in reply, reply
    assert reply["result"]["isError"] is False, reply
    return json.loads(reply["result"]["content"][0]["text"])


def test_extract_invariants_dispatch(transport):
    spec = {
        "spec_id": "rank_demo",
        "entry_point": "order",
        "spec_text": "Sort a list of integers in ascending order.",
        "input_schema": {"args": [{"name": "values", "type": "list[int]", "max_len": 5}]},
    }
    doc = _dispatch(transport, "spec_driven_pbt_and_semiformal_verifier",
                    "extract_invariants", {"spec": spec, "num_random_cases": 5})
    assert doc["ok"] is True, doc
    assert doc["result"]["spec_id"] == spec["spec_id"]
    assert any(i["family"] == "sorting_or_ordering" for i in doc["result"]["invariants"])


@pytest.mark.parametrize("engine, action", [
    pytest.param("craft_anything_diff_forge_and_cadcraft_architecture_oracle",
                 "behavioral_spec_differential_verifier", id="craft"),
    pytest.param("rea_behavior", "verify", id="rea"),
])
@pytest.mark.parametrize("n, expected", [(1, True), (2, False)], ids=["match", "wrong-input"])
def test_behavioral_dispatch(transport, engine, action, n, expected):
    params = {
        "reference_traces": [{"id": "a", "input": {"n": 1}, "output": 2}],
        "candidate_traces": [{"id": "a", "input": {"n": n}, "output": 2}],
    }
    doc = _dispatch(transport, engine, action, params)
    assert doc["ok"] is True, doc
    assert doc["result"]["behavioral_pass"] is expected


def test_plugin_engine_dispatch_all_transports(transport):
    from exocore.engines import clear_plugin_engines

    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    payload = {
        "engine": "unit_dimensional_converter",
        "action": "convert",
        "params": {"value": 100.0, "from_unit": "psi", "to_unit": "MPa"},
    }
    try:
        if transport == "cli":
            doc = json.loads(
                _cli(
                    "dispatch",
                    "--plugin-dir",
                    str(examples_dir),
                    "--engine",
                    payload["engine"],
                    "--action",
                    payload["action"],
                    "--params",
                    json.dumps(payload["params"]),
                )
            )
        else:
            init = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            }
            ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            call = {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "exocore_dispatch", "arguments": payload},
            }
            if transport == "stdio":
                wire = "".join(json.dumps(m) + "\n" for m in (init, ready, call))
                hello, reply = map(
                    json.loads,
                    _cli("mcp", "--plugin-dir", str(examples_dir), stdin=wire).splitlines(),
                )
                assert hello["id"] == 1 and "result" in hello
                assert reply["id"] == 2 and reply["result"]["isError"] is False
                doc = json.loads(reply["result"]["content"][0]["text"])
            else:
                token = secrets.token_hex(16)
                with ExoCoreServer(
                    host="127.0.0.1",
                    port=0,
                    api_key=token,
                    plugin_dirs=[examples_dir],
                ) as server:
                    if transport == "http":
                        doc = _post(server, "/v1/exocore/dispatch", payload, token)
                    else:
                        hello = _post(server, "/mcp", init, token)
                        _post(server, "/mcp", ready, token, 202)
                        reply = _post(server, "/mcp", call, token)
                        assert hello["id"] == 1 and "result" in hello
                        assert reply["id"] == 2 and reply["result"]["isError"] is False
                        doc = json.loads(reply["result"]["content"][0]["text"])
        assert doc["ok"] is True, doc
        assert abs(doc["converted_value"] - 0.6894757293) < 1e-6
    finally:
        clear_plugin_engines()
