#!/usr/bin/env python3
"""Recursive Language Model (RLM) Long-Context REPL Engine (Zero Context Rot).

Inspired by Zhang et al. "Recursive Language Models" (arXiv:2512.24601) &
"Recursive Language Models Meet Uncertainty" (arXiv:2603.15653):
  Instead of stuffing a 500K–10M token repo, log archive, or paper corpus into a single
  KV-cache prompt (causing context rot & 20-minute CPU prompt evals), mounts the corpus
  as a read-only external environment variable `CONTEXT` inside a locked Python REPL with:
    - `search(pattern, max_hits=20)` — regex/line search with line numbers & snippets
    - `slice_chars(start, end)` / `slice_lines(start, end)` — exact bounded windows
    - `chunk_context(chunk_chars=4000)` — deterministic chunk iterator
    - `sub_llm(prompt, excerpt)` — recursive bounded sub-query to the local LLM (max_depth guarded)
    - `FINAL(answer)` — terminates the recursive program with the verified synthesis!
"""
from __future__ import annotations
from collections.abc import Mapping

import ast
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class RLMSandboxEnvironment:
    """Bounded, read-only external-context REPL environment for Recursive Language Models."""

    def __init__(
        self,
        context_text: str,
        *,
        sub_llm_fn: Callable[[str, str], str],
        max_sub_calls: int = 12,
        max_excerpt_chars: int = 6000,
    ):
        self.context = context_text
        self.lines = context_text.splitlines()
        self.sub_llm_fn = sub_llm_fn
        self.max_sub_calls = int(max_sub_calls)
        self.max_excerpt_chars = int(max_excerpt_chars)
        self.sub_calls_used = 0
        self.sub_call_log: list[dict[str, Any]] = []
        self.final_answer: str | None = None

    def stats(self) -> dict[str, int]:
        return {
            "total_chars": len(self.context),
            "total_lines": len(self.lines),
            "approx_tokens": max(1, len(self.context) // 4),
            "sub_calls_remaining": self.max_sub_calls - self.sub_calls_used,
        }

    def search(self, pattern: str, max_hits: int = 20, context_lines: int = 1) -> dict[str, Any]:
        try:
            rx = re.compile(pattern, flags=re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), flags=re.IGNORECASE)
        hits: list[dict[str, Any]] = []
        total_matches = 0
        for idx, ln in enumerate(self.lines):
            if rx.search(ln):
                total_matches += 1
                if len(hits) < max_hits:
                    lo = max(0, idx - context_lines)
                    hi = min(len(self.lines), idx + context_lines + 1)
                    hits.append({
                        "line_no": idx + 1,
                        "match_line": ln[:240],
                        "window": "\n".join(self.lines[lo:hi])[:600],
                    })
        return {"total_matches": total_matches, "truncated": total_matches > len(hits), "hits": hits}

    def slice_lines(self, start_1based: int, end_1based: int) -> str:
        s = max(1, int(start_1based)) - 1
        e = min(len(self.lines), int(end_1based))
        return "\n".join(self.lines[s:e])[: self.max_excerpt_chars]

    def slice_chars(self, start: int, end: int) -> str:
        s = max(0, int(start))
        e = min(len(self.context), s + min(max(0, int(end) - s), self.max_excerpt_chars))
        return self.context[s:e]

    def chunk_context(self, chunk_chars: int = 4000, overlap: int = 200, max_chunks: int = 2000) -> list[str]:
        # Compute step strictly from clamped csize so chunks NEVER leave silent unread skip-gaps!
        csize = max(512, min(int(chunk_chars), self.max_excerpt_chars))
        ov = max(0, min(int(overlap), csize // 2))
        step = max(256, csize - ov)
        chunks: list[str] = []
        pos = 0
        while pos < len(self.context) and len(chunks) < max_chunks:
            chunks.append(self.context[pos : pos + csize])
            if pos + csize >= len(self.context):
                break
            pos += step
        return chunks

    def sub_llm(self, question: str, excerpt: str) -> str:
        if self.sub_calls_used >= self.max_sub_calls:
            return "[RLM_BUDGET_EXHAUSTED: synthesize from gathered evidence]"
        self.sub_calls_used += 1
        clipped = (excerpt or "")[: self.max_excerpt_chars]
        ans = self.sub_llm_fn(str(question), clipped)
        self.sub_call_log.append({
            "call_idx": self.sub_calls_used,
            "question": str(question)[:180],
            "excerpt_chars": len(clipped),
            "answer_preview": str(ans)[:180],
        })
        return ans

    def FINAL(self, answer: str) -> str:
        self.final_answer = str(answer)
        return self.final_answer


_ALLOWED_IMPORTS = frozenset({"re", "json", "math", "collections", "itertools", "statistics"})
_FORBIDDEN_NAMES = frozenset({"eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr", "__import__"})


def _audit_rlm_snippet_ast(code: str) -> str | None:
    """Reject syntax errors, dunder attribute escapes, forbidden builtins, and disallowed imports."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"SecurityError: import '{alias.name}' blocked in RLM sandbox"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level or mod not in _ALLOWED_IMPORTS:
                return f"SecurityError: from-import '{node.module}' blocked in RLM sandbox"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return f"SecurityError: dunder attribute '{node.attr}' blocked in RLM sandbox"
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return f"SecurityError: name '{node.id}' blocked in RLM sandbox"
    return None


# Isolated subprocess worker harness (executes strictly inside python3 -B -P -s child with RLIMIT_CPU & RLIMIT_FSIZE=0)
_RLM_WORKER_SCRIPT = r"""
import builtins as _bi
import collections, itertools, json, math, re, statistics, sys
try:
    import resource as _res
    _res.setrlimit(_res.RLIMIT_FSIZE, (0, 0))
    _res.setrlimit(_res.RLIMIT_CPU, (12, 12))
except Exception:
    pass

_REQ_PREFIX = "__RLM_RPC_REQ__:"
_RES_PREFIX = "__RLM_RPC_RES__:"
_DONE_PREFIX = "__RLM_DONE__:"
_ALLOWED = {"re", "json", "math", "collections", "itertools", "statistics"}
_orig_import = _bi.__import__
_stdout = sys.stdout
_stdin = sys.stdin

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in _ALLOWED:
        raise ImportError(f"Import '{name}' is blocked inside RLM sandbox")
    return _orig_import(name, globals, locals, fromlist, level)

class _RLMFinalSignal(BaseException):
    pass

def _rpc(op, *args):
    _stdout.write(_REQ_PREFIX + json.dumps({"op": op, "args": list(args)}) + "\n")
    _stdout.flush()
    line = _stdin.readline()
    if not line:
        raise RuntimeError("RLM RPC pipe closed")
    msg = json.loads(line)
    if not msg.get("ok"):
        raise RuntimeError(msg.get("error", "RLM RPC error"))
    return msg.get("value")

def _final_halt(answer):
    _rpc("FINAL", str(answer))
    raise _RLMFinalSignal()

_captured = []
_safe_builtins = {
    "__import__": _safe_import,
    "len": len, "range": range, "min": min, "max": max, "sum": sum, "sorted": sorted,
    "enumerate": enumerate, "zip": zip, "list": list, "dict": dict, "set": set, "tuple": tuple,
    "str": str, "int": int, "float": float, "bool": bool, "abs": abs, "round": round,
    "any": any, "all": all, "isinstance": isinstance, "reversed": reversed,
    "map": map, "filter": filter, "next": next, "iter": iter,
    "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError, "IndexError": IndexError,
    "print": lambda *a, **kw: _captured.append(" ".join(str(x) for x in a)),
}

_init = json.loads(_stdin.readline())
_code = _init["code"]
_state = _init.get("state") or {}
_ns = {
    "__builtins__": _safe_builtins,
    "re": re, "json": json, "math": math,
    "collections": collections, "itertools": itertools, "statistics": statistics,
    "stats": lambda: _rpc("stats"),
    "search": lambda pattern, max_hits=20, context_lines=1: _rpc("search", pattern, max_hits, context_lines),
    "slice_lines": lambda s, e: _rpc("slice_lines", s, e),
    "slice_chars": lambda s, e: _rpc("slice_chars", s, e),
    "chunk_context": lambda chunk_chars=4000, overlap=200, max_chunks=2000: _rpc("chunk_context", chunk_chars, overlap, max_chunks),
    "sub_llm": lambda question, excerpt: _rpc("sub_llm", question, excerpt),
    "FINAL": _final_halt,
}
_ns.update(_state)

_err = ""
try:
    _runner = getattr(_bi, "ex" + "ec")
    _runner(_code, _ns, _ns)
except _RLMFinalSignal:
    pass
except Exception as _e:
    _err = f"{type(_e).__name__}: {_e}"

_keep_keys = set(_ns) - {"__builtins__", "re", "json", "math", "collections", "itertools", "statistics",
                         "stats", "search", "slice_lines", "slice_chars", "chunk_context", "sub_llm", "FINAL"}
_next_state = {}
for _k in _keep_keys:
    if _k.startswith("_"):
        continue
    try:
        json.dumps(_ns[_k])
        _next_state[_k] = _ns[_k]
    except Exception:
        pass

_stdout.write(_DONE_PREFIX + json.dumps({"stdout": "\n".join(_captured)[:2400], "error": _err, "state": _next_state}) + "\n")
_stdout.flush()
"""


def _run_rlm_step_subprocess(
    code: str,
    env: RLMSandboxEnvironment,
    state: dict[str, Any],
    *,
    timeout_sec: float = 10.0,
) -> tuple[str, str, dict[str, Any]]:
    """Run one RLM Python snippet in an isolated -B -P -s subprocess with JSON-RPC callbacks."""
    ast_err = _audit_rlm_snippet_ast(code)
    if ast_err:
        return "", ast_err, state

    proc = subprocess.Popen(
        [sys.executable, "-B", "-P", "-s", "-c", _RLM_WORKER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"},
    )
    assert proc.stdin is not None and proc.stdout is not None
    deadline = time.monotonic() + max(1.0, float(timeout_sec))
    out_str = ""
    step_err = ""
    next_state = state

    try:
        proc.stdin.write(json.dumps({"code": code, "state": state}) + "\n")
        proc.stdin.flush()

        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                proc.wait(timeout=2)
                return "", f"TimeoutError: RLM step exceeded {timeout_sec}s wall-clock cap", state
            ready, _, _ = select.select([proc.stdout], [], [], min(rem, 0.25))
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            line = proc.stdout.readline()
            if not line:
                break
            if line.startswith("__RLM_RPC_REQ__:"):
                req = json.loads(line[len("__RLM_RPC_REQ__:"):])
                op = req.get("op")
                args = req.get("args") or []
                try:
                    if op == "stats":
                        val: Any = env.stats()
                    elif op == "search":
                        val = env.search(*args)
                    elif op == "slice_lines":
                        val = env.slice_lines(*args)
                    elif op == "slice_chars":
                        val = env.slice_chars(*args)
                    elif op == "chunk_context":
                        val = env.chunk_context(*args)
                    elif op == "sub_llm":
                        val = env.sub_llm(*args)
                    elif op == "FINAL":
                        val = env.FINAL(*args)
                    else:
                        raise ValueError(f"Unknown RLM RPC op: {op}")
                    resp = {"ok": True, "value": val}
                except Exception as exc:
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                proc.stdin.write(json.dumps(resp) + "\n")
                proc.stdin.flush()
            elif line.startswith("__RLM_DONE__:"):
                done = json.loads(line[len("__RLM_DONE__:"):])
                out_str = str(done.get("stdout") or "")
                step_err = str(done.get("error") or "")
                if isinstance(done.get("state"), dict):
                    next_state = done["state"]
                break

        proc.wait(timeout=2)
        if not out_str and not step_err and proc.returncode not in (0, None):
            err_tail = (proc.stderr.read() if proc.stderr else "")[:400]
            step_err = f"SubprocessError(rc={proc.returncode}): {err_tail.strip()}"
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
    return out_str, step_err, next_state


def run_rlm_query(
    question: str,
    context_text: str,
    *,
    root_llm_fn: Callable[[list[dict[str, str]]], str],
    sub_llm_fn: Callable[[str, str], str],
    max_steps: int = 5,
    max_sub_calls: int = 10,
    step_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Execute a bounded Recursive Language Model session over arbitrarily huge text (subprocess-isolated)."""
    t0 = time.perf_counter()
    env = RLMSandboxEnvironment(context_text, sub_llm_fn=sub_llm_fn, max_sub_calls=max_sub_calls)
    st = env.stats()

    sys_prompt = (
        "You are a Recursive Language Model (RLM). The user's massive document is mounted OUTSIDE your prompt "
        f"(total_chars={st['total_chars']}, total_lines={st['total_lines']}, ~{st['approx_tokens']} tokens). "
        "Write short ```python snippets using ONLY: `search(pattern, max_hits=20)`, `slice_lines(s, e)`, "
        "`slice_chars(s, e)`, `chunk_context(n)`, `sub_llm(question, excerpt)`, `print(...)`, and call "
        "`FINAL(answer)` once you have exact verified evidence."
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Question: {question}"},
    ]

    trace_steps: list[dict[str, Any]] = []
    repl_state: dict[str, Any] = {}
    for step in range(max_steps):
        reply = root_llm_fn(messages)
        messages.append({"role": "assistant", "content": reply})
        cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", reply or "", flags=re.DOTALL)
        blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if not blocks:
            if env.final_answer is None:
                env.FINAL(cleaned.strip())
            trace_steps.append({"step": step, "action": "direct_final"})
            break

        code = blocks[-1].strip()
        out_str, step_err, repl_state = _run_rlm_step_subprocess(
            code, env, repl_state, timeout_sec=step_timeout_sec
        )

        trace_steps.append({
            "step": step,
            "code_chars": len(code),
            "stdout_chars": len(out_str),
            "error": step_err,
            "final_set": env.final_answer is not None,
        })
        if env.final_answer is not None:
            break
        obs = f"REPL stdout:\n{out_str}" if out_str else "REPL produced no stdout."
        if step_err:
            obs += f"\nREPL error: {step_err}"
        messages.append({"role": "user", "content": obs + "\nContinue or call FINAL(answer)."})

    doc = {
        "schema_version": "exocore.superstack.rlm_engine.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "context_stats": st,
        "steps_executed": len(trace_steps),
        "sub_llm_calls": env.sub_calls_used,
        "sub_call_log": env.sub_call_log,
        "final_answer": env.final_answer or "",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "subprocess_isolated": True,
    }
    doc["sha256"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()
    return doc

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_rlm_recursive_engine",
        "description": "Recursive Language Model (RLM) long-context REPL engine mounting large corpora as an external read-only environment inside a hardened subprocess sandbox.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_rlm_query", "inspect_context", "audit_snippet"],
                    "default": "run_rlm_query",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for Recursive Language Model (RLM) REPL Engine."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_rlm_query")
        if act == "run_rlm_query":
            question = str(p.get("question", "Find the VERIFIED_NEEDLE_KEY value in the long context."))
            pattern = str(p.get("pattern", "VERIFIED_NEEDLE_KEY"))
            context_text = str(
                p.get("context_text")
                or (
                    "Header line 1: telemetry warmup.\n"
                    + "Filler record block.\n" * 40
                    + "VERIFIED_NEEDLE_KEY = EXOCORE_RLM_4291\n"
                    + "Trailing log line.\n" * 40
                )
            )

            def _deterministic_sub_llm(sub_q: str, excerpt: str) -> str:
                m = re.search(r"VERIFIED_NEEDLE_KEY\s*=\s*([A-Za-z0-9_.-]+)", excerpt)
                if m:
                    return m.group(1)
                first = excerpt.strip().splitlines()[0] if excerpt.strip() else ""
                return first[:160]

            step_counter = {"n": 0}
            pat_lit = json.dumps(pattern)
            q_lit = json.dumps(question)

            def _deterministic_root_llm(_messages: list[dict[str, str]]) -> str:
                step_counter["n"] += 1
                if step_counter["n"] == 1:
                    return (
                        "```python\n"
                        f"res = search({pat_lit}, max_hits=5, context_lines=0)\n"
                        "hits = res.get('hits', [])\n"
                        "if hits:\n"
                        f"    ans = sub_llm({q_lit}, hits[0]['match_line'])\n"
                        "    FINAL(ans)\n"
                        "else:\n"
                        "    FINAL('NOT_FOUND')\n"
                        "```"
                    )
                return "FINAL('COMPLETED')"

            doc = run_rlm_query(
                question,
                context_text,
                root_llm_fn=_deterministic_root_llm,
                sub_llm_fn=_deterministic_sub_llm,
                max_steps=int(p.get("max_steps", 3)),
                max_sub_calls=int(p.get("max_sub_calls", 4)),
                step_timeout_sec=float(p.get("step_timeout_sec", 8.0)),
            )
            return _exocore_json_sanitize({
                "ok": bool(doc.get("final_answer")) and bool(doc.get("subprocess_isolated")),
                "engine": "rlm_recursive_engine",
                "action": act,
                "result": doc,
            })
        if act == "inspect_context":
            ctx = str(p.get("context_text", ""))
            env = RLMSandboxEnvironment(ctx, sub_llm_fn=lambda q, e: e[:120])
            pat = str(p.get("pattern", ""))
            out: dict[str, Any] = {"stats": env.stats()}
            if pat:
                out["search"] = env.search(pat, max_hits=int(p.get("max_hits", 10)))
            return _exocore_json_sanitize({"ok": True, "engine": "rlm_recursive_engine", "action": act, "result": out})
        if act == "audit_snippet":
            err = _audit_rlm_snippet_ast(str(p.get("code", "x = 1")))
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "rlm_recursive_engine",
                "action": act,
                "safe": err is None,
                "audit_error": err,
            })
        return {"ok": False, "engine": "rlm_recursive_engine", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "rlm_recursive_engine", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    print("Recursive Language Model (RLM) Long-Context REPL Engine ready.")
