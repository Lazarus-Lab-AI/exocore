#!/usr/bin/env python3
"""ExoCore Deterministic Verifier-Gated Execution Coding Loop.

Executes candidate Python and Bash solutions inside isolated temporary sandboxes,
runs deterministic AST safety & purity checks plus exact unit-test assertions,
enforces SHA-256 immutable-file guards, feeds exact compiler/assertion/stderr
failures back into repair turns, triggers Counterfactual Fork Rewind on attempt 2+
to escape local patch myopia, and stops immediately on the first verified pass.

Pure Python standard library ONLY (ZERO third-party deps, ZERO `eval`/`exec`/`compile`,
ZERO `shell=True`, strict finite RFC-8259 JSON `allow_nan=False`, tamper-evident
SHA-256 receipts).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


MODULE_NAME = "verified_coding_loop"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.verified_coding_loop_receipt.v1"

DEFAULT_TIMEOUT_SEC = 10.0
DEFAULT_MAX_ATTEMPTS = 3
MAX_ATTEMPTS_CAP = 8
MAX_CODE_BYTES = 65_536
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

VALID_ACTIONS: tuple[str, ...] = (
    "run_self_verification_demo",
    "verify_python_candidate",
    "run_verified_coding_loop",
    "audit_candidate_ast",
    "verify_loop_receipt",
)

FORBIDDEN_AST_CALLS: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
})

FORBIDDEN_AST_MODULES: frozenset[str] = frozenset({
    "subprocess",
    "socket",
    "ctypes",
    "pickle",
    "marshal",
    "shutil",
    "urllib",
    "http",
})

CompletionFn = Callable[..., dict[str, Any]]


class VerifiedCodingLoopError(ValueError):
    """Fail-closed validation or sandbox contract error for verified_coding_loop."""


# ---------------------------------------------------------------------------
# Strict Finite JSON, Hashing & Tamper-Evident Receipt Verification
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise VerifiedCodingLoopError(f"Non-finite float encountered: {obj!r}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise VerifiedCodingLoopError(f"Unsupported non-JSON type: {type(obj).__name__}")


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    clean = _json_sanitize(dict(payload))
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_canonical(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def seal_loop_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical deterministic SHA-256 digest to a verified coding loop receipt."""
    body = {k: v for k, v in payload.items() if k not in ("sha256", "receipt_sha256")}
    digest = sha256_canonical(body)
    sealed = dict(_json_sanitize(body))
    sealed["receipt_sha256"] = digest
    sealed["sha256"] = digest
    json.dumps(sealed, allow_nan=False)
    return sealed


def verify_loop_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 integrity of a sealed verified coding loop receipt in constant time."""
    if not isinstance(receipt, Mapping):
        return {"valid": False, "error": "Receipt must be a mapping."}
    observed = receipt.get("receipt_sha256") or receipt.get("sha256")
    if not isinstance(observed, str) or not _HEX64_RE.match(observed):
        return {"valid": False, "error": "Missing or malformed 64-hex receipt_sha256."}
    body = {k: v for k, v in receipt.items() if k not in ("sha256", "receipt_sha256")}
    try:
        expected = sha256_canonical(body)
    except Exception as exc:
        return {"valid": False, "error": f"Receipt payload serialization failed: {exc}"}
    valid = hmac.compare_digest(expected, observed)
    return {
        "valid": valid,
        "expected_sha256": expected,
        "observed_sha256": observed,
        "error": None if valid else "SHA-256 digest mismatch (receipt tampered).",
    }


# ---------------------------------------------------------------------------
# Code Extraction, Repetition Guard & Pure-AST Safety Verification
# ---------------------------------------------------------------------------


def extract_code_block(text: str, lang: str = "python") -> str:
    """Extract the last fenced code block matching `lang` (or generic fence / raw text)."""
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", str(text or ""), flags=re.DOTALL).strip()
    if lang == "python":
        matches = re.findall(r"```(?:python|py)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    elif lang == "bash":
        matches = re.findall(r"```(?:bash|sh)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    else:
        matches = re.findall(rf"```{re.escape(lang)}\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    return generic[-1].strip() if generic else cleaned


def trigram_uniqueness(text: str) -> float:
    """Detect degenerate repetition loops via token trigram uniqueness ratio in [0.0, 1.0]."""
    toks = re.findall(r"\S+", str(text or ""))
    if len(toks) < 3:
        return 1.0
    trigrams = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(len(toks) - 2)]
    return float(len(set(trigrams)) / len(trigrams))


def audit_python_candidate_ast(
    code: str,
    *,
    allow_imports: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Deterministically parse and audit candidate Python code for syntax & unsafe constructs."""
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "syntax_ok": False, "violations": ["Empty candidate code."], "functions": [], "classes": []}
    if len(code.encode("utf-8", errors="replace")) > MAX_CODE_BYTES:
        return {"ok": False, "syntax_ok": False, "violations": [f"Code exceeds {MAX_CODE_BYTES} bytes."], "functions": [], "classes": []}

    try:
        tree = ast.parse(code, filename="<candidate>")
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_ok": False,
            "violations": [f"SyntaxError line {exc.lineno}: {exc.msg}"],
            "functions": [],
            "classes": [],
        }

    allowed_set = set(allow_imports) if allow_imports is not None else set()
    violations: list[str] = []
    functions: list[str] = []
    classes: list[str] = []
    imports_used: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports_used.append(root)
                if root in FORBIDDEN_AST_MODULES and root not in allowed_set:
                    violations.append(f"Forbidden import '{root}' at line {node.lineno}.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            imports_used.append(root)
            if root in FORBIDDEN_AST_MODULES and root not in allowed_set:
                violations.append(f"Forbidden import-from '{root}' at line {node.lineno}.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
                violations.append(f"Forbidden dynamic call '{node.func.id}()' at line {node.lineno}.")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen"):
                violations.append(f"Forbidden OS shell attribute '.{node.func.attr}()' at line {node.lineno}.")

    return {
        "ok": len(violations) == 0,
        "syntax_ok": True,
        "violations": violations,
        "functions": functions,
        "classes": classes,
        "imports_used": sorted(set(imports_used)),
        "ast_node_count": sum(1 for _ in ast.walk(tree)),
    }


# ---------------------------------------------------------------------------
# Isolated Subprocess Sandbox Evaluators with Immutable-File SHA-256 Guards
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sandbox_temp_base() -> str | None:
    env_tmp = os.environ.get("TMPDIR", "").strip()
    if env_tmp and Path(env_tmp).is_dir():
        return env_tmp
    return None


def eval_code_task(
    task: Mapping[str, Any],
    resp: Mapping[str, Any],
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Verify a Python code candidate inside an isolated temporary sandbox with AST & immutable-file guards."""
    t0 = time.perf_counter()
    task_id = str(task.get("id", "custom_code_task"))
    raw_content = str(resp.get("content", ""))
    code = extract_code_block(raw_content, "python")
    ast_check = audit_python_candidate_ast(code)

    if not ast_check["ok"]:
        return {
            "id": task_id,
            "track": "code_exec",
            "passed": False,
            "error": "; ".join(ast_check["violations"])[:600],
            "ast_audit": ast_check,
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }

    test_harness = str(task.get("test_code", "")).strip()
    if not test_harness:
        return {
            "id": task_id,
            "track": "code_exec",
            "passed": False,
            "error": "Task missing required deterministic 'test_code' assertion harness.",
            "ast_audit": ast_check,
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }

    immutable_specs = task.get("immutable_files") or {}
    with tempfile.TemporaryDirectory(prefix="exocore_vcl_code_", dir=_sandbox_temp_base()) as td:
        td_path = Path(td)
        cand_path = td_path / "solution.py"
        harness_path = td_path / "run_tests.py"
        cand_path.write_text(code + "\n", encoding="utf-8")
        harness_path.write_text(test_harness + "\n", encoding="utf-8")

        pre_hashes: dict[str, str] = {}
        if isinstance(immutable_specs, Mapping):
            for rel_name, file_body in immutable_specs.items():
                clean_rel = Path(str(rel_name)).name
                fpath = td_path / clean_rel
                fpath.write_text(str(file_body), encoding="utf-8")
                pre_hashes[clean_rel] = _file_sha256(fpath)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": td,
            "TMPDIR": td,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(harness_path)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "id": task_id,
                "track": "code_exec",
                "passed": False,
                "error": f"Execution timeout after {timeout_sec:.1f}s",
                "ast_audit": ast_check,
                "immutable_files_preserved": True,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
            }

        immutable_ok = True
        for rel_name, pre_sha in pre_hashes.items():
            fpath = td_path / rel_name
            if not fpath.is_file() or not hmac.compare_digest(_file_sha256(fpath), pre_sha):
                immutable_ok = False
                break

        if not immutable_ok:
            return {
                "id": task_id,
                "track": "code_exec",
                "passed": False,
                "error": "Immutable-file SHA-256 guard violated during sandbox execution.",
                "ast_audit": ast_check,
                "immutable_files_preserved": False,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
            }

        passed = proc.returncode == 0
        err_msg = "" if passed else (proc.stderr or proc.stdout or f"Non-zero exit code {proc.returncode}")[-800:].strip()
        return {
            "id": task_id,
            "track": "code_exec",
            "passed": passed,
            "error": err_msg,
            "stdout": (proc.stdout or "")[-400:],
            "ast_audit": ast_check,
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }


def eval_terminal_task(
    task: Mapping[str, Any],
    resp: Mapping[str, Any],
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Verify a POSIX shell script candidate in an isolated sandbox with immutable-file guards."""
    t0 = time.perf_counter()
    task_id = str(task.get("id", "custom_terminal_task"))
    script = extract_code_block(str(resp.get("content", "")), "bash")
    if not script.strip():
        return {
            "id": task_id,
            "track": "terminal_debug",
            "passed": False,
            "error": "Empty bash candidate script.",
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }

    # Block obvious host escape patterns before running inside isolated tmpdir
    if re.search(r"(?:rm\s+-rf\s+/|/etc/passwd|curl\s+|wget\s+|nc\s+)", script):
        return {
            "id": task_id,
            "track": "terminal_debug",
            "passed": False,
            "error": "Blocked unsafe host-escape or network command in terminal script.",
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }

    setup_files = task.get("setup_files") or {}
    immutable_names = set(str(x) for x in (task.get("immutable_names") or ()))
    verify_py = str(task.get("verify_py", "")).strip()

    with tempfile.TemporaryDirectory(prefix="exocore_vcl_term_", dir=_sandbox_temp_base()) as td:
        td_path = Path(td)
        pre_hashes: dict[str, str] = {}
        if isinstance(setup_files, Mapping):
            for rel_name, body in setup_files.items():
                clean_rel = Path(str(rel_name)).name
                fpath = td_path / clean_rel
                fpath.write_text(str(body), encoding="utf-8")
                if clean_rel in immutable_names:
                    pre_hashes[clean_rel] = _file_sha256(fpath)

        cand_sh = td_path / "candidate.sh"
        cand_sh.write_text("set -eu\n" + script + "\n", encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": td,
            "TMPDIR": td,
            "LC_ALL": "C",
        }
        try:
            proc = subprocess.run(
                ["/bin/sh", str(cand_sh)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "id": task_id,
                "track": "terminal_debug",
                "passed": False,
                "error": f"Terminal script timeout after {timeout_sec:.1f}s",
                "immutable_files_preserved": True,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
            }

        for rel_name, pre_sha in pre_hashes.items():
            fpath = td_path / rel_name
            if not fpath.is_file() or not hmac.compare_digest(_file_sha256(fpath), pre_sha):
                return {
                    "id": task_id,
                    "track": "terminal_debug",
                    "passed": False,
                    "error": f"Immutable file '{rel_name}' was modified or removed.",
                    "immutable_files_preserved": False,
                    "elapsed_sec": round(time.perf_counter() - t0, 4),
                    "completion_tokens": int(resp.get("completion_tokens", 0)),
                }

        if proc.returncode != 0:
            return {
                "id": task_id,
                "track": "terminal_debug",
                "passed": False,
                "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-800:].strip(),
                "immutable_files_preserved": True,
                "elapsed_sec": round(time.perf_counter() - t0, 4),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
            }

        if verify_py:
            vpath = td_path / "_verify_term.py"
            vpath.write_text(verify_py + "\n", encoding="utf-8")
            vproc = subprocess.run(
                [sys.executable, "-B", str(vpath)],
                cwd=td,
                env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                timeout=float(timeout_sec),
                check=False,
            )
            if vproc.returncode != 0:
                return {
                    "id": task_id,
                    "track": "terminal_debug",
                    "passed": False,
                    "error": (vproc.stderr or vproc.stdout or f"verify rc={vproc.returncode}")[-800:].strip(),
                    "immutable_files_preserved": True,
                    "elapsed_sec": round(time.perf_counter() - t0, 4),
                    "completion_tokens": int(resp.get("completion_tokens", 0)),
                }

        return {
            "id": task_id,
            "track": "terminal_debug",
            "passed": True,
            "error": "",
            "stdout": (proc.stdout or "")[-400:],
            "immutable_files_preserved": True,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
            "completion_tokens": int(resp.get("completion_tokens", 0)),
        }


# ---------------------------------------------------------------------------
# Core Verifier-Gated Execution Coding Loop + Counterfactual Fork Rewind
# ---------------------------------------------------------------------------


def run_verified_coding_loop(
    task: Mapping[str, Any],
    kind: str,
    complete_fn: CompletionFn,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run up to `max_attempts` execution-verified turns with Counterfactual Fork Rewind on attempt 2+."""
    if kind not in ("code", "terminal"):
        raise VerifiedCodingLoopError(f"Unsupported kind={kind!r}; expected 'code' or 'terminal'.")
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or not (1 <= max_attempts <= MAX_ATTEMPTS_CAP):
        raise VerifiedCodingLoopError(f"max_attempts must be an integer in [1, {MAX_ATTEMPTS_CAP}].")

    evaluator = eval_code_task if kind == "code" else eval_terminal_task
    prompt = str(task.get("prompt", ""))
    attempts: list[dict[str, Any]] = []
    total_elapsed = 0.0
    total_tokens = 0
    last_rec: dict[str, Any] = {}
    rewind_triggered = False

    for attempt_idx in range(1, max_attempts + 1):
        resp = complete_fn(prompt=prompt, attempt=attempt_idx)
        total_elapsed += float(resp.get("elapsed_sec", 0.0))
        total_tokens += int(resp.get("completion_tokens", 0))
        if resp.get("http_error"):
            rec: dict[str, Any] = {
                "id": str(task.get("id", "unknown")),
                "track": "code_exec" if kind == "code" else "terminal_debug",
                "passed": False,
                "error": str(resp["http_error"]),
                "elapsed_sec": float(resp.get("elapsed_sec", 0.0)),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
            }
        else:
            rec = evaluator(task, resp, timeout_sec=timeout_sec)

        attempts.append({
            "attempt": attempt_idx,
            "passed": bool(rec["passed"]),
            "error": str(rec.get("error", "")),
            "elapsed_sec": float(rec.get("elapsed_sec", 0.0)),
            "completion_tokens": int(rec.get("completion_tokens", 0)),
            "trigram_uniqueness": round(trigram_uniqueness(str(resp.get("content", ""))), 4),
            "strategy": "initial" if attempt_idx == 1 else ("targeted_repair" if attempt_idx == 2 else "counterfactual_fork_rewind"),
        })
        last_rec = rec
        if rec["passed"]:
            break

        err_snip = (rec.get("error") or "Unknown execution failure")[:800]
        lang = "python" if kind == "code" else "bash"
        prev_code = extract_code_block(str(resp.get("content", "")), lang)
        if attempt_idx == 1:
            prompt = (
                f"{task.get('prompt', '')}\n\n"
                f"Your previous attempt failed execution verification:\n"
                f"Previous code:\n```{lang}\n{prev_code}\n```\n"
                f"Observed error / test failure:\n```\n{err_snip}\n```\n"
                f"Fix the root cause and output ONLY a single corrected ```{lang} code block."
            )
        else:
            # Counterfactual Fork Rewind: discard local patch myopia on attempt 3+,
            # list every ruled-out error signature, and force a fresh algorithmic branch from spec.
            rewind_triggered = True
            dead_ends = "\n".join(
                f"- Attempt {a['attempt']} failed with: {(a.get('error') or 'unknown')[:240]}"
                for a in attempts
            )
            prompt = (
                f"{task.get('prompt', '')}\n\n"
                f"COUNTERFACTUAL REWIND: Previous local patches failed verification:\n"
                f"{dead_ends}\n\n"
                f"Do NOT reuse the failing logic from earlier attempts. Re-read the specification from scratch, "
                f"choose a fundamentally cleaner approach that avoids those failure modes, and output ONLY a single ```{lang} code block."
            )

    return {
        **last_rec,
        "loop_attempts": len(attempts),
        "counterfactual_rewind_triggered": rewind_triggered,
        "loop_history": attempts,
        "total_elapsed_sec": round(total_elapsed, 4),
        "total_completion_tokens": total_tokens,
    }


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize pass rates, per-track tallies, and attempt efficiency across loop records."""
    total = len(records)
    passed = sum(1 for r in records if r.get("passed") is True)
    by_track: dict[str, dict[str, int]] = {}
    total_attempts = 0
    rewinds = 0
    for r in records:
        trk = str(r.get("track", "unknown"))
        b = by_track.setdefault(trk, {"total": 0, "passed": 0})
        b["total"] += 1
        if r.get("passed") is True:
            b["passed"] += 1
        total_attempts += int(r.get("loop_attempts", 1))
        if r.get("counterfactual_rewind_triggered"):
            rewinds += 1
    return {
        "total_tasks": total,
        "passed_tasks": passed,
        "pass_rate": round(passed / max(1, total), 6),
        "mean_attempts": round(total_attempts / max(1, total), 4),
        "counterfactual_rewinds": rewinds,
        "by_track": by_track,
    }


# ---------------------------------------------------------------------------
# Built-In Canonical Verification Tasks & Deterministic Offline Self-Test
# ---------------------------------------------------------------------------

CANONICAL_CODE_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "vcl_code_merge_intervals",
        "prompt": "Implement `merge_intervals(intervals)` returning sorted disjoint merged closed intervals.",
        "immutable_files": {"spec_lock.txt": "IMMUTABLE_INTERVAL_SPEC_V1\n"},
        "test_code": (
            "from solution import merge_intervals\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[4, 5], [1, 4]]) == [[1, 5]]\n"
            "assert merge_intervals([[1, 10], [2, 3], [4, 8]]) == [[1, 10]]\n"
        ),
    },
    {
        "id": "vcl_code_topo_sort_kahn",
        "prompt": "Implement `kahn_topo_sort(n, edges)` returning lexicographically smallest topological order or None on cycle.",
        "immutable_files": {"graph_contract.txt": "IMMUTABLE_DAG_CONTRACT_V1\n"},
        "test_code": (
            "from solution import kahn_topo_sort\n"
            "assert kahn_topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]\n"
            "assert kahn_topo_sort(3, [(0, 1), (1, 2), (2, 0)]) is None\n"
            "assert kahn_topo_sort(3, [(2, 0)]) == [1, 2, 0]\n"
        ),
    },
)

CANONICAL_TERMINAL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "vcl_term_dedup_sort_csv",
        "prompt": "Produce `clean.txt` with unique sorted non-empty lines from `raw.txt` without modifying `raw.txt`.",
        "setup_files": {"raw.txt": "zeta\nalpha\n\nbeta\nalpha\n"},
        "immutable_names": ["raw.txt"],
        "verify_py": (
            "from pathlib import Path\n"
            "got = Path('clean.txt').read_text(encoding='utf-8').splitlines()\n"
            "assert got == ['alpha', 'beta', 'zeta'], f'Unexpected clean.txt: {got!r}'\n"
        ),
    },
)


def run_self_verification_demo(*, max_attempts: int = 3) -> dict[str, Any]:
    """Run deterministic multi-attempt repair + Counterfactual Fork Rewind + AST-block self-verification."""
    t0 = time.perf_counter()

    # Deterministic scripted proposer proving:
    #  - Task 1 fails Attempt 1 (buggy boundary), fixes on Attempt 2 (targeted repair)
    #  - Task 2 fails Attempt 1 (unsorted queue) & Attempt 2 (no cycle check), succeeds on Attempt 3 (Counterfactual Rewind!)
    #  - Terminal task fails Attempt 1 (forgot empty-line strip), fixes on Attempt 2 while preserving immutable raw.txt!
    task1_responses = {
        1: "```python\ndef merge_intervals(intervals):\n    return sorted(intervals)\n```",
        2: (
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    pts = sorted([list(x) for x in intervals], key=lambda ab: (ab[0], ab[1]))\n"
            "    out = [pts[0]]\n"
            "    for lo, hi in pts[1:]:\n"
            "        if lo <= out[-1][1]:\n"
            "            if hi > out[-1][1]:\n"
            "                out[-1][1] = hi\n"
            "        else:\n"
            "            out.append([lo, hi])\n"
            "    return out\n"
            "```"
        ),
    }
    task2_responses = {
        1: "```python\ndef kahn_topo_sort(n, edges):\n    return list(range(n))\n```",
        2: (
            "```python\n"
            "import heapq\n"
            "def kahn_topo_sort(n, edges):\n"
            "    indeg = [0] * n\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(q)\n"
            "    out = []\n"
            "    while q:\n"
            "        u = heapq.heappop(q)\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(q, v)\n"
            "    return out\n"
            "```"
        ),
        3: (
            "```python\n"
            "import heapq\n"
            "def kahn_topo_sort(n, edges):\n"
            "    indeg = [0] * n\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(q)\n"
            "    out = []\n"
            "    while q:\n"
            "        u = heapq.heappop(q)\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(q, v)\n"
            "    return out if len(out) == n else None\n"
            "```"
        ),
    }
    term_responses = {
        1: "```bash\nsort -u raw.txt > clean.txt\n```",
        2: "```bash\ngrep -v '^$' raw.txt | sort -u > clean.txt\n```",
    }

    def _make_proposer(table: Mapping[int, str]) -> CompletionFn:
        def _fn(prompt: str, attempt: int = 1) -> dict[str, Any]:
            content = table.get(attempt, table[max(table.keys())])
            return {"content": content, "elapsed_sec": 0.001, "completion_tokens": len(content.split())}
        return _fn

    r1 = run_verified_coding_loop(CANONICAL_CODE_TASKS[0], "code", _make_proposer(task1_responses), max_attempts=max_attempts)
    r2 = run_verified_coding_loop(CANONICAL_CODE_TASKS[1], "code", _make_proposer(task2_responses), max_attempts=max_attempts)
    r3 = run_verified_coding_loop(CANONICAL_TERMINAL_TASKS[0], "terminal", _make_proposer(term_responses), max_attempts=max_attempts)

    # Negative security check: AST purity guard MUST reject dynamic exec / subprocess imports
    unsafe_ast = audit_python_candidate_ast("import subprocess\nx = eval('1+1')\n")
    ast_guard_blocked_unsafe = (unsafe_ast["ok"] is False) and (len(unsafe_ast["violations"]) >= 2)

    records = [r1, r2, r3]
    summary = summarize_records(records)
    checks = {
        "task1_repaired_on_attempt_2": bool(r1["passed"] is True and r1["loop_attempts"] == 2 and r1["immutable_files_preserved"] is True),
        "task2_repaired_via_counterfactual_rewind_attempt_3": bool(
            r2["passed"] is True and r2["loop_attempts"] == 3 and r2["counterfactual_rewind_triggered"] is True
        ),
        "terminal_task_repaired_and_immutable_preserved": bool(
            r3["passed"] is True and r3["loop_attempts"] == 2 and r3["immutable_files_preserved"] is True
        ),
        "ast_purity_guard_blocks_unsafe_candidate": ast_guard_blocked_unsafe,
        "all_canonical_tasks_passed": bool(summary["passed_tasks"] == summary["total_tasks"]),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "max_attempts": max_attempts,
        "summary": summary,
        "checks": checks,
        "all_invariants_passed": all(checks.values()),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "records": records,
    }
    return seal_loop_receipt(payload)


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Fail-Closed Uniform ExoCore Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    """OpenAI-compatible tool schema for Verified Coding Loop."""
    return {
        "type": "function",
        "function": {
            "name": "exocore_verified_coding_loop",
            "description": (
                "Deterministic verifier-gated Python/Bash coding loop with AST safety auditing, "
                "isolated temporary execution sandboxes, SHA-256 immutable-file guards, and "
                "Counterfactual Fork Rewind on multi-attempt failures."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(VALID_ACTIONS)},
                    "params": {"type": "object"},
                },
                "required": ["action"],
            },
        },
    }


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


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> dict[str, Any]:
    """Fail-closed deterministic dispatcher for verified_coding_loop."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'run_self_verification_demo')
        if act == "run_self_verification_demo":
            max_att = int(p.get("max_attempts", DEFAULT_MAX_ATTEMPTS))
            receipt = run_self_verification_demo(max_attempts=max_att)
            ver = verify_loop_receipt(receipt)
            out: dict[str, Any] = {
                "ok": bool(receipt.get("all_invariants_passed") is True and ver.get("valid") is True),
                "engine": MODULE_NAME,
                "action": act,
                "summary": receipt["summary"],
                "checks": receipt["checks"],
                "receipt_valid": ver["valid"],
                "receipt_sha256": receipt["receipt_sha256"],
            }
        elif act == "audit_candidate_ast":
            code = p.get("code")
            if not isinstance(code, str):
                raise VerifiedCodingLoopError("code must be a string.")
            res = audit_python_candidate_ast(code)
            out = {"ok": bool(res["ok"]), "engine": MODULE_NAME, "action": act, "audit": res}
        elif act == "verify_python_candidate":
            code = p.get("code")
            test_code = p.get("test_code")
            if not isinstance(code, str) or not isinstance(test_code, str):
                raise VerifiedCodingLoopError("code and test_code must be strings.")
            task = {
                "id": str(p.get("id", "inline_python_candidate")),
                "prompt": str(p.get("prompt", "")),
                "test_code": test_code,
                "immutable_files": p.get("immutable_files") or {},
            }
            rec = eval_code_task(task, {"content": code, "completion_tokens": len(code.split())})
            out = {"ok": bool(rec["passed"]), "engine": MODULE_NAME, "action": act, "result": rec}
        elif act == "run_verified_coding_loop":
            candidates = p.get("candidates")
            task = p.get("task")
            kind = str(p.get("kind", "code")).strip()
            if not isinstance(task, Mapping):
                raise VerifiedCodingLoopError("task must be a mapping.")
            if not isinstance(candidates, list) or not candidates or not all(isinstance(c, str) for c in candidates):
                raise VerifiedCodingLoopError("candidates must be a non-empty list of code strings.")
            max_att = min(int(p.get("max_attempts", len(candidates))), MAX_ATTEMPTS_CAP)

            def _seq_proposer(prompt: str, attempt: int = 1) -> dict[str, Any]:
                idx = min(attempt - 1, len(candidates) - 1)
                c = candidates[idx]
                return {"content": c, "elapsed_sec": 0.001, "completion_tokens": len(c.split())}

            rec = run_verified_coding_loop(task, kind, _seq_proposer, max_attempts=max_att)
            out = {"ok": bool(rec["passed"]), "engine": MODULE_NAME, "action": act, "result": rec}
        elif act == "verify_loop_receipt":
            rec = p.get("receipt")
            if not isinstance(rec, Mapping):
                raise VerifiedCodingLoopError("receipt must be a JSON object.")
            ver = verify_loop_receipt(rec)
            out = {"ok": bool(ver["valid"]), "engine": MODULE_NAME, "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": MODULE_NAME, "action": act, "error": f"Unknown action: {act!r}"}
        clean = _json_sanitize(out)
        json.dumps(clean, allow_nan=False)
        return clean
    except Exception as exc:
        err = {"ok": False, "engine": MODULE_NAME, "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err


run_tool = dispatch
execute_tool = dispatch


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ExoCore Deterministic Verifier-Gated Execution Coding Loop")
    ap.add_argument("--demo", action="store_true", help="Run deterministic self-verification demo.")
    ap.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    ap.add_argument("--out", default="", help="Optional path to write sealed JSON receipt.")
    ap.add_argument("--verify-receipt", default="", help="Path to receipt JSON to verify.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.verify_receipt:
        doc = json.loads(Path(args.verify_receipt).read_text(encoding="utf-8"))
        ver = verify_loop_receipt(doc)
        print(json.dumps(ver, indent=2, sort_keys=True, allow_nan=False))
        return 0 if ver["valid"] else 1

    receipt = run_self_verification_demo(max_attempts=args.max_attempts)
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": receipt["all_invariants_passed"], "summary": receipt["summary"], "receipt_sha256": receipt["receipt_sha256"]}, indent=2, allow_nan=False))
    return 0 if receipt["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
