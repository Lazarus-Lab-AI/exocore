#!/usr/bin/env python3
"""ExoCore Deterministic AST Static Security & Stub Auditor.

Zero-hallucination pure-Python-stdlib static code security and placeholder auditor:
  - Hardcoded credential / API token literal scanner (with word-boundary placeholder guard).
  - AST dangerous dynamic execution & deserialization scanner (`eval`, `exec`, `pickle.loads`,
    `pickle.load`, `marshal.loads`, unsafe `yaml.load` without `SafeLoader`).
  - AST command-injection scanner (`subprocess.*(..., shell=True)`, `os.system`, `os.popen`,
    `create_subprocess_shell` with dynamic commands).
  - AST SQL string-interpolation injection scanner (f-string / `+` / `%` / `.format` in
    `.execute(...)` with SQL keywords).
  - Optional shallow-stub detector (`include_stubs=True`) flagging non-abstract functions whose
    entire body is `pass`, `...`, or unconditional `raise NotImplementedError`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_MAX_SCAN_FILE_BYTES = 16 * 1024 * 1024

SECRET_RE = re.compile(
    r"(?:api[_-]?key|secret|password|passwd|token|private[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_\-\/+.=]{12,}['\"]",
    re.IGNORECASE,
)
SAFE_PLACEHOLDER_RE = re.compile(
    r"\b(?:example|placeholder|dummy|wrong-key|test|sample|synthetic|fixture|mock|fake)\b",
    re.IGNORECASE,
)
SQL_KW_RE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b", re.IGNORECASE)

_ABSTRACT_DECORATORS = frozenset({"abstractmethod", "overload"})


def _is_abstract_or_protocol_fn(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        name = dec.id if isinstance(dec, ast.Name) else (dec.attr if isinstance(dec, ast.Attribute) else "")
        if name in _ABSTRACT_DECORATORS:
            return True
    return False


def audit_python_source(
    source: str,
    filename: str = "<memory>",
    *,
    include_stubs: bool = False,
) -> list[dict[str, Any]]:
    """Run deterministic AST + secret static audit on a single Python source string."""
    findings: list[dict[str, Any]] = []

    # 1. Hardcoded secret scan (word-boundary placeholder filter so 'latest'/'attest' never mask real secrets)
    for lineno, ln in enumerate(source.splitlines(), start=1):
        if SECRET_RE.search(ln) and not SAFE_PLACEHOLDER_RE.search(ln):
            if "re.compile(" in ln:
                continue
            findings.append({
                "file": filename,
                "line": lineno,
                "severity": "HIGH",
                "rule": "HARDCODED_SECRET",
                "detail": "Possible hardcoded credential/API token literal.",
            })

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        findings.append({
            "file": filename,
            "line": exc.lineno or 1,
            "severity": "HIGH",
            "rule": "SYNTAX_ERROR",
            "detail": f"Unparseable Python: {exc.msg}",
        })
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            full_name = ""
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                full_name = f"{fn.value.id}.{fn.attr}"
            elif isinstance(fn, ast.Name):
                full_name = fn.id

            # Dangerous dynamic execution / deserialization (only bare builtins eval/exec, NOT method calls like model.eval())
            if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                findings.append({
                    "file": filename,
                    "line": node.lineno,
                    "severity": "HIGH",
                    "rule": "UNSAFE_DYNAMIC_EXEC",
                    "detail": f"Call to `{fn.id}()` can execute untrusted code.",
                })
            if full_name in ("pickle.loads", "pickle.load", "marshal.loads"):
                findings.append({
                    "file": filename,
                    "line": node.lineno,
                    "severity": "HIGH",
                    "rule": "UNSAFE_DESERIALIZATION",
                    "detail": f"Untrusted `{full_name}()` allows arbitrary code execution.",
                })
            if full_name == "yaml.load":
                has_safe = any(
                    kw.arg == "Loader"
                    and isinstance(kw.value, (ast.Name, ast.Attribute))
                    and "Safe" in ast.dump(kw.value)
                    for kw in node.keywords
                )
                if not has_safe:
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "severity": "HIGH",
                        "rule": "UNSAFE_YAML_LOAD",
                        "detail": "Use `yaml.safe_load()` instead of `yaml.load()`.",
                    })

            # Subprocess shell=True with non-constant positional OR keyword `args=` command
            if fn_name in ("run", "Popen", "call", "check_output", "check_call", "system", "popen", "create_subprocess_shell"):
                shell_true = fn_name in ("system", "popen", "create_subprocess_shell") or any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) is True
                    for kw in node.keywords
                )
                cmd_node = (
                    node.args[0]
                    if node.args
                    else next((kw.value for kw in node.keywords if kw.arg == "args"), None)
                )
                if shell_true and cmd_node is not None and not isinstance(cmd_node, ast.Constant):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "severity": "CRITICAL",
                        "rule": "COMMAND_INJECTION_RISK",
                        "detail": f"`{full_name or fn_name}` uses shell execution with dynamic command.",
                    })

            # SQL injection via f-string / % / .format inside cursor.execute(...) inspecting ONLY string constants
            if fn_name == "execute" and node.args:
                arg0 = node.args[0]
                is_dynamic_str = (
                    isinstance(arg0, ast.JoinedStr)
                    or (isinstance(arg0, ast.BinOp) and isinstance(arg0.op, (ast.Add, ast.Mod)))
                    or (
                        isinstance(arg0, ast.Call)
                        and isinstance(arg0.func, ast.Attribute)
                        and arg0.func.attr == "format"
                    )
                )
                str_lits = " ".join(
                    c.value
                    for c in ast.walk(arg0)
                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                )
                if is_dynamic_str and SQL_KW_RE.search(str_lits):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "severity": "CRITICAL",
                        "rule": "SQL_INJECTION_RISK",
                        "detail": "Dynamic SQL string passed to `.execute()`; use parameterized queries.",
                    })

        elif include_stubs and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_abstract_or_protocol_fn(node):
                continue
            body = [
                stmt
                for stmt in node.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
            ]
            if len(body) == 1:
                only = body[0]
                if isinstance(only, ast.Pass) or (
                    isinstance(only, ast.Expr)
                    and isinstance(only.value, ast.Constant)
                    and only.value.value is Ellipsis
                ):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "severity": "MEDIUM",
                        "rule": "SHALLOW_STUB_FUNCTION",
                        "detail": f"Function `{node.name}` body is a no-op stub (`pass` or `...`).",
                    })
                elif isinstance(only, ast.Raise) and "NotImplementedError" in ast.dump(only):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "severity": "MEDIUM",
                        "rule": "NOT_IMPLEMENTED_STUB",
                        "detail": f"Function `{node.name}` unconditionally raises NotImplementedError.",
                    })

    return findings


def audit_files(
    paths: Sequence[str | Path],
    *,
    include_stubs: bool = False,
    max_file_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> dict[str, Any]:
    """Run deterministic AST + secret static audit over an explicit list of Python files (fail-closed)."""
    files_scanned = 0
    all_findings: list[dict[str, Any]] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists() or not p.is_file():
            all_findings.append({
                "file": str(p),
                "line": 0,
                "severity": "HIGH",
                "rule": "MISSING_TARGET_FILE",
                "detail": f"Target file does not exist or is not a regular file: {p}",
            })
            continue
        try:
            fsize = p.stat().st_size
            if fsize > max_file_bytes:
                all_findings.append({
                    "file": str(p),
                    "line": 0,
                    "severity": "HIGH",
                    "rule": "FILE_TOO_LARGE",
                    "detail": f"File size {fsize} bytes exceeds scan ceiling ({max_file_bytes} bytes).",
                })
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            all_findings.append({
                "file": str(p),
                "line": 0,
                "severity": "HIGH",
                "rule": "FILE_READ_ERROR",
                "detail": f"Unable to read file: {type(exc).__name__}: {exc}",
            })
            continue
        files_scanned += 1
        all_findings.extend(audit_python_source(src, str(p), include_stubs=include_stubs))

    if files_scanned == 0 and not all_findings:
        all_findings.append({
            "file": "<files>",
            "line": 0,
            "severity": "HIGH",
            "rule": "ZERO_FILES_SCANNED",
            "detail": "No target files were provided or scanned (fail-closed).",
        })

    by_sev: dict[str, int] = {}
    for finding in all_findings:
        sev = str(finding["severity"])
        by_sev[sev] = by_sev.get(sev, 0) + 1

    doc: dict[str, Any] = {
        "schema_version": "exocore.static_audit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files_scanned": files_scanned,
        "findings_count": len(all_findings),
        "passed": files_scanned > 0 and len(all_findings) == 0,
        "by_severity": by_sev,
        "findings": all_findings,
    }
    doc["sha256"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return doc


def audit_directory(
    root: str | Path,
    *,
    exclude_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "repos", "node_modules", ".pytest_cache"),
    include_stubs: bool = False,
    max_file_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> dict[str, Any]:
    """Recursively scan all Python files under `root` for static security/stub findings (fail-closed)."""
    root_path = Path(root)
    ex_set = frozenset(exclude_dirs)
    files_scanned = 0
    all_findings: list[dict[str, Any]] = []

    if not root_path.exists() or not root_path.is_dir():
        all_findings.append({
            "file": str(root_path),
            "line": 0,
            "severity": "HIGH",
            "rule": "INVALID_ROOT_PATH",
            "detail": f"Audit root does not exist or is not a directory: {root_path}",
        })
    else:
        for dirpath, dirnames, filenames in os.walk(root_path, topdown=True, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in ex_set and not d.endswith(".egg-info") and not (dp / d).is_symlink()
            )
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                p = dp / fname
                if p.is_symlink() or not p.is_file():
                    continue
                rel_str = p.relative_to(root_path).as_posix()
                try:
                    fsize = p.stat().st_size
                    if fsize > max_file_bytes:
                        all_findings.append({
                            "file": rel_str,
                            "line": 0,
                            "severity": "HIGH",
                            "rule": "FILE_TOO_LARGE",
                            "detail": f"File size {fsize} bytes exceeds scan ceiling ({max_file_bytes} bytes).",
                        })
                        continue
                    src = p.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    all_findings.append({
                        "file": rel_str,
                        "line": 0,
                        "severity": "HIGH",
                        "rule": "FILE_READ_ERROR",
                        "detail": f"Unable to read file: {type(exc).__name__}: {exc}",
                    })
                    continue
                files_scanned += 1
                all_findings.extend(
                    audit_python_source(src, rel_str, include_stubs=include_stubs)
                )

        if files_scanned == 0 and not all_findings:
            all_findings.append({
                "file": str(root_path),
                "line": 0,
                "severity": "HIGH",
                "rule": "ZERO_FILES_SCANNED",
                "detail": f"No Python files found under {root_path} (fail-closed).",
            })

    by_sev: dict[str, int] = {}
    for f in all_findings:
        by_sev[f["severity"]] = by_sev.get(f["severity"], 0) + 1

    doc: dict[str, Any] = {
        "schema_version": "exocore.static_audit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root_path),
        "files_scanned": files_scanned,
        "findings_count": len(all_findings),
        "passed": files_scanned > 0 and len(all_findings) == 0,
        "by_severity": by_sev,
        "findings": all_findings,
    }
    doc["sha256"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ExoCore Deterministic AST Static Security & Stub Auditor")
    ap.add_argument("--root", default="", help="Directory root to recursively scan.")
    ap.add_argument("--files", nargs="*", default=None, help="Explicit list of Python files to scan.")
    ap.add_argument("--include-stubs", action="store_true", help="Also flag empty/NotImplementedError stubs.")
    ap.add_argument("--out", default="", help="Optional output JSON report path.")
    args = ap.parse_args(argv)

    if args.files is not None:
        doc = audit_files(args.files, include_stubs=args.include_stubs)
    elif args.root:
        doc = audit_directory(Path(args.root), include_stubs=args.include_stubs)
    else:
        ap.error("Provide either --root <dir> or --files <f1> ...")
        return 2

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "files_scanned": doc["files_scanned"],
                "findings_count": doc["findings_count"],
                "passed": doc["passed"],
                "by_severity": doc["by_severity"],
                "sha256": doc["sha256"][:16],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
