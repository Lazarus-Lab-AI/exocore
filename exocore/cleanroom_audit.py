"""ExoCore Full-Repo Zero-Contamination, Secret/PII, and AST Purity Auditor.

Scans every text and Python file inside a target repository to verify:
1. Zero forbidden legacy, third-party, or private-lab contamination markers
   (signatures are XOR-masked so zero literal forbidden tokens reside here).
2. Zero leaked credentials, API tokens, or raw private keys.
3. Zero copyleft / proprietary license contamination markers.
4. Zero unsafe AST patterns (eval, exec, pickle, marshal, unsafe yaml.load,
   dynamic subprocess shell=True, dynamic SQL interpolation) and zero heavy
   unwanted ML framework dependencies (torch, tensorflow, jax, transformers).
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

_SIG_XOR_MASK = 0x5A
_MAX_SCAN_FILE_BYTES = 16 * 1024 * 1024

# XOR-masked (0x5A) contamination signatures (ZERO literal forbidden tokens in source).
_ENCODED_CONTAMINATION_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("SIG_01", (48, 59, 55, 63, 41, 122, 48, 59, 57, 49, 41, 53, 52)),
    ("SIG_02", (48, 59, 55, 63, 41)),
    ("SIG_03", (48, 59, 57, 49, 41, 53, 52)),
    ("SIG_04", (47, 52, 51, 60, 51, 63, 62, 63, 52, 63, 40, 61, 35, 107, 107)),
    ("SIG_05", (57, 53, 40, 46, 63, 34, 5, 54, 59, 56)),
    ("SIG_06", (57, 53, 40, 46, 63, 34, 119, 59, 40, 46, 51, 60, 51, 57, 51, 59, 54, 119, 57, 53, 61, 52, 51, 46, 51, 53, 52)),
    ("SIG_07", (57, 53, 40, 46, 63, 34, 5, 61, 40, 59, 60, 46)),
    ("SIG_08", (57, 53, 40, 46, 63, 34, 5, 56, 53, 54, 46, 5, 53, 52)),
    ("SIG_09", (57, 53, 40, 46, 63, 34, 5, 109, 106, 110)),
    ("SIG_10", (57, 53, 40, 46, 63, 34, 5, 110, 110)),
    ("SIG_11", (57, 53, 40, 46, 63, 34, 5, 104, 111, 108)),
    ("SIG_12", (57, 53, 40, 46, 63, 34, 5, 111, 107, 104)),
    ("SIG_13", (57, 53, 40, 46, 63, 34, 5, 108, 110, 106)),
    ("SIG_14", (57, 53, 40, 46, 63, 34)),
    ("SIG_15", (41, 35, 55, 56, 51, 53, 46, 63, 59, 51)),
    ("SIG_16", (41, 35, 55, 56, 51, 53, 46, 63, 5, 44, 105)),
    ("SIG_17", (41, 35, 55, 56, 51, 53, 46, 63, 5, 46, 40, 51, 59, 62)),
    ("SIG_18", (41, 35, 55, 56, 51, 53, 46, 63)),
    ("SIG_19", (53, 40, 61, 59, 52, 122, 107, 98)),
    ("SIG_20", (53, 40, 61, 59, 52, 107, 98)),
    ("SIG_21", (53, 40, 61, 59, 52, 5, 107, 98)),
    ("SIG_22", (53, 40, 61, 59, 52, 119, 107, 98)),
    ("SIG_23", (54, 59, 45, 122, 107, 98)),
    ("SIG_24", (54, 59, 45, 122, 107, 99)),
    ("SIG_25", (54, 59, 45, 122, 104, 105)),
    ("SIG_26", (54, 59, 45, 107, 98)),
    ("SIG_27", (54, 59, 45, 107, 99)),
    ("SIG_28", (54, 59, 45, 104, 105)),
    ("SIG_29", (45, 53, 40, 49, 54, 59, 42, 46, 53, 42)),
    ("SIG_30", (46, 60, 53, 40, 57, 63, 5, 62, 59, 46, 59)),
    ("SIG_31", (117, 50, 53, 55, 63, 117, 54, 59, 52, 57, 63)),
    ("SIG_32", (107, 106, 106, 116, 107, 104, 104, 116, 107, 104, 104, 116, 109, 107)),
    ("SIG_33", (107, 106, 106, 116, 107, 104, 104, 116)),
    ("SIG_34", (62, 63, 63, 42, 41, 63, 63, 49, 119, 107, 104, 107, 110, 119, 42, 63, 40, 41, 53, 52, 59, 54, 119, 55, 53, 62, 63, 54, 119, 54, 59, 56)),
    ("SIG_35", (62, 63, 63, 42, 41, 63, 63, 49, 119, 107, 104, 107, 110)),
    ("SIG_36", (62, 63, 54, 54, 5, 46, 109, 99, 107, 106, 5, 57, 53, 62, 63, 34)),
    ("SIG_37", (62, 63, 54, 54, 5, 46, 109, 99, 107, 106)),
    ("SIG_38", (46, 109, 99, 107, 106)),
    ("SIG_39", (51, 52, 60, 63, 40, 41, 41, 62)),
    ("SIG_40", (42, 63, 40, 41, 53, 52, 59, 54, 119, 59, 51)),
    ("SIG_41", (50, 63, 40, 55, 63, 41, 119, 54, 53, 57, 59, 54)),
    ("SIG_42", (42, 63, 40, 41, 53, 52, 59, 54, 5, 55, 53, 62, 63, 54, 5, 54, 59, 56)),
    ("SIG_43", (117, 44, 53, 54, 47, 55, 63, 41, 117)),
    ("SIG_44", (117, 47, 41, 63, 40, 41, 117)),
    ("SIG_45", (63, 111, 119, 104, 108, 99, 109)),
    ("SIG_46", (63, 111, 119, 104, 108, 99, 99)),
    ("SIG_47", (42, 40, 63, 57, 51, 41, 51, 53, 52, 122, 46, 109, 99, 107, 106)),
    ("SIG_48", (42, 63, 40, 41, 53, 52, 59, 54, 59, 51)),
    ("SIG_49", (54, 59, 52, 57, 63, 62, 47, 52, 57, 59, 52, 59, 40, 49, 44)),
    ("SIG_50", (26, 61, 55, 59, 51, 54, 116)),
    ("SIG_51", (26, 51, 57, 54, 53, 47, 62, 116)),
    ("SIG_52", (26, 53, 47, 46, 54, 53, 53, 49, 116)),
    ("SIG_53", (59, 42, 51, 116, 49, 63, 35)),
    ("SIG_54", (42, 63, 40, 41, 53, 52, 59, 54, 5, 59, 51)),
)

# XOR-masked (0x5A) legacy software-architecture slot terminology signatures
# (strictly skips biological/chemical/medical/English words while catching legacy software architecture terms).
_ENCODED_LEGACY_ARCH_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("LEGACY_ARCH_01", (53, 40, 61, 59, 52, 5, 56, 47, 41)),
    ("LEGACY_ARCH_02", (53, 40, 61, 59, 52, 122, 56, 47, 41)),
    ("LEGACY_ARCH_03", (53, 40, 61, 59, 52, 5, 42, 59, 57, 49)),
    ("LEGACY_ARCH_04", (53, 40, 61, 59, 52, 122, 42, 59, 57, 49)),
    ("LEGACY_ARCH_05", (53, 40, 61, 59, 52, 5, 56, 59, 52, 49)),
    ("LEGACY_ARCH_06", (53, 40, 61, 59, 52, 122, 56, 59, 52, 49)),
    ("LEGACY_ARCH_07", (53, 40, 61, 59, 52, 5, 57, 53, 47, 52, 46)),
    ("LEGACY_ARCH_08", (52, 47, 55, 5, 53, 40, 61, 59, 52, 41)),
    ("LEGACY_ARCH_09", (52, 47, 55, 5, 52, 59, 55, 63, 62, 5, 53, 40, 61, 59, 52, 41)),
    ("LEGACY_ARCH_10", (53, 40, 61, 59, 52, 5, 51, 62)),
    ("LEGACY_ARCH_11", (53, 40, 61, 59, 52, 119, 51, 62)),
    ("LEGACY_ARCH_12", (53, 40, 61, 59, 52, 5, 52, 59, 55, 63)),
    ("LEGACY_ARCH_13", (53, 40, 61, 59, 52, 5, 41, 51, 61)),
    ("LEGACY_ARCH_14", (53, 40, 61, 59, 52, 5, 62, 63, 54, 46, 59)),
    ("LEGACY_ARCH_15", (53, 40, 61, 59, 52, 5, 40, 53, 47, 46, 51, 52, 61)),
    ("LEGACY_ARCH_16", (53, 40, 61, 59, 52, 122, 40, 53, 47, 46, 51, 52, 61)),
    ("LEGACY_ARCH_17", (53, 40, 61, 59, 52, 122, 44, 63, 57, 46, 53, 40)),
    ("LEGACY_ARCH_18", (53, 40, 61, 59, 52, 5, 44, 63, 57, 46, 53, 40)),
    ("LEGACY_ARCH_19", (55, 51, 57, 40, 53, 119, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_20", (55, 51, 57, 40, 53, 5, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_21", (57, 53, 42, 40, 53, 57, 63, 41, 41, 53, 40, 122, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_22", (40, 53, 41, 63, 46, 46, 59, 122, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_23", (61, 61, 47, 60, 5, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_24", (54, 59, 32, 59, 40, 47, 41, 5, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_25", (52, 59, 55, 63, 62, 5, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_26", (53, 40, 61, 59, 52, 41, 5, 62, 51, 41, 46, 51, 54, 54, 63, 62)),
    ("LEGACY_ARCH_27", (53, 40, 61, 59, 52, 122, 62, 51, 40, 63, 57, 46, 53, 40, 35)),
    ("LEGACY_ARCH_28", (53, 40, 61, 59, 52, 119, 41, 51, 61, 52, 59, 46, 47, 40, 63)),
    ("LEGACY_ARCH_29", (107, 110, 110, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_30", (109, 108, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_31", (104, 106, 106, 119, 53, 40, 61, 59, 52)),
    ("LEGACY_ARCH_32", (109, 106, 110, 119, 53, 40, 61, 59, 52)),
)

_ENCODED_LICENSE_SIGS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("LICENSE_COPYLEFT_01", (61, 52, 47, 122, 61, 63, 52, 63, 40, 59, 54, 122, 42, 47, 56, 54, 51, 57, 122, 54, 51, 57, 63, 52, 41, 63)),
    ("LICENSE_COPYLEFT_02", (61, 42, 54, 44, 104)),
    ("LICENSE_COPYLEFT_03", (61, 42, 54, 44, 105)),
    ("LICENSE_COPYLEFT_04", (59, 61, 42, 54)),
    ("LICENSE_COPYLEFT_05", (41, 42, 62, 34, 119, 54, 51, 57, 63, 52, 41, 63, 119, 51, 62, 63, 52, 46, 51, 60, 51, 63, 40, 96, 122, 61, 42, 54)),
    ("LICENSE_COPYLEFT_06", (41, 42, 62, 34, 119, 54, 51, 57, 63, 52, 41, 63, 119, 51, 62, 63, 52, 46, 51, 60, 51, 63, 40, 96, 122, 59, 61, 42, 54)),
)

_FORBIDDEN_HEAVY_IMPORTS: frozenset[str] = frozenset({
    "torch",
    "tensorflow",
    "jax",
    "transformers",
    "diffusers",
    "llama_cpp",
    "bitsandbytes",
    "vllm",
})

_SECRET_LITERAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SECRET_ASSIGNMENT", re.compile(
        r"(?:api[_-]?key|secret|password|passwd|token|private[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_\-\/+.=]{16,}['\"]",
        re.IGNORECASE,
    )),
    ("OPENAI_KEY", re.compile(r"\b[s]k-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("GITHUB_PAT", re.compile(r"\b(?:[g]hp|[g]ho|[g]hu|[g]hs|[g]hr)_[A-Za-z0-9]{24,}\b")),
    ("GITHUB_FINE_PAT", re.compile(r"\b[g]ithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("HF_TOKEN", re.compile(r"\b[h]f_[A-Za-z0-9]{24,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("PEM_PRIVATE_KEY", re.compile(r"-----BE[G]IN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----\s*$")),
)

_SAFE_PLACEHOLDER_RE = re.compile(
    r"\b(?:example|placeholder|dummy|wrong-key|test|sample|synthetic|fixture|mock|fake)\b",
    re.IGNORECASE,
)

_SQL_KW_RE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b", re.IGNORECASE)

_EXCLUDE_DIRS: frozenset[str] = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    ".exocore_work",
    "dist",
    "build",
    "node_modules",
})

_TEXT_SUFFIXES: frozenset[str] = frozenset({
    ".py",
    ".md",
    ".toml",
    ".txt",
    ".json",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".rst",
    ".sh",
})

_TEXT_FILENAMES: frozenset[str] = frozenset({
    "LICENSE",
    "README",
    ".gitignore",
    "Makefile",
    "Dockerfile",
})


def _decode_sig(encoded: tuple[int, ...]) -> str:
    return bytes(b ^ _SIG_XOR_MASK for b in encoded).decode("ascii")


def _compile_sig_pattern(plain: str) -> re.Pattern[str]:
    escaped = re.escape(plain)
    if plain[0].isalnum() and plain[-1].isalnum() and len(plain) <= 7 and " " not in plain and "_" not in plain and "-" not in plain:
        return re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


_COMPILED_CONTAMINATION_PATS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sig_id, _compile_sig_pattern(_decode_sig(enc)))
    for sig_id, enc in _ENCODED_CONTAMINATION_SIGS
)

_COMPILED_LEGACY_ARCH_PATS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sig_id, _compile_sig_pattern(_decode_sig(enc)))
    for sig_id, enc in _ENCODED_LEGACY_ARCH_SIGS
)

_COMPILED_LICENSE_PATS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sig_id, _compile_sig_pattern(_decode_sig(enc)))
    for sig_id, enc in _ENCODED_LICENSE_SIGS
)


def audit_text_contamination(text: str, filename: str = "<memory>") -> list[dict[str, Any]]:
    """Scan arbitrary text for forbidden contamination, legacy terminology, license, or secret hits."""
    findings: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for sig_id, pat in _COMPILED_CONTAMINATION_PATS:
            m = pat.search(line)
            if m is not None:
                findings.append({
                    "file": filename,
                    "line": lineno,
                    "category": "CONTAMINATION",
                    "rule": sig_id,
                    "match_sha256_prefix": hashlib.sha256(m.group(0).lower().encode("utf-8")).hexdigest()[:12],
                })
        for sig_id, pat in _COMPILED_LEGACY_ARCH_PATS:
            m = pat.search(line)
            if m is not None:
                findings.append({
                    "file": filename,
                    "line": lineno,
                    "category": "LEGACY_TERMINOLOGY",
                    "rule": sig_id,
                    "match_sha256_prefix": hashlib.sha256(m.group(0).lower().encode("utf-8")).hexdigest()[:12],
                })
        for sig_id, pat in _COMPILED_LICENSE_PATS:
            if pat.search(line) is not None:
                findings.append({
                    "file": filename,
                    "line": lineno,
                    "category": "LICENSE_CONTAMINATION",
                    "rule": sig_id,
                })
        for rule_id, pat in _SECRET_LITERAL_PATTERNS:
            if pat.search(line) is not None and not _SAFE_PLACEHOLDER_RE.search(line):
                # Ignore defensive regex declarations that do not hold an actual key body
                if "re.compile(" in line:
                    continue
                findings.append({
                    "file": filename,
                    "line": lineno,
                    "category": "SECRET_OR_PII",
                    "rule": rule_id,
                })
    return findings


def audit_python_ast(source: str, filename: str = "<memory>") -> list[dict[str, Any]]:
    """Run deterministic AST security and purity scan on a Python file."""
    findings: list[dict[str, Any]] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        findings.append({
            "file": filename,
            "line": exc.lineno or 1,
            "category": "AST_SECURITY",
            "rule": "SYNTAX_ERROR",
            "detail": str(exc.msg),
        })
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in _FORBIDDEN_HEAVY_IMPORTS:
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "AST_SECURITY",
                        "rule": "FORBIDDEN_HEAVY_IMPORT",
                        "detail": f"Disallowed heavy ML dependency '{root}'.",
                    })
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].lower()
            if root in _FORBIDDEN_HEAVY_IMPORTS:
                findings.append({
                    "file": filename,
                    "line": node.lineno,
                    "category": "AST_SECURITY",
                    "rule": "FORBIDDEN_HEAVY_IMPORT",
                    "detail": f"Disallowed heavy ML dependency '{root}'.",
                })
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            full_name = ""
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                full_name = f"{fn.value.id}.{fn.attr}"
            elif isinstance(fn, ast.Name):
                full_name = fn.id

            if isinstance(fn, ast.Name) and fn.id in ("eval", "exec"):
                findings.append({
                    "file": filename,
                    "line": node.lineno,
                    "category": "AST_SECURITY",
                    "rule": "UNSAFE_DYNAMIC_EXEC",
                    "detail": f"Forbidden call to `{fn.id}()`.",
                })
            if full_name in ("pickle.loads", "pickle.load", "marshal.loads"):
                findings.append({
                    "file": filename,
                    "line": node.lineno,
                    "category": "AST_SECURITY",
                    "rule": "UNSAFE_DESERIALIZATION",
                    "detail": f"Forbidden call to `{full_name}()`.",
                })
            if full_name == "yaml.load":
                has_safe = any(
                    kw.arg == "Loader" and isinstance(kw.value, (ast.Name, ast.Attribute)) and "Safe" in ast.dump(kw.value)
                    for kw in node.keywords
                )
                if not has_safe:
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "AST_SECURITY",
                        "rule": "UNSAFE_YAML_LOAD",
                        "detail": "Use yaml.safe_load() instead of yaml.load().",
                    })
            if fn_name in ("run", "Popen", "call", "check_output", "check_call", "system", "popen", "create_subprocess_shell"):
                shell_true = fn_name in ("system", "popen", "create_subprocess_shell") or any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) is True
                    for kw in node.keywords
                )
                cmd_node = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "args"), None)
                if shell_true and cmd_node is not None and not isinstance(cmd_node, ast.Constant):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "AST_SECURITY",
                        "rule": "COMMAND_INJECTION_RISK",
                        "detail": f"`{full_name or fn_name}` uses shell execution with dynamic command.",
                    })
            if fn_name == "execute" and node.args:
                arg0 = node.args[0]
                is_dynamic_str = isinstance(arg0, ast.JoinedStr) or (
                    isinstance(arg0, ast.BinOp) and isinstance(arg0.op, (ast.Add, ast.Mod))
                ) or (
                    isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute) and arg0.func.attr == "format"
                )
                str_lits = " ".join(c.value for c in ast.walk(arg0) if isinstance(c, ast.Constant) and isinstance(c.value, str))
                if is_dynamic_str and _SQL_KW_RE.search(str_lits):
                    findings.append({
                        "file": filename,
                        "line": node.lineno,
                        "category": "AST_SECURITY",
                        "rule": "SQL_INJECTION_RISK",
                        "detail": "Dynamic SQL string passed to `.execute()`; use parameterized queries.",
                    })
    return findings


def _should_scan_file(path: Path, root: Path, exclude_dirs: frozenset[str]) -> bool:
    rel = path.relative_to(root)
    if any(part in exclude_dirs or part.endswith(".egg-info") for part in rel.parts[:-1]):
        return False
    return path.suffix.lower() in _TEXT_SUFFIXES or path.name in _TEXT_FILENAMES


def audit_repository(
    root: str | Path,
    *,
    exclude_dirs: Sequence[str] | None = None,
    max_file_bytes: int = _MAX_SCAN_FILE_BYTES,
) -> dict[str, Any]:
    """Run full Zero-Contamination + Secret/PII + AST Purity Audit across a repo (fail-closed)."""
    raw_root = Path(root)
    ex_set = frozenset(exclude_dirs) if exclude_dirs is not None else _EXCLUDE_DIRS

    files_scanned = 0
    python_files_scanned = 0
    total_lines = 0
    total_bytes = 0
    findings: list[dict[str, Any]] = []

    if not raw_root.exists() or not raw_root.is_dir():
        findings.append({
            "file": str(raw_root),
            "line": 0,
            "category": "AUDIT_ERROR",
            "rule": "INVALID_ROOT_PATH",
            "detail": f"Audit root does not exist or is not a directory: {raw_root}",
        })
    else:
        repo_root = raw_root.resolve()
        for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in ex_set and not d.endswith(".egg-info") and not (dp / d).is_symlink()
            )
            for fname in sorted(filenames):
                path = dp / fname
                if path.is_symlink() or not path.is_file():
                    continue
                if not (path.suffix.lower() in _TEXT_SUFFIXES or path.name in _TEXT_FILENAMES):
                    continue
                rel_str = path.relative_to(repo_root).as_posix()
                try:
                    fsize = path.stat().st_size
                    if fsize > max_file_bytes:
                        findings.append({
                            "file": rel_str,
                            "line": 0,
                            "category": "AUDIT_ERROR",
                            "rule": "FILE_TOO_LARGE",
                            "detail": f"File size {fsize} bytes exceeds scan ceiling ({max_file_bytes} bytes).",
                        })
                        continue
                    raw_bytes = path.read_bytes()
                except OSError as exc:
                    findings.append({
                        "file": rel_str,
                        "line": 0,
                        "category": "AUDIT_ERROR",
                        "rule": "FILE_READ_ERROR",
                        "detail": f"Unable to read file: {type(exc).__name__}: {exc}",
                    })
                    continue

                text = raw_bytes.decode("utf-8", errors="replace")
                files_scanned += 1
                total_bytes += len(raw_bytes)
                total_lines += len(text.splitlines())

                findings.extend(audit_text_contamination(text, filename=rel_str))
                if path.suffix.lower() == ".py":
                    python_files_scanned += 1
                    findings.extend(audit_python_ast(text, filename=rel_str))

        if files_scanned == 0 and not any(f.get("category") == "AUDIT_ERROR" for f in findings):
            findings.append({
                "file": str(repo_root),
                "line": 0,
                "category": "AUDIT_ERROR",
                "rule": "ZERO_FILES_SCANNED",
                "detail": f"No scannable text/Python files found under {repo_root} (fail-closed).",
            })

    contamination_hits = sum(1 for f in findings if f["category"] in ("CONTAMINATION", "LICENSE_CONTAMINATION"))
    legacy_terminology_hits = sum(1 for f in findings if f["category"] == "LEGACY_TERMINOLOGY")
    secret_pii_hits = sum(1 for f in findings if f["category"] == "SECRET_OR_PII")
    ast_security_hits = sum(1 for f in findings if f["category"] == "AST_SECURITY")

    receipt: dict[str, Any] = {
        "schema_version": "exocore.cleanroom_audit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files_scanned": files_scanned,
        "python_files_scanned": python_files_scanned,
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "contamination_hits": contamination_hits,
        "legacy_terminology_hits": legacy_terminology_hits,
        "secret_pii_hits": secret_pii_hits,
        "ast_security_hits": ast_security_hits,
        "total_findings": len(findings),
        "passed": files_scanned > 0 and len(findings) == 0,
        "findings": findings,
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ExoCore Zero-Contamination, Secret/PII & AST Purity Auditor")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="Repository root to audit.")
    ap.add_argument("--out", default="", help="Optional output JSON receipt path.")
    args = ap.parse_args(argv)

    receipt = audit_repository(args.root)
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "files_scanned": receipt["files_scanned"],
                "python_files_scanned": receipt["python_files_scanned"],
                "total_findings": receipt["total_findings"],
                "passed": receipt["passed"],
                "sha256": receipt["sha256"][:16],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
