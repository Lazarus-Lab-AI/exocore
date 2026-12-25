#!/usr/bin/env python3
"""Tool #24: Polyglot Compiled Code Verifier & Micro-Benchmark Sandbox (C / C++ / Python / Rust).

Turns local models into verified systems/kernel engineers and provides deterministic,
hardware-grounded correctness & performance signals for `LocalAlphaEvolve`:
  1. `detect_toolchains`: Safely probes installed versions of `clang`, `gcc`, `clang++`,
     `g++`, `python3`, and `rustc` without failing when optional toolchains are absent.
  2. `compile_and_verify`: Compiles C17 / C++20 / Rust (or AST-validates Python) with strict
     warnings (`-Wall -Wextra -O2`/`-O3`) and optional AddressSanitizer + UndefinedBehaviorSanitizer
     (`-fsanitize=address,undefined`), runs deterministic `(stdin, expected_stdout)` and/or custom
     harness test cases in an isolated subprocess (stripped env, `RLIMIT_CPU`, `RLIMIT_FSIZE`,
     `RLIMIT_CORE=0`, process-group timeout kill with zero zombies), and returns structured
     compiler diagnostics, sanitizer traces, per-case diffs, `passed_count / total_count`, and
     a canonical SHA-256 integrity receipt.
  3. `microbenchmark_compare`: Compiles and compares a `baseline` vs. `candidate` implementation
     across `warmup` + `repeats` interleaved timed runs, enforcing an exact output-equivalence
     gate FIRST so broken fast code NEVER wins, and reports `baseline_median_ms`,
     `candidate_median_ms`, `p95_ms`, exact `speedup_ratio`, `verified_faster`, and a
     canonical SHA-256 receipt.

Hard Safety & Isolation Guarantees:
  - Pure Python standard library ONLY (zero third-party runtime dependencies).
  - ZERO `shell=True`, ZERO `eval`/`exec`, strict compiler-flag allowlisting.
  - Strict temp-dir isolation & guaranteed cleanup inside caller-provided `work_base_dir`
    (defaulting to the repo root on the same volume as this module — never leaking to
    Macintosh HD `/tmp` or `/var/folders`!).

Exports:
  - `POLYGLOT_VERIFIER_TOOL_SCHEMA`: OpenAI function-calling schema.
  - `run_polyglot_compiler_verifier(args)`: OpenAI tool-call dispatcher (`dict` or JSON `str`).
  - `tool_polyglot_compiler_verifier(mode, params)`: Direct mode dispatcher.
  - `detect_toolchains(...)`, `compile_and_verify(...)`, `microbenchmark_compare(...)`
  - `verify_receipt(report)`, `format_alpha_evolve_metrics(result)`
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import errno
import hashlib
import hmac
import json
import math
import os
import platform
import re
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence


# ---------------------------------------------------------------------------
# Constants, Allowlists & Schema Metadata
# ---------------------------------------------------------------------------
TOOL_NAME = "polyglot_compiler_verifier"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "polyglot-compiler-verifier/1.0"

SUPPORTED_LANGUAGES = frozenset({"c", "cpp", "python", "rust"})
LANGUAGE_ALIASES: dict[str, str] = {
    "c": "c",
    "c11": "c",
    "c17": "c",
    "c23": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "c++17": "cpp",
    "c++20": "cpp",
    "python": "python",
    "python3": "python",
    "py": "python",
    "rust": "rust",
    "rs": "rust",
}

ALLOWED_C_STDS = frozenset({"c99", "c11", "c17", "c18", "c23", "gnu11", "gnu17"})
ALLOWED_CPP_STDS = frozenset({"c++11", "c++14", "c++17", "c++20", "c++23", "gnu++17", "gnu++20"})
ALLOWED_RUST_EDITIONS = frozenset({"2018", "2021", "2024"})
ALLOWED_OPT_LEVELS = frozenset({"-O0", "-O1", "-O2", "-O3", "-Os", "-Og"})
ALLOWED_C_COMPILERS = frozenset({"auto", "clang", "gcc"})
ALLOWED_CPP_COMPILERS = frozenset({"auto", "clang++", "g++"})
ALLOWED_MATCH_MODES = frozenset({"exact", "strip_trailing", "strip", "lines_stripped", "float_tol"})
ALLOWED_HARNESS_MODES = frozenset({"auto", "append", "link", "include"})

# Strict allowlist for caller-supplied extra compiler flags (prevents flag/path injection)
_SAFE_EXTRA_FLAG_RE = re.compile(
    r"^(?:"
    r"-D[A-Za-z_][A-Za-z0-9_]*(?:=[A-Za-z0-9_.+\-]+)?|"
    r"-W(?:no-)?[a-zA-Z0-9_\-]+|"
    r"-pedantic(?:-errors)?|"
    r"-f(?:fast-math|no-fast-math|no-strict-aliasing|strict-aliasing|wrapv|trapv|unroll-loops|vectorize|no-vectorize|omit-frame-pointer|no-omit-frame-pointer|PIC|PIE)|"
    r"-m(?:arch=native|cpu=native|tune=native)|"
    r"-lm|-pthread"
    r")$"
)

DEFAULT_COMPILE_TIMEOUT_SEC = 30.0
DEFAULT_RUN_TIMEOUT_SEC = 5.0
DEFAULT_MAX_FILE_BYTES = 16 * 1024 * 1024        # 16 MiB RLIMIT_FSIZE for sandbox runs
DEFAULT_COMPILE_MAX_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB RLIMIT_FSIZE for compiler output
DEFAULT_MAX_OUTPUT_BYTES = 256 * 1024            # 256 KiB cap per stream (stdout / stderr)
DEFAULT_MAX_SOURCE_BYTES = 2 * 1024 * 1024       # 2 MiB max source code size
DEFAULT_MIN_SPEEDUP_RATIO = 1.05
MAX_BENCHMARK_WARMUP = 20
MAX_BENCHMARK_REPEATS = 50
DEFAULT_MAX_TOTAL_BENCHMARK_SEC = 4.5
HARD_CAP_MAX_TOTAL_BENCHMARK_SEC = 30.0

# Regexes for compiler diagnostic parsing
_GCC_CLANG_DIAG_RE = re.compile(
    r"^(?P<file>[^:\n]+):(?P<line>\d+)(?::(?P<col>\d+))?:\s*"
    r"(?P<severity>fatal error|error|warning|note):\s*(?P<message>.+?)"
    r"(?:\s+\[(?P<code>-[^\]]+)\])?$"
)
_LINKER_ERR_RE = re.compile(
    r"(?:Undefined symbols for architecture|undefined reference to|ld:\s+(?:error|symbol\(s\) not found)|duplicate symbol)",
    re.IGNORECASE,
)
_RUST_DIAG_HEAD_RE = re.compile(
    r"^(?P<severity>error|warning)(?:\[(?P<code>E\d+)\])?:\s*(?P<message>.+)$"
)
_RUST_DIAG_LOC_RE = re.compile(
    r"^\s*-->\s*(?P<file>[^:\n]+):(?P<line>\d+):(?P<col>\d+)\s*$"
)
_SEMVER_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")

# Regexes for ASan / UBSan trace parsing
_ASAN_ERROR_RE = re.compile(r"==\d+==ERROR:\s*AddressSanitizer:\s*([^\n]+)")
_ASAN_ACCESS_RE = re.compile(r"(READ|WRITE)\s+of\s+size\s+(\d+)\s+at\s+(0x[0-9a-fA-F]+)")
_ASAN_SUMMARY_RE = re.compile(r"SUMMARY:\s*AddressSanitizer:\s*([^\n]+)")
_LSAN_ERROR_RE = re.compile(r"==\d+==ERROR:\s*LeakSanitizer:\s*([^\n]+)")
_UBSAN_ERROR_RE = re.compile(r"^([^:\n]+):(\d+):(\d+):\s*runtime error:\s*(.+)$", re.MULTILINE)
_SANITIZER_FRAME_RE = re.compile(r"^\s*(#\d+\s+0x[0-9a-fA-F]+.*)$", re.MULTILINE)

# Exit code configured for ASan (abort_on_error=0 avoids macOS CrashReporter .ips files on HD)
_ASAN_EXIT_CODE = 77

# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
POLYGLOT_VERIFIER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Polyglot Compiled Code Verifier & Micro-Benchmark Sandbox for C17, C++20, Python, "
            "and Rust. Modes: "
            "`detect_toolchains` (inspects installed clang/gcc, clang++/g++, python3, rustc "
            "versions safely), "
            "`compile_and_verify` (compiles C/C++ with -Wall -Wextra -O2/-O3 and optional "
            "AddressSanitizer + UndefinedBehaviorSanitizer -fsanitize=address,undefined, runs "
            "isolated stdin/stdout or custom harness test cases with stripped env, RLIMIT_CPU, "
            "RLIMIT_FSIZE, and hard process-group timeout kill, returning structured diagnostics, "
            "sanitizer traces, per-case diffs, passed_count/total_count, and SHA-256 receipt), "
            "`microbenchmark_compare` (compiles and benchmarks baseline vs. candidate across "
            "warmup + repeats interleaved runs, enforcing exact output equivalence FIRST so "
            "broken fast code never wins, reporting baseline_median_ms, candidate_median_ms, "
            "p95_ms, speedup_ratio, verified_faster, and SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "detect_toolchains",
                        "compile_and_verify",
                        "microbenchmark_compare",
                    ],
                    "description": "Verification or benchmarking mode to run.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "detect_toolchains -> {timeout_sec?}; "
                        "compile_and_verify -> {language, code, test_cases?, harness_code?, "
                        "header_code?, harness_mode?, opt_level?, std?, sanitizers?, "
                        "warnings_as_errors?, extra_flags?, compiler?, match_mode?, float_tol?, "
                        "timeout_sec?, compile_timeout_sec?, cpu_limit_sec?, max_file_bytes?, "
                        "work_base_dir?}; "
                        "microbenchmark_compare -> {language, baseline_code, candidate_code, "
                        "baseline_language?, candidate_language?, harness_code?, header_code?, "
                        "test_cases?, equivalence_cases?, stdin?, benchmark_stdin?, args?, "
                        "expected_stdout?, warmup?, repeats?, interleave?, min_speedup_ratio?, "
                        "opt_level?, std?, verify_with_sanitizers?, match_mode?, timeout_sec?, "
                        "compile_timeout_sec?, cpu_limit_sec?, max_file_bytes?, work_base_dir?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# JSON Safety, Canonical SHA-256 Receipts & Helpers
# ---------------------------------------------------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(v) for v in obj)
    return str(obj)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _attach_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k not in ("receipt", "receipt_sha256")}
    body_safe = _to_json_safe(body)
    digest = hashlib.sha256(_canonical_json_bytes(body_safe)).hexdigest()
    result = dict(body_safe)
    result["receipt_sha256"] = digest
    result["receipt"] = {
        "algorithm": "sha256",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "canonical_sha256": digest,
    }
    return result


def verify_receipt(report: dict[str, Any]) -> dict[str, Any]:
    """Verify the canonical SHA-256 receipt attached to any verifier report."""
    if not isinstance(report, dict):
        return {"ok": False, "valid": False, "error": "Report must be a dictionary"}
    claimed_top = report.get("receipt_sha256")
    receipt_obj = report.get("receipt")
    claimed_nested = receipt_obj.get("canonical_sha256") if isinstance(receipt_obj, dict) else None
    claimed = claimed_top or claimed_nested
    if not isinstance(claimed, str) or len(claimed) != 64:
        return {"ok": True, "valid": False, "reason": "missing_or_malformed_receipt_sha256"}
    if claimed_top and claimed_nested and not hmac.compare_digest(claimed_top, claimed_nested):
        return {"ok": True, "valid": False, "reason": "top_and_nested_receipt_mismatch"}
    body = {k: v for k, v in report.items() if k not in ("receipt", "receipt_sha256")}
    recomputed = hashlib.sha256(_canonical_json_bytes(_to_json_safe(body))).hexdigest()
    valid = hmac.compare_digest(recomputed, claimed)
    return {
        "ok": True,
        "valid": valid,
        "claimed_sha256": claimed,
        "recomputed_sha256": recomputed,
    }


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute exact linear-interpolated percentile (NIST / NumPy Method 7)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _normalize_language(lang: Any) -> str:
    raw = str(lang or "").strip().lower()
    norm = LANGUAGE_ALIASES.get(raw)
    if not norm:
        raise ValueError(
            f"Unsupported language '{lang}'; expected one of: c, cpp, python, rust"
        )
    return norm


def _normalize_opt_level(opt: Any, default: str = "-O2") -> str:
    if opt is None or str(opt).strip() == "":
        return default
    raw = str(opt).strip()
    if raw in ("0", "1", "2", "3", "s", "g"):
        raw = f"-O{raw}"
    elif raw.startswith("O") and not raw.startswith("-"):
        raw = f"-{raw}"
    if raw not in ALLOWED_OPT_LEVELS:
        raise ValueError(
            f"Unsupported opt_level '{opt}'; allowed: {sorted(ALLOWED_OPT_LEVELS)}"
        )
    return raw


def _validate_extra_flags(extra_flags: Any) -> list[str]:
    if not extra_flags:
        return []
    if not isinstance(extra_flags, (list, tuple)):
        raise ValueError("extra_flags must be a list of compiler flag strings")
    validated: list[str] = []
    for flag in extra_flags:
        if not isinstance(flag, str):
            raise ValueError(f"Invalid extra_flag type: {type(flag).__name__}")
        f = flag.strip()
        if not f or len(f) > 96 or not _SAFE_EXTRA_FLAG_RE.match(f):
            raise ValueError(f"Rejected unsafe or disallowed compiler flag: '{flag}'")
        validated.append(f)
    return validated


def _signal_name_from_returncode(rc: int | None) -> str | None:
    if rc is None or rc >= 0:
        return None
    sig_num = -rc
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"SIG{sig_num}"


# ---------------------------------------------------------------------------
# Strict Sandbox Workdir & Zero-Leak Cleanup
# ---------------------------------------------------------------------------
def _default_work_base_dir() -> Path:
    env_dir = os.environ.get("POLYGLOT_VERIFIER_WORK_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    # Stay strictly on the same volume as this module (workspace volume), never system /tmp!
    return Path(__file__).resolve().parent.parent


def _force_rmtree(target: Path) -> None:
    """Remove directory tree completely even if sandboxed code made files read-only."""
    if not target.exists():
        return

    def _handle_readonly(func: Any, path_str: str, _exc_info: Any) -> None:
        try:
            p = Path(path_str)
            os.chmod(p, stat.S_IRWXU)
            if p.parent.exists():
                os.chmod(p.parent, stat.S_IRWXU)
        except OSError:
            pass
        func(path_str)

    # Python 3.12+ prefers onexc, older uses onerror
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_handle_readonly)
    else:
        shutil.rmtree(target, onerror=_handle_readonly)


@contextlib.contextmanager
def _sandbox_workdir(work_base_dir: str | Path | None = None) -> Iterator[tuple[Path, Path]]:
    """Create an isolated temporary directory strictly inside work_base_dir and always delete it."""
    if work_base_dir is not None and str(work_base_dir).strip():
        base = Path(str(work_base_dir)).expanduser().resolve()
    else:
        base = _default_work_base_dir()
    base.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=".polyglot_sandbox_", dir=str(base)))
    tmp_sub = run_dir / "tmp"
    tmp_sub.mkdir(mode=0o700, exist_ok=True)
    try:
        yield run_dir, tmp_sub
    finally:
        _force_rmtree(run_dir)


# ---------------------------------------------------------------------------
# Isolated Subprocess Runner (Stripped Env, RLIMIT_CPU/FSIZE/CORE, Zero Zombies)
# ---------------------------------------------------------------------------
def _make_rlimit_preexec(
    *,
    cpu_limit_sec: int,
    max_file_bytes: int,
) -> Any:
    """Build a POSIX preexec_fn applying RLIMIT_CPU, RLIMIT_FSIZE, and RLIMIT_CORE=0."""
    if resource is None or os.name != "posix":
        return None
    cpu_req = max(1, int(cpu_limit_sec))
    fsize_req = max(1024, int(max_file_bytes))

    def _apply() -> None:
        if resource is None:
            return
        def _clamp_and_set(res_id: int, req: int) -> None:
            try:
                _cur_soft, cur_hard = resource.getrlimit(res_id)
                if cur_hard == resource.RLIM_INFINITY:
                    new_soft = req
                    new_hard = req
                else:
                    new_soft = min(req, cur_hard)
                    new_hard = min(req, cur_hard)
                resource.setrlimit(res_id, (new_soft, new_hard))
            except (OSError, ValueError):
                pass

        _clamp_and_set(resource.RLIMIT_CPU, cpu_req)
        _clamp_and_set(resource.RLIMIT_FSIZE, fsize_req)
        # Never write core dumps (prevents /cores writes on macOS)
        _clamp_and_set(resource.RLIMIT_CORE, 0)

    return _apply


def _build_stripped_env(
    run_dir: Path,
    tmp_sub: Path,
    *,
    for_compiler: bool = False,
    compiler_dir: str | None = None,
    sanitizers: bool = False,
) -> dict[str, str]:
    """Construct a minimal allowlisted environment from scratch (zero secret leakage)."""
    path_parts: list[str] = []
    if compiler_dir:
        path_parts.append(compiler_dir)
    if os.name == "posix":
        if for_compiler:
            path_parts.extend(["/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin"])
        else:
            path_parts.extend(["/usr/bin", "/bin"])
    else:
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or ""
        if sys_root:
            path_parts.append(str(Path(sys_root) / "System32"))
            path_parts.append(sys_root)
        if for_compiler:
            for p_entry in os.environ.get("PATH", "").split(os.pathsep):
                if p_entry:
                    path_parts.append(p_entry)
    # Deduplicate while preserving order
    seen: set[str] = set()
    clean_path = os.pathsep.join(p for p in path_parts if p and not (p in seen or seen.add(p)))

    env: dict[str, str] = {
        "PATH": clean_path,
        "HOME": str(run_dir),
        "TMPDIR": str(tmp_sub),
        "TEMP": str(tmp_sub),
        "TMP": str(tmp_sub),
        "XDG_CACHE_HOME": str(tmp_sub),
        "LANG": "C",
        "LC_ALL": "C",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if sanitizers:
        # abort_on_error=0 + deterministic exitcode avoids macOS CrashReporter .ips files
        env["ASAN_OPTIONS"] = (
            f"detect_leaks=0:halt_on_error=1:abort_on_error=0:"
            f"exitcode={_ASAN_EXIT_CODE}:color=never:symbolize=1"
        )
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1:color=never"
    return env


def _kill_and_reap_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an entire process group cleanly and reap the child so zero zombies remain."""
    if proc.poll() is None:
        if os.name == "posix" and hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except (OSError, AttributeError):
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _run_sandboxed_process(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_text: str = "",
    timeout_sec: float = DEFAULT_RUN_TIMEOUT_SEC,
    cpu_limit_sec: int | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Run argv with shell=False, stripped env, RLIMITs, bounded pipe reads, and group kill."""
    if not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("argv must be a non-empty list of strings")

    timeout = max(0.05, float(timeout_sec))
    cpu_lim = (
        max(1, int(cpu_limit_sec))
        if cpu_limit_sec is not None
        else max(2, int(math.ceil(timeout)) + 2)
    )
    preexec = _make_rlimit_preexec(cpu_limit_sec=cpu_lim, max_file_bytes=max_file_bytes)
    stdin_bytes = stdin_text.encode("utf-8") if stdin_text else b""

    t_start_ns = time.perf_counter_ns()
    proc = subprocess.Popen(
        argv,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=(os.name == "posix"),
        preexec_fn=preexec,
    )
    child_pid = proc.pid

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_kept = 0
    stderr_kept = 0
    stdout_total = 0
    stderr_total = 0
    stdout_truncated = False
    stderr_truncated = False
    timed_out = False

    stdin_view = memoryview(stdin_bytes)
    stdin_offset = 0

    sel = selectors.DefaultSelector()
    try:
        if proc.stdin is not None:
            if not stdin_bytes:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            else:
                os.set_blocking(proc.stdin.fileno(), False)
                sel.register(proc.stdin, selectors.EVENT_WRITE, data="stdin")

        if proc.stdout is not None:
            os.set_blocking(proc.stdout.fileno(), False)
            sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        if proc.stderr is not None:
            os.set_blocking(proc.stderr.fileno(), False)
            sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        deadline = time.monotonic() + timeout

        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                timed_out = True
                break

            events = sel.select(timeout=min(remaining, 0.05))
            if not events:
                continue

            for key, _mask in events:
                tag = key.data
                fileobj = key.fileobj
                if tag == "stdin":
                    try:
                        chunk = stdin_view[stdin_offset : stdin_offset + 65536]
                        written = os.write(fileobj.fileno(), chunk)
                        stdin_offset += written
                        if stdin_offset >= len(stdin_bytes):
                            sel.unregister(fileobj)
                            try:
                                fileobj.close()
                            except OSError:
                                pass
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            continue
                        # Child closed stdin early (EPIPE / EBADF)
                        try:
                            sel.unregister(fileobj)
                        except KeyError:
                            pass
                        try:
                            fileobj.close()
                        except OSError:
                            pass
                else:
                    try:
                        data = os.read(fileobj.fileno(), 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            continue
                        data = b""

                    if not data:
                        try:
                            sel.unregister(fileobj)
                        except KeyError:
                            pass
                        try:
                            fileobj.close()
                        except OSError:
                            pass
                        continue

                    if tag == "stdout":
                        stdout_total += len(data)
                        if stdout_kept < max_output_bytes:
                            room = max_output_bytes - stdout_kept
                            piece = data[:room]
                            stdout_chunks.append(piece)
                            stdout_kept += len(piece)
                            if len(piece) < len(data):
                                stdout_truncated = True
                        else:
                            stdout_truncated = True
                    else:
                        stderr_total += len(data)
                        if stderr_kept < max_output_bytes:
                            room = max_output_bytes - stderr_kept
                            piece = data[:room]
                            stderr_chunks.append(piece)
                            stderr_kept += len(piece)
                            if len(piece) < len(data):
                                stderr_truncated = True
                        else:
                            stderr_truncated = True

        if not timed_out:
            rem_wait = deadline - time.monotonic()
            if rem_wait <= 0.0:
                if proc.poll() is None:
                    timed_out = True
            else:
                try:
                    proc.wait(timeout=rem_wait)
                except subprocess.TimeoutExpired:
                    timed_out = True
    finally:
        sel.close()
        if timed_out or proc.poll() is None:
            _kill_and_reap_process_group(proc)
        else:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    elapsed_ms = (time.perf_counter_ns() - t_start_ns) / 1_000_000.0
    exit_code = proc.returncode
    sig_name = _signal_name_from_returncode(exit_code)
    cpu_limit_exceeded = sig_name == "SIGXCPU"

    return {
        "pid": child_pid,
        "process_reaped": proc.poll() is not None,
        "exit_code": exit_code,
        "signal_name": sig_name,
        "timed_out": timed_out,
        "cpu_limit_exceeded": cpu_limit_exceeded,
        "elapsed_ms": elapsed_ms,
        "stdout": b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        "stderr": b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        "stdout_bytes": stdout_total,
        "stderr_bytes": stderr_total,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
    }


# ---------------------------------------------------------------------------
# Component 1: Toolchain Auto-Detector (`detect_toolchains`)
# ---------------------------------------------------------------------------
def _resolve_executable(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if os.name == "posix":
        for fallback_dir in ("/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin"):
            cand = Path(fallback_dir) / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def _probe_binary(name: str, *, explicit_path: str | None = None, timeout_sec: float = 5.0) -> dict[str, Any]:
    path = explicit_path or _resolve_executable(name)
    if not path:
        return {
            "name": name,
            "available": False,
            "path": None,
            "version_line": None,
            "detected_version": None,
            "flavor": None,
            "is_clang_wrapper": False,
        }

    try:
        proc = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            shell=False,
            timeout=max(0.5, float(timeout_sec)),
        )
        raw = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        first_line = lines[0] if lines else ""
        low = raw.lower()

        flavor: str | None = None
        is_clang_wrapper = False
        if "apple clang" in low:
            flavor = "apple_clang"
            if name in ("gcc", "g++"):
                is_clang_wrapper = True
        elif "clang" in low:
            flavor = "llvm_clang"
            if name in ("gcc", "g++"):
                is_clang_wrapper = True
        elif "gcc" in low or "g++" in low or "free software foundation" in low:
            flavor = "gnu_gcc"
        elif "rustc" in low:
            flavor = "rustc"
        elif "python" in low:
            flavor = "cpython"

        ver_match = _SEMVER_RE.search(first_line)
        detected_version = ver_match.group(1) if ver_match else None

        return {
            "name": name,
            "available": proc.returncode == 0,
            "path": path,
            "version_line": first_line[:240],
            "version_raw": raw[:512],
            "detected_version": detected_version,
            "flavor": flavor,
            "is_clang_wrapper": is_clang_wrapper,
            "returncode": proc.returncode,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "name": name,
            "available": False,
            "path": path,
            "version_line": None,
            "detected_version": None,
            "flavor": None,
            "is_clang_wrapper": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def detect_toolchains(timeout_sec: float = 5.0) -> dict[str, Any]:
    """Safely detect installed C, C++, Python, and Rust compilers/interpreters."""
    t0 = time.perf_counter()
    probes: dict[str, dict[str, Any]] = {
        "clang": _probe_binary("clang", timeout_sec=timeout_sec),
        "gcc": _probe_binary("gcc", timeout_sec=timeout_sec),
        "clang++": _probe_binary("clang++", timeout_sec=timeout_sec),
        "g++": _probe_binary("g++", timeout_sec=timeout_sec),
        "python3": _probe_binary("python3", explicit_path=sys.executable, timeout_sec=timeout_sec),
        "rustc": _probe_binary("rustc", timeout_sec=timeout_sec),
    }

    c_pref = "clang" if probes["clang"]["available"] else ("gcc" if probes["gcc"]["available"] else None)
    cpp_pref = "clang++" if probes["clang++"]["available"] else ("g++" if probes["g++"]["available"] else None)
    rust_pref = "rustc" if probes["rustc"]["available"] else None

    languages = {
        "c": {
            "available": c_pref is not None,
            "preferred_compiler": c_pref,
            "preferred_path": probes[c_pref]["path"] if c_pref else None,
            "default_std": "c17",
            "sanitizers_supported_hint": c_pref is not None,
            "available_compilers": [k for k in ("clang", "gcc") if probes[k]["available"]],
        },
        "cpp": {
            "available": cpp_pref is not None,
            "preferred_compiler": cpp_pref,
            "preferred_path": probes[cpp_pref]["path"] if cpp_pref else None,
            "default_std": "c++20",
            "sanitizers_supported_hint": cpp_pref is not None,
            "available_compilers": [k for k in ("clang++", "g++") if probes[k]["available"]],
        },
        "python": {
            "available": probes["python3"]["available"],
            "preferred_interpreter": probes["python3"]["path"],
            "version": probes["python3"]["detected_version"],
        },
        "rust": {
            "available": rust_pref is not None,
            "preferred_compiler": rust_pref,
            "preferred_path": probes["rustc"]["path"] if rust_pref else None,
            "default_edition": "2021",
        },
    }

    payload = {
        "ok": True,
        "mode": "detect_toolchains",
        "timestamp_utc": _utc_now_iso(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
        },
        "toolchains": probes,
        "languages": languages,
        "available_languages": [lang for lang, info in languages.items() if info["available"]],
        "missing_optional_toolchains": [
            name for name, info in probes.items() if not info["available"]
        ],
        "probe_elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return _attach_receipt(payload)


# ---------------------------------------------------------------------------
# Diagnostics & Sanitizer Trace Parsers
# ---------------------------------------------------------------------------
def _parse_compiler_diagnostics(language: str, stderr_text: str, run_dir: Path) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    if not stderr_text:
        return diagnostics

    run_dir_prefix = str(run_dir) + os.sep
    lines = stderr_text.splitlines()

    if language in ("c", "cpp"):
        for ln in lines:
            clean_ln = ln.replace(run_dir_prefix, "")
            m = _GCC_CLANG_DIAG_RE.match(clean_ln.strip())
            if m:
                sev = m.group("severity")
                if sev == "fatal error":
                    sev = "error"
                diagnostics.append({
                    "file": Path(m.group("file")).name,
                    "line": int(m.group("line")),
                    "column": int(m.group("col")) if m.group("col") else None,
                    "severity": sev,
                    "code": m.group("code"),
                    "message": m.group("message").strip(),
                })
            elif _LINKER_ERR_RE.search(clean_ln):
                diagnostics.append({
                    "file": None,
                    "line": None,
                    "column": None,
                    "severity": "error",
                    "code": "linker_error",
                    "message": clean_ln.strip()[:300],
                })
    elif language == "rust":
        i = 0
        while i < len(lines):
            clean_ln = lines[i].replace(run_dir_prefix, "").strip()
            mh = _RUST_DIAG_HEAD_RE.match(clean_ln)
            if mh:
                msg = mh.group("message").strip()
                # Skip summary line like "aborting due to 2 previous errors"
                if msg.startswith("aborting due to "):
                    i += 1
                    continue
                file_name: str | None = None
                line_no: int | None = None
                col_no: int | None = None
                if i + 1 < len(lines):
                    ml = _RUST_DIAG_LOC_RE.match(lines[i + 1].replace(run_dir_prefix, ""))
                    if ml:
                        file_name = Path(ml.group("file")).name
                        line_no = int(ml.group("line"))
                        col_no = int(ml.group("col"))
                diagnostics.append({
                    "file": file_name,
                    "line": line_no,
                    "column": col_no,
                    "severity": mh.group("severity"),
                    "code": mh.group("code"),
                    "message": msg,
                })
            i += 1

    return diagnostics


def _parse_sanitizer_report(
    stderr_text: str,
    exit_code: int | None,
    signal_name: str | None,
) -> dict[str, Any]:
    """Parse AddressSanitizer, LeakSanitizer, UndefinedBehaviorSanitizer, or crash signal traces."""
    frames = [m.group(1).strip() for m in _SANITIZER_FRAME_RE.finditer(stderr_text)][:12]

    asan_m = _ASAN_ERROR_RE.search(stderr_text)
    if asan_m:
        err_type = asan_m.group(1).strip().split()[0]
        acc_m = _ASAN_ACCESS_RE.search(stderr_text)
        sum_m = _ASAN_SUMMARY_RE.search(stderr_text)
        return {
            "triggered": True,
            "sanitizer": "asan",
            "error_type": err_type,
            "headline": asan_m.group(1).strip(),
            "access_kind": acc_m.group(1) if acc_m else None,
            "access_size_bytes": int(acc_m.group(2)) if acc_m else None,
            "summary": sum_m.group(1).strip() if sum_m else asan_m.group(1).strip(),
            "frames": frames,
            "raw_trace": stderr_text[:4000],
        }

    lsan_m = _LSAN_ERROR_RE.search(stderr_text)
    if lsan_m:
        return {
            "triggered": True,
            "sanitizer": "lsan",
            "error_type": "memory-leak",
            "headline": lsan_m.group(1).strip(),
            "summary": lsan_m.group(1).strip(),
            "frames": frames,
            "raw_trace": stderr_text[:4000],
        }

    ubsan_matches = list(_UBSAN_ERROR_RE.finditer(stderr_text))
    if ubsan_matches:
        first = ubsan_matches[0]
        msg = first.group(4).strip()
        # Infer concise UB error category
        low = msg.lower()
        if "signed integer overflow" in low:
            ub_kind = "signed-integer-overflow"
        elif "index" in low and "out of bounds" in low:
            ub_kind = "array-bounds-overflow"
        elif "null pointer" in low:
            ub_kind = "null-pointer-dereference"
        elif "division by zero" in low:
            ub_kind = "division-by-zero"
        elif "shift" in low:
            ub_kind = "invalid-shift"
        else:
            ub_kind = "undefined-behavior"
        return {
            "triggered": True,
            "sanitizer": "ubsan",
            "error_type": ub_kind,
            "headline": msg,
            "file": Path(first.group(1)).name,
            "line": int(first.group(2)),
            "column": int(first.group(3)),
            "summary": f"{Path(first.group(1)).name}:{first.group(2)}: {msg}",
            "frames": frames,
            "raw_trace": stderr_text[:4000],
        }

    if exit_code == _ASAN_EXIT_CODE:
        return {
            "triggered": True,
            "sanitizer": "asan",
            "error_type": "sanitizer-abort",
            "headline": "Process exited with ASan error code",
            "summary": stderr_text.strip()[:300] or f"Exit code {_ASAN_EXIT_CODE}",
            "frames": frames,
            "raw_trace": stderr_text[:4000],
        }

    if signal_name in ("SIGSEGV", "SIGBUS", "SIGABRT", "SIGFPE", "SIGILL", "SIGTRAP"):
        return {
            "triggered": True,
            "sanitizer": "signal",
            "error_type": signal_name,
            "headline": f"Process terminated by fatal signal {signal_name}",
            "summary": f"Fatal signal {signal_name} (exit_code={exit_code})",
            "frames": frames,
            "raw_trace": stderr_text[:4000],
        }

    return {
        "triggered": False,
        "sanitizer": None,
        "error_type": None,
        "headline": None,
        "summary": None,
        "frames": [],
        "raw_trace": "",
    }


# ---------------------------------------------------------------------------
# Output Comparison & Diffing
# ---------------------------------------------------------------------------
def _normalize_output(text: str, mode: str) -> str:
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    if mode == "exact":
        return norm
    if mode == "strip_trailing":
        return norm.rstrip()
    if mode == "strip":
        return norm.strip()
    if mode == "lines_stripped":
        return "\n".join(ln.rstrip() for ln in norm.rstrip().splitlines())
    return norm


def _compare_outputs(
    actual: str,
    expected: str,
    *,
    match_mode: str = "strip_trailing",
    float_tol: float | None = None,
) -> tuple[bool, str | None]:
    if match_mode not in ALLOWED_MATCH_MODES:
        raise ValueError(f"Unsupported match_mode '{match_mode}'; allowed: {sorted(ALLOWED_MATCH_MODES)}")

    if match_mode == "float_tol":
        tol = 1e-6 if float_tol is None else max(0.0, float(float_tol))
        act_toks = actual.strip().split()
        exp_toks = expected.strip().split()
        if len(act_toks) == len(exp_toks):
            all_ok = True
            for a_t, e_t in zip(act_toks, exp_toks):
                if a_t == e_t:
                    continue
                try:
                    a_f = float(a_t)
                    e_f = float(e_t)
                    if not (math.isfinite(a_f) and math.isfinite(e_f)):
                        all_ok = False
                        break
                    if abs(a_f - e_f) > max(tol, tol * abs(e_f)):
                        all_ok = False
                        break
                except ValueError:
                    all_ok = False
                    break
            if all_ok:
                return True, None
        diff_lines = list(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="expected",
                tofile="actual",
            )
        )
        return False, "".join(diff_lines)[:4000]

    a_norm = _normalize_output(actual, match_mode)
    e_norm = _normalize_output(expected, match_mode)
    if a_norm == e_norm:
        return True, None

    diff_lines = list(
        difflib.unified_diff(
            e_norm.splitlines(keepends=True),
            a_norm.splitlines(keepends=True),
            fromfile="expected",
            tofile="actual",
        )
    )
    diff_str = "".join(diff_lines)
    if not diff_str:
        diff_str = f"expected={expected!r} != actual={actual!r}"
    return False, diff_str[:4000]


# ---------------------------------------------------------------------------
# Compilation Pipeline (C17 / C++20 / Python / Rust)
# ---------------------------------------------------------------------------
def _prepare_and_compile(
    *,
    language: str,
    code: str,
    run_dir: Path,
    tmp_sub: Path,
    harness_code: str | None = None,
    header_code: str | None = None,
    harness_mode: str = "auto",
    opt_level: str = "-O2",
    std: str | None = None,
    sanitizers: bool = False,
    warnings_as_errors: bool = False,
    extra_flags: list[str] | None = None,
    compiler_pref: str = "auto",
    compile_timeout_sec: float = DEFAULT_COMPILE_TIMEOUT_SEC,
    binary_stem: str = "solution",
) -> dict[str, Any]:
    """Write source files into run_dir and compile (or AST-validate Python)."""
    if not isinstance(code, str) or not code.strip():
        return {
            "compiled": False,
            "toolchain_missing": False,
            "error": "Source 'code' must be a non-empty string",
            "compiler_diagnostics": [],
            "error_count": 1,
            "warning_count": 0,
            "compile_time_ms": 0.0,
        }
    if len(code.encode("utf-8")) > DEFAULT_MAX_SOURCE_BYTES:
        return {
            "compiled": False,
            "toolchain_missing": False,
            "error": f"Source code exceeds {DEFAULT_MAX_SOURCE_BYTES} bytes limit",
            "compiler_diagnostics": [],
            "error_count": 1,
            "warning_count": 0,
            "compile_time_ms": 0.0,
        }
    if harness_mode not in ALLOWED_HARNESS_MODES:
        raise ValueError(f"Unsupported harness_mode '{harness_mode}'")

    validated_extra = _validate_extra_flags(extra_flags or [])

    if header_code:
        (run_dir / "solution.h").write_text(header_code, encoding="utf-8")

    # ---- Python ----
    if language == "python":
        t0 = time.perf_counter()
        sol_path = run_dir / f"{binary_stem}.py"
        sol_path.write_text(code, encoding="utf-8")
        # Also expose solution.py if harness imports `solution`
        if binary_stem != "solution":
            (run_dir / "solution.py").write_text(code, encoding="utf-8")

        diagnostics: list[dict[str, Any]] = []
        try:
            ast.parse(code, filename=sol_path.name)
        except SyntaxError as exc:
            diagnostics.append({
                "file": sol_path.name,
                "line": exc.lineno,
                "column": exc.offset,
                "severity": "error",
                "code": "SyntaxError",
                "message": str(exc.msg),
            })

        entry_path = sol_path
        if harness_code is not None and harness_code.strip():
            harness_path = run_dir / f"{binary_stem}_harness.py"
            harness_path.write_text(harness_code, encoding="utf-8")
            try:
                ast.parse(harness_code, filename=harness_path.name)
            except SyntaxError as exc:
                diagnostics.append({
                    "file": harness_path.name,
                    "line": exc.lineno,
                    "column": exc.offset,
                    "severity": "error",
                    "code": "SyntaxError",
                    "message": str(exc.msg),
                })
            entry_path = harness_path

        compile_ms = (time.perf_counter() - t0) * 1000.0
        ok = len(diagnostics) == 0
        return {
            "compiled": ok,
            "toolchain_missing": False,
            "compiler": "python3",
            "compiler_path": sys.executable,
            "compile_command": [sys.executable, "-s", "-B", str(entry_path)],
            "run_argv_base": [sys.executable, "-s", "-B", str(entry_path)],
            "compile_time_ms": compile_ms,
            "compiler_stdout": "",
            "compiler_stderr": "" if ok else "; ".join(
                f"{d['file']}:{d['line']}: {d['message']}" for d in diagnostics
            ),
            "compiler_diagnostics": diagnostics,
            "error_count": len(diagnostics),
            "warning_count": 0,
            "sanitizers_enabled": False,
        }

    # ---- C / C++ ----
    if language in ("c", "cpp"):
        is_cpp = language == "cpp"
        ext = ".cpp" if is_cpp else ".c"
        allowed_compilers = ALLOWED_CPP_COMPILERS if is_cpp else ALLOWED_C_COMPILERS
        if compiler_pref not in allowed_compilers:
            raise ValueError(
                f"Unsupported compiler '{compiler_pref}' for {language}; allowed: {sorted(allowed_compilers)}"
            )

        if compiler_pref == "auto":
            candidates = ("clang++", "g++") if is_cpp else ("clang", "gcc")
        else:
            candidates = (compiler_pref,)

        compiler_name: str | None = None
        compiler_path: str | None = None
        for cand in candidates:
            p = _resolve_executable(cand)
            if p:
                compiler_name = cand
                compiler_path = p
                break

        if not compiler_path or not compiler_name:
            return {
                "compiled": False,
                "toolchain_missing": True,
                "error": f"No {language.upper()} compiler found (checked: {', '.join(candidates)})",
                "compiler_diagnostics": [],
                "error_count": 1,
                "warning_count": 0,
                "compile_time_ms": 0.0,
            }

        default_std = "c++20" if is_cpp else "c17"
        chosen_std = (std or default_std).strip().lower()
        allowed_stds = ALLOWED_CPP_STDS if is_cpp else ALLOWED_C_STDS
        if chosen_std not in allowed_stds:
            raise ValueError(
                f"Unsupported {language} standard '{chosen_std}'; allowed: {sorted(allowed_stds)}"
            )

        sol_path = run_dir / f"{binary_stem}{ext}"
        bin_path = run_dir / f"{binary_stem}_bin"
        source_files: list[Path] = []

        if harness_code is not None and harness_code.strip():
            mode_eff = harness_mode
            if mode_eff == "auto":
                if f'#include "{sol_path.name}"' in harness_code or f'#include "solution{ext}"' in harness_code:
                    mode_eff = "include"
                elif header_code or "extern " in harness_code:
                    mode_eff = "link"
                else:
                    mode_eff = "append"

            if mode_eff == "append":
                combined = code.rstrip() + "\n\n/* --- harness --- */\n" + harness_code
                sol_path.write_text(combined, encoding="utf-8")
                source_files = [sol_path]
            elif mode_eff == "include":
                sol_path.write_text(code, encoding="utf-8")
                if binary_stem != "solution":
                    (run_dir / f"solution{ext}").write_text(code, encoding="utf-8")
                harness_path = run_dir / f"{binary_stem}_harness{ext}"
                harness_path.write_text(harness_code, encoding="utf-8")
                source_files = [harness_path]
            else:  # "link"
                sol_path.write_text(code, encoding="utf-8")
                harness_path = run_dir / f"{binary_stem}_harness{ext}"
                harness_path.write_text(harness_code, encoding="utf-8")
                source_files = [sol_path, harness_path]
        else:
            sol_path.write_text(code, encoding="utf-8")
            source_files = [sol_path]

        cmd: list[str] = [
            compiler_path,
            f"-std={chosen_std}",
            "-Wall",
            "-Wextra",
            opt_level,
            "-I",
            str(run_dir),
        ]
        if warnings_as_errors:
            cmd.append("-Werror")
        if sanitizers:
            cmd.extend([
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
                "-g",
            ])
        cmd.extend(validated_extra)
        cmd.extend(str(sf) for sf in source_files)
        cmd.extend(["-o", str(bin_path)])
        if not is_cpp and "-lm" not in cmd:
            cmd.append("-lm")

        compile_env = _build_stripped_env(
            run_dir,
            tmp_sub,
            for_compiler=True,
            compiler_dir=str(Path(compiler_path).parent),
            sanitizers=False,
        )
        c_res = _run_sandboxed_process(
            cmd,
            cwd=run_dir,
            env=compile_env,
            timeout_sec=compile_timeout_sec,
            cpu_limit_sec=max(5, int(math.ceil(compile_timeout_sec)) + 5),
            max_file_bytes=DEFAULT_COMPILE_MAX_FILE_BYTES,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
        )
        diags = _parse_compiler_diagnostics(language, c_res["stderr"], run_dir)
        err_cnt = sum(1 for d in diags if d["severity"] == "error")
        warn_cnt = sum(1 for d in diags if d["severity"] == "warning")
        compiled = (not c_res["timed_out"]) and c_res["exit_code"] == 0 and bin_path.is_file()
        if not compiled and err_cnt == 0:
            err_cnt = 1

        return {
            "compiled": compiled,
            "toolchain_missing": False,
            "compiler": compiler_name,
            "compiler_path": compiler_path,
            "std": chosen_std,
            "opt_level": opt_level,
            "sanitizers_enabled": bool(sanitizers),
            "compile_command": [Path(cmd[0]).name] + [
                arg.replace(str(run_dir) + os.sep, "").replace(str(run_dir), ".") for arg in cmd[1:]
            ],
            "run_argv_base": [str(bin_path)],
            "compile_time_ms": c_res["elapsed_ms"],
            "compile_timed_out": c_res["timed_out"],
            "compile_exit_code": c_res["exit_code"],
            "compiler_stdout": c_res["stdout"],
            "compiler_stderr": c_res["stderr"].replace(str(run_dir) + os.sep, ""),
            "compiler_diagnostics": diags,
            "error_count": err_cnt,
            "warning_count": warn_cnt,
        }

    # ---- Rust ----
    if language == "rust":
        rustc_path = _resolve_executable("rustc")
        if not rustc_path:
            return {
                "compiled": False,
                "toolchain_missing": True,
                "error": "Rust toolchain (rustc) is not installed on this host",
                "compiler_diagnostics": [],
                "error_count": 1,
                "warning_count": 0,
                "compile_time_ms": 0.0,
            }

        edition = str(std or "2021").strip()
        if edition not in ALLOWED_RUST_EDITIONS:
            raise ValueError(f"Unsupported Rust edition '{edition}'; allowed: {sorted(ALLOWED_RUST_EDITIONS)}")

        sol_path = run_dir / f"{binary_stem}.rs"
        bin_path = run_dir / f"{binary_stem}_bin"
        if harness_code is not None and harness_code.strip():
            if "mod solution;" in harness_code:
                (run_dir / "solution.rs").write_text(code, encoding="utf-8")
                harness_path = run_dir / f"{binary_stem}_harness.rs"
                harness_path.write_text(harness_code, encoding="utf-8")
                entry_src = harness_path
            else:
                sol_path.write_text(code.rstrip() + "\n\n// --- harness ---\n" + harness_code, encoding="utf-8")
                entry_src = sol_path
        else:
            sol_path.write_text(code, encoding="utf-8")
            entry_src = sol_path

        opt_map = {"-O0": "0", "-O1": "1", "-O2": "2", "-O3": "3", "-Os": "s", "-Og": "1"}
        cmd = [
            rustc_path,
            f"--edition={edition}",
            "-C",
            f"opt-level={opt_map[opt_level]}",
            "--color=never",
            "-o",
            str(bin_path),
            str(entry_src),
        ]
        if warnings_as_errors:
            cmd.extend(["-D", "warnings"])

        compile_env = _build_stripped_env(
            run_dir,
            tmp_sub,
            for_compiler=True,
            compiler_dir=str(Path(rustc_path).parent),
            sanitizers=False,
        )
        c_res = _run_sandboxed_process(
            cmd,
            cwd=run_dir,
            env=compile_env,
            timeout_sec=compile_timeout_sec,
            cpu_limit_sec=max(10, int(math.ceil(compile_timeout_sec)) + 5),
            max_file_bytes=DEFAULT_COMPILE_MAX_FILE_BYTES,
            max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
        )
        diags = _parse_compiler_diagnostics("rust", c_res["stderr"], run_dir)
        err_cnt = sum(1 for d in diags if d["severity"] == "error")
        warn_cnt = sum(1 for d in diags if d["severity"] == "warning")
        compiled = (not c_res["timed_out"]) and c_res["exit_code"] == 0 and bin_path.is_file()
        if not compiled and err_cnt == 0:
            err_cnt = 1

        return {
            "compiled": compiled,
            "toolchain_missing": False,
            "compiler": "rustc",
            "compiler_path": rustc_path,
            "std": f"edition-{edition}",
            "opt_level": opt_level,
            "sanitizers_enabled": False,
            "compile_command": [Path(cmd[0]).name] + [
                arg.replace(str(run_dir) + os.sep, "").replace(str(run_dir), ".") for arg in cmd[1:]
            ],
            "run_argv_base": [str(bin_path)],
            "compile_time_ms": c_res["elapsed_ms"],
            "compile_timed_out": c_res["timed_out"],
            "compile_exit_code": c_res["exit_code"],
            "compiler_stdout": c_res["stdout"],
            "compiler_stderr": c_res["stderr"].replace(str(run_dir) + os.sep, ""),
            "compiler_diagnostics": diags,
            "error_count": err_cnt,
            "warning_count": warn_cnt,
        }

    raise ValueError(f"Unsupported language '{language}'")


# ---------------------------------------------------------------------------
# Component 2: Mode `compile_and_verify`
# ---------------------------------------------------------------------------
def _normalize_test_cases(raw_cases: Any) -> list[dict[str, Any]]:
    if raw_cases is None:
        return [{"name": "default_run", "stdin": "", "expected_stdout": None, "expected_exit_code": 0, "args": []}]
    if not isinstance(raw_cases, list):
        raise ValueError("test_cases must be a list of test-case objects")
    if len(raw_cases) == 0:
        return [{"name": "default_run", "stdin": "", "expected_stdout": None, "expected_exit_code": 0, "args": []}]
    norm: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_cases):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            norm.append({
                "name": f"case_{idx + 1}",
                "stdin": str(item[0]),
                "expected_stdout": str(item[1]) if item[1] is not None else None,
                "expected_exit_code": 0,
                "args": [],
            })
        elif isinstance(item, dict):
            raw_args = item.get("args") or []
            if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
                raise ValueError(f"test_cases[{idx}].args must be a list of strings")
            exp_out = item.get("expected_stdout")
            norm.append({
                "name": str(item.get("name") or item.get("id") or f"case_{idx + 1}"),
                "stdin": str(item.get("stdin", "")),
                "expected_stdout": str(exp_out) if exp_out is not None else None,
                "expected_exit_code": int(item.get("expected_exit_code", 0)),
                "args": list(raw_args),
                "match_mode": item.get("match_mode"),
                "float_tol": item.get("float_tol"),
            })
        else:
            raise ValueError(f"test_cases[{idx}] must be a dict or (stdin, expected_stdout) pair")
    return norm


def compile_and_verify(params: dict[str, Any]) -> dict[str, Any]:
    """Compile source code and verify it against deterministic test cases in an isolated sandbox."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")

    language = _normalize_language(params.get("language"))
    code = params.get("code", "")
    harness_code = params.get("harness_code")
    header_code = params.get("header_code")
    harness_mode = str(params.get("harness_mode", "auto")).strip().lower()
    sanitizers = bool(
        params.get("sanitizers", False)
        or params.get("enable_sanitizers", False)
        or params.get("sanitizer_mode", False)
    )
    opt_level = _normalize_opt_level(params.get("opt_level") or params.get("optimization"), default="-O2")
    std = params.get("std")
    warnings_as_errors = bool(params.get("warnings_as_errors", False))
    extra_flags = params.get("extra_flags") or []
    compiler_pref = str(params.get("compiler", "auto")).strip()
    global_match_mode = str(params.get("match_mode", "strip_trailing")).strip().lower()
    if global_match_mode not in ALLOWED_MATCH_MODES:
        raise ValueError(f"Unsupported match_mode '{global_match_mode}'")
    global_float_tol = params.get("float_tol")
    timeout_sec = float(params.get("timeout_sec", DEFAULT_RUN_TIMEOUT_SEC))
    compile_timeout_sec = float(params.get("compile_timeout_sec", DEFAULT_COMPILE_TIMEOUT_SEC))
    cpu_limit_sec = params.get("cpu_limit_sec")
    max_file_bytes = int(params.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
    max_output_bytes = int(params.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES))
    work_base_dir = params.get("work_base_dir")

    test_cases = _normalize_test_cases(params.get("test_cases"))
    code_sha256 = _sha256_text(str(code))

    with _sandbox_workdir(work_base_dir) as (run_dir, tmp_sub):
        comp = _prepare_and_compile(
            language=language,
            code=code,
            run_dir=run_dir,
            tmp_sub=tmp_sub,
            harness_code=harness_code,
            header_code=header_code,
            harness_mode=harness_mode,
            opt_level=opt_level,
            std=std,
            sanitizers=sanitizers,
            warnings_as_errors=warnings_as_errors,
            extra_flags=extra_flags,
            compiler_pref=compiler_pref,
            compile_timeout_sec=compile_timeout_sec,
            binary_stem="solution",
        )

        if not comp["compiled"]:
            payload = {
                "ok": not comp.get("toolchain_missing", False),
                "mode": "compile_and_verify",
                "timestamp_utc": _utc_now_iso(),
                "language": language,
                "code_sha256": code_sha256,
                "compiled": False,
                "toolchain_missing": bool(comp.get("toolchain_missing", False)),
                "error": comp.get("error") or "Compilation failed",
                "verified": False,
                "passed_count": 0,
                "total_count": len(test_cases),
                "pass_ratio": f"0/{len(test_cases)}",
                "timed_out": bool(comp.get("compile_timed_out", False)),
                "sanitizer_triggered": False,
                "sanitizer_summary": None,
                "compiler": comp.get("compiler"),
                "std": comp.get("std"),
                "opt_level": opt_level,
                "sanitizers_enabled": bool(sanitizers and language in ("c", "cpp")),
                "compile_command": comp.get("compile_command", []),
                "compile_time_ms": comp.get("compile_time_ms", 0.0),
                "compiler_stdout": comp.get("compiler_stdout", ""),
                "compiler_stderr": comp.get("compiler_stderr", ""),
                "compiler_diagnostics": comp.get("compiler_diagnostics", []),
                "error_count": comp.get("error_count", 1),
                "warning_count": comp.get("warning_count", 0),
                "cases": [],
            }
            return _attach_receipt(payload)

        run_env = _build_stripped_env(
            run_dir,
            tmp_sub,
            for_compiler=False,
            sanitizers=bool(sanitizers and language in ("c", "cpp")),
        )
        argv_base: list[str] = comp["run_argv_base"]

        case_results: list[dict[str, Any]] = []
        passed_count = 0
        any_timed_out = False
        any_sanitizer = False
        first_sanitizer_summary: str | None = None
        all_reaped = True

        for tc in test_cases:
            run_res = _run_sandboxed_process(
                argv_base + tc["args"],
                cwd=run_dir,
                env=run_env,
                stdin_text=tc["stdin"],
                timeout_sec=timeout_sec,
                cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                max_file_bytes=max_file_bytes,
                max_output_bytes=max_output_bytes,
            )
            all_reaped = all_reaped and bool(run_res["process_reaped"])
            san_rep = _parse_sanitizer_report(
                run_res["stderr"],
                run_res["exit_code"],
                run_res["signal_name"],
            )

            case_timed_out = bool(run_res["timed_out"])
            case_san = bool(san_rep["triggered"])
            if case_timed_out:
                any_timed_out = True
            if case_san:
                any_sanitizer = True
                if first_sanitizer_summary is None:
                    first_sanitizer_summary = san_rep.get("summary") or san_rep.get("error_type")

            failure_reason: str | None = None
            diff_text: str | None = None
            case_passed = True

            if case_timed_out:
                case_passed = False
                failure_reason = "timeout"
            elif run_res["cpu_limit_exceeded"]:
                case_passed = False
                failure_reason = "cpu_limit_exceeded"
            elif case_san:
                case_passed = False
                failure_reason = f"sanitizer:{san_rep['error_type']}"
            elif run_res["exit_code"] != tc["expected_exit_code"]:
                case_passed = False
                failure_reason = (
                    f"exit_code_{run_res['exit_code']}_expected_{tc['expected_exit_code']}"
                )
            elif tc["expected_stdout"] is not None:
                c_mode = str(tc.get("match_mode") or global_match_mode).strip().lower()
                c_tol = tc.get("float_tol") if tc.get("float_tol") is not None else global_float_tol
                matched, diff_text = _compare_outputs(
                    run_res["stdout"],
                    tc["expected_stdout"],
                    match_mode=c_mode,
                    float_tol=c_tol,
                )
                if not matched:
                    case_passed = False
                    failure_reason = "output_mismatch"

            if case_passed:
                passed_count += 1

            case_results.append({
                "name": tc["name"],
                "passed": case_passed,
                "failure_reason": failure_reason,
                "timed_out": case_timed_out,
                "cpu_limit_exceeded": bool(run_res["cpu_limit_exceeded"]),
                "exit_code": run_res["exit_code"],
                "signal_name": run_res["signal_name"],
                "elapsed_ms": run_res["elapsed_ms"],
                "pid": run_res["pid"],
                "process_reaped": run_res["process_reaped"],
                "stdout": run_res["stdout"],
                "stderr": run_res["stderr"],
                "stdout_truncated": run_res["stdout_truncated"],
                "stderr_truncated": run_res["stderr_truncated"],
                "expected_stdout": tc["expected_stdout"],
                "diff": diff_text,
                "sanitizer_triggered": case_san,
                "sanitizer_report": san_rep if case_san else None,
            })

        total_count = len(test_cases)
        verified = (passed_count == total_count) and (total_count > 0) and (not any_sanitizer) and (not any_timed_out)

        payload = {
            "ok": True,
            "mode": "compile_and_verify",
            "timestamp_utc": _utc_now_iso(),
            "language": language,
            "code_sha256": code_sha256,
            "compiled": True,
            "toolchain_missing": False,
            "verified": verified,
            "passed_count": passed_count,
            "total_count": total_count,
            "pass_ratio": f"{passed_count}/{total_count}",
            "timed_out": any_timed_out,
            "all_processes_reaped": all_reaped,
            "sanitizer_triggered": any_sanitizer,
            "sanitizer_summary": first_sanitizer_summary,
            "compiler": comp.get("compiler"),
            "std": comp.get("std"),
            "opt_level": opt_level,
            "sanitizers_enabled": bool(comp.get("sanitizers_enabled", False)),
            "compile_command": comp.get("compile_command", []),
            "compile_time_ms": comp.get("compile_time_ms", 0.0),
            "compiler_stdout": comp.get("compiler_stdout", ""),
            "compiler_stderr": comp.get("compiler_stderr", ""),
            "compiler_diagnostics": comp.get("compiler_diagnostics", []),
            "error_count": comp.get("error_count", 0),
            "warning_count": comp.get("warning_count", 0),
            "cases": case_results,
        }
        return _attach_receipt(payload)


# ---------------------------------------------------------------------------
# Component 3: Mode `microbenchmark_compare`
# ---------------------------------------------------------------------------
def _parse_strict_positive_float(raw: Any, name: str, *, allow_zero: bool = False) -> float:
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        val = float(raw.strip())
    else:
        raise ValueError(f"{name} must be a finite number, got {type(raw).__name__}")
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}, got {raw!r}")
    return val


def _parse_strict_nonbool_int(raw: Any, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    return raw


def microbenchmark_compare(params: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline vs. candidate runtime AFTER verifying exact output equivalence."""
    bench_t0 = time.monotonic()
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")

    default_lang = _normalize_language(params.get("language") or params.get("baseline_language"))
    baseline_lang = _normalize_language(params.get("baseline_language") or default_lang)
    candidate_lang = _normalize_language(params.get("candidate_language") or default_lang)

    baseline_code = params.get("baseline_code")
    if baseline_code is None:
        baseline_code = params.get("baseline", "")
    candidate_code = params.get("candidate_code")
    if candidate_code is None:
        candidate_code = params.get("candidate", "")

    harness_code = params.get("harness_code")
    baseline_harness = params.get("baseline_harness_code", harness_code)
    candidate_harness = params.get("candidate_harness_code", harness_code)
    header_code = params.get("header_code")
    harness_mode = str(params.get("harness_mode", "auto")).strip().lower()

    opt_level = _normalize_opt_level(params.get("opt_level") or params.get("optimization"), default="-O2")
    std = params.get("std")
    extra_flags = params.get("extra_flags") or []
    compiler_pref = str(params.get("compiler", "auto")).strip()
    verify_with_sanitizers = bool(params.get("verify_with_sanitizers", False))

    raw_warmup = params.get("warmup", 2)
    raw_repeats = params.get("repeats", 7)
    try:
        warmup = _parse_strict_nonbool_int(raw_warmup, "warmup")
        repeats = _parse_strict_nonbool_int(raw_repeats, "repeats")
    except ValueError as exc:
        return {"ok": False, "mode": "microbenchmark_compare", "error": str(exc)}
    if warmup < 0:
        return {"ok": False, "mode": "microbenchmark_compare", "error": f"warmup={warmup} must be >= 0"}
    if warmup > MAX_BENCHMARK_WARMUP:
        return {
            "ok": False,
            "mode": "microbenchmark_compare",
            "error": f"warmup={warmup} exceeds hard cap of {MAX_BENCHMARK_WARMUP}",
        }
    if repeats < 1:
        return {"ok": False, "mode": "microbenchmark_compare", "error": f"repeats={repeats} must be >= 1"}
    if repeats > MAX_BENCHMARK_REPEATS:
        return {
            "ok": False,
            "mode": "microbenchmark_compare",
            "error": f"repeats={repeats} exceeds hard cap of {MAX_BENCHMARK_REPEATS}",
        }

    interleave = bool(params.get("interleave", True))
    min_speedup_ratio = max(1.0, _parse_strict_positive_float(params.get("min_speedup_ratio", DEFAULT_MIN_SPEEDUP_RATIO), "min_speedup_ratio"))

    match_mode = str(params.get("match_mode", "exact")).strip().lower()
    if match_mode not in ALLOWED_MATCH_MODES:
        raise ValueError(f"Unsupported match_mode '{match_mode}'")
    float_tol = params.get("float_tol")

    timeout_sec = _parse_strict_positive_float(params.get("timeout_sec", 10.0), "timeout_sec")
    compile_timeout_sec = _parse_strict_positive_float(
        params.get("compile_timeout_sec", DEFAULT_COMPILE_TIMEOUT_SEC),
        "compile_timeout_sec",
    )
    max_total_sec = _parse_strict_positive_float(
        params.get("max_total_sec", DEFAULT_MAX_TOTAL_BENCHMARK_SEC),
        "max_total_sec",
    )
    if max_total_sec > HARD_CAP_MAX_TOTAL_BENCHMARK_SEC:
        return {
            "ok": False,
            "mode": "microbenchmark_compare",
            "error": f"max_total_sec={max_total_sec} exceeds hard cap of {HARD_CAP_MAX_TOTAL_BENCHMARK_SEC}",
        }
    bench_deadline = bench_t0 + max_total_sec

    def _remaining_budget() -> float:
        return bench_deadline - time.monotonic()

    cpu_limit_sec = params.get("cpu_limit_sec")
    max_file_bytes = int(params.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES))
    max_output_bytes = int(params.get("max_output_bytes", DEFAULT_MAX_OUTPUT_BYTES))
    work_base_dir = params.get("work_base_dir")

    bench_stdin = str(params.get("benchmark_stdin", params.get("stdin", "")))
    bench_args = list(params.get("benchmark_args", params.get("args") or []))
    if not all(isinstance(a, str) for a in bench_args):
        raise ValueError("benchmark_args/args must be a list of strings")
    expected_bench_stdout = params.get("expected_stdout")

    raw_eq_cases = params.get("equivalence_cases")
    if raw_eq_cases is None:
        raw_eq_cases = params.get("test_cases")
    eq_cases: list[dict[str, Any]] = []
    if raw_eq_cases:
        eq_cases = _normalize_test_cases(raw_eq_cases)

    baseline_sha256 = _sha256_text(str(baseline_code))
    candidate_sha256 = _sha256_text(str(candidate_code))

    def _reject_report(
        *,
        reason: str,
        baseline_comp: dict[str, Any] | None = None,
        candidate_comp: dict[str, Any] | None = None,
        eq_details: list[dict[str, Any]] | None = None,
        ok: bool = True,
        toolchain_missing: bool = False,
        timed_out: bool = False,
        sanitizer_triggered: bool = False,
    ) -> dict[str, Any]:
        return _attach_receipt({
            "ok": ok,
            "mode": "microbenchmark_compare",
            "timestamp_utc": _utc_now_iso(),
            "baseline_language": baseline_lang,
            "candidate_language": candidate_lang,
            "baseline_code_sha256": baseline_sha256,
            "candidate_code_sha256": candidate_sha256,
            "opt_level": opt_level,
            "warmup": warmup,
            "repeats": repeats,
            "toolchain_missing": toolchain_missing,
            "baseline_compiled": bool(baseline_comp and baseline_comp.get("compiled")),
            "candidate_compiled": bool(candidate_comp and candidate_comp.get("compiled")),
            "verified_equivalent": False,
            "verified_faster": False,
            "rejection_reason": reason,
            "timed_out": timed_out,
            "sanitizer_triggered": sanitizer_triggered,
            "baseline_median_ms": None,
            "candidate_median_ms": None,
            "baseline_mean_ms": None,
            "candidate_mean_ms": None,
            "baseline_min_ms": None,
            "candidate_min_ms": None,
            "baseline_p95_ms": None,
            "candidate_p95_ms": None,
            "p95_ms": {"baseline": None, "candidate": None},
            "speedup_ratio": None,
            "min_speedup_ratio": min_speedup_ratio,
            "baseline_samples_ms": [],
            "candidate_samples_ms": [],
            "equivalence_checks": eq_details or [],
            "baseline_compile": {
                "compiled": bool(baseline_comp and baseline_comp.get("compiled")),
                "compiler": baseline_comp.get("compiler") if baseline_comp else None,
                "compile_time_ms": baseline_comp.get("compile_time_ms", 0.0) if baseline_comp else 0.0,
                "compiler_diagnostics": baseline_comp.get("compiler_diagnostics", []) if baseline_comp else [],
                "compiler_stderr": baseline_comp.get("compiler_stderr", "") if baseline_comp else "",
            },
            "candidate_compile": {
                "compiled": bool(candidate_comp and candidate_comp.get("compiled")),
                "compiler": candidate_comp.get("compiler") if candidate_comp else None,
                "compile_time_ms": candidate_comp.get("compile_time_ms", 0.0) if candidate_comp else 0.0,
                "compiler_diagnostics": candidate_comp.get("compiler_diagnostics", []) if candidate_comp else [],
                "compiler_stderr": candidate_comp.get("compiler_stderr", "") if candidate_comp else "",
            },
        })

    with _sandbox_workdir(work_base_dir) as (run_dir, tmp_sub):
        # Compile baseline and candidate in separate subdirectories inside run_dir
        base_dir = run_dir / "baseline"
        cand_dir = run_dir / "candidate"
        base_dir.mkdir(mode=0o700)
        cand_dir.mkdir(mode=0o700)

        # Optional pre-check of candidate with ASan/UBSan before optimized timing
        if verify_with_sanitizers and candidate_lang in ("c", "cpp"):
            san_dir = run_dir / "candidate_san"
            san_dir.mkdir(mode=0o700)
            san_comp = _prepare_and_compile(
                language=candidate_lang,
                code=candidate_code,
                run_dir=san_dir,
                tmp_sub=tmp_sub,
                harness_code=candidate_harness,
                header_code=header_code,
                harness_mode=harness_mode,
                opt_level="-O1",
                std=std,
                sanitizers=True,
                extra_flags=extra_flags,
                compiler_pref=compiler_pref,
                compile_timeout_sec=compile_timeout_sec,
                binary_stem="candidate_san",
            )
            if not san_comp["compiled"]:
                return _reject_report(
                    reason="candidate_sanitizer_compile_failed",
                    candidate_comp=san_comp,
                    ok=not san_comp.get("toolchain_missing", False),
                    toolchain_missing=bool(san_comp.get("toolchain_missing", False)),
                )
            san_env = _build_stripped_env(san_dir, tmp_sub, for_compiler=False, sanitizers=True)
            check_inputs = [(c["stdin"], c["args"], c["name"]) for c in eq_cases] + [
                (bench_stdin, bench_args, "benchmark_input")
            ]
            for c_in, c_args, c_name in check_inputs:
                rem = _remaining_budget()
                if rem <= 0.05:
                    return _reject_report(
                        reason="benchmark_wall_clock_budget_exceeded",
                        candidate_comp=san_comp,
                        ok=False,
                        timed_out=True,
                    )
                sr = _run_sandboxed_process(
                    san_comp["run_argv_base"] + c_args,
                    cwd=san_dir,
                    env=san_env,
                    stdin_text=c_in,
                    timeout_sec=min(timeout_sec, rem),
                    cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                    max_file_bytes=max_file_bytes,
                    max_output_bytes=max_output_bytes,
                )
                srep = _parse_sanitizer_report(sr["stderr"], sr["exit_code"], sr["signal_name"])
                if sr["timed_out"] or srep["triggered"] or sr["exit_code"] != 0:
                    return _reject_report(
                        reason=f"candidate_sanitizer_failed_on_{c_name}",
                        candidate_comp=san_comp,
                        eq_details=[{
                            "name": c_name,
                            "passed": False,
                            "sanitizer_report": srep if srep["triggered"] else None,
                            "timed_out": sr["timed_out"],
                            "exit_code": sr["exit_code"],
                        }],
                        timed_out=bool(sr["timed_out"]),
                        sanitizer_triggered=bool(srep["triggered"]),
                    )

        rem = _remaining_budget()
        if rem <= 0.05:
            return _reject_report(reason="benchmark_wall_clock_budget_exceeded", ok=False, timed_out=True)
        baseline_comp = _prepare_and_compile(
            language=baseline_lang,
            code=baseline_code,
            run_dir=base_dir,
            tmp_sub=tmp_sub,
            harness_code=baseline_harness,
            header_code=header_code,
            harness_mode=harness_mode,
            opt_level=opt_level,
            std=std,
            sanitizers=False,
            extra_flags=extra_flags,
            compiler_pref=compiler_pref,
            compile_timeout_sec=min(compile_timeout_sec, rem),
            binary_stem="baseline",
        )
        if not baseline_comp["compiled"]:
            return _reject_report(
                reason="baseline_compile_failed",
                baseline_comp=baseline_comp,
                ok=not baseline_comp.get("toolchain_missing", False),
                toolchain_missing=bool(baseline_comp.get("toolchain_missing", False)),
                timed_out=bool(baseline_comp.get("compile_timed_out", False)),
            )

        rem = _remaining_budget()
        if rem <= 0.05:
            return _reject_report(
                reason="benchmark_wall_clock_budget_exceeded",
                baseline_comp=baseline_comp,
                ok=False,
                timed_out=True,
            )
        candidate_comp = _prepare_and_compile(
            language=candidate_lang,
            code=candidate_code,
            run_dir=cand_dir,
            tmp_sub=tmp_sub,
            harness_code=candidate_harness,
            header_code=header_code,
            harness_mode=harness_mode,
            opt_level=opt_level,
            std=std,
            sanitizers=False,
            extra_flags=extra_flags,
            compiler_pref=compiler_pref,
            compile_timeout_sec=min(compile_timeout_sec, rem),
            binary_stem="candidate",
        )
        if not candidate_comp["compiled"]:
            return _reject_report(
                reason="candidate_compile_failed",
                baseline_comp=baseline_comp,
                candidate_comp=candidate_comp,
                ok=not candidate_comp.get("toolchain_missing", False),
                toolchain_missing=bool(candidate_comp.get("toolchain_missing", False)),
                timed_out=bool(candidate_comp.get("compile_timed_out", False)),
            )

        base_env = _build_stripped_env(base_dir, tmp_sub, for_compiler=False, sanitizers=False)
        cand_env = _build_stripped_env(cand_dir, tmp_sub, for_compiler=False, sanitizers=False)
        base_argv: list[str] = baseline_comp["run_argv_base"]
        cand_argv: list[str] = candidate_comp["run_argv_base"]

        # ---- Phase 1: Strict Output Equivalence Gate (MUST PASS BEFORE BENCHMARKING) ----
        gate_cases = list(eq_cases)
        gate_cases.append({
            "name": "benchmark_input",
            "stdin": bench_stdin,
            "expected_stdout": str(expected_bench_stdout) if expected_bench_stdout is not None else None,
            "expected_exit_code": 0,
            "args": bench_args,
            "match_mode": match_mode,
            "float_tol": float_tol,
        })

        eq_checks: list[dict[str, Any]] = []
        reference_bench_stdout: str = ""

        for tc in gate_cases:
            rem = _remaining_budget()
            if rem <= 0.05:
                return _reject_report(
                    reason="benchmark_wall_clock_budget_exceeded",
                    baseline_comp=baseline_comp,
                    candidate_comp=candidate_comp,
                    eq_details=eq_checks,
                    ok=False,
                    timed_out=True,
                )
            b_run = _run_sandboxed_process(
                base_argv + tc["args"],
                cwd=base_dir,
                env=base_env,
                stdin_text=tc["stdin"],
                timeout_sec=min(timeout_sec, rem),
                cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                max_file_bytes=max_file_bytes,
                max_output_bytes=max_output_bytes,
            )
            rem = _remaining_budget()
            if rem <= 0.05:
                return _reject_report(
                    reason="benchmark_wall_clock_budget_exceeded",
                    baseline_comp=baseline_comp,
                    candidate_comp=candidate_comp,
                    eq_details=eq_checks,
                    ok=False,
                    timed_out=True,
                )
            c_run = _run_sandboxed_process(
                cand_argv + tc["args"],
                cwd=cand_dir,
                env=cand_env,
                stdin_text=tc["stdin"],
                timeout_sec=min(timeout_sec, rem),
                cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                max_file_bytes=max_file_bytes,
                max_output_bytes=max_output_bytes,
            )

            c_mode = str(tc.get("match_mode") or match_mode).strip().lower()
            c_tol = tc.get("float_tol") if tc.get("float_tol") is not None else float_tol

            if b_run["timed_out"] or b_run["exit_code"] != tc["expected_exit_code"]:
                eq_checks.append({
                    "name": tc["name"],
                    "passed": False,
                    "reason": "baseline_runtime_error_or_timeout",
                    "baseline_exit_code": b_run["exit_code"],
                    "baseline_timed_out": b_run["timed_out"],
                    "baseline_stderr": b_run["stderr"][:1000],
                })
                return _reject_report(
                    reason=f"baseline_failed_on_{tc['name']}",
                    baseline_comp=baseline_comp,
                    candidate_comp=candidate_comp,
                    eq_details=eq_checks,
                    timed_out=bool(b_run["timed_out"]),
                )

            if c_run["timed_out"] or c_run["exit_code"] != tc["expected_exit_code"]:
                san_c = _parse_sanitizer_report(c_run["stderr"], c_run["exit_code"], c_run["signal_name"])
                eq_checks.append({
                    "name": tc["name"],
                    "passed": False,
                    "reason": "candidate_runtime_error_or_timeout",
                    "candidate_exit_code": c_run["exit_code"],
                    "candidate_timed_out": c_run["timed_out"],
                    "candidate_signal": c_run["signal_name"],
                    "candidate_stderr": c_run["stderr"][:1000],
                })
                return _reject_report(
                    reason=f"candidate_failed_on_{tc['name']}",
                    baseline_comp=baseline_comp,
                    candidate_comp=candidate_comp,
                    eq_details=eq_checks,
                    timed_out=bool(c_run["timed_out"]),
                    sanitizer_triggered=bool(san_c["triggered"]),
                )

            if tc["expected_stdout"] is not None:
                b_exp_ok, b_exp_diff = _compare_outputs(
                    b_run["stdout"], tc["expected_stdout"], match_mode=c_mode, float_tol=c_tol
                )
                if not b_exp_ok:
                    eq_checks.append({
                        "name": tc["name"],
                        "passed": False,
                        "reason": "baseline_expected_stdout_mismatch",
                        "diff": b_exp_diff,
                    })
                    return _reject_report(
                        reason=f"baseline_output_mismatch_on_{tc['name']}",
                        baseline_comp=baseline_comp,
                        candidate_comp=candidate_comp,
                        eq_details=eq_checks,
                    )

            eq_ok, eq_diff = _compare_outputs(
                c_run["stdout"], b_run["stdout"], match_mode=c_mode, float_tol=c_tol
            )
            eq_checks.append({
                "name": tc["name"],
                "passed": eq_ok,
                "baseline_stdout_sha256": _sha256_text(b_run["stdout"]),
                "candidate_stdout_sha256": _sha256_text(c_run["stdout"]),
                "diff": eq_diff,
            })
            if not eq_ok:
                return _reject_report(
                    reason=f"output_mismatch_on_{tc['name']}",
                    baseline_comp=baseline_comp,
                    candidate_comp=candidate_comp,
                    eq_details=eq_checks,
                )

            if tc["name"] == "benchmark_input":
                reference_bench_stdout = b_run["stdout"]

        # ---- Phase 2: Warmup Runs ----
        for _ in range(warmup):
            for argv_x, cwd_x, env_x in ((base_argv, base_dir, base_env), (cand_argv, cand_dir, cand_env)):
                rem = _remaining_budget()
                if rem <= 0.05:
                    return _reject_report(
                        reason="benchmark_wall_clock_budget_exceeded",
                        baseline_comp=baseline_comp,
                        candidate_comp=candidate_comp,
                        eq_details=eq_checks,
                        ok=False,
                        timed_out=True,
                    )
                w_res = _run_sandboxed_process(
                    argv_x + bench_args,
                    cwd=cwd_x,
                    env=env_x,
                    stdin_text=bench_stdin,
                    timeout_sec=min(timeout_sec, rem),
                    cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                    max_file_bytes=max_file_bytes,
                    max_output_bytes=max_output_bytes,
                )
                if w_res["timed_out"] or w_res["exit_code"] != 0:
                    return _reject_report(
                        reason="warmup_runtime_failure_or_timeout",
                        baseline_comp=baseline_comp,
                        candidate_comp=candidate_comp,
                        eq_details=eq_checks,
                        timed_out=bool(w_res["timed_out"]),
                    )

        # ---- Phase 3: Interleaved Timed Repeats (with continuous output check!) ----
        baseline_samples: list[float] = []
        candidate_samples: list[float] = []

        for rep_idx in range(repeats):
            order = ("baseline", "candidate") if (not interleave or rep_idx % 2 == 0) else ("candidate", "baseline")
            for who in order:
                rem = _remaining_budget()
                if rem <= 0.05:
                    return _reject_report(
                        reason="benchmark_wall_clock_budget_exceeded",
                        baseline_comp=baseline_comp,
                        candidate_comp=candidate_comp,
                        eq_details=eq_checks,
                        ok=False,
                        timed_out=True,
                    )
                if who == "baseline":
                    r = _run_sandboxed_process(
                        base_argv + bench_args,
                        cwd=base_dir,
                        env=base_env,
                        stdin_text=bench_stdin,
                        timeout_sec=min(timeout_sec, rem),
                        cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                        max_file_bytes=max_file_bytes,
                        max_output_bytes=max_output_bytes,
                    )
                    if r["timed_out"] or r["exit_code"] != 0:
                        return _reject_report(
                            reason=f"baseline_timed_repeat_{rep_idx + 1}_failed",
                            baseline_comp=baseline_comp,
                            candidate_comp=candidate_comp,
                            eq_details=eq_checks,
                            timed_out=bool(r["timed_out"]),
                        )
                    ok_rep, diff_rep = _compare_outputs(
                        r["stdout"], reference_bench_stdout, match_mode=match_mode, float_tol=float_tol
                    )
                    if not ok_rep:
                        eq_checks.append({
                            "name": f"repeat_{rep_idx + 1}_baseline_nondeterminism",
                            "passed": False,
                            "diff": diff_rep,
                        })
                        return _reject_report(
                            reason="baseline_nondeterministic_output",
                            baseline_comp=baseline_comp,
                            candidate_comp=candidate_comp,
                            eq_details=eq_checks,
                        )
                    baseline_samples.append(r["elapsed_ms"])
                else:
                    r = _run_sandboxed_process(
                        cand_argv + bench_args,
                        cwd=cand_dir,
                        env=cand_env,
                        stdin_text=bench_stdin,
                        timeout_sec=min(timeout_sec, rem),
                        cpu_limit_sec=int(cpu_limit_sec) if cpu_limit_sec is not None else None,
                        max_file_bytes=max_file_bytes,
                        max_output_bytes=max_output_bytes,
                    )
                    if r["timed_out"] or r["exit_code"] != 0:
                        return _reject_report(
                            reason=f"candidate_timed_repeat_{rep_idx + 1}_failed",
                            baseline_comp=baseline_comp,
                            candidate_comp=candidate_comp,
                            eq_details=eq_checks,
                            timed_out=bool(r["timed_out"]),
                        )
                    ok_rep, diff_rep = _compare_outputs(
                        r["stdout"], reference_bench_stdout, match_mode=match_mode, float_tol=float_tol
                    )
                    if not ok_rep:
                        eq_checks.append({
                            "name": f"repeat_{rep_idx + 1}_candidate_nondeterminism",
                            "passed": False,
                            "diff": diff_rep,
                        })
                        return _reject_report(
                            reason="candidate_nondeterministic_output",
                            baseline_comp=baseline_comp,
                            candidate_comp=candidate_comp,
                            eq_details=eq_checks,
                        )
                    candidate_samples.append(r["elapsed_ms"])

        base_med = _percentile(baseline_samples, 50.0)
        cand_med = _percentile(candidate_samples, 50.0)
        base_p95 = _percentile(baseline_samples, 95.0)
        cand_p95 = _percentile(candidate_samples, 95.0)
        base_mean = sum(baseline_samples) / len(baseline_samples)
        cand_mean = sum(candidate_samples) / len(candidate_samples)
        base_min = min(baseline_samples)
        cand_min = min(candidate_samples)

        speedup_ratio = base_med / max(cand_med, 1e-9)
        p95_speedup_ratio = base_p95 / max(cand_p95, 1e-9)
        verified_faster = bool(
            cand_med < base_med and speedup_ratio >= min_speedup_ratio
        )

        payload = {
            "ok": True,
            "mode": "microbenchmark_compare",
            "timestamp_utc": _utc_now_iso(),
            "baseline_language": baseline_lang,
            "candidate_language": candidate_lang,
            "baseline_code_sha256": baseline_sha256,
            "candidate_code_sha256": candidate_sha256,
            "opt_level": opt_level,
            "warmup": warmup,
            "repeats": repeats,
            "interleaved": interleave,
            "toolchain_missing": False,
            "baseline_compiled": True,
            "candidate_compiled": True,
            "verified_equivalent": True,
            "verified_faster": verified_faster,
            "rejection_reason": None if verified_faster else "insufficient_speedup",
            "timed_out": False,
            "sanitizer_triggered": False,
            "baseline_median_ms": base_med,
            "candidate_median_ms": cand_med,
            "baseline_mean_ms": base_mean,
            "candidate_mean_ms": cand_mean,
            "baseline_min_ms": base_min,
            "candidate_min_ms": cand_min,
            "baseline_p95_ms": base_p95,
            "candidate_p95_ms": cand_p95,
            "p95_ms": {
                "baseline": base_p95,
                "candidate": cand_p95,
            },
            "speedup_ratio": speedup_ratio,
            "p95_speedup_ratio": p95_speedup_ratio,
            "min_speedup_ratio": min_speedup_ratio,
            "baseline_samples_ms": baseline_samples,
            "candidate_samples_ms": candidate_samples,
            "reference_stdout_sha256": _sha256_text(reference_bench_stdout),
            "equivalence_checks": eq_checks,
            "baseline_compile": {
                "compiled": True,
                "compiler": baseline_comp.get("compiler"),
                "std": baseline_comp.get("std"),
                "compile_time_ms": baseline_comp.get("compile_time_ms", 0.0),
                "compiler_diagnostics": baseline_comp.get("compiler_diagnostics", []),
                "warning_count": baseline_comp.get("warning_count", 0),
            },
            "candidate_compile": {
                "compiled": True,
                "compiler": candidate_comp.get("compiler"),
                "std": candidate_comp.get("std"),
                "compile_time_ms": candidate_comp.get("compile_time_ms", 0.0),
                "compiler_diagnostics": candidate_comp.get("compiler_diagnostics", []),
                "warning_count": candidate_comp.get("warning_count", 0),
            },
        }
        return _attach_receipt(payload)


# ---------------------------------------------------------------------------
# LocalAlphaEvolve Adapter Helper
# ---------------------------------------------------------------------------
def format_alpha_evolve_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """Convert a verifier or micro-benchmark result into LocalAlphaEvolve fitness metrics."""
    mode = result.get("mode")
    if mode == "microbenchmark_compare":
        passed = bool(result.get("ok") and result.get("verified_equivalent"))
        speedup = result.get("speedup_ratio")
        fitness = float(speedup) if (passed and isinstance(speedup, (int, float))) else -1e9
        return _to_json_safe({
            "passed": passed,
            "fitness": fitness,
            "verified_faster": bool(result.get("verified_faster")),
            "speedup_ratio": speedup,
            "baseline_median_ms": result.get("baseline_median_ms"),
            "candidate_median_ms": result.get("candidate_median_ms"),
            "receipt_sha256": result.get("receipt_sha256"),
        })
    if mode == "compile_and_verify":
        passed = bool(result.get("ok") and result.get("verified"))
        total = max(1, int(result.get("total_count") or 1))
        passed_cnt = int(result.get("passed_count") or 0)
        cases = result.get("cases") or []
        avg_ms = (
            sum(float(c.get("elapsed_ms") or 0.0) for c in cases) / max(1, len(cases))
            if cases
            else 0.0
        )
        fitness = (1000.0 / max(avg_ms, 0.01)) if passed else -1e6 * (1.0 - passed_cnt / total)
        return _to_json_safe({
            "passed": passed,
            "fitness": fitness,
            "passed_count": passed_cnt,
            "total_count": total,
            "avg_case_ms": avg_ms,
            "receipt_sha256": result.get("receipt_sha256"),
        })
    return {"passed": False, "fitness": -1e9, "error": f"Unsupported result mode: {mode}"}


# ---------------------------------------------------------------------------
# Tool Dispatchers (OpenAI Function-Calling + Direct Mode Entrypoint)
# ---------------------------------------------------------------------------
def tool_polyglot_compiler_verifier(mode: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Direct mode dispatcher returning JSON-safe structured verification reports."""
    try:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}

        m = str(mode or "").strip().lower()
        if m == "detect_toolchains":
            timeout = _parse_strict_positive_float(params.get("timeout_sec", 5.0), "timeout_sec")
            return _to_json_safe(detect_toolchains(timeout_sec=timeout))
        if m == "compile_and_verify":
            return _to_json_safe(compile_and_verify(params))
        if m == "microbenchmark_compare":
            return _to_json_safe(microbenchmark_compare(params))

        return {
            "ok": False,
            "error": (
                f"Unknown polyglot_compiler_verifier mode '{mode}'; expected one of: "
                "detect_toolchains, compile_and_verify, microbenchmark_compare"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_polyglot_compiler_verifier(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if raw_params is None:
                params: dict[str, Any] = {}
            elif not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            else:
                params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_polyglot_compiler_verifier(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tool #24: Polyglot Compiled Code Verifier & Micro-Benchmark Sandbox (C/C++/Python/Rust)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("detect", help="Detect installed C/C++/Python/Rust toolchains")

    p_verify = sub.add_parser("verify", help="Compile and verify a source file")
    p_verify.add_argument("--language", required=True, choices=["c", "cpp", "python", "rust"])
    p_verify.add_argument("--file", required=True, help="Path to source file")
    p_verify.add_argument("--sanitizers", action="store_true", help="Enable ASan + UBSan for C/C++")
    p_verify.add_argument("--opt-level", default="-O2")
    p_verify.add_argument("--work-base-dir", default=None)

    p_bench = sub.add_parser("bench", help="Micro-benchmark baseline vs. candidate source files")
    p_bench.add_argument("--language", required=True, choices=["c", "cpp", "python", "rust"])
    p_bench.add_argument("--baseline", required=True, help="Path to baseline source file")
    p_bench.add_argument("--candidate", required=True, help="Path to candidate source file")
    p_bench.add_argument("--stdin", default="")
    p_bench.add_argument("--warmup", type=int, default=2)
    p_bench.add_argument("--repeats", type=int, default=7)
    p_bench.add_argument("--work-base-dir", default=None)

    ns = parser.parse_args(argv)
    if ns.cmd == "detect":
        out = tool_polyglot_compiler_verifier("detect_toolchains", {})
    elif ns.cmd == "verify":
        code = Path(ns.file).read_text(encoding="utf-8")
        out = tool_polyglot_compiler_verifier(
            "compile_and_verify",
            {
                "language": ns.language,
                "code": code,
                "sanitizers": ns.sanitizers,
                "opt_level": ns.opt_level,
                "work_base_dir": ns.work_base_dir,
            },
        )
    elif ns.cmd == "bench":
        b_code = Path(ns.baseline).read_text(encoding="utf-8")
        c_code = Path(ns.candidate).read_text(encoding="utf-8")
        out = tool_polyglot_compiler_verifier(
            "microbenchmark_compare",
            {
                "language": ns.language,
                "baseline_code": b_code,
                "candidate_code": c_code,
                "stdin": ns.stdin,
                "warmup": ns.warmup,
                "repeats": ns.repeats,
                "work_base_dir": ns.work_base_dir,
            },
        )
    else:
        out = {"ok": False, "error": "Unsupported subcommand"}

    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
