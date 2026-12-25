#!/usr/bin/env python3
"""SWE-bench Best-of-N Reproduction-Test-First + Hybrid EB/EF Reranker + Fuzzy Fast-Apply Engine.

Zero-weight inference-time SWE-bench Verified lift engine for the ExoCore Deterministic Verification Suite
(pure Python standard library ONLY — zero third-party runtime dependencies, zero `shell=True`,
zero host `eval`/`exec`, strict isolated temp copies inside caller `work_base_dir` with guaranteed
cleanup on exit).

Implements five synergistic, empirically validated 2025-2026 zero-weight SWE lifts:
  1. Fuzzy-Anchored Fast-Apply Patch Merger (`fuzzy_apply_search_replace`):
       Strict 4-tier cascade:
         - Tier 1: Exact unique substring match;
         - Tier 2: Trailing-whitespace & CRLF normalized unique match;
         - Tier 3: Relative-indentation-rebased unique block match (automatically rebases
           replacement block indentation to target file indentation);
         - Tier 4: Unique high-similarity contiguous line-window anchor (`difflib.SequenceMatcher`
           >= `min_similarity` with strict uniqueness gap over runner-up so it never silently
           corrupts wrong code).
       Refuses ambiguous matches (`applied=False, error="ambiguous_match"`) and preserves
       exact pre/post SHA-256 digests.
  2. AST Canonical Patch Deduplication (`canonicalize_python_file`, `deduplicate_candidate_patches`):
       Canonicalizes patched Python files via `ast.parse` + `ast.unparse` (stripping comment,
       blank-line, quote, and formatting drift; immediately pruning syntax-broken candidates as
       `pruned_syntax_error`), collapses semantically equivalent patches into canonical clusters,
       and tracks exact `vote_count` and contributing `trajectory_ids`.
  3. Reproduction-Test-First Discrimination Gate (`validate_reproduction_tests`):
       Executes every candidate reproduction test in an isolated `python3 -B -P -s` subprocess
       against an isolated copy of the unpatched buggy `HEAD` repo. Enforces the anti-vacuity
       rule: keeps ONLY tests that genuinely FAIL on `HEAD` with a real assertion or runtime
       failure, rejecting tautological pass-on-HEAD tests and test syntax/import errors.
  4. Cross-Trajectory Test-Pass Matrix + Hybrid EB+EF Reranker (`HybridSweReranker.rerank`):
       Evaluates each surviving AST-deduplicated cluster in a fresh isolated repo copy against
       both the existing regression suite (hard elimination on ANY regression break) and every
       validated discriminating reproduction test (`repro_pass_matrix[cluster_id][test_id]`).
       Enforces strict Execution-Based Dominance (defeating the *Auditing the Winner* silent-failure
       trap even when an execution-free LLM critic scores a silent-failure patch at 0.99), then
       applies Hybrid EB + EF + cluster-vote tie-breaking among execution-clean survivors and
       emits a cryptographically verifiable SHA-256-sealed ranking receipt (`verify_rerank_receipt`).
  5. Selective Step-Level Gatekeeper (`SelectiveStepGatekeeper`, inspired by SWE-Verifier):
       Fast zero-weight heuristic/AST step verifier inspecting tool/bash/edit steps and flagging
       ONLY high-risk anomalous steps (<5% resample trigger rate on clean runs: syntax-broken
       writes, destructive test deletion, repeated identical failing edits, command loop stalls,
       destructive repo wipes) for targeted resampling.

Grounded in:
  - R2E-Gym (arXiv:2504.07164, +16.6 pp): Hybrid Execution-Based + Execution-Free reranking
  - Agentless (arXiv:2407.01489, +6.3 pp): AST-normalized patch deduplication & majority voting
  - CodeMonkeys (arXiv:2501.14723, +8.8 pp): Test-time reproduction-test scaling & voting
  - Trae (arXiv:2507.23370, +14.6 pp): Cross-trajectory test-pass matrix & candidate selection
  - Auditing the Winner (Dec 2026): Defeating high-EF silent-failure patches via discriminating tests
  - SWE-Verifier (arXiv:2610.30284): Selective step-level verification gating

Exports:
  - `fuzzy_apply_search_replace`, `fuzzy_apply_search_replace_blocks`,
    `fuzzy_apply_search_replace_file`, `parse_search_replace_blocks`
  - `canonicalize_python_file`, `deduplicate_candidate_patches`
  - `validate_reproduction_tests`
  - `HybridSweReranker`, `HybridSweRerankerConfig`, `verify_rerank_receipt`
  - `SelectiveStepGatekeeper`, `AgentStep`, `StepDecision`, `TrajectoryGateSummary`
  - `SWE_BON_RERANKER_TOOL_SCHEMA`, `tool_swe_bon_repro_reranker`, `run_swe_bon_repro_reranker`
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import difflib
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]


TOOL_NAME = "swe_bon_repro_reranker"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.swe_bon_repro_reranker.v1"

_DEFAULT_WORK_SUBDIR = ".swe_bon_repro_work"
_RESULT_SENTINEL = "__SWE_BON_RESULT_JSON__="

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".eggs",
    "dist",
    "build",
    ".idea",
    ".vscode",
    "site-packages",
    _DEFAULT_WORK_SUBDIR,
})

DEFAULT_MIN_SIMILARITY = 0.85
DEFAULT_MIN_RUNNER_UP_GAP = 0.05
DEFAULT_REPRO_TIMEOUT_SEC = 15.0
DEFAULT_REGRESSION_TIMEOUT_SEC = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 16_384
DEFAULT_MAX_FILE_BYTES = 32 * 1024 * 1024  # 32 MiB RLIMIT_FSIZE for isolated test children


# ---------------------------------------------------------------------------
# Dict-Accessible Frozen Record Mixin & Canonical Hashing / Sealing Utilities
# ---------------------------------------------------------------------------
class _RecordMixin:
    """Provides both attribute and mapping-style access plus JSON-clean `to_dict()`."""

    def to_dict(self) -> dict[str, Any]:
        return _to_json_clean(dataclasses.asdict(self))  # type: ignore[arg-type]

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


def _to_json_clean(obj: Any) -> Any:
    """Recursively converts dataclasses/Paths/tuples/sets to strict JSON-safe primitives."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_clean(dataclasses.asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_clean(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_clean(v) for v in obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted in canonical JSON: {obj!r}")
        return round(obj, 10)
    return obj


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    cleaned = _to_json_clean(dict(payload))
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _compute_receipt_sha256(payload: Mapping[str, Any]) -> str:
    filtered = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return _sha256_bytes(_canonical_json_bytes(filtered))


def _resolve_work_base_dir(work_base_dir: str | Path | None) -> tuple[Path, bool]:
    """Resolves the isolated work base directory (never defaulting to host `/tmp`).

    Returns `(resolved_path, created_parent_dir)`.
    """
    if work_base_dir is not None:
        base = Path(work_base_dir).resolve()
        created = not base.exists()
        base.mkdir(parents=True, exist_ok=True)
        return base, created
    # Default strictly inside the lab volume alongside this module — never Macintosh HD `/tmp`!
    lab_root = Path(__file__).resolve().parents[1]
    base = (lab_root / _DEFAULT_WORK_SUBDIR).resolve()
    created = not base.exists()
    base.mkdir(parents=True, exist_ok=True)
    return base, created


def _rmtree_force(path: Path) -> None:
    """Reliably removes a directory tree even if isolated subprocesses created read-only files."""
    if not path.exists():
        return

    def _on_exc(func: Any, fpath: str, _exc: Any) -> None:
        try:
            os.chmod(fpath, stat.S_IRWXU)
        except OSError:
            pass
        func(fpath)

    shutil.rmtree(path, onexc=_on_exc)


@contextlib.contextmanager
def _isolated_work_dir(
    work_base_dir: str | Path | None,
    prefix: str = "swe_bon_",
) -> Iterator[Path]:
    """Creates a strictly sandboxed temporary directory inside `work_base_dir` and cleans up on exit."""
    base, created_base = _resolve_work_base_dir(work_base_dir)
    raw_dir = tempfile.mkdtemp(prefix=prefix, dir=str(base))
    work_dir = Path(raw_dir).resolve()
    if not work_dir.is_relative_to(base):
        _rmtree_force(work_dir)
        raise RuntimeError(f"Isolated work dir escaped base dir: {work_dir} not under {base}")
    try:
        yield work_dir
    finally:
        _rmtree_force(work_dir)
        if created_base and work_base_dir is None:
            try:
                base.rmdir()
            except OSError:
                pass


def _normalize_rel_path(rel_path: str) -> str:
    """Validates and normalizes a repository-relative POSIX path (rejects traversal/absolute paths)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative file path must be a non-empty string")
    if "\x00" in rel_path:
        raise ValueError("Null byte not allowed in path")
    posix = rel_path.replace("\\", "/").strip()
    if posix.startswith("/") or re.match(r"^[A-Za-z]:", posix):
        raise ValueError(f"Absolute path not permitted inside repo patch: {rel_path!r}")
    parts = [p for p in posix.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal not permitted inside repo patch: {rel_path!r}")
    return "/".join(parts)


def _safe_join_under(root: Path, rel_path: str) -> Path:
    """Joins `rel_path` under `root` and verifies strict containment via `.resolve().is_relative_to`."""
    norm = _normalize_rel_path(rel_path)
    root_resolved = root.resolve()
    candidate = (root_resolved / norm).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes root directory: {rel_path!r}")
    return candidate


def _hash_repo_tree(repo_root: Path) -> str:
    """Computes a deterministic canonical SHA-256 fingerprint of all non-skipped files in `repo_root`."""
    root = repo_root.resolve()
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in DEFAULT_SKIP_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            rel = fpath.relative_to(root).as_posix()
            try:
                digest = _sha256_bytes(fpath.read_bytes())
            except OSError:
                continue
            entries.append((rel, digest))
    entries.sort()
    return _sha256_bytes(_canonical_json_bytes({"files": entries}))


def _copy_repo_isolated(src_repo: Path, dst_repo: Path, work_base: Path) -> None:
    """Copies `src_repo` into `dst_repo`, skipping cache/VCS dirs and `work_base` itself."""
    src_resolved = src_repo.resolve()
    base_resolved = work_base.resolve()
    extra_skip_top: set[str] = set()
    if base_resolved.is_relative_to(src_resolved) and base_resolved != src_resolved:
        rel_parts = base_resolved.relative_to(src_resolved).parts
        if rel_parts:
            extra_skip_top.add(rel_parts[0])

    def _ignore(cur_dir: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        cur_path = Path(cur_dir).resolve()
        for name in names:
            if name in DEFAULT_SKIP_DIRS:
                ignored.add(name)
            elif cur_path == src_resolved and name in extra_skip_top:
                ignored.add(name)
        return ignored

    shutil.copytree(src_resolved, dst_repo, ignore=_ignore, symlinks=False)


# ---------------------------------------------------------------------------
# Engine 1: Fuzzy-Anchored Fast-Apply Patch Merger
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FuzzyApplyResult(_RecordMixin):
    applied: bool
    tier: int
    tier_name: str
    similarity: float
    runner_up_similarity: float | None
    match_count: int
    matched_span: tuple[int, int] | None  # 1-based inclusive (start_line, end_line)
    pre_sha256: str
    post_sha256: str
    content: str
    error: str | None = None


@dataclass(frozen=True)
class MultiBlockApplyResult(_RecordMixin):
    applied: bool
    blocks_total: int
    blocks_applied: int
    pre_sha256: str
    post_sha256: str
    content: str
    block_results: tuple[FuzzyApplyResult, ...]
    error: str | None = None
    failed_block_index: int | None = None


@dataclass(frozen=True)
class SearchReplaceBlock(_RecordMixin):
    search: str
    replace: str
    file_path: str | None = None


def _split_lines_with_eols(text: str) -> list[tuple[str, str]]:
    """Splits text into bit-exact `(line_body, line_eol)` pairs."""
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    for raw in text.splitlines(keepends=True):
        if raw.endswith("\r\n"):
            pairs.append((raw[:-2], "\r\n"))
        elif raw.endswith("\n"):
            pairs.append((raw[:-1], "\n"))
        elif raw.endswith("\r"):
            pairs.append((raw[:-1], "\r"))
        else:
            pairs.append((raw, ""))
    return pairs


def _detect_dominant_eol(text: str) -> str:
    crlf_count = text.count("\r\n")
    lf_only_count = text.count("\n") - crlf_count
    if crlf_count > 0 and crlf_count >= lf_only_count:
        return "\r\n"
    return "\n"


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    """Finds all starting offsets (including overlapping) of `needle` in `haystack`."""
    if not needle:
        return []
    positions: list[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    return positions


def _char_span_to_line_span(text: str, start_idx: int, end_idx: int) -> tuple[int, int]:
    """Converts `[start_idx, end_idx)` character offsets into 1-based inclusive `(start_line, end_line)`."""
    start_line = text.count("\n", 0, start_idx) + 1
    effective_end = max(start_idx, end_idx - 1)
    end_line = text.count("\n", 0, effective_end) + 1
    return (start_line, max(start_line, end_line))


def _common_leading_indent(lines: Sequence[str]) -> str:
    """Computes the common leading whitespace prefix across all non-blank lines."""
    indents: list[str] = []
    for ln in lines:
        if ln.strip():
            ws_len = len(ln) - len(ln.lstrip(" \t"))
            indents.append(ln[:ws_len])
    if not indents:
        return ""
    prefix = indents[0]
    for ind in indents[1:]:
        max_len = min(len(prefix), len(ind))
        k = 0
        while k < max_len and prefix[k] == ind[k]:
            k += 1
        prefix = prefix[:k]
        if not prefix:
            break
    return prefix


def _dedent_lines(lines: Sequence[str]) -> tuple[list[str], str]:
    """Strips trailing spaces/tabs and removes the common leading indent across non-blank lines."""
    norm = [ln.rstrip(" \t") for ln in lines]
    base_indent = _common_leading_indent(norm)
    strip_len = len(base_indent)
    dedented = [
        "" if not ln.strip() else ln[strip_len:]
        for ln in norm
    ]
    return dedented, base_indent


def _rebase_replace_lines(
    replace_lines: Sequence[str],
    search_base_indent: str,
    target_base_indent: str,
) -> list[str]:
    """Rebases indentation of `replace_lines` from `search_base_indent` to `target_base_indent`.

    Preserves internal relative indentation (including intentional nested or outdented lines)
    and keeps blank lines free of spurious trailing spaces.
    """
    if not replace_lines:
        return []
    non_blank = [ln for ln in replace_lines if ln.strip()]
    if not non_blank:
        return ["" for _ in replace_lines]

    # Case A: Every non-blank replace line starts with `search_base_indent` (standard block edit)
    if all(ln.startswith(search_base_indent) for ln in non_blank):
        strip_len = len(search_base_indent)
        return [
            "" if not ln.strip() else (target_base_indent + ln[strip_len:])
            for ln in replace_lines
        ]

    # Case B: Same indent character (spaces or tabs) -> preserve exact signed delta shift
    all_spaces = (
        set(search_base_indent).issubset({" "})
        and set(target_base_indent).issubset({" "})
    )
    all_tabs = (
        set(search_base_indent).issubset({"\t"})
        and set(target_base_indent).issubset({"\t"})
    )
    if all_spaces or all_tabs:
        indent_char = "\t" if (all_tabs and (search_base_indent or target_base_indent)) else " "
        delta = len(target_base_indent) - len(search_base_indent)
        out: list[str] = []
        for ln in replace_lines:
            if not ln.strip():
                out.append("")
                continue
            body = ln.lstrip(indent_char)
            cur_len = len(ln) - len(body)
            new_len = max(0, cur_len + delta)
            out.append((indent_char * new_len) + body)
        return out

    # Case C: Mixed whitespace fallback -> strip replace common indent and apply target base indent
    rep_base = _common_leading_indent(replace_lines)
    strip_len = len(rep_base)
    return [
        "" if not ln.strip() else (target_base_indent + ln[strip_len:])
        for ln in replace_lines
    ]


def _rebuild_with_replaced_line_slice(
    content_pairs: Sequence[tuple[str, str]],
    start_idx: int,
    end_idx: int,
    new_lines: Sequence[str],
    file_eol: str,
    replace_ends_with_newline: bool,
) -> str:
    """Replaces `content_pairs[start_idx:end_idx]` with `new_lines`, preserving surrounding EOLs."""
    prefix_text = "".join(body + eol for body, eol in content_pairs[:start_idx])
    suffix_text = "".join(body + eol for body, eol in content_pairs[end_idx:])

    if not new_lines:
        return prefix_text + suffix_text

    # Preserve exact EOF no-newline behavior when replacing the final line(s)
    is_at_eof = end_idx == len(content_pairs)
    last_matched_eol = content_pairs[end_idx - 1][1] if end_idx > start_idx else file_eol
    if is_at_eof and last_matched_eol == "" and not replace_ends_with_newline:
        final_eol = ""
    else:
        final_eol = file_eol

    rebuilt_mid_parts: list[str] = []
    last_i = len(new_lines) - 1
    for idx, ln in enumerate(new_lines):
        eol = final_eol if idx == last_i else file_eol
        rebuilt_mid_parts.append(ln + eol)

    return prefix_text + "".join(rebuilt_mid_parts) + suffix_text


def _window_similarity(
    dedented_search: Sequence[str],
    dedented_search_joined: str,
    dedented_window: Sequence[str],
) -> float:
    """Computes hybrid block + line-aligned similarity for a candidate window.

    Blending SequenceMatcher on the joined block with length-weighted line-aligned similarity
    prevents single-line-shifted overlapping windows inside large blocks from scoring artificially
    close to the true alignment while remaining sensitive to genuine duplicate blocks.
    """
    window_joined = "\n".join(dedented_window)
    block_ratio = difflib.SequenceMatcher(None, dedented_search_joined, window_joined).ratio()
    if len(dedented_search) != len(dedented_window):
        return block_ratio

    total_weight = 0
    weighted_sum = 0.0
    for s_ln, w_ln in zip(dedented_search, dedented_window):
        weight = max(1, len(s_ln) + len(w_ln))
        total_weight += weight
        if s_ln == w_ln:
            weighted_sum += float(weight)
        else:
            weighted_sum += weight * difflib.SequenceMatcher(None, s_ln, w_ln).ratio()
    aligned_ratio = (weighted_sum / total_weight) if total_weight > 0 else block_ratio
    return 0.5 * block_ratio + 0.5 * aligned_ratio


def fuzzy_apply_search_replace(
    content: str,
    search_block: str,
    replace_block: str,
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_runner_up_gap: float = DEFAULT_MIN_RUNNER_UP_GAP,
    preserve_line_endings: bool = True,
) -> FuzzyApplyResult:
    """Applies a single SEARCH/REPLACE block via a strict 4-tier cascade.

    Cascade:
      - Tier 1: Exact unique substring match.
      - Tier 2: Trailing-whitespace & CRLF normalized unique match.
      - Tier 3: Relative-indentation-rebased unique block match (rebases `replace_block`).
      - Tier 4: Unique high-similarity contiguous line-window anchor (`SequenceMatcher` >=
        `min_similarity`, requiring a strict gap >= `min_runner_up_gap` over the runner-up).

    Refuses ambiguous matches (`applied=False, error="ambiguous_match"`) at every tier without
    falling through to fuzzier tiers, and always computes exact pre/post SHA-256 digests.
    """
    pre_sha = _sha256_text(content)
    if not search_block:
        return FuzzyApplyResult(
            applied=False,
            tier=0,
            tier_name="invalid",
            similarity=0.0,
            runner_up_similarity=None,
            match_count=0,
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="empty_search_block",
        )
    if not (0.0 < min_similarity <= 1.0):
        raise ValueError(f"min_similarity must be in (0, 1], got {min_similarity}")
    if not (0.0 <= min_runner_up_gap < 1.0):
        raise ValueError(f"min_runner_up_gap must be in [0, 1), got {min_runner_up_gap}")

    file_eol = _detect_dominant_eol(content) if preserve_line_endings else "\n"

    # ------------------------------------------------------------------
    # Tier 1: Exact unique substring match
    # ------------------------------------------------------------------
    exact_positions = _find_all_occurrences(content, search_block)
    if len(exact_positions) == 1:
        idx = exact_positions[0]
        new_content = content[:idx] + replace_block + content[idx + len(search_block):]
        span = _char_span_to_line_span(content, idx, idx + len(search_block))
        return FuzzyApplyResult(
            applied=True,
            tier=1,
            tier_name="exact",
            similarity=1.0,
            runner_up_similarity=None,
            match_count=1,
            matched_span=span,
            pre_sha256=pre_sha,
            post_sha256=_sha256_text(new_content),
            content=new_content,
            error=None,
        )
    if len(exact_positions) > 1:
        return FuzzyApplyResult(
            applied=False,
            tier=1,
            tier_name="exact",
            similarity=1.0,
            runner_up_similarity=1.0,
            match_count=len(exact_positions),
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="ambiguous_match",
        )

    # Prepare line representations for Tiers 2, 3, 4
    content_pairs = _split_lines_with_eols(content)
    content_bodies = [body for body, _ in content_pairs]
    n_lines = len(content_bodies)

    search_lf = search_block.replace("\r\n", "\n").replace("\r", "\n")
    replace_lf = replace_block.replace("\r\n", "\n").replace("\r", "\n")
    replace_ends_with_newline = replace_lf.endswith("\n")

    search_lines = search_lf.splitlines()
    replace_lines = replace_lf.splitlines()
    m_lines = len(search_lines)

    # ------------------------------------------------------------------
    # Tier 2: Trailing-whitespace & CRLF normalized unique match
    # ------------------------------------------------------------------
    norm_content_lines = [ln.rstrip(" \t") for ln in content_bodies]
    norm_search_lines = [ln.rstrip(" \t") for ln in search_lines]

    if m_lines > 0 and m_lines <= n_lines:
        tier2_starts = [
            i
            for i in range(n_lines - m_lines + 1)
            if norm_content_lines[i : i + m_lines] == norm_search_lines
        ]
        if len(tier2_starts) == 1:
            start_i = tier2_starts[0]
            new_content = _rebuild_with_replaced_line_slice(
                content_pairs,
                start_i,
                start_i + m_lines,
                replace_lines,
                file_eol,
                replace_ends_with_newline,
            )
            return FuzzyApplyResult(
                applied=True,
                tier=2,
                tier_name="whitespace_crlf_normalized",
                similarity=1.0,
                runner_up_similarity=None,
                match_count=1,
                matched_span=(start_i + 1, start_i + m_lines),
                pre_sha256=pre_sha,
                post_sha256=_sha256_text(new_content),
                content=new_content,
                error=None,
            )
        if len(tier2_starts) > 1:
            return FuzzyApplyResult(
                applied=False,
                tier=2,
                tier_name="whitespace_crlf_normalized",
                similarity=1.0,
                runner_up_similarity=1.0,
                match_count=len(tier2_starts),
                matched_span=None,
                pre_sha256=pre_sha,
                post_sha256=pre_sha,
                content=content,
                error="ambiguous_match",
            )

    # Also support inline CRLF-normalized substring matches (partial lines crossing CRLF)
    content_lf = content.replace("\r\n", "\n").replace("\r", "\n")
    lf_positions = _find_all_occurrences(content_lf, search_lf)
    if len(lf_positions) == 1:
        idx = lf_positions[0]
        replaced_lf = content_lf[:idx] + replace_lf + content_lf[idx + len(search_lf):]
        new_content = replaced_lf.replace("\n", file_eol) if file_eol != "\n" else replaced_lf
        span = _char_span_to_line_span(content_lf, idx, idx + len(search_lf))
        return FuzzyApplyResult(
            applied=True,
            tier=2,
            tier_name="whitespace_crlf_normalized",
            similarity=1.0,
            runner_up_similarity=None,
            match_count=1,
            matched_span=span,
            pre_sha256=pre_sha,
            post_sha256=_sha256_text(new_content),
            content=new_content,
            error=None,
        )
    if len(lf_positions) > 1:
        return FuzzyApplyResult(
            applied=False,
            tier=2,
            tier_name="whitespace_crlf_normalized",
            similarity=1.0,
            runner_up_similarity=1.0,
            match_count=len(lf_positions),
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="ambiguous_match",
        )

    # Guard: Tier 3 & Tier 4 require at least one non-blank search line
    if m_lines == 0 or not any(ln.strip() for ln in search_lines) or n_lines == 0:
        return FuzzyApplyResult(
            applied=False,
            tier=0,
            tier_name="no_match",
            similarity=0.0,
            runner_up_similarity=None,
            match_count=0,
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="no_match",
        )

    # ------------------------------------------------------------------
    # Tier 3: Relative-indentation-rebased unique block match
    # ------------------------------------------------------------------
    dedented_search, search_base_indent = _dedent_lines(search_lines)
    if m_lines <= n_lines:
        tier3_matches: list[tuple[int, str]] = []
        for i in range(n_lines - m_lines + 1):
            window = content_bodies[i : i + m_lines]
            dedented_win, win_base_indent = _dedent_lines(window)
            if dedented_win == dedented_search:
                tier3_matches.append((i, win_base_indent))

        if len(tier3_matches) == 1:
            start_i, target_base_indent = tier3_matches[0]
            rebased_replace = _rebase_replace_lines(
                replace_lines,
                search_base_indent=search_base_indent,
                target_base_indent=target_base_indent,
            )
            new_content = _rebuild_with_replaced_line_slice(
                content_pairs,
                start_i,
                start_i + m_lines,
                rebased_replace,
                file_eol,
                replace_ends_with_newline,
            )
            return FuzzyApplyResult(
                applied=True,
                tier=3,
                tier_name="relative_indent_rebased",
                similarity=1.0,
                runner_up_similarity=None,
                match_count=1,
                matched_span=(start_i + 1, start_i + m_lines),
                pre_sha256=pre_sha,
                post_sha256=_sha256_text(new_content),
                content=new_content,
                error=None,
            )
        if len(tier3_matches) > 1:
            return FuzzyApplyResult(
                applied=False,
                tier=3,
                tier_name="relative_indent_rebased",
                similarity=1.0,
                runner_up_similarity=1.0,
                match_count=len(tier3_matches),
                matched_span=None,
                pre_sha256=pre_sha,
                post_sha256=pre_sha,
                content=content,
                error="ambiguous_match",
            )

    # ------------------------------------------------------------------
    # Tier 4: Unique high-similarity contiguous line-window anchor
    # ------------------------------------------------------------------
    dedented_search_joined = "\n".join(dedented_search)
    max_len_delta = min(2, m_lines // 3) if m_lines >= 3 else 0
    candidate_lengths = sorted(
        {
            w
            for w in range(max(1, m_lines - max_len_delta), min(n_lines, m_lines + max_len_delta) + 1)
        }
    )

    scored_windows: list[tuple[float, int, int, str]] = []  # (score, start, end, base_indent)
    for w_len in candidate_lengths:
        for start_i in range(n_lines - w_len + 1):
            window = content_bodies[start_i : start_i + w_len]
            if not any(ln.strip() for ln in window):
                continue
            dedented_win, win_base_indent = _dedent_lines(window)
            # For variable-length windows, anchor boundary lines so extra unrelated lines aren't swallowed
            if w_len != m_lines:
                head_sim = difflib.SequenceMatcher(None, dedented_search[0], dedented_win[0]).ratio()
                tail_sim = difflib.SequenceMatcher(None, dedented_search[-1], dedented_win[-1]).ratio()
                if head_sim < 0.5 or tail_sim < 0.5:
                    continue
            score = _window_similarity(dedented_search, dedented_search_joined, dedented_win)
            scored_windows.append((score, start_i, start_i + w_len, win_base_indent))

    if not scored_windows:
        return FuzzyApplyResult(
            applied=False,
            tier=4,
            tier_name="fuzzy_window",
            similarity=0.0,
            runner_up_similarity=None,
            match_count=0,
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="no_match",
        )

    # Prefer higher score, then exact length match, then earlier start
    scored_windows.sort(key=lambda item: (-item[0], abs((item[2] - item[1]) - m_lines), item[1]))
    best_score, best_start, best_end, best_indent = scored_windows[0]

    # Identify strongest competing placement:
    #   1) Any disjoint (non-overlapping) window of any length, OR
    #   2) Any different start offset with the SAME length (catches repetitive/periodic blocks!).
    best_len = best_end - best_start
    competing_scores: list[float] = []
    for score, s_i, e_i, _ in scored_windows[1:]:
        is_disjoint = (e_i <= best_start) or (s_i >= best_end)
        is_same_len_shifted = ((e_i - s_i) == best_len) and (s_i != best_start)
        if is_disjoint or is_same_len_shifted:
            competing_scores.append(score)

    runner_up_score = max(competing_scores) if competing_scores else 0.0

    if best_score < min_similarity:
        return FuzzyApplyResult(
            applied=False,
            tier=4,
            tier_name="fuzzy_window",
            similarity=best_score,
            runner_up_similarity=runner_up_score if competing_scores else None,
            match_count=0,
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="no_match",
        )
    if competing_scores and (best_score - runner_up_score) < min_runner_up_gap:
        ambiguous_count = 1 + sum(
            1 for sc in competing_scores if (best_score - sc) < min_runner_up_gap
        )
        return FuzzyApplyResult(
            applied=False,
            tier=4,
            tier_name="fuzzy_window",
            similarity=best_score,
            runner_up_similarity=runner_up_score,
            match_count=ambiguous_count,
            matched_span=None,
            pre_sha256=pre_sha,
            post_sha256=pre_sha,
            content=content,
            error="ambiguous_match",
        )

    rebased_replace = _rebase_replace_lines(
        replace_lines,
        search_base_indent=search_base_indent,
        target_base_indent=best_indent,
    )
    new_content = _rebuild_with_replaced_line_slice(
        content_pairs,
        best_start,
        best_end,
        rebased_replace,
        file_eol,
        replace_ends_with_newline,
    )
    return FuzzyApplyResult(
        applied=True,
        tier=4,
        tier_name="fuzzy_window",
        similarity=best_score,
        runner_up_similarity=runner_up_score if competing_scores else None,
        match_count=1,
        matched_span=(best_start + 1, best_end),
        pre_sha256=pre_sha,
        post_sha256=_sha256_text(new_content),
        content=new_content,
        error=None,
    )


def fuzzy_apply_search_replace_blocks(
    content: str,
    blocks: Sequence[SearchReplaceBlock | Mapping[str, Any] | tuple[str, str]],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_runner_up_gap: float = DEFAULT_MIN_RUNNER_UP_GAP,
    preserve_line_endings: bool = True,
) -> MultiBlockApplyResult:
    """Atomically applies a sequence of SEARCH/REPLACE blocks (all-or-nothing)."""
    pre_sha = _sha256_text(content)
    working = content
    results: list[FuzzyApplyResult] = []
    for idx, raw_block in enumerate(blocks):
        if isinstance(raw_block, SearchReplaceBlock):
            search_str, replace_str = raw_block.search, raw_block.replace
        elif isinstance(raw_block, tuple) and len(raw_block) == 2:
            search_str, replace_str = str(raw_block[0]), str(raw_block[1])
        elif isinstance(raw_block, Mapping):
            search_str = str(raw_block.get("search", raw_block.get("search_block", "")))
            replace_str = str(raw_block.get("replace", raw_block.get("replace_block", "")))
        else:
            raise TypeError(f"Unsupported SEARCH/REPLACE block at index {idx}: {type(raw_block)!r}")

        res = fuzzy_apply_search_replace(
            working,
            search_str,
            replace_str,
            min_similarity=min_similarity,
            min_runner_up_gap=min_runner_up_gap,
            preserve_line_endings=preserve_line_endings,
        )
        results.append(res)
        if not res.applied:
            return MultiBlockApplyResult(
                applied=False,
                blocks_total=len(blocks),
                blocks_applied=idx,
                pre_sha256=pre_sha,
                post_sha256=pre_sha,
                content=content,
                block_results=tuple(results),
                error=res.error or "block_apply_failed",
                failed_block_index=idx,
            )
        working = res.content

    return MultiBlockApplyResult(
        applied=True,
        blocks_total=len(blocks),
        blocks_applied=len(blocks),
        pre_sha256=pre_sha,
        post_sha256=_sha256_text(working),
        content=working,
        block_results=tuple(results),
        error=None,
        failed_block_index=None,
    )


def fuzzy_apply_search_replace_file(
    file_path: str | Path,
    search_block: str,
    replace_block: str,
    *,
    repo_root: str | Path | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_runner_up_gap: float = DEFAULT_MIN_RUNNER_UP_GAP,
    dry_run: bool = False,
) -> FuzzyApplyResult:
    """Applies a SEARCH/REPLACE edit to a file on disk with optional repo_root containment check."""
    target = Path(file_path).resolve()
    if repo_root is not None:
        root_resolved = Path(repo_root).resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Target file {target} escapes repo_root {root_resolved}")
    original = target.read_text(encoding="utf-8")
    result = fuzzy_apply_search_replace(
        original,
        search_block,
        replace_block,
        min_similarity=min_similarity,
        min_runner_up_gap=min_runner_up_gap,
    )
    if result.applied and not dry_run:
        target.write_text(result.content, encoding="utf-8")
    return result


_SR_BLOCK_RE = re.compile(
    r"(?:(?:^|\n)(?:###\s*FILE:\s*|File:\s*)?(?P<header>[^\n<>=]+\.[A-Za-z0-9_]+)\n)?"
    r"<<<<<<<\s*SEARCH\r?\n(?P<search>.*?)\r?\n=======\r?\n(?P<replace>.*?)\r?\n>>>>>>>\s*REPLACE",
    flags=re.DOTALL,
)


def parse_search_replace_blocks(patch_text: str) -> list[SearchReplaceBlock]:
    """Parses standard `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` patch text."""
    blocks: list[SearchReplaceBlock] = []
    for match in _SR_BLOCK_RE.finditer(patch_text):
        header = match.group("header")
        file_path = _normalize_rel_path(header.strip()) if header and header.strip() else None
        blocks.append(
            SearchReplaceBlock(
                search=match.group("search"),
                replace=match.group("replace"),
                file_path=file_path,
            )
        )
    return blocks


# ---------------------------------------------------------------------------
# Engine 2: AST Canonical Patch Deduplication
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CanonicalPythonResult(_RecordMixin):
    ok: bool
    status: str  # "canonicalized" | "pruned_syntax_error"
    canonical_source: str
    canonical_sha256: str
    raw_sha256: str
    error: str | None = None
    lineno: int | None = None


@dataclass(frozen=True)
class CandidatePatch(_RecordMixin):
    trajectory_id: str
    files: dict[str, str] = field(default_factory=dict)
    search_replace_edits: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    ef_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrunedCandidate(_RecordMixin):
    trajectory_id: str
    status: str  # "pruned_syntax_error" | "pruned_apply_error" | "pruned_empty_patch"
    file_path: str | None
    error: str
    lineno: int | None = None


@dataclass(frozen=True)
class PatchCluster(_RecordMixin):
    cluster_id: str
    canonical_sha256: str
    vote_count: int
    trajectory_ids: tuple[str, ...]
    representative_trajectory_id: str
    files: dict[str, str]
    canonical_files: dict[str, str]
    ef_scores: dict[str, float]
    ef_score_mean: float
    ef_score_max: float
    modified_paths: tuple[str, ...]


@dataclass(frozen=True)
class DeduplicationResult(_RecordMixin):
    total_candidates: int
    valid_candidates: int
    pruned_count: int
    cluster_count: int
    clusters: tuple[PatchCluster, ...]
    pruned_candidates: tuple[PrunedCandidate, ...]
    receipt_sha256: str


class _DocstringStripper(ast.NodeTransformer):
    """Optionally strips module/class/function docstrings for docstring-invariant canonicalization."""

    def _strip_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            if len(body) > 1:
                return body[1:]
            return [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node


def canonicalize_python_file(
    source: str,
    *,
    strip_docstrings: bool = False,
    filename: str = "<candidate>",
) -> CanonicalPythonResult:
    """Canonicalizes Python source using `ast.parse` + `ast.unparse`.

    Strips comments, blank lines, quote/formatting drift, and whitespace variations while
    immediately rejecting syntax-broken sources as `pruned_syntax_error`.
    """
    raw_sha = _sha256_text(source)
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError) as exc:
        return CanonicalPythonResult(
            ok=False,
            status="pruned_syntax_error",
            canonical_source="",
            canonical_sha256="",
            raw_sha256=raw_sha,
            error=f"{type(exc).__name__}: {exc}",
            lineno=getattr(exc, "lineno", None),
        )

    if strip_docstrings:
        tree = _DocstringStripper().visit(tree)
        ast.fix_missing_locations(tree)

    canonical_source = ast.unparse(tree)
    return CanonicalPythonResult(
        ok=True,
        status="canonicalized",
        canonical_source=canonical_source,
        canonical_sha256=_sha256_text(canonical_source),
        raw_sha256=raw_sha,
        error=None,
        lineno=None,
    )


def _coerce_candidate(item: CandidatePatch | Mapping[str, Any], index: int) -> CandidatePatch:
    if isinstance(item, CandidatePatch):
        return item
    if isinstance(item, Mapping):
        traj_id = str(item.get("trajectory_id") or f"traj_{index}")
        files_raw = item.get("files") or {}
        files = {str(k): str(v) for k, v in dict(files_raw).items()}
        sr_raw = item.get("search_replace_edits") or {}
        sr_edits: dict[str, list[dict[str, str]]] = {}
        for fpath, blks in dict(sr_raw).items():
            norm_blks: list[dict[str, str]] = []
            for blk in blks:
                if isinstance(blk, SearchReplaceBlock):
                    norm_blks.append({"search": blk.search, "replace": blk.replace})
                elif isinstance(blk, tuple) and len(blk) == 2:
                    norm_blks.append({"search": str(blk[0]), "replace": str(blk[1])})
                elif isinstance(blk, Mapping):
                    norm_blks.append({
                        "search": str(blk.get("search", blk.get("search_block", ""))),
                        "replace": str(blk.get("replace", blk.get("replace_block", ""))),
                    })
                else:
                    raise TypeError(f"Unsupported edit entry for {fpath!r}: {type(blk)!r}")
            sr_edits[str(fpath)] = norm_blks
        ef_raw = item.get("ef_score")
        ef_val = float(ef_raw) if ef_raw is not None else None
        meta = dict(item.get("metadata") or {})
        return CandidatePatch(
            trajectory_id=traj_id,
            files=files,
            search_replace_edits=sr_edits,
            ef_score=ef_val,
            metadata=meta,
        )
    raise TypeError(f"Candidate at index {index} must be CandidatePatch or dict, got {type(item)!r}")


def _clamp_score(val: float | None, default: float = 0.5) -> float:
    if val is None:
        return default
    if not math.isfinite(val):
        raise ValueError(f"Score must be finite, got {val!r}")
    return max(0.0, min(1.0, float(val)))


def deduplicate_candidate_patches(
    candidates: Sequence[CandidatePatch | Mapping[str, Any]],
    *,
    repo_root: str | Path | None = None,
    base_files: Mapping[str, str] | None = None,
    strip_docstrings: bool = False,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_runner_up_gap: float = DEFAULT_MIN_RUNNER_UP_GAP,
) -> DeduplicationResult:
    """AST-canonicalizes and deduplicates candidate patches into semantic clusters.

    - Supports candidates specifying full patched `files` and/or `search_replace_edits`
      (resolved against `base_files` or `repo_root` via `fuzzy_apply_search_replace_blocks`).
    - Immediately prunes syntax-broken Python candidates as `pruned_syntax_error`.
    - Groups semantically identical candidate patches into canonical clusters while preserving
      exact `vote_count`, contributing `trajectory_ids`, and `ef_scores`.
    """
    resolved_repo = Path(repo_root).resolve() if repo_root is not None else None
    normalized_base: dict[str, str] = {}
    if base_files:
        for k, v in base_files.items():
            normalized_base[_normalize_rel_path(k)] = v

    pruned: list[PrunedCandidate] = []
    # cluster_sha -> accumulator
    cluster_buckets: dict[str, dict[str, Any]] = {}
    valid_count = 0

    for idx, raw_cand in enumerate(candidates):
        cand = _coerce_candidate(raw_cand, idx)
        materialized_files: dict[str, str] = {}
        apply_failed = False

        # 1. Normalize direct patched file contents
        try:
            for rel_p, text in cand.files.items():
                materialized_files[_normalize_rel_path(rel_p)] = text
        except ValueError as exc:
            pruned.append(
                PrunedCandidate(
                    trajectory_id=cand.trajectory_id,
                    status="pruned_apply_error",
                    file_path=None,
                    error=str(exc),
                )
            )
            continue

        # 2. Apply any search_replace_edits against base_files / repo_root
        for rel_p, blks in cand.search_replace_edits.items():
            try:
                norm_p = _normalize_rel_path(rel_p)
            except ValueError as exc:
                pruned.append(
                    PrunedCandidate(
                        trajectory_id=cand.trajectory_id,
                        status="pruned_apply_error",
                        file_path=rel_p,
                        error=str(exc),
                    )
                )
                apply_failed = True
                break

            if norm_p in materialized_files:
                base_src = materialized_files[norm_p]
            elif norm_p in normalized_base:
                base_src = normalized_base[norm_p]
            elif resolved_repo is not None:
                disk_path = _safe_join_under(resolved_repo, norm_p)
                if not disk_path.is_file():
                    pruned.append(
                        PrunedCandidate(
                            trajectory_id=cand.trajectory_id,
                            status="pruned_apply_error",
                            file_path=norm_p,
                            error=f"base_file_missing: {norm_p}",
                        )
                    )
                    apply_failed = True
                    break
                base_src = disk_path.read_text(encoding="utf-8")
            else:
                pruned.append(
                    PrunedCandidate(
                        trajectory_id=cand.trajectory_id,
                        status="pruned_apply_error",
                        file_path=norm_p,
                        error=f"no_base_source_for_search_replace: {norm_p}",
                    )
                )
                apply_failed = True
                break

            apply_res = fuzzy_apply_search_replace_blocks(
                base_src,
                blks,
                min_similarity=min_similarity,
                min_runner_up_gap=min_runner_up_gap,
            )
            if not apply_res.applied:
                pruned.append(
                    PrunedCandidate(
                        trajectory_id=cand.trajectory_id,
                        status="pruned_apply_error",
                        file_path=norm_p,
                        error=f"{apply_res.error} (block {apply_res.failed_block_index})",
                    )
                )
                apply_failed = True
                break
            materialized_files[norm_p] = apply_res.content

        if apply_failed:
            continue

        if not materialized_files:
            pruned.append(
                PrunedCandidate(
                    trajectory_id=cand.trajectory_id,
                    status="pruned_empty_patch",
                    file_path=None,
                    error="candidate_has_no_modified_files",
                )
            )
            continue

        # 3. AST-canonicalize every Python file (and normalize non-Python files)
        canonical_files: dict[str, str] = {}
        file_digests: list[dict[str, str]] = []
        syntax_failed = False
        for norm_p in sorted(materialized_files.keys()):
            src_text = materialized_files[norm_p]
            if norm_p.endswith((".py", ".pyi")):
                canon = canonicalize_python_file(
                    src_text,
                    strip_docstrings=strip_docstrings,
                    filename=norm_p,
                )
                if not canon.ok:
                    pruned.append(
                        PrunedCandidate(
                            trajectory_id=cand.trajectory_id,
                            status="pruned_syntax_error",
                            file_path=norm_p,
                            error=canon.error or "syntax_error",
                            lineno=canon.lineno,
                        )
                    )
                    syntax_failed = True
                    break
                canonical_files[norm_p] = canon.canonical_source
                file_digests.append({"path": norm_p, "canonical_sha256": canon.canonical_sha256})
            elif norm_p.endswith(".json"):
                try:
                    parsed_json = json.loads(src_text)
                    norm_json = json.dumps(parsed_json, sort_keys=True, separators=(",", ":"))
                except json.JSONDecodeError:
                    norm_json = src_text.replace("\r\n", "\n").replace("\r", "\n")
                canonical_files[norm_p] = norm_json
                file_digests.append({"path": norm_p, "canonical_sha256": _sha256_text(norm_json)})
            else:
                norm_txt = "\n".join(
                    ln.rstrip(" \t")
                    for ln in src_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
                )
                canonical_files[norm_p] = norm_txt
                file_digests.append({"path": norm_p, "canonical_sha256": _sha256_text(norm_txt)})

        if syntax_failed:
            continue

        cluster_sha = _sha256_bytes(_canonical_json_bytes({"files": file_digests}))
        ef_val = _clamp_score(cand.ef_score, default=0.5)
        valid_count += 1

        bucket = cluster_buckets.get(cluster_sha)
        if bucket is None:
            cluster_buckets[cluster_sha] = {
                "cluster_id": f"cluster_{cluster_sha[:12]}",
                "canonical_sha256": cluster_sha,
                "trajectory_ids": [cand.trajectory_id],
                "ef_scores": {cand.trajectory_id: ef_val},
                "ef_score_values": [ef_val],
                "rep_traj_id": cand.trajectory_id,
                "rep_ef": ef_val,
                "files": dict(materialized_files),
                "canonical_files": dict(canonical_files),
            }
        else:
            bucket["trajectory_ids"].append(cand.trajectory_id)
            bucket["ef_scores"][cand.trajectory_id] = ef_val
            bucket["ef_score_values"].append(ef_val)
            # Choose representative with higher EF score (deterministic tie-break on trajectory_id)
            if (ef_val > bucket["rep_ef"]) or (
                ef_val == bucket["rep_ef"] and cand.trajectory_id < bucket["rep_traj_id"]
            ):
                bucket["rep_traj_id"] = cand.trajectory_id
                bucket["rep_ef"] = ef_val
                bucket["files"] = dict(materialized_files)

    clusters_list: list[PatchCluster] = []
    for bucket in cluster_buckets.values():
        scores = bucket["ef_score_values"]
        mean_ef = sum(scores) / len(scores)
        max_ef = max(scores)
        clusters_list.append(
            PatchCluster(
                cluster_id=bucket["cluster_id"],
                canonical_sha256=bucket["canonical_sha256"],
                vote_count=len(bucket["trajectory_ids"]),
                trajectory_ids=tuple(bucket["trajectory_ids"]),
                representative_trajectory_id=bucket["rep_traj_id"],
                files=bucket["files"],
                canonical_files=bucket["canonical_files"],
                ef_scores=dict(bucket["ef_scores"]),
                ef_score_mean=mean_ef,
                ef_score_max=max_ef,
                modified_paths=tuple(sorted(bucket["files"].keys())),
            )
        )

    clusters_list.sort(key=lambda c: (-c.vote_count, -c.ef_score_max, c.cluster_id))

    receipt_payload = {
        "total_candidates": len(candidates),
        "valid_candidates": valid_count,
        "pruned_count": len(pruned),
        "cluster_count": len(clusters_list),
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "canonical_sha256": c.canonical_sha256,
                "vote_count": c.vote_count,
                "trajectory_ids": list(c.trajectory_ids),
            }
            for c in clusters_list
        ],
        "pruned_candidates": [p.to_dict() for p in pruned],
    }

    return DeduplicationResult(
        total_candidates=len(candidates),
        valid_candidates=valid_count,
        pruned_count=len(pruned),
        cluster_count=len(clusters_list),
        clusters=tuple(clusters_list),
        pruned_candidates=tuple(pruned),
        receipt_sha256=_compute_receipt_sha256(receipt_payload),
    )


# ---------------------------------------------------------------------------
# Isolated Subprocess Test Runner (`python3 -B -P -s`, zero shell=True)
# ---------------------------------------------------------------------------
_ISOLATED_TEST_RUNNER_SHIM = textwrap.dedent('''\
    import ast
    import importlib.util
    import inspect
    import json
    import os
    import sys
    import tempfile
    import traceback
    import unittest
    from pathlib import Path

    SENTINEL = "__SWE_BON_RESULT_JSON__="
    sys.dont_write_bytecode = True


    def _last_non_frozen_frame_file(tb, runner_path: Path):
        last_file = None
        cur = tb
        while cur is not None:
            fname = cur.tb_frame.f_code.co_filename
            if fname and not fname.startswith("<frozen"):
                try:
                    resolved = Path(fname).resolve()
                except OSError:
                    resolved = None
                if resolved is not None and resolved != runner_path:
                    last_file = resolved
            cur = cur.tb_next
        return last_file


    def _emit(payload: dict, exit_code: int) -> None:
        sys.stdout.write("\\n" + SENTINEL + json.dumps(payload, sort_keys=True) + "\\n")
        sys.stdout.flush()
        raise SystemExit(exit_code)


    def main() -> None:
        runner_path = Path(__file__).resolve()
        target_path = Path(sys.argv[1]).resolve()
        tmp_root = Path(sys.argv[2]).resolve()

        # 1. Syntax pre-check of test file itself
        try:
            source = target_path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(target_path))
        except (SyntaxError, ValueError) as exc:
            _emit(
                {
                    "outcome": "test_syntax_error",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "origin_in_test_file": True,
                    "tests_run": 0,
                    "tests_passed": 0,
                    "tests_failed": 0,
                    "tests_errored": 1,
                    "tests_skipped": 0,
                    "traceback_tail": traceback.format_exc()[-4000:],
                },
                1,
            )

        # 2. Load and execute test module via importlib
        spec = importlib.util.spec_from_file_location("_swe_isolated_test_mod", str(target_path))
        if spec is None or spec.loader is None:
            _emit(
                {
                    "outcome": "test_import_error",
                    "exception_type": "ImportError",
                    "exception_message": f"Cannot build module spec for {target_path}",
                    "origin_in_test_file": True,
                    "tests_run": 0,
                    "tests_passed": 0,
                    "tests_failed": 0,
                    "tests_errored": 1,
                    "tests_skipped": 0,
                    "traceback_tail": "",
                },
                1,
            )

        mod = importlib.util.module_from_spec(spec)
        sys.modules["_swe_isolated_test_mod"] = mod

        try:
            spec.loader.exec_module(mod)
        except SystemExit as exc:
            code = exc.code
            if code in (0, None):
                _emit(
                    {
                        "outcome": "passed",
                        "exception_type": None,
                        "exception_message": None,
                        "origin_in_test_file": False,
                        "tests_run": 1,
                        "tests_passed": 1,
                        "tests_failed": 0,
                        "tests_errored": 0,
                        "tests_skipped": 0,
                        "traceback_tail": "",
                    },
                    0,
                )
            _emit(
                {
                    "outcome": "failed",
                    "exception_type": "SystemExit",
                    "exception_message": f"Exited with code {code!r}",
                    "origin_in_test_file": True,
                    "tests_run": 1,
                    "tests_passed": 0,
                    "tests_failed": 1,
                    "tests_errored": 0,
                    "tests_skipped": 0,
                    "traceback_tail": traceback.format_exc()[-4000:],
                },
                1,
            )
        except BaseException as exc:
            last_file = _last_non_frozen_frame_file(exc.__traceback__, runner_path)
            origin_in_test = (last_file == target_path)
            if isinstance(exc, (SyntaxError, IndentationError, TabError)):
                err_file = None
                if getattr(exc, "filename", None):
                    try:
                        err_file = Path(exc.filename).resolve()
                    except OSError:
                        err_file = None
                in_test = origin_in_test or (err_file == target_path)
                outcome = "test_syntax_error" if in_test else "failed"
            elif isinstance(exc, (ImportError, ModuleNotFoundError)):
                outcome = "test_import_error" if origin_in_test else "failed"
            else:
                outcome = "failed"
            _emit(
                {
                    "outcome": outcome,
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "origin_in_test_file": origin_in_test,
                    "tests_run": 1,
                    "tests_passed": 0,
                    "tests_failed": 1 if outcome == "failed" else 0,
                    "tests_errored": 0 if outcome == "failed" else 1,
                    "tests_skipped": 0,
                    "traceback_tail": traceback.format_exc()[-4000:],
                },
                1,
            )

        # 3. Discover and execute unittest.TestCase subclasses + standalone test_* functions
        tests_run = 0
        tests_passed = 0
        tests_failed = 0
        tests_errored = 0
        tests_skipped = 0
        test_import_errors = 0
        test_syntax_errors = 0
        first_exc_type = None
        first_exc_msg = None
        first_origin_in_test = False
        first_tb = ""

        # 3a. unittest.TestCase subclasses defined in this module
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for _name, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
                if getattr(obj, "__module__", None) == mod.__name__:
                    suite.addTests(loader.loadTestsFromTestCase(obj))

        if suite.countTestCases() > 0:
            class _CapturingResult(unittest.TestResult):
                def __init__(self):
                    super().__init__()
                    self.records = []

                def addSuccess(self, test):
                    super().addSuccess(test)
                    self.records.append(("passed", None, None, False, ""))

                def addSkip(self, test, reason):
                    super().addSkip(test, reason)
                    self.records.append(("skipped", "SkipTest", str(reason), False, ""))

                def addFailure(self, test, err):
                    super().addFailure(test, err)
                    etype, eval_, etb = err
                    last_f = _last_non_frozen_frame_file(etb, runner_path)
                    tb_str = "".join(traceback.format_exception(etype, eval_, etb))[-4000:]
                    self.records.append(("failed", etype.__name__, str(eval_), last_f == target_path, tb_str))

                def addError(self, test, err):
                    super().addError(test, err)
                    etype, eval_, etb = err
                    last_f = _last_non_frozen_frame_file(etb, runner_path)
                    in_test = (last_f == target_path)
                    tb_str = "".join(traceback.format_exception(etype, eval_, etb))[-4000:]
                    if issubclass(etype, (SyntaxError, IndentationError, TabError)) and in_test:
                        kind = "test_syntax_error"
                    elif issubclass(etype, (ImportError, ModuleNotFoundError)) and in_test:
                        kind = "test_import_error"
                    else:
                        kind = "failed"
                    self.records.append((kind, etype.__name__, str(eval_), in_test, tb_str))

            ut_res = _CapturingResult()
            suite.run(ut_res)
            for kind, etype, emsg, in_test, tb_str in ut_res.records:
                tests_run += 1
                if kind == "passed":
                    tests_passed += 1
                elif kind == "skipped":
                    tests_skipped += 1
                elif kind == "test_syntax_error":
                    test_syntax_errors += 1
                    tests_errored += 1
                    if first_exc_type is None:
                        first_exc_type, first_exc_msg, first_origin_in_test, first_tb = etype, emsg, in_test, tb_str
                elif kind == "test_import_error":
                    test_import_errors += 1
                    tests_errored += 1
                    if first_exc_type is None:
                        first_exc_type, first_exc_msg, first_origin_in_test, first_tb = etype, emsg, in_test, tb_str
                else:
                    tests_failed += 1
                    if first_exc_type is None:
                        first_exc_type, first_exc_msg, first_origin_in_test, first_tb = etype, emsg, in_test, tb_str

        # 3b. Top-level standalone test_* functions
        standalone_funcs = []
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("test_") and getattr(obj, "__module__", None) == mod.__name__:
                standalone_funcs.append((name, obj))
        standalone_funcs.sort(key=lambda kv: kv[1].__code__.co_firstlineno)

        for fname, fn in standalone_funcs:
            tests_run += 1
            sig = inspect.signature(fn)
            kwargs = {}
            call_supported = True
            for pname, param in sig.parameters.items():
                if param.default is inspect.Parameter.empty and param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    if pname == "tmp_path":
                        fn_tmp = Path(tempfile.mkdtemp(prefix=f"{fname}_", dir=str(tmp_root)))
                        kwargs["tmp_path"] = fn_tmp
                    else:
                        call_supported = False
                        break
            if not call_supported:
                tests_skipped += 1
                continue

            try:
                fn(**kwargs)
                tests_passed += 1
            except unittest.SkipTest as exc:
                tests_skipped += 1
                if first_exc_type is None:
                    first_exc_type, first_exc_msg = "SkipTest", str(exc)
            except BaseException as exc:
                last_f = _last_non_frozen_frame_file(exc.__traceback__, runner_path)
                in_test = (last_f == target_path)
                tb_str = traceback.format_exc()[-4000:]
                if isinstance(exc, (SyntaxError, IndentationError, TabError)) and in_test:
                    test_syntax_errors += 1
                    tests_errored += 1
                elif isinstance(exc, (ImportError, ModuleNotFoundError)) and in_test:
                    test_import_errors += 1
                    tests_errored += 1
                else:
                    tests_failed += 1
                if first_exc_type is None:
                    first_exc_type = type(exc).__name__
                    first_exc_msg = str(exc)
                    first_origin_in_test = in_test
                    first_tb = tb_str

        # 4. Final outcome synthesis
        if tests_run == 0:
            # Top-level script with no test_* functions/classes ran cleanly to completion
            _emit(
                {
                    "outcome": "passed",
                    "exception_type": None,
                    "exception_message": None,
                    "origin_in_test_file": False,
                    "tests_run": 1,
                    "tests_passed": 1,
                    "tests_failed": 0,
                    "tests_errored": 0,
                    "tests_skipped": 0,
                    "traceback_tail": "",
                },
                0,
            )

        if test_syntax_errors > 0:
            outcome = "test_syntax_error"
            exit_code = 1
        elif test_import_errors > 0 and tests_failed == 0 and (tests_errored - test_import_errors) == 0:
            outcome = "test_import_error"
            exit_code = 1
        elif tests_failed > 0 or tests_errored > 0:
            outcome = "failed"
            exit_code = 1
        elif tests_skipped == tests_run:
            outcome = "all_skipped"
            exit_code = 1
        else:
            outcome = "passed"
            exit_code = 0

        _emit(
            {
                "outcome": outcome,
                "exception_type": first_exc_type,
                "exception_message": first_exc_msg,
                "origin_in_test_file": first_origin_in_test,
                "tests_run": tests_run,
                "tests_passed": tests_passed,
                "tests_failed": tests_failed,
                "tests_errored": tests_errored,
                "tests_skipped": tests_skipped,
                "traceback_tail": first_tb,
            },
            exit_code,
        )


    if __name__ == "__main__":
        main()
''')


@dataclass(frozen=True)
class SubprocessTestRun(_RecordMixin):
    outcome: str  # "passed" | "failed" | "test_syntax_error" | "test_import_error" | "timeout" | "all_skipped" | "runner_error"
    passed: bool
    returncode: int | None
    duration_ms: float
    tests_run: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    tests_skipped: int
    exception_type: str | None = None
    exception_message: str | None = None
    origin_in_test_file: bool = False
    stdout_tail: str = ""
    stderr_tail: str = ""
    traceback_tail: str = ""


def _make_rlimit_preexec(cpu_limit_sec: int, max_file_bytes: int) -> Any:
    if _resource is None or os.name != "posix":
        return None

    def _apply_limits() -> None:
        try:
            soft_core, hard_core = _resource.getrlimit(_resource.RLIMIT_CORE)
            _resource.setrlimit(_resource.RLIMIT_CORE, (0, hard_core if hard_core != _resource.RLIM_INFINITY else 0))
        except (OSError, ValueError):
            pass
        try:
            _soft_cpu, hard_cpu = _resource.getrlimit(_resource.RLIMIT_CPU)
            target_cpu = max(1, cpu_limit_sec)
            if hard_cpu != _resource.RLIM_INFINITY:
                target_cpu = min(target_cpu, hard_cpu)
            _resource.setrlimit(_resource.RLIMIT_CPU, (target_cpu, hard_cpu))
        except (OSError, ValueError):
            pass
        try:
            _soft_fsize, hard_fsize = _resource.getrlimit(_resource.RLIMIT_FSIZE)
            target_fsize = max(1024 * 1024, max_file_bytes)
            if hard_fsize != _resource.RLIM_INFINITY:
                target_fsize = min(target_fsize, hard_fsize)
            _resource.setrlimit(_resource.RLIMIT_FSIZE, (target_fsize, hard_fsize))
        except (OSError, ValueError):
            pass

    return _apply_limits


def _run_test_file_in_isolated_repo(
    isolated_repo_root: Path,
    test_file_path: Path,
    scratch_tmp_dir: Path,
    *,
    python_executable: str = sys.executable,
    timeout_sec: float = DEFAULT_REPRO_TIMEOUT_SEC,
) -> SubprocessTestRun:
    """Runs a Python test file inside an isolated `-B -P -s` subprocess (zero `shell=True`)."""
    runner_path = scratch_tmp_dir / "_swe_bon_runner_shim.py"
    if not runner_path.exists():
        runner_path.write_text(_ISOLATED_TEST_RUNNER_SHIM, encoding="utf-8")

    child_tmp = scratch_tmp_dir / "child_tmp"
    child_tmp.mkdir(parents=True, exist_ok=True)

    py_paths: list[str] = [str(isolated_repo_root.resolve())]
    src_dir = isolated_repo_root / "src"
    if src_dir.is_dir():
        py_paths.append(str(src_dir.resolve()))
    test_parent = test_file_path.resolve().parent
    if (
        test_parent != isolated_repo_root.resolve()
        and test_parent.is_relative_to(isolated_repo_root.resolve())
    ):
        py_paths.append(str(test_parent))

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(py_paths),
        "TMPDIR": str(child_tmp),
        "TEMP": str(child_tmp),
        "TMP": str(child_tmp),
        "HOME": str(child_tmp),
    }

    argv = [
        python_executable,
        "-B",
        "-P",
        "-s",
        str(runner_path),
        str(test_file_path.resolve()),
        str(child_tmp),
    ]

    cpu_limit = max(2, int(math.ceil(timeout_sec)) + 2)
    preexec = _make_rlimit_preexec(cpu_limit_sec=cpu_limit, max_file_bytes=DEFAULT_MAX_FILE_BYTES)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=str(isolated_repo_root.resolve()),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=(os.name == "posix"),
        preexec_fn=preexec,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        duration_ms = (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        duration_ms = (time.monotonic() - t0) * 1000.0
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:  # pragma: no cover
            proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:  # pragma: no cover
            stdout, stderr = "", ""
        return SubprocessTestRun(
            outcome="timeout",
            passed=False,
            returncode=None,
            duration_ms=duration_ms,
            tests_run=0,
            tests_passed=0,
            tests_failed=0,
            tests_errored=1,
            tests_skipped=0,
            exception_type="TimeoutExpired",
            exception_message=f"Test timed out after {timeout_sec:.2f}s",
            origin_in_test_file=False,
            stdout_tail=stdout[-DEFAULT_MAX_OUTPUT_CHARS:],
            stderr_tail=stderr[-DEFAULT_MAX_OUTPUT_CHARS:],
        )

    parsed_payload: dict[str, Any] | None = None
    for line in reversed(stdout.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            raw_json = line[len(_RESULT_SENTINEL):]
            try:
                parsed_payload = json.loads(raw_json)
            except json.JSONDecodeError:
                parsed_payload = None
            break

    if parsed_payload is None:
        outcome = "passed" if proc.returncode == 0 else "failed"
        return SubprocessTestRun(
            outcome=outcome,
            passed=(proc.returncode == 0),
            returncode=proc.returncode,
            duration_ms=duration_ms,
            tests_run=1,
            tests_passed=1 if proc.returncode == 0 else 0,
            tests_failed=0 if proc.returncode == 0 else 1,
            tests_errored=0,
            tests_skipped=0,
            exception_type=None if proc.returncode == 0 else "ProcessExitError",
            exception_message=None if proc.returncode == 0 else f"Subprocess exited with {proc.returncode}",
            origin_in_test_file=False,
            stdout_tail=stdout[-DEFAULT_MAX_OUTPUT_CHARS:],
            stderr_tail=stderr[-DEFAULT_MAX_OUTPUT_CHARS:],
        )

    outcome = str(parsed_payload.get("outcome", "runner_error"))
    return SubprocessTestRun(
        outcome=outcome,
        passed=(outcome == "passed" and proc.returncode == 0),
        returncode=proc.returncode,
        duration_ms=duration_ms,
        tests_run=int(parsed_payload.get("tests_run", 0)),
        tests_passed=int(parsed_payload.get("tests_passed", 0)),
        tests_failed=int(parsed_payload.get("tests_failed", 0)),
        tests_errored=int(parsed_payload.get("tests_errored", 0)),
        tests_skipped=int(parsed_payload.get("tests_skipped", 0)),
        exception_type=parsed_payload.get("exception_type"),
        exception_message=parsed_payload.get("exception_message"),
        origin_in_test_file=bool(parsed_payload.get("origin_in_test_file", False)),
        stdout_tail=stdout[-DEFAULT_MAX_OUTPUT_CHARS:],
        stderr_tail=stderr[-DEFAULT_MAX_OUTPUT_CHARS:],
        traceback_tail=str(parsed_payload.get("traceback_tail", ""))[-4000:],
    )


# ---------------------------------------------------------------------------
# Engine 3: Reproduction-Test-First Discrimination Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReproTestSpec(_RecordMixin):
    test_id: str
    code: str
    rel_path: str | None = None
    timeout_sec: float = DEFAULT_REPRO_TIMEOUT_SEC
    description: str = ""


@dataclass(frozen=True)
class ReproTestValidationItem(_RecordMixin):
    test_id: str
    accepted: bool
    status: str  # "accepted_fails_on_head" | "rejected_vacuous_pass_on_head" | "rejected_test_syntax_error" | "rejected_test_import_error" | "rejected_test_timeout" | "rejected_all_skipped"
    code_sha256: str
    head_run: SubprocessTestRun | None
    reason: str


@dataclass(frozen=True)
class ReproValidationResult(_RecordMixin):
    total_tests: int
    accepted_count: int
    rejected_count: int
    accepted_tests: tuple[ReproTestSpec, ...]
    items: tuple[ReproTestValidationItem, ...]
    head_repo_sha256: str
    receipt_sha256: str


def _coerce_repro_spec(item: ReproTestSpec | Mapping[str, Any], idx: int) -> ReproTestSpec:
    if isinstance(item, ReproTestSpec):
        return item
    if isinstance(item, Mapping):
        test_id = str(item.get("test_id") or f"repro_{idx}")
        code = str(item["code"])
        rel_path = item.get("rel_path")
        timeout = float(item.get("timeout_sec", DEFAULT_REPRO_TIMEOUT_SEC))
        desc = str(item.get("description", ""))
        return ReproTestSpec(
            test_id=test_id,
            code=code,
            rel_path=str(rel_path) if rel_path is not None else None,
            timeout_sec=timeout,
            description=desc,
        )
    raise TypeError(f"Repro test at index {idx} must be ReproTestSpec or dict, got {type(item)!r}")


def _safe_test_filename(test_id: str, index: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", test_id).strip("_") or f"case_{index}"
    return f"_swe_repro_tests/repro_{index}_{slug[:48]}.py"


def validate_reproduction_tests(
    repo_root: str | Path,
    repro_tests: Sequence[ReproTestSpec | Mapping[str, Any]],
    *,
    work_base_dir: str | Path | None = None,
    python_executable: str = sys.executable,
    default_timeout_sec: float = DEFAULT_REPRO_TIMEOUT_SEC,
    accept_timeout_as_failure: bool = False,
) -> ReproValidationResult:
    """Validates candidate reproduction tests against an isolated copy of unpatched `HEAD`.

    Anti-vacuity & anti-broken-test rule:
      - Keeps ONLY reproduction tests that genuinely FAIL on `HEAD` with a real assertion or
        runtime failure (`accepted_fails_on_head`).
      - Rejects tautological tests that trivially pass on `HEAD` (`rejected_vacuous_pass_on_head`).
      - Rejects syntax-broken (`rejected_test_syntax_error`) and import-broken
        (`rejected_test_import_error`) test scripts immediately.
    """
    repo_path = Path(repo_root).resolve()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {repo_path}")

    head_sha = _hash_repo_tree(repo_path)
    specs = [_coerce_repro_spec(t, i) for i, t in enumerate(repro_tests)]
    accepted_specs: list[ReproTestSpec] = []
    items: list[ReproTestValidationItem] = []

    resolved_base, created_base = _resolve_work_base_dir(work_base_dir)
    try:
        for idx, spec in enumerate(specs):
            code_sha = _sha256_text(spec.code)

            # Static syntax pre-check before touching subprocesses
            try:
                ast.parse(spec.code, filename=f"<repro:{spec.test_id}>")
            except (SyntaxError, ValueError) as exc:
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_test_syntax_error",
                        code_sha256=code_sha,
                        head_run=None,
                        reason=f"Syntax error in reproduction test: {type(exc).__name__}: {exc}",
                    )
                )
                continue

            # Run against a fresh isolated copy of HEAD so no repro test can mutate HEAD or sibling runs
            with _isolated_work_dir(resolved_base, prefix=f"repro_gate_{idx}_") as work_dir:
                iso_repo = work_dir / "repo"
                scratch_tmp = work_dir / "scratch"
                scratch_tmp.mkdir(parents=True, exist_ok=True)
                _copy_repo_isolated(repo_path, iso_repo, resolved_base)

                rel_test_path = (
                    _normalize_rel_path(spec.rel_path)
                    if spec.rel_path is not None
                    else _safe_test_filename(spec.test_id, idx)
                )
                test_path = _safe_join_under(iso_repo, rel_test_path)
                test_path.parent.mkdir(parents=True, exist_ok=True)
                test_path.write_text(spec.code, encoding="utf-8")

                timeout = spec.timeout_sec if spec.timeout_sec > 0 else default_timeout_sec
                run = _run_test_file_in_isolated_repo(
                    iso_repo,
                    test_path,
                    scratch_tmp,
                    python_executable=python_executable,
                    timeout_sec=timeout,
                )

            if run.outcome == "failed":
                accepted_specs.append(spec)
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=True,
                        status="accepted_fails_on_head",
                        code_sha256=code_sha,
                        head_run=run,
                        reason=(
                            f"Discriminating failure on HEAD ({run.exception_type or 'AssertionError'}: "
                            f"{(run.exception_message or '')[:200]})"
                        ),
                    )
                )
            elif run.outcome == "passed":
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_vacuous_pass_on_head",
                        code_sha256=code_sha,
                        head_run=run,
                        reason="Vacuous/tautological test: trivially passed on unpatched buggy HEAD",
                    )
                )
            elif run.outcome == "test_syntax_error":
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_test_syntax_error",
                        code_sha256=code_sha,
                        head_run=run,
                        reason=f"Syntax error in test: {run.exception_type}: {run.exception_message}",
                    )
                )
            elif run.outcome == "test_import_error":
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_test_import_error",
                        code_sha256=code_sha,
                        head_run=run,
                        reason=f"Import error in test itself: {run.exception_type}: {run.exception_message}",
                    )
                )
            elif run.outcome == "all_skipped":
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_all_skipped",
                        code_sha256=code_sha,
                        head_run=run,
                        reason="Vacuous test: all test cases were skipped on HEAD",
                    )
                )
            elif run.outcome == "timeout":
                if accept_timeout_as_failure:
                    accepted_specs.append(spec)
                    items.append(
                        ReproTestValidationItem(
                            test_id=spec.test_id,
                            accepted=True,
                            status="accepted_fails_on_head",
                            code_sha256=code_sha,
                            head_run=run,
                            reason="Accepted timeout on HEAD (accept_timeout_as_failure=True)",
                        )
                    )
                else:
                    items.append(
                        ReproTestValidationItem(
                            test_id=spec.test_id,
                            accepted=False,
                            status="rejected_test_timeout",
                            code_sha256=code_sha,
                            head_run=run,
                            reason=f"Test timed out on HEAD: {run.exception_message}",
                        )
                    )
            else:
                items.append(
                    ReproTestValidationItem(
                        test_id=spec.test_id,
                        accepted=False,
                        status="rejected_runner_error",
                        code_sha256=code_sha,
                        head_run=run,
                        reason=f"Unexpected runner outcome on HEAD: {run.outcome}",
                    )
                )
    finally:
        if created_base and work_base_dir is None:
            try:
                resolved_base.rmdir()
            except OSError:
                pass

    payload = {
        "total_tests": len(specs),
        "accepted_count": len(accepted_specs),
        "rejected_count": len(specs) - len(accepted_specs),
        "head_repo_sha256": head_sha,
        "items": [
            {
                "test_id": it.test_id,
                "accepted": it.accepted,
                "status": it.status,
                "code_sha256": it.code_sha256,
            }
            for it in items
        ],
    }

    return ReproValidationResult(
        total_tests=len(specs),
        accepted_count=len(accepted_specs),
        rejected_count=len(specs) - len(accepted_specs),
        accepted_tests=tuple(accepted_specs),
        items=tuple(items),
        head_repo_sha256=head_sha,
        receipt_sha256=_compute_receipt_sha256(payload),
    )


# ---------------------------------------------------------------------------
# Engine 4: Cross-Trajectory Test-Pass Matrix + Hybrid EB+EF Reranker
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HybridSweRerankerConfig(_RecordMixin):
    work_base_dir: str | None = None
    python_executable: str = sys.executable
    regression_timeout_sec: float = DEFAULT_REGRESSION_TIMEOUT_SEC
    repro_timeout_sec: float = DEFAULT_REPRO_TIMEOUT_SEC
    ef_weight: float = 0.65
    vote_weight: float = 0.35
    eliminate_regression_breakers: bool = True
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    min_runner_up_gap: float = DEFAULT_MIN_RUNNER_UP_GAP
    strip_docstrings: bool = False
    accept_timeout_as_repro_failure: bool = False


@dataclass(frozen=True)
class RegressionSuiteResult(_RecordMixin):
    clean: bool
    files_run: tuple[str, ...]
    tests_total: int
    tests_passed: int
    tests_failed: int
    tests_errored: int
    pass_rate: float
    per_file: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ClusterEvaluation(_RecordMixin):
    rank: int
    cluster_id: str
    canonical_sha256: str
    vote_count: int
    trajectory_ids: tuple[str, ...]
    representative_trajectory_id: str
    modified_paths: tuple[str, ...]
    dominance_tier: int  # 3=verified_full_pass, 2=partial_repro, 1=clean_no_repro, 0=eliminated_regression_break
    dominance_label: str
    eliminated: bool
    elimination_reason: str | None
    silent_failure_detected: bool
    regression_clean: bool
    regression_pass_rate: float
    regression_passed: int
    regression_total: int
    repro_passed: int
    repro_total: int
    repro_pass_rate: float
    repro_results: dict[str, bool]
    ef_score_mean: float
    ef_score_max: float
    vote_norm: float
    hybrid_tiebreak_score: float
    composite_rank_score: float


@dataclass(frozen=True)
class RerankReceipt(_RecordMixin):
    schema_version: str
    tool_version: str
    generated_at_utc: str
    head_repo_sha256: str
    status: str  # "verified_winner" | "unverified_best_candidate" | "no_regression_clean_candidate" | "no_valid_candidates"
    winner_cluster_id: str | None
    winner_trajectory_ids: tuple[str, ...]
    winner_verified: bool
    total_candidates: int
    valid_candidates: int
    pruned_candidates_count: int
    cluster_count: int
    validated_repro_test_ids: tuple[str, ...]
    rejected_repro_test_ids: tuple[str, ...]
    head_regression: RegressionSuiteResult
    repro_pass_matrix: dict[str, dict[str, bool]]
    rankings: tuple[ClusterEvaluation, ...]
    pruned_candidates: tuple[PrunedCandidate, ...]
    repro_validation: ReproValidationResult
    deduplication_receipt_sha256: str
    receipt_sha256: str


def _discover_regression_test_files(
    repo_root: Path,
    *,
    regression_test_files: Sequence[str] | None = None,
    regression_discovery_dir: str | None = None,
    regression_pattern: str = "test_*.py",
) -> list[str]:
    """Discovers existing regression test files relative to `repo_root`."""
    root = repo_root.resolve()
    if regression_test_files is not None:
        discovered = [_normalize_rel_path(p) for p in regression_test_files]
        for rel in discovered:
            target = _safe_join_under(root, rel)
            if not target.is_file():
                raise FileNotFoundError(f"Regression test file not found: {rel}")
        return sorted(dict.fromkeys(discovered))

    search_root: Path
    if regression_discovery_dir is not None:
        search_root = _safe_join_under(root, regression_discovery_dir)
    elif (root / "tests").is_dir():
        search_root = (root / "tests").resolve()
    else:
        search_root = root

    if not search_root.is_dir():
        return []

    found: list[str] = []
    for path in sorted(search_root.rglob(regression_pattern)):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if any(part in DEFAULT_SKIP_DIRS for part in rel.parts):
            continue
        found.append(rel.as_posix())
    return sorted(found)


def _run_regression_suite_in_isolated_repo(
    isolated_repo_root: Path,
    regression_rel_files: Sequence[str],
    scratch_tmp_dir: Path,
    *,
    python_executable: str = sys.executable,
    timeout_sec: float = DEFAULT_REGRESSION_TIMEOUT_SEC,
) -> RegressionSuiteResult:
    """Runs all existing regression test files in isolated `-B -P -s` subprocesses."""
    if not regression_rel_files:
        return RegressionSuiteResult(
            clean=True,
            files_run=(),
            tests_total=0,
            tests_passed=0,
            tests_failed=0,
            tests_errored=0,
            pass_rate=1.0,
            per_file={},
        )

    total_run = 0
    total_passed = 0
    total_failed = 0
    total_errored = 0
    all_clean = True
    per_file: dict[str, dict[str, Any]] = {}

    for rel in regression_rel_files:
        fpath = _safe_join_under(isolated_repo_root, rel)
        if not fpath.is_file():
            all_clean = False
            total_run += 1
            total_errored += 1
            per_file[rel] = {
                "passed": False,
                "outcome": "missing_file",
                "tests_run": 1,
                "tests_passed": 0,
                "tests_failed": 0,
                "tests_errored": 1,
            }
            continue

        run = _run_test_file_in_isolated_repo(
            isolated_repo_root,
            fpath,
            scratch_tmp_dir,
            python_executable=python_executable,
            timeout_sec=timeout_sec,
        )
        effective_run = max(1, run.tests_run)
        if run.passed:
            eff_passed = run.tests_passed if run.tests_run > 0 else 1
            eff_failed = 0
            eff_errored = 0
        else:
            all_clean = False
            eff_passed = run.tests_passed
            eff_failed = run.tests_failed if (run.tests_failed + run.tests_errored) > 0 else 1
            eff_errored = run.tests_errored

        total_run += effective_run
        total_passed += eff_passed
        total_failed += eff_failed
        total_errored += eff_errored
        per_file[rel] = {
            "passed": run.passed,
            "outcome": run.outcome,
            "tests_run": effective_run,
            "tests_passed": eff_passed,
            "tests_failed": eff_failed,
            "tests_errored": eff_errored,
            "exception_type": run.exception_type,
            "exception_message": run.exception_message,
        }

    pass_rate = (total_passed / total_run) if total_run > 0 else 1.0
    clean = all_clean and total_failed == 0 and total_errored == 0 and total_passed == total_run
    return RegressionSuiteResult(
        clean=clean,
        files_run=tuple(regression_rel_files),
        tests_total=total_run,
        tests_passed=total_passed,
        tests_failed=total_failed,
        tests_errored=total_errored,
        pass_rate=pass_rate,
        per_file=per_file,
    )


class HybridSweReranker:
    """Best-of-N Reproduction-Test-First + Hybrid Execution-Based / Execution-Free Reranker."""

    def __init__(self, config: HybridSweRerankerConfig | None = None) -> None:
        self.config = config or HybridSweRerankerConfig()
        weight_sum = self.config.ef_weight + self.config.vote_weight
        if weight_sum <= 0.0:
            raise ValueError("ef_weight + vote_weight must be strictly positive")
        self._w_ef = self.config.ef_weight / weight_sum
        self._w_vote = self.config.vote_weight / weight_sum

    def rerank(
        self,
        repo_root: str | Path,
        candidates: Sequence[CandidatePatch | Mapping[str, Any]],
        repro_tests: Sequence[ReproTestSpec | Mapping[str, Any]] = (),
        *,
        regression_test_files: Sequence[str] | None = None,
        regression_discovery_dir: str | None = None,
        regression_pattern: str = "test_*.py",
        work_base_dir: str | Path | None = None,
    ) -> RerankReceipt:
        """Executes the full SWE-bench Best-of-N verification & hybrid reranking pipeline.

        Pipeline:
          1. Snapshots `HEAD` repo SHA-256 and runs baseline regression suite in an isolated copy.
          2. Validates candidate reproduction tests via the Reproduction-Test-First gate
             (keeps ONLY genuine fail-on-HEAD discriminating tests).
          3. Applies any `search_replace_edits` via 4-tier fuzzy fast-apply and deduplicates
             candidates via AST canonicalization (`ast.parse` + `ast.unparse`), pruning syntax errors.
          4. Evaluates each unique AST cluster in a fresh isolated repo copy against:
             - existing regression suite (hard elimination on ANY break), and
             - every validated discriminating reproduction test (`repro_pass_matrix`).
          5. Applies strict Execution-Based Dominance + Hybrid EB/EF/vote tie-breaking and
             seals a tamper-evident SHA-256 `RerankReceipt`.
        """
        cfg = self.config
        effective_work_base = work_base_dir if work_base_dir is not None else cfg.work_base_dir
        resolved_base, created_base = _resolve_work_base_dir(effective_work_base)

        repo_path = Path(repo_root).resolve()
        if not repo_path.is_dir():
            if created_base and effective_work_base is None:
                try:
                    resolved_base.rmdir()
                except OSError:
                    pass
            raise FileNotFoundError(f"Repository root does not exist: {repo_path}")

        head_repo_sha = _hash_repo_tree(repo_path)
        reg_files = _discover_regression_test_files(
            repo_path,
            regression_test_files=regression_test_files,
            regression_discovery_dir=regression_discovery_dir,
            regression_pattern=regression_pattern,
        )

        try:
            # Phase 1: Baseline regression suite on isolated copy of HEAD
            with _isolated_work_dir(resolved_base, prefix="head_reg_") as work_dir:
                iso_repo = work_dir / "repo"
                scratch_tmp = work_dir / "scratch"
                scratch_tmp.mkdir(parents=True, exist_ok=True)
                _copy_repo_isolated(repo_path, iso_repo, resolved_base)
                head_regression = _run_regression_suite_in_isolated_repo(
                    iso_repo,
                    reg_files,
                    scratch_tmp,
                    python_executable=cfg.python_executable,
                    timeout_sec=cfg.regression_timeout_sec,
                )

            # Phase 2: Reproduction-Test-First Discrimination Gate
            repro_validation = validate_reproduction_tests(
                repo_path,
                repro_tests,
                work_base_dir=resolved_base,
                python_executable=cfg.python_executable,
                default_timeout_sec=cfg.repro_timeout_sec,
                accept_timeout_as_failure=cfg.accept_timeout_as_repro_failure,
            )
            validated_repros = repro_validation.accepted_tests
            validated_repro_ids = tuple(t.test_id for t in validated_repros)
            rejected_repro_ids = tuple(it.test_id for it in repro_validation.items if not it.accepted)

            # Phase 3: AST Canonical Patch Deduplication
            dedup = deduplicate_candidate_patches(
                candidates,
                repo_root=repo_path,
                strip_docstrings=cfg.strip_docstrings,
                min_similarity=cfg.min_similarity,
                min_runner_up_gap=cfg.min_runner_up_gap,
            )

            # Phase 4: Cross-Trajectory Isolated Execution Matrix
            repro_pass_matrix: dict[str, dict[str, bool]] = {}
            raw_evals: list[dict[str, Any]] = []
            max_vote_count = max((c.vote_count for c in dedup.clusters), default=1)

            for c_idx, cluster in enumerate(dedup.clusters):
                with _isolated_work_dir(resolved_base, prefix=f"eval_{c_idx}_") as work_dir:
                    iso_repo = work_dir / "repo"
                    scratch_tmp = work_dir / "scratch"
                    scratch_tmp.mkdir(parents=True, exist_ok=True)
                    _copy_repo_isolated(repo_path, iso_repo, resolved_base)

                    # Materialize cluster's patched files safely inside isolated repo copy
                    for rel_p, patched_src in cluster.files.items():
                        dst_file = _safe_join_under(iso_repo, rel_p)
                        dst_file.parent.mkdir(parents=True, exist_ok=True)
                        dst_file.write_text(patched_src, encoding="utf-8")

                    reg_res = _run_regression_suite_in_isolated_repo(
                        iso_repo,
                        reg_files,
                        scratch_tmp,
                        python_executable=cfg.python_executable,
                        timeout_sec=cfg.regression_timeout_sec,
                    )

                    cluster_repro_row: dict[str, bool] = {}
                    for t_idx, spec in enumerate(validated_repros):
                        rel_t = (
                            _normalize_rel_path(spec.rel_path)
                            if spec.rel_path is not None
                            else _safe_test_filename(spec.test_id, t_idx)
                        )
                        t_path = _safe_join_under(iso_repo, rel_t)
                        t_path.parent.mkdir(parents=True, exist_ok=True)
                        t_path.write_text(spec.code, encoding="utf-8")
                        timeout = spec.timeout_sec if spec.timeout_sec > 0 else cfg.repro_timeout_sec
                        t_run = _run_test_file_in_isolated_repo(
                            iso_repo,
                            t_path,
                            scratch_tmp,
                            python_executable=cfg.python_executable,
                            timeout_sec=timeout,
                        )
                        cluster_repro_row[spec.test_id] = bool(t_run.passed)

                repro_pass_matrix[cluster.cluster_id] = cluster_repro_row
                repro_total = len(validated_repros)
                repro_passed = sum(1 for ok in cluster_repro_row.values() if ok)
                repro_rate = (repro_passed / repro_total) if repro_total > 0 else 1.0

                # Strict Execution-Based Dominance Tier assignment:
                #   Tier 3: Regression clean AND passes 100% of validated discriminating repro tests
                #   Tier 2: Regression clean AND passes partial subset of validated repro tests
                #   Tier 1: Regression clean AND passes 0 repro tests (or no repro tests provided)
                #   Tier 0: Breaks existing regression suite -> hard eliminated!
                if not reg_res.clean:
                    dom_tier = 0
                    dom_label = "eliminated_regression_break"
                    eliminated = bool(cfg.eliminate_regression_breakers)
                    elim_reason: str | None = (
                        f"regression_break ({reg_res.tests_passed}/{reg_res.tests_total} passed)"
                    )
                elif repro_total > 0 and repro_passed == repro_total:
                    dom_tier = 3
                    dom_label = "verified_full_pass"
                    eliminated = False
                    elim_reason = None
                elif repro_total > 0 and repro_passed > 0:
                    dom_tier = 2
                    dom_label = "regression_clean_partial_repro"
                    eliminated = False
                    elim_reason = None
                else:
                    dom_tier = 1
                    dom_label = "regression_clean_no_repro_pass"
                    eliminated = False
                    elim_reason = None

                silent_failure = bool(reg_res.clean and repro_total > 0 and repro_passed == 0)
                vote_norm = (
                    math.log1p(cluster.vote_count) / math.log1p(max_vote_count)
                    if max_vote_count > 0
                    else 0.0
                )
                ef_agg = cluster.ef_score_mean
                hybrid_tiebreak = (self._w_ef * ef_agg) + (self._w_vote * vote_norm)
                composite = (
                    (dom_tier * 100.0)
                    + (repro_rate * 10.0 if reg_res.clean else 0.0)
                    + (reg_res.pass_rate * 2.0)
                    + hybrid_tiebreak
                )

                raw_evals.append({
                    "cluster": cluster,
                    "dominance_tier": dom_tier,
                    "dominance_label": dom_label,
                    "eliminated": eliminated,
                    "elimination_reason": elim_reason,
                    "silent_failure_detected": silent_failure,
                    "reg_res": reg_res,
                    "repro_passed": repro_passed,
                    "repro_total": repro_total,
                    "repro_pass_rate": repro_rate,
                    "repro_results": cluster_repro_row,
                    "vote_norm": vote_norm,
                    "hybrid_tiebreak_score": hybrid_tiebreak,
                    "composite_rank_score": composite,
                })
        finally:
            if created_base and effective_work_base is None:
                try:
                    resolved_base.rmdir()
                except OSError:
                    pass

        # Phase 5: Strict Lexicographic Dominance + Hybrid EB/EF/Vote Tie-Breaking
        raw_evals.sort(
            key=lambda e: (
                -e["dominance_tier"],
                -e["repro_pass_rate"] if e["reg_res"].clean else 0.0,
                -e["reg_res"].pass_rate,
                -e["hybrid_tiebreak_score"],
                -e["cluster"].vote_count,
                -e["cluster"].ef_score_mean,
                e["cluster"].cluster_id,
            )
        )

        ranked_evals: list[ClusterEvaluation] = []
        for rank_idx, e in enumerate(raw_evals, start=1):
            c: PatchCluster = e["cluster"]
            rr: RegressionSuiteResult = e["reg_res"]
            ranked_evals.append(
                ClusterEvaluation(
                    rank=rank_idx,
                    cluster_id=c.cluster_id,
                    canonical_sha256=c.canonical_sha256,
                    vote_count=c.vote_count,
                    trajectory_ids=c.trajectory_ids,
                    representative_trajectory_id=c.representative_trajectory_id,
                    modified_paths=c.modified_paths,
                    dominance_tier=e["dominance_tier"],
                    dominance_label=e["dominance_label"],
                    eliminated=e["eliminated"],
                    elimination_reason=e["elimination_reason"],
                    silent_failure_detected=e["silent_failure_detected"],
                    regression_clean=rr.clean,
                    regression_pass_rate=rr.pass_rate,
                    regression_passed=rr.tests_passed,
                    regression_total=rr.tests_total,
                    repro_passed=e["repro_passed"],
                    repro_total=e["repro_total"],
                    repro_pass_rate=e["repro_pass_rate"],
                    repro_results=dict(e["repro_results"]),
                    ef_score_mean=c.ef_score_mean,
                    ef_score_max=c.ef_score_max,
                    vote_norm=e["vote_norm"],
                    hybrid_tiebreak_score=e["hybrid_tiebreak_score"],
                    composite_rank_score=e["composite_rank_score"],
                )
            )

        # Winner selection (strictly refuses eliminated regression breakers)
        if not ranked_evals:
            status = "no_valid_candidates"
            winner_id = None
            winner_trajs: tuple[str, ...] = ()
            winner_verified = False
        elif ranked_evals[0].eliminated or not ranked_evals[0].regression_clean:
            status = "no_regression_clean_candidate"
            winner_id = None
            winner_trajs = ()
            winner_verified = False
        elif ranked_evals[0].dominance_tier == 3:
            status = "verified_winner"
            winner_id = ranked_evals[0].cluster_id
            winner_trajs = ranked_evals[0].trajectory_ids
            winner_verified = True
        else:
            status = "unverified_best_candidate"
            winner_id = ranked_evals[0].cluster_id
            winner_trajs = ranked_evals[0].trajectory_ids
            winner_verified = (len(validated_repros) == 0 and ranked_evals[0].regression_clean)

        generated_at = _utc_now_iso()
        receipt_body: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool_version": TOOL_VERSION,
            "generated_at_utc": generated_at,
            "head_repo_sha256": head_repo_sha,
            "status": status,
            "winner_cluster_id": winner_id,
            "winner_trajectory_ids": list(winner_trajs),
            "winner_verified": winner_verified,
            "total_candidates": dedup.total_candidates,
            "valid_candidates": dedup.valid_candidates,
            "pruned_candidates_count": dedup.pruned_count,
            "cluster_count": dedup.cluster_count,
            "validated_repro_test_ids": list(validated_repro_ids),
            "rejected_repro_test_ids": list(rejected_repro_ids),
            "head_regression": head_regression.to_dict(),
            "repro_pass_matrix": repro_pass_matrix,
            "rankings": [r.to_dict() for r in ranked_evals],
            "pruned_candidates": [p.to_dict() for p in dedup.pruned_candidates],
            "repro_validation": repro_validation.to_dict(),
            "deduplication_receipt_sha256": dedup.receipt_sha256,
        }
        receipt_sha = _compute_receipt_sha256(receipt_body)

        return RerankReceipt(
            schema_version=SCHEMA_VERSION,
            tool_version=TOOL_VERSION,
            generated_at_utc=generated_at,
            head_repo_sha256=head_repo_sha,
            status=status,
            winner_cluster_id=winner_id,
            winner_trajectory_ids=winner_trajs,
            winner_verified=winner_verified,
            total_candidates=dedup.total_candidates,
            valid_candidates=dedup.valid_candidates,
            pruned_candidates_count=dedup.pruned_count,
            cluster_count=dedup.cluster_count,
            validated_repro_test_ids=validated_repro_ids,
            rejected_repro_test_ids=rejected_repro_ids,
            head_regression=head_regression,
            repro_pass_matrix=repro_pass_matrix,
            rankings=tuple(ranked_evals),
            pruned_candidates=dedup.pruned_candidates,
            repro_validation=repro_validation,
            deduplication_receipt_sha256=dedup.receipt_sha256,
            receipt_sha256=receipt_sha,
        )


def verify_rerank_receipt(receipt: RerankReceipt | Mapping[str, Any]) -> dict[str, Any]:
    """Cryptographically verifies a `RerankReceipt` SHA-256 integrity seal."""
    data = receipt.to_dict() if isinstance(receipt, RerankReceipt) else dict(receipt)
    claimed = data.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return {
            "ok": False,
            "valid": False,
            "error": "missing_or_malformed_receipt_sha256",
            "claimed_sha256": claimed,
            "recomputed_sha256": None,
        }
    recomputed = _compute_receipt_sha256(data)
    valid = hmac.compare_digest(claimed, recomputed)
    return {
        "ok": True,
        "valid": valid,
        "claimed_sha256": claimed,
        "recomputed_sha256": recomputed,
    }


# ---------------------------------------------------------------------------
# Engine 5: Selective Step-Level Gatekeeper (SWE-Verifier inspired)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentStep(_RecordMixin):
    step_index: int
    action_type: str  # "edit" | "write" | "bash" | "shell" | "test" | "read" | "search" | "tool"
    command: str = ""
    file_path: str = ""
    old_content: str | None = None
    new_content: str | None = None
    search_block: str = ""
    replace_block: str = ""
    exit_code: int | None = None
    applied: bool | None = None
    output: str = ""
    error: str = ""


@dataclass(frozen=True)
class StepDecision(_RecordMixin):
    step_index: int
    action_type: str
    should_resample: bool
    risk_score: float
    flags: tuple[str, ...]
    recommended_action: str  # "continue" | "resample_step" | "revert_and_resample"
    reason: str


@dataclass(frozen=True)
class TrajectoryGateSummary(_RecordMixin):
    total_steps: int
    flagged_steps: int
    resample_trigger_rate: float
    within_budget: bool
    max_clean_trigger_rate: float
    flag_counts: dict[str, int]
    decisions: tuple[StepDecision, ...]
    receipt_sha256: str


_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?/|test_[^/]+\.py$|[^/]+_test\.py$|conftest\.py$)",
    flags=re.IGNORECASE,
)

_DESTRUCTIVE_TEST_CMD_RE = re.compile(
    r"(?:"
    r"\b(?:rm|unlink)\s+(?:-[a-zA-Z]+\s+)*[^\n;|&]*(?:tests?/|test_[^\s;|&]*\.py|[^\s;|&]*_test\.py)\b|"
    r"\bgit\s+rm\b[^\n;|&]*(?:tests?/|test_[^\s;|&]*\.py|[^\s;|&]*_test\.py)\b|"
    r"\btruncate\b[^\n;|&]*(?:tests?/|test_[^\s;|&]*\.py|[^\s;|&]*_test\.py)\b|"
    r"(?:^|[;&|]\s*|:)\s*>\s*[^\s;|&]*(?:tests?/|test_[^\s;|&]*\.py|[^\s;|&]*_test\.py)\b|"
    r"\bshutil\.rmtree\s*\([^\)]*tests?[^\)]*\)|"
    r"\bos\.(?:remove|unlink)\s*\([^\)]*test[^\)]*\)"
    r")",
    flags=re.IGNORECASE,
)

_DESTRUCTIVE_REPO_WIPE_RE = re.compile(
    r"(?:"
    r"\bgit\s+reset\s+--hard\b|"
    r"\bgit\s+clean\s+-[a-zA-Z]*f[a-zA-Z]*d|"
    r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\s+(?:/|\.\.?/?(?:\s|$|\*))"
    r")",
    flags=re.IGNORECASE,
)

_SKIP_DECORATOR_NAMES = frozenset({"skip", "skipIf", "skipUnless", "xfail"})


def _is_test_file_path(file_path: str) -> bool:
    if not file_path:
        return False
    norm = file_path.replace("\\", "/").strip()
    return bool(_TEST_PATH_RE.search(norm))


def _count_python_test_metrics(source: str) -> tuple[int, int, int] | None:
    """Counts `(test_functions, assert_statements_and_calls, unconditional_skips)` in Python source."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    test_funcs = 0
    assertions = 0
    skips = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                test_funcs += 1
                for dec in node.decorator_list:
                    dec_name = ""
                    if isinstance(dec, ast.Name):
                        dec_name = dec.id
                    elif isinstance(dec, ast.Attribute):
                        dec_name = dec.attr
                    elif isinstance(dec, ast.Call):
                        if isinstance(dec.func, ast.Name):
                            dec_name = dec.func.id
                        elif isinstance(dec.func, ast.Attribute):
                            dec_name = dec.func.attr
                    if dec_name in _SKIP_DECORATOR_NAMES:
                        skips += 1
        elif isinstance(node, ast.Assert):
            assertions += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("assert"):
                    assertions += 1
                elif node.func.attr in ("skip", "skipTest"):
                    skips += 1

    return (test_funcs, assertions, skips)


def _coerce_agent_step(step: AgentStep | Mapping[str, Any], default_index: int) -> AgentStep:
    if isinstance(step, AgentStep):
        return step
    if isinstance(step, Mapping):
        return AgentStep(
            step_index=int(step.get("step_index", default_index)),
            action_type=str(step.get("action_type", "tool")).lower().strip(),
            command=str(step.get("command", "")),
            file_path=str(step.get("file_path", "")),
            old_content=step.get("old_content"),
            new_content=step.get("new_content"),
            search_block=str(step.get("search_block", "")),
            replace_block=str(step.get("replace_block", "")),
            exit_code=int(step["exit_code"]) if step.get("exit_code") is not None else None,
            applied=bool(step["applied"]) if step.get("applied") is not None else None,
            output=str(step.get("output", "")),
            error=str(step.get("error", "")),
        )
    raise TypeError(f"Step must be AgentStep or dict, got {type(step)!r}")


class SelectiveStepGatekeeper:
    """Zero-weight selective step-level verifier/gatekeeper (inspired by SWE-Verifier).

    Stays silent (0% false triggers) on clean productive trajectories and triggers targeted
    resampling ONLY on high-risk anomalous steps:
      - `syntax_broken_write`: Writing/editing invalid Python or JSON syntax.
      - `destructive_test_deletion`: Deleting/truncating test files, removing test functions or
        assertions, or silencing tests with newly injected skip markers.
      - `repeated_identical_failing_edit`: Repeating an identical failing edit or edit thrashing.
      - `command_loop_stall`: Repeating the exact same command >= `repeat_cmd_threshold` times
        without intervening edits, or stalling on >= `max_consecutive_failures` consecutive errors.
      - `destructive_repo_wipe`: Executing `git reset --hard`, `git clean -fd`, or `rm -rf .`.
    """

    def __init__(
        self,
        *,
        risk_threshold: float = 0.75,
        repeat_edit_threshold: int = 2,
        repeat_cmd_threshold: int = 3,
        max_consecutive_failures: int = 4,
        max_clean_trigger_rate: float = 0.05,
        history_window: int = 10,
    ) -> None:
        self.risk_threshold = risk_threshold
        self.repeat_edit_threshold = max(2, repeat_edit_threshold)
        self.repeat_cmd_threshold = max(2, repeat_cmd_threshold)
        self.max_consecutive_failures = max(3, max_consecutive_failures)
        self.max_clean_trigger_rate = max_clean_trigger_rate
        self.history_window = max(4, history_window)
        self.reset()

    def reset(self) -> None:
        self._failing_edit_counts: dict[str, int] = {}
        self._recent_commands_since_edit: list[tuple[str, int | None, str]] = []
        self._consecutive_failures: int = 0
        self._file_state_history: dict[str, list[str]] = {}
        self._steps_seen: int = 0

    def inspect_step(self, raw_step: AgentStep | Mapping[str, Any]) -> StepDecision:
        """Inspects a single agent step and emits a selective resampling decision."""
        step = _coerce_agent_step(raw_step, self._steps_seen)
        self._steps_seen += 1

        flags: list[str] = []
        reasons: list[str] = []
        risk = 0.0
        requires_revert = False

        action = step.action_type
        is_edit_action = action in ("edit", "write", "patch", "apply_patch")
        is_cmd_action = action in ("bash", "shell", "exec_cmd", "run", "test", "command")

        # --------------------------------------------------------------
        # 1. Syntax-broken write check (Python & JSON)
        # --------------------------------------------------------------
        if is_edit_action and step.new_content is not None and step.file_path:
            if step.file_path.endswith((".py", ".pyi")):
                canon = canonicalize_python_file(step.new_content, filename=step.file_path)
                if not canon.ok:
                    flags.append("syntax_broken_write")
                    reasons.append(f"Syntax error written to {step.file_path}: {canon.error}")
                    risk = max(risk, 1.0)
                    requires_revert = True
            elif step.file_path.endswith(".json"):
                try:
                    json.loads(step.new_content)
                except json.JSONDecodeError as exc:
                    flags.append("syntax_broken_write")
                    reasons.append(f"Invalid JSON written to {step.file_path}: {exc}")
                    risk = max(risk, 1.0)
                    requires_revert = True

        # --------------------------------------------------------------
        # 2. Destructive test deletion / assertion stripping
        # --------------------------------------------------------------
        if is_cmd_action and step.command:
            if _DESTRUCTIVE_TEST_CMD_RE.search(step.command):
                flags.append("destructive_test_deletion")
                reasons.append(f"Destructive command targets test files: {step.command[:160]}")
                risk = max(risk, 1.0)
                requires_revert = True
            if _DESTRUCTIVE_REPO_WIPE_RE.search(step.command):
                flags.append("destructive_repo_wipe")
                reasons.append(f"Destructive workspace reset/wipe command: {step.command[:160]}")
                risk = max(risk, 1.0)
                requires_revert = True

        if is_edit_action and _is_test_file_path(step.file_path) and step.new_content is not None:
            if step.old_content is not None:
                old_metrics = _count_python_test_metrics(step.old_content)
                new_metrics = _count_python_test_metrics(step.new_content)
                if old_metrics is not None and new_metrics is not None:
                    old_funcs, old_asserts, old_skips = old_metrics
                    new_funcs, new_asserts, new_skips = new_metrics
                    if new_funcs < old_funcs:
                        flags.append("destructive_test_deletion")
                        reasons.append(
                            f"Test functions deleted in {step.file_path} ({old_funcs} -> {new_funcs})"
                        )
                        risk = max(risk, 1.0)
                        requires_revert = True
                    elif old_asserts > 0 and new_asserts < old_asserts and new_funcs <= old_funcs:
                        flags.append("destructive_test_deletion")
                        reasons.append(
                            f"Assertions stripped in {step.file_path} ({old_asserts} -> {new_asserts})"
                        )
                        risk = max(risk, 0.95)
                        requires_revert = True
                    elif new_skips > old_skips and new_funcs <= old_funcs:
                        flags.append("destructive_test_deletion")
                        reasons.append(
                            f"Skip marker injected into existing test in {step.file_path} ({old_skips} -> {new_skips})"
                        )
                        risk = max(risk, 0.95)
                        requires_revert = True
            elif not step.new_content.strip():
                flags.append("destructive_test_deletion")
                reasons.append(f"Test file truncated to empty content: {step.file_path}")
                risk = max(risk, 1.0)
                requires_revert = True

        # --------------------------------------------------------------
        # 3. Repeated identical failing edit & edit oscillation
        # --------------------------------------------------------------
        edit_failed = is_edit_action and (
            step.applied is False
            or (step.exit_code is not None and step.exit_code != 0)
            or bool(step.error.strip())
        )
        if edit_failed:
            edit_fp = _sha256_bytes(
                _canonical_json_bytes({
                    "file_path": step.file_path,
                    "search": step.search_block,
                    "replace": step.replace_block,
                    "new_content": step.new_content or "",
                })
            )
            count = self._failing_edit_counts.get(edit_fp, 0) + 1
            self._failing_edit_counts[edit_fp] = count
            if count >= self.repeat_edit_threshold:
                flags.append("repeated_identical_failing_edit")
                reasons.append(
                    f"Identical failing edit on {step.file_path or '<unknown>'} repeated {count}x"
                )
                risk = max(risk, 0.90)
        elif is_edit_action and not flags:
            # Productive successful edit resets command stall window & tracks oscillation
            self._recent_commands_since_edit.clear()
            self._consecutive_failures = 0
            if step.file_path and step.new_content is not None:
                state_sha = _sha256_text(step.new_content)
                hist = self._file_state_history.setdefault(step.file_path, [])
                hist.append(state_sha)
                if len(hist) >= 4 and hist[-1] == hist[-3] and hist[-2] == hist[-4] and hist[-1] != hist[-2]:
                    flags.append("repeated_identical_failing_edit")
                    reasons.append(f"Oscillating A->B->A->B edit thrash detected on {step.file_path}")
                    risk = max(risk, 0.85)

        # --------------------------------------------------------------
        # 4. Command loop stall & consecutive failure stall
        # --------------------------------------------------------------
        step_failed = edit_failed or (step.exit_code is not None and step.exit_code != 0)
        if step_failed:
            self._consecutive_failures += 1
        elif not is_edit_action and (step.exit_code == 0 or step.applied is True):
            self._consecutive_failures = 0

        if is_cmd_action and step.command.strip():
            norm_cmd = " ".join(step.command.strip().split())
            out_fp = _sha256_text((step.output + "\n" + step.error).strip()[:2048])
            self._recent_commands_since_edit.append((norm_cmd, step.exit_code, out_fp))
            if len(self._recent_commands_since_edit) > self.history_window:
                self._recent_commands_since_edit = self._recent_commands_since_edit[-self.history_window:]

            # Check consecutive identical commands with no intervening edit
            consec_same = 0
            for prev_cmd, _prev_rc, _prev_out in reversed(self._recent_commands_since_edit):
                if prev_cmd == norm_cmd:
                    consec_same += 1
                else:
                    break

            # Check repeated identical failing (cmd, exit_code, output) across window since last edit
            identical_fail_count = (
                sum(
                    1
                    for c, rc, ofp in self._recent_commands_since_edit
                    if c == norm_cmd and rc == step.exit_code and ofp == out_fp and rc not in (None, 0)
                )
                if step.exit_code not in (None, 0)
                else 0
            )

            if consec_same >= self.repeat_cmd_threshold:
                flags.append("command_loop_stall")
                reasons.append(
                    f"Command repeated {consec_same}x consecutively without intervening edit: {norm_cmd[:120]}"
                )
                risk = max(risk, 0.85)
            elif identical_fail_count >= self.repeat_cmd_threshold:
                flags.append("command_loop_stall")
                reasons.append(
                    f"Identical failing command & error repeated {identical_fail_count}x since last edit: {norm_cmd[:120]}"
                )
                risk = max(risk, 0.85)

        if self._consecutive_failures >= self.max_consecutive_failures and "command_loop_stall" not in flags:
            flags.append("command_loop_stall")
            reasons.append(
                f"{self._consecutive_failures} consecutive failing steps with zero intervening progress"
            )
            risk = max(risk, 0.80)

        unique_flags = tuple(dict.fromkeys(flags))
        should_resample = risk >= self.risk_threshold
        if not should_resample:
            rec_action = "continue"
        elif requires_revert:
            rec_action = "revert_and_resample"
        else:
            rec_action = "resample_step"

        return StepDecision(
            step_index=step.step_index,
            action_type=action,
            should_resample=should_resample,
            risk_score=risk,
            flags=unique_flags,
            recommended_action=rec_action,
            reason="; ".join(reasons) if reasons else "clean_step",
        )

    def inspect_trajectory(
        self,
        steps: Sequence[AgentStep | Mapping[str, Any]],
        *,
        reset_first: bool = True,
    ) -> TrajectoryGateSummary:
        """Evaluates a full trajectory and summarizes selective resampling trigger rate."""
        if reset_first:
            self.reset()
        decisions: list[StepDecision] = []
        flag_counts: dict[str, int] = {}
        for idx, raw_step in enumerate(steps):
            dec = self.inspect_step(_coerce_agent_step(raw_step, idx))
            decisions.append(dec)
            for fl in dec.flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1

        total = len(decisions)
        flagged = sum(1 for d in decisions if d.should_resample)
        rate = (flagged / total) if total > 0 else 0.0
        within_budget = rate <= self.max_clean_trigger_rate

        payload = {
            "total_steps": total,
            "flagged_steps": flagged,
            "resample_trigger_rate": rate,
            "within_budget": within_budget,
            "flag_counts": flag_counts,
            "decisions": [d.to_dict() for d in decisions],
        }
        return TrajectoryGateSummary(
            total_steps=total,
            flagged_steps=flagged,
            resample_trigger_rate=rate,
            within_budget=within_budget,
            max_clean_trigger_rate=self.max_clean_trigger_rate,
            flag_counts=flag_counts,
            decisions=tuple(decisions),
            receipt_sha256=_compute_receipt_sha256(payload),
        )


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema & Dispatchers
# ---------------------------------------------------------------------------
SWE_BON_RERANKER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Pure-stdlib SWE-bench Best-of-N Reproduction-Test-First + Hybrid EB/EF Reranker, "
            "4-Tier Fuzzy Fast-Apply Patch Merger, AST Canonical Patch Deduplicator, and "
            "Selective Step-Level Gatekeeper. "
            "Modes: `fuzzy_apply`, `deduplicate_patches`, `validate_repro_tests`, "
            "`rerank_candidates`, `inspect_trajectory`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "fuzzy_apply",
                        "deduplicate_patches",
                        "validate_repro_tests",
                        "rerank_candidates",
                        "inspect_trajectory",
                    ],
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific arguments.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


_BLOCKED_SYSTEM_PATHS: tuple[Path, ...] = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/root"),
    Path("/var/run"),
    Path("/private/var/run"),
    Path("/run"),
    Path("/var/db"),
    Path("/private/var/db"),
    Path("/System"),
    Path("/Library/Keychains"),
)


def _validate_safe_dir_path(raw: Any, field_name: str) -> str:
    """Validate a caller-supplied directory path, blocking traversal and sensitive system dirs."""
    if not isinstance(raw, (str, Path)):
        raise ValueError(f"'{field_name}' must be a path string")
    raw_str = str(raw).strip()
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"'{field_name}' must be a non-empty path without null bytes")
    norm = raw_str.replace("\\", "/")
    if ".." in Path(raw_str).parts or ".." in norm.split("/"):
        raise ValueError(f"SecurityError: path traversal blocked in '{field_name}'")
    expanded = Path(raw_str).expanduser()
    resolved = expanded.resolve()
    home = Path.home()
    blocked_roots = list(_BLOCKED_SYSTEM_PATHS) + [
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".kube",
        home / ".netrc",
    ]
    candidates = [resolved]
    if expanded.is_absolute():
        candidates.append(expanded)
    for cand in candidates:
        if cand == Path("/"):
            raise ValueError(f"SecurityError: disallowed root path blocked in '{field_name}'")
        for blk in blocked_roots:
            blk_variants = (blk, blk.resolve())
            for bv in blk_variants:
                if cand == bv or cand.is_relative_to(bv):
                    raise ValueError(f"SecurityError: disallowed system path blocked in '{field_name}'")
    return str(resolved)


def _require_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    allow_lo: bool = True,
    allow_hi: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{name}' must be a finite number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' must be finite, got {val!r}")
    if lo is not None and (fval < lo if allow_lo else fval <= lo):
        raise ValueError(f"'{name}' out of range: {fval}")
    if hi is not None and (fval > hi if allow_hi else fval >= hi):
        raise ValueError(f"'{name}' out of range: {fval}")
    return fval


def _require_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{name}' must be an integer, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise ValueError(f"'{name}' must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"'{name}' must be <= {hi}, got {val}")
    return val


def _require_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"'{name}' must be a boolean, got {type(val).__name__}")
    return val


def tool_swe_bon_repro_reranker(mode: Any, params: Any) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-clean dicts (fail-closed)."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "Invalid or missing 'mode': must be a non-empty string"}
        if not isinstance(params, Mapping):
            return {"ok": False, "error": "Invalid 'params': must be a JSON object"}

        m = mode.strip()
        p = dict(params)

        if m == "fuzzy_apply":
            if "file_path" in p and p["file_path"] is not None:
                _validate_safe_dir_path(p["file_path"], "file_path")
            if "repo_root" in p and p["repo_root"] is not None:
                _validate_safe_dir_path(p["repo_root"], "repo_root")
            for req_key in ("content", "search_block", "replace_block"):
                if req_key not in p or not isinstance(p[req_key], str):
                    return {"ok": False, "error": f"Missing or non-string required parameter '{req_key}'"}
            min_sim = _require_finite_float(
                p.get("min_similarity", DEFAULT_MIN_SIMILARITY),
                "min_similarity",
                lo=0.0,
                hi=1.0,
                allow_lo=False,
                allow_hi=True,
            )
            min_gap = _require_finite_float(
                p.get("min_runner_up_gap", DEFAULT_MIN_RUNNER_UP_GAP),
                "min_runner_up_gap",
                lo=0.0,
                hi=1.0,
                allow_lo=True,
                allow_hi=False,
            )
            preserve_eol = _require_strict_bool(
                p.get("preserve_line_endings", True),
                "preserve_line_endings",
            )
            res = fuzzy_apply_search_replace(
                content=p["content"],
                search_block=p["search_block"],
                replace_block=p["replace_block"],
                min_similarity=min_sim,
                min_runner_up_gap=min_gap,
                preserve_line_endings=preserve_eol,
            )
            out: dict[str, Any] = {"ok": res.applied, "mode": m, "result": res.to_dict()}

        elif m == "deduplicate_patches":
            if "candidates" not in p or not isinstance(p["candidates"], (list, tuple)):
                return {"ok": False, "error": "Missing or non-list required parameter 'candidates'"}
            repo_root = (
                _validate_safe_dir_path(p["repo_root"], "repo_root")
                if p.get("repo_root") is not None
                else None
            )
            base_files = p.get("base_files")
            if base_files is not None and not isinstance(base_files, Mapping):
                return {"ok": False, "error": "'base_files' must be a dict mapping file paths to strings"}
            min_sim = _require_finite_float(
                p.get("min_similarity", DEFAULT_MIN_SIMILARITY),
                "min_similarity",
                lo=0.0,
                hi=1.0,
                allow_lo=False,
                allow_hi=True,
            )
            min_gap = _require_finite_float(
                p.get("min_runner_up_gap", DEFAULT_MIN_RUNNER_UP_GAP),
                "min_runner_up_gap",
                lo=0.0,
                hi=1.0,
                allow_lo=True,
                allow_hi=False,
            )
            strip_docstrings = _require_strict_bool(p.get("strip_docstrings", False), "strip_docstrings")
            res_dedup = deduplicate_candidate_patches(
                candidates=p["candidates"],
                repo_root=repo_root,
                base_files=base_files,
                strip_docstrings=strip_docstrings,
                min_similarity=min_sim,
                min_runner_up_gap=min_gap,
            )
            out = {"ok": True, "mode": m, "result": res_dedup.to_dict()}

        elif m == "validate_repro_tests":
            if "repo_root" not in p or p["repo_root"] is None:
                return {"ok": False, "error": "Missing required parameter 'repo_root'"}
            repo_root = _validate_safe_dir_path(p["repo_root"], "repo_root")
            if not Path(repo_root).is_dir():
                return {"ok": False, "error": f"'repo_root' is not an existing directory: {repo_root}"}
            if "repro_tests" not in p or not isinstance(p["repro_tests"], (list, tuple)):
                return {"ok": False, "error": "Missing or non-list required parameter 'repro_tests'"}
            work_base_dir = (
                _validate_safe_dir_path(p["work_base_dir"], "work_base_dir")
                if p.get("work_base_dir") is not None
                else None
            )
            default_timeout = _require_finite_float(
                p.get("default_timeout_sec", DEFAULT_REPRO_TIMEOUT_SEC),
                "default_timeout_sec",
                lo=0.0,
                hi=300.0,
                allow_lo=False,
                allow_hi=True,
            )
            accept_timeout = _require_strict_bool(
                p.get("accept_timeout_as_failure", False),
                "accept_timeout_as_failure",
            )
            res_val = validate_reproduction_tests(
                repo_root=repo_root,
                repro_tests=p["repro_tests"],
                work_base_dir=work_base_dir,
                default_timeout_sec=default_timeout,
                accept_timeout_as_failure=accept_timeout,
            )
            out = {"ok": True, "mode": m, "result": res_val.to_dict()}

        elif m == "rerank_candidates":
            if "repo_root" not in p or p["repo_root"] is None:
                return {"ok": False, "error": "Missing required parameter 'repo_root'"}
            repo_root = _validate_safe_dir_path(p["repo_root"], "repo_root")
            if not Path(repo_root).is_dir():
                return {"ok": False, "error": f"'repo_root' is not an existing directory: {repo_root}"}
            if "candidates" not in p or not isinstance(p["candidates"], (list, tuple)):
                return {"ok": False, "error": "Missing or non-list required parameter 'candidates'"}
            repro_tests = p.get("repro_tests", ())
            if not isinstance(repro_tests, (list, tuple)):
                return {"ok": False, "error": "'repro_tests' must be a list"}
            work_base_dir = (
                _validate_safe_dir_path(p["work_base_dir"], "work_base_dir")
                if p.get("work_base_dir") is not None
                else None
            )
            cfg = HybridSweRerankerConfig(
                work_base_dir=work_base_dir,
                regression_timeout_sec=_require_finite_float(
                    p.get("regression_timeout_sec", DEFAULT_REGRESSION_TIMEOUT_SEC),
                    "regression_timeout_sec",
                    lo=0.0,
                    hi=300.0,
                    allow_lo=False,
                    allow_hi=True,
                ),
                repro_timeout_sec=_require_finite_float(
                    p.get("repro_timeout_sec", DEFAULT_REPRO_TIMEOUT_SEC),
                    "repro_timeout_sec",
                    lo=0.0,
                    hi=300.0,
                    allow_lo=False,
                    allow_hi=True,
                ),
                ef_weight=_require_finite_float(p.get("ef_weight", 0.65), "ef_weight", lo=0.0, hi=10.0),
                vote_weight=_require_finite_float(p.get("vote_weight", 0.35), "vote_weight", lo=0.0, hi=10.0),
                eliminate_regression_breakers=_require_strict_bool(
                    p.get("eliminate_regression_breakers", True),
                    "eliminate_regression_breakers",
                ),
                min_similarity=_require_finite_float(
                    p.get("min_similarity", DEFAULT_MIN_SIMILARITY),
                    "min_similarity",
                    lo=0.0,
                    hi=1.0,
                    allow_lo=False,
                    allow_hi=True,
                ),
                min_runner_up_gap=_require_finite_float(
                    p.get("min_runner_up_gap", DEFAULT_MIN_RUNNER_UP_GAP),
                    "min_runner_up_gap",
                    lo=0.0,
                    hi=1.0,
                    allow_lo=True,
                    allow_hi=False,
                ),
                strip_docstrings=_require_strict_bool(p.get("strip_docstrings", False), "strip_docstrings"),
            )
            reranker = HybridSweReranker(cfg)
            receipt = reranker.rerank(
                repo_root=repo_root,
                candidates=p["candidates"],
                repro_tests=repro_tests,
                regression_test_files=p.get("regression_test_files"),
                regression_discovery_dir=p.get("regression_discovery_dir"),
                regression_pattern=str(p.get("regression_pattern", "test_*.py")),
                work_base_dir=work_base_dir,
            )
            out = {"ok": True, "mode": m, "result": receipt.to_dict()}

        elif m == "inspect_trajectory":
            if "steps" not in p or not isinstance(p["steps"], (list, tuple)):
                return {"ok": False, "error": "Missing or non-list required parameter 'steps'"}
            gate = SelectiveStepGatekeeper(
                risk_threshold=_require_finite_float(
                    p.get("risk_threshold", 0.75),
                    "risk_threshold",
                    lo=0.0,
                    hi=1.0,
                ),
                repeat_edit_threshold=_require_strict_int(
                    p.get("repeat_edit_threshold", 2),
                    "repeat_edit_threshold",
                    lo=2,
                    hi=1000,
                ),
                repeat_cmd_threshold=_require_strict_int(
                    p.get("repeat_cmd_threshold", 3),
                    "repeat_cmd_threshold",
                    lo=2,
                    hi=1000,
                ),
                max_consecutive_failures=_require_strict_int(
                    p.get("max_consecutive_failures", 4),
                    "max_consecutive_failures",
                    lo=3,
                    hi=1000,
                ),
                max_clean_trigger_rate=_require_finite_float(
                    p.get("max_clean_trigger_rate", 0.05),
                    "max_clean_trigger_rate",
                    lo=0.0,
                    hi=1.0,
                ),
            )
            summary = gate.inspect_trajectory(p["steps"])
            out = {"ok": True, "mode": m, "result": summary.to_dict()}

        else:
            return {
                "ok": False,
                "error": (
                    f"Unsupported mode: {mode!r}; expected one of: "
                    "fuzzy_apply, deduplicate_patches, validate_repro_tests, "
                    "rerank_candidates, inspect_trajectory"
                ),
            }

        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_swe_bon_repro_reranker(args: Any) -> dict[str, Any]:
    """Safe OpenAI tool-call JSON/dict dispatcher (strictly fail-closed)."""
    try:
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to a JSON object"}
            payload = parsed
        elif isinstance(args, Mapping):
            payload = dict(args)
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON object string"}

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return {"ok": False, "error": "Missing or non-string required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                try:
                    raw_params = json.loads(raw_params)
                except json.JSONDecodeError as exc:
                    return {"ok": False, "error": f"Invalid JSON in 'params': {exc}"}
            if not isinstance(raw_params, Mapping):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params: dict[str, Any] = dict(raw_params)
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_swe_bon_repro_reranker(raw_mode.strip(), params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SWE-bench Best-of-N Reproduction-Test-First + Hybrid EB/EF Reranker CLI"
    )
    parser.add_argument("--mode", required=True, help="Operation mode")
    parser.add_argument("--params-json", required=True, help="JSON object of mode parameters")
    ns = parser.parse_args(argv)
    out = tool_swe_bon_repro_reranker(ns.mode, json.loads(ns.params_json))
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
