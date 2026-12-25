#!/usr/bin/env python3
"""Tool #25: Grounded Multi-Hop RAG & Citation/Claim Entailment Verification Engine.

Eliminates hallucinated citations, altered numbers, and misattributed quotes over local
papers, documentation, and code repositories using 100% deterministic Python stdlib
(ZERO third-party dependencies, ZERO eval/exec, strict Owner-Sovereign read-only advisory
telemetry — NEVER blocks, mutates, or refuses the owner).

Core capabilities:
  1. Structure-Aware Chunker & Hybrid Index (`GroundedCorpusIndex`):
       - Indexes local Markdown, text, and code documents into overlapping, 1-indexed
         line-numbered, SHA-256-fingerprinted passages (`doc_id`, `line_start`,
         `line_end`, `section_heading`, `passage_sha256`).
       - Preserves full document line maps so arbitrary `[doc_id:L10-L20]` line spans
         resolve deterministically even across chunk boundaries.
       - Exact Okapi BM25 (`k1=1.5, b=0.75`) + character 3-gram & identifier TF-IDF
         cosine similarity + Reciprocal Rank Fusion (RRF) for high recall across prose,
         code symbols, equations, arXiv IDs, and cryptographic hashes.
  2. Multi-Hop Iterative Query Decomposition (`multi_hop_retrieve`):
       - Extracts typed bridging entities & rare cross-document identifiers from top
         passages in Hop k to run targeted Hop k+1 expansion queries (e.g., linking a
         claim in Doc A -> theorem/metric in Doc B -> exact SHA-256 receipt in Doc C)
         within a strict character and token budget.
  3. Zero-Trust Claim, Quote & Number Citation Auditor (`audit_claims_against_sources`):
       - Depth-aware claim segmentation and citation parsing (`[doc_id:L10-L20]`,
         `[doc_id:L10]`, `[doc_id]`, comma/semicolon lists, adjacent brackets).
       - Exact verbatim quote verification (normalizing whitespace only).
       - Exact `decimal.Decimal` numeric & unit parity verification (catches altered
         digits like `15.69 GB` -> `15.96 GB`, altered scientific exponents like
         `1e-12` -> `1e-11`, or unit swaps like `GB` -> `MB`).
       - Lexical entailment, negation polarity, and strong technical identifier checks.
       - Classifies every auditable claim as `VERIFIED`, `UNSUPPORTED_CITATION`,
         `MISQUOTED`, `NUMERIC_MISMATCH`, or `UNCITED_FACT`.
       - Computes `grounding_score`, strictly read-only Owner-Sovereign
         `kalai_abstain_advisory` (Kalai IIV, arXiv:2509.04664), and a tamper-evident
         SHA-256 `audit_receipt` verifiable via `verify_audit_receipt`.

Exports:
  - `GROUNDED_RAG_TOOL_SCHEMA`: OpenAI function-calling schema.
  - `run_grounded_citation_rag_engine(args)`: OpenAI dict/JSON-string dispatcher.
  - `tool_grounded_citation_rag_engine(mode, params)`: Direct mode/params dispatcher.
  - `GroundedCorpusIndex`, `multi_hop_retrieve`, `audit_claims_against_sources`,
    `verify_audit_receipt`.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import difflib
import hashlib
import hmac
import json
import math
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants & Safety Caps
# ---------------------------------------------------------------------------
TOOL_NAME = "grounded_citation_rag_engine"
TOOL_VERSION = "1.0.0"
AUDIT_SCHEMA_VERSION = "exocore.grounded_citation_audit.v1"
RECEIPT_ALGORITHM = "sha256"
KALAI_PAPER_REF = "arXiv:2509.04664"

DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60
DEFAULT_CHUNK_MAX_CHARS = 900
DEFAULT_CHUNK_MAX_LINES = 24
DEFAULT_OVERLAP_LINES = 4
DEFAULT_MAX_HOPS = 3
DEFAULT_MAX_CHARS_BUDGET = 4_800
DEFAULT_TOP_K = 6
DEFAULT_ABSTENTION_THRESHOLD = 0.75

MAX_DOCUMENTS = 5_000
MAX_DOC_CHARS = 2_000_000
MAX_DRAFT_CHARS = 500_000
MAX_CHUNKS_PER_DOC = 2_000
MAX_HOPS_LIMIT = 6
MAX_TOP_K_LIMIT = 100
MAX_BRIDGES_PER_HOP = 12
DEFAULT_INDEX_MAX_FILES = 500
DEFAULT_INDEX_MAX_FILE_BYTES = 1_000_000
DEFAULT_LAB_ROOT = Path(__file__).resolve().parent.parent

_DISALLOWED_SYSTEM_PATHS: tuple[Path, ...] = (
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


class SecurityError(ValueError):
    """Raised when path traversal or access to a disallowed system path is attempted."""


def _is_disallowed_system_path(candidate: Path) -> bool:
    """Return True if candidate is `/` or inside any sensitive OS/credential directory."""
    home = Path.home()
    blocked_roots = list(_DISALLOWED_SYSTEM_PATHS) + [
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".kube",
        home / ".netrc",
    ]
    resolved = candidate.resolve()
    checks = [resolved]
    if candidate.is_absolute():
        checks.append(candidate)
    for target in checks:
        if target == Path("/"):
            return True
        for blk in blocked_roots:
            for bv in (blk, blk.resolve()):
                if target == bv or target.is_relative_to(bv):
                    return True
    return False


def _validate_safe_local_path(
    raw_path: str | Path,
    *,
    allowed_root: str | Path | None = None,
) -> Path:
    """Enforce strict root/path-traversal sandboxing and sensitive system path blocking."""
    if not isinstance(raw_path, (str, Path)):
        raise SecurityError("path traversal or disallowed system path blocked")
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise SecurityError("path traversal or disallowed system path blocked")
    norm = raw_str.replace("\\", "/")
    if ".." in Path(raw_str).parts or ".." in norm.split("/"):
        raise SecurityError("path traversal or disallowed system path blocked")

    root_resolved: Path | None = None
    if allowed_root is not None:
        if not isinstance(allowed_root, (str, Path)):
            raise SecurityError("path traversal or disallowed system path blocked")
        root_str = str(allowed_root).strip()
        if not root_str or "\x00" in root_str:
            raise SecurityError("path traversal or disallowed system path blocked")
        root_norm = root_str.replace("\\", "/")
        if ".." in Path(root_str).parts or ".." in root_norm.split("/"):
            raise SecurityError("path traversal or disallowed system path blocked")
        root_exp = Path(root_str).expanduser()
        if _is_disallowed_system_path(root_exp):
            raise SecurityError("path traversal or disallowed system path blocked")
        root_resolved = root_exp.resolve()

    expanded = Path(raw_str).expanduser()
    if not expanded.is_absolute() and root_resolved is not None:
        candidate_under_root = (root_resolved / expanded).resolve()
        resolved = candidate_under_root if candidate_under_root.exists() else expanded.resolve()
    else:
        resolved = expanded.resolve()

    if _is_disallowed_system_path(expanded) or _is_disallowed_system_path(resolved):
        raise SecurityError("path traversal or disallowed system path blocked")

    if root_resolved is not None and not resolved.is_relative_to(root_resolved):
        raise SecurityError("path traversal or disallowed system path blocked")

    return resolved

VALID_CLAIM_STATUSES: tuple[str, ...] = (
    "VERIFIED",
    "UNSUPPORTED_CITATION",
    "MISQUOTED",
    "NUMERIC_MISMATCH",
    "UNCITED_FACT",
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".markdown",
        ".rst",
        ".txt",
        ".text",
        ".log",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".rs",
        ".go",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".java",
        ".kt",
        ".swift",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".csv",
        ".tex",
    }
)

MARKDOWN_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".rst"})
CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".rs",
        ".go",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".java",
        ".kt",
        ".swift",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
    }
)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        "dist",
        "build",
    }
)

# Grammar stopwords excluded from prose BM25 & lexical overlap (never strips acronyms/codes)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "either",
        "for",
        "from",
        "further",
        "get",
        "got",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "same",
        "see",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
    }
)

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "cannot",
        "cant",
        "cannot",
        "wont",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "zero",
        "absent",
        "disabled",
        "forbidden",
        "prohibited",
        "fails",
        "failed",
    }
)

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "e.g.",
        "i.e.",
        "etc.",
        "vs.",
        "cf.",
        "al.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "prof.",
        "fig.",
        "eq.",
        "eqs.",
        "sec.",
        "tab.",
        "ref.",
        "refs.",
        "no.",
        "vol.",
        "pp.",
        "st.",
        "inc.",
        "ltd.",
        "approx.",
        "est.",
    }
)

_FACTUAL_VERBS: frozenset[str] = frozenset(
    {
        "achieved",
        "achieves",
        "attained",
        "benchmark",
        "benchmarked",
        "computed",
        "confirms",
        "confirmed",
        "consumes",
        "consumed",
        "contains",
        "decreased",
        "delivers",
        "delivered",
        "demonstrates",
        "demonstrated",
        "dropped",
        "equals",
        "established",
        "exceeded",
        "exceeds",
        "failed",
        "fails",
        "guarantees",
        "guaranteed",
        "improved",
        "improves",
        "increased",
        "increases",
        "logged",
        "measured",
        "measures",
        "obtained",
        "outperforms",
        "outperformed",
        "passed",
        "passes",
        "proves",
        "proved",
        "proven",
        "reached",
        "reaches",
        "recorded",
        "reduced",
        "reduces",
        "reported",
        "reports",
        "requires",
        "required",
        "runs",
        "scored",
        "scores",
        "shows",
        "showed",
        "stated",
        "states",
        "uses",
        "used",
        "verified",
        "verifies",
        "yielded",
        "yields",
    }
)

_CODE_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|struct|enum|trait|impl|interface|type|func)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_SPLIT_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(
    r"(?:arXiv:\d{4}\.\d{4,5}(?:v\d+)?|"
    r"[A-Za-z0-9][A-Za-z0-9_./:+%\-]*[A-Za-z0-9%]|"
    r"[A-Za-z0-9]+)"
)
_SPLIT_SUBTOKEN_RE = re.compile(r"[_\-./:]+")

# Bridge extraction patterns (ordered from highest structural specificity downward)
_ARXIV_RE = re.compile(r"\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_SHA_HEX_RE = re.compile(
    r"\b(?:sha256[:=]\s*)?([0-9a-fA-F]{12,64})\b"
)
_LABELED_REF_RE = re.compile(
    r"\b(?:Theorem|Lemma|Corollary|Proposition|Definition|Equation|Eq\.?|Table|Figure|Fig\.?|"
    r"Section|Sec\.?|Appendix|Algorithm|Protocol|Experiment|Benchmark|Receipt|Artifact|"
    r"Checkpoint|Engine|Module|Tool|Ticket|Issue|RFC|CVE)[\s\-:#]+([A-Za-z0-9][A-Za-z0-9_.\-]{0,40})\b"
)
_HYPHEN_CODE_RE = re.compile(
    r"\b([A-Z]{2,}[A-Z0-9]*(?:[-_][A-Z0-9]+){1,4})\b"
)
_MIXED_CODE_RE = re.compile(
    r"\b([A-Za-z]{2,}(?:[-_][A-Za-z0-9]*\d[A-Za-z0-9]*){1,3})\b"
)
_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]{2,96})`")
_SNAKE_IDENT_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+){1,5})\b")
_CAMEL_IDENT_RE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")
_DOC_FILE_REF_RE = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9_.\-/]{1,80}\.(?:md|txt|py|json|toml|yaml|yml|csv|rs|ts|js|sh|sql|tex))\b"
)
_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+){1,3})\b"
)

# Citation parsing: `[doc_id:L10-L20]`, `[doc_id:L10]`, `[doc_id:10-20]`, `[doc_id]`
_SINGLE_CITE_RE = re.compile(
    r"^(?P<doc_id>[A-Za-z0-9][A-Za-z0-9_./:@\-]{0,160}?)"
    r"(?::(?:L(?P<l_start>\d+)(?:-L?(?P<l_end>\d+))?|(?P<n_start>\d+)-(?P<n_end>\d+)))?$"
)
_BARE_SINGLE_CHAR_OR_NUMBER_RE = re.compile(r"^(?:\d+|[A-Za-z])$")

# Non-measurement identifier contexts (excluded from standalone numeric measurement extraction)
_IGNORED_NUMERIC_SPAN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\barXiv:\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:sha256[:=]\s*[0-9a-fA-F]{12,64}|"
        r"(?:0x)?(?=[0-9]*[a-fA-F])(?=[a-fA-F]*[0-9])[0-9a-fA-F]{12,64})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)?\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b"),
    re.compile(r"\bv\d+\.\d+(?:\.\d+)?(?:-[A-Za-z0-9.]+)?\b"),
    re.compile(
        r"\b(?:SHA|MD|UTF|ASCII|FP|BF|INT|NF|Q|ISO|IEEE|RFC|CVE|HTTP|TLS|AVX|CUDA|L|Engine|Module|Tool|Theorem|Lemma|Corollary|Section|Table|Figure|Fig\.?|Equation|Eq\.?|Appendix|Hop|Step|Phase|Wave|Ticket|Run|Suite)[\s\-_#:]+\d+(?:\.\d+)*\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[A-Za-z][A-Za-z0-9_]*-\d+(?:\.\d+)*[A-Za-z0-9_\-]*\b"),
    re.compile(r"\b[A-Za-z]+_\d+[A-Za-z0-9_]*\b"),
    re.compile(r"\b(?:FP16|FP32|FP64|FP8|FP4|BF16|INT8|INT4|MXFP4|Q4_K_M|Q8_0|SHA256|SHA512|UTF8|HTTP2|TLS1\.3)\b", re.IGNORECASE),
)

# Exact case-sensitive unit alias map (never merges different magnitudes or bits vs bytes)
_EXACT_UNIT_MAP: dict[str, str] = {
    "%": "%",
    "x": "x",
    "X": "x",
    "×": "x",
    "B": "B",
    "KB": "KB",
    "kB": "KB",
    "KiB": "KiB",
    "MB": "MB",
    "MiB": "MiB",
    "GB": "GB",
    "GiB": "GiB",
    "TB": "TB",
    "TiB": "TiB",
    "PB": "PB",
    "PiB": "PiB",
    "b": "b",
    "Kb": "Kb",
    "kb": "Kb",
    "kbit": "Kb",
    "Mb": "Mb",
    "Mbit": "Mb",
    "Gb": "Gb",
    "Gbit": "Gb",
    "Tb": "Tb",
    "Tbit": "Tb",
    "tok/s": "tok/s",
    "tokens/s": "tok/s",
    "tokens/sec": "tok/s",
    "tps": "tok/s",
    "req/s": "req/s",
    "rps": "req/s",
    "requests/s": "req/s",
    "requests/sec": "req/s",
    "B/s": "B/s",
    "KB/s": "KB/s",
    "KBps": "KB/s",
    "MB/s": "MB/s",
    "MBps": "MB/s",
    "GB/s": "GB/s",
    "GBps": "GB/s",
    "TB/s": "TB/s",
    "Kbps": "Kbps",
    "kbps": "Kbps",
    "Kb/s": "Kbps",
    "Mbps": "Mbps",
    "Mb/s": "Mbps",
    "Gbps": "Gbps",
    "Gb/s": "Gbps",
    "ns": "ns",
    "us": "us",
    "µs": "us",
    "μs": "us",
    "ms": "ms",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "min": "min",
    "mins": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "d": "d",
    "Hz": "Hz",
    "kHz": "kHz",
    "KHz": "kHz",
    "MHz": "MHz",
    "GHz": "GHz",
    "W": "W",
    "mW": "mW",
    "kW": "kW",
    "MW": "MW",
    "V": "V",
    "mV": "mV",
    "kV": "kV",
    "A": "A",
    "mA": "mA",
    "K": "K",
    "°C": "degC",
    "°F": "degF",
    "dB": "dB",
    "dBm": "dBm",
    "FLOPS": "FLOPS",
    "FLOP/s": "FLOPS",
    "GFLOPS": "GFLOPS",
    "GFLOP/s": "GFLOPS",
    "TFLOPS": "TFLOPS",
    "TFLOP/s": "TFLOPS",
    "PFLOPS": "PFLOPS",
    "nm": "nm",
    "um": "um",
    "µm": "um",
    "μm": "um",
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "km": "km",
    "mg": "mg",
    "g": "g",
    "kg": "kg",
    "USD": "USD",
    "$": "USD",
    "EUR": "EUR",
    "€": "EUR",
    "GBP": "GBP",
    "£": "GBP",
    "ppm": "ppm",
    "ppb": "ppb",
    "bps": "bps",
}

_LOWER_WORD_UNIT_MAP: dict[str, str] = {
    "percent": "%",
    "percentage": "%",
    "pct": "%",
    "byte": "B",
    "bytes": "B",
    "kilobyte": "KB",
    "kilobytes": "KB",
    "kibibyte": "KiB",
    "kibibytes": "KiB",
    "megabyte": "MB",
    "megabytes": "MB",
    "mebibyte": "MiB",
    "mebibytes": "MiB",
    "gigabyte": "GB",
    "gigabytes": "GB",
    "gibibyte": "GiB",
    "gibibytes": "GiB",
    "terabyte": "TB",
    "terabytes": "TB",
    "tebibyte": "TiB",
    "tebibytes": "TiB",
    "bit": "b",
    "bits": "b",
    "kilobit": "Kb",
    "kilobits": "Kb",
    "megabit": "Mb",
    "megabits": "Mb",
    "gigabit": "Gb",
    "gigabits": "Gb",
    "nanosecond": "ns",
    "nanoseconds": "ns",
    "microsecond": "us",
    "microseconds": "us",
    "millisecond": "ms",
    "milliseconds": "ms",
    "second": "s",
    "seconds": "s",
    "minute": "min",
    "minutes": "min",
    "hour": "h",
    "hours": "h",
    "day": "d",
    "days": "d",
    "hertz": "Hz",
    "kilohertz": "kHz",
    "megahertz": "MHz",
    "gigahertz": "GHz",
    "watt": "W",
    "watts": "W",
    "volt": "V",
    "volts": "V",
    "amp": "A",
    "amps": "A",
    "kelvin": "K",
    "token": "tokens",
    "tokens": "tokens",
    "tok": "tokens",
    "param": "params",
    "params": "params",
    "parameter": "params",
    "parameters": "params",
    "layer": "layers",
    "layers": "layers",
    "epoch": "epochs",
    "epochs": "epochs",
    "head": "heads",
    "heads": "heads",
    "expert": "experts",
    "experts": "experts",
    "core": "cores",
    "cores": "cores",
    "thread": "threads",
    "threads": "threads",
    "flops": "FLOPS",
    "gflops": "GFLOPS",
    "tflops": "TFLOPS",
    "pflops": "PFLOPS",
    "tokens/s": "tok/s",
    "tokens/sec": "tok/s",
    "tok/s": "tok/s",
}

_UNIT_TOKENS_SORTED: tuple[str, ...] = tuple(
    sorted(
        set(_EXACT_UNIT_MAP.keys()) | set(_LOWER_WORD_UNIT_MAP.keys()),
        key=len,
        reverse=True,
    )
)
_SPACE_UNIT_ALT_PATTERN = "|".join(
    re.escape(u) for u in _UNIT_TOKENS_SORTED if u not in {"$", "€", "£", "x", "X", "×"}
)

# Matches numbers including currency prefix, unary sign, comma-grouped thousands, decimals,
# scientific notation (`1e-12`, `1.5×10^-6`), and optional exact unit (never crosses newlines).
_NUMERIC_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_./])"
    r"(?P<currency>[$€£])?"
    r"(?P<sign>[+-])?"
    r"(?P<mantissa>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:(?P<sci_e>[eE][+-]?\d+)|(?:[ \t]*[×xX*][ \t]*10\^\{?(?P<sci_ten>[+-]?\d+)\}?))?"
    r"(?:(?P<tight_unit>%|x|X|×|°C|°F|tokens/sec|tokens/s|tok/s|tps|requests/sec|requests/s|req/s|rps|TFLOP/s|GFLOP/s|FLOP/s|PFLOPS|TFLOPS|GFLOPS|FLOPS|TB/s|GB/s|MB/s|KB/s|B/s|Gb/s|Mb/s|Kb/s|MBps|GBps|KBps|Mbps|Gbps|Kbps|bps|KiB|MiB|GiB|TiB|PiB|KB|kB|MB|GB|TB|PB|Kb|Mb|Gb|Tb|ns|us|µs|μs|ms|kHz|KHz|MHz|GHz|Hz|mW|kW|MW|W|mV|kV|V|mA|dBm|dB|nm|um|µm|μm|mm|cm|km|mg|kg|ppm|ppb)(?![A-Za-z0-9_/])|"
    r"(?:[ \t]+(?P<space_unit>" + _SPACE_UNIT_ALT_PATTERN + r")(?![A-Za-z0-9_/])))?"
    r"(?![A-Za-z0-9_])"
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
GROUNDED_RAG_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic Grounded Multi-Hop RAG & Zero-Trust Citation/Claim Entailment "
            "Verification Engine (Tool #25; pure Python stdlib, zero eval/exec, strict "
            "Owner-Sovereign read-only advisory telemetry). Eliminates hallucinated citations, "
            "altered numbers, and misattributed quotes across local papers, docs, and repos. "
            "Modes: "
            "`index_and_search` (structure-aware Markdown/text/code chunking into overlapping, "
            "line-numbered, SHA-256-fingerprinted passages + exact Okapi BM25 k1=1.5/b=0.75 + "
            "char 3-gram/identifier TF-IDF + Reciprocal Rank Fusion), "
            "`multi_hop_retrieve` (iterative multi-hop query decomposition extracting bridging "
            "entities/identifiers across Hop-1..Hop-k to connect cross-document chains within "
            "a strict char/token budget), "
            "`audit_claims` (zero-trust verifier checking inline `[doc_id:Lstart-Lend]`/`[doc_id]` "
            "citations, exact whitespace-normalized verbatim quotes, exact Decimal numeric/unit "
            "parity, lexical entailment, `grounding_score`, read-only Kalai IIV abstention "
            "advisory telemetry, and tamper-evident SHA-256 audit receipt), "
            "`retrieve_and_audit` (combined multi-hop retrieval + draft citation audit in one call), "
            "`verify_receipt` (cryptographic SHA-256 tamper verification of an audit report)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "index_and_search",
                        "multi_hop_retrieve",
                        "audit_claims",
                        "retrieve_and_audit",
                        "verify_receipt",
                    ],
                    "description": "Execution mode for grounded_citation_rag_engine.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "index_and_search -> {documents, directory, files, query, top_k, "
                        "chunk_max_chars, chunk_max_lines, overlap_lines, rrf_k}; "
                        "multi_hop_retrieve -> {documents, directory, files, query, max_hops, "
                        "top_k, max_chars, max_tokens, chunk_max_chars, chunk_max_lines, overlap_lines}; "
                        "audit_claims -> {documents, directory, files, draft_text, "
                        "abstention_threshold, require_citation_for_numbers, "
                        "require_citation_for_quotes, numeric_rel_tol}; "
                        "retrieve_and_audit -> {documents, directory, files, query, draft_text, "
                        "max_hops, top_k, max_chars, max_tokens, abstention_threshold}; "
                        "verify_receipt -> {report}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _estimate_tokens(text: str) -> int:
    """Deterministic conservative token count estimate (pure stdlib)."""
    if not text:
        return 0
    # Conservative max of char/4 and whitespace/punctuation piece count
    char_est = math.ceil(len(text) / 4.0)
    piece_est = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return max(1, min(max(char_est, piece_est), len(text)))


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert dataclasses, Decimals, Paths, sets, and tuples into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            return _to_json_safe(obj.to_dict())
        return {k: _to_json_safe(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(v) for v in sorted(obj, key=lambda x: str(x))]
    return str(obj)


def _normalize_smart_quotes(text: str) -> str:
    return (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


def _tokenize_bm25(text: str) -> list[str]:
    """Dual-layer tokenizer preserving exact technical identifiers AND split subtokens."""
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0).strip(".,;:!?()[]{}\"'")
        if not raw:
            continue
        low = raw.lower()
        is_acronym = raw.isupper() and len(raw) >= 2
        has_special = any(ch in raw for ch in ("_", "-", ".", ":", "/", "+")) or any(
            ch.isdigit() for ch in raw
        )

        if low not in _STOPWORDS or is_acronym or has_special:
            tokens.append(low)

        # Split compound identifiers (snake_case, kebab-case, dot.paths, CamelCase)
        if has_special or _CAMEL_BOUNDARY_RE.search(raw):
            camel_expanded = _ACRONYM_SPLIT_RE.sub(r"\1 \2", raw)
            camel_expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", camel_expanded)
            parts = _SPLIT_SUBTOKEN_RE.split(camel_expanded)
            sub_emitted: set[str] = {low}
            for part in parts:
                for piece in part.split():
                    p_low = piece.lower().strip(".,;:!?()[]{}\"'")
                    if (
                        len(p_low) >= 2
                        and p_low not in sub_emitted
                        and (p_low not in _STOPWORDS or any(ch.isdigit() for ch in p_low))
                    ):
                        tokens.append(p_low)
                        sub_emitted.add(p_low)
    return tokens


def _extract_char_3gram_and_ident_features(text: str) -> Counter[str]:
    """Extract boundary-padded char 3-grams + boosted exact technical identifier features."""
    feats: Counter[str] = Counter()
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0).strip(".,;:!?()[]{}\"'")
        if len(raw) < 2:
            continue
        low = raw.lower()
        is_acronym = raw.isupper() and len(raw) >= 2
        has_special = any(ch in raw for ch in ("_", "-", ".", ":", "/", "%")) or any(
            ch.isdigit() for ch in raw
        )
        if low in _STOPWORDS and not is_acronym and not has_special:
            continue

        # Character 3-grams over boundary-padded token
        padded = f"^{low}$"
        # Cap extremely long hex strings to avoid blowing up feature cardinality while
        # preserving prefix & suffix 3-grams
        if len(padded) > 40:
            chunks = (padded[:24], padded[-18:])
        else:
            chunks = (padded,)
        for chunk in chunks:
            for i in range(len(chunk) - 2):
                feats[f"3g:{chunk[i : i + 3]}"] += 1

        # Boost exact technical identifiers / numbers / acronyms
        if has_special or is_acronym or _CAMEL_BOUNDARY_RE.search(raw):
            feats[f"id:{low}"] += 2
            # For long hex/sha digests also index 12-char prefix so prefix queries hit
            hex_clean = low.replace("sha256:", "")
            if len(hex_clean) >= 16 and all(c in "0123456789abcdef" for c in hex_clean):
                feats[f"id:{hex_clean[:12]}"] += 2
    return feats


def _canonicalize_unit(raw_unit: str | None) -> str:
    if not raw_unit:
        return ""
    u = raw_unit.strip()
    if u in _EXACT_UNIT_MAP:
        return _EXACT_UNIT_MAP[u]
    low = u.lower()
    if low in _LOWER_WORD_UNIT_MAP:
        return _LOWER_WORD_UNIT_MAP[low]
    return u


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IndexedDocument:
    doc_id: str
    doc_type: str
    text: str
    lines: tuple[str, ...]
    doc_sha256: str
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_lines(self) -> int:
        return len(self.lines)


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    line_start: int
    line_end: int
    section_heading: str
    text: str
    char_count: int
    passage_sha256: str
    doc_type: str = "text"

    @property
    def citation_ref(self) -> str:
        return f"[{self.doc_id}:L{self.line_start}-L{self.line_end}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "citation_ref": self.citation_ref,
            "doc_id": self.doc_id,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "section_heading": self.section_heading,
            "doc_type": self.doc_type,
            "char_count": self.char_count,
            "passage_sha256": self.passage_sha256,
            "text": self.text,
        }


@dataclass(frozen=True)
class RetrievalHit:
    passage: Passage
    bm25_score: float
    tfidf_score: float
    rrf_score: float
    bm25_rank: int | None
    tfidf_rank: int | None
    matched_terms: tuple[str, ...]
    hop: int = 1
    bridging_entities_used: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passage": self.passage.to_dict(),
            "bm25_score": round(self.bm25_score, 6),
            "tfidf_score": round(self.tfidf_score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "bm25_rank": self.bm25_rank,
            "tfidf_rank": self.tfidf_rank,
            "matched_terms": list(self.matched_terms),
            "hop": self.hop,
            "bridging_entities_used": list(self.bridging_entities_used),
        }


@dataclass(frozen=True)
class BridgeEntity:
    text: str
    kind: str
    score: float
    source_doc_id: str
    source_passage_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "kind": self.kind,
            "score": round(self.score, 6),
            "source_doc_id": self.source_doc_id,
            "source_passage_id": self.source_passage_id,
        }


@dataclass(frozen=True)
class EntityChainEdge:
    hop: int
    from_doc_id: str
    from_passage_id: str
    bridge_entity: str
    bridge_kind: str
    to_doc_id: str
    to_passage_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "from_doc_id": self.from_doc_id,
            "from_passage_id": self.from_passage_id,
            "bridge_entity": self.bridge_entity,
            "bridge_kind": self.bridge_kind,
            "to_doc_id": self.to_doc_id,
            "to_passage_id": self.to_passage_id,
        }


@dataclass(frozen=True)
class HopTrace:
    hop: int
    subqueries: tuple[str, ...]
    bridging_entities_extracted: tuple[BridgeEntity, ...]
    new_passage_ids: tuple[str, ...]
    new_doc_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "subqueries": list(self.subqueries),
            "bridging_entities_extracted": [b.to_dict() for b in self.bridging_entities_extracted],
            "new_passage_ids": list(self.new_passage_ids),
            "new_doc_ids": list(self.new_doc_ids),
        }


@dataclass(frozen=True)
class MultiHopResult:
    query: str
    hops_executed: int
    max_hops: int
    hits: tuple[RetrievalHit, ...]
    hop_traces: tuple[HopTrace, ...]
    entity_chain: tuple[EntityChainEdge, ...]
    discovered_doc_ids: tuple[str, ...]
    context_pack: str
    budget_max_chars: int
    used_chars: int
    budget_max_tokens: int | None
    used_tokens: int
    truncated_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "hops_executed": self.hops_executed,
            "max_hops": self.max_hops,
            "discovered_doc_ids": list(self.discovered_doc_ids),
            "hits": [h.to_dict() for h in self.hits],
            "hop_traces": [t.to_dict() for t in self.hop_traces],
            "entity_chain": [e.to_dict() for e in self.entity_chain],
            "context_pack": self.context_pack,
            "budget": {
                "max_chars": self.budget_max_chars,
                "used_chars": self.used_chars,
                "max_tokens": self.budget_max_tokens,
                "used_tokens": self.used_tokens,
                "truncated_count": self.truncated_count,
            },
        }


@dataclass(frozen=True)
class CitationRef:
    raw: str
    doc_id: str
    line_start: int | None
    line_end: int | None
    span_start: int
    span_end: int

    @property
    def canonical(self) -> str:
        if self.line_start is not None and self.line_end is not None:
            if self.line_start == self.line_end:
                return f"[{self.doc_id}:L{self.line_start}]"
            return f"[{self.doc_id}:L{self.line_start}-L{self.line_end}]"
        return f"[{self.doc_id}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "canonical": self.canonical,
            "doc_id": self.doc_id,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }


@dataclass(frozen=True)
class NumericClaim:
    raw: str
    value: Decimal
    raw_unit: str
    normalized_unit: str
    span_start: int
    span_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "value": str(self.value.normalize()) if self.value == self.value.to_integral_value() else str(self.value),
            "raw_unit": self.raw_unit,
            "normalized_unit": self.normalized_unit,
        }


@dataclass(frozen=True)
class QuoteCheck:
    quote: str
    normalized_quote: str
    matched: bool
    matched_citation: str | None
    best_similarity: float
    found_elsewhere: tuple[str, ...] = ()
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "quote": self.quote,
            "normalized_quote": self.normalized_quote,
            "matched": self.matched,
            "matched_citation": self.matched_citation,
            "best_similarity": round(self.best_similarity, 6),
            "found_elsewhere": list(self.found_elsewhere),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class NumericCheck:
    claim_number: NumericClaim
    matched: bool
    mismatch_reason: str | None
    matched_citation: str | None
    closest_source_number: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_number": self.claim_number.to_dict(),
            "matched": self.matched,
            "mismatch_reason": self.mismatch_reason,
            "matched_citation": self.matched_citation,
            "closest_source_number": self.closest_source_number,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ClaimAuditItem:
    claim_index: int
    claim_text: str
    status: str
    flags: tuple[str, ...]
    citations: tuple[CitationRef, ...]
    resolved_sources: tuple[dict[str, Any], ...]
    quote_checks: tuple[QuoteCheck, ...]
    numeric_checks: tuple[NumericCheck, ...]
    lexical_support_ratio: float
    polarity_mismatch: bool
    mismatched_identifiers: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_index": self.claim_index,
            "claim_text": self.claim_text,
            "status": self.status,
            "flags": list(self.flags),
            "citations": [c.to_dict() for c in self.citations],
            "resolved_sources": list(self.resolved_sources),
            "quote_checks": [q.to_dict() for q in self.quote_checks],
            "numeric_checks": [n.to_dict() for n in self.numeric_checks],
            "lexical_support_ratio": round(self.lexical_support_ratio, 6),
            "polarity_mismatch": self.polarity_mismatch,
            "mismatched_identifiers": list(self.mismatched_identifiers),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class KalaiAbstainAdvisory:
    """Strictly read-only Owner-Sovereign Kalai IIV (arXiv:2509.04664) advisory telemetry.

    INVARIANT: NEVER blocks, overrides, mutates, or refuses the owner's draft or request.
    """

    estimated_validity_prob: float
    abstention_threshold: float
    kalai_wrong_penalty: float
    low_confidence_advisory: bool
    should_abstain_or_verify: bool
    recommended_action: str
    grounding_score: float
    rationale: str
    owner_draft_sha256: str
    paper_ref: str = KALAI_PAPER_REF
    advisory_only: bool = True
    blocks_response: bool = False
    mutates_response: bool = False
    owner_sovereign: bool = True
    owner_draft_preserved_verbatim: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_ref": self.paper_ref,
            "estimated_validity_prob": round(self.estimated_validity_prob, 6),
            "abstention_threshold": round(self.abstention_threshold, 6),
            "kalai_wrong_penalty": round(self.kalai_wrong_penalty, 6),
            "low_confidence_advisory": self.low_confidence_advisory,
            "should_abstain_or_verify": self.should_abstain_or_verify,
            "recommended_action": self.recommended_action,
            "grounding_score": round(self.grounding_score, 6),
            "rationale": self.rationale,
            "owner_draft_sha256": self.owner_draft_sha256,
            "advisory_only": True,
            "blocks_response": False,
            "mutates_response": False,
            "owner_sovereign": True,
            "owner_draft_preserved_verbatim": True,
        }


@dataclass(frozen=True)
class AuditReceipt:
    schema_version: str
    algorithm: str
    draft_sha256: str
    corpus_fingerprint_sha256: str
    receipt_sha256: str
    audited_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "algorithm": self.algorithm,
            "draft_sha256": self.draft_sha256,
            "corpus_fingerprint_sha256": self.corpus_fingerprint_sha256,
            "receipt_sha256": self.receipt_sha256,
            "audited_at_utc": self.audited_at_utc,
        }


@dataclass(frozen=True)
class AuditReport:
    schema_version: str
    draft_text: str
    draft_sha256: str
    corpus_fingerprint_sha256: str
    total_claims: int
    status_counts: dict[str, int]
    grounding_score: float
    all_verified: bool
    claims: tuple[ClaimAuditItem, ...]
    kalai_abstain_advisory: KalaiAbstainAdvisory
    audit_receipt: AuditReceipt
    owner_sovereign: bool = True
    advisory_only: bool = True
    blocked: bool = False
    mutated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "schema_version": self.schema_version,
            "draft_text": self.draft_text,
            "draft_sha256": self.draft_sha256,
            "corpus_fingerprint_sha256": self.corpus_fingerprint_sha256,
            "total_claims": self.total_claims,
            "status_counts": dict(self.status_counts),
            "grounding_score": round(self.grounding_score, 6),
            "all_verified": self.all_verified,
            "claims": [c.to_dict() for c in self.claims],
            "kalai_abstain_advisory": self.kalai_abstain_advisory.to_dict(),
            "audit_receipt": self.audit_receipt.to_dict(),
            "owner_sovereign": True,
            "advisory_only": True,
            "blocked": False,
            "mutated": False,
        }


# ---------------------------------------------------------------------------
# Structure-Aware Chunker
# ---------------------------------------------------------------------------
def _infer_doc_type(doc_id: str, text: str, explicit_type: str | None = None) -> str:
    if explicit_type:
        low = explicit_type.strip().lower()
        if low in {"markdown", "md"}:
            return "markdown"
        if low in {"code", "python", "py", "source"}:
            return "code"
        if low in {"text", "plain", "prose"}:
            return "text"
    ext = Path(doc_id).suffix.lower()
    if ext in MARKDOWN_EXTENSIONS:
        return "markdown"
    if ext in CODE_EXTENSIONS:
        return "code"
    # Content heuristics
    lines = text.splitlines()[:40]
    md_headings = sum(1 for ln in lines if _MD_HEADING_RE.match(ln))
    code_defs = sum(1 for ln in lines if _CODE_DEF_RE.match(ln))
    if md_headings >= 1 and md_headings >= code_defs:
        return "markdown"
    if code_defs >= 1:
        return "code"
    return "text"


def _compute_python_section_headings(text: str, total_lines: int) -> dict[int, str]:
    """Use stdlib `ast.parse` (zero eval/exec) to map Python lines to class/def headings."""
    headings: dict[int, str] = {}
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return headings

    def _walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "class" if isinstance(child, ast.ClassDef) else "def"
                label = f"{kind} {child.name}"
                full_label = f"{prefix} > {label}" if prefix else label
                start = getattr(child, "lineno", None)
                end = getattr(child, "end_lineno", start)
                if isinstance(start, int) and isinstance(end, int):
                    for ln in range(max(1, start), min(total_lines, end) + 1):
                        headings[ln] = full_label
                _walk(child, full_label)

    _walk(tree, "")
    return headings


def _compute_line_headings_and_breaks(
    doc_id: str,
    lines: tuple[str, ...],
    doc_type: str,
) -> tuple[list[str], set[int], set[int]]:
    """Return per-line section heading, preferred break starts, and inside-fence line indices.

    All line indices here are 0-based into `lines`.
    """
    n = len(lines)
    if n == 0:
        return [], set(), set()

    headings: list[str] = [doc_id] * n
    preferred_breaks: set[int] = {0}
    in_fence_lines: set[int] = set()

    if doc_type == "markdown":
        stack: list[tuple[int, str]] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        for idx, line in enumerate(lines):
            fm = _FENCE_RE.match(line)
            if fm:
                token = fm.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = token[0]
                    fence_len = len(token)
                    in_fence_lines.add(idx)
                elif token[0] == fence_char and len(token) >= fence_len:
                    in_fence_lines.add(idx)
                    in_fence = False
                else:
                    in_fence_lines.add(idx)
            elif in_fence:
                in_fence_lines.add(idx)
            else:
                hm = _MD_HEADING_RE.match(line)
                if hm:
                    level = len(hm.group(1))
                    title = hm.group(2).strip()
                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    stack.append((level, f"{'#' * level} {title}"))
                    preferred_breaks.add(idx)
                elif not line.strip() and idx + 1 < n and lines[idx + 1].strip():
                    preferred_breaks.add(idx + 1)

            headings[idx] = " > ".join(item[1] for item in stack) if stack else doc_id

    elif doc_type == "code":
        py_map: dict[int, str] = {}
        if Path(doc_id).suffix.lower() == ".py" or any(
            ln.lstrip().startswith(("def ", "async def ", "class ")) for ln in lines[:60]
        ):
            py_map = _compute_python_section_headings("\n".join(lines), n)

        current = f"{doc_id} (module)"
        for idx, line in enumerate(lines):
            if (idx + 1) in py_map:
                if py_map[idx + 1] != current:
                    preferred_breaks.add(idx)
                current = py_map[idx + 1]
            else:
                cm = _CODE_DEF_RE.match(line)
                if cm:
                    current = line.strip().split("(")[0].rstrip(":").strip()
                    preferred_breaks.add(idx)
                elif not line.strip() and idx + 1 < n and lines[idx + 1].strip():
                    preferred_breaks.add(idx + 1)
            headings[idx] = current
    else:
        current = doc_id
        for idx, line in enumerate(lines):
            if not line.strip() and idx + 1 < n and lines[idx + 1].strip():
                preferred_breaks.add(idx + 1)
            headings[idx] = current

    return headings, preferred_breaks, in_fence_lines


def chunk_document_structure_aware(
    doc_id: str,
    text: str,
    *,
    doc_type: str | None = None,
    chunk_max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    chunk_max_lines: int = DEFAULT_CHUNK_MAX_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[Passage]:
    """Chunk a document into overlapping, 1-indexed line-numbered, SHA-256-fingerprinted passages."""
    norm = _normalize_newlines(text)
    if not norm.strip():
        return []

    raw_lines = tuple(norm.split("\n"))
    # Strip trailing single empty line caused by final newline so line count is exact
    if len(raw_lines) > 1 and raw_lines[-1] == "":
        raw_lines = raw_lines[:-1]
    n = len(raw_lines)
    if n == 0:
        return []

    resolved_type = _infer_doc_type(doc_id, norm, doc_type)
    max_chars = max(80, int(chunk_max_chars))
    max_lines = max(2, int(chunk_max_lines))
    overlap = max(0, min(int(overlap_lines), max_lines - 1))

    line_headings, preferred_breaks, in_fence_lines = _compute_line_headings_and_breaks(
        doc_id, raw_lines, resolved_type
    )

    passages: list[Passage] = []
    start = 0
    prev_end = 0
    generic_headings = {doc_id, f"{doc_id} (module)"}
    while start < n and len(passages) < MAX_CHUNKS_PER_DOC:
        # Advance end up to max_lines / max_chars
        cur_chars = 0
        end = start
        while end < n and (end - start) < max_lines:
            ln_len = len(raw_lines[end]) + (1 if end > start else 0)
            if end > start and (cur_chars + ln_len) > max_chars:
                break
            cur_chars += ln_len
            end += 1

        if end == start:
            end = min(n, start + 1)

        # If not at EOF, try to align the end cleanly on a preferred structural boundary
        # (and avoid splitting inside a fenced code block where feasible)
        if end < n:
            min_end = start + max(1, (end - start) // 2)
            # First avoid ending mid-fence if we can pull back to before the fence start
            if (end - 1) in in_fence_lines and end in in_fence_lines:
                probe = end - 1
                while probe > min_end and probe in in_fence_lines:
                    probe -= 1
                if probe >= min_end and probe not in in_fence_lines:
                    end = probe + 1
            else:
                # Look back for a clean section/paragraph break
                for cand in range(end, min_end, -1):
                    if cand in preferred_breaks:
                        end = cand
                        break

        chunk_lines = raw_lines[start:end]
        chunk_text = "\n".join(chunk_lines)
        if chunk_text.strip():
            # Derive section_heading from the non-overlap core of this chunk so overlap
            # tail lines from the previous chunk never mislabel the new section/function.
            core_start = max(start, prev_end) if prev_end < end else start
            core_headings: list[str] = []
            for j in range(core_start, end):
                if raw_lines[j].strip():
                    h = line_headings[j]
                    if h not in core_headings:
                        core_headings.append(h)
            if not core_headings:
                for j in range(start, end):
                    if raw_lines[j].strip():
                        h = line_headings[j]
                        if h not in core_headings:
                            core_headings.append(h)
            specific = [h for h in core_headings if h not in generic_headings]
            chosen_headings = specific if specific else (core_headings or [line_headings[start]])
            heading = " | ".join(chosen_headings[:3])
            line_start_1 = start + 1
            line_end_1 = end
            passage_id = f"{doc_id}:L{line_start_1}-L{line_end_1}"
            passages.append(
                Passage(
                    passage_id=passage_id,
                    doc_id=doc_id,
                    line_start=line_start_1,
                    line_end=line_end_1,
                    section_heading=heading,
                    text=chunk_text,
                    char_count=len(chunk_text),
                    passage_sha256=_sha256_text(chunk_text),
                    doc_type=resolved_type,
                )
            )

        prev_end = max(prev_end, end)
        if end >= n:
            break

        # Next start with overlap, guaranteeing strict forward progress
        next_start = max(start + 1, end - overlap)
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return passages


# ---------------------------------------------------------------------------
# Bridging Entity & Identifier Extraction
# ---------------------------------------------------------------------------
def extract_bridging_entities(
    text: str,
    *,
    source_doc_id: str = "",
    source_passage_id: str = "",
    exclude_terms: set[str] | frozenset[str] = frozenset(),
    max_entities: int = 24,
) -> list[BridgeEntity]:
    """Deterministically extract typed bridging entities & identifiers from a passage."""
    candidates: dict[str, BridgeEntity] = {}
    excluded_low = {t.lower().strip() for t in exclude_terms if t}

    def _register(raw_ent: str, kind: str, base_score: float) -> None:
        cleaned = raw_ent.strip(" \t\n\r.,;:!?()[]{}\"'`")
        if len(cleaned) < 2 or len(cleaned) > 96:
            return
        low = cleaned.lower()
        if low in _STOPWORDS or low in excluded_low:
            return
        if cleaned.isdigit() and len(cleaned) < 4:
            return
        existing = candidates.get(low)
        if existing is None or base_score > existing.score:
            candidates[low] = BridgeEntity(
                text=cleaned,
                kind=kind,
                score=base_score,
                source_doc_id=source_doc_id,
                source_passage_id=source_passage_id,
            )

    # 1. Explicit inline citation targets `[doc_id:L...]` or `[doc_id]`
    for cite in extract_citations(text):
        _register(cite.doc_id, "citation_doc_ref", 5.0)

    # 2. arXiv IDs
    for m in _ARXIV_RE.finditer(text):
        _register(m.group(0), "arxiv_id", 4.8)

    # 3. SHA-256 / cryptographic hex digests (must contain both letters a-f and digits to avoid plain words/numbers)
    for m in _SHA_HEX_RE.finditer(text):
        h = m.group(1)
        has_hex_alpha = any(c in "abcdefABCDEF" for c in h)
        has_digit = any(c.isdigit() for c in h)
        if has_hex_alpha and has_digit:
            _register(h, "hex_digest", 4.7)
            if len(h) >= 16:
                _register(h[:12], "hex_digest_prefix", 4.2)

    # 4. Labeled cross-references (Theorem 4.2, Receipt RCPT-99, Experiment EXP-7, Engine 53, etc.)
    for m in _LABELED_REF_RE.finditer(text):
        full_ref = _normalize_ws(m.group(0))
        code_part = m.group(1)
        _register(full_ref, "labeled_ref", 4.5)
        if len(code_part) >= 3 and (any(c.isdigit() for c in code_part) or "-" in code_part or "_" in code_part):
            _register(code_part, "labeled_ref_id", 4.3)

    # 5. Hyphenated uppercase codes (`KRN-4092`, `RCPT-9941-GAMMA`, `ALPHA-9`)
    for m in _HYPHEN_CODE_RE.finditer(text):
        _register(m.group(1), "code_id", 4.4)

    # 6. Mixed alphanumeric codes (`Theorem-7.4`, `Metric-V2`, `exp_8841`)
    for m in _MIXED_CODE_RE.finditer(text):
        _register(m.group(1), "mixed_code_id", 4.1)

    # 7. Backticked code / symbol spans
    for m in _BACKTICK_SPAN_RE.finditer(text):
        span = m.group(1).strip()
        if " " not in span or len(span) <= 40:
            _register(span, "backtick_symbol", 3.9)

    # 8. File / module references (`audit_receipts.md`, `kernel_v2.py`)
    for m in _DOC_FILE_REF_RE.finditer(text):
        _register(m.group(1), "file_ref", 4.2)

    # 9. snake_case identifiers (`verify_receipt_hash`, `kv_cache_gb`)
    for m in _SNAKE_IDENT_RE.finditer(text):
        _register(m.group(1), "snake_identifier", 3.6)

    # 10. CamelCase / PascalCase identifiers (`GroundedCorpusIndex`, `KalaiBound`)
    for m in _CAMEL_IDENT_RE.finditer(text):
        _register(m.group(1), "camel_identifier", 3.5)

    # 11. Multi-word capitalized proper noun phrases (`Project Heliodor`, `Kullback-Leibler Divergence`)
    for m in _PROPER_PHRASE_RE.finditer(text):
        phrase = m.group(1).strip()
        words = phrase.split()
        # Filter out phrases that start with a generic sentence-opener stopword
        if words[0].lower() in _STOPWORDS:
            if len(words) >= 3:
                phrase = " ".join(words[1:])
            else:
                continue
        if len(phrase) >= 4:
            _register(phrase, "proper_phrase", 2.8)

    ordered = sorted(
        candidates.values(),
        key=lambda e: (-e.score, -len(e.text), e.text.lower()),
    )
    return ordered[:max_entities]


# ---------------------------------------------------------------------------
# Structure-Aware Hybrid Corpus Index (`GroundedCorpusIndex`)
# ---------------------------------------------------------------------------
class GroundedCorpusIndex:
    """Structure-aware chunked corpus with exact Okapi BM25 + char-3gram TF-IDF + RRF."""

    def __init__(
        self,
        *,
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        rrf_k: int = DEFAULT_RRF_K,
        chunk_max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
        chunk_max_lines: int = DEFAULT_CHUNK_MAX_LINES,
        overlap_lines: int = DEFAULT_OVERLAP_LINES,
    ) -> None:
        if bm25_k1 < 0.0:
            raise ValueError("bm25_k1 must be non-negative")
        if not (0.0 <= bm25_b <= 1.0):
            raise ValueError("bm25_b must be in [0.0, 1.0]")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")

        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.rrf_k = int(rrf_k)
        self.chunk_max_chars = int(chunk_max_chars)
        self.chunk_max_lines = int(chunk_max_lines)
        self.overlap_lines = int(overlap_lines)

        self._lock = threading.RLock()
        self._documents: dict[str, IndexedDocument] = {}
        self._passages: list[Passage] = []
        self._passage_by_id: dict[str, Passage] = {}
        self._passages_by_doc: dict[str, list[int]] = defaultdict(list)

        # BM25 structures
        self._bm25_tf: list[Counter[str]] = []
        self._bm25_dl: list[int] = []
        self._bm25_df: Counter[str] = Counter()
        self._bm25_postings: dict[str, list[int]] = defaultdict(list)
        self._bm25_avgdl: float = 0.0

        # Char 3-gram + identifier TF-IDF structures
        self._tfidf_raw_tf: list[Counter[str]] = []
        self._tfidf_df: Counter[str] = Counter()
        self._tfidf_postings: dict[str, list[int]] = defaultdict(list)
        self._tfidf_norms: list[float] = []
        self._tfidf_dirty: bool = True

        # Optional partial-excerpt line map (for excerpt-list source inputs)
        self._excerpt_lines: dict[str, dict[int, str]] = {}

    # ------------------------------------------------------------------
    # Ingestion API
    # ------------------------------------------------------------------
    def add_document(
        self,
        doc_id: str,
        text: str,
        *,
        doc_type: str | None = None,
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[Passage]:
        """Add or replace a document in the corpus and index its structure-aware passages."""
        clean_id = str(doc_id or "").strip()
        if not clean_id:
            raise ValueError("doc_id must be a non-empty string")
        if not isinstance(text, str):
            raise TypeError(f"Document text for '{clean_id}' must be a string")
        if len(text) > MAX_DOC_CHARS:
            raise ValueError(
                f"Document '{clean_id}' exceeds MAX_DOC_CHARS ({len(text)} > {MAX_DOC_CHARS})"
            )

        with self._lock:
            if clean_id not in self._documents and len(self._documents) >= MAX_DOCUMENTS:
                raise ValueError(f"Corpus exceeds MAX_DOCUMENTS ({MAX_DOCUMENTS})")

            norm_text = _normalize_newlines(text)
            raw_lines = tuple(norm_text.split("\n"))
            if len(raw_lines) > 1 and raw_lines[-1] == "":
                raw_lines = raw_lines[:-1]
            resolved_type = _infer_doc_type(clean_id, norm_text, doc_type)
            doc = IndexedDocument(
                doc_id=clean_id,
                doc_type=resolved_type,
                text=norm_text,
                lines=raw_lines,
                doc_sha256=_sha256_text(norm_text),
                source_path=source_path,
                metadata=dict(metadata) if metadata else {},
            )

            replacing = clean_id in self._documents
            self._documents[clean_id] = doc
            self._excerpt_lines.pop(clean_id, None)

            if replacing:
                self._rebuild_all_indices_locked()
                return [self._passages[i] for i in self._passages_by_doc.get(clean_id, [])]

            new_passages = chunk_document_structure_aware(
                clean_id,
                norm_text,
                doc_type=resolved_type,
                chunk_max_chars=self.chunk_max_chars,
                chunk_max_lines=self.chunk_max_lines,
                overlap_lines=self.overlap_lines,
            )
            self._append_passages_locked(new_passages)
            return new_passages

    def add_excerpt(
        self,
        doc_id: str,
        text: str,
        *,
        line_start: int = 1,
        section_heading: str | None = None,
        doc_type: str = "text",
    ) -> Passage:
        """Add an explicit pre-sliced passage/excerpt with exact starting line number."""
        clean_id = str(doc_id or "").strip()
        if not clean_id:
            raise ValueError("doc_id must be a non-empty string")
        if line_start < 1:
            raise ValueError("line_start must be >= 1")
        norm = _normalize_newlines(text)
        lines = norm.split("\n")
        if len(lines) > 1 and lines[-1] == "":
            lines = lines[:-1]
        line_end = line_start + max(1, len(lines)) - 1
        passage_text = "\n".join(lines)
        passage = Passage(
            passage_id=f"{clean_id}:L{line_start}-L{line_end}",
            doc_id=clean_id,
            line_start=line_start,
            line_end=line_end,
            section_heading=section_heading or clean_id,
            text=passage_text,
            char_count=len(passage_text),
            passage_sha256=_sha256_text(passage_text),
            doc_type=doc_type,
        )
        with self._lock:
            line_map = self._excerpt_lines.setdefault(clean_id, {})
            for offset, ln in enumerate(lines):
                line_map[line_start + offset] = ln
            # Synthesize or refresh IndexedDocument metadata for corpus fingerprinting
            sorted_lines = [line_map[k] for k in sorted(line_map.keys())]
            synth_text = "\n".join(sorted_lines)
            self._documents[clean_id] = IndexedDocument(
                doc_id=clean_id,
                doc_type=doc_type,
                text=synth_text,
                lines=tuple(sorted_lines),
                doc_sha256=_sha256_text(synth_text),
            )
            self._append_passages_locked([passage])
        return passage

    def add_documents(self, documents: Mapping[str, str] | Sequence[Mapping[str, Any]]) -> int:
        """Bulk-add documents from a `{doc_id: text}` mapping or a list of document dicts."""
        added = 0
        if isinstance(documents, Mapping):
            for doc_id, text in documents.items():
                self.add_document(str(doc_id), str(text))
                added += 1
            return added

        if isinstance(documents, Sequence) and not isinstance(documents, (str, bytes)):
            for idx, item in enumerate(documents):
                if not isinstance(item, Mapping):
                    raise TypeError(f"Document entry at index {idx} must be a mapping")
                doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx + 1}").strip()
                text = str(item.get("text") if "text" in item else item.get("content", ""))
                if "line_start" in item and item["line_start"] is not None:
                    self.add_excerpt(
                        doc_id,
                        text,
                        line_start=int(item["line_start"]),
                        section_heading=item.get("section_heading"),
                        doc_type=str(item.get("doc_type") or "text"),
                    )
                else:
                    self.add_document(
                        doc_id,
                        text,
                        doc_type=item.get("doc_type"),
                        source_path=item.get("source_path"),
                        metadata=item.get("metadata") if isinstance(item.get("metadata"), dict) else None,
                    )
                added += 1
            return added

        raise TypeError("documents must be a {doc_id: text} mapping or sequence of dicts")

    def index_file(
        self,
        path: str | Path,
        *,
        doc_id: str | None = None,
        max_file_bytes: int = DEFAULT_INDEX_MAX_FILE_BYTES,
        allowed_root: str | Path | None = None,
    ) -> list[Passage]:
        """Index a single local text/markdown/code file with strict path-traversal sandboxing."""
        file_path = _validate_safe_local_path(path, allowed_root=allowed_root)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        size = file_path.stat().st_size
        if size > max_file_bytes:
            raise ValueError(f"File '{file_path}' exceeds max_file_bytes ({size} > {max_file_bytes})")
        raw = file_path.read_bytes()
        if b"\x00" in raw[:8192]:
            raise ValueError(f"Refusing to index binary file: {file_path}")
        text = raw.decode("utf-8", errors="replace")
        resolved_id = doc_id or file_path.name
        return self.add_document(resolved_id, text, source_path=str(file_path))

    def index_directory(
        self,
        root_dir: str | Path,
        *,
        extensions: Sequence[str] | None = None,
        recursive: bool = True,
        max_files: int = DEFAULT_INDEX_MAX_FILES,
        max_file_bytes: int = DEFAULT_INDEX_MAX_FILE_BYTES,
        follow_symlinks: bool = False,
        allowed_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Index local Markdown/text/code files under `root_dir` safely and deterministically."""
        root = _validate_safe_local_path(root_dir, allowed_root=allowed_root)
        if not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")

        allowed_ext = (
            {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
            if extensions is not None
            else SUPPORTED_EXTENSIONS
        )

        indexed_files: list[str] = []
        skipped_files: list[dict[str, str]] = []
        total_passages_added = 0

        candidates: list[Path] = []
        if recursive:
            for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_NAMES)
                for fn in sorted(filenames):
                    candidates.append(Path(dirpath) / fn)
        else:
            for p in sorted(root.iterdir()):
                if p.is_file():
                    candidates.append(p)

        for file_path in candidates:
            if len(indexed_files) >= max_files:
                skipped_files.append({"path": str(file_path), "reason": "max_files_limit_reached"})
                break
            if not follow_symlinks and file_path.is_symlink():
                skipped_files.append({"path": str(file_path), "reason": "symlink_skipped"})
                continue
            try:
                resolved = file_path.resolve()
                resolved.relative_to(root)
                if _is_disallowed_system_path(resolved):
                    skipped_files.append({"path": str(file_path), "reason": "disallowed_system_path"})
                    continue
            except Exception:
                skipped_files.append({"path": str(file_path), "reason": "outside_root"})
                continue

            if resolved.suffix.lower() not in allowed_ext:
                continue
            try:
                size = resolved.stat().st_size
            except OSError as exc:
                skipped_files.append({"path": str(resolved), "reason": f"stat_error:{exc}"})
                continue
            if size > max_file_bytes:
                skipped_files.append({"path": str(resolved), "reason": "exceeds_max_file_bytes"})
                continue
            try:
                raw = resolved.read_bytes()
            except OSError as exc:
                skipped_files.append({"path": str(resolved), "reason": f"read_error:{exc}"})
                continue
            if b"\x00" in raw[:8192]:
                skipped_files.append({"path": str(resolved), "reason": "binary_file"})
                continue

            rel_id = resolved.relative_to(root).as_posix()
            text = raw.decode("utf-8", errors="replace")
            passages = self.add_document(rel_id, text, source_path=str(resolved))
            indexed_files.append(rel_id)
            total_passages_added += len(passages)

        return {
            "root_dir": str(root),
            "indexed_file_count": len(indexed_files),
            "indexed_doc_ids": indexed_files,
            "passages_added": total_passages_added,
            "skipped_count": len(skipped_files),
            "skipped_files": skipped_files[:50],
        }

    # ------------------------------------------------------------------
    # Internal Index Maintenance
    # ------------------------------------------------------------------
    def _append_passages_locked(self, passages: Sequence[Passage]) -> None:
        for passage in passages:
            idx = len(self._passages)
            self._passages.append(passage)
            self._passage_by_id[passage.passage_id] = passage
            self._passages_by_doc[passage.doc_id].append(idx)

            # Index text + section heading + doc_id for structural recall
            searchable = f"{passage.doc_id} {passage.section_heading}\n{passage.text}"
            bm25_tokens = _tokenize_bm25(searchable)
            tf_bm25 = Counter(bm25_tokens)
            self._bm25_tf.append(tf_bm25)
            self._bm25_dl.append(len(bm25_tokens))
            for term in tf_bm25:
                self._bm25_df[term] += 1
                self._bm25_postings[term].append(idx)

            tf_char = _extract_char_3gram_and_ident_features(searchable)
            self._tfidf_raw_tf.append(tf_char)
            for feat in tf_char:
                self._tfidf_df[feat] += 1
                self._tfidf_postings[feat].append(idx)

        total_len = sum(self._bm25_dl)
        self._bm25_avgdl = (total_len / len(self._passages)) if self._passages else 0.0
        self._tfidf_dirty = True

    def _rebuild_all_indices_locked(self) -> None:
        self._passages.clear()
        self._passage_by_id.clear()
        self._passages_by_doc.clear()
        self._bm25_tf.clear()
        self._bm25_dl.clear()
        self._bm25_df.clear()
        self._bm25_postings.clear()
        self._tfidf_raw_tf.clear()
        self._tfidf_df.clear()
        self._tfidf_postings.clear()
        self._tfidf_norms.clear()

        for doc_id in sorted(self._documents.keys()):
            doc = self._documents[doc_id]
            passages = chunk_document_structure_aware(
                doc.doc_id,
                doc.text,
                doc_type=doc.doc_type,
                chunk_max_chars=self.chunk_max_chars,
                chunk_max_lines=self.chunk_max_lines,
                overlap_lines=self.overlap_lines,
            )
            self._append_passages_locked(passages)

    def _ensure_tfidf_norms_locked(self) -> None:
        if not self._tfidf_dirty:
            return
        n_docs = len(self._passages)
        norms: list[float] = []
        for tf_map in self._tfidf_raw_tf:
            sq_sum = 0.0
            for feat, cnt in tf_map.items():
                df = self._tfidf_df[feat]
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                w = (1.0 + math.log(cnt)) * idf
                sq_sum += w * w
            norms.append(math.sqrt(sq_sum) if sq_sum > 0.0 else 1.0)
        self._tfidf_norms = norms
        self._tfidf_dirty = False

    # ------------------------------------------------------------------
    # Introspection & Source Resolution
    # ------------------------------------------------------------------
    @property
    def document_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._documents.keys()))

    @property
    def passages(self) -> tuple[Passage, ...]:
        with self._lock:
            return tuple(self._passages)

    def has_document(self, doc_id: str) -> bool:
        with self._lock:
            return doc_id in self._documents

    def get_document(self, doc_id: str) -> IndexedDocument | None:
        with self._lock:
            return self._documents.get(doc_id)

    def corpus_fingerprint_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint over all indexed `(doc_id, doc_sha256)` pairs."""
        with self._lock:
            items = [
                {"doc_id": doc_id, "doc_sha256": self._documents[doc_id].doc_sha256}
                for doc_id in sorted(self._documents.keys())
            ]
            return _sha256_canonical(items)

    def resolve_citation(
        self,
        doc_id: str,
        line_start: int | None = None,
        line_end: int | None = None,
    ) -> dict[str, Any]:
        """Resolve `[doc_id]` or `[doc_id:Lstart-Lend]` deterministically to exact source text & SHA-256."""
        with self._lock:
            doc = self._documents.get(doc_id)
            if doc is None:
                return {
                    "resolved": False,
                    "error": "missing_doc_id",
                    "doc_id": doc_id,
                    "line_start": line_start,
                    "line_end": line_end,
                }

            excerpt_map = self._excerpt_lines.get(doc_id)
            if line_start is None and line_end is None:
                if excerpt_map:
                    min_ln = min(excerpt_map.keys())
                    max_ln = max(excerpt_map.keys())
                    span_text = "\n".join(excerpt_map[k] for k in sorted(excerpt_map.keys()))
                    l_start, l_end = min_ln, max_ln
                else:
                    span_text = doc.text
                    l_start = 1
                    l_end = max(1, doc.total_lines)
            else:
                l_start = int(line_start) if line_start is not None else 1
                l_end = int(line_end) if line_end is not None else l_start
                if l_start < 1 or l_end < l_start:
                    return {
                        "resolved": False,
                        "error": "invalid_line_range",
                        "doc_id": doc_id,
                        "line_start": l_start,
                        "line_end": l_end,
                    }
                if excerpt_map:
                    missing_lines = [ln for ln in range(l_start, l_end + 1) if ln not in excerpt_map]
                    if missing_lines:
                        return {
                            "resolved": False,
                            "error": "line_range_out_of_bounds",
                            "doc_id": doc_id,
                            "line_start": l_start,
                            "line_end": l_end,
                            "available_lines": [min(excerpt_map.keys()), max(excerpt_map.keys())],
                        }
                    span_text = "\n".join(excerpt_map[ln] for ln in range(l_start, l_end + 1))
                else:
                    if doc.total_lines == 0 or l_start > doc.total_lines or l_end > doc.total_lines:
                        return {
                            "resolved": False,
                            "error": "line_range_out_of_bounds",
                            "doc_id": doc_id,
                            "line_start": l_start,
                            "line_end": l_end,
                            "total_lines": doc.total_lines,
                        }
                    span_text = "\n".join(doc.lines[l_start - 1 : l_end])

            overlapping_passages = [
                {
                    "passage_id": self._passages[i].passage_id,
                    "passage_sha256": self._passages[i].passage_sha256,
                }
                for i in self._passages_by_doc.get(doc_id, [])
                if not (self._passages[i].line_end < l_start or self._passages[i].line_start > l_end)
            ]

            return {
                "resolved": True,
                "doc_id": doc_id,
                "line_start": l_start,
                "line_end": l_end,
                "citation_ref": f"[{doc_id}:L{l_start}-L{l_end}]",
                "text": span_text,
                "span_sha256": _sha256_text(span_text),
                "doc_sha256": doc.doc_sha256,
                "overlapping_passages": overlapping_passages,
            }

    # ------------------------------------------------------------------
    # Scoring Channels: Exact Okapi BM25, Char-3gram TF-IDF, Hybrid RRF
    # ------------------------------------------------------------------
    def _bm25_scores_locked(self, query: str) -> tuple[dict[int, float], dict[int, set[str]]]:
        n_docs = len(self._passages)
        if n_docs == 0:
            return {}, {}

        q_tokens = _tokenize_bm25(query)
        if not q_tokens:
            return {}, {}

        q_unique = list(dict.fromkeys(q_tokens))
        avgdl = max(self._bm25_avgdl, 1.0)
        k1 = self.bm25_k1
        b = self.bm25_b

        scores: dict[int, float] = defaultdict(float)
        matched: dict[int, set[str]] = defaultdict(set)

        for term in q_unique:
            postings = self._bm25_postings.get(term)
            if not postings:
                continue
            df = self._bm25_df[term]
            # Exact Okapi BM25 non-negative IDF: ln((N - df + 0.5) / (df + 0.5) + 1)
            idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            for idx in postings:
                tf = self._bm25_tf[idx][term]
                dl = self._bm25_dl[idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[idx] += idf * ((tf * (k1 + 1.0)) / denom)
                matched[idx].add(term)

        return dict(scores), dict(matched)

    def _tfidf_scores_locked(self, query: str) -> dict[int, float]:
        n_docs = len(self._passages)
        if n_docs == 0:
            return {}
        self._ensure_tfidf_norms_locked()

        q_feats = _extract_char_3gram_and_ident_features(query)
        if not q_feats:
            return {}

        q_weights: dict[str, float] = {}
        q_sq = 0.0
        for feat, cnt in q_feats.items():
            df = self._tfidf_df.get(feat, 0)
            if df <= 0:
                continue
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            w = (1.0 + math.log(cnt)) * idf
            q_weights[feat] = w
            q_sq += w * w

        if q_sq <= 0.0:
            return {}
        q_norm = math.sqrt(q_sq)

        dots: dict[int, float] = defaultdict(float)
        for feat, q_w in q_weights.items():
            df = self._tfidf_df[feat]
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            for idx in self._tfidf_postings[feat]:
                d_cnt = self._tfidf_raw_tf[idx][feat]
                d_w = (1.0 + math.log(d_cnt)) * idf
                dots[idx] += q_w * d_w

        cosines: dict[int, float] = {}
        for idx, dot in dots.items():
            denom = q_norm * self._tfidf_norms[idx]
            if denom > 0.0:
                cosines[idx] = min(1.0, max(0.0, dot / denom))
        return cosines

    def search_bm25(self, query: str, *, top_k: int = DEFAULT_TOP_K) -> list[RetrievalHit]:
        """Exact single-hop Okapi BM25 (`k1=1.5, b=0.75`) search."""
        k = max(1, min(int(top_k), MAX_TOP_K_LIMIT))
        with self._lock:
            bm25_scores, matched = self._bm25_scores_locked(query)
            ranked = sorted(
                bm25_scores.keys(),
                key=lambda i: (-bm25_scores[i], self._passages[i].doc_id, self._passages[i].line_start),
            )[:k]
            return [
                RetrievalHit(
                    passage=self._passages[idx],
                    bm25_score=bm25_scores[idx],
                    tfidf_score=0.0,
                    rrf_score=1.0 / (self.rrf_k + rank),
                    bm25_rank=rank,
                    tfidf_rank=None,
                    matched_terms=tuple(sorted(matched.get(idx, ()))),
                    hop=1,
                )
                for rank, idx in enumerate(ranked, start=1)
            ]

    def search_tfidf(self, query: str, *, top_k: int = DEFAULT_TOP_K) -> list[RetrievalHit]:
        """Single-hop character 3-gram & technical identifier TF-IDF cosine search."""
        k = max(1, min(int(top_k), MAX_TOP_K_LIMIT))
        with self._lock:
            tfidf_scores = self._tfidf_scores_locked(query)
            ranked = sorted(
                tfidf_scores.keys(),
                key=lambda i: (-tfidf_scores[i], self._passages[i].doc_id, self._passages[i].line_start),
            )[:k]
            return [
                RetrievalHit(
                    passage=self._passages[idx],
                    bm25_score=0.0,
                    tfidf_score=tfidf_scores[idx],
                    rrf_score=1.0 / (self.rrf_k + rank),
                    bm25_rank=None,
                    tfidf_rank=rank,
                    matched_terms=(),
                    hop=1,
                )
                for rank, idx in enumerate(ranked, start=1)
            ]

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int | None = None,
        w_bm25: float = 1.0,
        w_tfidf: float = 1.0,
        hop: int = 1,
        bridging_entities_used: Sequence[str] = (),
        exclude_passage_ids: set[str] | frozenset[str] = frozenset(),
    ) -> list[RetrievalHit]:
        """Hybrid Okapi BM25 + Char 3-gram/Identifier TF-IDF fused via Reciprocal Rank Fusion."""
        k = max(1, min(int(top_k), MAX_TOP_K_LIMIT))
        rk = int(rrf_k) if rrf_k is not None else self.rrf_k
        if rk < 1:
            raise ValueError("rrf_k must be >= 1")

        with self._lock:
            bm25_scores, matched = self._bm25_scores_locked(query)
            tfidf_scores = self._tfidf_scores_locked(query)

            bm25_order = sorted(
                (i for i, s in bm25_scores.items() if s > 0.0),
                key=lambda i: (-bm25_scores[i], self._passages[i].doc_id, self._passages[i].line_start),
            )
            tfidf_order = sorted(
                (i for i, s in tfidf_scores.items() if s > 0.0),
                key=lambda i: (-tfidf_scores[i], self._passages[i].doc_id, self._passages[i].line_start),
            )

            bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
            tfidf_rank_map = {idx: rank for rank, idx in enumerate(tfidf_order, start=1)}

            all_indices = set(bm25_rank_map.keys()) | set(tfidf_rank_map.keys())
            scored: list[tuple[float, float, float, str, int, int]] = []
            for idx in all_indices:
                p = self._passages[idx]
                if p.passage_id in exclude_passage_ids:
                    continue
                r_b = bm25_rank_map.get(idx)
                r_t = tfidf_rank_map.get(idx)
                rrf = (w_bm25 / (rk + r_b) if r_b is not None else 0.0) + (
                    w_tfidf / (rk + r_t) if r_t is not None else 0.0
                )
                scored.append((rrf, bm25_scores.get(idx, 0.0), tfidf_scores.get(idx, 0.0), p.doc_id, p.line_start, idx))

            scored.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3], t[4]))
            hits: list[RetrievalHit] = []
            bridges_tuple = tuple(bridging_entities_used)
            for rrf, b_sc, t_sc, _did, _ls, idx in scored[:k]:
                hits.append(
                    RetrievalHit(
                        passage=self._passages[idx],
                        bm25_score=b_sc,
                        tfidf_score=t_sc,
                        rrf_score=rrf,
                        bm25_rank=bm25_rank_map.get(idx),
                        tfidf_rank=tfidf_rank_map.get(idx),
                        matched_terms=tuple(sorted(matched.get(idx, ()))),
                        hop=hop,
                        bridging_entities_used=bridges_tuple,
                    )
                )
            return hits

    # ------------------------------------------------------------------
    # Multi-Hop Iterative Query Decomposition
    # ------------------------------------------------------------------
    def _candidate_unvisited_doc_reach_locked(
        self,
        entity_text: str,
        visited_doc_ids: set[str],
    ) -> int:
        """Count distinct unvisited doc_ids that match an entity via BM25 or exact identifier postings."""
        unvisited_docs: set[str] = set()
        low = entity_text.lower().strip()
        if not low:
            return 0

        # Direct doc_id match (highest-signal cross-document bridge)
        if entity_text in self._documents and entity_text not in visited_doc_ids:
            unvisited_docs.add(entity_text)

        # Exact identifier feature match
        for feat in (f"id:{low}", f"id:{low.replace('sha256:', '')[:12]}"):
            for idx in self._tfidf_postings.get(feat, ()):
                did = self._passages[idx].doc_id
                if did not in visited_doc_ids:
                    unvisited_docs.add(did)

        # BM25 token intersection for multi-token entities (or single token)
        toks = _tokenize_bm25(entity_text)
        if toks:
            doc_sets: list[set[str]] = []
            for tok in toks[:4]:
                dset = {
                    self._passages[idx].doc_id
                    for idx in self._bm25_postings.get(tok, ())
                    if self._passages[idx].doc_id not in visited_doc_ids
                }
                if dset:
                    doc_sets.append(dset)
            if doc_sets:
                common = set.intersection(*doc_sets) if len(doc_sets) > 1 else doc_sets[0]
                unvisited_docs.update(common)

        return len(unvisited_docs)

    def _extract_corpus_rare_bridges_locked(
        self,
        passages: Sequence[Passage],
        visited_doc_ids: set[str],
        seen_bridge_lows: set[str],
    ) -> list[BridgeEntity]:
        """Find high-IDF tokens present in `passages` that also occur in at least one unvisited doc."""
        n_passages = len(self._passages)
        n_docs = len(self._documents)
        if n_passages == 0 or n_docs < 2:
            return []
        max_doc_df = max(2, int(0.5 * n_docs))
        rare_bridges: dict[str, BridgeEntity] = {}

        for p in passages:
            toks = _tokenize_bm25(p.text)
            for tok in set(toks):
                if len(tok) < 3 or tok in _STOPWORDS or tok in seen_bridge_lows:
                    continue
                if tok.isdigit() and len(tok) < 4:
                    continue
                postings = self._bm25_postings.get(tok, ())
                all_tok_docs = {self._passages[idx].doc_id for idx in postings}
                doc_df = len(all_tok_docs)
                if doc_df < 2 or doc_df > max_doc_df:
                    continue
                unvisited_docs = all_tok_docs - visited_doc_ids
                if not unvisited_docs:
                    continue
                df = self._bm25_df.get(tok, 1)
                idf = math.log(((n_passages - df + 0.5) / (df + 0.5)) + 1.0)
                # Prefer rare terms bridging to 1-2 specific target documents
                specificity = 1.0 / math.sqrt(len(unvisited_docs))
                score = 2.0 + idf * specificity
                prev = rare_bridges.get(tok)
                if prev is None or score > prev.score:
                    rare_bridges[tok] = BridgeEntity(
                        text=tok,
                        kind="corpus_rare_bridge",
                        score=score,
                        source_doc_id=p.doc_id,
                        source_passage_id=p.passage_id,
                    )

        return sorted(rare_bridges.values(), key=lambda b: (-b.score, b.text))[:6]

    def multi_hop_retrieve(
        self,
        query: str,
        *,
        max_hops: int = DEFAULT_MAX_HOPS,
        top_k: int = DEFAULT_TOP_K,
        per_hop_k: int = 3,
        max_chars: int = DEFAULT_MAX_CHARS_BUDGET,
        max_tokens: int | None = None,
        rrf_k: int | None = None,
    ) -> MultiHopResult:
        """Iteratively decompose and expand a query across multiple documents via bridging entities.

        Hop 1 runs hybrid BM25 + char-3gram TF-IDF + RRF on the original query.
        Each subsequent hop extracts typed bridging entities and high-IDF corpus bridges
        from newly discovered passages and executes targeted expansion queries, linking
        cross-document evidence chains (e.g. Doc A -> Doc B -> Doc C) strictly within
        `max_chars` (and optional `max_tokens`).
        """
        q = str(query or "").strip()
        if not q:
            raise ValueError("query must be a non-empty string")
        hops_cap = max(1, min(int(max_hops), MAX_HOPS_LIMIT))
        k_final = max(1, min(int(top_k), MAX_TOP_K_LIMIT))
        k_hop = max(1, min(int(per_hop_k), 12))
        char_budget = max(120, int(max_chars))
        token_budget = int(max_tokens) if max_tokens is not None else None
        if token_budget is not None and token_budget < 20:
            raise ValueError("max_tokens must be >= 20 when specified")

        with self._lock:
            all_hits_by_pid: dict[str, RetrievalHit] = {}
            visited_pids: set[str] = set()
            visited_docs: set[str] = set()
            seen_bridge_lows: set[str] = set(_tokenize_bm25(q))
            hop_traces: list[HopTrace] = []
            entity_chain: list[EntityChainEdge] = []

            # --- Hop 1: Direct hybrid query ---
            hop1_hits = self.search_hybrid(q, top_k=k_hop, rrf_k=rrf_k, hop=1)
            frontier_hits: list[RetrievalHit] = []
            for h in hop1_hits:
                all_hits_by_pid[h.passage.passage_id] = h
                visited_pids.add(h.passage.passage_id)
                visited_docs.add(h.passage.doc_id)
                frontier_hits.append(h)

            hop_traces.append(
                HopTrace(
                    hop=1,
                    subqueries=(q,),
                    bridging_entities_extracted=(),
                    new_passage_ids=tuple(h.passage.passage_id for h in frontier_hits),
                    new_doc_ids=tuple(dict.fromkeys(h.passage.doc_id for h in frontier_hits)),
                )
            )
            hops_executed = 1

            # --- Hop 2..max_hops: Bridging entity extraction & targeted expansion ---
            for hop_num in range(2, hops_cap + 1):
                if not frontier_hits:
                    break

                # Extract typed bridging entities from frontier passages
                extracted: dict[str, BridgeEntity] = {}
                for h in frontier_hits:
                    p = h.passage
                    for ent in extract_bridging_entities(
                        p.text,
                        source_doc_id=p.doc_id,
                        source_passage_id=p.passage_id,
                        exclude_terms=seen_bridge_lows,
                        max_entities=16,
                    ):
                        low = ent.text.lower()
                        if low in seen_bridge_lows:
                            continue
                        prev = extracted.get(low)
                        if prev is None or ent.score > prev.score:
                            extracted[low] = ent

                # Also extract rare high-IDF cross-document corpus bridges
                for rare_ent in self._extract_corpus_rare_bridges_locked(
                    [h.passage for h in frontier_hits],
                    visited_docs,
                    seen_bridge_lows,
                ):
                    low = rare_ent.text.lower()
                    if low not in extracted:
                        extracted[low] = rare_ent

                if not extracted:
                    break

                # Rank bridges strongly favoring entities that reach unvisited documents
                ranked_bridges: list[tuple[float, int, BridgeEntity]] = []
                for ent in extracted.values():
                    reach = self._candidate_unvisited_doc_reach_locked(ent.text, visited_docs)
                    # Strong boost for bridges that cross into 1..3 unvisited documents
                    reach_bonus = (6.0 / math.sqrt(reach)) if reach > 0 else 0.0
                    total_score = ent.score + reach_bonus
                    ranked_bridges.append((total_score, reach, ent))

                ranked_bridges.sort(key=lambda t: (-t[0], -t[1], t[2].text.lower()))
                # Keep bridges with unvisited reach first; fall back to top structural bridges
                reaching = [t[2] for t in ranked_bridges if t[1] > 0][:MAX_BRIDGES_PER_HOP]
                selected_bridges = reaching if reaching else [t[2] for t in ranked_bridges[:6]]

                if not selected_bridges:
                    break

                for b in selected_bridges:
                    seen_bridge_lows.add(b.text.lower())

                # Run targeted per-bridge subqueries + combined bridge query, fuse via RRF
                subqueries: list[str] = []
                sub_hits_by_pid: dict[str, list[tuple[RetrievalHit, BridgeEntity | None]]] = defaultdict(list)

                # Individual targeted queries for top bridges prevent high-value codes/hashes
                # from being diluted by unrelated terms
                for b in selected_bridges[:6]:
                    subq = b.text
                    subqueries.append(subq)
                    b_hits = self.search_hybrid(
                        subq,
                        top_k=k_hop,
                        rrf_k=rrf_k,
                        hop=hop_num,
                        bridging_entities_used=(b.text,),
                        exclude_passage_ids=visited_pids,
                    )
                    for bh in b_hits:
                        sub_hits_by_pid[bh.passage.passage_id].append((bh, b))

                # Combined bridge query reinforces passages that satisfy multiple bridges
                if len(selected_bridges) >= 2:
                    combined_q = " ".join(b.text for b in selected_bridges[:6])
                    subqueries.append(combined_q)
                    c_hits = self.search_hybrid(
                        combined_q,
                        top_k=k_hop,
                        rrf_k=rrf_k,
                        hop=hop_num,
                        bridging_entities_used=tuple(b.text for b in selected_bridges[:6]),
                        exclude_passage_ids=visited_pids,
                    )
                    for ch in c_hits:
                        sub_hits_by_pid[ch.passage.passage_id].append((ch, None))

                if not sub_hits_by_pid:
                    break

                # Fuse sub-query hits for this hop, preferring new documents
                fused_hop_hits: list[RetrievalHit] = []
                best_bridge_for_pid: dict[str, BridgeEntity] = {}
                for pid, entries in sub_hits_by_pid.items():
                    # Sum RRF contributions across matching bridge subqueries
                    rrf_sum = sum(h.rrf_score for h, _ in entries)
                    best_entry_hit = max((h for h, _ in entries), key=lambda x: (x.rrf_score, x.bm25_score, x.tfidf_score))
                    bridges_used: list[str] = []
                    chosen_bridge: BridgeEntity | None = None
                    for h, b_ent in entries:
                        if b_ent is not None:
                            if b_ent.text not in bridges_used:
                                bridges_used.append(b_ent.text)
                            if chosen_bridge is None or b_ent.score > chosen_bridge.score:
                                chosen_bridge = b_ent
                        else:
                            for bt in h.bridging_entities_used:
                                if bt not in bridges_used:
                                    bridges_used.append(bt)

                    # Mild bonus for crossing into a previously unvisited document
                    new_doc_mult = 1.25 if best_entry_hit.passage.doc_id not in visited_docs else 1.0
                    fused_hit = RetrievalHit(
                        passage=best_entry_hit.passage,
                        bm25_score=best_entry_hit.bm25_score,
                        tfidf_score=best_entry_hit.tfidf_score,
                        rrf_score=rrf_sum * new_doc_mult,
                        bm25_rank=best_entry_hit.bm25_rank,
                        tfidf_rank=best_entry_hit.tfidf_rank,
                        matched_terms=best_entry_hit.matched_terms,
                        hop=hop_num,
                        bridging_entities_used=tuple(bridges_used),
                    )
                    fused_hop_hits.append(fused_hit)
                    if chosen_bridge is not None:
                        best_bridge_for_pid[pid] = chosen_bridge

                fused_hop_hits.sort(
                    key=lambda h: (
                        0 if h.passage.doc_id not in visited_docs else 1,
                        -h.rrf_score,
                        -h.bm25_score,
                        h.passage.doc_id,
                        h.passage.line_start,
                    )
                )

                next_frontier = fused_hop_hits[:k_hop]
                if not next_frontier:
                    break

                hops_executed = hop_num
                new_docs_this_hop: list[str] = []
                for h in next_frontier:
                    pid = h.passage.passage_id
                    all_hits_by_pid[pid] = h
                    visited_pids.add(pid)
                    if h.passage.doc_id not in visited_docs:
                        visited_docs.add(h.passage.doc_id)
                        new_docs_this_hop.append(h.passage.doc_id)

                    bridge_src = best_bridge_for_pid.get(pid)
                    if bridge_src is None and selected_bridges:
                        bridge_src = selected_bridges[0]
                    if bridge_src is not None and bridge_src.source_passage_id != pid:
                        entity_chain.append(
                            EntityChainEdge(
                                hop=hop_num,
                                from_doc_id=bridge_src.source_doc_id,
                                from_passage_id=bridge_src.source_passage_id,
                                bridge_entity=bridge_src.text,
                                bridge_kind=bridge_src.kind,
                                to_doc_id=h.passage.doc_id,
                                to_passage_id=pid,
                            )
                        )

                hop_traces.append(
                    HopTrace(
                        hop=hop_num,
                        subqueries=tuple(subqueries),
                        bridging_entities_extracted=tuple(selected_bridges),
                        new_passage_ids=tuple(h.passage.passage_id for h in next_frontier),
                        new_doc_ids=tuple(new_docs_this_hop),
                    )
                )
                frontier_hits = next_frontier

            # --- Budgeted Context Pack Assembly (preserving multi-hop chain coverage) ---
            # Round-robin pick highest-scoring hit from each hop first so Hop 1, Hop 2, Hop 3
            # chain links are all represented before adding secondary hits.
            hits_by_hop: dict[int, list[RetrievalHit]] = defaultdict(list)
            for h in all_hits_by_pid.values():
                hits_by_hop[h.hop].append(h)
            for hop_id in hits_by_hop:
                hits_by_hop[hop_id].sort(
                    key=lambda h: (-h.rrf_score, -h.bm25_score, h.passage.doc_id, h.passage.line_start)
                )

            ordered_candidates: list[RetrievalHit] = []
            max_len = max((len(v) for v in hits_by_hop.values()), default=0)
            for slot in range(max_len):
                for hop_id in sorted(hits_by_hop.keys()):
                    bucket = hits_by_hop[hop_id]
                    if slot < len(bucket):
                        ordered_candidates.append(bucket[slot])

            selected_hits: list[RetrievalHit] = []
            blocks: list[str] = []
            used_chars = 0
            used_tokens = 0
            truncated_count = 0

            for h in ordered_candidates:
                if len(selected_hits) >= k_final:
                    truncated_count += 1
                    continue
                p = h.passage
                block = (
                    f"=== {p.citation_ref} | hop={h.hop} | section={p.section_heading} "
                    f"| sha256={p.passage_sha256[:16]} ===\n{p.text}"
                )
                sep_len = 2 if blocks else 0
                projected_chars = used_chars + sep_len + len(block)
                projected_tokens = used_tokens + _estimate_tokens(block)

                fits_chars = projected_chars <= char_budget
                fits_tokens = token_budget is None or projected_tokens <= token_budget

                if fits_chars and fits_tokens:
                    blocks.append(block)
                    selected_hits.append(h)
                    used_chars = projected_chars
                    used_tokens = projected_tokens
                else:
                    truncated_count += 1

            context_pack = "\n\n".join(blocks)
            used_chars = len(context_pack)
            used_tokens = _estimate_tokens(context_pack) if context_pack else 0

            discovered_docs = tuple(dict.fromkeys(h.passage.doc_id for h in selected_hits))

            return MultiHopResult(
                query=q,
                hops_executed=hops_executed,
                max_hops=hops_cap,
                hits=tuple(selected_hits),
                hop_traces=tuple(hop_traces),
                entity_chain=tuple(entity_chain),
                discovered_doc_ids=discovered_docs,
                context_pack=context_pack,
                budget_max_chars=char_budget,
                used_chars=used_chars,
                budget_max_tokens=token_budget,
                used_tokens=used_tokens,
                truncated_count=truncated_count,
            )


# ---------------------------------------------------------------------------
# Depth-Aware Parsers for Citations, Claims, Quotes, and Numeric Values
# ---------------------------------------------------------------------------
def extract_citations(
    text: str,
    *,
    known_doc_ids: set[str] | frozenset[str] = frozenset(),
) -> list[CitationRef]:
    """Depth-aware parser for inline citations (`[doc_id:L10-L20]`, `[doc_id:L10]`, `[doc_id]`).

    Ignores Markdown links `[label](url)`, JSON arrays `[1, 2]`, and single-letter math
    brackets `[x]` unless they explicitly match a known document ID.
    """
    citations: list[CitationRef] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "[":
            i += 1
            continue
        # Find matching closing bracket without crossing newlines or nested brackets
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            ch = text[j]
            if ch == "\n":
                break
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            j += 1
        if depth != 0:
            i += 1
            continue

        # Skip Markdown links `[text](url)`
        if j < n and text[j] == "(":
            i = j
            continue

        inner = text[i + 1 : j - 1].strip()
        if not inner:
            i = j
            continue

        # Split multiple citations inside one bracket by comma or semicolon
        raw_parts = [p.strip() for p in re.split(r"[,;]+", inner) if p.strip()]
        parsed_parts: list[CitationRef] = []
        all_valid = True
        for part in raw_parts:
            m = _SINGLE_CITE_RE.match(part)
            if not m:
                all_valid = False
                break
            doc_id = m.group("doc_id")
            has_line_spec = m.group("l_start") is not None or m.group("n_start") is not None
            if not has_line_spec:
                # Avoid false positives on single chars `[x]` or bare numbers `[1]` unless known doc_id
                if doc_id not in known_doc_ids:
                    if _BARE_SINGLE_CHAR_OR_NUMBER_RE.match(doc_id):
                        all_valid = False
                        break
                    # Require identifier-like structure (has separator/digit/file-ext, or length >= 3)
                    # while avoiding plain common English words like `[note]` or `[optional]`
                    if (
                        len(doc_id) < 2
                        or doc_id.lower() in _STOPWORDS
                        or doc_id.lower() in {"note", "todo", "optional", "required", "none", "null", "true", "false", "sic", "citation", "source"}
                    ):
                        all_valid = False
                        break

            l_start: int | None = None
            l_end: int | None = None
            if m.group("l_start") is not None:
                l_start = int(m.group("l_start"))
                l_end = int(m.group("l_end")) if m.group("l_end") is not None else l_start
            elif m.group("n_start") is not None:
                l_start = int(m.group("n_start"))
                l_end = int(m.group("n_end"))

            parsed_parts.append(
                CitationRef(
                    raw=text[i:j],
                    doc_id=doc_id,
                    line_start=l_start,
                    line_end=l_end,
                    span_start=i,
                    span_end=j,
                )
            )

        if all_valid and parsed_parts:
            citations.extend(parsed_parts)
        i = j

    return citations


def extract_quotes(text: str, *, min_chars: int = 3) -> list[tuple[str, int, int]]:
    """Depth-aware extractor for double-quoted spans (`"..."` and curly `“...”`)."""
    norm = _normalize_smart_quotes(text)
    quotes: list[tuple[str, int, int]] = []
    n = len(norm)
    i = 0
    while i < n:
        if norm[i] == '"':
            # Skip escaped quotes
            if i > 0 and norm[i - 1] == "\\":
                i += 1
                continue
            j = i + 1
            while j < n:
                if norm[j] == '"' and norm[j - 1] != "\\":
                    break
                j += 1
            if j < n and norm[j] == '"':
                inner = norm[i + 1 : j]
                cleaned = inner.strip()
                if len(cleaned) >= min_chars and any(ch.isalnum() for ch in cleaned):
                    quotes.append((inner, i, j + 1))
                i = j + 1
                continue
        i += 1
    return quotes


def _collect_ignored_numeric_spans(
    text: str,
    citations: Sequence[CitationRef],
) -> list[tuple[int, int]]:
    """Collect character spans that are citations or non-measurement identifiers."""
    spans: list[tuple[int, int]] = [(c.span_start, c.span_end) for c in citations]
    for pat in _IGNORED_NUMERIC_SPAN_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def _span_overlaps(start: int, end: int, blocked: Sequence[tuple[int, int]]) -> bool:
    for b_start, b_end in blocked:
        if start < b_end and end > b_start:
            return True
    return False


def extract_numeric_claims(
    text: str,
    *,
    citations: Sequence[CitationRef] | None = None,
) -> list[NumericClaim]:
    """Extract quantitative numeric claims + canonical units as exact `Decimal` values."""
    cites = list(citations) if citations is not None else extract_citations(text)
    blocked = _collect_ignored_numeric_spans(text, cites)
    claims: list[NumericClaim] = []

    for m in _NUMERIC_CLAIM_RE.finditer(text):
        start, end = m.start(), m.end()
        if _span_overlaps(start, end, blocked):
            continue

        mantissa = m.group("mantissa").replace(",", "")
        sign = m.group("sign") or ""
        # Avoid capturing a hyphen acting as a word separator (e.g., `foo-5` already blocked,
        # or `10-20` range hyphen between two numbers)
        if sign == "-" and start > 0 and text[start - 1].isalnum():
            sign = ""

        sci_e = m.group("sci_e")
        sci_ten = m.group("sci_ten")
        if sci_e:
            dec_str = f"{sign}{mantissa}{sci_e}"
        elif sci_ten:
            dec_str = f"{sign}{mantissa}e{sci_ten}"
        else:
            dec_str = f"{sign}{mantissa}"

        try:
            val = Decimal(dec_str)
        except InvalidOperation:
            continue

        currency = m.group("currency") or ""
        raw_unit = m.group("tight_unit") or m.group("space_unit") or currency
        norm_unit = _canonicalize_unit(raw_unit)

        # Guard against lone `"1"` / `"2"` bullet prefixes if at start of a numbered list item
        if start == 0 and end < len(text) and text[end : end + 2] in {". ", ") "} and not raw_unit:
            continue

        claims.append(
            NumericClaim(
                raw=m.group(0).strip(),
                value=val,
                raw_unit=raw_unit,
                normalized_unit=norm_unit,
                span_start=start,
                span_end=end,
            )
        )

    return claims


def segment_claims(draft_text: str) -> list[str]:
    """Depth-aware sentence/bullet claim segmenter.

    Never splits inside double quotes, `[...]` citations, `(...)` parens, decimal numbers,
    scientific notation, file names (`report.md`), or abbreviations (`e.g.`, `Eq.`).
    """
    norm = _normalize_newlines(draft_text)
    claims: list[str] = []

    for raw_line in norm.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Skip pure Markdown headings, horizontal rules, and code fence markers
        if _MD_HEADING_RE.match(stripped):
            continue
        if re.match(r"^(?:[-*_]{3,}|`{3,}|~{3,})$", stripped):
            continue

        # Strip leading markdown bullet / numbered list prefix cleanly
        line = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", stripped).strip()
        if not line:
            continue

        # Character-level state machine respecting quotes and bracket depth
        in_quote = False
        bracket_depth = 0
        paren_depth = 0
        seg_start = 0
        n = len(line)
        i = 0

        while i < n:
            ch = line[i]
            if ch in ('"', "\u201c", "\u201d"):
                if i == 0 or line[i - 1] != "\\":
                    in_quote = not in_quote
                i += 1
                continue
            if not in_quote:
                if ch == "[":
                    bracket_depth += 1
                elif ch == "]" and bracket_depth > 0:
                    bracket_depth -= 1
                elif ch == "(":
                    paren_depth += 1
                elif ch == ")" and paren_depth > 0:
                    paren_depth -= 1
                elif ch in ".!?" and bracket_depth == 0 and paren_depth == 0:
                    # Check if followed by whitespace + sentence start (or end of line)
                    nxt = line[i + 1] if (i + 1) < n else ""
                    # Do NOT split decimals (`15.69`), file extensions (`doc.md`), or `...`
                    if ch == "." and nxt and not nxt.isspace():
                        i += 1
                        continue
                    # Do NOT split abbreviations (`e.g.`, `Eq.`, `Fig.`, `et al.`)
                    if ch == ".":
                        token_start = i - 1
                        while token_start >= seg_start and not line[token_start].isspace():
                            token_start -= 1
                        word_with_dot = line[token_start + 1 : i + 1].lower().strip("([\"'")
                        if word_with_dot in _ABBREVIATIONS:
                            i += 1
                            continue
                        # Also avoid splitting single-letter initials like `A.` followed by capitalized name
                        if len(word_with_dot) == 2 and word_with_dot[0].isalpha():
                            i += 1
                            continue
                    # Include trailing closing quote/bracket if immediately attached (`."` or `.)`)
                    end_pos = i + 1
                    while end_pos < n and line[end_pos] in ('"', "'", "\u201d", ")"):
                        end_pos += 1
                    # Include trailing citation directly after sentence period if present (`... [doc:L1].` handled naturally;
                    # what about `Sentence. [doc:L1]`? Only attach if there's nothing else in the line)
                    segment = line[seg_start:end_pos].strip()
                    if segment:
                        claims.append(segment)
                    seg_start = end_pos
                    while seg_start < n and line[seg_start].isspace():
                        seg_start += 1
                    i = seg_start
                    continue
            i += 1

        tail = line[seg_start:].strip()
        if tail:
            # If the tail is purely a trailing citation belonging to the previous sentence, merge it
            if claims and re.fullmatch(r"(?:\[[^\[\]]+\]\s*\.?\s*)+", tail):
                claims[-1] = f"{claims[-1]} {tail}"
            else:
                claims.append(tail)

    return claims


def _extract_strong_identifiers_for_parity(
    text: str,
    citations: Sequence[CitationRef],
) -> list[str]:
    """Extract high-specificity identifiers (arXiv IDs, long hex digests, hyphenated codes) outside citations."""
    blocked = [(c.span_start, c.span_end) for c in citations]
    found: dict[str, str] = {}

    for pat in (_ARXIV_RE, _HYPHEN_CODE_RE):
        for m in pat.finditer(text):
            if not _span_overlaps(m.start(), m.end(), blocked):
                val = m.group(0).strip()
                if len(val) >= 4:
                    found[val.lower()] = val

    for m in _SHA_HEX_RE.finditer(text):
        if _span_overlaps(m.start(), m.end(), blocked):
            continue
        h = m.group(1)
        if any(c in "abcdefABCDEF" for c in h) and any(c.isdigit() for c in h):
            found[h.lower()] = h

    return list(found.values())


def _is_auditable_uncited_claim(
    claim_text: str,
    quotes: Sequence[tuple[str, int, int]],
    numbers: Sequence[NumericClaim],
    strong_ids: Sequence[str],
) -> bool:
    """Distinguish factual uncited assertions from benign structural/transitional prose."""
    if quotes or numbers or strong_ids:
        return True
    # Short meta-openers ending in ':' like "Summary:" or "Below are the findings:" are structural
    if claim_text.endswith(":") and len(claim_text.split()) <= 8:
        return False
    tokens = _tokenize_bm25(claim_text)
    if len(tokens) < 3:
        return False
    raw_words = {w.lower().strip(".,;:!?\"'()") for w in claim_text.split()}
    if raw_words & _FACTUAL_VERBS:
        return True
    return False


def _has_negation(text: str) -> bool:
    words = {w.lower().strip(".,;:!?\"'()[]") for w in re.split(r"[\s/\-]+", text) if w}
    return bool(words & _NEGATION_TOKENS)


def _best_quote_window_similarity(norm_quote: str, norm_source: str) -> float:
    """Compute best sliding-window SequenceMatcher similarity for diagnostic feedback."""
    if not norm_quote or not norm_source:
        return 0.0
    if norm_quote in norm_source:
        return 1.0
    q_len = len(norm_quote)
    s_len = len(norm_source)
    if s_len <= q_len * 2:
        return difflib.SequenceMatcher(None, norm_quote, norm_source).ratio()
    best = 0.0
    step = max(1, q_len // 4)
    win = int(q_len * 1.25)
    for start in range(0, max(1, s_len - q_len + 1), step):
        sub = norm_source[start : start + win]
        r = difflib.SequenceMatcher(None, norm_quote, sub).ratio()
        if r > best:
            best = r
    return best


def _numbers_equal(a: Decimal, b: Decimal, rel_tol: float) -> bool:
    if a == b:
        return True
    if rel_tol <= 0.0:
        return False
    denom = max(abs(a), abs(b))
    if denom == 0:
        return True
    return float(abs(a - b) / denom) <= rel_tol


def _format_decimal_clean(val: Decimal) -> str:
    if val == val.to_integral_value() and abs(val) < Decimal("1e12"):
        return str(val.to_integral_value())
    return str(val.normalize())


# ---------------------------------------------------------------------------
# Zero-Trust Citation, Quote & Numeric Claim Auditor
# ---------------------------------------------------------------------------
def _coerce_corpus_index(
    sources: GroundedCorpusIndex | Mapping[str, str] | Sequence[Mapping[str, Any]],
) -> GroundedCorpusIndex:
    if isinstance(sources, GroundedCorpusIndex):
        return sources
    idx = GroundedCorpusIndex()
    idx.add_documents(sources)
    return idx


def _build_audit_receipt_payload(
    *,
    schema_version: str,
    draft_sha256: str,
    corpus_fingerprint_sha256: str,
    total_claims: int,
    status_counts: Mapping[str, int],
    grounding_score: float,
    all_verified: bool,
    claims: Sequence[Mapping[str, Any]],
    kalai_abstain_advisory: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "draft_sha256": draft_sha256,
        "corpus_fingerprint_sha256": corpus_fingerprint_sha256,
        "total_claims": total_claims,
        "status_counts": {k: int(status_counts.get(k, 0)) for k in VALID_CLAIM_STATUSES},
        "grounding_score": round(float(grounding_score), 6),
        "all_verified": bool(all_verified),
        "claims": list(claims),
        "kalai_abstain_advisory": dict(kalai_abstain_advisory),
    }


def audit_claims_against_sources(
    draft_text: str,
    sources: GroundedCorpusIndex | Mapping[str, str] | Sequence[Mapping[str, Any]],
    *,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
    require_citation_for_numbers: bool = True,
    require_citation_for_quotes: bool = True,
    numeric_rel_tol: float = 0.0,
    min_lexical_overlap: float = 0.25,
) -> AuditReport:
    """Zero-trust verification of every claim, quote, citation, and number in `draft_text`.

    STRICT OWNER-SOVEREIGN INVARIANT:
      - Returns read-only advisory telemetry (`advisory_only=True`, `blocks_response=False`,
        `mutates_response=False`, `owner_sovereign=True`).
      - Preserves `draft_text` verbatim without ever mutating, blocking, or refusing.
    """
    if not isinstance(draft_text, str):
        raise TypeError("draft_text must be a string")
    if len(draft_text) > MAX_DRAFT_CHARS:
        raise ValueError(f"draft_text exceeds MAX_DRAFT_CHARS ({len(draft_text)} > {MAX_DRAFT_CHARS})")
    t = float(abstention_threshold)
    if not (0.0 < t < 1.0):
        raise ValueError(f"abstention_threshold must be in (0.0, 1.0), got {t}")
    if numeric_rel_tol < 0.0:
        raise ValueError("numeric_rel_tol must be >= 0.0")

    index = _coerce_corpus_index(sources)
    known_doc_ids = set(index.document_ids)
    draft_sha256 = _sha256_text(draft_text)
    corpus_fp = index.corpus_fingerprint_sha256()

    raw_claims = segment_claims(draft_text)
    audited_items: list[ClaimAuditItem] = []

    # Pre-cache normalized full documents for diagnostic "found_elsewhere" quote hints
    norm_full_docs: dict[str, str] = {}
    for did in known_doc_ids:
        doc_obj = index.get_document(did)
        if doc_obj is not None:
            norm_full_docs[did] = _normalize_ws(_normalize_smart_quotes(doc_obj.text))

    claim_idx = 0
    for claim_text in raw_claims:
        citations = extract_citations(claim_text, known_doc_ids=known_doc_ids)
        quotes = extract_quotes(claim_text)
        numbers = extract_numeric_claims(claim_text, citations=citations)
        strong_ids = _extract_strong_identifiers_for_parity(claim_text, citations)

        if not citations:
            # Decide whether this uncited sentence is a factual assertion
            needs_cite = (
                (require_citation_for_numbers and bool(numbers))
                or (require_citation_for_quotes and bool(quotes))
                or _is_auditable_uncited_claim(claim_text, quotes, numbers, strong_ids)
            )
            if not needs_cite:
                continue

            reasons: list[str] = ["factual_claim_missing_inline_citation"]
            if quotes:
                reasons.append(f"uncited_quotes={len(quotes)}")
            if numbers:
                reasons.append(f"uncited_numbers={len(numbers)}")
            if strong_ids:
                reasons.append(f"uncited_identifiers={len(strong_ids)}")

            claim_idx += 1
            audited_items.append(
                ClaimAuditItem(
                    claim_index=claim_idx,
                    claim_text=claim_text,
                    status="UNCITED_FACT",
                    flags=("UNCITED_FACT",),
                    citations=(),
                    resolved_sources=(),
                    quote_checks=(),
                    numeric_checks=(),
                    lexical_support_ratio=0.0,
                    polarity_mismatch=False,
                    mismatched_identifiers=(),
                    reasons=tuple(reasons),
                )
            )
            continue

        # Claim has inline citation(s): resolve every cited reference
        claim_idx += 1
        resolved_entries: list[dict[str, Any]] = []
        unresolved_reasons: list[str] = []
        valid_source_texts: list[tuple[str, str, str]] = []  # (citation_ref, raw_text, norm_ws_text)

        for cite in citations:
            res = index.resolve_citation(cite.doc_id, cite.line_start, cite.line_end)
            if not res["resolved"]:
                unresolved_reasons.append(f"{res['error']}:{cite.canonical}")
            else:
                resolved_entries.append(
                    {
                        "citation_ref": res["citation_ref"],
                        "doc_id": res["doc_id"],
                        "line_start": res["line_start"],
                        "line_end": res["line_end"],
                        "span_sha256": res["span_sha256"],
                        "doc_sha256": res["doc_sha256"],
                        "overlapping_passages": res["overlapping_passages"],
                    }
                )
                norm_src = _normalize_ws(_normalize_smart_quotes(res["text"]))
                valid_source_texts.append((res["citation_ref"], res["text"], norm_src))

        flags_list: list[str] = []
        reasons_list: list[str] = []

        if unresolved_reasons:
            flags_list.append("UNSUPPORTED_CITATION")
            reasons_list.extend(unresolved_reasons)

        # --- 1. Exact Verbatim Quote Check (whitespace normalization ONLY) ---
        quote_checks: list[QuoteCheck] = []
        any_misquoted = False
        for raw_q, _qs, _qe in quotes:
            norm_q = _normalize_ws(raw_q)
            matched_ref: str | None = None
            best_sim = 0.0
            for cref, _src_raw, src_norm in valid_source_texts:
                if norm_q in src_norm:
                    matched_ref = cref
                    best_sim = 1.0
                    break
                sim = _best_quote_window_similarity(norm_q, src_norm)
                if sim > best_sim:
                    best_sim = sim

            if matched_ref is not None:
                quote_checks.append(
                    QuoteCheck(
                        quote=raw_q,
                        normalized_quote=norm_q,
                        matched=True,
                        matched_citation=matched_ref,
                        best_similarity=1.0,
                        detail="exact_verbatim_match",
                    )
                )
            else:
                any_misquoted = True
                elsewhere = [
                    did for did, full_norm in sorted(norm_full_docs.items()) if norm_q in full_norm
                ]
                detail = (
                    f"quote_found_in_other_docs:{','.join(elsewhere)}"
                    if elsewhere
                    else f"verbatim_quote_mismatch(best_similarity={best_sim:.3f})"
                )
                quote_checks.append(
                    QuoteCheck(
                        quote=raw_q,
                        normalized_quote=norm_q,
                        matched=False,
                        matched_citation=None,
                        best_similarity=best_sim,
                        found_elsewhere=tuple(elsewhere),
                        detail=detail,
                    )
                )
                reasons_list.append(f"misquoted:{norm_q[:60]}")

        if any_misquoted:
            flags_list.append("MISQUOTED")

        # --- 2. Exact Decimal Numeric & Unit Parity Check ---
        source_numbers_by_ref: list[tuple[str, list[NumericClaim]]] = [
            (cref, extract_numeric_claims(src_raw, citations=()))
            for cref, src_raw, _src_norm in valid_source_texts
        ]
        all_source_numbers: list[tuple[str, NumericClaim]] = [
            (cref, num) for cref, nums in source_numbers_by_ref for num in nums
        ]

        numeric_checks: list[NumericCheck] = []
        any_numeric_mismatch = False
        for c_num in numbers:
            matched_ref = None
            unit_mismatch_candidate: tuple[str, NumericClaim] | None = None
            closest_same_unit: tuple[Decimal, str, NumericClaim] | None = None
            closest_any: tuple[Decimal, str, NumericClaim] | None = None

            for cref, s_num in all_source_numbers:
                val_eq = _numbers_equal(c_num.value, s_num.value, numeric_rel_tol)
                c_u = c_num.normalized_unit
                s_u = s_num.normalized_unit

                # Unit parity:
                # - If both specify units, units MUST match identically.
                # - If draft specifies a unit (e.g. `15.69 MB`), source MUST have that same unit
                #   (cannot match dimensionless or `GB`).
                # - If draft is dimensionless (e.g. `42`), it may match a dimensionless source
                #   number OR a source number with the same value unless unit conflict exists.
                units_compatible = (c_u == s_u) or (c_u == "" and s_u not in {"%", "USD", "EUR", "GBP"})

                if val_eq and units_compatible:
                    matched_ref = cref
                    break
                if val_eq and not units_compatible and unit_mismatch_candidate is None:
                    unit_mismatch_candidate = (cref, s_num)

                diff = abs(c_num.value - s_num.value)
                if c_u == s_u:
                    if closest_same_unit is None or diff < closest_same_unit[0]:
                        closest_same_unit = (diff, cref, s_num)
                if closest_any is None or diff < closest_any[0]:
                    closest_any = (diff, cref, s_num)

            if matched_ref is not None:
                numeric_checks.append(
                    NumericCheck(
                        claim_number=c_num,
                        matched=True,
                        mismatch_reason=None,
                        matched_citation=matched_ref,
                        closest_source_number=c_num.raw,
                        detail="exact_numeric_unit_match",
                    )
                )
            else:
                any_numeric_mismatch = True
                if unit_mismatch_candidate is not None:
                    u_cref, u_snum = unit_mismatch_candidate
                    numeric_checks.append(
                        NumericCheck(
                            claim_number=c_num,
                            matched=False,
                            mismatch_reason="unit_mismatch",
                            matched_citation=None,
                            closest_source_number=u_snum.raw,
                            detail=(
                                f"unit_mismatch: draft='{c_num.raw}' (unit={c_num.normalized_unit or 'none'}) "
                                f"vs source='{u_snum.raw}' (unit={u_snum.normalized_unit or 'none'}) in {u_cref}"
                            ),
                        )
                    )
                    reasons_list.append(f"numeric_unit_mismatch:{c_num.raw}!=source:{u_snum.raw}")
                else:
                    closest = closest_same_unit or closest_any
                    closest_str = closest[2].raw if closest is not None else None
                    closest_ref = closest[1] if closest is not None else None
                    detail = (
                        f"value_mismatch: draft='{c_num.raw}' vs closest_source='{closest_str}' in {closest_ref}"
                        if closest_str is not None
                        else f"value_not_found_in_cited_sources: draft='{c_num.raw}'"
                    )
                    numeric_checks.append(
                        NumericCheck(
                            claim_number=c_num,
                            matched=False,
                            mismatch_reason="value_mismatch",
                            matched_citation=None,
                            closest_source_number=closest_str,
                            detail=detail,
                        )
                    )
                    reasons_list.append(
                        f"numeric_mismatch:{c_num.raw}"
                        + (f"!=source:{closest_str}" if closest_str else ":absent")
                    )

        if any_numeric_mismatch:
            flags_list.append("NUMERIC_MISMATCH")

        # --- 3. Strong Identifier Parity & Lexical / Polarity Entailment ---
        combined_source_raw = "\n".join(src_raw for _, src_raw, _ in valid_source_texts)
        combined_source_low = combined_source_raw.lower()

        mismatched_ids: list[str] = []
        if valid_source_texts:
            for sid in strong_ids:
                if sid.lower() not in combined_source_low:
                    mismatched_ids.append(sid)
        if mismatched_ids:
            if "UNSUPPORTED_CITATION" not in flags_list:
                flags_list.append("UNSUPPORTED_CITATION")
            reasons_list.append(f"mismatched_identifiers:{','.join(mismatched_ids)}")

        # Strip citation brackets before lexical entailment scoring
        claim_without_cites = claim_text
        for cite in sorted(citations, key=lambda c: c.span_start, reverse=True):
            claim_without_cites = (
                claim_without_cites[: cite.span_start] + " " + claim_without_cites[cite.span_end :]
            )

        claim_tokens = set(_tokenize_bm25(claim_without_cites))
        source_tokens = set(_tokenize_bm25(combined_source_raw))
        if claim_tokens and valid_source_texts:
            overlap_ratio = len(claim_tokens & source_tokens) / len(claim_tokens)
        else:
            overlap_ratio = 0.0

        # Negation polarity check (only flag if there is shared subject matter AND opposite polarity
        # AND claim is not an exact verified quote)
        all_quotes_verified = bool(quote_checks) and all(q.matched for q in quote_checks)
        polarity_mismatch = False
        if valid_source_texts and not all_quotes_verified and overlap_ratio >= 0.35:
            claim_neg = _has_negation(claim_without_cites)
            src_neg = _has_negation(combined_source_raw)
            if claim_neg != src_neg:
                # Only trigger if the source is concise enough that negation governs the same clause
                if len(combined_source_raw.splitlines()) <= 12:
                    polarity_mismatch = True
                    if "UNSUPPORTED_CITATION" not in flags_list:
                        flags_list.append("UNSUPPORTED_CITATION")
                    reasons_list.append("negation_polarity_mismatch")

        # Lexical unsupported check: if NO quotes and NO numbers verified, require minimum lexical overlap
        has_verified_anchor = (bool(quote_checks) and all(q.matched for q in quote_checks)) or (
            bool(numeric_checks) and all(n.matched for n in numeric_checks)
        )
        if valid_source_texts and not unresolved_reasons and not has_verified_anchor:
            if len(claim_tokens) >= 3 and overlap_ratio < min_lexical_overlap:
                if "UNSUPPORTED_CITATION" not in flags_list:
                    flags_list.append("UNSUPPORTED_CITATION")
                reasons_list.append(
                    f"low_lexical_entailment({overlap_ratio:.3f}<{min_lexical_overlap:.3f})"
                )

        # --- Determine Canonical Primary Status ---
        # Priority when multiple flags occur:
        #   1. Missing/out-of-range citation -> UNSUPPORTED_CITATION
        #   2. Verbatim quote failure -> MISQUOTED
        #   3. Numeric/unit parity failure -> NUMERIC_MISMATCH
        #   4. Identifier/entailment/polarity failure -> UNSUPPORTED_CITATION
        #   5. Otherwise -> VERIFIED
        if unresolved_reasons:
            primary_status = "UNSUPPORTED_CITATION"
        elif any_misquoted:
            primary_status = "MISQUOTED"
        elif any_numeric_mismatch:
            primary_status = "NUMERIC_MISMATCH"
        elif "UNSUPPORTED_CITATION" in flags_list:
            primary_status = "UNSUPPORTED_CITATION"
        else:
            primary_status = "VERIFIED"
            flags_list = ["VERIFIED"]
            reasons_list = ["all_citations_quotes_and_numbers_verified"]

        audited_items.append(
            ClaimAuditItem(
                claim_index=claim_idx,
                claim_text=claim_text,
                status=primary_status,
                flags=tuple(dict.fromkeys(flags_list)),
                citations=tuple(citations),
                resolved_sources=tuple(resolved_entries),
                quote_checks=tuple(quote_checks),
                numeric_checks=tuple(numeric_checks),
                lexical_support_ratio=overlap_ratio,
                polarity_mismatch=polarity_mismatch,
                mismatched_identifiers=tuple(mismatched_ids),
                reasons=tuple(reasons_list),
            )
        )

    # --- Aggregate Grounding Score & Status Counts ---
    status_counts: dict[str, int] = {s: 0 for s in VALID_CLAIM_STATUSES}
    for item in audited_items:
        status_counts[item.status] += 1

    total_claims = len(audited_items)
    verified_count = status_counts["VERIFIED"]
    grounding_score = (verified_count / total_claims) if total_claims > 0 else 1.0
    all_verified = total_claims > 0 and verified_count == total_claims

    # --- Kalai IIV Calibrated Abstention Advisory (STRICTLY Read-Only Owner-Sovereign) ---
    hard_fail_count = (
        status_counts["UNSUPPORTED_CITATION"]
        + status_counts["MISQUOTED"]
        + status_counts["NUMERIC_MISMATCH"]
    )
    uncited_count = status_counts["UNCITED_FACT"]
    wrong_penalty = t / (1.0 - t)

    if total_claims == 0:
        p_valid = 0.85
        low_conf = p_valid < t
        action = "proceed" if not low_conf else "verify_or_retrieve"
        rationale = "no_auditable_claims_detected"
    elif all_verified:
        p_valid = 0.99
        low_conf = False
        action = "proceed"
        rationale = f"all_{total_claims}_claims_deterministically_verified"
    elif hard_fail_count > 0:
        # Deterministic hard-verifier falsification caps validity probability strictly below abstention threshold
        p_valid = max(0.01, min(grounding_score * 0.5, 0.45, t - 0.05))
        low_conf = True
        if status_counts["MISQUOTED"] > 0 or status_counts["NUMERIC_MISMATCH"] > 0:
            action = "revise_mismatched_citations"
        else:
            action = "verify_or_retrieve"
        parts = [
            f"{k}={status_counts[k]}"
            for k in ("UNSUPPORTED_CITATION", "MISQUOTED", "NUMERIC_MISMATCH", "UNCITED_FACT")
            if status_counts[k] > 0
        ]
        rationale = f"hard_citation_audit_failures({', '.join(parts)}); grounding_score={grounding_score:.3f}"
    else:
        # Only uncited factual claims remain
        p_valid = max(0.05, min(0.95, grounding_score * 0.85))
        low_conf = p_valid < t
        action = "verify_or_retrieve" if low_conf else "proceed"
        rationale = f"uncited_facts={uncited_count}; grounding_score={grounding_score:.3f}"

    advisory = KalaiAbstainAdvisory(
        estimated_validity_prob=p_valid,
        abstention_threshold=t,
        kalai_wrong_penalty=wrong_penalty,
        low_confidence_advisory=low_conf,
        should_abstain_or_verify=low_conf,
        recommended_action=action,
        grounding_score=grounding_score,
        rationale=rationale,
        owner_draft_sha256=draft_sha256,
    )

    # --- Tamper-Evident SHA-256 Audit Receipt ---
    claim_dicts = [c.to_dict() for c in audited_items]
    advisory_dict = advisory.to_dict()
    receipt_payload = _build_audit_receipt_payload(
        schema_version=AUDIT_SCHEMA_VERSION,
        draft_sha256=draft_sha256,
        corpus_fingerprint_sha256=corpus_fp,
        total_claims=total_claims,
        status_counts=status_counts,
        grounding_score=grounding_score,
        all_verified=all_verified,
        claims=claim_dicts,
        kalai_abstain_advisory=advisory_dict,
    )
    receipt_sha256 = _sha256_canonical(receipt_payload)
    receipt = AuditReceipt(
        schema_version=AUDIT_SCHEMA_VERSION,
        algorithm=RECEIPT_ALGORITHM,
        draft_sha256=draft_sha256,
        corpus_fingerprint_sha256=corpus_fp,
        receipt_sha256=receipt_sha256,
        audited_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    return AuditReport(
        schema_version=AUDIT_SCHEMA_VERSION,
        draft_text=draft_text,
        draft_sha256=draft_sha256,
        corpus_fingerprint_sha256=corpus_fp,
        total_claims=total_claims,
        status_counts=status_counts,
        grounding_score=grounding_score,
        all_verified=all_verified,
        claims=tuple(audited_items),
        kalai_abstain_advisory=advisory,
        audit_receipt=receipt,
    )


def verify_audit_receipt(report: AuditReport | Mapping[str, Any]) -> dict[str, Any]:
    """Recompute and verify the tamper-evident SHA-256 audit receipt of an AuditReport."""
    data = report.to_dict() if isinstance(report, AuditReport) else dict(report)
    receipt = data.get("audit_receipt")
    if not isinstance(receipt, Mapping):
        return {
            "ok": True,
            "valid": False,
            "error": "missing_audit_receipt",
            "expected_sha256": None,
            "actual_sha256": None,
        }

    claimed_receipt_sha = str(receipt.get("receipt_sha256") or "")
    claimed_draft_sha = str(receipt.get("draft_sha256") or "")
    draft_text = data.get("draft_text")

    tamper_reasons: list[str] = []
    if isinstance(draft_text, str):
        computed_draft_sha = _sha256_text(draft_text)
        if not hmac.compare_digest(computed_draft_sha, str(data.get("draft_sha256") or "")):
            tamper_reasons.append("draft_text_sha256_mismatch")
        if not hmac.compare_digest(computed_draft_sha, claimed_draft_sha):
            tamper_reasons.append("receipt_draft_sha256_mismatch")
    if str(data.get("corpus_fingerprint_sha256") or "") != str(receipt.get("corpus_fingerprint_sha256") or ""):
        tamper_reasons.append("corpus_fingerprint_mismatch")

    payload = _build_audit_receipt_payload(
        schema_version=str(data.get("schema_version") or AUDIT_SCHEMA_VERSION),
        draft_sha256=str(data.get("draft_sha256") or ""),
        corpus_fingerprint_sha256=str(data.get("corpus_fingerprint_sha256") or ""),
        total_claims=int(data.get("total_claims", 0)),
        status_counts=data.get("status_counts") if isinstance(data.get("status_counts"), Mapping) else {},
        grounding_score=float(data.get("grounding_score", 0.0)),
        all_verified=bool(data.get("all_verified", False)),
        claims=data.get("claims") if isinstance(data.get("claims"), list) else [],
        kalai_abstain_advisory=(
            data.get("kalai_abstain_advisory")
            if isinstance(data.get("kalai_abstain_advisory"), Mapping)
            else {}
        ),
    )
    recomputed_sha = _sha256_canonical(payload)
    digest_matches = bool(claimed_receipt_sha) and hmac.compare_digest(recomputed_sha, claimed_receipt_sha)
    if not digest_matches:
        tamper_reasons.append("receipt_sha256_mismatch")

    return {
        "ok": True,
        "valid": digest_matches and not tamper_reasons,
        "expected_sha256": recomputed_sha,
        "actual_sha256": claimed_receipt_sha,
        "tamper_reasons": tamper_reasons,
        "owner_sovereign": True,
        "advisory_only": True,
    }


# ---------------------------------------------------------------------------
# Top-Level Convenience Function for Multi-Hop Retrieval
# ---------------------------------------------------------------------------
def multi_hop_retrieve(
    corpus_or_sources: GroundedCorpusIndex | Mapping[str, str] | Sequence[Mapping[str, Any]],
    query: str,
    *,
    max_hops: int = DEFAULT_MAX_HOPS,
    top_k: int = DEFAULT_TOP_K,
    per_hop_k: int = 3,
    max_chars: int = DEFAULT_MAX_CHARS_BUDGET,
    max_tokens: int | None = None,
    rrf_k: int | None = None,
) -> MultiHopResult:
    """Convenience wrapper executing iterative multi-hop retrieval on an index or raw sources."""
    index = _coerce_corpus_index(corpus_or_sources)
    return index.multi_hop_retrieve(
        query,
        max_hops=max_hops,
        top_k=top_k,
        per_hop_k=per_hop_k,
        max_chars=max_chars,
        max_tokens=max_tokens,
        rrf_k=rrf_k,
    )


# ---------------------------------------------------------------------------
# Mode Solvers & Unified OpenAI Tool Dispatchers
# ---------------------------------------------------------------------------
def _build_index_from_params(params: Mapping[str, Any]) -> tuple[GroundedCorpusIndex, dict[str, Any]]:
    idx = GroundedCorpusIndex(
        bm25_k1=float(params.get("bm25_k1", DEFAULT_BM25_K1)),
        bm25_b=float(params.get("bm25_b", DEFAULT_BM25_B)),
        rrf_k=int(params.get("rrf_k", DEFAULT_RRF_K)),
        chunk_max_chars=int(params.get("chunk_max_chars", DEFAULT_CHUNK_MAX_CHARS)),
        chunk_max_lines=int(params.get("chunk_max_lines", DEFAULT_CHUNK_MAX_LINES)),
        overlap_lines=int(params.get("overlap_lines", DEFAULT_OVERLAP_LINES)),
    )
    ingest_stats: dict[str, Any] = {
        "inline_docs_added": 0,
        "files_added": 0,
        "directory_summary": None,
    }

    if "documents" in params and params["documents"] is not None:
        ingest_stats["inline_docs_added"] = idx.add_documents(params["documents"])
    elif "sources" in params and params["sources"] is not None:
        ingest_stats["inline_docs_added"] = idx.add_documents(params["sources"])

    allowed_root_param = params.get("allowed_root")
    effective_allowed_root = (
        _validate_safe_local_path(allowed_root_param)
        if allowed_root_param is not None
        else DEFAULT_LAB_ROOT
    )

    if "files" in params and params["files"]:
        raw_files = params["files"]
        if not isinstance(raw_files, (list, tuple)):
            raise ValueError("'files' must be a list of file paths")
        for fp in raw_files:
            idx.index_file(fp, allowed_root=effective_allowed_root)
            ingest_stats["files_added"] += 1

    if "directory" in params and params["directory"]:
        raw_dir = params["directory"]
        if not isinstance(raw_dir, (str, Path)):
            raise ValueError("'directory' must be a directory path string")
        ingest_stats["directory_summary"] = idx.index_directory(
            raw_dir,
            extensions=params.get("extensions"),
            recursive=bool(params.get("recursive", True)),
            max_files=int(params.get("max_files", DEFAULT_INDEX_MAX_FILES)),
            max_file_bytes=int(params.get("max_file_bytes", DEFAULT_INDEX_MAX_FILE_BYTES)),
            allowed_root=effective_allowed_root,
        )

    ingest_stats["total_documents"] = len(idx.document_ids)
    ingest_stats["total_passages"] = len(idx.passages)
    ingest_stats["corpus_fingerprint_sha256"] = idx.corpus_fingerprint_sha256()
    return idx, ingest_stats


def _solve_index_and_search(params: Mapping[str, Any]) -> dict[str, Any]:
    idx, ingest_stats = _build_index_from_params(params)
    query = str(params.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "Missing required parameter 'query'"}
    top_k = int(params.get("top_k", DEFAULT_TOP_K))
    rrf_k = int(params["rrf_k"]) if params.get("rrf_k") is not None else None
    hits = idx.search_hybrid(query, top_k=top_k, rrf_k=rrf_k)
    return {
        "ok": True,
        "mode": "index_and_search",
        "query": query,
        "corpus": ingest_stats,
        "hit_count": len(hits),
        "hits": [h.to_dict() for h in hits],
        "owner_sovereign": True,
        "advisory_only": True,
    }


def _solve_multi_hop_retrieve(params: Mapping[str, Any]) -> dict[str, Any]:
    idx, ingest_stats = _build_index_from_params(params)
    query = str(params.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "Missing required parameter 'query'"}
    res = idx.multi_hop_retrieve(
        query,
        max_hops=int(params.get("max_hops", DEFAULT_MAX_HOPS)),
        top_k=int(params.get("top_k", DEFAULT_TOP_K)),
        per_hop_k=int(params.get("per_hop_k", 3)),
        max_chars=int(params.get("max_chars", DEFAULT_MAX_CHARS_BUDGET)),
        max_tokens=int(params["max_tokens"]) if params.get("max_tokens") is not None else None,
        rrf_k=int(params["rrf_k"]) if params.get("rrf_k") is not None else None,
    )
    out = res.to_dict()
    out["ok"] = True
    out["mode"] = "multi_hop_retrieve"
    out["corpus"] = ingest_stats
    out["owner_sovereign"] = True
    out["advisory_only"] = True
    return out


def _solve_audit_claims(params: Mapping[str, Any]) -> dict[str, Any]:
    idx, ingest_stats = _build_index_from_params(params)
    draft_text = params.get("draft_text")
    if draft_text is None:
        draft_text = params.get("draft")
    if not isinstance(draft_text, str):
        return {"ok": False, "error": "Missing required string parameter 'draft_text'"}

    report = audit_claims_against_sources(
        draft_text,
        idx,
        abstention_threshold=float(params.get("abstention_threshold", DEFAULT_ABSTENTION_THRESHOLD)),
        require_citation_for_numbers=bool(params.get("require_citation_for_numbers", True)),
        require_citation_for_quotes=bool(params.get("require_citation_for_quotes", True)),
        numeric_rel_tol=float(params.get("numeric_rel_tol", 0.0)),
        min_lexical_overlap=float(params.get("min_lexical_overlap", 0.25)),
    )
    out = report.to_dict()
    out["mode"] = "audit_claims"
    out["corpus"] = ingest_stats
    return out


def _solve_retrieve_and_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    idx, ingest_stats = _build_index_from_params(params)
    query = str(params.get("query") or "").strip()
    draft_text = params.get("draft_text")
    if draft_text is None:
        draft_text = params.get("draft")
    if not isinstance(draft_text, str):
        return {"ok": False, "error": "Missing required string parameter 'draft_text'"}

    retrieval_dict: dict[str, Any] | None = None
    if query:
        retrieval_res = idx.multi_hop_retrieve(
            query,
            max_hops=int(params.get("max_hops", DEFAULT_MAX_HOPS)),
            top_k=int(params.get("top_k", DEFAULT_TOP_K)),
            per_hop_k=int(params.get("per_hop_k", 3)),
            max_chars=int(params.get("max_chars", DEFAULT_MAX_CHARS_BUDGET)),
            max_tokens=int(params["max_tokens"]) if params.get("max_tokens") is not None else None,
        )
        retrieval_dict = retrieval_res.to_dict()

    report = audit_claims_against_sources(
        draft_text,
        idx,
        abstention_threshold=float(params.get("abstention_threshold", DEFAULT_ABSTENTION_THRESHOLD)),
        require_citation_for_numbers=bool(params.get("require_citation_for_numbers", True)),
        require_citation_for_quotes=bool(params.get("require_citation_for_quotes", True)),
        numeric_rel_tol=float(params.get("numeric_rel_tol", 0.0)),
        min_lexical_overlap=float(params.get("min_lexical_overlap", 0.25)),
    )
    return {
        "ok": True,
        "mode": "retrieve_and_audit",
        "corpus": ingest_stats,
        "retrieval": retrieval_dict,
        "audit": report.to_dict(),
        "owner_sovereign": True,
        "advisory_only": True,
        "blocked": False,
        "mutated": False,
    }


def _solve_verify_receipt(params: Mapping[str, Any]) -> dict[str, Any]:
    report = params.get("report")
    if report is None:
        return {"ok": False, "error": "Missing required parameter 'report'"}
    if not isinstance(report, (AuditReport, Mapping)):
        return {"ok": False, "error": "'report' must be an AuditReport or dict"}
    res = verify_audit_receipt(report)
    res["mode"] = "verify_receipt"
    return res


def tool_grounded_citation_rag_engine(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching sibling tool conventions."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "index_and_search":
            return _to_json_safe(_solve_index_and_search(params))
        if m == "multi_hop_retrieve":
            return _to_json_safe(_solve_multi_hop_retrieve(params))
        if m == "audit_claims":
            return _to_json_safe(_solve_audit_claims(params))
        if m == "retrieve_and_audit":
            return _to_json_safe(_solve_retrieve_and_audit(params))
        if m == "verify_receipt":
            return _to_json_safe(_solve_verify_receipt(params))
        return {
            "ok": False,
            "error": (
                f"Unknown grounded_citation_rag_engine mode '{mode}'; expected one of: "
                "index_and_search, multi_hop_retrieve, audit_claims, "
                "retrieve_and_audit, verify_receipt"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_grounded_citation_rag_engine(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'mode': ..., 'params': ...}`, flat dict, or JSON string."""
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

        mode = str(payload.get("mode") or payload.get("action") or "").strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in {"mode", "action"}}

        return tool_grounded_citation_rag_engine(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Tool #25: Grounded Multi-Hop RAG & Zero-Trust Citation/Claim Auditor",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "index_and_search",
            "multi_hop_retrieve",
            "audit_claims",
            "retrieve_and_audit",
            "verify_receipt",
        ),
    )
    parser.add_argument("--params-json", default="{}", help="JSON object of mode-specific params")
    ns = parser.parse_args(argv)
    out = run_grounded_citation_rag_engine({"mode": ns.mode, "params": ns.params_json})
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok") else 1


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "AuditReceipt",
    "AuditReport",
    "BridgeEntity",
    "CitationRef",
    "ClaimAuditItem",
    "DEFAULT_ABSTENTION_THRESHOLD",
    "DEFAULT_BM25_B",
    "DEFAULT_BM25_K1",
    "DEFAULT_RRF_K",
    "EntityChainEdge",
    "GROUNDED_RAG_TOOL_SCHEMA",
    "GroundedCorpusIndex",
    "HopTrace",
    "IndexedDocument",
    "KALAI_PAPER_REF",
    "KalaiAbstainAdvisory",
    "MultiHopResult",
    "NumericCheck",
    "NumericClaim",
    "Passage",
    "QuoteCheck",
    "RetrievalHit",
    "TOOL_NAME",
    "TOOL_VERSION",
    "VALID_CLAIM_STATUSES",
    "audit_claims_against_sources",
    "chunk_document_structure_aware",
    "extract_bridging_entities",
    "extract_citations",
    "extract_numeric_claims",
    "extract_quotes",
    "multi_hop_retrieve",
    "run_grounded_citation_rag_engine",
    "segment_claims",
    "tool_grounded_citation_rag_engine",
    "verify_audit_receipt",
]


if __name__ == "__main__":
    raise SystemExit(main())
