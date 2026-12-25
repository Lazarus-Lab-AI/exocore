#!/usr/bin/env python3
"""Proof-Gated Recursive Self-Improvement (RSI) Episodic Memory Compiler.

Turns verified failure-to-fix execution traces from ExoCore-Frontier, Qwen3.8-27B,
Inkling-2-Mini, and Muse Glimmer 1.5 into reusable, zero-bloat cognitive memory
WITHOUT mutating base model weights.

Core capabilities (100% Python stdlib — zero third-party dependencies):
  1. Proof-Gated Ingestion (`VerifiedLesson`, `EpisodicMemoryVault.record_lesson`):
       - Strict anti-poisoning gate: rejects `verified=False` or missing/malformed
         `proof_sha256` from entering the active retrieval index and isolates them
         in an audited quarantine store so hallucinations never poison future runs.
       - Polarity-aware deduplication via canonicalized rule hashing + token Jaccard,
         incrementing `hit_count` and merging `tags` without swallowing contradictions.
  2. Zero-Bloat BM25 + Tag-Graph Hybrid Retriever (`retrieve_for_prompt`):
       - Exact Okapi BM25 (`k1=1.5, b=0.75`) over lesson text + domain/tag/entity
         co-occurrence graph boost + Bayesian Wilson-lower-bound reliability weighting.
       - Strict `min_score` silence gate returning `[]` on casual chat or unrelated
         prompts so zero extraneous tokens are injected.
       - Strict `max_chars` budget enforcement and compact `<verified_lessons>` XML
         injection formatter.
  3. Dream Consolidation & Contradiction Auditor (`consolidate_vault`):
       - Prunes degraded lessons whose post-injection failure rate exceeds threshold,
         merges near-duplicates, audits clause-level opposing-polarity rule
         contradictions within the same domain, exports deterministic sorted
         `EXPERIENCE.md` + tamper-evident SHA-256 vault receipt, and parses both
         compiled and legacy `EXPERIENCE.md` cleanly (`import_from_markdown`).
  4. Longitudinal RSI Telemetry (`record_outcome`, `compute_rsi_metrics`):
       - Tracks before/after task pass rates across cycles, per-lesson lift vs
         baseline, per-domain/per-model breakdown, and tamper-evident SHA-256
         vault receipts with atomic persistence (`temp -> fsync -> os.replace`)
         and `threading.RLock` concurrency safety.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Schema & Constants
# ---------------------------------------------------------------------------

VAULT_SCHEMA_VERSION = "exocore.superstack.rsi_episodic_memory_vault.v1"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.rsi_episodic_memory_receipt.v1"
CONSOLIDATION_SCHEMA_VERSION = "exocore.superstack.rsi_dream_consolidation.v1"
TELEMETRY_SCHEMA_VERSION = "exocore.superstack.rsi_longitudinal_telemetry.v1"

KNOWN_SOURCE_MODELS: tuple[str, ...] = (
    "ExoCore-Frontier",
    "ExoCore-Frontier-Flash",
    "Qwen3.8-27B",
    "Inkling-2-Mini",
    "Muse Glimmer 1.5",
    "Muse-Glimmer-1.5",
)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NULL_SHA256 = "0" * 64
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_ORIG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.\+]*[A-Za-z0-9]|[A-Za-z0-9]{2,}")
_BACKTICK_RE = re.compile(r"`([^`]{2,80})`")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9_]{1,12}\b")
_MD_RECEIPT_RE = re.compile(r"<!--\s*RSI_VAULT_RECEIPT\s+(\{.*?\})\s*-->")
_LEGACY_BULLET_RE = re.compile(
    r"^-\s+\[([A-Za-z0-9_/\-\.]+)(?:\s+(\d{4}-\d{2}-\d{2}))?\]\s+(.+)$"
)

# Grammar stopwords excluded from BM25 & subject matching.
# Deliberately excludes domain terms and excludes negation/polarity words from rule checks.
_RETRIEVAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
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
        "each",
        "for",
        "from",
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
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "may",
        "me",
        "might",
        "more",
        "most",
        "my",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "really",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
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
        "up",
        "us",
        "very",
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
    }
)

# Polarity lexicons for contradiction detection and polarity-aware deduplication
_NEGATIVE_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("must not", re.compile(r"\bmust\s+not\b|\bmustn['’]t\b", re.IGNORECASE)),
    ("do not", re.compile(r"\bdo\s+not\b|\bdon['’]t\b|\bdoes\s+not\b|\bdoesn['’]t\b", re.IGNORECASE)),
    ("should not", re.compile(r"\bshould\s+not\b|\bshouldn['’]t\b", re.IGNORECASE)),
    ("never", re.compile(r"\bnever\b", re.IGNORECASE)),
    ("avoid", re.compile(r"\bavoid(?:ing|s|ed)?\b", re.IGNORECASE)),
    ("disable", re.compile(r"\bdisabl(?:e|ed|ing|es)\b", re.IGNORECASE)),
    ("forbid", re.compile(r"\bforbid(?:den|s|ding)?\b|\bprohibit(?:ed|s|ing)?\b", re.IGNORECASE)),
    ("exclude", re.compile(r"\bexclud(?:e|ed|ing|es)\b|\bomit(?:ted|s|ting)?\b", re.IGNORECASE)),
    ("skip", re.compile(r"\bskip(?:ped|s|ping)?\b|\bbypass(?:ed|es|ing)?\b", re.IGNORECASE)),
    ("remove", re.compile(r"\bdiscard(?:ed|s|ing)?\b|\bdrop(?:ped|s|ping)?\b|\bremove(?:d|s|ing)?\b", re.IGNORECASE)),
)

_POSITIVE_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("always", re.compile(r"\balways\b", re.IGNORECASE)),
    ("must", re.compile(r"\bmust\b", re.IGNORECASE)),
    ("enable", re.compile(r"\benabl(?:e|ed|ing|es)\b", re.IGNORECASE)),
    ("require", re.compile(r"\brequir(?:e|ed|ing|es)\b|\benforc(?:e|ed|ing|es)\b", re.IGNORECASE)),
    ("prefer", re.compile(r"\bprefer(?:red|s|ring)?\b", re.IGNORECASE)),
    ("allow", re.compile(r"\ballow(?:ed|s|ing)?\b", re.IGNORECASE)),
    ("include", re.compile(r"\binclud(?:e|ed|ing|es)\b", re.IGNORECASE)),
    ("keep", re.compile(r"\bkeep(?:ing|s)?\b|\bretain(?:ed|s|ing)?\b", re.IGNORECASE)),
    ("use", re.compile(r"\buse(?:d|s)?\b|\busing\b|\bapply\b|\bverify\b", re.IGNORECASE)),
)

# Specific domain-safe antonym pairs that oppose ONLY each other (never generic directives)
_SPECIFIC_ANTONYM_PAIRS: tuple[tuple[str, re.Pattern[str], str, re.Pattern[str]], ...] = (
    (
        "parallel",
        re.compile(r"\bparallel(?:ize|ized|ism|_tool_calls)?\b", re.IGNORECASE),
        "sequential",
        re.compile(r"\bsequential(?:ly)?\b", re.IGNORECASE),
    ),
)

_POLARITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "always",
        "never",
        "must",
        "not",
        "mustnt",
        "dont",
        "doesnt",
        "shouldnt",
        "avoid",
        "avoiding",
        "disable",
        "disabled",
        "disabling",
        "enable",
        "enabled",
        "enabling",
        "forbid",
        "forbidden",
        "prohibit",
        "prohibited",
        "allow",
        "allowed",
        "prefer",
        "preferred",
        "require",
        "required",
        "enforce",
        "enforced",
        "include",
        "included",
        "exclude",
        "excluded",
        "omit",
        "omitted",
        "skip",
        "skipped",
        "bypass",
        "keep",
        "retain",
        "discard",
        "drop",
        "remove",
        "use",
        "using",
        "used",
        "apply",
        "instead",
        "rather",
    }
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VaultIntegrityError(ValueError):
    """Raised when a vault JSON file or EXPERIENCE.md fails SHA-256 tamper verification."""


# ---------------------------------------------------------------------------
# Pure Math, Proof, Tokenization & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def normalize_domain(domain: str) -> str:
    """Canonicalize domain identifier to lowercase snake/slash-safe string."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-/]+", "_", (domain or "").strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_/")
    return cleaned


def normalize_tags(tags: Iterable[str] | None) -> list[str]:
    """Normalize, deduplicate, and deterministically sort lesson tags."""
    if not tags:
        return []
    out: set[str] = set()
    for raw in tags:
        if not isinstance(raw, str):
            continue
        t = re.sub(r"[^a-zA-Z0-9_\-\.\+/]+", "_", raw.strip().lower())
        t = re.sub(r"_+", "_", t).strip("_")
        if t:
            out.add(t)
    return sorted(out)


def is_valid_proof_sha256(proof_sha256: Any) -> bool:
    """Return True iff `proof_sha256` is a valid non-null 64-character hex SHA-256 digest."""
    if not isinstance(proof_sha256, str):
        return False
    digest = proof_sha256.strip()
    if not _HEX64_RE.fullmatch(digest):
        return False
    if digest.lower() == _NULL_SHA256:
        return False
    return True


def compute_proof_sha256(artifact: str | bytes | Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest from a verification proof artifact."""
    if isinstance(artifact, bytes):
        raw = artifact
    elif isinstance(artifact, str):
        raw = artifact.encode("utf-8")
    elif isinstance(artifact, Mapping):
        raw = json.dumps(dict(artifact), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    else:
        raise TypeError(f"Unsupported proof artifact type: {type(artifact).__name__}")
    return hashlib.sha256(raw).hexdigest()


def canonicalize_rule_text(text: str) -> str:
    """Canonicalize rule text while preserving negation and polarity tokens."""
    lowered = (text or "").lower().replace("`", " ")
    lowered = re.sub(r"[^a-z0-9_\s]+", " ", lowered)
    return " ".join(lowered.split())


def compute_canonical_rule_hash(domain: str, verified_rule: str) -> str:
    """Compute canonical SHA-256 hash of `(normalized_domain, canonicalized_verified_rule)`."""
    dom = normalize_domain(domain)
    canon = canonicalize_rule_text(verified_rule)
    return hashlib.sha256(f"{dom}::{canon}".encode("utf-8")).hexdigest()


def tokenize_retrieval(text: str) -> list[str]:
    """Tokenize technical text for exact BM25 and entity/tag matching.

    Preserves full compound technical identifiers (`SymPy` -> `sympy`, `BitVec` -> `bitvec`,
    `verify_z3_smt`, `ExoCore-Frontier`) and additively emits sub-tokens across separator or
    camelCase boundaries so prose queries match code symbols seamlessly without destroying
    the canonical identifier token.
    """
    if not text:
        return []
    out: list[str] = []
    for raw in _TOKEN_ORIG_RE.findall(text):
        clean_orig = raw.strip("._-+")
        clean_low = clean_orig.lower()
        if not clean_low or len(clean_low) < 2:
            continue
        seen_local: set[str] = set()
        if clean_low not in _RETRIEVAL_STOPWORDS:
            out.append(clean_low)
            seen_local.add(clean_low)
        has_sep = any(sep in clean_orig for sep in ("_", "-", ".", "/", "+"))
        segments = [s for s in re.split(r"[_\-\./\+]+", clean_orig) if len(s) >= 2] if has_sep else [clean_orig]
        for seg in segments:
            seg_low = seg.lower()
            if seg_low not in seen_local and seg_low not in _RETRIEVAL_STOPWORDS:
                out.append(seg_low)
                seen_local.add(seg_low)
            camel = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", seg)
            if camel != seg:
                for sub in camel.lower().split():
                    if len(sub) >= 2 and sub not in seen_local and sub not in _RETRIEVAL_STOPWORDS:
                        out.append(sub)
                        seen_local.add(sub)
    return out


def extract_technical_entities(text: str) -> set[str]:
    """Extract technical entity anchors (backticked symbols and uppercase acronyms)."""
    if not text:
        return set()
    entities: set[str] = set()
    for match in _BACKTICK_RE.findall(text):
        for tok in tokenize_retrieval(match):
            entities.add(tok)
    for acronym in _ACRONYM_RE.findall(text):
        low = acronym.lower()
        if low not in _RETRIEVAL_STOPWORDS:
            entities.add(low)
    return entities


def subject_tokens(text: str) -> set[str]:
    """Extract domain subject tokens excluding grammar and polarity cue words."""
    return {t for t in tokenize_retrieval(text) if t not in _POLARITY_STOPWORDS}


def token_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Exact Jaccard similarity between two token sets."""
    if not tokens_a and not tokens_b:
        return 0.0
    union_len = len(tokens_a | tokens_b)
    if union_len == 0:
        return 0.0
    return len(tokens_a & tokens_b) / union_len


def wilson_lower_bound(successes: int, failures: int, z: float = 1.96) -> float:
    """Exact Wilson score confidence interval lower bound for Bernoulli reliability.

    Returns 0.0 when `successes + failures == 0`, otherwise strictly in `[0.0, 1.0]`.
    """
    if successes < 0 or failures < 0:
        raise ValueError(f"successes ({successes}) and failures ({failures}) must be non-negative")
    n = successes + failures
    if n == 0:
        return 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    radicand = max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)
    margin = z * math.sqrt(radicand)
    return max(0.0, min(1.0, (center - margin) / denom))


def bayesian_wilson_reliability(
    successes: int,
    failures: int,
    *,
    z: float = 1.96,
    prior_alpha: float = 2.0,
    prior_beta: float = 0.5,
) -> float:
    """Bayesian-smoothed Wilson lower bound handling cold-start verified lessons cleanly.

    Uses a mild Beta(prior_alpha, prior_beta) prior representing proof-gated verification
    before post-injection trials accumulate, while letting observed successes lift and
    observed failures sharply demote the lesson.
    """
    if successes < 0 or failures < 0:
        raise ValueError("successes and failures must be non-negative")
    if prior_alpha < 0.0 or prior_beta < 0.0:
        raise ValueError("prior_alpha and prior_beta must be non-negative")
    eff_s = float(successes) + prior_alpha
    eff_f = float(failures) + prior_beta
    n = eff_s + eff_f
    if n <= 0.0:
        return 0.0
    p = eff_s / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    radicand = max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)
    margin = z * math.sqrt(radicand)
    return max(0.0, min(1.0, (center - margin) / denom))


def _analyze_rule_clauses(rule_text: str) -> list[tuple[str, list[str], set[str]]]:
    """Parse a rule into `(polarity, markers, subject_tokens)` per clause.

    Polarity is `"negative"`, `"positive"`, or `"neutral"`.
    Negation cues within a clause override positive verbs inside that same clause
    (e.g. `"never enable X"` -> negative).
    """
    clauses_out: list[tuple[str, list[str], set[str]]] = []
    # Preserve whether a segment immediately follows "instead of" / "rather than"
    pieces = re.split(r"([.;\n]+|\b(?:instead of|rather than|whereas|while|however)\b)", rule_text or "", flags=re.IGNORECASE)
    next_is_discouraged = False
    for piece in pieces:
        low = piece.strip().lower()
        if not low:
            continue
        if low in ("instead of", "rather than"):
            next_is_discouraged = True
            continue
        if re.fullmatch(r"[.;\n]+|whereas|while|however", low):
            next_is_discouraged = False
            continue
        neg_markers = [name for name, pat in _NEGATIVE_PHRASE_PATTERNS if pat.search(piece)]
        pos_markers = [name for name, pat in _POSITIVE_PHRASE_PATTERNS if pat.search(piece)]
        subjs = subject_tokens(piece)
        if next_is_discouraged:
            pol = "negative"
            markers = neg_markers or ["instead_of"]
            next_is_discouraged = False
        elif neg_markers:
            # Handle explicit "parallel" vs "sequential": if both negative and positive appear,
            # negative directive dominates ("never enable", "do not use").
            pol = "negative"
            markers = neg_markers
        elif pos_markers:
            pol = "positive"
            markers = pos_markers
        else:
            pol = "neutral"
            markers = []
        clauses_out.append((pol, markers, subjs))
    return clauses_out


def detect_opposing_polarity(
    rule_a: str,
    rule_b: str,
    *,
    min_clause_subject_overlap: float = 0.25,
) -> tuple[bool, list[tuple[str, str]], list[str]]:
    """Detect whether two rules express opposing polarity directives on overlapping subjects.

    Returns `(is_opposing, opposing_signal_pairs, shared_subject_terms)`.
    """
    clauses_a = _analyze_rule_clauses(rule_a)
    clauses_b = _analyze_rule_clauses(rule_b)
    opposing_pairs: list[tuple[str, str]] = []
    shared_subjects: set[str] = set()

    for pol_a, marks_a, subj_a in clauses_a:
        if pol_a == "neutral":
            continue
        for pol_b, marks_b, subj_b in clauses_b:
            if pol_b == "neutral" or pol_a == pol_b:
                continue
            shared = subj_a & subj_b
            jacc = token_jaccard(subj_a, subj_b)
            # Check meaningful subject intersection on the opposing clauses
            if len(shared) >= 2 or (len(shared) >= 1 and jacc >= min_clause_subject_overlap):
                shared_subjects.update(shared)
                for ma in marks_a:
                    for mb in marks_b:
                        pair = (ma, mb) if pol_a == "positive" else (mb, ma)
                        if pair not in opposing_pairs:
                            opposing_pairs.append(pair)

    # Check specific antonym pairs (e.g., parallel vs sequential) on overlapping subjects
    subj_all_a = subject_tokens(rule_a)
    subj_all_b = subject_tokens(rule_b)
    shared_all = subj_all_a & subj_all_b
    if len(shared_all) >= 2:
        for name_l, pat_l, name_r, pat_r in _SPECIFIC_ANTONYM_PAIRS:
            a_has_l = bool(pat_l.search(rule_a or ""))
            a_has_r = bool(pat_r.search(rule_a or ""))
            b_has_l = bool(pat_l.search(rule_b or ""))
            b_has_r = bool(pat_r.search(rule_b or ""))
            if (a_has_l and not a_has_r and b_has_r and not b_has_l) or (
                a_has_r and not a_has_l and b_has_l and not b_has_r
            ):
                pair = (name_l, name_r)
                if pair not in opposing_pairs:
                    opposing_pairs.append(pair)
                shared_subjects.update(shared_all)

    return bool(opposing_pairs), opposing_pairs, sorted(shared_subjects)


def _md_escape(value: str) -> str:
    """Losslessly escape newlines and backslashes for single-line markdown metadata fields."""
    return (value or "").replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")


def _md_unescape(value: str) -> str:
    """Inverse of `_md_escape`."""
    out: list[str] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if ch == "\\" and i + 1 < n:
            nxt = value[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes for SHA-256 sealing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _fsync_directory_best_effort(directory: Path) -> None:
    """Best-effort POSIX directory fsync after `os.replace`."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_text(path: Path | str, content: str) -> Path:
    """Atomically write UTF-8 text via sibling temp file -> flush -> fsync -> os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        _fsync_directory_best_effort(target.parent)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return target


def atomic_write_json(path: Path | str, payload: Mapping[str, Any]) -> Path:
    """Atomically write deterministic pretty-printed JSON."""
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, serialized)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class VerifiedLesson:
    """Single episodic failure-to-fix lesson with proof-of-verification metadata."""

    lesson_id: str
    domain: str
    tags: list[str]
    problem_pattern: str
    verified_rule: str
    anti_pattern: str
    proof_sha256: str
    verified: bool
    source_model: str
    created_utc: str = field(default_factory=utc_now_iso)
    hit_count: int = 1
    success_count: int = 0
    failure_count: int = 0
    updated_utc: str = ""
    canonical_rule_hash: str = ""
    superseded_ids: list[str] = field(default_factory=list)
    quarantine_reason: str = ""

    def __post_init__(self) -> None:
        self.lesson_id = str(self.lesson_id).strip()
        self.domain = normalize_domain(str(self.domain))
        self.tags = normalize_tags(self.tags)
        self.problem_pattern = str(self.problem_pattern or "").strip()
        self.verified_rule = str(self.verified_rule or "").strip()
        self.anti_pattern = str(self.anti_pattern or "").strip()
        self.proof_sha256 = "" if self.proof_sha256 is None else str(self.proof_sha256).strip().lower()
        self.verified = self.verified is True
        self.source_model = str(self.source_model or "").strip()
        self.created_utc = str(self.created_utc or utc_now_iso()).strip()
        self.updated_utc = str(self.updated_utc or self.created_utc).strip()
        self.hit_count = max(1, int(self.hit_count))
        self.success_count = max(0, int(self.success_count))
        self.failure_count = max(0, int(self.failure_count))
        self.superseded_ids = sorted({str(x).strip() for x in self.superseded_ids if str(x).strip()})
        self.quarantine_reason = str(self.quarantine_reason or "").strip()
        if not self.canonical_rule_hash and self.domain and self.verified_rule:
            self.canonical_rule_hash = compute_canonical_rule_hash(self.domain, self.verified_rule)

    def observed_trials(self) -> int:
        return self.success_count + self.failure_count

    def observed_failure_rate(self) -> float:
        trials = self.observed_trials()
        return (self.failure_count / trials) if trials > 0 else 0.0

    def observed_success_rate(self) -> float | None:
        trials = self.observed_trials()
        return (self.success_count / trials) if trials > 0 else None

    def wilson_lower_bound(self, z: float = 1.96) -> float:
        return wilson_lower_bound(self.success_count, self.failure_count, z=z)

    def bayesian_wilson_weight(
        self,
        *,
        z: float = 1.96,
        prior_alpha: float = 2.0,
        prior_beta: float = 0.5,
    ) -> float:
        return bayesian_wilson_reliability(
            self.success_count,
            self.failure_count,
            z=z,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "domain": self.domain,
            "tags": list(self.tags),
            "problem_pattern": self.problem_pattern,
            "verified_rule": self.verified_rule,
            "anti_pattern": self.anti_pattern,
            "proof_sha256": self.proof_sha256,
            "verified": bool(self.verified),
            "source_model": self.source_model,
            "created_utc": self.created_utc,
            "hit_count": int(self.hit_count),
            "success_count": int(self.success_count),
            "failure_count": int(self.failure_count),
            "updated_utc": self.updated_utc,
            "canonical_rule_hash": self.canonical_rule_hash,
            "superseded_ids": list(self.superseded_ids),
            "quarantine_reason": self.quarantine_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifiedLesson:
        return cls(
            lesson_id=str(data.get("lesson_id", "")),
            domain=str(data.get("domain", "")),
            tags=list(data.get("tags", [])),
            problem_pattern=str(data.get("problem_pattern", "")),
            verified_rule=str(data.get("verified_rule", "")),
            anti_pattern=str(data.get("anti_pattern", "")),
            proof_sha256=data.get("proof_sha256", ""),  # preserve raw type/value for validation
            verified=data.get("verified", False),  # preserve raw bool for strict gate
            source_model=str(data.get("source_model", "")),
            created_utc=str(data.get("created_utc", "")),
            hit_count=int(data.get("hit_count", 1)),
            success_count=int(data.get("success_count", 0)),
            failure_count=int(data.get("failure_count", 0)),
            updated_utc=str(data.get("updated_utc", "")),
            canonical_rule_hash=str(data.get("canonical_rule_hash", "")),
            superseded_ids=list(data.get("superseded_ids", [])),
            quarantine_reason=str(data.get("quarantine_reason", "")),
        )


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of submitting a lesson through the proof-gated ingestion pipeline."""

    status: str  # "indexed" | "deduplicated" | "quarantined"
    lesson: VerifiedLesson
    reason: str
    merged_into_lesson_id: str | None = None
    similarity_score: float = 0.0


@dataclass(frozen=True)
class RetrievalHit:
    """Single ranked retrieval hit with full scoring decomposition."""

    lesson: VerifiedLesson
    score: float
    bm25_score: float
    graph_boost: float
    wilson_weight: float
    matched_terms: list[str]
    matched_tags: list[str]


@dataclass(frozen=True)
class ContradictionFlag:
    """Potential rule contradiction detected within the same domain."""

    lesson_id_a: str
    lesson_id_b: str
    domain: str
    problem_overlap: float
    opposing_signals: list[tuple[str, str]]
    shared_subject_terms: list[str]
    severity: str  # "high" | "medium"
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id_a": self.lesson_id_a,
            "lesson_id_b": self.lesson_id_b,
            "domain": self.domain,
            "problem_overlap": round(self.problem_overlap, 4),
            "opposing_signals": [list(p) for p in self.opposing_signals],
            "shared_subject_terms": list(self.shared_subject_terms),
            "severity": self.severity,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class OutcomeRecord:
    """Longitudinal RSI task evaluation record (before or after memory injection)."""

    event_id: str
    timestamp_utc: str
    task_id: str
    domain: str
    cycle: int
    phase: str  # "before" | "after"
    passed: bool
    lesson_ids: list[str]
    source_model: str = ""
    latency_ms: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp_utc": self.timestamp_utc,
            "task_id": self.task_id,
            "domain": self.domain,
            "cycle": int(self.cycle),
            "phase": self.phase,
            "passed": bool(self.passed),
            "lesson_ids": list(self.lesson_ids),
            "source_model": self.source_model,
            "latency_ms": self.latency_ms,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OutcomeRecord:
        return cls(
            event_id=str(data.get("event_id", "")),
            timestamp_utc=str(data.get("timestamp_utc", utc_now_iso())),
            task_id=str(data.get("task_id", "")),
            domain=normalize_domain(str(data.get("domain", ""))),
            cycle=int(data.get("cycle", 0)),
            phase=str(data.get("phase", "after")),
            passed=bool(data.get("passed", False)),
            lesson_ids=[str(x) for x in data.get("lesson_ids", [])],
            source_model=str(data.get("source_model", "")),
            latency_ms=float(data["latency_ms"]) if data.get("latency_ms") is not None else None,
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class ConsolidationReport:
    """Structured report emitted by `consolidate_vault`."""

    schema_version: str
    timestamp_utc: str
    before_active_count: int
    after_active_count: int
    quarantined_count: int
    pruned_total_count: int
    merged_pairs: list[dict[str, Any]]
    contradictions: list[ContradictionFlag]
    pruned_lessons: list[dict[str, Any]]
    markdown_output: str
    exported_markdown_path: str | None
    vault_receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "before_active_count": self.before_active_count,
            "after_active_count": self.after_active_count,
            "quarantined_count": self.quarantined_count,
            "pruned_total_count": self.pruned_total_count,
            "merged_pairs": list(self.merged_pairs),
            "contradictions": [c.to_dict() for c in self.contradictions],
            "pruned_lessons": list(self.pruned_lessons),
            "exported_markdown_path": self.exported_markdown_path,
            "vault_receipt": dict(self.vault_receipt),
        }


# ---------------------------------------------------------------------------
# Compact `<verified_lessons>` Prompt Injection Formatter
# ---------------------------------------------------------------------------


def _render_single_lesson_block(
    idx: int,
    lesson: VerifiedLesson,
    *,
    score: float | None = None,
    compact_limit: int | None = None,
) -> str:
    """Render one verified lesson into a compact structured entry."""
    tags_str = ",".join(lesson.tags[:6]) if lesson.tags else "none"
    proof_short = lesson.proof_sha256[:12]
    wilson = lesson.bayesian_wilson_weight()
    score_part = f" | score={score:.2f}" if score is not None else ""
    header = (
        f"[L{idx} | id={lesson.lesson_id} | domain={lesson.domain} "
        f"| proof={proof_short} | rel={wilson:.2f}{score_part} | tags={tags_str}]"
    )
    prob = " ".join(lesson.problem_pattern.split())
    rule = " ".join(lesson.verified_rule.split())
    anti = " ".join(lesson.anti_pattern.split())

    lines = [header, f"Problem: {prob}", f"Rule: {rule}"]
    if anti:
        lines.append(f"Avoid: {anti}")
    rendered = "\n".join(lines)
    if compact_limit is None or len(rendered) <= compact_limit:
        return rendered

    # Budget-tight compaction: drop Avoid first, then trim Problem, then trim Rule.
    body_budget = compact_limit - len(header) - 2  # newline + slack
    if body_budget <= 16:
        return ""
    rule_line = f"Rule: {rule}"
    if len(rule_line) <= body_budget:
        rem = body_budget - len(rule_line) - 1
        if rem > 18:
            p_budget = rem - len("Problem: ") - 3
            prob_short = prob[: max(1, p_budget)].rstrip() + "..."
            return f"{header}\nProblem: {prob_short}\n{rule_line}"
        return f"{header}\n{rule_line}"
    r_budget = body_budget - len("Rule: ") - 3
    if r_budget <= 4:
        return ""
    return f"{header}\nRule: {rule[:r_budget].rstrip()}..."


def format_verified_lessons_block(
    hits_or_lessons: Sequence[RetrievalHit | VerifiedLesson],
    *,
    max_chars: int = 1800,
    vault_sha256: str = "",
) -> str:
    """Format retrieved lessons into a strict `<= max_chars` `<verified_lessons>` XML block.

    Returns empty string `""` when no lessons are supplied or when `max_chars` cannot fit any entry.
    """
    if not hits_or_lessons or max_chars <= 0:
        return ""

    items: list[tuple[VerifiedLesson, float | None]] = []
    for item in hits_or_lessons:
        if isinstance(item, RetrievalHit):
            items.append((item.lesson, item.score))
        elif isinstance(item, VerifiedLesson):
            items.append((item, None))
        else:
            raise TypeError(f"Expected RetrievalHit or VerifiedLesson, got {type(item).__name__}")

    sha_attr = f' vault_sha256="{vault_sha256[:16]}"' if vault_sha256 else ""
    close_tag = "</verified_lessons>"

    def _open_tag(count: int) -> str:
        return f'<verified_lessons count="{count}"{sha_attr}>'

    # Greedily pack full entries; if even the first entry doesn't fit uncompressed, compact it.
    rendered_entries: list[str] = []
    for idx, (lesson, score) in enumerate(items, start=1):
        candidate_count = len(rendered_entries) + 1
        wrapper_len = len(_open_tag(candidate_count)) + 1 + len(close_tag) + 1
        existing_len = sum(len(e) for e in rendered_entries) + (
            max(0, len(rendered_entries))  # separating newline before new entry
        )
        remaining = max_chars - wrapper_len - existing_len
        if remaining <= 0:
            break
        full_entry = _render_single_lesson_block(idx, lesson, score=score)
        if len(full_entry) <= remaining:
            rendered_entries.append(full_entry)
        elif not rendered_entries:
            compacted = _render_single_lesson_block(idx, lesson, score=score, compact_limit=remaining)
            if compacted:
                rendered_entries.append(compacted)
            break
        else:
            break

    if not rendered_entries:
        return ""
    body = "\n".join(rendered_entries)
    block = f"{_open_tag(len(rendered_entries))}\n{body}\n{close_tag}"
    assert len(block) <= max_chars, f"Formatted block {len(block)} exceeded max_chars={max_chars}"
    return block


# ---------------------------------------------------------------------------
# Proof-Gated Episodic Memory Vault, BM25+Entity Graph Retriever & Compiler
# ---------------------------------------------------------------------------


class EpisodicMemoryVault:
    """Thread-safe, proof-gated RSI Episodic Memory Vault & Hybrid Retriever."""

    def __init__(
        self,
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        dedup_jaccard_threshold: float = 0.65,
        wilson_z: float = 1.96,
        prior_alpha: float = 2.0,
        prior_beta: float = 0.5,
    ) -> None:
        self._lock = threading.RLock()
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.dedup_jaccard_threshold = float(dedup_jaccard_threshold)
        self.wilson_z = float(wilson_z)
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)

        self._active: dict[str, VerifiedLesson] = {}
        self._quarantine: dict[str, VerifiedLesson] = {}
        self._pruned: dict[str, VerifiedLesson] = {}
        self._outcomes: list[OutcomeRecord] = []
        self._next_seq: int = 1

        # BM25 + Entity/Tag-Graph index state (rebuilt lazily under self._lock)
        self._index_dirty: bool = True
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, dict[str, int]] = {}
        self._doc_len: dict[str, int] = {}
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0
        self._lesson_tags_and_entities: dict[str, set[str]] = {}
        self._tag_degree: dict[str, int] = {}
        self._tag_cooccurrence: dict[str, dict[str, float]] = {}

    # -- Properties & Inspection Helpers --

    def active_lessons(self) -> list[VerifiedLesson]:
        """Return defensive sorted copies of all active proof-verified lessons."""
        with self._lock:
            return [
                copy.deepcopy(self._active[k])
                for k in sorted(self._active, key=lambda lid: (self._active[lid].domain, lid))
            ]

    def quarantined_lessons(self) -> list[VerifiedLesson]:
        """Return defensive sorted copies of all quarantined unverified/malformed drafts."""
        with self._lock:
            return [
                copy.deepcopy(self._quarantine[k])
                for k in sorted(self._quarantine, key=lambda lid: (self._quarantine[lid].domain, lid))
            ]

    def pruned_lessons(self) -> list[VerifiedLesson]:
        """Return defensive sorted copies of all pruned degraded lessons."""
        with self._lock:
            return [
                copy.deepcopy(self._pruned[k])
                for k in sorted(self._pruned, key=lambda lid: (self._pruned[lid].domain, lid))
            ]

    def get_lesson(self, lesson_id: str) -> VerifiedLesson | None:
        """Return a defensive copy of an active lesson by ID, or None if not active."""
        with self._lock:
            lesson = self._active.get(lesson_id)
            return copy.deepcopy(lesson) if lesson is not None else None

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": len(self._active),
                "quarantined": len(self._quarantine),
                "pruned": len(self._pruned),
                "outcomes": len(self._outcomes),
            }

    def _allocate_id_locked(self, prefix: str) -> str:
        while True:
            cand = f"{prefix}_{self._next_seq:06d}"
            self._next_seq += 1
            if cand not in self._active and cand not in self._quarantine and cand not in self._pruned:
                return cand

    # -- 1. Proof-Gated Ingestion & Deduplication --

    def _validate_proof_gate(self, lesson: VerifiedLesson) -> tuple[bool, str]:
        """Strict anti-poisoning gate: requires `verified is True`, valid non-null SHA-256, and non-empty fields."""
        if lesson.verified is not True:
            return False, "unverified_draft"
        if not is_valid_proof_sha256(lesson.proof_sha256):
            return False, "missing_or_malformed_proof_sha256"
        if not lesson.domain:
            return False, "missing_domain"
        if not lesson.verified_rule:
            return False, "missing_verified_rule"
        if not lesson.problem_pattern:
            return False, "missing_problem_pattern"
        return True, "ok"

    def _lesson_similarity(self, a: VerifiedLesson, b: VerifiedLesson) -> tuple[float, float, float]:
        """Return `(effective_sim, rule_jaccard, combined_jaccard)`."""
        if a.domain != b.domain:
            return 0.0, 0.0, 0.0
        if a.canonical_rule_hash and a.canonical_rule_hash == b.canonical_rule_hash:
            return 1.0, 1.0, 1.0
        rule_a = set(tokenize_retrieval(a.verified_rule))
        rule_b = set(tokenize_retrieval(b.verified_rule))
        rule_j = token_jaccard(rule_a, rule_b)
        comb_a = set(tokenize_retrieval(f"{a.problem_pattern} {a.verified_rule}"))
        comb_b = set(tokenize_retrieval(f"{b.problem_pattern} {b.verified_rule}"))
        comb_j = token_jaccard(comb_a, comb_b)
        return max(rule_j, comb_j), rule_j, comb_j

    def _is_duplicate_pair(
        self,
        a: VerifiedLesson,
        b: VerifiedLesson,
        threshold: float,
    ) -> tuple[bool, float, str]:
        """Polarity-aware duplicate detection: never merges opposing-polarity rules."""
        if a.domain != b.domain:
            return False, 0.0, ""
        # Exact canonical rule hash is always identical polarity & content
        if a.canonical_rule_hash and a.canonical_rule_hash == b.canonical_rule_hash:
            return True, 1.0, "canonical_rule_hash_match"
        # Guard against collapsing contradictory rules ("always X" vs "never X")
        opposing, _, _ = detect_opposing_polarity(a.verified_rule, b.verified_rule)
        if opposing:
            return False, 0.0, ""
        _, rule_j, comb_j = self._lesson_similarity(a, b)
        if rule_j >= threshold:
            return True, rule_j, "rule_token_jaccard"
        if comb_j >= threshold and rule_j >= 0.45:
            return True, comb_j, "combined_token_jaccard"
        return False, max(rule_j, comb_j), ""

    def _merge_lessons_locked(self, keeper: VerifiedLesson, incoming: VerifiedLesson) -> None:
        """Merge `incoming` into `keeper` in-place, preserving audit lineage."""
        keeper.hit_count += max(1, incoming.hit_count)
        keeper.success_count += incoming.success_count
        keeper.failure_count += incoming.failure_count
        keeper.tags = normalize_tags(list(keeper.tags) + list(incoming.tags))
        if incoming.anti_pattern and not keeper.anti_pattern:
            keeper.anti_pattern = incoming.anti_pattern
        elif len(incoming.anti_pattern) > len(keeper.anti_pattern) and incoming.anti_pattern not in keeper.anti_pattern:
            # Keep richer anti-pattern when incoming substantially expands it
            if len(keeper.anti_pattern) < 24:
                keeper.anti_pattern = incoming.anti_pattern
        if incoming.lesson_id and incoming.lesson_id != keeper.lesson_id:
            superseded = set(keeper.superseded_ids)
            superseded.add(incoming.lesson_id)
            superseded.update(incoming.superseded_ids)
            superseded.discard(keeper.lesson_id)
            keeper.superseded_ids = sorted(superseded)
        keeper.updated_utc = utc_now_iso()
        self._index_dirty = True

    def record_lesson(
        self,
        lesson: VerifiedLesson | Mapping[str, Any],
        *,
        dedup_threshold: float | None = None,
    ) -> IngestionResult:
        """Record a lesson through the strict proof-gate and polarity-aware deduplicator."""
        candidate = (
            copy.deepcopy(lesson)
            if isinstance(lesson, VerifiedLesson)
            else VerifiedLesson.from_dict(lesson)
        )
        thresh = self.dedup_jaccard_threshold if dedup_threshold is None else float(dedup_threshold)

        with self._lock:
            passed_gate, reason = self._validate_proof_gate(candidate)
            if not passed_gate:
                if not candidate.lesson_id or candidate.lesson_id in self._quarantine:
                    candidate.lesson_id = candidate.lesson_id or self._allocate_id_locked("quar")
                    if candidate.lesson_id in self._quarantine:
                        candidate.lesson_id = self._allocate_id_locked("quar")
                candidate.quarantine_reason = reason
                self._quarantine[candidate.lesson_id] = candidate
                return IngestionResult(
                    status="quarantined",
                    lesson=copy.deepcopy(candidate),
                    reason=reason,
                )

            # Ensure unique lesson_id if empty
            if not candidate.lesson_id:
                candidate.lesson_id = self._allocate_id_locked("les")

            # Check exact ID update or near-duplicate across active lessons in deterministic order
            best_match: tuple[float, str, str] | None = None  # (sim, lesson_id, reason)
            if candidate.lesson_id in self._active:
                existing = self._active[candidate.lesson_id]
                opposing, _, _ = detect_opposing_polarity(existing.verified_rule, candidate.verified_rule)
                if not opposing and existing.domain == candidate.domain:
                    self._merge_lessons_locked(existing, candidate)
                    return IngestionResult(
                        status="deduplicated",
                        lesson=copy.deepcopy(existing),
                        reason="same_lesson_id_merged",
                        merged_into_lesson_id=existing.lesson_id,
                        similarity_score=1.0,
                    )
                # Different domain or opposing rule reusing an ID -> allocate fresh distinct ID
                candidate.lesson_id = self._allocate_id_locked("les")

            for lid in sorted(self._active):
                existing = self._active[lid]
                is_dup, sim, dup_reason = self._is_duplicate_pair(existing, candidate, thresh)
                if is_dup:
                    if best_match is None or sim > best_match[0]:
                        best_match = (sim, lid, dup_reason)

            if best_match is not None:
                sim, target_id, dup_reason = best_match
                keeper = self._active[target_id]
                self._merge_lessons_locked(keeper, candidate)
                return IngestionResult(
                    status="deduplicated",
                    lesson=copy.deepcopy(keeper),
                    reason=dup_reason,
                    merged_into_lesson_id=keeper.lesson_id,
                    similarity_score=sim,
                )

            self._active[candidate.lesson_id] = candidate
            self._index_dirty = True
            return IngestionResult(
                status="indexed",
                lesson=copy.deepcopy(candidate),
                reason="verified_and_indexed",
            )

    # -- 2. BM25 + Entity/Tag-Graph Index & Hybrid Retriever --

    def _lesson_document_tokens(self, lesson: VerifiedLesson) -> list[str]:
        """Construct the BM25 token stream for an active verified lesson."""
        combined = " ".join(
            [
                lesson.domain,
                " ".join(lesson.tags),
                lesson.problem_pattern,
                lesson.verified_rule,
                lesson.anti_pattern,
            ]
        )
        return tokenize_retrieval(combined)

    def _rebuild_index_locked(self) -> None:
        """Rebuild exact Okapi BM25 statistics and tag/entity co-occurrence graph."""
        doc_tokens: dict[str, list[str]] = {}
        doc_tf: dict[str, dict[str, int]] = {}
        doc_len: dict[str, int] = {}
        df: dict[str, int] = {}
        lesson_entities: dict[str, set[str]] = {}
        tag_degree: dict[str, int] = {}
        co_counts: dict[str, dict[str, int]] = {}

        total_len = 0
        for lid, lesson in self._active.items():
            toks = self._lesson_document_tokens(lesson)
            doc_tokens[lid] = toks
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            doc_tf[lid] = tf_map
            dl = len(toks)
            doc_len[lid] = dl
            total_len += dl
            for term in tf_map:
                df[term] = df.get(term, 0) + 1

            # Entity/Tag nodes attached to this lesson
            nodes: set[str] = set()
            for tag in lesson.tags:
                nodes.add(tag)
                for sub in tokenize_retrieval(tag):
                    nodes.add(sub)
            nodes.update(
                extract_technical_entities(
                    f"{lesson.problem_pattern} {lesson.verified_rule} {lesson.anti_pattern}"
                )
            )
            lesson_entities[lid] = nodes
            for node in nodes:
                tag_degree[node] = tag_degree.get(node, 0) + 1
            node_list = sorted(nodes)
            for i, u in enumerate(node_list):
                row_u = co_counts.setdefault(u, {})
                for j in range(i + 1, len(node_list)):
                    v = node_list[j]
                    row_u[v] = row_u.get(v, 0) + 1
                    row_v = co_counts.setdefault(v, {})
                    row_v[u] = row_v.get(u, 0) + 1

        # Normalize tag/entity co-occurrence edge weights (cosine/Ochiai affinity)
        tag_co: dict[str, dict[str, float]] = {}
        for u, nbrs in co_counts.items():
            deg_u = tag_degree.get(u, 1)
            row: dict[str, float] = {}
            for v, cnt in nbrs.items():
                deg_v = tag_degree.get(v, 1)
                row[v] = cnt / math.sqrt(deg_u * deg_v)
            tag_co[u] = row

        n_docs = len(self._active)
        self._doc_tokens = doc_tokens
        self._doc_tf = doc_tf
        self._doc_len = doc_len
        self._df = df
        self._avgdl = (total_len / n_docs) if n_docs > 0 else 0.0
        self._lesson_tags_and_entities = lesson_entities
        self._tag_degree = tag_degree
        self._tag_cooccurrence = tag_co
        self._index_dirty = False

    def _compute_bm25_locked(self, query_terms: set[str], lesson_id: str) -> tuple[float, list[str]]:
        """Compute exact Okapi BM25 (`k1=1.5, b=0.75`) for `(query_terms, lesson_id)`."""
        n_docs = len(self._active)
        if n_docs == 0 or self._avgdl <= 0.0:
            return 0.0, []
        tf_map = self._doc_tf.get(lesson_id, {})
        dl = self._doc_len.get(lesson_id, 0)
        if dl == 0:
            return 0.0, []
        k1 = self.bm25_k1
        b = self.bm25_b
        denom_norm = k1 * (1.0 - b + b * (dl / self._avgdl))

        score = 0.0
        matched: list[str] = []
        for term in sorted(query_terms):
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            df_t = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df_t + 0.5) / (df_t + 0.5))
            term_score = idf * ((tf * (k1 + 1.0)) / (tf + denom_norm))
            score += term_score
            matched.append(term)
        return score, matched

    def _compute_graph_boost_locked(
        self,
        prompt_lower: str,
        query_terms: set[str],
        lesson: VerifiedLesson,
        *,
        domain_hint: str | None = None,
    ) -> tuple[float, list[str]]:
        """Compute domain + direct tag/entity + 1-hop co-occurrence graph boost."""
        boost = 0.0
        matched_tags: list[str] = []

        # 1. Domain match boost
        dom_tokens = set(tokenize_retrieval(lesson.domain))
        domain_matched = False
        if domain_hint and normalize_domain(domain_hint) == lesson.domain:
            boost += 0.75
            domain_matched = True
        elif lesson.domain and (
            lesson.domain in query_terms
            or (dom_tokens and len(dom_tokens & query_terms) == len(dom_tokens))
            or (len(lesson.domain) >= 4 and lesson.domain in prompt_lower)
        ):
            boost += 0.60
            domain_matched = True

        # 2. Direct tag & entity matches (IDF-weighted by tag degree)
        direct_entity_hits: set[str] = set()
        for tag in lesson.tags:
            tag_toks = set(tokenize_retrieval(tag))
            if (
                tag in query_terms
                or (tag_toks and tag_toks.issubset(query_terms))
                or (len(tag) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(tag)}(?![a-z0-9])", prompt_lower))
            ):
                deg = self._tag_degree.get(tag, 1)
                boost += 0.45 / math.log2(2.0 + deg)
                matched_tags.append(tag)
                direct_entity_hits.add(tag)

        lesson_nodes = self._lesson_tags_and_entities.get(lesson.lesson_id, set())
        for ent in sorted(lesson_nodes - set(lesson.tags)):
            if ent in query_terms:
                deg = self._tag_degree.get(ent, 1)
                boost += 0.25 / math.log2(2.0 + deg)
                direct_entity_hits.add(ent)

        # 3. 1-hop entity/tag co-occurrence propagation (only activates if lesson has direct signal)
        if domain_matched or direct_entity_hits:
            hop_boost = 0.0
            for q_node in query_terms:
                nbrs = self._tag_cooccurrence.get(q_node)
                if not nbrs:
                    continue
                for l_node in lesson_nodes:
                    if l_node == q_node or l_node in direct_entity_hits:
                        continue
                    w = nbrs.get(l_node, 0.0)
                    if w > 0.0:
                        hop_boost += 0.15 * w
            boost += min(0.45, hop_boost)

        return boost, sorted(set(matched_tags))

    def retrieve_for_prompt(
        self,
        prompt: str,
        max_lessons: int = 3,
        max_chars: int = 1800,
        min_score: float = 0.65,
        *,
        domain_hint: str | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve up to `max_lessons` relevant verified lessons respecting `min_score` and `max_chars`.

        Enforces strict silence (`[]`) on casual chat or unrelated prompts.
        """
        if not prompt or max_lessons <= 0 or max_chars <= 0:
            return []

        prompt_lower = prompt.lower()
        query_tokens = tokenize_retrieval(prompt)
        query_terms = set(query_tokens)
        if not query_terms and not domain_hint:
            return []

        with self._lock:
            if not self._active:
                return []
            if self._index_dirty:
                self._rebuild_index_locked()

            candidates: list[RetrievalHit] = []
            for lid, lesson in self._active.items():
                bm25, matched_terms = self._compute_bm25_locked(query_terms, lid)
                graph_boost, matched_tags = self._compute_graph_boost_locked(
                    prompt_lower,
                    query_terms,
                    lesson,
                    domain_hint=domain_hint,
                )
                # Strict silence guard: zero lexical AND zero tag/domain match => 0.0
                if bm25 <= 0.0 and graph_boost <= 0.0:
                    continue
                # Prevent accidental single-word noise in long unrelated prompts when no tag/domain matches
                if (
                    len(matched_terms) == 1
                    and not matched_tags
                    and graph_boost == 0.0
                    and len(query_terms) > 2
                    and bm25 < 1.8
                ):
                    continue

                bw = lesson.bayesian_wilson_weight(
                    z=self.wilson_z,
                    prior_alpha=self.prior_alpha,
                    prior_beta=self.prior_beta,
                )
                # Monotonic reliability multiplier in [0.25, 1.25] centered on Bayesian Wilson LB
                reliability_mult = 0.25 + 1.0 * bw
                composite = (bm25 + graph_boost) * reliability_mult
                if composite < min_score:
                    continue

                candidates.append(
                    RetrievalHit(
                        lesson=copy.deepcopy(lesson),
                        score=composite,
                        bm25_score=bm25,
                        graph_boost=graph_boost,
                        wilson_weight=bw,
                        matched_terms=matched_terms,
                        matched_tags=matched_tags,
                    )
                )

            # Deterministic ranking: highest score, then higher Wilson weight, then lesson_id
            candidates.sort(key=lambda h: (-round(h.score, 12), -round(h.wilson_weight, 12), h.lesson.lesson_id))

            # Enforce BOTH max_lessons and strict max_chars budget against formatted XML block
            vault_sha = self._compute_vault_sha256_locked()
            selected: list[RetrievalHit] = []
            for hit in candidates:
                if len(selected) >= max_lessons:
                    break
                trial = selected + [hit]
                block = format_verified_lessons_block(trial, max_chars=max_chars, vault_sha256=vault_sha)
                if not block:
                    break
                # Check whether all `len(trial)` lessons fit inside `max_chars`
                expected_marker = f'count="{len(trial)}"'
                if expected_marker in block and len(block) <= max_chars:
                    selected.append(hit)
                elif not selected and 'count="1"' in block and len(block) <= max_chars:
                    # Single top hit fit via compaction
                    selected.append(hit)
                    break
                else:
                    # Try skipping an oversized secondary hit in case a shorter ranked hit fits?
                    # Preserve top-k rank fidelity by stopping once budget is saturated.
                    break
            return selected

    def build_injection_block(
        self,
        prompt: str,
        max_lessons: int = 3,
        max_chars: int = 1800,
        min_score: float = 0.65,
        *,
        domain_hint: str | None = None,
    ) -> tuple[str, list[RetrievalHit]]:
        """Retrieve relevant lessons and format the strict `<= max_chars` `<verified_lessons>` block."""
        hits = self.retrieve_for_prompt(
            prompt,
            max_lessons=max_lessons,
            max_chars=max_chars,
            min_score=min_score,
            domain_hint=domain_hint,
        )
        if not hits:
            return "", []
        with self._lock:
            vault_sha = self._compute_vault_sha256_locked()
        block = format_verified_lessons_block(hits, max_chars=max_chars, vault_sha256=vault_sha)
        return block, hits

    # -- 3. Dream Consolidation, Contradiction Auditor & EXPERIENCE.md Export/Import --

    def audit_contradictions(
        self,
        *,
        problem_overlap_threshold: float = 0.30,
    ) -> list[ContradictionFlag]:
        """Scan active verified lessons for same-domain opposing-polarity rule contradictions."""
        with self._lock:
            return self._audit_contradictions_locked(problem_overlap_threshold=problem_overlap_threshold)

    def _audit_contradictions_locked(
        self,
        *,
        problem_overlap_threshold: float = 0.30,
    ) -> list[ContradictionFlag]:
        by_domain: dict[str, list[VerifiedLesson]] = {}
        for lid in sorted(self._active):
            lesson = self._active[lid]
            by_domain.setdefault(lesson.domain, []).append(lesson)

        flags: list[ContradictionFlag] = []
        for domain in sorted(by_domain):
            lessons = by_domain[domain]
            for i in range(len(lessons)):
                a = lessons[i]
                prob_a = subject_tokens(f"{a.problem_pattern} {' '.join(a.tags)}")
                rule_subj_a = subject_tokens(a.verified_rule)
                for j in range(i + 1, len(lessons)):
                    b = lessons[j]
                    prob_b = subject_tokens(f"{b.problem_pattern} {' '.join(b.tags)}")
                    rule_subj_b = subject_tokens(b.verified_rule)
                    prob_j = token_jaccard(prob_a, prob_b)
                    rule_j = token_jaccard(rule_subj_a, rule_subj_b)
                    overlap = max(prob_j, 0.5 * prob_j + 0.5 * rule_j)
                    if overlap < problem_overlap_threshold:
                        continue
                    opposing, signals, shared_subjs = detect_opposing_polarity(
                        a.verified_rule,
                        b.verified_rule,
                    )
                    if not opposing:
                        continue
                    severity = "high" if (overlap >= 0.45 or len(shared_subjs) >= 3) else "medium"
                    sig_desc = ", ".join(f"{p} vs {n}" for p, n in signals[:3])
                    flags.append(
                        ContradictionFlag(
                            lesson_id_a=a.lesson_id,
                            lesson_id_b=b.lesson_id,
                            domain=domain,
                            problem_overlap=overlap,
                            opposing_signals=signals,
                            shared_subject_terms=shared_subjs,
                            severity=severity,
                            summary=(
                                f"Domain '{domain}' contradiction between {a.lesson_id} and {b.lesson_id} "
                                f"(overlap={overlap:.2f}, signals=[{sig_desc}], subjects={shared_subjs[:5]})."
                            ),
                        )
                    )
        return flags

    def _canonical_payload_locked(self) -> dict[str, Any]:
        sorted_active = [
            self._active[k].to_dict()
            for k in sorted(self._active, key=lambda lid: (self._active[lid].domain, lid))
        ]
        sorted_quar = [
            self._quarantine[k].to_dict()
            for k in sorted(self._quarantine, key=lambda lid: (self._quarantine[lid].domain, lid))
        ]
        sorted_pruned = [
            self._pruned[k].to_dict()
            for k in sorted(self._pruned, key=lambda lid: (self._pruned[lid].domain, lid))
        ]
        outcomes = [o.to_dict() for o in self._outcomes]
        return {
            "schema_version": VAULT_SCHEMA_VERSION,
            "active_lessons": sorted_active,
            "quarantined_lessons": sorted_quar,
            "pruned_lessons": sorted_pruned,
            "outcomes": outcomes,
        }

    def _compute_vault_sha256_locked(self) -> str:
        return hashlib.sha256(_canonical_json_bytes(self._canonical_payload_locked())).hexdigest()

    def _compute_active_sha256_locked(self) -> str:
        sorted_active = [
            self._active[k].to_dict()
            for k in sorted(self._active, key=lambda lid: (self._active[lid].domain, lid))
        ]
        return hashlib.sha256(_canonical_json_bytes(sorted_active)).hexdigest()

    def build_vault_receipt(self) -> dict[str, Any]:
        """Return a deterministic tamper-evident SHA-256 receipt for the current vault state."""
        with self._lock:
            return self._build_vault_receipt_locked()

    def _build_vault_receipt_locked(self) -> dict[str, Any]:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "vault_sha256": self._compute_vault_sha256_locked(),
            "active_lessons_sha256": self._compute_active_sha256_locked(),
            "active_count": len(self._active),
            "quarantined_count": len(self._quarantine),
            "pruned_count": len(self._pruned),
            "outcome_count": len(self._outcomes),
        }

    def export_markdown(self) -> str:
        """Export active verified lessons to deterministic sorted `EXPERIENCE.md` with SHA-256 receipt."""
        with self._lock:
            return self._export_markdown_locked()

    def _export_markdown_locked(self) -> str:
        receipt = self._build_vault_receipt_locked()
        sorted_lessons = [
            self._active[k]
            for k in sorted(self._active, key=lambda lid: (self._active[lid].domain, lid))
        ]

        lines: list[str] = [
            "# ExoCore Super-Engine Stack — Verified EXPERIENCE.md",
            "",
            f"> Schema: `{VAULT_SCHEMA_VERSION}`",
            (
                f"> Active Verified Lessons: {len(sorted_lessons)} | "
                f"Quarantined Drafts: {len(self._quarantine)} | "
                f"Pruned Degraded: {len(self._pruned)}"
            ),
            f"> Active Lessons SHA-256: `{receipt['active_lessons_sha256']}`",
            f"> Vault Receipt SHA-256: `{receipt['vault_sha256']}`",
            "",
        ]

        current_domain: str | None = None
        for lesson in sorted_lessons:
            if lesson.domain != current_domain:
                current_domain = lesson.domain
                lines.append(f"## Domain: `{current_domain}`")
                lines.append("")
            tags_fmt = ", ".join(f"`{t}`" for t in lesson.tags) if lesson.tags else "(none)"
            sup_fmt = ", ".join(f"`{s}`" for s in lesson.superseded_ids) if lesson.superseded_ids else "(none)"
            wilson = lesson.wilson_lower_bound(z=self.wilson_z)
            lines.extend(
                [
                    f"### [{lesson.lesson_id}] {lesson.domain}",
                    f"- **lesson_id**: `{_md_escape(lesson.lesson_id)}`",
                    f"- **domain**: `{_md_escape(lesson.domain)}`",
                    f"- **tags**: {tags_fmt}",
                    f"- **problem_pattern**: {_md_escape(lesson.problem_pattern)}",
                    f"- **verified_rule**: {_md_escape(lesson.verified_rule)}",
                    f"- **anti_pattern**: {_md_escape(lesson.anti_pattern)}",
                    f"- **proof_sha256**: `{lesson.proof_sha256}`",
                    f"- **verified**: `{'true' if lesson.verified else 'false'}`",
                    f"- **source_model**: `{_md_escape(lesson.source_model)}`",
                    f"- **created_utc**: `{_md_escape(lesson.created_utc)}`",
                    f"- **updated_utc**: `{_md_escape(lesson.updated_utc)}`",
                    (
                        f"- **stats**: `hits={lesson.hit_count}, successes={lesson.success_count}, "
                        f"failures={lesson.failure_count}, wilson_lb={wilson:.4f}`"
                    ),
                    f"- **superseded_ids**: {sup_fmt}",
                    "",
                ]
            )

        body_text = "\n".join(lines).rstrip() + "\n"
        md_body_sha256 = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
        md_receipt = dict(receipt)
        md_receipt["markdown_body_sha256"] = md_body_sha256
        receipt_comment = (
            "<!-- RSI_VAULT_RECEIPT "
            + json.dumps(md_receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            + " -->\n"
        )
        return body_text + receipt_comment

    def consolidate_vault(
        self,
        *,
        dedup_threshold: float | None = None,
        contradiction_overlap_threshold: float = 0.30,
        prune_failure_rate: float = 0.50,
        min_trials_for_prune: int = 3,
        export_markdown_path: Path | str | None = None,
    ) -> ConsolidationReport:
        """Run Dream Consolidation: prune degraded rules, merge duplicates, audit contradictions, export EXPERIENCE.md."""
        thresh = self.dedup_jaccard_threshold if dedup_threshold is None else float(dedup_threshold)

        with self._lock:
            before_count = len(self._active)
            pruned_records: list[dict[str, Any]] = []
            merged_pairs: list[dict[str, Any]] = []

            # Step 1: Prune low-reliability lessons whose observed failure rate exceeds threshold
            to_prune: list[str] = []
            for lid in sorted(self._active):
                lesson = self._active[lid]
                trials = lesson.observed_trials()
                fail_rate = lesson.observed_failure_rate()
                if trials >= min_trials_for_prune and fail_rate > prune_failure_rate:
                    to_prune.append(lid)
                    pruned_records.append(
                        {
                            "lesson_id": lid,
                            "domain": lesson.domain,
                            "trials": trials,
                            "success_count": lesson.success_count,
                            "failure_count": lesson.failure_count,
                            "failure_rate": round(fail_rate, 4),
                            "reason": (
                                f"observed_failure_rate ({fail_rate:.3f}) > "
                                f"threshold ({prune_failure_rate:.3f}) over {trials} trials"
                            ),
                        }
                    )
            for lid in to_prune:
                pruned = self._active.pop(lid)
                pruned.quarantine_reason = "pruned_high_failure_rate"
                pruned.updated_utc = utc_now_iso()
                self._pruned[lid] = pruned
                self._index_dirty = True

            # Step 2: Merge overlapping / near-duplicate active lessons (same domain, non-opposing)
            # Rank candidates so the highest-reliability / most-confirmed lesson is kept.
            ordered_ids = sorted(
                self._active.keys(),
                key=lambda lid: (
                    -round(self._active[lid].bayesian_wilson_weight(z=self.wilson_z, prior_alpha=self.prior_alpha, prior_beta=self.prior_beta), 8),
                    -self._active[lid].success_count,
                    -self._active[lid].hit_count,
                    self._active[lid].created_utc,
                    lid,
                ),
            )
            absorbed: set[str] = set()
            for i, keeper_id in enumerate(ordered_ids):
                if keeper_id in absorbed or keeper_id not in self._active:
                    continue
                keeper = self._active[keeper_id]
                for other_id in ordered_ids[i + 1 :]:
                    if other_id in absorbed or other_id not in self._active:
                        continue
                    other = self._active[other_id]
                    is_dup, sim, dup_reason = self._is_duplicate_pair(keeper, other, thresh)
                    if is_dup:
                        self._merge_lessons_locked(keeper, other)
                        self._active.pop(other_id, None)
                        absorbed.add(other_id)
                        merged_pairs.append(
                            {
                                "kept_id": keeper_id,
                                "merged_id": other_id,
                                "domain": keeper.domain,
                                "similarity": round(sim, 4),
                                "reason": dup_reason,
                            }
                        )

            # Step 3: Contradiction Audit over surviving active lessons
            contradictions = self._audit_contradictions_locked(
                problem_overlap_threshold=contradiction_overlap_threshold
            )

            # Step 4: Deterministic EXPERIENCE.md export + SHA-256 vault receipt
            md_text = self._export_markdown_locked()
            written_path: str | None = None
            if export_markdown_path is not None:
                p = atomic_write_text(export_markdown_path, md_text)
                written_path = str(p)

            receipt = self._build_vault_receipt_locked()
            receipt["markdown_sha256"] = hashlib.sha256(md_text.encode("utf-8")).hexdigest()

            return ConsolidationReport(
                schema_version=CONSOLIDATION_SCHEMA_VERSION,
                timestamp_utc=utc_now_iso(),
                before_active_count=before_count,
                after_active_count=len(self._active),
                quarantined_count=len(self._quarantine),
                pruned_total_count=len(self._pruned),
                merged_pairs=merged_pairs,
                contradictions=contradictions,
                pruned_lessons=pruned_records,
                markdown_output=md_text,
                exported_markdown_path=written_path,
                vault_receipt=receipt,
            )

    @staticmethod
    def _parse_backtick_list(raw: str) -> list[str]:
        stripped = raw.strip()
        if stripped in ("(none)", "`none`", "none", ""):
            return []
        items = re.findall(r"`([^`]+)`", stripped)
        if items:
            return items
        return [x.strip() for x in stripped.split(",") if x.strip() and x.strip() not in ("(none)", "none")]

    @staticmethod
    def _strip_single_backticks(raw: str) -> str:
        s = raw.strip()
        if len(s) >= 2 and s[0] == "`" and s[-1] == "`":
            return s[1:-1]
        return s

    @classmethod
    def parse_markdown_lessons(
        cls,
        markdown_text: str,
        *,
        verify_legacy_entries: bool = True,
    ) -> list[VerifiedLesson]:
        """Parse lessons from compiled `EXPERIENCE.md` or legacy `ExperienceStore` `EXPERIENCE.md`.

        - Compiled `### [lesson_id] domain` blocks preserve every field losslessly and never
          bypass proof-gating (`verified` and `proof_sha256` are read verbatim).
        - Legacy `- [DOMAIN/TAG] rule text` bullets are parsed cleanly; when
          `verify_legacy_entries=True`, deterministic provenance SHA-256 digests are derived
          from the legacy line, whereas `verify_legacy_entries=False` leaves them unverified
          for quarantine inspection.
        """
        lessons: list[VerifiedLesson] = []
        lines = markdown_text.splitlines()

        # First pass: parse structured compiled sections (`### [id] ...`)
        i = 0
        n = len(lines)
        while i < n:
            line = lines[i].strip()
            if line.startswith("### ["):
                fields: dict[str, str] = {}
                i += 1
                while i < n:
                    cur = lines[i].strip()
                    if cur.startswith("### [") or cur.startswith("## ") or cur.startswith("<!-- RSI_VAULT_RECEIPT"):
                        break
                    m = re.match(r"^-\s+\*\*([a-z0-9_]+)\*\*:\s*(.*)$", cur)
                    if m:
                        fields[m.group(1)] = m.group(2)
                    i += 1
                if fields:
                    stats_raw = cls._strip_single_backticks(fields.get("stats", ""))
                    hits_m = re.search(r"hits=(\d+)", stats_raw)
                    succ_m = re.search(r"successes=(\d+)", stats_raw)
                    fail_m = re.search(r"failures=(\d+)", stats_raw)
                    verified_str = cls._strip_single_backticks(fields.get("verified", "false")).lower()
                    verified_val = verified_str == "true"
                    lesson = VerifiedLesson(
                        lesson_id=_md_unescape(cls._strip_single_backticks(fields.get("lesson_id", ""))),
                        domain=_md_unescape(cls._strip_single_backticks(fields.get("domain", ""))),
                        tags=cls._parse_backtick_list(fields.get("tags", "")),
                        problem_pattern=_md_unescape(fields.get("problem_pattern", "")),
                        verified_rule=_md_unescape(fields.get("verified_rule", "")),
                        anti_pattern=_md_unescape(fields.get("anti_pattern", "")),
                        proof_sha256=cls._strip_single_backticks(fields.get("proof_sha256", "")),
                        verified=verified_val,
                        source_model=_md_unescape(cls._strip_single_backticks(fields.get("source_model", ""))),
                        created_utc=_md_unescape(cls._strip_single_backticks(fields.get("created_utc", ""))),
                        hit_count=int(hits_m.group(1)) if hits_m else 1,
                        success_count=int(succ_m.group(1)) if succ_m else 0,
                        failure_count=int(fail_m.group(1)) if fail_m else 0,
                        updated_utc=_md_unescape(cls._strip_single_backticks(fields.get("updated_utc", ""))),
                        superseded_ids=cls._parse_backtick_list(fields.get("superseded_ids", "")),
                    )
                    lessons.append(lesson)
                continue

            # Legacy ExperienceStore single-line bullet (`- [FORMAL/OVERFLOW] ...` or `- [RSI_CODE 2026-12-18] ...`)
            leg = _LEGACY_BULLET_RE.match(line)
            if leg:
                raw_tag = leg.group(1)
                raw_date = leg.group(2)
                body = leg.group(3).strip()
                parts = [p for p in re.split(r"[/\-]+", raw_tag.lower()) if p]
                domain = normalize_domain(parts[0] if parts else raw_tag)
                tags = normalize_tags(parts + ["legacy_experience_md"])
                created = f"{raw_date}T00:00:00+00:00" if raw_date else "1970-01-01T00:00:00+00:00"
                # Deterministic ID & optional deterministic legacy provenance hash
                line_digest = compute_proof_sha256(f"legacy_experience_md::{raw_tag}::{body}")
                lesson = VerifiedLesson(
                    lesson_id=f"legacy_{line_digest[:12]}",
                    domain=domain,
                    tags=tags,
                    problem_pattern=f"Legacy {raw_tag} pattern: {body}",
                    verified_rule=body,
                    anti_pattern="",
                    proof_sha256=line_digest if verify_legacy_entries else "",
                    verified=bool(verify_legacy_entries),
                    source_model="legacy_experience_md",
                    created_utc=created,
                    updated_utc=created,
                )
                lessons.append(lesson)
            i += 1
        return lessons

    @classmethod
    def verify_markdown_integrity(cls, markdown_or_path: str | Path) -> tuple[bool, str]:
        """Verify tamper-evident SHA-256 receipt embedded inside a compiled `EXPERIENCE.md`."""
        text = (
            Path(markdown_or_path).read_text(encoding="utf-8")
            if isinstance(markdown_or_path, Path)
            else str(markdown_or_path)
        )
        matches = list(_MD_RECEIPT_RE.finditer(text))
        if not matches:
            return False, "missing_rsi_vault_receipt_comment"
        last = matches[-1]
        try:
            receipt = json.loads(last.group(1))
        except json.JSONDecodeError as exc:
            return False, f"malformed_receipt_json: {exc}"

        expected_body_sha = str(receipt.get("markdown_body_sha256", ""))
        if not is_valid_proof_sha256(expected_body_sha):
            return False, "missing_or_malformed_markdown_body_sha256"

        body_before_receipt = text[: last.start()]
        actual_body_sha = hashlib.sha256(body_before_receipt.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_body_sha, expected_body_sha.lower()):
            return False, (
                f"markdown_body_tampered: expected={expected_body_sha[:16]} "
                f"actual={actual_body_sha[:16]}"
            )

        # Also cross-check parsed active lessons digest against active_lessons_sha256
        expected_active_sha = str(receipt.get("active_lessons_sha256", ""))
        if expected_active_sha:
            parsed = cls.parse_markdown_lessons(body_before_receipt, verify_legacy_entries=False)
            sorted_dicts = [
                l.to_dict() for l in sorted(parsed, key=lambda x: (x.domain, x.lesson_id))
            ]
            actual_active_sha = hashlib.sha256(_canonical_json_bytes(sorted_dicts)).hexdigest()
            if not hmac.compare_digest(actual_active_sha, expected_active_sha.lower()):
                return False, (
                    f"active_lessons_digest_mismatch: expected={expected_active_sha[:16]} "
                    f"actual={actual_active_sha[:16]}"
                )
        return True, "ok"

    def import_from_markdown(
        self,
        markdown_or_path: str | Path,
        *,
        verify_receipt: bool = False,
        verify_legacy_entries: bool = True,
    ) -> dict[str, Any]:
        """Parse and ingest lessons from compiled or legacy `EXPERIENCE.md` through the proof gate."""
        if isinstance(markdown_or_path, Path):
            text = markdown_or_path.read_text(encoding="utf-8")
        else:
            raw = str(markdown_or_path)
            if "\n" not in raw and len(raw) < 512 and Path(raw).is_file():
                text = Path(raw).read_text(encoding="utf-8")
            else:
                text = raw

        if verify_receipt:
            ok, reason = self.verify_markdown_integrity(text)
            if not ok:
                raise VaultIntegrityError(f"EXPERIENCE.md integrity verification failed: {reason}")

        parsed = self.parse_markdown_lessons(text, verify_legacy_entries=verify_legacy_entries)
        indexed = 0
        deduplicated = 0
        quarantined = 0
        results: list[IngestionResult] = []
        for lesson in parsed:
            res = self.record_lesson(lesson)
            results.append(res)
            if res.status == "indexed":
                indexed += 1
            elif res.status == "deduplicated":
                deduplicated += 1
            else:
                quarantined += 1
        return {
            "parsed_count": len(parsed),
            "indexed": indexed,
            "deduplicated": deduplicated,
            "quarantined": quarantined,
            "results": results,
        }

    # -- 4. Longitudinal RSI Telemetry --

    def record_outcome(
        self,
        lesson_ids: str | Sequence[str] | None,
        passed: bool,
        *,
        task_id: str = "",
        domain: str = "",
        cycle: int = 1,
        phase: str = "after",
        source_model: str = "",
        latency_ms: float | None = None,
        notes: str = "",
    ) -> OutcomeRecord:
        """Record a task execution outcome and update referenced active lesson reliability stats."""
        if lesson_ids is None:
            ids: list[str] = []
        elif isinstance(lesson_ids, str):
            ids = [lesson_ids.strip()] if lesson_ids.strip() else []
        else:
            seen: set[str] = set()
            ids = []
            for lid in lesson_ids:
                s = str(lid).strip()
                if s and s not in seen:
                    seen.add(s)
                    ids.append(s)

        phase_norm = (phase or "after").strip().lower()
        if phase_norm in ("baseline", "before", "pre", "pre_injection"):
            phase_canon = "before"
        elif phase_norm in ("after", "post", "post_injection", "injected"):
            phase_canon = "after"
        else:
            raise ValueError(f"Invalid phase {phase!r}; expected 'before'/'baseline' or 'after'/'post_injection'")

        with self._lock:
            event_id = f"evt_{len(self._outcomes) + 1:06d}"
            inferred_domain = normalize_domain(domain)
            if not inferred_domain and ids:
                for lid in ids:
                    if lid in self._active:
                        inferred_domain = self._active[lid].domain
                        break

            # Update per-lesson reliability counters for post-injection evaluations
            if phase_canon == "after" and ids:
                now_iso = utc_now_iso()
                for lid in ids:
                    lesson = self._active.get(lid)
                    if lesson is not None:
                        if passed:
                            lesson.success_count += 1
                        else:
                            lesson.failure_count += 1
                        lesson.updated_utc = now_iso
                        self._index_dirty = True

            record = OutcomeRecord(
                event_id=event_id,
                timestamp_utc=utc_now_iso(),
                task_id=str(task_id or "").strip(),
                domain=inferred_domain,
                cycle=int(cycle),
                phase=phase_canon,
                passed=bool(passed),
                lesson_ids=ids,
                source_model=str(source_model or "").strip(),
                latency_ms=float(latency_ms) if latency_ms is not None else None,
                notes=str(notes or "").strip(),
            )
            self._outcomes.append(record)
            return record

    def compute_rsi_metrics(self) -> dict[str, Any]:
        """Compute longitudinal before/after pass rates, cycle trajectory, per-lesson lift, and SHA-256 receipt."""
        with self._lock:
            before_events = [o for o in self._outcomes if o.phase == "before"]
            after_events = [o for o in self._outcomes if o.phase == "after"]

            def _rate_block(evts: list[OutcomeRecord]) -> dict[str, Any]:
                att = len(evts)
                pas = sum(1 for e in evts if e.passed)
                return {
                    "attempted": att,
                    "passed": pas,
                    "failed": att - pas,
                    "pass_rate": round(pas / att, 6) if att > 0 else None,
                }

            before_stats = _rate_block(before_events)
            after_stats = _rate_block(after_events)
            overall_delta = (
                round(after_stats["pass_rate"] - before_stats["pass_rate"], 6)
                if before_stats["pass_rate"] is not None and after_stats["pass_rate"] is not None
                else None
            )

            # Cycle trajectory
            by_cycle: dict[int, list[OutcomeRecord]] = {}
            for evt in self._outcomes:
                by_cycle.setdefault(evt.cycle, []).append(evt)
            cycle_rows: list[dict[str, Any]] = []
            prev_rate: float | None = None
            first_rate: float | None = None
            for cyc in sorted(by_cycle):
                evts = by_cycle[cyc]
                att = len(evts)
                pas = sum(1 for e in evts if e.passed)
                rate = pas / att if att > 0 else 0.0
                if first_rate is None:
                    first_rate = rate
                cycle_rows.append(
                    {
                        "cycle": cyc,
                        "attempted": att,
                        "passed": pas,
                        "failed": att - pas,
                        "pass_rate": round(rate, 6),
                        "delta_from_prev_cycle": round(rate - prev_rate, 6) if prev_rate is not None else None,
                        "delta_from_first_cycle": round(rate - first_rate, 6),
                    }
                )
                prev_rate = rate

            # Domain breakdown
            domains_seen = sorted({e.domain for e in self._outcomes if e.domain} | {l.domain for l in self._active.values()})
            by_domain: dict[str, dict[str, Any]] = {}
            domain_before_rates: dict[str, float] = {}
            for dom in domains_seen:
                db = _rate_block([e for e in before_events if e.domain == dom])
                da = _rate_block([e for e in after_events if e.domain == dom])
                if db["pass_rate"] is not None:
                    domain_before_rates[dom] = db["pass_rate"]
                delta = (
                    round(da["pass_rate"] - db["pass_rate"], 6)
                    if db["pass_rate"] is not None and da["pass_rate"] is not None
                    else None
                )
                by_domain[dom] = {
                    "before_attempted": db["attempted"],
                    "before_pass_rate": db["pass_rate"],
                    "after_attempted": da["attempted"],
                    "after_pass_rate": da["pass_rate"],
                    "pass_rate_delta": delta,
                }

            # Model breakdown
            models_seen = sorted({e.source_model for e in self._outcomes if e.source_model})
            by_model = {
                m: _rate_block([e for e in self._outcomes if e.source_model == m])
                for m in models_seen
            }

            # Per-lesson lift (includes active and pruned lessons for full accountability)
            per_lesson_lift: dict[str, dict[str, Any]] = {}
            all_tracked = list(self._active.values()) + list(self._pruned.values())
            for lesson in sorted(all_tracked, key=lambda x: (x.domain, x.lesson_id)):
                trials = lesson.observed_trials()
                s_rate = (lesson.success_count / trials) if trials > 0 else None
                f_rate = (lesson.failure_count / trials) if trials > 0 else None
                base_rate = domain_before_rates.get(lesson.domain, before_stats["pass_rate"])
                lift = (
                    round(s_rate - base_rate, 6)
                    if s_rate is not None and base_rate is not None
                    else None
                )
                per_lesson_lift[lesson.lesson_id] = {
                    "lesson_id": lesson.lesson_id,
                    "status": "active" if lesson.lesson_id in self._active else "pruned",
                    "domain": lesson.domain,
                    "source_model": lesson.source_model,
                    "hit_count": lesson.hit_count,
                    "trials": trials,
                    "success_count": lesson.success_count,
                    "failure_count": lesson.failure_count,
                    "success_rate": round(s_rate, 6) if s_rate is not None else None,
                    "failure_rate": round(f_rate, 6) if f_rate is not None else None,
                    "wilson_lower_bound": round(lesson.wilson_lower_bound(z=self.wilson_z), 6),
                    "bayesian_wilson_weight": round(
                        lesson.bayesian_wilson_weight(
                            z=self.wilson_z,
                            prior_alpha=self.prior_alpha,
                            prior_beta=self.prior_beta,
                        ),
                        6,
                    ),
                    "baseline_pass_rate": round(base_rate, 6) if base_rate is not None else None,
                    "lift_vs_baseline": lift,
                }

            domain_counts: dict[str, int] = {}
            for l in self._active.values():
                domain_counts[l.domain] = domain_counts.get(l.domain, 0) + 1

            return {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "total_outcomes": len(self._outcomes),
                "before": before_stats,
                "after": after_stats,
                "overall_pass_rate_delta": overall_delta,
                "cycles": cycle_rows,
                "by_domain": by_domain,
                "by_model": by_model,
                "per_lesson_lift": per_lesson_lift,
                "vault_summary": {
                    "active_count": len(self._active),
                    "quarantined_count": len(self._quarantine),
                    "pruned_count": len(self._pruned),
                    "active_by_domain": dict(sorted(domain_counts.items())),
                },
                "vault_receipt": self._build_vault_receipt_locked(),
            }

    # -- 5. Atomic Save / Reload & Tamper-Evident Verification (JSON + SQLite) --

    def save(self, path: Path | str) -> dict[str, Any]:
        """Atomically persist the vault as a SHA-256-sealed JSON envelope (`temp -> fsync -> os.replace`)."""
        with self._lock:
            payload = self._canonical_payload_locked()
            receipt = self._build_vault_receipt_locked()
            envelope = {
                "schema_version": VAULT_SCHEMA_VERSION,
                "saved_utc": utc_now_iso(),
                "config": {
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                    "dedup_jaccard_threshold": self.dedup_jaccard_threshold,
                    "wilson_z": self.wilson_z,
                    "prior_alpha": self.prior_alpha,
                    "prior_beta": self.prior_beta,
                },
                "receipt": receipt,
                "payload": payload,
            }
            atomic_write_json(path, envelope)
            return receipt

    @classmethod
    def verify_file_integrity(cls, path: Path | str) -> tuple[bool, str]:
        """Verify SHA-256 tamper integrity of a saved JSON vault file."""
        p = Path(path)
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"read_or_json_error: {exc}"
        if not isinstance(doc, Mapping):
            return False, "invalid_envelope_type"
        receipt = doc.get("receipt")
        payload = doc.get("payload")
        if not isinstance(receipt, Mapping) or not isinstance(payload, Mapping):
            return False, "missing_receipt_or_payload"

        expected_sha = str(receipt.get("vault_sha256", ""))
        if not is_valid_proof_sha256(expected_sha):
            return False, "missing_or_malformed_vault_sha256"

        actual_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
        if not hmac.compare_digest(actual_sha, expected_sha.lower()):
            return False, f"vault_sha256_mismatch: expected={expected_sha[:16]} actual={actual_sha[:16]}"

        # Verify active_lessons_sha256 and counts consistency
        active_list = payload.get("active_lessons", [])
        if not isinstance(active_list, list):
            return False, "invalid_active_lessons_type"
        expected_active_sha = str(receipt.get("active_lessons_sha256", ""))
        if expected_active_sha:
            actual_active_sha = hashlib.sha256(_canonical_json_bytes(active_list)).hexdigest()
            if not hmac.compare_digest(actual_active_sha, expected_active_sha.lower()):
                return False, "active_lessons_sha256_mismatch"

        if int(receipt.get("active_count", -1)) != len(active_list):
            return False, "active_count_mismatch"

        # Re-verify every active lesson passes proof gate (defense-in-depth against forged payloads)
        for idx, item in enumerate(active_list):
            if not isinstance(item, Mapping):
                return False, f"invalid_active_lesson_at_{idx}"
            if item.get("verified") is not True or not is_valid_proof_sha256(item.get("proof_sha256")):
                return False, f"active_lesson_failed_proof_gate_at_{idx}"

        return True, "ok"

    @classmethod
    def load(cls, path: Path | str, *, verify_integrity: bool = True) -> EpisodicMemoryVault:
        """Load a saved vault from JSON, enforcing SHA-256 tamper verification by default."""
        p = Path(path)
        if verify_integrity:
            ok, reason = cls.verify_file_integrity(p)
            if not ok:
                raise VaultIntegrityError(f"Vault integrity verification failed for {p}: {reason}")

        doc = json.loads(p.read_text(encoding="utf-8"))
        cfg = doc.get("config", {}) if isinstance(doc.get("config"), Mapping) else {}
        vault = cls(
            bm25_k1=float(cfg.get("bm25_k1", 1.5)),
            bm25_b=float(cfg.get("bm25_b", 0.75)),
            dedup_jaccard_threshold=float(cfg.get("dedup_jaccard_threshold", 0.65)),
            wilson_z=float(cfg.get("wilson_z", 1.96)),
            prior_alpha=float(cfg.get("prior_alpha", 2.0)),
            prior_beta=float(cfg.get("prior_beta", 0.5)),
        )
        payload = doc.get("payload", {})
        with vault._lock:
            for item in payload.get("active_lessons", []):
                lesson = VerifiedLesson.from_dict(item)
                passed_gate, gate_reason = vault._validate_proof_gate(lesson)
                if not passed_gate:
                    raise VaultIntegrityError(
                        f"Active lesson {lesson.lesson_id!r} failed proof gate on load: {gate_reason}"
                    )
                vault._active[lesson.lesson_id] = lesson
            for item in payload.get("quarantined_lessons", []):
                lesson = VerifiedLesson.from_dict(item)
                vault._quarantine[lesson.lesson_id] = lesson
            for item in payload.get("pruned_lessons", []):
                lesson = VerifiedLesson.from_dict(item)
                vault._pruned[lesson.lesson_id] = lesson
            for item in payload.get("outcomes", []):
                vault._outcomes.append(OutcomeRecord.from_dict(item))
            vault._next_seq = max(
                1,
                len(vault._active) + len(vault._quarantine) + len(vault._pruned) + 1,
            )
            vault._index_dirty = True
        return vault

    def export_sqlite(self, db_path: Path | str) -> dict[str, Any]:
        """Atomically export a queryable SQLite snapshot (`temp db -> fsync -> os.replace`) with SHA-256 receipt."""
        target = Path(db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = self._canonical_payload_locked()
            receipt = self._build_vault_receipt_locked()

        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".sqlite.tmp",
        )
        os.close(tmp_fd)
        try:
            conn = sqlite3.connect(tmp_name)
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    CREATE TABLE vault_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE lessons (
                        lesson_id TEXT PRIMARY KEY,
                        bucket TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        tags_json TEXT NOT NULL,
                        problem_pattern TEXT NOT NULL,
                        verified_rule TEXT NOT NULL,
                        anti_pattern TEXT NOT NULL,
                        proof_sha256 TEXT NOT NULL,
                        verified INTEGER NOT NULL,
                        source_model TEXT NOT NULL,
                        created_utc TEXT NOT NULL,
                        updated_utc TEXT NOT NULL,
                        hit_count INTEGER NOT NULL,
                        success_count INTEGER NOT NULL,
                        failure_count INTEGER NOT NULL,
                        canonical_rule_hash TEXT NOT NULL,
                        superseded_json TEXT NOT NULL,
                        quarantine_reason TEXT NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE outcomes (
                        event_id TEXT PRIMARY KEY,
                        timestamp_utc TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        cycle INTEGER NOT NULL,
                        phase TEXT NOT NULL,
                        passed INTEGER NOT NULL,
                        lesson_ids_json TEXT NOT NULL,
                        source_model TEXT NOT NULL,
                        latency_ms REAL,
                        notes TEXT NOT NULL
                    )
                    """
                )
                cur.execute("INSERT INTO vault_meta VALUES (?, ?)", ("schema_version", VAULT_SCHEMA_VERSION))
                cur.execute("INSERT INTO vault_meta VALUES (?, ?)", ("receipt_json", json.dumps(receipt, sort_keys=True)))

                for bucket, key in (
                    ("active", "active_lessons"),
                    ("quarantined", "quarantined_lessons"),
                    ("pruned", "pruned_lessons"),
                ):
                    for row in payload[key]:
                        cur.execute(
                            """
                            INSERT INTO lessons VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                row["lesson_id"],
                                bucket,
                                row["domain"],
                                json.dumps(row["tags"]),
                                row["problem_pattern"],
                                row["verified_rule"],
                                row["anti_pattern"],
                                row["proof_sha256"],
                                1 if row["verified"] else 0,
                                row["source_model"],
                                row["created_utc"],
                                row["updated_utc"],
                                int(row["hit_count"]),
                                int(row["success_count"]),
                                int(row["failure_count"]),
                                row["canonical_rule_hash"],
                                json.dumps(row["superseded_ids"]),
                                row["quarantine_reason"],
                            ),
                        )

                for o in payload["outcomes"]:
                    cur.execute(
                        "INSERT INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            o["event_id"],
                            o["timestamp_utc"],
                            o["task_id"],
                            o["domain"],
                            int(o["cycle"]),
                            o["phase"],
                            1 if o["passed"] else 0,
                            json.dumps(o["lesson_ids"]),
                            o["source_model"],
                            o["latency_ms"],
                            o["notes"],
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

            with open(tmp_name, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
            tmp_name = ""
            _fsync_directory_best_effort(target.parent)
            return receipt
        finally:
            if tmp_name:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Proof-Gated RSI Episodic Memory Compiler & BM25+Entity Graph Retriever."
    )
    ap.add_argument("--vault", required=True, help="Path to JSON vault file.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify", help="Verify SHA-256 tamper integrity of the JSON vault.")
    sub.add_parser("metrics", help="Print longitudinal RSI telemetry metrics JSON.")

    p_ret = sub.add_parser("retrieve", help="Retrieve relevant verified lessons for a prompt.")
    p_ret.add_argument("--prompt", required=True)
    p_ret.add_argument("--max-lessons", type=int, default=3)
    p_ret.add_argument("--max-chars", type=int, default=1800)
    p_ret.add_argument("--min-score", type=float, default=0.65)
    p_ret.add_argument("--domain-hint", default=None)

    p_con = sub.add_parser("consolidate", help="Run Dream Consolidation and optionally export EXPERIENCE.md.")
    p_con.add_argument("--export-md", default=None)
    p_con.add_argument("--prune-failure-rate", type=float, default=0.50)
    p_con.add_argument("--min-trials", type=int, default=3)

    p_imp = sub.add_parser("import-md", help="Import lessons from compiled or legacy EXPERIENCE.md.")
    p_imp.add_argument("--md", required=True)
    p_imp.add_argument("--verify-receipt", action="store_true")
    p_imp.add_argument("--no-verify-legacy", action="store_true")

    args = ap.parse_args(list(argv) if argv is not None else None)
    vault_path = Path(args.vault)

    if args.cmd == "verify":
        ok, reason = EpisodicMemoryVault.verify_file_integrity(vault_path)
        print(json.dumps({"ok": ok, "reason": reason, "vault": str(vault_path)}, indent=2))
        return 0 if ok else 2

    vault = EpisodicMemoryVault.load(vault_path) if vault_path.exists() else EpisodicMemoryVault()

    if args.cmd == "metrics":
        print(json.dumps(vault.compute_rsi_metrics(), indent=2))
        return 0

    if args.cmd == "retrieve":
        block, hits = vault.build_injection_block(
            args.prompt,
            max_lessons=args.max_lessons,
            max_chars=args.max_chars,
            min_score=args.min_score,
            domain_hint=args.domain_hint,
        )
        print(
            json.dumps(
                {
                    "hit_count": len(hits),
                    "chars": len(block),
                    "block": block,
                    "hits": [
                        {
                            "lesson_id": h.lesson.lesson_id,
                            "domain": h.lesson.domain,
                            "score": round(h.score, 4),
                            "bm25": round(h.bm25_score, 4),
                            "graph_boost": round(h.graph_boost, 4),
                            "wilson_weight": round(h.wilson_weight, 4),
                        }
                        for h in hits
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "consolidate":
        report = vault.consolidate_vault(
            prune_failure_rate=args.prune_failure_rate,
            min_trials_for_prune=args.min_trials,
            export_markdown_path=args.export_md,
        )
        vault.save(vault_path)
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.cmd == "import-md":
        summary = vault.import_from_markdown(
            Path(args.md),
            verify_receipt=args.verify_receipt,
            verify_legacy_entries=not args.no_verify_legacy,
        )
        receipt = vault.save(vault_path)
        print(
            json.dumps(
                {
                    "parsed_count": summary["parsed_count"],
                    "indexed": summary["indexed"],
                    "deduplicated": summary["deduplicated"],
                    "quarantined": summary["quarantined"],
                    "vault_receipt": receipt,
                },
                indent=2,
            )
        )
        return 0

    return 1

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
        "name": "exocore_rsi_episodic_memory_compiler",
        "description": "Proof-gated Recursive Self-Improvement (RSI) episodic memory compiler with Wilson reliability scoring, contradiction auditing, and dream consolidation.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["compile_and_retrieve", "wilson_score", "detect_contradiction"],
                    "default": "compile_and_retrieve",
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
    """Unified fail-closed ExoCore dispatcher for Proof-Gated RSI Episodic Memory Compiler."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "compile_and_retrieve")
        if act == "compile_and_retrieve":
            vault = EpisodicMemoryVault()
            seed_lessons = [
                VerifiedLesson(
                    lesson_id="exocore_lesson_decimal_01",
                    domain="finance",
                    tags=["decimal", "accounting", "fx"],
                    problem_pattern="Floating-point rounding drift during multi-currency ledger reconciliation",
                    verified_rule="Always represent monetary amounts with Decimal quantized to exact minor units before summing.",
                    anti_pattern="Using IEEE-754 binary float for ledger balance accumulation",
                    proof_sha256=compute_proof_sha256({"verifier": "decimal_ledger_test", "passed": True, "delta": "0.00"}),
                    verified=True,
                    source_model="ExoCore-Frontier",
                    success_count=5,
                    failure_count=0,
                ),
                VerifiedLesson(
                    lesson_id="exocore_lesson_sat_02",
                    domain="formal_proof",
                    tags=["sat", "cnf", "resolution"],
                    problem_pattern="Unverified UNSAT claim without explicit resolution or DRAT witness",
                    verified_rule="Always attach a machine-checkable resolution chain or Farkas dual certificate before marking UNSAT.",
                    anti_pattern="Accepting heuristic timeout as an UNSAT proof",
                    proof_sha256=compute_proof_sha256({"verifier": "lcf_resolution_kernel", "passed": True}),
                    verified=True,
                    source_model="ExoCore-Frontier",
                    success_count=4,
                    failure_count=0,
                ),
            ]
            ingested = [vault.record_lesson(l) for l in seed_lessons]
            query = str(p.get("prompt", "Fix multi-currency ledger reconciliation rounding drift with Decimal"))
            hits = vault.retrieve_for_prompt(query, max_lessons=int(p.get("max_lessons", 3)), min_score=float(p.get("min_score", 0.25)))
            cons = vault.consolidate_vault()
            receipt = vault.build_vault_receipt()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "rsi_episodic_memory_compiler",
                "action": act,
                "counts": vault.counts(),
                "ingested_statuses": [getattr(r, "status", str(r)) for r in ingested],
                "retrieved_hits": [
                    {
                        "lesson_id": h.lesson.lesson_id,
                        "score": round(float(h.score), 6),
                        "verified_rule": h.lesson.verified_rule,
                    }
                    for h in hits
                ],
                "consolidation": cons.to_dict(),
                "vault_receipt": receipt,
            })
        if act == "wilson_score":
            s = int(p.get("successes", 8))
            f = int(p.get("failures", 1))
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "rsi_episodic_memory_compiler",
                "action": act,
                "wilson_lower_bound": wilson_lower_bound(s, f),
                "bayesian_wilson_reliability": bayesian_wilson_reliability(s, f),
            })
        if act == "detect_contradiction":
            ra = str(p.get("rule_a", "Always use Decimal for currency accounting."))
            rb = str(p.get("rule_b", "Never use Decimal for currency accounting."))
            res = detect_opposing_polarity(ra, rb)
            return _exocore_json_sanitize({"ok": True, "engine": "rsi_episodic_memory_compiler", "action": act, "opposing": res})
        return {"ok": False, "engine": "rsi_episodic_memory_compiler", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "rsi_episodic_memory_compiler", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
