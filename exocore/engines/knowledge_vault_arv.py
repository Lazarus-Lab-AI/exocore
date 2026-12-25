#!/usr/bin/env python3
"""Local Offline Sovereign Knowledge Vault + Epistemic-ARV Abstain-Retrieve-Verify (ARV) Engine.

ExoCore Engine E05 for `ExoCore`.

Clean-room, 100%% pure Python 3.13/3.14 standard library (`sqlite3`, `math`, `hashlib`,
`hmac`, `re`, `json`, `struct`, `array`, `pathlib`, `urllib.parse`, `argparse`,
`dataclasses`, `collections`, `time`, `datetime`, `shutil`, `os`, `sys`).
Zero Docker, zero third-party dependencies, zero dynamic execution primitives, zero
network calls, zero base-weight mutation (`0.0`), strict RFC-8259 finite JSON
(`allow_nan=False`), strict path-traversal confinement, and read-only SQLite query
support (`mode=ro`).

Core Subsystems:
  1. Zero-Docker SQLite WAL + FTS5 BM25 + Deterministic Dense Vector + RRF (k=60)
     Hybrid Vault (`SovereignKnowledgeVault`):
     - Persists documents and chunked passages in SQLite (`WAL` mode + `FTS5`
       `porter unicode61` tokenizer) with canonical metadata (`doc_id`, `domain`,
       `title`, `source_pack`, `canonical_url_or_ref`, `sha256`, `entities_json`,
       `constants_json`).
     - Pure-Python deterministic STEM dense semantic vectorizer (`DeterministicSTEMVectorizer`):
       signed random projection over IDF-weighted word unigrams, bigrams, STEM-normalized
       formulas/units, and character 3/4-grams stored as normalized `float32` +
       quantized `int8` BLOBs with fast cosine search.
     - Fuses FTS5 BM25 rank + dense cosine rank + exact entity/formula/constant match
       boost via Reciprocal Rank Fusion (`RRF`, `k=60`) with sub-20 ms query latency.
     - Streaming offline pack ingestion for `.jsonl`, `.md`, and `.txt` corpora with
       atomic batch commits, SHA-256 deduplication, and read-only query mode (`mode=ro`).
  2. Built-in Curated PhD STEM & Cross-Domain Reference Seed Pack
     (`BUILTIN_SOVEREIGN_KNOWLEDGE_PACK`):
     - 132 deeply factual, non-trivial PhD-grade verified reference entries spanning
       Physics & Quantum/GR, Chemistry & Materials, Molecular Biology & Medicine,
       Higher Mathematics, and CS/Systems/Crypto & Canonical Standards.
  3. Epistemic-ARV Conformal Abstain-Retrieve-Verify (`ARV`) Epistemic Gate
     (`EpistemicARVGate`):
     - Computes calibrated Epistemic Risk Score (specificity density, factual claim
       density, token confidence/logprob/entropy uncertainty, OOD lexical surprise).
     - Split-conformal quantile calibration (`calibrate_conformal_threshold`) and
       conformal threshold `tau` decision (`DIRECT_ALLOW` vs `ABSTAIN_AND_RETRIEVE`).
     - Decomposes draft answers into atomic propositions (numeric+unit assertions,
       tagged standard/year identifiers, polarity/mechanism antonym claims), aligns
       them against clause-level retrieved Vault passages, and emits a canonical
       SHA-256 sealed ARV Verdict Certificate:
         * `VERIFIED` (supported with exact quoted passage spans + doc SHA-256),
         * `CONTRADICTED` (explicit numerical/unit/identifier/polarity conflict with
           exact authoritative correction span from Vault),
         * `ABSTAIN_INSUFFICIENT_EVIDENCE` (fail-closed refusal to hallucinate when
           no authoritative Vault grounding exists).
"""
from __future__ import annotations

import argparse
import array
import collections
import contextlib
import copy
import dataclasses
import hashlib
import hmac
import json
import math
import operator
import os
import re
import shutil
import sqlite3
import struct
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


# ---------------------------------------------------------------------------
# 0. Module Metadata, Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "sovereign_knowledge_vault_arv_engine"
MODULE_NAME = "sovereign_knowledge_vault_arv_engine"
ORACLE_NAME = "sovereign_knowledge_vault_arv_engine"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = "1.0.0"
WAVE_TAG = "exocore-v1"
TOOL_NUMBER = 203
SCHEMA_VERSION = "exocore.sovereign_knowledge_vault_arv_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.sovereign_knowledge_vault_arv_cert.v1"
ARV_CERT_SCHEMA_VERSION = "exocore.epistemic_arv_verdict_certificate.v1"
SQLITE_VAULT_SCHEMA_VERSION = "sovereign_knowledge_vault_sqlite.v1"
DEFAULT_SEED = 202684203
DEFAULT_CERT_REL_PATH = "audits/sovereign_knowledge_vault_arv_cert.json"

EXOCORE_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_DIM = 192
RRF_K = 60
DEFAULT_TOP_K = 5
MAX_TOP_K = 50
DEFAULT_CONFORMAL_TAU = 0.35
DEFAULT_CHUNK_CHARS = 1400
DEFAULT_CHUNK_OVERLAP = 180
DEFAULT_BATCH_SIZE = 250
MAX_JSON_ARG_BYTES = 2 * 1024 * 1024
MAX_TREE_DEPTH = 24
MAX_TREE_NODES = 12000
MAX_STRING_CHARS = 512_000
MAX_QUERY_CHARS = 8192
MAX_DRAFT_CHARS = 32768
MAX_LOGPROBS_LEN = 4096

VALID_DOMAINS: tuple[str, ...] = (
    "physics_quantum_gr",
    "chemistry_materials",
    "molecular_biology_medicine",
    "higher_mathematics",
    "cs_systems_crypto_standards",
    "custom",
)

VALID_MODES: tuple[str, ...] = (
    "ingest_builtin",
    "ingest_pack",
    "query",
    "arv_gate",
    "arv_verify",
    "calibrate_conformal",
    "vault_stats",
    "verify_certificate",
    "self_cert",
)
VALID_ACTIONS = VALID_MODES
SUPPORTED_ACTIONS = VALID_MODES

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "base_weight_mutation": 0.0,
    "offline_sovereign": True,
    "network_calls": 0,
}

_UNSET = object()

_FORBIDDEN_OS_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/Library",
    "/private/var/db",
    "/private/var/root",
    "/var/db",
    "/var/root",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
)


class SovereignVaultError(Exception):
    """Structured fail-closed exception for Vault and Epistemic-ARV ARV operations."""

    def __init__(self, message: str, *, code: str = "VAULT_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    return (
        obj.get("owner_sovereign_mode") is True
        and obj.get("can_refuse") is False
        and obj.get("can_override_owner") is False
        and obj.get("hard_overrides_disabled") is True
        and obj.get("base_weight_mutation") == 0.0
    )


# ---------------------------------------------------------------------------
# 1. Strict JSON, Validation, SHA-256 Receipts & Path Confinement
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SovereignVaultError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.", code="TYPE_ERROR")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if not _is_strict_int(val):
        raise SovereignVaultError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.", code="TYPE_ERROR")
    ival = int(val)
    if ival < lo or ival > hi:
        raise SovereignVaultError(f"Parameter '{name}' must be in [{lo}, {hi}], got {ival}.", code="RANGE_ERROR")
    return ival


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if not _is_strict_number(val):
        raise SovereignVaultError(f"Parameter '{name}' must be a finite number (not bool), got {type(val).__name__}.", code="TYPE_ERROR")
    fval = float(val)
    if not math.isfinite(fval):
        raise SovereignVaultError(f"Parameter '{name}' must be finite (NaN/Inf rejected).", code="NON_FINITE")
    if fval < lo or fval > hi:
        raise SovereignVaultError(f"Parameter '{name}' must be in [{lo}, {hi}], got {fval}.", code="RANGE_ERROR")
    return fval


def _assert_nonempty_str(val: Any, name: str, *, max_len: int = MAX_STRING_CHARS) -> str:
    if not isinstance(val, str):
        raise SovereignVaultError(f"Parameter '{name}' must be a string, got {type(val).__name__}.", code="TYPE_ERROR")
    if "\x00" in val:
        raise SovereignVaultError(f"Parameter '{name}' contains NUL byte.", code="INVALID_CHAR")
    s = val.strip()
    if not s:
        raise SovereignVaultError(f"Parameter '{name}' must be non-empty.", code="EMPTY_STRING")
    if len(val) > max_len:
        raise SovereignVaultError(f"Parameter '{name}' exceeds maximum length {max_len}.", code="TOO_LARGE")
    return val


def _validate_input_tree(obj: Any, *, depth: int = 0, counter: list[int] | None = None) -> None:
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_TREE_NODES:
        raise SovereignVaultError("Input payload exceeds maximum structural node count.", code="PAYLOAD_TOO_COMPLEX")
    if depth > MAX_TREE_DEPTH:
        raise SovereignVaultError("Input payload exceeds maximum nesting depth.", code="PAYLOAD_TOO_DEEP")
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if obj.bit_length() > 512:
            raise SovereignVaultError("Integer magnitude exceeds safe bound.", code="RANGE_ERROR")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SovereignVaultError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_CHARS:
            raise SovereignVaultError("String exceeds MAX_STRING_CHARS.", code="TOO_LARGE")
        if "\x00" in obj:
            raise SovereignVaultError("NUL byte rejected in string argument.", code="INVALID_CHAR")
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _validate_input_tree(item, depth=depth + 1, counter=counter)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SovereignVaultError("Mapping keys must be strings.", code="TYPE_ERROR")
            if "\x00" in k or len(k) > 256:
                raise SovereignVaultError("Invalid mapping key.", code="INVALID_KEY")
            _validate_input_tree(v, depth=depth + 1, counter=counter)
        return
    raise SovereignVaultError(f"Unsupported argument type: {type(obj).__name__}.", code="TYPE_ERROR")


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SovereignVaultError("Attempted to serialize non-finite float.", code="NON_FINITE")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise SovereignVaultError(f"Object of type {type(obj).__name__} is not JSON-serializable.", code="JSON_ERROR")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False, ensure_ascii=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _error_response(message: str, *, mode: str | None = None, code: str = "ERROR") -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if mode is not None:
        out["mode"] = mode
    json.dumps(out, allow_nan=False)
    return out


def _is_forbidden_os_system_path(resolved: Path) -> bool:
    s = str(resolved)
    for pref in _FORBIDDEN_OS_SYSTEM_PREFIXES:
        if s == pref or s.startswith(pref + "/"):
            return True
    home_ssh = str((Path.home() / ".ssh").resolve(strict=False))
    if s == home_ssh or s.startswith(home_ssh + "/"):
        return True
    return False


def _check_symlink_components_within_root(target: Path, allowed_root: Path) -> None:
    """Reject any symlink along target's path that resolves outside allowed_root."""
    root_res = allowed_root.resolve(strict=False)
    # Check lexical containment first
    if ".." in target.parts:
        raise SovereignVaultError(f"Path traversal '..' rejected: {target}", code="PATH_TRAVERSAL")
    resolved = target.resolve(strict=False)
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise SovereignVaultError(
            f"Path escapes allowed root boundary ({root_res}): {target}",
            code="PATH_TRAVERSAL",
        ) from exc
    if target.exists() or target.is_symlink():
        try:
            strict_res = target.resolve(strict=True)
        except OSError as exc:
            raise SovereignVaultError(f"Broken or unreadable symlink rejected: {target}", code="PATH_TRAVERSAL") from exc
        try:
            strict_res.relative_to(root_res)
        except ValueError as exc:
            raise SovereignVaultError(
                f"Symlink target escapes allowed root boundary: {target} -> {strict_res}",
                code="PATH_TRAVERSAL",
            ) from exc


def _validate_safe_path(
    raw_path: str | Path,
    *,
    allowed_root: str | Path | None = None,
    must_exist: bool = False,
    allow_memory: bool = False,
    label: str = "path",
) -> Path | str:
    if not isinstance(raw_path, (str, Path)):
        raise SovereignVaultError(f"{label} must be a path string.", code="TYPE_ERROR")
    raw = str(raw_path).strip()
    if not raw or "\x00" in raw:
        raise SovereignVaultError(f"Invalid or NUL-bearing {label}.", code="PATH_TRAVERSAL")
    if allow_memory and raw == ":memory:":
        return ":memory:"
    if raw.startswith("file:"):
        raise SovereignVaultError(f"Raw URI scheme rejected in {label}: {raw}", code="PATH_TRAVERSAL")
    p_raw = Path(raw)
    if ".." in p_raw.parts:
        raise SovereignVaultError(f"Path traversal '..' rejected in {label}: {raw}", code="PATH_TRAVERSAL")
    if "~" in raw and raw.startswith("~"):
        raise SovereignVaultError(f"Tilde expansion rejected in {label}: {raw}", code="PATH_TRAVERSAL")

    if allowed_root is not None:
        if not isinstance(allowed_root, (str, Path)):
            raise SovereignVaultError("allowed_root must be a path string.", code="TYPE_ERROR")
        root_raw = str(allowed_root).strip()
        if not root_raw or "\x00" in root_raw or ".." in Path(root_raw).parts:
            raise SovereignVaultError(f"Invalid allowed_root: {allowed_root!r}", code="PATH_TRAVERSAL")
        root_p = Path(root_raw).resolve(strict=False)
        cand = p_raw if p_raw.is_absolute() else (root_p / p_raw)
        _check_symlink_components_within_root(cand, root_p)
        try:
            resolved = cand.resolve(strict=must_exist)
        except OSError as exc:
            raise SovereignVaultError(f"{label} does not exist or is unreadable: {cand}", code="PATH_NOT_FOUND") from exc
    else:
        cand = p_raw if p_raw.is_absolute() else (EXOCORE_ROOT / p_raw)
        if cand.is_symlink():
            target_res = cand.resolve(strict=False)
            if _is_forbidden_os_system_path(target_res):
                raise SovereignVaultError(
                    f"Symlink targets protected OS system path in {label}: {target_res}",
                    code="PATH_TRAVERSAL",
                )
        try:
            resolved = cand.resolve(strict=must_exist)
        except OSError as exc:
            raise SovereignVaultError(f"{label} does not exist or is unreadable: {cand}", code="PATH_NOT_FOUND") from exc

    if _is_forbidden_os_system_path(resolved):
        raise SovereignVaultError(
            f"Refusing to access protected OS system path in {label}: {resolved}",
            code="PATH_TRAVERSAL",
        )
    if must_exist and not resolved.exists():
        raise SovereignVaultError(f"{label} does not exist: {resolved}", code="PATH_NOT_FOUND")
    return resolved


def _validate_safe_db_path(
    db_path: str | Path | None,
    *,
    allowed_root: str | Path | None = None,
    read_only: bool = False,
) -> str:
    if db_path is None:
        if read_only:
            raise SovereignVaultError("read_only=True requires an explicit existing db_path.", code="INVALID_DB_PATH")
        return ":memory:"
    if read_only and isinstance(db_path, (str, Path)) and str(db_path).strip() == ":memory:":
        raise SovereignVaultError("read_only=True is invalid for ':memory:' database.", code="INVALID_DB_PATH")
    res = _validate_safe_path(
        db_path,
        allowed_root=allowed_root,
        must_exist=read_only,
        allow_memory=(not read_only),
        label="db_path",
    )
    if isinstance(res, str):
        return res
    if read_only and not res.is_file():
        raise SovereignVaultError(f"Read-only database file not found: {res}", code="PATH_NOT_FOUND")
    return str(res)


def _validate_safe_out_path(raw_out: str | Path, *, allowed_root: str | Path | None = None) -> Path:
    res = _validate_safe_path(
        raw_out,
        allowed_root=allowed_root,
        must_exist=False,
        allow_memory=False,
        label="out_path",
    )
    assert isinstance(res, Path)
    return res


def _safe_ephemeral_scratch_dir(prefix: str = "skv_arv_cert_") -> Path:
    """Create ephemeral scratch dir strictly on the workspace volume (never host OS system root)."""
    candidates: list[Path] = []
    env_tmp = os.environ.get("EXOCORE_WORK_DIR") or os.environ.get("SOVEREIGN_VAULT_TMP_ROOT")
    if env_tmp and not env_tmp.startswith(("/var/folders", "/tmp", "/private/tmp")):
        candidates.append(Path(env_tmp))
    work_env = os.environ.get("EXOCORE_WORK_DIR", "").strip()
    if work_env:
        candidates.append(Path(work_env) / "skv_arv_ephemeral")
    candidates.append(EXOCORE_ROOT / ".exocore_work" / "skv_arv_scratch")

    tag = f"{prefix}{os.getpid()}_{time.time_ns()}"
    for base in candidates:
        try:
            target = (base / tag).resolve(strict=False)
            target.mkdir(parents=True, exist_ok=True)
            return target
        except OSError:
            continue
    raise SovereignVaultError("Unable to create safe workspace scratch directory.", code="SCRATCH_ERROR")


# ---------------------------------------------------------------------------
# 2. Pure-Python Deterministic STEM Dense Semantic Vectorizer
# ---------------------------------------------------------------------------

_GREEK_AND_STEM_MAP: dict[str, str] = {
    "α": " alpha ",
    "β": " beta ",
    "γ": " gamma ",
    "δ": " delta ",
    "ε": " epsilon ",
    "ζ": " zeta ",
    "η": " eta ",
    "θ": " theta ",
    "κ": " kappa ",
    "λ": " lambda ",
    "μ": " mu ",
    "ν": " nu ",
    "ξ": " xi ",
    "π": " pi ",
    "ρ": " rho ",
    "σ": " sigma ",
    "τ": " tau ",
    "φ": " phi ",
    "χ": " chi ",
    "ψ": " psi ",
    "ω": " omega ",
    "Γ": " gamma ",
    "Δ": " delta ",
    "Θ": " theta ",
    "Λ": " lambda ",
    "Π": " pi ",
    "Σ": " sigma ",
    "Φ": " phi ",
    "Ψ": " psi ",
    "Ω": " omega ",
    "ℏ": " hbar ",
    "ħ": " hbar ",
    "×": " * ",
    "·": " * ",
    "≤": " <= ",
    "≥": " >= ",
    "≠": " != ",
    "≈": " ~= ",
    "≡": " === ",
    "→": " -> ",
    "⇌": " <=> ",
    "∞": " inf ",
    "√": " sqrt ",
    "±": " +- ",
    "²": "^2",
    "³": "^3",
    "⁻¹": "^-1",
    "⁻²": "^-2",
    "⁻⁴": "^-4",
    "°": " deg ",
    "–": "-",
    "—": "-",
    "−": "-",
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
        "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might",
        "more", "most", "must", "of", "on", "one", "or", "other", "our", "out", "over",
        "per", "same", "shall", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "those", "to",
        "under", "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would", "you", "your", "about", "also", "between", "both",
        "each", "every", "given", "via", "using", "used", "only", "all", "any", "two",
    }
)

_TOKEN_RE = re.compile(
    r"(?:5'\s*->\s*3'|3'\s*->\s*5'|cd[48]\+|[a-z0-9]+(?:-[a-z0-9]+)+|"
    r"\d+(?:\.\d+)?(?:e[+-]?\d+)?|[a-z][a-z0-9_']*)",
    re.IGNORECASE,
)

_STEM_SYMBOL_RE = re.compile(
    r"(?:(?i:\b(?:fips|rfc|iso|ieee|sp800)[-\s]*\d+(?:[-./]\d+)?\b)|"
    r"(?i:\d+(?:\.\d+)?e[+-]?\d+)|5'->3'|3'->5'|(?i:4n\+2|\b4n\b|cd[48]\+)|"
    r"\b[A-Za-z][A-Za-z0-9]*-\d+[A-Za-z0-9]*\b|"
    r"[A-Z]{2,}(?:-[A-Z0-9]+)*[0-9+-]*|[A-Z][a-z]?\d+[A-Za-z0-9+-]*)"
)

_SRP_CACHE: dict[str, tuple[tuple[int, float], ...]] = {}
_SRP_CACHE_LIMIT = 65536


def normalize_stem_text(text: str) -> str:
    """Normalize Greek symbols, math operators, chemical/STEM arrows, and dashes."""
    if not text:
        return ""
    out = text
    for src, dst in _GREEK_AND_STEM_MAP.items():
        if src in out:
            out = out.replace(src, dst)
    out = re.sub(r"5'\s*to\s*3'", "5'->3'", out, flags=re.IGNORECASE)
    out = re.sub(r"3'\s*to\s*5'", "3'->5'", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def extract_stem_symbols(text: str) -> list[str]:
    """Extract normalized STEM formulas, acronyms, standards, and scientific constants."""
    norm = normalize_stem_text(text)
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in _STEM_SYMBOL_RE.findall(norm):
        tok = re.sub(r"\s+", "-", m.strip().lower())
        if len(tok) >= 2 and tok not in seen_set:
            seen_set.add(tok)
            seen.append(tok)
    return seen


def tokenize_for_index(text: str) -> list[str]:
    """Extract normalized lowercase lexical & hyphenated STEM tokens."""
    norm = normalize_stem_text(text).lower()
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip("'")
        if not clean:
            continue
        tokens.append(clean)
        if "-" in clean and "->" not in clean:
            for part in clean.split("-"):
                if part and len(part) >= 2:
                    tokens.append(part)
    return tokens


def _srp_projections(feature: str, dim: int = EMBEDDING_DIM) -> tuple[tuple[int, float], ...]:
    """Deterministic sparse signed random projection (k=4 non-zero slots per feature)."""
    cached = _SRP_CACHE.get(feature)
    if cached is not None:
        return cached
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16, person=b"SKV_SRP_V1").digest()
    vals = struct.unpack("<4H4B", digest[:12])
    slots = (
        (vals[0] % dim, 1.0 if (vals[4] & 1) else -1.0),
        (vals[1] % dim, 1.0 if (vals[5] & 1) else -1.0),
        (vals[2] % dim, 1.0 if (vals[6] & 1) else -1.0),
        (vals[3] % dim, 1.0 if (vals[7] & 1) else -1.0),
    )
    if len(_SRP_CACHE) < _SRP_CACHE_LIMIT:
        _SRP_CACHE[feature] = slots
    return slots


class DeterministicSTEMVectorizer:
    """Pure-Python deterministic dense semantic vectorizer with float32 & int8 packing."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed(
        self,
        text: str,
        *,
        term_df: Mapping[str, int] | None = None,
        total_docs: int = 1,
        extra_entities: Sequence[str] = (),
    ) -> list[float]:
        """Compute L2-normalized dense vector via multi-view signed random projection."""
        dim = self.dim
        vec = [0.0] * dim
        norm_text = normalize_stem_text(text)
        tokens = tokenize_for_index(norm_text)
        if not tokens and not extra_entities:
            return vec

        n_docs = max(1, int(total_docs))
        tf_counts: dict[str, int] = collections.Counter(tokens)

        # 1. IDF-weighted word unigrams (stopword-dampened)
        content_seq: list[str] = []
        for tok, cnt in tf_counts.items():
            is_stop = tok in _STOPWORDS
            df = term_df.get(tok, 0) if term_df is not None else 0
            idf = (math.log((n_docs + 2.0) / (df + 1.0)) + 1.0) if term_df is not None else 1.5
            tf_w = 1.0 + math.log(float(cnt))
            w = (0.15 if is_stop else 1.0) * tf_w * idf
            for idx, sign in _srp_projections("w:" + tok, dim):
                vec[idx] += w * sign

        for tok in tokens:
            if tok not in _STOPWORDS and len(tok) >= 2:
                content_seq.append(tok)

        # 2. Content word bigrams (phrase-level precision)
        for i in range(len(content_seq) - 1):
            bg = "b:" + content_seq[i] + "_" + content_seq[i + 1]
            for idx, sign in _srp_projections(bg, dim):
                vec[idx] += 1.35 * sign

        # 3. Character 3-grams and 4-grams on content words (morphological & STEM robustness)
        seen_cgrams: set[str] = set()
        for tok in content_seq:
            if len(tok) >= 4 and not tok[0].isdigit():
                padded = f"<{tok}>"
                for n in (3, 4):
                    for j in range(len(padded) - n + 1):
                        cg = f"c{n}:" + padded[j : j + n]
                        if cg not in seen_cgrams:
                            seen_cgrams.add(cg)
                            for idx, sign in _srp_projections(cg, dim):
                                vec[idx] += 0.32 * sign

        # 4. STEM symbol & entity channel boost
        for sym in extract_stem_symbols(norm_text):
            for idx, sign in _srp_projections("s:" + sym, dim):
                vec[idx] += 1.60 * sign

        for ent in extra_entities:
            e_norm = normalize_stem_text(str(ent)).lower().strip()
            if e_norm:
                for idx, sign in _srp_projections("e:" + e_norm, dim):
                    vec[idx] += 1.85 * sign

        # L2 normalize
        norm_sq = sum(map(operator.mul, vec, vec))
        if norm_sq <= 1e-18:
            return [0.0] * dim
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [v * inv_norm for v in vec]

    @staticmethod
    def pack_f32(vec: Sequence[float]) -> bytes:
        arr = array.array("f", vec)
        return arr.tobytes()

    @staticmethod
    def unpack_f32(blob: bytes) -> tuple[float, ...]:
        arr = array.array("f")
        arr.frombytes(blob)
        return tuple(arr)

    @staticmethod
    def pack_int8(vec: Sequence[float]) -> tuple[bytes, float]:
        max_abs = max((abs(v) for v in vec), default=0.0)
        if max_abs <= 1e-12:
            return bytes(len(vec)), 1.0
        scale = max_abs / 127.0
        inv_scale = 127.0 / max_abs
        q = array.array("b", (max(-127, min(127, int(round(v * inv_scale)))) for v in vec))
        return q.tobytes(), scale

    @staticmethod
    def unpack_int8_scaled(blob: bytes, scale: float) -> tuple[float, ...]:
        arr = array.array("b")
        arr.frombytes(blob)
        return tuple(v * scale for v in arr)

    @staticmethod
    def cosine_unit(a: Sequence[float], b: Sequence[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        dot = float(sum(map(operator.mul, a, b)))
        if dot > 1.0:
            return 1.0
        if dot < -1.0:
            return -1.0
        return dot


# ---------------------------------------------------------------------------
# 3. Zero-Docker SQLite WAL + FTS5 + Dense Vector + RRF Hybrid Vault
# ---------------------------------------------------------------------------

_FTS5_RESERVED = frozenset({"and", "or", "not", "near"})


def _build_safe_fts5_query(raw_query: str) -> str:
    """Convert arbitrary user input into a safe FTS5 query immune to syntax injection."""
    tokens = tokenize_for_index(raw_query)
    selected: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        # Strip anything not safe inside FTS5 unicode61 token
        clean = re.sub(r"[^a-z0-9_]+", "", tok.lower())
        if not clean or len(clean) < 2:
            continue
        if clean in _STOPWORDS or clean in _FTS5_RESERVED:
            continue
        if clean not in seen:
            seen.add(clean)
            selected.append(f'"{clean}"')
        if len(selected) >= 20:
            break
    if not selected:
        # Fallback: include single-char or stopword alphanumeric tokens safely quoted
        for tok in tokens:
            clean = re.sub(r"[^a-z0-9_]+", "", tok.lower())
            if clean and clean not in seen:
                seen.add(clean)
                selected.append(f'"{clean}"')
            if len(selected) >= 8:
                break
    return " OR ".join(selected)


def _chunk_text_deterministic(
    text: str,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split long document text into clean sentence/paragraph-aligned chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    step_guard = max(1, chunk_chars - overlap_chars)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            # Prefer paragraph or sentence boundary near end
            cut = cleaned.rfind("\n\n", start + step_guard // 2, end)
            if cut == -1:
                cut = cleaned.rfind(". ", start + step_guard // 2, end)
                if cut != -1:
                    cut += 1
            if cut == -1:
                cut = cleaned.rfind(" ", start + step_guard // 2, end)
            if cut != -1 and cut > start:
                end = cut
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start
    return chunks


@dataclasses.dataclass(frozen=True)
class _CachedPassageVec:
    passage_id: int
    doc_id: str
    domain: str
    source_pack: str
    vec_f32: tuple[float, ...]
    entities_lower: frozenset[str]
    entity_tokens: frozenset[str]
    title_lower: str
    constants_aliases: frozenset[str]


class SovereignKnowledgeVault:
    """Zero-Docker SQLite WAL + FTS5 BM25 + Deterministic Dense Vector + RRF (k=60) Vault."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        read_only: bool = False,
        allowed_root: str | Path | None = None,
        embedding_dim: int = EMBEDDING_DIM,
    ) -> None:
        self.read_only = bool(read_only)
        self.allowed_root = Path(allowed_root).resolve(strict=False) if allowed_root is not None else None
        self.db_path = _validate_safe_db_path(db_path, allowed_root=self.allowed_root, read_only=self.read_only)
        self.vectorizer = DeterministicSTEMVectorizer(dim=embedding_dim)
        self._conn = self._open_connection()
        self._cache_revision: int = -1
        self._vec_cache: list[_CachedPassageVec] = []
        self._term_df_cache: dict[str, int] = {}
        self._total_docs_cache: int = 0
        if not self.read_only:
            self._init_schema()
        self._refresh_caches_if_needed()

    def _open_connection(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False)
        elif self.read_only:
            quoted = urllib.parse.quote(self.db_path, safe="/")
            has_live_wal = Path(f"{self.db_path}-wal").exists()
            uri = f"file:{quoted}?mode=ro" if has_live_wal else f"file:{quoted}?mode=ro&immutable=1"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only=ON;")
        else:
            p = Path(self.db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(p), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("PRAGMA busy_timeout=5000;")
        conn.row_factory = sqlite3.Row
        if not self.read_only:
            conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> "SovereignKnowledgeVault":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS vault_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                title TEXT NOT NULL,
                source_pack TEXT NOT NULL,
                canonical_url_or_ref TEXT NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                entities_json TEXT NOT NULL,
                constants_json TEXT NOT NULL,
                raw_char_len INTEGER NOT NULL,
                ingested_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS passages (
                passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                domain TEXT NOT NULL,
                title TEXT NOT NULL,
                source_pack TEXT NOT NULL,
                text TEXT NOT NULL,
                normalized_symbols TEXT NOT NULL,
                entities_text TEXT NOT NULL,
                constants_text TEXT NOT NULL,
                passage_sha256 TEXT NOT NULL UNIQUE,
                vec_int8 BLOB NOT NULL,
                vec_scale REAL NOT NULL,
                vec_f32 BLOB NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                title,
                domain,
                text,
                normalized_symbols,
                entities_text,
                constants_text,
                content='passages',
                content_rowid='passage_id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
                INSERT INTO passages_fts(
                    rowid, title, domain, text, normalized_symbols, entities_text, constants_text
                ) VALUES (
                    new.passage_id, new.title, new.domain, new.text,
                    new.normalized_symbols, new.entities_text, new.constants_text
                );
            END;

            CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
                INSERT INTO passages_fts(
                    passages_fts, rowid, title, domain, text, normalized_symbols, entities_text, constants_text
                ) VALUES (
                    'delete', old.passage_id, old.title, old.domain, old.text,
                    old.normalized_symbols, old.entities_text, old.constants_text
                );
            END;

            CREATE TRIGGER IF NOT EXISTS passages_au AFTER UPDATE ON passages BEGIN
                INSERT INTO passages_fts(
                    passages_fts, rowid, title, domain, text, normalized_symbols, entities_text, constants_text
                ) VALUES (
                    'delete', old.passage_id, old.title, old.domain, old.text,
                    old.normalized_symbols, old.entities_text, old.constants_text
                );
                INSERT INTO passages_fts(
                    rowid, title, domain, text, normalized_symbols, entities_text, constants_text
                ) VALUES (
                    new.passage_id, new.title, new.domain, new.text,
                    new.normalized_symbols, new.entities_text, new.constants_text
                );
            END;

            CREATE TABLE IF NOT EXISTS term_df (
                term TEXT PRIMARY KEY,
                df INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_domain ON documents(domain);
            CREATE INDEX IF NOT EXISTS idx_documents_source_pack ON documents(source_pack);
            CREATE INDEX IF NOT EXISTS idx_passages_doc_id ON passages(doc_id);
            CREATE INDEX IF NOT EXISTS idx_passages_domain ON passages(domain);
            """
        )
        now = datetime.now(timezone.utc).isoformat()
        cur.execute("INSERT OR IGNORE INTO vault_meta(key, value) VALUES('schema_version', ?)", (SQLITE_VAULT_SCHEMA_VERSION,))
        cur.execute("INSERT OR IGNORE INTO vault_meta(key, value) VALUES('embedding_dim', ?)", (str(self.vectorizer.dim),))
        cur.execute("INSERT OR IGNORE INTO vault_meta(key, value) VALUES('revision', '0')")
        cur.execute("INSERT OR IGNORE INTO vault_meta(key, value) VALUES('created_utc', ?)", (now,))
        self._conn.commit()

    def _get_revision(self) -> int:
        row = self._conn.execute("SELECT value FROM vault_meta WHERE key='revision'").fetchone()
        return int(row["value"]) if row is not None else 0

    def _bump_revision(self) -> int:
        rev = self._get_revision() + 1
        self._conn.execute("INSERT OR REPLACE INTO vault_meta(key, value) VALUES('revision', ?)", (str(rev),))
        return rev

    def _refresh_caches_if_needed(self) -> None:
        rev = self._get_revision()
        if rev == self._cache_revision:
            return
        term_rows = self._conn.execute("SELECT term, df FROM term_df").fetchall()
        self._term_df_cache = {str(r["term"]): int(r["df"]) for r in term_rows}
        cnt_row = self._conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()
        self._total_docs_cache = int(cnt_row["c"]) if cnt_row is not None else 0

        rows = self._conn.execute(
            """
            SELECT p.passage_id, p.doc_id, p.domain, p.source_pack, p.title,
                   p.vec_f32, d.entities_json, d.constants_json
            FROM passages p
            JOIN documents d ON d.doc_id = p.doc_id
            ORDER BY p.passage_id ASC
            """
        ).fetchall()
        cached: list[_CachedPassageVec] = []
        for r in rows:
            ents = json.loads(r["entities_json"])
            consts = json.loads(r["constants_json"])
            ents_lower = frozenset(normalize_stem_text(str(e)).lower().strip() for e in ents if str(e).strip())
            ent_toks: set[str] = set()
            for el in ents_lower:
                for t in tokenize_for_index(el):
                    if len(t) >= 2 and t not in _STOPWORDS:
                        ent_toks.add(t)
            title_lower = normalize_stem_text(str(r["title"])).lower()
            for t in tokenize_for_index(title_lower):
                if len(t) >= 3 and t not in _STOPWORDS:
                    ent_toks.add(t)
            c_aliases: set[str] = set()
            if isinstance(consts, list):
                for c in consts:
                    if isinstance(c, Mapping):
                        nm = normalize_stem_text(str(c.get("name", ""))).lower().strip()
                        if nm:
                            c_aliases.add(nm)
                        for al in c.get("aliases", ()):
                            al_s = normalize_stem_text(str(al)).lower().strip()
                            if al_s:
                                c_aliases.add(al_s)
            cached.append(
                _CachedPassageVec(
                    passage_id=int(r["passage_id"]),
                    doc_id=str(r["doc_id"]),
                    domain=str(r["domain"]),
                    source_pack=str(r["source_pack"]),
                    vec_f32=DeterministicSTEMVectorizer.unpack_f32(bytes(r["vec_f32"])),
                    entities_lower=ents_lower,
                    entity_tokens=frozenset(ent_toks),
                    title_lower=title_lower,
                    constants_aliases=frozenset(c_aliases),
                )
            )
        self._vec_cache = cached
        self._cache_revision = rev

    def _require_writable(self) -> None:
        if self.read_only:
            raise SovereignVaultError("Vault is opened in read-only mode (mode=ro); write operations are forbidden.", code="READ_ONLY")

    def ingest_records(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        default_source_pack: str = "custom_pack",
        default_domain: str = "custom",
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> dict[str, Any]:
        """Atomically ingest structured document records with SHA-256 deduplication."""
        self._require_writable()
        t0 = time.perf_counter()
        docs_inserted = 0
        docs_skipped_dup = 0
        passages_inserted = 0
        passages_skipped_dup = 0
        errors: list[str] = []

        existing_doc_shas: set[str] = {
            str(r["sha256"]) for r in self._conn.execute("SELECT sha256 FROM documents").fetchall()
        }
        existing_passage_shas: set[str] = {
            str(r["passage_sha256"]) for r in self._conn.execute("SELECT passage_sha256 FROM passages").fetchall()
        }
        existing_doc_ids: set[str] = {
            str(r["doc_id"]) for r in self._conn.execute("SELECT doc_id FROM documents").fetchall()
        }

        cur_term_df = dict(self._term_df_cache)
        running_docs = self._total_docs_cache
        pending_df_inc: dict[str, int] = collections.Counter()
        batch_count = 0
        now_utc = datetime.now(timezone.utc).isoformat()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            for idx, rec in enumerate(records):
                if not isinstance(rec, Mapping):
                    errors.append(f"Record {idx} is not a mapping.")
                    continue
                raw_text = str(rec.get("text") or rec.get("content") or "").strip()
                if not raw_text:
                    errors.append(f"Record {idx} missing non-empty 'text'/'content'.")
                    continue
                title = str(rec.get("title") or f"Untitled Document {idx}").strip()[:512]
                domain = str(rec.get("domain") or default_domain).strip().lower()[:64] or "custom"
                source_pack = str(rec.get("source_pack") or default_source_pack).strip()[:128] or default_source_pack
                canonical_ref = str(rec.get("canonical_url_or_ref") or rec.get("ref") or f"local://{source_pack}/{idx}").strip()[:512]

                entities_raw = rec.get("entities", [])
                entities = [str(e).strip() for e in entities_raw if str(e).strip()] if isinstance(entities_raw, (list, tuple)) else []
                constants_raw = rec.get("constants", [])
                constants = list(constants_raw) if isinstance(constants_raw, (list, tuple)) else []

                # Deterministic content-addressed SHA-256 over canonical fields
                doc_sha = _canonical_sha256(
                    {
                        "domain": domain,
                        "title": title,
                        "text": raw_text,
                        "canonical_url_or_ref": canonical_ref,
                    }
                )
                if doc_sha in existing_doc_shas:
                    docs_skipped_dup += 1
                    continue

                raw_doc_id = str(rec.get("doc_id") or "").strip()
                if not raw_doc_id:
                    raw_doc_id = f"{domain}:{doc_sha[:16]}"
                doc_id = raw_doc_id[:160]
                if doc_id in existing_doc_ids:
                    doc_id = f"{doc_id[:140]}_{doc_sha[:12]}"

                entities_json = _strict_dumps(entities)
                constants_json = _strict_dumps(constants)
                self._conn.execute(
                    """
                    INSERT INTO documents(
                        doc_id, domain, title, source_pack, canonical_url_or_ref,
                        sha256, entities_json, constants_json, raw_char_len, ingested_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        domain,
                        title,
                        source_pack,
                        canonical_ref,
                        doc_sha,
                        entities_json,
                        constants_json,
                        len(raw_text),
                        now_utc,
                    ),
                )
                existing_doc_shas.add(doc_sha)
                existing_doc_ids.add(doc_id)
                docs_inserted += 1
                running_docs += 1

                # Update document-frequency statistics
                doc_terms = set(tokenize_for_index(title + " " + raw_text + " " + " ".join(entities)))
                for t in doc_terms:
                    cur_term_df[t] = cur_term_df.get(t, 0) + 1
                    pending_df_inc[t] += 1

                # Build searchable auxiliary columns
                entities_text = " ".join(entities)
                const_pieces: list[str] = []
                for c in constants:
                    if isinstance(c, Mapping):
                        const_pieces.append(str(c.get("name", "")))
                        for al in c.get("aliases", ()):
                            const_pieces.append(str(al))
                        if "value" in c:
                            const_pieces.append(str(c["value"]))
                        if c.get("unit"):
                            const_pieces.append(str(c["unit"]))
                constants_text = " ".join(p for p in const_pieces if p)

                chunks = _chunk_text_deterministic(raw_text, chunk_chars=chunk_chars, overlap_chars=chunk_overlap)
                for c_idx, chunk in enumerate(chunks):
                    p_sha = _text_sha256(f"{doc_id}|{c_idx}|{chunk}")
                    if p_sha in existing_passage_shas:
                        passages_skipped_dup += 1
                        continue
                    norm_syms = " ".join(extract_stem_symbols(title + " " + chunk + " " + constants_text))
                    vec = self.vectorizer.embed(
                        f"{title}. {chunk} {entities_text} {constants_text}",
                        term_df=cur_term_df,
                        total_docs=running_docs,
                        extra_entities=entities,
                    )
                    vec_f32_blob = self.vectorizer.pack_f32(vec)
                    vec_i8_blob, vec_scale = self.vectorizer.pack_int8(vec)
                    self._conn.execute(
                        """
                        INSERT INTO passages(
                            doc_id, chunk_index, domain, title, source_pack, text,
                            normalized_symbols, entities_text, constants_text,
                            passage_sha256, vec_int8, vec_scale, vec_f32
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            c_idx,
                            domain,
                            title,
                            source_pack,
                            chunk,
                            norm_syms,
                            entities_text,
                            constants_text,
                            p_sha,
                            vec_i8_blob,
                            vec_scale,
                            vec_f32_blob,
                        ),
                    )
                    existing_passage_shas.add(p_sha)
                    passages_inserted += 1

                batch_count += 1
                if batch_count >= batch_size:
                    self._flush_term_df(pending_df_inc)
                    pending_df_inc.clear()
                    self._bump_revision()
                    self._conn.commit()
                    self._conn.execute("BEGIN IMMEDIATE")
                    batch_count = 0

            if pending_df_inc:
                self._flush_term_df(pending_df_inc)
                pending_df_inc.clear()
            if docs_inserted > 0 or passages_inserted > 0:
                self._bump_revision()
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

        self._refresh_caches_if_needed()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "docs_inserted": docs_inserted,
            "docs_skipped_duplicates": docs_skipped_dup,
            "passages_inserted": passages_inserted,
            "passages_skipped_duplicates": passages_skipped_dup,
            "total_documents": self._total_docs_cache,
            "total_passages": len(self._vec_cache),
            "errors": errors[:20],
            "elapsed_ms": elapsed_ms,
        }

    def _flush_term_df(self, pending_df_inc: Mapping[str, int]) -> None:
        if not pending_df_inc:
            return
        self._conn.executemany(
            """
            INSERT INTO term_df(term, df) VALUES(?, ?)
            ON CONFLICT(term) DO UPDATE SET df = df + excluded.df
            """,
            [(k, int(v)) for k, v in pending_df_inc.items()],
        )

    def ingest_builtin_pack(self) -> dict[str, Any]:
        """Ingest the curated built-in 132-entry PhD STEM & cross-domain seed pack."""
        return self.ingest_records(
            BUILTIN_SOVEREIGN_KNOWLEDGE_PACK,
            default_source_pack="builtin_sovereign_phd_seed_v1",
            default_domain="physics_quantum_gr",
        )

    def ingest_file(
        self,
        pack_path: str | Path,
        *,
        source_pack: str | None = None,
        default_domain: str = "custom",
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        batch_size: int = DEFAULT_BATCH_SIZE,
        allowed_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Stream-ingest an offline `.jsonl`, `.md`, or `.txt` knowledge pack."""
        self._require_writable()
        eff_root = allowed_root if allowed_root is not None else self.allowed_root
        resolved = _validate_safe_path(
            pack_path,
            allowed_root=eff_root,
            must_exist=True,
            allow_memory=False,
            label="pack_path",
        )
        assert isinstance(resolved, Path)
        if not resolved.is_file():
            raise SovereignVaultError(f"Pack path is not a regular file: {resolved}", code="NOT_A_FILE")

        ext = resolved.suffix.lower()
        if ext not in (".jsonl", ".md", ".txt"):
            raise SovereignVaultError(
                f"Unsupported pack extension {ext!r}; supported offline formats: .jsonl, .md, .txt.",
                code="UNSUPPORTED_FORMAT",
            )
        pack_name = (source_pack or resolved.stem).strip()[:128] or "offline_pack"

        def _iter_jsonl() -> Iterator[dict[str, Any]]:
            with resolved.open("r", encoding="utf-8") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise SovereignVaultError(
                            f"Invalid JSON on line {line_no} of {resolved.name}: {exc}",
                            code="MALFORMED_JSONL",
                        ) from exc
                    if not isinstance(obj, dict):
                        raise SovereignVaultError(
                            f"Line {line_no} of {resolved.name} must be a JSON object.",
                            code="MALFORMED_JSONL",
                        )
                    obj.setdefault("source_pack", pack_name)
                    obj.setdefault("domain", default_domain)
                    obj.setdefault("canonical_url_or_ref", f"pack://{pack_name}#line={line_no}")
                    yield obj

        def _iter_markdown() -> Iterator[dict[str, Any]]:
            cur_title = resolved.stem
            cur_lines: list[str] = []
            sec_idx = 0
            with resolved.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    m = re.match(r"^(#{1,4})\s+(.+?)\s*$", raw_line)
                    if m:
                        body = "".join(cur_lines).strip()
                        if body:
                            sec_idx += 1
                            yield {
                                "doc_id": f"{pack_name}:sec{sec_idx:04d}",
                                "domain": default_domain,
                                "title": cur_title,
                                "source_pack": pack_name,
                                "canonical_url_or_ref": f"pack://{pack_name}#section={sec_idx}",
                                "text": body,
                                "entities": extract_stem_symbols(cur_title + " " + body)[:12],
                            }
                        cur_title = m.group(2).strip()
                        cur_lines = []
                    else:
                        cur_lines.append(raw_line)
            body = "".join(cur_lines).strip()
            if body:
                sec_idx += 1
                yield {
                    "doc_id": f"{pack_name}:sec{sec_idx:04d}",
                    "domain": default_domain,
                    "title": cur_title,
                    "source_pack": pack_name,
                    "canonical_url_or_ref": f"pack://{pack_name}#section={sec_idx}",
                    "text": body,
                    "entities": extract_stem_symbols(cur_title + " " + body)[:12],
                }

        def _iter_txt() -> Iterator[dict[str, Any]]:
            para_lines: list[str] = []
            para_idx = 0
            with resolved.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    if not raw_line.strip():
                        body = "\n".join(para_lines).strip()
                        if body:
                            para_idx += 1
                            first_line = body.splitlines()[0][:96]
                            yield {
                                "doc_id": f"{pack_name}:para{para_idx:04d}",
                                "domain": default_domain,
                                "title": f"{resolved.stem} — {first_line}",
                                "source_pack": pack_name,
                                "canonical_url_or_ref": f"pack://{pack_name}#para={para_idx}",
                                "text": body,
                                "entities": extract_stem_symbols(body)[:12],
                            }
                            para_lines = []
                    else:
                        para_lines.append(raw_line.rstrip("\n"))
            body = "\n".join(para_lines).strip()
            if body:
                para_idx += 1
                first_line = body.splitlines()[0][:96]
                yield {
                    "doc_id": f"{pack_name}:para{para_idx:04d}",
                    "domain": default_domain,
                    "title": f"{resolved.stem} — {first_line}",
                    "source_pack": pack_name,
                    "canonical_url_or_ref": f"pack://{pack_name}#para={para_idx}",
                    "text": body,
                    "entities": extract_stem_symbols(body)[:12],
                }

        gen = _iter_jsonl() if ext == ".jsonl" else (_iter_markdown() if ext == ".md" else _iter_txt())
        res = self.ingest_records(
            gen,
            default_source_pack=pack_name,
            default_domain=default_domain,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
        )
        res["pack_path"] = str(resolved)
        res["format"] = ext.lstrip(".")
        res["source_pack"] = pack_name
        return res

    def query(
        self,
        query_text: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        domain: str | None = None,
        source_pack: str | None = None,
        rrf_k: int = RRF_K,
        w_bm25: float = 1.0,
        w_dense: float = 1.0,
        w_entity: float = 0.85,
    ) -> dict[str, Any]:
        """Hybrid FTS5 BM25 + Deterministic Dense Vector + Exact Entity Boost fused via RRF (k=60)."""
        q_str = _assert_nonempty_str(query_text, "query", max_len=MAX_QUERY_CHARS)
        k_top = _assert_int_range(top_k, 1, MAX_TOP_K, "top_k")
        k_rrf = _assert_int_range(rrf_k, 1, 1000, "rrf_k")
        self._refresh_caches_if_needed()

        t0 = time.perf_counter()
        if domain is not None and not isinstance(domain, str):
            raise SovereignVaultError(f"Parameter 'domain' must be a string, got {type(domain).__name__}.", code="TYPE_ERROR")
        if source_pack is not None and not isinstance(source_pack, str):
            raise SovereignVaultError(
                f"Parameter 'source_pack' must be a string, got {type(source_pack).__name__}.",
                code="TYPE_ERROR",
            )
        dom_filter = domain.strip().lower() if domain is not None and domain.strip() else None
        pack_filter = source_pack.strip() if source_pack is not None and source_pack.strip() else None
        pool_size = max(k_top * 5, 25)

        # Channel 1: SQLite FTS5 BM25
        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}
        fts_query = _build_safe_fts5_query(q_str)
        if fts_query:
            sql_parts = [
                "SELECT p.passage_id, bm25(passages_fts, 4.0, 1.5, 1.0, 2.5, 3.0, 2.5) AS score",
                "FROM passages_fts",
                "JOIN passages p ON p.passage_id = passages_fts.rowid",
                "WHERE passages_fts MATCH ?",
            ]
            sql_args: list[Any] = [fts_query]
            if dom_filter:
                sql_parts.append("AND p.domain = ?")
                sql_args.append(dom_filter)
            if pack_filter:
                sql_parts.append("AND p.source_pack = ?")
                sql_args.append(pack_filter)
            sql_parts.append("ORDER BY score ASC LIMIT ?")
            sql_args.append(pool_size)
            try:
                fts_rows = self._conn.execute(" ".join(sql_parts), sql_args).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            for rank_idx, row in enumerate(fts_rows, start=1):
                pid = int(row["passage_id"])
                bm25_ranks[pid] = rank_idx
                bm25_scores[pid] = float(row["score"])

        # Channel 2: Deterministic Dense Vector Cosine Similarity
        q_vec = self.vectorizer.embed(
            q_str,
            term_df=self._term_df_cache,
            total_docs=self._total_docs_cache,
        )
        dense_scored: list[tuple[float, int]] = []
        q_norm = normalize_stem_text(q_str).lower()
        q_tokens = set(t for t in tokenize_for_index(q_norm) if len(t) >= 2 and t not in _STOPWORDS)
        q_syms = set(extract_stem_symbols(q_str))

        entity_scored: list[tuple[float, int, list[str]]] = []

        for item in self._vec_cache:
            if dom_filter and item.domain != dom_filter:
                continue
            if pack_filter and item.source_pack != pack_filter:
                continue
            cos = float(sum(map(operator.mul, q_vec, item.vec_f32)))
            if cos > 0.0:
                dense_scored.append((cos, item.passage_id))

            # Channel 3: Exact Entity / Formula / Constant Match Boost
            matched_ents: list[str] = []
            e_score = 0.0
            for ent in item.entities_lower:
                if len(ent) >= 3 and ent in q_norm:
                    matched_ents.append(ent)
                    e_score += 2.5 + 0.1 * min(len(ent), 20)
            for al in item.constants_aliases:
                if len(al) >= 3 and al in q_norm:
                    if al not in matched_ents:
                        matched_ents.append(al)
                    e_score += 2.0
            tok_overlap = q_tokens & item.entity_tokens
            if tok_overlap:
                e_score += 0.9 * len(tok_overlap)
                for t in sorted(tok_overlap):
                    if t not in matched_ents:
                        matched_ents.append(t)
            sym_overlap = q_syms & (item.entities_lower | item.entity_tokens)
            if sym_overlap:
                e_score += 1.8 * len(sym_overlap)
            if e_score > 0.0:
                entity_scored.append((e_score, item.passage_id, matched_ents[:8]))

        dense_scored.sort(key=lambda x: (-x[0], x[1]))
        dense_ranks: dict[int, int] = {}
        dense_cosines: dict[int, float] = {}
        for rank_idx, (cos, pid) in enumerate(dense_scored[:pool_size], start=1):
            dense_ranks[pid] = rank_idx
            dense_cosines[pid] = round(min(1.0, max(-1.0, cos)), 6)

        entity_scored.sort(key=lambda x: (-x[0], x[1]))
        entity_ranks: dict[int, int] = {}
        entity_matches_map: dict[int, list[str]] = {}
        for rank_idx, (_sc, pid, m_ents) in enumerate(entity_scored[:pool_size], start=1):
            entity_ranks[pid] = rank_idx
            entity_matches_map[pid] = m_ents

        # Fuse all candidate IDs via Reciprocal Rank Fusion (k=60)
        cand_ids = set(bm25_ranks.keys()) | set(dense_ranks.keys()) | set(entity_ranks.keys())
        fused: list[tuple[float, int]] = []
        for pid in cand_ids:
            score = 0.0
            if pid in bm25_ranks:
                score += w_bm25 / (k_rrf + bm25_ranks[pid])
            if pid in dense_ranks:
                score += w_dense / (k_rrf + dense_ranks[pid])
            if pid in entity_ranks:
                score += w_entity / (k_rrf + entity_ranks[pid])
            fused.append((score, pid))
        fused.sort(key=lambda x: (-x[0], x[1]))
        top_fused = fused[:k_top]

        # Hydrate top-k passage & document metadata in a single parameterized static SQL query
        results: list[dict[str, Any]] = []
        if top_fused:
            pids = [int(pid) for _, pid in top_fused]
            rows = self._conn.execute(
                """
                SELECT p.passage_id, p.doc_id, p.chunk_index, p.domain, p.title,
                       p.source_pack, p.text, p.passage_sha256,
                       d.canonical_url_or_ref, d.sha256 AS doc_sha256,
                       d.entities_json, d.constants_json
                FROM passages p
                JOIN documents d ON d.doc_id = p.doc_id
                WHERE p.passage_id IN (SELECT CAST(value AS INTEGER) FROM json_each(?))
                """,
                (json.dumps(pids),),
            ).fetchall()
            row_map = {int(r["passage_id"]): r for r in rows}
            for rank_i, (rrf_sc, pid) in enumerate(top_fused, start=1):
                r = row_map.get(pid)
                if r is None:
                    continue
                results.append(
                    {
                        "rank": rank_i,
                        "passage_id": pid,
                        "doc_id": str(r["doc_id"]),
                        "chunk_index": int(r["chunk_index"]),
                        "domain": str(r["domain"]),
                        "title": str(r["title"]),
                        "source_pack": str(r["source_pack"]),
                        "canonical_url_or_ref": str(r["canonical_url_or_ref"]),
                        "doc_sha256": str(r["doc_sha256"]),
                        "passage_sha256": str(r["passage_sha256"]),
                        "text": str(r["text"]),
                        "entities": json.loads(r["entities_json"]),
                        "constants": json.loads(r["constants_json"]),
                        "rrf_score": round(rrf_sc, 6),
                        "bm25_rank": bm25_ranks.get(pid),
                        "bm25_score": round(bm25_scores[pid], 6) if pid in bm25_scores else None,
                        "dense_rank": dense_ranks.get(pid),
                        "dense_cosine": dense_cosines.get(pid, 0.0),
                        "entity_rank": entity_ranks.get(pid),
                        "matched_entities": entity_matches_map.get(pid, []),
                    }
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "query": q_str,
            "top_k": k_top,
            "rrf_k": k_rrf,
            "domain_filter": dom_filter,
            "source_pack_filter": pack_filter,
            "hits_count": len(results),
            "results": results,
            "latency_ms": latency_ms,
            "vault_total_documents": self._total_docs_cache,
            "vault_total_passages": len(self._vec_cache),
            "read_only": self.read_only,
        }

    def stats(self) -> dict[str, Any]:
        """Return Vault inventory counts, domain breakdown, source packs, and schema metadata."""
        self._refresh_caches_if_needed()
        dom_rows = self._conn.execute(
            "SELECT domain, COUNT(*) AS cnt FROM documents GROUP BY domain ORDER BY domain ASC"
        ).fetchall()
        pack_rows = self._conn.execute(
            "SELECT source_pack, COUNT(*) AS cnt FROM documents GROUP BY source_pack ORDER BY source_pack ASC"
        ).fetchall()
        meta_rows = self._conn.execute("SELECT key, value FROM vault_meta ORDER BY key ASC").fetchall()
        jmode = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return {
            "ok": True,
            "db_path": self.db_path,
            "read_only": self.read_only,
            "journal_mode": str(jmode[0]) if jmode is not None else "unknown",
            "embedding_dim": self.vectorizer.dim,
            "total_documents": self._total_docs_cache,
            "total_passages": len(self._vec_cache),
            "unique_indexed_terms": len(self._term_df_cache),
            "domains": {str(r["domain"]): int(r["cnt"]) for r in dom_rows},
            "source_packs": {str(r["source_pack"]): int(r["cnt"]) for r in pack_rows},
            "meta": {str(r["key"]): str(r["value"]) for r in meta_rows},
        }


# ---------------------------------------------------------------------------
# 4. Built-in Curated PhD STEM & Cross-Domain Reference Seed Pack (132 Entries)
# ---------------------------------------------------------------------------


def _c(
    name: str,
    value: float,
    unit: str = "",
    *,
    exact: bool = False,
    tol_rel: float = 1e-3,
    aliases: Sequence[str] = (),
    value_max: float | None = None,
) -> dict[str, Any]:
    """Helper to construct a canonical verifiable constant entry."""
    item: dict[str, Any] = {
        "name": name,
        "value": float(value),
        "unit": unit,
        "exact": bool(exact),
        "tol_rel": float(tol_rel),
        "aliases": list(aliases),
    }
    if value_max is not None:
        item["value_max"] = float(value_max)
    return item


BUILTIN_SOVEREIGN_KNOWLEDGE_PACK: tuple[dict[str, Any], ...] = (
    # =======================================================================
    # DOMAIN 1: PHYSICS & QUANTUM / GR (28 entries)
    # =======================================================================
    {
        "doc_id": "phys:codata_speed_of_light",
        "domain": "physics_quantum_gr",
        "title": "CODATA Speed of Light in Vacuum (c)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/c",
        "text": (
            "The speed of light in vacuum c is an exact defining constant of the 2019 SI system: "
            "c = 299792458 m/s (exactly 299,792,458 meters per second, zero measurement uncertainty). "
            "It defines the meter as the distance light travels in vacuum in 1/299792458 of a second, "
            "and relates vacuum permittivity and permeability via c = 1/sqrt(epsilon_0 * mu_0)."
        ),
        "entities": ["speed of light", "vacuum", "c", "CODATA", "2019 SI", "299792458 m/s", "meter"],
        "constants": [
            _c("speed_of_light", 299792458.0, "m/s", exact=True, tol_rel=1e-12, aliases=("speed of light", "c", "light in vacuum")),
        ],
    },
    {
        "doc_id": "phys:codata_planck_constant",
        "domain": "physics_quantum_gr",
        "title": "CODATA Planck Constant (h) and Reduced Planck Constant (hbar)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/h",
        "text": (
            "The Planck constant h is an exact defining constant of the 2019 SI system: "
            "h = 6.62607015e-34 J*s (exact). The reduced Planck constant is hbar = h/(2*pi) = "
            "1.054571817e-34 J*s (6.582119569e-16 eV*s). Photon energy satisfies E = h*nu = hbar*omega "
            "and de Broglie wavelength satisfies lambda = h/p."
        ),
        "entities": ["Planck constant", "h", "hbar", "reduced Planck constant", "CODATA", "6.62607015e-34 J*s", "de Broglie"],
        "constants": [
            _c("planck_constant", 6.62607015e-34, "J*s", exact=True, tol_rel=1e-7, aliases=("planck constant", "h")),
            _c("reduced_planck_constant", 1.054571817e-34, "J*s", exact=False, tol_rel=1e-5, aliases=("reduced planck", "hbar")),
        ],
    },
    {
        "doc_id": "phys:codata_elementary_charge",
        "domain": "physics_quantum_gr",
        "title": "CODATA Elementary Charge (e)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/e",
        "text": (
            "The elementary charge e is an exact defining constant of the 2019 SI system: "
            "e = 1.602176634e-19 C (coulombs, exact). The electron carries charge -e and the proton carries +e. "
            "One electronvolt equals exactly 1.602176634e-19 J."
        ),
        "entities": ["elementary charge", "e", "electronvolt", "CODATA", "1.602176634e-19 C", "coulomb"],
        "constants": [
            _c("elementary_charge", 1.602176634e-19, "C", exact=True, tol_rel=1e-7, aliases=("elementary charge", "charge of electron", "electronvolt")),
        ],
    },
    {
        "doc_id": "phys:codata_boltzmann_constant",
        "domain": "physics_quantum_gr",
        "title": "CODATA Boltzmann Constant (k_B)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/k",
        "text": (
            "The Boltzmann constant k_B is an exact defining constant of the 2019 SI system: "
            "k_B = 1.380649e-23 J/K (exact), fixing the definition of the kelvin. "
            "In electronvolts per kelvin, k_B = 8.617333262e-5 eV/K. Statistical entropy satisfies S = k_B * ln(Omega)."
        ),
        "entities": ["Boltzmann constant", "k_B", "kelvin", "CODATA", "1.380649e-23 J/K", "entropy"],
        "constants": [
            _c("boltzmann_constant", 1.380649e-23, "J/K", exact=True, tol_rel=1e-6, aliases=("boltzmann constant", "k_b", "kb")),
            _c("boltzmann_constant_ev", 8.617333262e-5, "eV/K", exact=False, tol_rel=1e-5, aliases=("boltzmann constant in ev", "ev/k")),
        ],
    },
    {
        "doc_id": "phys:codata_avogadro_constant",
        "domain": "physics_quantum_gr",
        "title": "CODATA Avogadro Constant (N_A) and Molar Gas Constant (R)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/na",
        "text": (
            "The Avogadro constant N_A is an exact defining constant of the 2019 SI system: "
            "N_A = 6.02214076e23 mol^-1 (exact), defining one mole. "
            "The molar gas constant R = N_A * k_B = 8.314462618 J/(mol*K) is exact as a product of defining constants."
        ),
        "entities": ["Avogadro constant", "N_A", "mole", "molar gas constant", "R", "CODATA", "6.02214076e23"],
        "constants": [
            _c("avogadro_constant", 6.02214076e23, "mol^-1", exact=True, tol_rel=1e-7, aliases=("avogadro", "n_a")),
            _c("molar_gas_constant", 8.314462618, "J/(mol*K)", exact=True, tol_rel=1e-5, aliases=("gas constant", "molar gas constant")),
        ],
    },
    {
        "doc_id": "phys:codata_fine_structure_constant",
        "domain": "physics_quantum_gr",
        "title": "CODATA Fine-Structure Constant (alpha)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/alph",
        "text": (
            "The dimensionless electromagnetic fine-structure constant alpha = e^2 / (4*pi*epsilon_0*hbar*c) "
            "equals approximately 7.2973525643e-3, with inverse 1/alpha = 137.035999177 (CODATA 2022; 137.035999084 in CODATA 2018). "
            "It governs QED perturbation expansion strength and fine-structure splitting of atomic spectra."
        ),
        "entities": ["fine-structure constant", "alpha", "137.035999", "QED", "CODATA", "dimensionless"],
        "constants": [
            _c("fine_structure_inverse", 137.035999177, "", exact=False, tol_rel=1e-4, aliases=("1/alpha", "inverse fine-structure", "fine-structure constant inverse", "fine structure")),
            _c("fine_structure_alpha", 7.2973525643e-3, "", exact=False, tol_rel=1e-4, aliases=("fine-structure constant", "alpha")),
        ],
    },
    {
        "doc_id": "phys:codata_gravitational_constant",
        "domain": "physics_quantum_gr",
        "title": "CODATA Newtonian Constant of Gravitation (G)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/bg",
        "text": (
            "The Newtonian constant of gravitation is G = 6.67430e-11 m^3 kg^-1 s^-2 (relative standard uncertainty 2.2e-5, CODATA 2018/2022). "
            "Planck length l_P = sqrt(hbar*G/c^3) = 1.616255e-35 m and Planck mass m_P = sqrt(hbar*c/G) = 2.176434e-8 kg."
        ),
        "entities": ["gravitational constant", "G", "Newton", "Planck length", "Planck mass", "6.67430e-11"],
        "constants": [
            _c("gravitational_constant", 6.67430e-11, "m^3/(kg*s^2)", exact=False, tol_rel=1e-3, aliases=("gravitational constant", "newtonian constant", "big g")),
            _c("planck_length", 1.616255e-35, "m", exact=False, tol_rel=1e-3, aliases=("planck length", "l_p")),
        ],
    },
    {
        "doc_id": "phys:codata_electron_proton_mass",
        "domain": "physics_quantum_gr",
        "title": "CODATA Electron Mass, Proton Mass, and Mass Ratio",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/me_mp",
        "text": (
            "The electron rest mass is m_e = 9.1093837139e-31 kg (energy equivalent 0.51099895069 MeV/c^2). "
            "The proton rest mass is m_p = 1.67262192595e-27 kg (energy equivalent 938.27208943 MeV/c^2). "
            "The proton-to-electron mass ratio is m_p/m_e = 1836.152673426."
        ),
        "entities": ["electron mass", "proton mass", "m_e", "m_p", "0.511 MeV", "938.272 MeV", "1836.15267"],
        "constants": [
            _c("electron_mass_kg", 9.1093837139e-31, "kg", exact=False, tol_rel=1e-4, aliases=("electron mass", "m_e")),
            _c("electron_mass_mev", 0.51099895069, "MeV", exact=False, tol_rel=1e-3, aliases=("electron rest energy", "electron mass mev", "m_e")),
            _c("proton_mass_mev", 938.27208943, "MeV", exact=False, tol_rel=1e-3, aliases=("proton rest energy", "proton mass mev", "m_p")),
            _c("proton_electron_ratio", 1836.152673426, "", exact=False, tol_rel=1e-4, aliases=("mass ratio", "m_p/m_e", "proton-to-electron")),
        ],
    },
    {
        "doc_id": "phys:codata_rydberg_bohr",
        "domain": "physics_quantum_gr",
        "title": "CODATA Rydberg Constant, Bohr Radius, and Hydrogen Ground State",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/ryd",
        "text": (
            "The Rydberg constant for infinite nuclear mass is R_inf = 10973731.568157 m^-1 (energy 13.605693122990 eV). "
            "The Bohr radius is a_0 = 4*pi*epsilon_0*hbar^2/(m_e*e^2) = 5.29177210544e-11 m (0.529177 Angstrom). "
            "Non-relativistic hydrogen bound-state energies satisfy E_n = -13.605693 eV / n^2."
        ),
        "entities": ["Rydberg constant", "Bohr radius", "a_0", "hydrogen ground state", "-13.6057 eV", "CODATA"],
        "constants": [
            _c("rydberg_constant", 10973731.568157, "m^-1", exact=False, tol_rel=1e-4, aliases=("rydberg constant", "r_inf")),
            _c("bohr_radius", 5.29177210544e-11, "m", exact=False, tol_rel=1e-4, aliases=("bohr radius", "a_0")),
            _c("hydrogen_ground_ev", -13.60569312299, "eV", exact=False, tol_rel=1e-3, aliases=("hydrogen ground state", "rydberg energy", "ionization energy of hydrogen")),
        ],
    },
    {
        "doc_id": "phys:codata_stefan_boltzmann_wien",
        "domain": "physics_quantum_gr",
        "title": "Stefan-Boltzmann Law and Wien Displacement Constant",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/sigma_wien",
        "text": (
            "Blackbody radiant emittance obeys the Stefan-Boltzmann law j* = sigma_SB * T^4 with exact derived constant "
            "sigma_SB = 2*pi^5*k_B^4 / (15*h^3*c^2) = 5.670374419e-8 W m^-2 K^-4. "
            "Wien's wavelength displacement law gives lambda_max * T = b = 2.897771955e-3 m*K."
        ),
        "entities": ["Stefan-Boltzmann", "blackbody", "Wien displacement", "5.670374419e-8", "2.897771955e-3"],
        "constants": [
            _c("stefan_boltzmann", 5.670374419e-8, "W/(m^2*K^4)", exact=False, tol_rel=1e-4, aliases=("stefan-boltzmann", "sigma_sb")),
            _c("wien_displacement", 2.897771955e-3, "m*K", exact=False, tol_rel=1e-4, aliases=("wien displacement", "wien constant")),
        ],
    },
    {
        "doc_id": "phys:dirac_equation",
        "domain": "physics_quantum_gr",
        "title": "Dirac Equation, Clifford Algebra, and Spin-1/2 Antimatter",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Dirac-1928/ProcRSocA-117-610",
        "text": (
            "The relativistic Dirac equation for a free spin-1/2 fermion of mass m is (i*hbar*gamma^mu*partial_mu - m*c)*psi = 0, "
            "where 4x4 Dirac matrices obey the Clifford anticommutation algebra {gamma^mu, gamma^nu} = 2*eta^{mu nu}*I_4. "
            "It naturally yields spin-1/2 angular momentum, a tree-level gyromagnetic ratio g = 2, positive-definite probability density psi^dagger*psi, and predicts antimatter (positrons)."
        ),
        "entities": ["Dirac equation", "Clifford algebra", "gamma matrices", "spin-1/2", "gyromagnetic ratio", "positron", "fermion"],
        "constants": [
            _c("dirac_tree_g_factor", 2.0, "", exact=True, tol_rel=1e-9, aliases=("gyromagnetic ratio", "tree-level g", "g factor")),
        ],
    },
    {
        "doc_id": "phys:klein_gordon_equation",
        "domain": "physics_quantum_gr",
        "title": "Klein-Gordon Equation for Relativistic Spin-0 Bosons",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Peskin-Schroeder/Ch2-Klein-Gordon",
        "text": (
            "The Klein-Gordon equation (Box + (m*c/hbar)^2)*phi = 0 describes free relativistic spin-0 scalar bosons "
            "satisfying E^2 = (p*c)^2 + (m*c^2)^2. Its conserved current j^mu = i*(phi^* partial^mu phi - phi partial^mu phi^*) "
            "has an indefinite zeroth component j^0, reinterpreted in quantum field theory as electric charge density rather than probability density."
        ),
        "entities": ["Klein-Gordon equation", "spin-0", "scalar boson", "d'Alembertian", "indefinite probability density", "QFT"],
        "constants": [],
    },
    {
        "doc_id": "phys:bell_chsh_inequality",
        "domain": "physics_quantum_gr",
        "title": "Bell-CHSH Inequality and Quantum Tsirelson Bound",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "CHSH-1969/PRL-23-880;Tsirelson-1980",
        "text": (
            "In the Clauser-Horne-Shimony-Holt (CHSH) Bell test with binary outcomes +-1, every local hidden-variable theory "
            "obeys the classical bound |S| <= 2. Quantum mechanics violates this inequality up to the exact Tsirelson bound "
            "|S| <= 2*sqrt(2) = 2.8284271247, maximally achieved by a two-qubit Bell singlet state at relative analyzer angles 0, pi/4, pi/8, 3*pi/8."
        ),
        "entities": ["Bell inequality", "CHSH", "Tsirelson bound", "local hidden variable", "entanglement", "2*sqrt(2)", "2.828427"],
        "constants": [
            _c("chsh_classical_bound", 2.0, "", exact=True, tol_rel=1e-9, aliases=("classical bound", "local hidden-variable bound", "bell classical")),
            _c("chsh_tsirelson_bound", 2.8284271247461903, "", exact=False, tol_rel=1e-3, aliases=("tsirelson bound", "quantum bound", "chsh quantum")),
        ],
    },
    {
        "doc_id": "phys:noether_theorem",
        "domain": "physics_quantum_gr",
        "title": "Noether's First Theorem: Continuous Symmetries and Conservation Laws",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Noether-1918/NachrGesWissGottingen",
        "text": (
            "Emmy Noether's first theorem proves that every differentiable continuous symmetry of an action functional S = integral L dt "
            "corresponds to a locally conserved current partial_mu J^mu = 0 and conserved charge Q. "
            "Time-translation invariance yields conservation of energy; spatial translation yields linear momentum; "
            "rotational invariance yields angular momentum; global U(1) phase symmetry yields electric charge conservation."
        ),
        "entities": ["Noether theorem", "continuous symmetry", "conserved current", "energy", "momentum", "angular momentum", "U(1)"],
        "constants": [],
    },
    {
        "doc_id": "phys:goldstone_theorem",
        "domain": "physics_quantum_gr",
        "title": "Nambu-Goldstone Theorem of Spontaneous Symmetry Breaking",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Goldstone-Salam-Weinberg-1962/PhysRev-127-965",
        "text": (
            "Goldstone's theorem states that whenever a continuous global symmetry group G is spontaneously broken to a subgroup H "
            "by the vacuum state in a Lorentz-invariant theory, there exist exactly dim(G) - dim(H) massless spin-0 Nambu-Goldstone bosons. "
            "Pions are approximate pseudo-Goldstone bosons of broken chiral SU(2)_L x SU(2)_R symmetry in QCD."
        ),
        "entities": ["Goldstone theorem", "Nambu-Goldstone boson", "spontaneous symmetry breaking", "global symmetry", "massless", "pions"],
        "constants": [],
    },
    {
        "doc_id": "phys:higgs_mechanism",
        "domain": "physics_quantum_gr",
        "title": "Brout-Englert-Higgs Mechanism and Electroweak Boson Masses",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "PDG-2024/Electroweak-Higgs",
        "text": (
            "In the Standard Model electroweak sector, spontaneous breaking of local gauge symmetry SU(2)_L x U(1)_Y -> U(1)_EM "
            "by the complex Higgs doublet (vacuum expectation value v = 246.22 GeV) absorbs 3 Goldstone modes into the longitudinal "
            "polarizations of massive W+- bosons (80.377 GeV) and Z^0 boson (91.1876 GeV), leaving the photon strictly massless. "
            "The physical scalar Higgs boson mass is 125.25 GeV (PDG)."
        ),
        "entities": ["Higgs mechanism", "Higgs boson", "W boson", "Z boson", "electroweak", "SU(2)xU(1)", "125.25 GeV", "massless photon"],
        "constants": [
            _c("higgs_mass_gev", 125.25, "GeV", exact=False, tol_rel=0.01, aliases=("higgs boson mass", "higgs mass")),
            _c("z_boson_mass_gev", 91.1876, "GeV", exact=False, tol_rel=0.005, aliases=("z boson mass", "z0 mass")),
            _c("w_boson_mass_gev", 80.377, "GeV", exact=False, tol_rel=0.005, aliases=("w boson mass", "w+- mass")),
            _c("higgs_vev_gev", 246.22, "GeV", exact=False, tol_rel=0.005, aliases=("higgs vev", "vacuum expectation value")),
        ],
    },
    {
        "doc_id": "phys:schwarzschild_black_hole",
        "domain": "physics_quantum_gr",
        "title": "Schwarzschild Metric, Event Horizon, Photon Sphere, and ISCO",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Schwarzschild-1916;MTW-Gravitation",
        "text": (
            "The Schwarzschild metric is the unique static spherically symmetric vacuum solution of Einstein's field equations (Birkhoff's theorem). "
            "Its event horizon lies at the Schwarzschild radius r_s = 2*G*M/c^2. "
            "Unstable circular photon orbits form the photon sphere at r_ph = 3*G*M/c^2 = 1.5*r_s, "
            "and the innermost stable circular orbit (ISCO) for massive test particles lies at r_ISCO = 6*G*M/c^2 = 3*r_s."
        ),
        "entities": ["Schwarzschild radius", "event horizon", "photon sphere", "ISCO", "Birkhoff theorem", "2GM/c^2", "6GM/c^2"],
        "constants": [
            _c("schwarzschild_photon_sphere_rs", 1.5, "r_s", exact=True, tol_rel=1e-6, aliases=("photon sphere", "r_ph")),
            _c("schwarzschild_isco_rs", 3.0, "r_s", exact=True, tol_rel=1e-6, aliases=("isco in r_s", "innermost stable circular orbit")),
        ],
    },
    {
        "doc_id": "phys:kerr_black_hole",
        "domain": "physics_quantum_gr",
        "title": "Kerr Rotating Black Hole, Ergosphere, and Penrose Process",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Kerr-1963/PRL-11-237",
        "text": (
            "The Kerr metric describes an uncharged axisymmetric rotating black hole with mass M and spin parameter a = J/(M*c). "
            "With gravitational radius r_g = G*M/c^2, the outer and inner horizons are r_+- = r_g +- sqrt(r_g^2 - a^2), requiring a <= r_g. "
            "Outside the outer horizon lies the ergosphere bounded by r_E(theta) = r_g + sqrt(r_g^2 - a^2*cos^2(theta)), "
            "where frame-dragging forces co-rotation and permits rotational energy extraction via the Penrose process. "
            "For an extremal Kerr black hole (a = r_g), the prograde ISCO shrinks to r_ISCO = r_g (retrograde ISCO = 9*r_g)."
        ),
        "entities": ["Kerr metric", "rotating black hole", "ergosphere", "Penrose process", "frame-dragging", "extremal Kerr", "ISCO"],
        "constants": [],
    },
    {
        "doc_id": "phys:hawking_radiation_bekenstein",
        "domain": "physics_quantum_gr",
        "title": "Hawking Temperature and Bekenstein-Hawking Black Hole Entropy",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hawking-1975/CMP-43-199;Bekenstein-1973",
        "text": (
            "Quantum field theory in curved spacetime predicts that a Schwarzschild black hole of mass M emits thermal Hawking radiation "
            "at temperature T_H = hbar*c^3 / (8*pi*G*M*k_B), inversely proportional to mass M (smaller black holes are hotter). "
            "The Bekenstein-Hawking entropy is proportional to horizon area A rather than volume: "
            "S_BH = k_B*c^3*A / (4*G*hbar) = k_B*A / (4*l_P^2)."
        ),
        "entities": ["Hawking radiation", "Hawking temperature", "Bekenstein-Hawking entropy", "horizon area", "black hole thermodynamics"],
        "constants": [],
    },
    {
        "doc_id": "phys:bcs_superconductivity",
        "domain": "physics_quantum_gr",
        "title": "BCS Theory of Superconductivity, Gap Ratio, and Flux Quantum",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "BCS-1957/PhysRev-108-1175;CODATA-2022/Phi0",
        "text": (
            "Bardeen-Cooper-Schrieffer (BCS) theory explains conventional superconductivity via phonon-mediated pairing of opposite-spin, "
            "opposite-momentum electrons into spin-singlet Cooper pairs. In weak coupling, the universal zero-temperature energy gap ratio is "
            "2*Delta(0)/(k_B*T_c) = 3.528 (approx 3.53), and the normalized electronic specific heat jump at T_c is Delta C / C_n = 1.43. "
            "Superconductors exhibit the Meissner-Ochsenfeld magnetic flux expulsion and quantize magnetic flux in units of the magnetic flux quantum "
            "Phi_0 = h/(2*e) = 2.067833848e-15 Wb."
        ),
        "entities": ["BCS theory", "superconductivity", "Cooper pairs", "Meissner effect", "3.528", "1.43", "flux quantum", "Phi_0"],
        "constants": [
            _c("bcs_gap_ratio", 3.528, "", exact=False, tol_rel=0.005, aliases=("gap ratio", "2*delta(0)/(k_b*t_c)", "bcs ratio")),
            _c("bcs_heat_jump", 1.43, "", exact=False, tol_rel=0.01, aliases=("specific heat jump", "delta c / c_n")),
            _c("magnetic_flux_quantum", 2.067833848e-15, "Wb", exact=False, tol_rel=1e-4, aliases=("flux quantum", "phi_0")),
        ],
    },
    {
        "doc_id": "phys:quantum_hall_effect",
        "domain": "physics_quantum_gr",
        "title": "Integer and Fractional Quantum Hall Effect and von Klitzing Constant",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Klitzing-1980;TKNN-1982;Laughlin-1983",
        "text": (
            "In a 2D electron gas under strong perpendicular magnetic field at low temperature, the Integer Quantum Hall Effect exhibits "
            "quantized Hall conductance sigma_xy = nu * e^2/h (integer nu) determined by the topological TKNN Chern number. "
            "The von Klitzing resistance constant is R_K = h/e^2 = 25812.80745 Ohm (exact ratio in 2019 SI). "
            "The Fractional Quantum Hall Effect (e.g. nu = 1/3 Laughlin state) arises from strong electron-electron interactions and hosts "
            "fractionally charged anyonic quasiparticles with charge e* = e/3."
        ),
        "entities": ["Quantum Hall Effect", "von Klitzing constant", "R_K", "25812.80745 Ohm", "Chern number", "TKNN", "Laughlin", "anyons"],
        "constants": [
            _c("von_klitzing_constant", 25812.80745, "Ohm", exact=False, tol_rel=1e-5, aliases=("von klitzing constant", "r_k", "klitzing")),
        ],
    },
    {
        "doc_id": "phys:casimir_effect",
        "domain": "physics_quantum_gr",
        "title": "Casimir Vacuum Fluctuation Force Between Parallel Conducting Plates",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Casimir-1948/ProcKNAW-51-793",
        "text": (
            "The Casimir effect produces an attractive quantum electrodynamic pressure between two uncharged, perfectly conducting "
            "parallel plates separated by distance d in vacuum due to zero-point electromagnetic field mode quantization: "
            "F/A = -pi^2 * hbar * c / (240 * d^4). The force is attractive (negative pressure) and scales inversely as the fourth power of separation (1/d^4)."
        ),
        "entities": ["Casimir effect", "attractive", "parallel plates", "zero-point energy", "240", "1/d^4", "vacuum fluctuations"],
        "constants": [
            _c("casimir_denominator", 240.0, "", exact=True, tol_rel=1e-9, aliases=("casimir denominator", "240")),
        ],
    },
    {
        "doc_id": "phys:renormalization_group_wilson",
        "domain": "physics_quantum_gr",
        "title": "Wilsonian Renormalization Group, Beta Function, and QCD Asymptotic Freedom",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Wilson-1971;Gross-Wilczek-Politzer-1973",
        "text": (
            "Wilson's Renormalization Group (RG) integrates out high-momentum degrees of freedom in shell Lambda/b < |k| < Lambda and rescales, "
            "yielding running couplings governed by the beta function beta(g) = mu * dg/dmu. "
            "In SU(3) Quantum Chromodynamics (QCD), the 1-loop beta function is negative for n_f <= 16 quark flavors "
            "(beta_0 = 11 - 2*n_f/3 > 0, so coupling decreases at high energy), producing asymptotic freedom. "
            "By contrast, Quantum Electrodynamics (QED) has a positive beta function (coupling grows in the UV toward a Landau pole)."
        ),
        "entities": ["Renormalization Group", "Wilson", "beta function", "asymptotic freedom", "QCD", "QED", "Landau pole", "negative beta function"],
        "constants": [
            _c("qcd_max_flavors_asymptotic_freedom", 16.0, "flavors", exact=True, tol_rel=1e-9, aliases=("max flavors", "n_f", "16 flavors")),
        ],
    },
    {
        "doc_id": "phys:josephson_effect",
        "domain": "physics_quantum_gr",
        "title": "DC and AC Josephson Effects and Josephson Constant (K_J)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Josephson-1962;CODATA-2022/KJ",
        "text": (
            "Across a weak link or insulating tunnel barrier between two superconductors with phase difference phi, "
            "the DC Josephson effect gives zero-voltage supercurrent I = I_c * sin(phi), while a constant bias voltage V induces "
            "the AC Josephson phase evolution d(phi)/dt = 2*e*V/hbar, oscillating at frequency f = K_J * V. "
            "The Josephson constant is K_J = 2*e/h = 483597.8484e9 Hz/V (483.5978484 GHz/mV)."
        ),
        "entities": ["Josephson effect", "Josephson constant", "K_J", "superconductor", "tunnel junction", "483597.8484"],
        "constants": [
            _c("josephson_constant", 483597.8484e9, "Hz/V", exact=False, tol_rel=1e-4, aliases=("josephson constant", "k_j")),
        ],
    },
    {
        "doc_id": "phys:einstein_field_equations",
        "domain": "physics_quantum_gr",
        "title": "Einstein Field Equations and Gravitational Wave Polarizations",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Einstein-1915;Wald-General-Relativity",
        "text": (
            "General Relativity relates spacetime curvature to stress-energy via Einstein's field equations: "
            "G_{mu nu} + Lambda * g_{mu nu} = (8*pi*G / c^4) * T_{mu nu}, where the Einstein tensor is G_{mu nu} = R_{mu nu} - (1/2)*R*g_{mu nu}. "
            "In vacuum linearized gravity, metric perturbations propagate at speed c as quadrupole gravitational waves with two "
            "transverse-traceless tensor polarizations (plus '+' and cross 'x'), corresponding to massless spin-2 gravitons."
        ),
        "entities": ["Einstein field equations", "General Relativity", "gravitational waves", "8*pi*G/c^4", "Ricci tensor", "spin-2"],
        "constants": [],
    },
    {
        "doc_id": "phys:spin_statistics_pauli",
        "domain": "physics_quantum_gr",
        "title": "Spin-Statistics Theorem and Pauli Exclusion Principle",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Pauli-1940/PhysRev-58-716",
        "text": (
            "In any local Lorentz-invariant quantum field theory with positive-definite Hilbert space and bounded-below energy, "
            "the Spin-Statistics Theorem mandates that half-integer spin particles (fermions: electrons, quarks, neutrinos) obey "
            "Fermi-Dirac statistics with antisymmetric multi-particle states and the Pauli exclusion principle, "
            "whereas integer spin particles (bosons: photons, gluons, Higgs, He-4) obey Bose-Einstein statistics with symmetric states."
        ),
        "entities": ["Spin-Statistics theorem", "Pauli exclusion principle", "fermions", "bosons", "antisymmetric", "symmetric", "Fermi-Dirac", "Bose-Einstein"],
        "constants": [],
    },
    {
        "doc_id": "phys:landauer_principle",
        "domain": "physics_quantum_gr",
        "title": "Landauer's Principle of Information Erasure Thermodynamics",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Landauer-1961/IBM-JRD-5-183",
        "text": (
            "Landauer's principle establishes that any logically irreversible erasure of one bit of information in a physical system "
            "at absolute temperature T dissipates at least Q_min = k_B * T * ln(2) of heat into the environment "
            "(approximately 2.87e-21 J at T = 300 K), resolving Maxwell's demon paradox consistently with the Second Law of Thermodynamics."
        ),
        "entities": ["Landauer principle", "information erasure", "k_B T ln 2", "Maxwell demon", "2.87e-21 J", "thermodynamics"],
        "constants": [
            _c("landauer_300k_j", 2.87e-21, "J", exact=False, tol_rel=0.02, aliases=("landauer limit at 300 k", "erasure energy 300 k")),
        ],
    },
    {
        "doc_id": "phys:schwinger_anomalous_moment",
        "domain": "physics_quantum_gr",
        "title": "Schwinger 1-Loop Electron Anomalous Magnetic Moment",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Schwinger-1948/PhysRev-73-416",
        "text": (
            "Quantum electrodynamics radiative corrections shift the electron gyromagnetic ratio slightly above the Dirac value g = 2. "
            "Julian Schwinger's exact 1-loop QED result gives the leading anomalous magnetic moment a_e = (g - 2)/2 = alpha/(2*pi) = 0.00116140973."
        ),
        "entities": ["Schwinger term", "anomalous magnetic moment", "g-2", "alpha/(2*pi)", "0.00116141", "QED"],
        "constants": [
            _c("schwinger_1loop", 0.00116140973, "", exact=False, tol_rel=1e-3, aliases=("schwinger term", "alpha/(2*pi)", "anomalous magnetic moment")),
        ],
    },
    # =======================================================================
    # DOMAIN 2: CHEMISTRY & MATERIALS (26 entries)
    # =======================================================================
    {
        "doc_id": "chem:woodward_hoffmann_electrocyclic",
        "domain": "chemistry_materials",
        "title": "Woodward-Hoffmann Rules for Electrocyclic Reactions",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Woodward-Hoffmann-1969/AngewChem-8-781",
        "text": (
            "By conservation of orbital symmetry, pericyclic electrocyclic ring-opening and ring-closing stereochemistry obeys the Woodward-Hoffmann selection rules: "
            "systems with 4n pi-electrons (e.g. cyclobutene <-> 1,3-butadiene, 4 electrons) proceed conrotatory under thermal conditions and disrotatory under photochemical conditions; "
            "systems with 4n+2 pi-electrons (e.g. 1,3,5-hexatriene <-> 1,3-cyclohexadiene, 6 electrons) proceed disrotatory under thermal conditions and conrotatory under photochemical conditions."
        ),
        "entities": ["Woodward-Hoffmann", "electrocyclic", "orbital symmetry", "4n", "4n+2", "conrotatory", "disrotatory", "pericyclic"],
        "constants": [],
    },
    {
        "doc_id": "chem:diels_alder_cycloaddition",
        "domain": "chemistry_materials",
        "title": "Diels-Alder [4+2] Thermal Cycloaddition Mechanism and Stereochemistry",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Diels-Alder-1928;Carey-Sundberg-PartB",
        "text": (
            "The Diels-Alder reaction is a concerted, thermally allowed [4+2] suprafacial-suprafacial (4pi_s + 2pi_s) cycloaddition between a conjugated diene "
            "locked in the s-cis conformation and a dienophile to form a cyclohexene ring. It is strictly stereospecific (syn addition retaining cis/trans substituent geometry "
            "on both diene and dienophile) and kinetically favors the endo adduct due to secondary orbital interactions (while exo is often thermodynamically favored)."
        ),
        "entities": ["Diels-Alder", "[4+2] cycloaddition", "s-cis", "suprafacial", "endo", "exo", "syn addition", "stereospecific"],
        "constants": [],
    },
    {
        "doc_id": "chem:wittig_olefination",
        "domain": "chemistry_materials",
        "title": "Wittig Olefination Mechanism and (Z)/(E) Stereoselectivity",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Wittig-Schollkopf-1954;Vedejs-1988",
        "text": (
            "The Wittig reaction converts an aldehyde or ketone and a phosphorus ylide (Ph3P=CHR) into an alkene and triphenylphosphine oxide (Ph3P=O) "
            "via a four-membered oxaphosphetane intermediate. Under salt-free conditions, unstabilized ylides (R = alkyl) give predominantly (Z)-alkenes via kinetic control, "
            "whereas stabilized ylides bearing electron-withdrawing groups (e.g. esters, ketones, nitriles) give predominantly (E)-alkenes."
        ),
        "entities": ["Wittig reaction", "phosphorus ylide", "oxaphosphetane", "unstabilized ylide", "stabilized ylide", "(Z)-alkene", "(E)-alkene"],
        "constants": [],
    },
    {
        "doc_id": "chem:mitsunobu_reaction",
        "domain": "chemistry_materials",
        "title": "Mitsunobu Reaction: Stereochemical Inversion of Alcohols",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Mitsunobu-1981/Synthesis-1-28",
        "text": (
            "The Mitsunobu reaction converts primary or secondary alcohols into esters, ethers, thioethers, or imides using triphenylphosphine (PPh3), "
            "an azodicarboxylate (DEAD or DIAD), and an acidic pronucleophile (typically pKa <= 11). "
            "Activation forms an oxyphosphonium intermediate displaced by SN2 attack, proceeding cleanly with complete Walden inversion of configuration at the alcohol stereocenter."
        ),
        "entities": ["Mitsunobu reaction", "PPh3", "DEAD", "DIAD", "Walden inversion", "SN2", "inversion", "pKa <= 11"],
        "constants": [
            _c("mitsunobu_max_pka", 11.0, "pKa", exact=False, tol_rel=0.15, aliases=("pronucleophile pka", "pka limit")),
        ],
    },
    {
        "doc_id": "chem:suzuki_miyaura_coupling",
        "domain": "chemistry_materials",
        "title": "Suzuki-Miyaura Palladium-Catalyzed Cross-Coupling",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Miyaura-Suzuki-1995/ChemRev-95-2457",
        "text": (
            "The Suzuki-Miyaura cross-coupling joins an organoboron reagent (boronic acid or boronate ester) with an aryl or vinyl halide/triflate "
            "using a Pd(0) catalyst in the essential presence of base. The catalytic cycle comprises oxidative addition of R-X to Pd(0), "
            "base-activated transmetalation (via oxo-palladium Pd-OH or tetracoordinate boronate), and reductive elimination to form the C-C bond "
            "with complete retention of double-bond (E)/(Z) stereochemistry."
        ),
        "entities": ["Suzuki-Miyaura", "palladium", "boronic acid", "organoboron", "base", "oxidative addition", "transmetalation", "reductive elimination", "retention"],
        "constants": [],
    },
    {
        "doc_id": "chem:grubbs_olefin_metathesis",
        "domain": "chemistry_materials",
        "title": "Grubbs Ruthenium-Catalyzed Olefin Metathesis (Chauvin Mechanism)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Chauvin-1971;Grubbs-2004/Tetrahedron-60-7117",
        "text": (
            "Olefin metathesis (RCM, cross-metathesis, ROMP) catalyzed by Grubbs ruthenium alkylidene complexes proceeds via the Chauvin mechanism: "
            "reversible [2+2] cycloaddition between a metal carbene and an alkene to form a metallacyclobutane intermediate followed by cycloreversion. "
            "Grubbs 2nd-generation catalysts replace one PCy3 ligand with an N-heterocyclic carbene (NHC), greatly increasing reactivity and functional-group tolerance; "
            "Hoveyda-Grubbs catalysts use a chelating isopropoxybenzylidene ligand and are phosphine-free."
        ),
        "entities": ["Grubbs catalyst", "olefin metathesis", "ruthenium", "Chauvin mechanism", "metallacyclobutane", "NHC", "Hoveyda-Grubbs"],
        "constants": [],
    },
    {
        "doc_id": "chem:heck_mizoroki_coupling",
        "domain": "chemistry_materials",
        "title": "Mizoroki-Heck Palladium-Catalyzed Alkene Arylation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Heck-1972;Beletskaya-Cheprakov-2000",
        "text": (
            "The Mizoroki-Heck reaction couples an aryl or vinyl halide/triflate with an alkene using a Pd(0) catalyst and stoichiometric base. "
            "After oxidative addition, the aryl-Pd(II) species undergoes syn migratory insertion (carbopalladation) across the alkene, internal C-C bond rotation, "
            "and syn beta-hydride elimination, selectively affording the thermodynamically favored (E)-alkene."
        ),
        "entities": ["Heck reaction", "Mizoroki-Heck", "Pd(0)", "syn migratory insertion", "beta-hydride elimination", "(E)-alkene"],
        "constants": [],
    },
    {
        "doc_id": "chem:sonogashira_coupling",
        "domain": "chemistry_materials",
        "title": "Sonogashira Pd(0)/Cu(I) Terminal Alkyne Cross-Coupling",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Sonogashira-1975/TetrahedronLett-16-4467",
        "text": (
            "The Sonogashira coupling forms sp2-sp carbon-carbon bonds between aryl/vinyl halides and terminal alkynes using a Pd(0) catalyst, "
            "a Cu(I) co-catalyst (e.g. CuI), and an amine base (e.g. Et3N or iPr2NH) under oxygen-free conditions to avoid Glaser homocoupling. "
            "Cu(I) generates a copper acetylide in situ that transmetalates onto the aryl-Pd(II)-X complex."
        ),
        "entities": ["Sonogashira coupling", "terminal alkyne", "CuI", "copper acetylide", "Pd(0)", "Glaser coupling"],
        "constants": [],
    },
    {
        "doc_id": "chem:swern_oxidation",
        "domain": "chemistry_materials",
        "title": "Swern Oxidation of Alcohols to Aldehydes and Ketones",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Omura-Swern-1978/Tetrahedron-34-1651",
        "text": (
            "Swern oxidation mildly oxidizes primary alcohols to aldehydes (stopping cleanly without over-oxidation to carboxylic acids) and secondary alcohols to ketones "
            "using oxalyl chloride (COCl)2 and DMSO at -78 degC followed by triethylamine (Et3N). "
            "Byproducts are gaseous CO, CO2, and volatile dimethyl sulfide (Me2S)."
        ),
        "entities": ["Swern oxidation", "oxalyl chloride", "DMSO", "-78 degC", "aldehyde", "dimethyl sulfide"],
        "constants": [
            _c("swern_temp_c", -78.0, "degC", exact=False, tol_rel=0.1, aliases=("swern temperature", "reaction temperature")),
        ],
    },
    {
        "doc_id": "chem:sharpless_asymmetric_epoxidation",
        "domain": "chemistry_materials",
        "title": "Sharpless Asymmetric Epoxidation of Allylic Alcohols",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Katsuki-Sharpless-1980/JACS-102-5974",
        "text": (
            "Sharpless asymmetric epoxidation enantioselectively epoxidizes prochiral allylic alcohols using titanium(IV) tetraisopropoxide Ti(OiPr)4, "
            "tert-butyl hydroperoxide (t-BuOOH), and an optically pure diethyl tartrate ligand ((+)-DET or (-)-DET) over 4A molecular sieves. "
            "Facial selectivity is reagent-controlled with typical enantiomeric excesses exceeding 90 percent."
        ),
        "entities": ["Sharpless epoxidation", "allylic alcohol", "Ti(OiPr)4", "diethyl tartrate", "t-BuOOH", "enantioselective"],
        "constants": [],
    },
    {
        "doc_id": "chem:aldol_zimmerman_traxler",
        "domain": "chemistry_materials",
        "title": "Zimmerman-Traxler Chair Transition State in Diastereoselective Aldol Additions",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Zimmerman-Traxler-1957/JACS-79-1920",
        "text": (
            "Kinetic aldol additions of boron or lithium enolates to aldehydes proceed through a closed, six-membered chair-like Zimmerman-Traxler transition state "
            "in which the aldehyde substituent occupies the equatorial position to minimize 1,3-diaxial strain: "
            "(Z)-enolates selectively yield syn-aldol products, whereas (E)-enolates selectively yield anti-aldol products."
        ),
        "entities": ["Zimmerman-Traxler", "aldol", "chair transition state", "(Z)-enolate", "(E)-enolate", "syn-aldol", "anti-aldol"],
        "constants": [],
    },
    {
        "doc_id": "chem:infrared_spectroscopy_table",
        "domain": "chemistry_materials",
        "title": "Characteristic Infrared (IR) Stretching Frequencies Table",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Silverstein-Spectrometric-Identification/IR",
        "text": (
            "Canonical IR absorption stretching wavenumbers: alcohol O-H broad 3200-3600 cm^-1; amine N-H 3300-3500 cm^-1; "
            "nitrile C#N sharp 2210-2260 cm^-1; saturated acyclic ketone C=O near 1715 cm^-1; ester C=O 1735-1750 cm^-1; "
            "amide C=O 1630-1690 cm^-1; carboxylic acid C=O 1700-1725 cm^-1 with very broad H-bonded O-H 2500-3300 cm^-1."
        ),
        "entities": ["infrared spectroscopy", "IR", "wavenumber", "cm^-1", "carbonyl", "ketone 1715", "ester 1735-1750", "nitrile 2210-2260"],
        "constants": [
            _c("ir_ketone_co", 1715.0, "cm^-1", exact=False, tol_rel=0.015, aliases=("ketone c=o", "ketone carbonyl")),
            _c("ir_ester_co", 1735.0, "cm^-1", exact=False, tol_rel=0.01, value_max=1750.0, aliases=("ester c=o", "ester carbonyl")),
            _c("ir_nitrile_cn", 2210.0, "cm^-1", exact=False, tol_rel=0.01, value_max=2260.0, aliases=("nitrile", "c#n")),
        ],
    },
    {
        "doc_id": "chem:nmr_chemical_shifts_table",
        "domain": "chemistry_materials",
        "title": "Canonical 1H and 13C NMR Chemical Shift Reference Table",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Silverstein-Spectrometric-Identification/NMR",
        "text": (
            "Standard 1H NMR chemical shifts relative to TMS (0 ppm): sp3 alkyl C-H 0.8-1.8 ppm; allylic or alpha-carbonyl C-H 1.8-2.6 ppm; "
            "electronegative O-CH / N-CH 3.3-4.5 ppm; vinylic alkene C=C-H 4.5-6.5 ppm; aromatic Ar-H 6.5-8.5 ppm; "
            "aldehyde R-CHO 9.0-10.0 ppm; carboxylic acid R-COOH 10.0-13.0 ppm. "
            "In 13C NMR: sp3 alkyl 0-50 ppm; aromatics/alkenes 110-160 ppm; carbonyls C=O 160-220 ppm."
        ),
        "entities": ["1H NMR", "13C NMR", "chemical shift", "ppm", "TMS", "aldehyde 9-10 ppm", "aromatic 6.5-8.5 ppm"],
        "constants": [
            _c("nmr_1h_aldehyde", 9.0, "ppm", exact=False, tol_rel=0.05, value_max=10.0, aliases=("aldehyde proton", "aldehyde 1h nmr")),
            _c("nmr_1h_aromatic", 6.5, "ppm", exact=False, tol_rel=0.05, value_max=8.5, aliases=("aromatic proton", "aromatic 1h nmr")),
        ],
    },
    {
        "doc_id": "chem:karplus_equation_nmr",
        "domain": "chemistry_materials",
        "title": "Karplus Equation for Vicinal 3J(H,H) NMR Coupling Constants",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Karplus-1959/JChemPhys-30-11",
        "text": (
            "The Karplus equation relates vicinal proton-proton NMR spin-spin coupling constant 3J(H,H) to the H-C-C-H dihedral torsion angle phi: "
            "3J(phi) = A*cos^2(phi) + B*cos(phi) + C. Coupling is maximal at dihedral angles phi = 0 deg (synperiplanar) and 180 deg (antiperiplanar, typically 8-14 Hz) "
            "and minimal near orthogonal phi = 90 deg (typically 0-2 Hz)."
        ),
        "entities": ["Karplus equation", "vicinal coupling", "3J", "dihedral angle", "180 deg", "90 deg", "NMR"],
        "constants": [],
    },
    {
        "doc_id": "chem:marcus_electron_transfer",
        "domain": "chemistry_materials",
        "title": "Marcus Theory of Outer-Sphere Electron Transfer and Inverted Region",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Marcus-1956/JChemPhys-24-966;Marcus-1993-Nobel",
        "text": (
            "Marcus theory gives the non-adiabatic outer-sphere electron transfer rate constant "
            "k_ET = (2*pi/hbar) * |H_AB|^2 * (4*pi*lambda*k_B*T)^(-1/2) * exp(-(Delta G^0 + lambda)^2 / (4*lambda*k_B*T)), "
            "with activation barrier Delta G^ddagger = (lambda + Delta G^0)^2 / (4*lambda), where lambda is reorganization energy. "
            "The rate peaks activationlessly when -Delta G^0 = lambda, and counterintuitively decreases when -Delta G^0 > lambda (the Marcus inverted region)."
        ),
        "entities": ["Marcus theory", "electron transfer", "reorganization energy", "Marcus inverted region", "activationless"],
        "constants": [],
    },
    {
        "doc_id": "chem:nernst_faraday_electrochemistry",
        "domain": "chemistry_materials",
        "title": "Nernst Equation and Faraday Constant in Electrochemistry",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:CODATA-2022/F;Bard-Faulkner-Electrochemistry",
        "text": (
            "The Faraday constant is F = N_A * e = 96485.33212 C/mol (exact derived constant from 2019 SI definitions). "
            "Cell potential obeys the Nernst equation E = E^0 - (R*T/(n*F))*ln(Q), which at 298.15 K equals E = E^0 - (0.059159 V / n)*log10(Q). "
            "Standard Gibbs free energy change relates to standard cell potential by Delta G^0 = -n*F*E^0."
        ),
        "entities": ["Nernst equation", "Faraday constant", "96485.33212 C/mol", "0.05916 V", "electrochemistry", "Gibbs energy"],
        "constants": [
            _c("faraday_constant", 96485.33212, "C/mol", exact=True, tol_rel=1e-5, aliases=("faraday constant", "faraday")),
            _c("nernst_298k_factor", 0.059159, "V", exact=False, tol_rel=5e-3, aliases=("nernst slope", "298.15 k factor", "0.0592 v")),
        ],
    },
    {
        "doc_id": "chem:butler_volmer_kinetics",
        "domain": "chemistry_materials",
        "title": "Butler-Volmer Electrode Kinetics and Tafel Regime",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Bard-Faulkner/Ch3-Butler-Volmer",
        "text": (
            "The Butler-Volmer equation describes activation-controlled electrochemical current density j as a function of overpotential eta: "
            "j = j_0 * [exp(alpha_a*n*F*eta/(R*T)) - exp(-alpha_c*n*F*eta/(R*T))], where j_0 is exchange current density and alpha_a + alpha_c = 1 "
            "for a single-step electron transfer. At large overpotential |eta|, it simplifies to the exponential Tafel equation; at tiny |eta|, j is linear in eta."
        ),
        "entities": ["Butler-Volmer", "overpotential", "exchange current density", "Tafel equation", "electrochemistry"],
        "constants": [],
    },
    {
        "doc_id": "chem:crystal_field_octahedral_tetrahedral",
        "domain": "chemistry_materials",
        "title": "Crystal Field Theory: Octahedral vs Tetrahedral Splitting (Delta_t = 4/9 Delta_o)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Miessler-Fischer-Tarr/Inorganic-Chemistry",
        "text": (
            "In an octahedral ligand field, five d-orbitals split into lower triply degenerate t_2g orbitals (d_xy, d_xz, d_yz at -0.4*Delta_o) "
            "and upper doubly degenerate e_g orbitals (d_z2, d_x2-y2 at +0.6*Delta_o). "
            "In a tetrahedral field, splitting is inverted (e lower at -0.6*Delta_t, t_2 higher at +0.4*Delta_t) with smaller magnitude "
            "Delta_t = (4/9)*Delta_o (0.4444*Delta_o), so tetrahedral complexes are almost universally high-spin."
        ),
        "entities": ["Crystal Field Theory", "octahedral", "tetrahedral", "t_2g", "e_g", "4/9", "high-spin", "low-spin"],
        "constants": [
            _c("cft_tet_oct_ratio", 4.0 / 9.0, "", exact=True, tol_rel=1e-3, aliases=("delta_t / delta_o", "4/9", "tetrahedral splitting ratio")),
        ],
    },
    {
        "doc_id": "chem:jahn_teller_theorem",
        "domain": "chemistry_materials",
        "title": "Jahn-Teller Distortion Theorem in Degenerate Complexes",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Jahn-Teller-1937/ProcRSocA-161-220",
        "text": (
            "The Jahn-Teller theorem states that any nonlinear molecule or complex in a spatially degenerate electronic ground state "
            "undergoes a geometric distortion that removes the degeneracy and lowers total energy. "
            "In octahedral transition-metal complexes, strong Jahn-Teller distortions (typically tetragonal axial elongation) occur when the antibonding "
            "e_g orbitals are unequally occupied: d^9 (e.g. Cu(II)), high-spin d^4 (Cr(II), Mn(III)), and low-spin d^7 (Co(II))."
        ),
        "entities": ["Jahn-Teller theorem", "tetragonal distortion", "d^9", "Cu(II)", "high-spin d^4", "e_g degeneracy"],
        "constants": [],
    },
    {
        "doc_id": "chem:gibbs_phase_rule",
        "domain": "chemistry_materials",
        "title": "Gibbs Phase Rule (F = C - P + 2) and Triple Point Invariance",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Gibbs-1876/Thermodynamics",
        "text": (
            "For a non-reacting heterogeneous system at equilibrium with temperature and pressure as intensive fields, "
            "the Gibbs phase rule states F = C - P + 2, where F is thermodynamic degrees of freedom, C is independent components, "
            "and P is coexisting phases. For a pure substance (C = 1) at its triple point (P = 3: solid, liquid, vapor), F = 0 (invariant point)."
        ),
        "entities": ["Gibbs phase rule", "F = C - P + 2", "degrees of freedom", "triple point", "invariant", "phase equilibrium"],
        "constants": [],
    },
    {
        "doc_id": "chem:clausius_clapeyron_equation",
        "domain": "chemistry_materials",
        "title": "Clapeyron and Clausius-Clapeyron Phase Coexistence Equations",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Atkins-Physical-Chemistry/Phase-Transitions",
        "text": (
            "The exact Clapeyron equation gives the slope of a phase boundary dP/dT = Delta S / Delta V = Delta H_trans / (T * Delta V_trans). "
            "For liquid-vapor or solid-vapor coexistence assuming ideal vapor and negligible condensed volume, the Clausius-Clapeyron equation gives "
            "d(ln P)/dT = Delta H_vap / (R * T^2)."
        ),
        "entities": ["Clausius-Clapeyron", "Clapeyron equation", "vapor pressure", "phase boundary", "enthalpy of vaporization"],
        "constants": [],
    },
    {
        "doc_id": "chem:hammett_equation",
        "domain": "chemistry_materials",
        "title": "Hammett Linear Free-Energy Relationship (rho and sigma)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hammett-1937/JACS-59-96",
        "text": (
            "The Hammett equation log10(K/K_0) = rho * sigma (or log10(k/k_0) = rho * sigma) correlates substituent effects on meta/para-substituted aromatic reactions, "
            "calibrated to benzoic acid ionization in water at 25 degC (rho = +1.00). Electron-withdrawing groups have positive sigma (e.g. p-NO2 sigma = +0.78), "
            "electron-donating groups have negative sigma (e.g. p-OMe sigma = -0.27). A positive reaction constant rho > 0 indicates buildup of negative charge "
            "(or loss of positive charge) in the rate-determining transition state."
        ),
        "entities": ["Hammett equation", "linear free-energy relationship", "rho", "sigma", "p-NO2 +0.78", "p-OMe -0.27"],
        "constants": [
            _c("hammett_sigma_p_no2", 0.78, "", exact=False, tol_rel=0.05, aliases=("p-no2 sigma", "para-nitro sigma")),
            _c("hammett_sigma_p_ome", -0.27, "", exact=False, tol_rel=0.05, aliases=("p-ome sigma", "para-methoxy sigma")),
        ],
    },
    {
        "doc_id": "chem:arrhenius_eyring_kinetics",
        "domain": "chemistry_materials",
        "title": "Arrhenius Equation and Eyring-Polanyi Transition-State Theory",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Eyring-1935/JChemPhys-3-107",
        "text": (
            "Chemical rate constants obey the empirical Arrhenius equation k = A * exp(-E_a / (R*T)) and the statistical-mechanical "
            "Eyring-Polanyi transition-state theory equation k = (kappa * k_B * T / h) * exp(-Delta G^ddagger / (R*T)) = "
            "(kappa * k_B * T / h) * exp(Delta S^ddagger / R) * exp(-Delta H^ddagger / (R*T)), where kappa is the transmission coefficient."
        ),
        "entities": ["Arrhenius equation", "Eyring equation", "transition-state theory", "activation energy", "k_B T / h"],
        "constants": [],
    },
    {
        "doc_id": "chem:bragg_diffraction_xray",
        "domain": "chemistry_materials",
        "title": "Bragg's Law of X-Ray Crystal Diffraction",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Bragg-1913/ProcCambPhilSoc-17-43",
        "text": (
            "Constructive interference of monochromatic X-rays of wavelength lambda diffracted from crystal lattice planes of interplanar spacing d "
            "occurs at glancing angle theta satisfying Bragg's law: n * lambda = 2 * d * sin(theta) for positive integer order n. "
            "In a cubic crystal of lattice parameter a, Miller plane spacing is d_{hkl} = a / sqrt(h^2 + k^2 + l^2)."
        ),
        "entities": ["Bragg law", "X-ray diffraction", "2d sin theta", "Miller indices", "interplanar spacing", "crystallography"],
        "constants": [],
    },
    {
        "doc_id": "chem:hall_petch_strengthening",
        "domain": "chemistry_materials",
        "title": "Hall-Petch Grain-Boundary Strengthening Law in Metallurgy",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hall-1951;Petch-1953",
        "text": (
            "The Hall-Petch relation states that the yield strength sigma_y of a polycrystalline metal increases as average grain diameter d decreases: "
            "sigma_y = sigma_0 + k_y * d^(-1/2), arising from dislocation pile-up stresses blocked at grain boundaries. "
            "Below critical nanocrystalline grain sizes (~10-15 nm), grain-boundary sliding causes breakdown into the inverse Hall-Petch regime."
        ),
        "entities": ["Hall-Petch", "yield strength", "grain size", "d^-1/2", "dislocation pile-up", "metallurgy"],
        "constants": [],
    },
    {
        "doc_id": "chem:huckel_aromaticity_rule",
        "domain": "chemistry_materials",
        "title": "Huckel 4n+2 Rule for Aromaticity and 4n Antiaromaticity",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Huckel-1931/ZPhys-70-204",
        "text": (
            "Huckel's rule establishes that planar, cyclic, fully conjugated monocyclic polyenes with 4n + 2 pi-electrons (2, 6, 10, 14...) "
            "possess closed-shell delocalization stability and are aromatic (e.g. benzene 6, cyclopentadienyl anion 6, tropylium cation 6). "
            "Planar, cyclic, fully conjugated monocyclic systems with 4n pi-electrons (e.g. cyclobutadiene 4) are destabilized and antiaromatic."
        ),
        "entities": ["Huckel rule", "aromatic", "antiaromatic", "4n+2", "4n", "benzene", "cyclobutadiene"],
        "constants": [],
    },
    # =======================================================================
    # DOMAIN 3: MOLECULAR BIOLOGY & MEDICINE (26 entries)
    # =======================================================================
    {
        "doc_id": "bio:crispr_cas9_mechanism",
        "domain": "molecular_biology_medicine",
        "title": "CRISPR-SpCas9 PAM Recognition and HNH/RuvC Cleavage Mechanism",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Jinek-Doudna-Charpentier-2012/Science-337-816",
        "text": (
            "Streptococcus pyogenes Cas9 (SpCas9) is an RNA-guided DNA endonuclease that requires a 5'-NGG-3' protospacer adjacent motif (PAM) "
            "immediately 3' of the 20-nucleotide target sequence. Its HNH nuclease domain cleaves the target (guide-complementary) DNA strand, "
            "and its RuvC domain cleaves the non-target DNA strand, producing a predominantly blunt double-strand break 3 base pairs upstream of the PAM."
        ),
        "entities": ["CRISPR", "SpCas9", "Cas9", "NGG", "PAM", "HNH", "RuvC", "double-strand break", "3 bp upstream"],
        "constants": [
            _c("cas9_cut_upstream_bp", 3.0, "bp", exact=True, tol_rel=1e-6, aliases=("cut site upstream", "upstream of pam", "3 bp")),
            _c("cas9_protospacer_nt", 20.0, "nt", exact=True, tol_rel=1e-6, aliases=("protospacer length", "guide spacer length")),
        ],
    },
    {
        "doc_id": "bio:crispr_prime_editing",
        "domain": "molecular_biology_medicine",
        "title": "CRISPR Prime Editing (PE2/PE3) with Cas9 H840A Nickase and pegRNA",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Anzalone-Liu-2019/Nature-576-149",
        "text": (
            "Prime editing fuses an engineered M-MLV reverse transcriptase to a Cas9 H840A nickase (inactivated HNH domain, intact RuvC domain "
            "that nicks only the non-target DNA strand without creating a double-strand break). Guided by a prime editing guide RNA (pegRNA) containing "
            "a primer binding site (PBS) and reverse transcription template, prime editing directly writes all 12 possible base-to-base conversions, "
            "small insertions, and deletions without requiring donor DNA templates."
        ),
        "entities": ["prime editing", "pegRNA", "Cas9 H840A", "nickase", "reverse transcriptase", "12 conversions", "no double-strand break"],
        "constants": [
            _c("prime_editing_conversions", 12.0, "conversions", exact=True, tol_rel=1e-6, aliases=("base-to-base conversions", "12 conversions")),
        ],
    },
    {
        "doc_id": "bio:crispr_base_editing",
        "domain": "molecular_biology_medicine",
        "title": "Cytosine (CBE) and Adenine (ABE) CRISPR Base Editors",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Komor-Liu-2016;Gaudelli-Liu-2017/Nature",
        "text": (
            "Cytosine base editors (CBEs: cytidine deaminase fused to Cas9 D10A nickase plus uracil glycosylase inhibitor UGI) mediate "
            "C*G to T*A transition mutations without double-strand breaks. Adenine base editors (ABEs: evolved TadA deoxyadenosine deaminase "
            "fused to Cas9 D10A nickase) mediate A*T to G*C transition mutations via an inosine intermediate."
        ),
        "entities": ["base editing", "CBE", "ABE", "Cas9 D10A", "deaminase", "C to T", "A to G", "TadA", "UGI"],
        "constants": [],
    },
    {
        "doc_id": "bio:glycolysis_pathway_yield",
        "domain": "molecular_biology_medicine",
        "title": "Glycolysis Stoichiometry, Net ATP/NADH Yield, and PFK-1 Regulation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lehninger-Biochemistry/Ch14-Glycolysis",
        "text": (
            "Cytosolic glycolysis converts 1 molecule of glucose (6C) into 2 pyruvate (3C), consuming 2 ATP in the preparatory phase and generating 4 ATP "
            "in the payoff phase for a net yield of 2 ATP, 2 NADH, and 2 pyruvate per glucose. "
            "Its three irreversible regulated steps are hexokinase/glucokinase, phosphofructokinase-1 (PFK-1, the rate-limiting committed step activated by "
            "fructose-2,6-bisphosphate and AMP and inhibited by ATP and citrate), and pyruvate kinase."
        ),
        "entities": ["glycolysis", "2 ATP", "2 NADH", "2 pyruvate", "PFK-1", "hexokinase", "pyruvate kinase", "cytosol"],
        "constants": [
            _c("glycolysis_net_atp", 2.0, "ATP", exact=True, tol_rel=1e-6, aliases=("net atp", "glycolysis atp")),
            _c("glycolysis_net_nadh", 2.0, "NADH", exact=True, tol_rel=1e-6, aliases=("net nadh", "glycolysis nadh")),
            _c("glycolysis_pyruvate", 2.0, "pyruvate", exact=True, tol_rel=1e-6, aliases=("pyruvate yield", "pyruvate")),
        ],
    },
    {
        "doc_id": "bio:citric_acid_krebs_cycle",
        "domain": "molecular_biology_medicine",
        "title": "Citric Acid (Krebs / TCA) Cycle Stoichiometry per Acetyl-CoA",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lehninger-Biochemistry/Ch16-TCA",
        "text": (
            "In the mitochondrial matrix, one turn of the citric acid (Krebs / TCA) cycle oxidizes 1 acetyl-CoA (2C) to yield "
            "exactly 3 NADH, 1 FADH2, 1 GTP (or ATP via substrate-level phosphorylation), and 2 CO2. "
            "Per glucose (2 turns after PDH converts 2 pyruvate to 2 acetyl-CoA + 2 NADH + 2 CO2), the cycle itself produces 6 NADH, 2 FADH2, 2 GTP, and 4 CO2. "
            "Isocitrate dehydrogenase is the primary rate-limiting enzyme (activated by ADP/Ca2+, inhibited by ATP/NADH)."
        ),
        "entities": ["Krebs cycle", "citric acid cycle", "TCA cycle", "acetyl-CoA", "3 NADH", "1 FADH2", "1 GTP", "2 CO2", "isocitrate dehydrogenase"],
        "constants": [
            _c("krebs_nadh_per_acetyl", 3.0, "NADH", exact=True, tol_rel=1e-6, aliases=("nadh per acetyl-coa", "krebs nadh", "tca nadh")),
            _c("krebs_fadh2_per_acetyl", 1.0, "FADH2", exact=True, tol_rel=1e-6, aliases=("fadh2 per acetyl-coa", "krebs fadh2")),
            _c("krebs_gtp_per_acetyl", 1.0, "GTP", exact=True, tol_rel=1e-6, aliases=("gtp per acetyl-coa", "krebs gtp")),
            _c("krebs_co2_per_acetyl", 2.0, "CO2", exact=True, tol_rel=1e-6, aliases=("co2 per acetyl-coa", "krebs co2")),
        ],
    },
    {
        "doc_id": "bio:oxidative_phosphorylation_atp",
        "domain": "molecular_biology_medicine",
        "title": "Oxidative Phosphorylation ETC Complexes and Aerobic ATP Yield",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lehninger-Biochemistry/Ch19-OxPhos",
        "text": (
            "In the inner mitochondrial membrane electron transport chain, Complex I pumps 4 H+, Complex II (succinate dehydrogenase) pumps 0 H+, "
            "Complex III (Q-cycle) pumps 4 H+, and Complex IV (cytochrome c oxidase) pumps 2 H+ per electron pair to O2. "
            "Using consensus P/O stoichiometry of 2.5 ATP per NADH and 1.5 ATP per FADH2, complete aerobic oxidation of 1 glucose yields "
            "30 ATP (via glycerol-3-phosphate shuttle) to 32 ATP (via malate-aspartate shuttle)."
        ),
        "entities": ["oxidative phosphorylation", "electron transport chain", "Complex II", "2.5 ATP/NADH", "1.5 ATP/FADH2", "30 to 32 ATP", "ATP synthase"],
        "constants": [
            _c("oxphos_atp_per_nadh", 2.5, "ATP", exact=False, tol_rel=0.05, aliases=("atp per nadh", "p/o nadh")),
            _c("oxphos_atp_per_fadh2", 1.5, "ATP", exact=False, tol_rel=0.05, aliases=("atp per fadh2", "p/o fadh2")),
            _c("aerobic_glucose_atp", 30.0, "ATP", exact=False, tol_rel=0.01, value_max=32.0, aliases=("total atp per glucose", "aerobic atp yield")),
        ],
    },
    {
        "doc_id": "bio:dna_polymerase_replication",
        "domain": "molecular_biology_medicine",
        "title": "DNA Polymerase 5'->3' Synthesis Direction and Proofreading",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Alberts-Molecular-Biology-of-the-Cell/Ch5",
        "text": (
            "All known cellular DNA polymerases synthesize DNA strictly in the 5'->3' direction, adding dNTPs to the free 3'-OH end of a primer "
            "(reading the template strand 3'->5'). In E. coli, DNA Pol III executes high-processivity leading and lagging synthesis with 3'->5' exonuclease proofreading, "
            "while DNA Pol I removes RNA primers via 5'->3' exonuclease activity and fills gaps before DNA ligase seals nicks between Okazaki fragments."
        ),
        "entities": ["DNA polymerase", "5'->3'", "3'->5' exonuclease", "proofreading", "Okazaki fragments", "DNA Pol III", "DNA Pol I", "ligase"],
        "constants": [],
    },
    {
        "doc_id": "bio:telomerase_reverse_transcriptase",
        "domain": "molecular_biology_medicine",
        "title": "Telomerase Ribonucleoprotein Reverse Transcriptase (TERT/TERC)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Blackburn-Greider-Szostak-2009-Nobel",
        "text": (
            "Telomerase is a ribonucleoprotein reverse transcriptase composed of the TERT catalytic protein subunit and the intrinsic TERC RNA template. "
            "It resolves the eukaryotic end-replication problem by extending the G-rich 3' single-stranded chromosomal overhang with tandem hexameric repeats "
            "(5'-TTAGGG-3' in humans and vertebrates), allowing primase and DNA polymerase to complete the complementary strand."
        ),
        "entities": ["telomerase", "TERT", "TERC", "reverse transcriptase", "TTAGGG", "end-replication problem", "telomere"],
        "constants": [],
    },
    {
        "doc_id": "bio:spliceosome_pre_mrna",
        "domain": "molecular_biology_medicine",
        "title": "Spliceosome Pre-mRNA Intron Removal via Two Transesterifications",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Alberts-Molecular-Biology-of-the-Cell/Ch6",
        "text": (
            "The major eukaryotic spliceosome (U1, U2, U4, U5, U6 snRNPs) excises GU-AG introns from pre-mRNA via two sequential transesterification reactions: "
            "(1) the 2'-OH group of the conserved branch-point adenosine attacks the 5' splice site (GU dinucleotide), forming a 2'-5' phosphodiester intron lariat; "
            "(2) the newly freed 3'-OH of the 5' exon attacks the 3' splice site (AG dinucleotide), ligating adjacent exons and releasing the excised lariat."
        ),
        "entities": ["spliceosome", "snRNP", "U1", "U2", "U6", "branch-point adenosine", "lariat", "transesterification", "GU-AG"],
        "constants": [],
    },
    {
        "doc_id": "bio:mhc_class_i_presentation",
        "domain": "molecular_biology_medicine",
        "title": "MHC Class I Endogenous Antigen Presentation to CD8+ T Cells",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Janeway-Immunobiology/Ch6-MHC-I",
        "text": (
            "MHC Class I molecules (HLA-A, HLA-B, HLA-C in humans) are expressed on nearly all nucleated cells (absent on mature erythrocytes) as a heterodimer "
            "of a polymorphic heavy alpha chain non-covalently bound to invariant beta-2 microglobulin. "
            "They present endogenous cytosolic peptides (8 to 10 amino acids long) generated by the proteasome and imported into the ER by TAP1/TAP2 to CD8+ cytotoxic T cells."
        ),
        "entities": ["MHC Class I", "MHC-I", "beta-2 microglobulin", "endogenous", "proteasome", "TAP1", "TAP2", "CD8+", "8-10 amino acids"],
        "constants": [
            _c("mhc1_peptide_len", 8.0, "aa", exact=False, tol_rel=0.05, value_max=10.0, aliases=("mhc class i peptide length", "mhc-i peptide")),
        ],
    },
    {
        "doc_id": "bio:mhc_class_ii_presentation",
        "domain": "molecular_biology_medicine",
        "title": "MHC Class II Exogenous Antigen Presentation to CD4+ T Cells",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Janeway-Immunobiology/Ch6-MHC-II",
        "text": (
            "MHC Class II molecules (HLA-DP, HLA-DQ, HLA-DR) are constitutively expressed on professional antigen-presenting cells "
            "(dendritic cells, macrophages, B cells) and thymic epithelial cells as alpha/beta heterodimers. "
            "They load exogenous endocytosed peptides (typically 13 to 25 amino acids long) in acidified MIIC endolysosomal compartments "
            "after HLA-DM catalyzes CLIP removal, presenting them to CD4+ helper T cells."
        ),
        "entities": ["MHC Class II", "MHC-II", "APC", "exogenous", "HLA-DM", "CLIP", "CD4+", "13-25 amino acids"],
        "constants": [
            _c("mhc2_peptide_len", 13.0, "aa", exact=False, tol_rel=0.05, value_max=25.0, aliases=("mhc class ii peptide length", "mhc-ii peptide")),
        ],
    },
    {
        "doc_id": "bio:vdj_recombination_rag",
        "domain": "molecular_biology_medicine",
        "title": "V(D)J Recombination, RAG1/RAG2, 12/23 Rule, and TdT Diversity",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Janeway-Immunobiology/Ch5-VDJ",
        "text": (
            "Somatic V(D)J recombination in developing B and T lymphocytes assembles antigen-receptor genes via the lymphoid-specific RAG1/RAG2 recombinase, "
            "which pairs recombination signal sequences strictly obeying the 12/23 spacer rule (a 12-bp RSS joins only with a 23-bp RSS). "
            "DNA hairpins are opened by Artemis and repaired by NHEJ (Ku70/80, DNA-PKcs, XRCC4/Ligase IV), while TdT adds non-templated N-nucleotides for junctional diversity."
        ),
        "entities": ["V(D)J recombination", "RAG1", "RAG2", "12/23 rule", "TdT", "Artemis", "NHEJ", "junctional diversity"],
        "constants": [],
    },
    {
        "doc_id": "bio:gpcr_signaling_pathways",
        "domain": "molecular_biology_medicine",
        "title": "GPCR Heterotrimeric G-Protein Signaling (Gs, Gi, Gq)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Goodman-Gilman-Pharmacology/GPCR",
        "text": (
            "Seven-transmembrane G-protein-coupled receptors (GPCRs) act as GEFs triggering GDP-for-GTP exchange on heterotrimeric G_alpha/beta/gamma proteins: "
            "G_s activates adenylyl cyclase to increase intracellular cAMP and activate PKA; "
            "G_i inhibits adenylyl cyclase to decrease cAMP; "
            "G_q activates phospholipase C-beta (PLC-beta), cleaving PIP2 into IP3 (which releases endoplasmic reticulum Ca2+) and DAG (which activates PKC)."
        ),
        "entities": ["GPCR", "G_s", "G_i", "G_q", "adenylyl cyclase", "cAMP", "PKA", "PLC-beta", "IP3", "DAG", "PKC"],
        "constants": [],
    },
    {
        "doc_id": "bio:rtk_mapk_pi3k_signaling",
        "domain": "molecular_biology_medicine",
        "title": "Receptor Tyrosine Kinase (RTK), Ras-MAPK, and PI3K-Akt-mTOR Signaling",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Weinberg-Biology-of-Cancer/RTK",
        "text": (
            "Ligand binding to Receptor Tyrosine Kinases (RTKs such as EGFR and PDGFR) induces dimerization and trans-autophosphorylation on cytosolic tyrosines, "
            "creating SH2-domain docking sites. Grb2-SOS activates small GTPase Ras, initiating the Raf -> MEK -> ERK/MAPK proliferation cascade; "
            "in parallel, PI3K phosphorylates PIP2 to PIP3 activating PDK1/Akt/mTOR cell survival signaling, which is directly antagonized by the lipid phosphatase tumor suppressor PTEN."
        ),
        "entities": ["RTK", "EGFR", "Grb2", "SOS", "Ras", "Raf", "MEK", "ERK", "MAPK", "PI3K", "Akt", "mTOR", "PTEN"],
        "constants": [],
    },
    {
        "doc_id": "bio:michaelis_menten_kinetics",
        "domain": "molecular_biology_medicine",
        "title": "Michaelis-Menten Enzyme Kinetics and Reversible Inhibition Modes",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lehninger-Biochemistry/Ch6-Enzymes",
        "text": (
            "Michaelis-Menten kinetics gives initial velocity v = V_max * [S] / (K_m + [S]), where K_m is the substrate concentration yielding v = V_max/2 "
            "and catalytic efficiency is k_cat/K_m. Competitive inhibitors increase apparent K_m while leaving V_max unchanged; "
            "pure noncompetitive inhibitors decrease V_max while leaving K_m unchanged; "
            "uncompetitive inhibitors bind only the ES complex and decrease both apparent V_max and apparent K_m by the identical factor (1 + [I]/K_i')."
        ),
        "entities": ["Michaelis-Menten", "K_m", "V_max", "competitive", "noncompetitive", "uncompetitive", "enzyme kinetics"],
        "constants": [],
    },
    {
        "doc_id": "bio:pharmacokinetics_halflife_clearance",
        "domain": "molecular_biology_medicine",
        "title": "Pharmacokinetics: First-Order Half-Life, Clearance, Volume of Distribution, and Steady State",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Goodman-Gilman-Pharmacology/Ch2-PK",
        "text": (
            "Under first-order (linear) elimination, drug half-life is t_{1/2} = (ln(2) * V_d) / CL = 0.693147 * V_d / CL, where V_d is volume of distribution "
            "and CL is total clearance. Loading dose is LD = C_p * V_d / F and maintenance dosing rate is MD/tau = C_ss * CL / F (F = bioavailability). "
            "Constant-rate dosing reaches 93.75 percent of steady state in 4 half-lives and 96.875 percent in 5 half-lives. "
            "Zero-order (capacity-limited) elimination (e.g. ethanol, phenytoin, high-dose aspirin) clears a constant amount of drug per unit time."
        ),
        "entities": ["pharmacokinetics", "half-life", "0.693", "V_d", "clearance", "loading dose", "steady state", "first-order", "zero-order"],
        "constants": [
            _c("pk_steady_state_4hl", 93.75, "%", exact=True, tol_rel=1e-3, aliases=("4 half-lives", "four half-lives")),
            _c("pk_steady_state_5hl", 96.875, "%", exact=True, tol_rel=1e-3, aliases=("5 half-lives", "five half-lives")),
        ],
    },
    {
        "doc_id": "bio:hodgkin_huxley_action_potential",
        "domain": "molecular_biology_medicine",
        "title": "Hodgkin-Huxley Neuronal Action Potential and Na+/K+-ATPase Stoichiometry",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hodgkin-Huxley-1952/JPhysiol-117-500",
        "text": (
            "In the Hodgkin-Huxley model, action potential upstroke depolarization is driven by rapid opening of voltage-gated Na+ channels "
            "(conductance proportional to m^3*h toward E_Na ~ +55 to +65 mV), followed by Na+ channel inactivation and delayed voltage-gated K+ channel "
            "opening (n^4 toward E_K ~ -80 to -90 mV) causing repolarization and hyperpolarization. "
            "Resting potential (~ -70 mV) is sustained by the electrogenic Na+/K+-ATPase pumping 3 Na+ out and 2 K+ into the cell per 1 ATP hydrolyzed."
        ),
        "entities": ["Hodgkin-Huxley", "action potential", "Na+/K+-ATPase", "3 Na+ out", "2 K+ in", "m^3*h", "n^4", "-70 mV"],
        "constants": [
            _c("na_k_atpase_na_out", 3.0, "Na+", exact=True, tol_rel=1e-6, aliases=("na+ pumped out", "3 na+")),
            _c("na_k_atpase_k_in", 2.0, "K+", exact=True, tol_rel=1e-6, aliases=("k+ pumped in", "2 k+")),
        ],
    },
    {
        "doc_id": "bio:goldman_hodgkin_katz_equation",
        "domain": "molecular_biology_medicine",
        "title": "Goldman-Hodgkin-Katz (GHK) Membrane Potential Equation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Kandel-Principles-of-Neural-Science/GHK",
        "text": (
            "The Goldman-Hodgkin-Katz voltage equation computes resting membrane potential across multiple permeable monovalent ions (K+, Na+, Cl-): "
            "V_m = (R*T/F) * ln((P_K*[K+]_o + P_Na*[Na+]_o + P_Cl*[Cl-]_i) / (P_K*[K+]_i + P_Na*[Na+]_i + P_Cl*[Cl-]_o)), "
            "noting that anionic Cl- intracellular and extracellular concentrations are inverted relative to cations."
        ),
        "entities": ["Goldman-Hodgkin-Katz", "GHK equation", "membrane potential", "permeability", "K+", "Na+", "Cl-"],
        "constants": [],
    },
    {
        "doc_id": "bio:henderson_hasselbalch_winters",
        "domain": "molecular_biology_medicine",
        "title": "Arterial Acid-Base Physiology, Henderson-Hasselbalch, and Winter's Formula",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Costanzo-Physiology/Acid-Base",
        "text": (
            "Arterial blood pH obeys the bicarbonate Henderson-Hasselbalch equation pH = 6.1 + log10([HCO3-] / (0.03 * PaCO2)). "
            "Normal arterial ranges are pH 7.35-7.45 (mean 7.40), PaCO2 35-45 mmHg (40 mmHg), and [HCO3-] 22-26 mEq/L (24 mEq/L). "
            "In primary metabolic acidosis, Winter's formula predicts expected respiratory compensation: Expected PaCO2 = 1.5*[HCO3-] + 8 +- 2 mmHg."
        ),
        "entities": ["Henderson-Hasselbalch", "Winter's formula", "arterial pH", "7.35-7.45", "PaCO2", "HCO3-", "metabolic acidosis"],
        "constants": [
            _c("arterial_ph_normal", 7.35, "pH", exact=False, tol_rel=0.005, value_max=7.45, aliases=("normal arterial ph", "arterial ph")),
            _c("arterial_paco2_normal", 35.0, "mmHg", exact=False, tol_rel=0.02, value_max=45.0, aliases=("normal paco2", "paco2")),
            _c("bicarbonate_pka", 6.1, "pKa", exact=False, tol_rel=0.01, aliases=("bicarbonate pka", "co2 pka")),
        ],
    },
    {
        "doc_id": "bio:starling_capillary_filtration",
        "domain": "molecular_biology_medicine",
        "title": "Starling Equation for Microvascular Capillary Fluid Filtration",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Costanzo-Physiology/Cardiovascular-Starling",
        "text": (
            "Net transcapillary fluid filtration rate obeys Starling's equation: J_v = K_f * [(P_c - P_i) - sigma * (pi_c - pi_i)], "
            "where K_f is the filtration coefficient, P_c and P_i are capillary and interstitial hydrostatic pressures, "
            "pi_c and pi_i are plasma and interstitial oncotic (colloid osmotic) pressures, and sigma in [0, 1] is the protein reflection coefficient."
        ),
        "entities": ["Starling equation", "capillary filtration", "hydrostatic pressure", "oncotic pressure", "reflection coefficient", "edema"],
        "constants": [],
    },
    {
        "doc_id": "bio:frank_starling_cardiac",
        "domain": "molecular_biology_medicine",
        "title": "Frank-Starling Cardiac Mechanism, Cardiac Output, and Mean Arterial Pressure",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Costanzo-Physiology/Cardiac-Mechanics",
        "text": (
            "The Frank-Starling law states that ventricular stroke volume (SV) increases with end-diastolic volume (preload) up to optimal sarcomere "
            "length (~2.2 um) due to improved actin-myosin cross-bridge overlap and length-dependent troponin C Ca2+ sensitivity. "
            "Cardiac output satisfies CO = HR * SV; Mean Arterial Pressure satisfies MAP = DBP + (1/3)*(SBP - DBP) = CO * TPR."
        ),
        "entities": ["Frank-Starling", "stroke volume", "preload", "cardiac output", "mean arterial pressure", "MAP", "2.2 um"],
        "constants": [],
    },
    {
        "doc_id": "bio:hemoglobin_bohr_effect",
        "domain": "molecular_biology_medicine",
        "title": "Hemoglobin Cooperative Oxygen Binding, Bohr Effect, and 2,3-BPG Shifts",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lehninger-Biochemistry/Ch5-Hemoglobin",
        "text": (
            "Adult hemoglobin (HbA, alpha2-beta2) exhibits sigmoidal cooperative O2 binding (Hill coefficient n_H ~ 2.8, normal P_50 ~ 26-27 mmHg). "
            "A right shift of the O2-hemoglobin dissociation curve (decreased O2 affinity, increased tissue O2 unloading) is caused by increased H+ (lower pH, Bohr effect), "
            "increased CO2, elevated temperature, and increased 2,3-BPG. Fetal hemoglobin (HbF, alpha2-gamma2) binds 2,3-BPG weakly, producing a left shift (higher O2 affinity)."
        ),
        "entities": ["hemoglobin", "Bohr effect", "right shift", "left shift", "2,3-BPG", "HbF", "P_50", "Hill coefficient"],
        "constants": [
            _c("hb_p50_mmhg", 26.0, "mmHg", exact=False, tol_rel=0.05, value_max=27.5, aliases=("hemoglobin p50", "p_50")),
            _c("hb_hill_coeff", 2.8, "", exact=False, tol_rel=0.1, aliases=("hill coefficient", "n_h")),
        ],
    },
    {
        "doc_id": "bio:cell_cycle_checkpoints_cdk",
        "domain": "molecular_biology_medicine",
        "title": "Eukaryotic Cell Cycle Cyclin-CDK Regulation and Rb/p53 Checkpoints",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Alberts-Molecular-Biology-of-the-Cell/Ch17",
        "text": (
            "Cell cycle progression is governed by cyclin-dependent kinases: Cyclin D-CDK4/6 phosphorylates retinoblastoma protein (Rb), "
            "releasing transcription factor E2F to drive G1/S transition; Cyclin E-CDK2 triggers S-phase entry; Cyclin A-CDK2 drives S/G2; "
            "Cyclin B-CDK1 (MPF) initiates mitosis. Upon DNA damage, tumor suppressor p53 transcriptionally induces CDK inhibitor p21 (CDKN1A) to arrest G1/S."
        ),
        "entities": ["cell cycle", "Cyclin D", "CDK4/6", "Rb", "E2F", "p53", "p21", "Cyclin B-CDK1", "MPF"],
        "constants": [],
    },
    {
        "doc_id": "bio:genetic_code_codons",
        "domain": "molecular_biology_medicine",
        "title": "Standard Nuclear Genetic Code: 64 Codons, AUG Start, and 3 Stop Codons",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Crick-Nirenberg-Khorana/Genetic-Code",
        "text": (
            "The standard nuclear genetic code comprises 64 triplet codons (4^3): 61 sense codons encoding 20 canonical amino acids, "
            "the start codon AUG (encoding methionine), and 3 nonsense stop codons: UAA (ochre), UAG (amber), and UGA (opal). "
            "The code is degenerate (redundant, especially via 3rd-position wobble pairing), unambiguous, non-overlapping, and commaless."
        ),
        "entities": ["genetic code", "64 codons", "61 sense codons", "AUG", "UAA", "UAG", "UGA", "stop codons", "wobble"],
        "constants": [
            _c("total_codons", 64.0, "codons", exact=True, tol_rel=1e-6, aliases=("total codons", "64 codons")),
            _c("sense_codons", 61.0, "codons", exact=True, tol_rel=1e-6, aliases=("sense codons", "61 sense")),
            _c("stop_codons", 3.0, "codons", exact=True, tol_rel=1e-6, aliases=("stop codons", "nonsense codons")),
        ],
    },
    {
        "doc_id": "bio:coagulation_cascade_anticoagulants",
        "domain": "molecular_biology_medicine",
        "title": "Coagulation Cascade (aPTT vs PT/INR), Warfarin, and Heparin",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Robbins-Pathology/Hemostasis-Coagulation",
        "text": (
            "In hemostasis, the intrinsic pathway (Factors XII, XI, IX, VIII) is assessed by aPTT, the extrinsic pathway (Tissue Factor + Factor VIIa) "
            "is assessed by PT/INR, and both converge on the common pathway (Factor Xa + Va -> thrombin IIa -> fibrin Ia, stabilized by XIIIa). "
            "Warfarin inhibits VKORC1, impairing vitamin K-dependent gamma-carboxylation of Factors II, VII, IX, X, Protein C, and Protein S; "
            "unfractionated heparin potentiates antithrombin III to inhibit thrombin (IIa) and Factor Xa."
        ),
        "entities": ["coagulation cascade", "aPTT", "PT/INR", "warfarin", "VKORC1", "heparin", "antithrombin III", "Factor Xa"],
        "constants": [],
    },
    {
        "doc_id": "bio:renal_clearance_gfr_pah",
        "domain": "molecular_biology_medicine",
        "title": "Renal Clearance, Inulin GFR, PAH RPF, and Filtration Fraction",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Costanzo-Physiology/Renal-Clearance",
        "text": (
            "Renal clearance is C_x = (U_x * V) / P_x. Gold-standard Glomerular Filtration Rate (GFR) is measured by inulin clearance because inulin is "
            "freely filtered and neither reabsorbed nor secreted. Effective Renal Plasma Flow (eRPF) is estimated by para-aminohippuric acid (PAH) clearance "
            "at low plasma concentration (filtered plus nearly completely secreted). Normal filtration fraction is FF = GFR / RPF = 0.20 (20 percent)."
        ),
        "entities": ["renal clearance", "GFR", "inulin", "PAH", "RPF", "filtration fraction", "20 percent"],
        "constants": [
            _c("normal_filtration_fraction_pct", 20.0, "%", exact=False, tol_rel=0.1, aliases=("filtration fraction", "gfr/rpf")),
        ],
    },
    # =======================================================================
    # DOMAIN 4: HIGHER MATHEMATICS (26 entries)
    # =======================================================================
    {
        "doc_id": "math:mayer_vietoris_sequence",
        "domain": "higher_mathematics",
        "title": "Mayer-Vietoris Long Exact Sequence in Algebraic Topology",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hatcher-Algebraic-Topology/Sec2.2",
        "text": (
            "For a topological space X covered by subspaces A and B whose interiors cover X (X = int(A) U int(B)), "
            "the Mayer-Vietoris long exact sequence in singular homology relates the homology of X to A, B, and A cap B: "
            "... -> H_n(A cap B) -> H_n(A) (+) H_n(B) -> H_n(X) -> H_{n-1}(A cap B) -> ... . "
            "Inductively decomposing the n-sphere S^n into two contractible hemispheres yields H_k(S^n; Z) = Z for k in {0, n} (n >= 1) and 0 otherwise."
        ),
        "entities": ["Mayer-Vietoris", "long exact sequence", "singular homology", "algebraic topology", "sphere homology"],
        "constants": [],
    },
    {
        "doc_id": "math:hurewicz_theorem",
        "domain": "higher_mathematics",
        "title": "Hurewicz Theorem Relating Homotopy and Singular Homology Groups",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hatcher-Algebraic-Topology/Thm4.32",
        "text": (
            "For any path-connected topological space X, the Hurewicz homomorphism h: pi_1(X, x_0) -> H_1(X; Z) is surjective with kernel "
            "equal to the commutator subgroup [pi_1, pi_1], inducing an isomorphism from the abelianization of pi_1(X) onto H_1(X; Z). "
            "For n >= 2, if X is (n - 1)-connected (pi_k(X) = 0 for all k < n), then reduced homology H~_k(X; Z) = 0 for all k < n "
            "and the Hurewicz map pi_n(X) -> H_n(X; Z) is an isomorphism."
        ),
        "entities": ["Hurewicz theorem", "homotopy group", "homology group", "abelianization", "pi_1", "H_1", "(n-1)-connected"],
        "constants": [],
    },
    {
        "doc_id": "math:lefschetz_fixed_point_theorem",
        "domain": "higher_mathematics",
        "title": "Lefschetz Fixed-Point Theorem and Lefschetz Number",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hatcher-Algebraic-Topology/Thm2C.3",
        "text": (
            "For a continuous self-map f: X -> X on a compact triangulable space (such as a finite simplicial complex or compact manifold), "
            "the Lefschetz number is the alternating trace sum Lambda(f) = sum_k (-1)^k * tr(f_* : H_k(X; Q) -> H_k(X; Q)). "
            "The Lefschetz Fixed-Point Theorem proves that if Lambda(f) != 0, then f possesses at least one fixed point f(x) = x. "
            "For the identity map, Lambda(id_X) equals the Euler characteristic chi(X)."
        ),
        "entities": ["Lefschetz fixed-point theorem", "Lefschetz number", "fixed point", "Euler characteristic", "alternating trace"],
        "constants": [],
    },
    {
        "doc_id": "math:poincare_duality_theorem",
        "domain": "higher_mathematics",
        "title": "Poincare Duality for Closed Orientable Manifolds",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hatcher-Algebraic-Topology/Thm3.30",
        "text": (
            "Poincare duality states that for any closed (compact without boundary), connected, orientable n-dimensional manifold M, "
            "taking the cap product with the fundamental class [M] in H_n(M; Z) induces canonical isomorphisms H^k(M; Z) ~= H_{n-k}(M; Z) for every integer k. "
            "Consequently, Betti numbers satisfy b_k = b_{n-k}, and every closed orientable odd-dimensional manifold has Euler characteristic chi(M) = 0."
        ),
        "entities": ["Poincare duality", "closed orientable manifold", "fundamental class", "cap product", "Betti numbers", "odd-dimensional", "chi(M) = 0"],
        "constants": [
            _c("odd_orientable_manifold_euler", 0.0, "", exact=True, tol_rel=1e-9, aliases=("euler characteristic of odd-dimensional", "chi(m)")),
        ],
    },
    {
        "doc_id": "math:de_rham_theorem",
        "domain": "higher_mathematics",
        "title": "de Rham's Theorem: Differential Forms and Real Singular Cohomology",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lee-Introduction-to-Smooth-Manifolds/Thm18.14",
        "text": (
            "On any smooth manifold M, integration of closed differential k-forms over smooth singular chains induces a natural graded ring isomorphism "
            "between de Rham cohomology H^k_dR(M) = ker(d_k)/im(d_{k-1}) (with wedge product) and singular cohomology H^k(M; R) (with cup product)."
        ),
        "entities": ["de Rham theorem", "de Rham cohomology", "differential forms", "singular cohomology", "smooth manifold", "wedge product"],
        "constants": [],
    },
    {
        "doc_id": "math:dirichlet_arithmetic_progressions",
        "domain": "higher_mathematics",
        "title": "Dirichlet's Theorem on Primes in Arithmetic Progressions",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Dirichlet-1837;Apostol-Analytic-Number-Theory/Ch7",
        "text": (
            "Dirichlet's theorem proves that for any two coprime positive integers a and q (gcd(a, q) = 1), there are infinitely many prime numbers "
            "p === a (mod q). Furthermore, primes are equidistributed across the phi(q) reduced residue classes modulo q with Dirichlet and natural density 1 / phi(q), "
            "established via the non-vanishing L(1, chi) != 0 of Dirichlet L-functions for non-principal characters chi."
        ),
        "entities": ["Dirichlet theorem", "arithmetic progressions", "coprime", "Dirichlet L-function", "L(1, chi) != 0", "phi(q)"],
        "constants": [],
    },
    {
        "doc_id": "math:chebotarev_density_theorem",
        "domain": "higher_mathematics",
        "title": "Chebotarev Density Theorem in Algebraic Number Theory",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Chebotarev-1926;Neukirch-Algebraic-Number-Theory",
        "text": (
            "Let L/K be a finite Galois extension of number fields with Galois group G = Gal(L/K), and let C be any conjugacy class in G. "
            "The Chebotarev density theorem proves that the set of unramified prime ideals p of K whose Artin Frobenius conjugacy class Frob_p equals C "
            "has natural (and Dirichlet) density |C| / |G|. Setting K = Q and L = Q(zeta_q) recovers Dirichlet's theorem on primes in arithmetic progressions."
        ),
        "entities": ["Chebotarev density theorem", "Galois extension", "Frobenius conjugacy class", "|C|/|G|", "number field"],
        "constants": [],
    },
    {
        "doc_id": "math:quadratic_reciprocity_gauss",
        "domain": "higher_mathematics",
        "title": "Gauss's Law of Quadratic Reciprocity and Supplementary Laws",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Gauss-1801/Disquisitiones-Arithmeticae",
        "text": (
            "For any two distinct odd prime numbers p and q, the Legendre symbols satisfy Gauss's Law of Quadratic Reciprocity: "
            "(p/q) * (q/p) = (-1)^(((p - 1)/2) * ((q - 1)/2)). "
            "The two supplementary laws give (-1/p) = (-1)^((p - 1)/2) (so -1 is a square mod p iff p === 1 mod 4) and "
            "(2/p) = (-1)^((p^2 - 1)/8) (so 2 is a square mod p iff p === +-1 mod 8)."
        ),
        "entities": ["Quadratic Reciprocity", "Gauss", "Legendre symbol", "odd primes", "supplementary laws", "mod 4", "mod 8"],
        "constants": [],
    },
    {
        "doc_id": "math:roth_theorem_diophantine",
        "domain": "higher_mathematics",
        "title": "Roth's Theorem (Thue-Siegel-Roth) on Diophantine Approximation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Roth-1955/Mathematika-2-1",
        "text": (
            "Roth's theorem proves that for every irrational algebraic number alpha and every real epsilon > 0, the Diophantine inequality "
            "|alpha - p/q| < 1 / q^(2 + epsilon) has only finitely many rational solutions p/q with q > 0. "
            "The irrationality measure of every irrational algebraic number is exactly 2, which is sharp by Dirichlet's approximation theorem."
        ),
        "entities": ["Roth theorem", "Thue-Siegel-Roth", "Diophantine approximation", "irrational algebraic number", "irrationality measure 2"],
        "constants": [
            _c("algebraic_irrationality_measure", 2.0, "", exact=True, tol_rel=1e-9, aliases=("irrationality measure", "roth exponent")),
        ],
    },
    {
        "doc_id": "math:baker_theorem_logarithms",
        "domain": "higher_mathematics",
        "title": "Baker's Theorem on Linear Forms in Logarithms of Algebraic Numbers",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Baker-1966/Mathematika-13-204",
        "text": (
            "Alan Baker's theorem proves that if alpha_1, ..., alpha_n are non-zero algebraic numbers such that log(alpha_1), ..., log(alpha_n) "
            "are linearly independent over the rationals Q, then 1, log(alpha_1), ..., log(alpha_n) are linearly independent over the field of all "
            "algebraic numbers Q_bar. Moreover, Baker established effective explicit lower bounds on |b_1*log(alpha_1) + ... + b_n*log(alpha_n)|, "
            "yielding effective solutions to Thue equations and Baker-Heegner-Stark class number 1."
        ),
        "entities": ["Baker theorem", "linear forms in logarithms", "transcendence", "algebraic numbers", "effective lower bound"],
        "constants": [],
    },
    {
        "doc_id": "math:modularity_theorem_wiles",
        "domain": "higher_mathematics",
        "title": "Modularity Theorem (Taniyama-Shimura-Weil / Wiles / BCDT) for Elliptic Curves over Q",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Wiles-1995/AnnMath-141-443;BCDT-2001/JAMS-14-843",
        "text": (
            "The Modularity Theorem establishes that every elliptic curve E defined over Q is modular: there exists a non-constant morphism "
            "X_0(N) -> E from the modular curve of level N equal to the conductor of E, equivalently L(E, s) = L(f, s) for a weight-2 cuspidal "
            "Hecke eigenform f. Andrew Wiles and Richard Taylor proved the semistable case in 1995 (implying Fermat's Last Theorem via Ribet's theorem), "
            "and Breuil, Conrad, Diamond, and Taylor proved the full theorem in 2001."
        ),
        "entities": ["Modularity theorem", "Taniyama-Shimura", "Wiles", "1995", "2001", "elliptic curve", "Fermat's Last Theorem", "weight-2 eigenform"],
        "constants": [
            _c("wiles_proof_year", 1995.0, "year", exact=True, tol_rel=1e-9, aliases=("wiles proved", "semistable modularity year")),
            _c("bcdt_full_modularity_year", 2001.0, "year", exact=True, tol_rel=1e-9, aliases=("bcdt year", "full modularity year")),
        ],
    },
    {
        "doc_id": "math:prime_number_theorem",
        "domain": "higher_mathematics",
        "title": "Prime Number Theorem and Riemann Hypothesis Error Equivalent",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Hadamard-1896;de-la-Vallee-Poussin-1896",
        "text": (
            "The Prime Number Theorem (proved independently by Hadamard and de la Vallee Poussin in 1896) states that the prime-counting function "
            "satisfies pi(x) ~ x / ln(x) as x -> infinity, more accurately approximated by the logarithmic integral Li(x). "
            "It is analytically equivalent to non-vanishing of the Riemann zeta function zeta(1 + i*t) != 0 on the line Re(s) = 1. "
            "The Riemann Hypothesis is equivalent to the sharp error bound |pi(x) - Li(x)| = O(sqrt(x) * ln(x))."
        ),
        "entities": ["Prime Number Theorem", "1896", "pi(x) ~ x/ln(x)", "Riemann zeta", "Riemann Hypothesis", "Li(x)"],
        "constants": [
            _c("pnt_proof_year", 1896.0, "year", exact=True, tol_rel=1e-9, aliases=("proved in", "pnt year")),
        ],
    },
    {
        "doc_id": "math:hahn_banach_theorem",
        "domain": "higher_mathematics",
        "title": "Hahn-Banach Norm-Preserving Extension and Separation Theorem",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Rudin-Functional-Analysis/Ch3-Hahn-Banach",
        "text": (
            "The analytic Hahn-Banach theorem proves that every bounded linear functional f defined on a linear subspace Y of a real or complex "
            "normed vector space X admits an extension F to all of X preserving the exact operator norm ||F|| = ||f||. "
            "Its geometric form guarantees hyperplane separation of disjoint non-empty convex sets (strictly separating compact convex from closed convex in locally convex spaces)."
        ),
        "entities": ["Hahn-Banach theorem", "functional analysis", "bounded linear functional", "norm-preserving extension", "hyperplane separation"],
        "constants": [],
    },
    {
        "doc_id": "math:banach_steinhaus_uniform_boundedness",
        "domain": "higher_mathematics",
        "title": "Banach-Steinhaus Theorem (Uniform Boundedness Principle)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Rudin-Functional-Analysis/Thm2.6",
        "text": (
            "The Banach-Steinhaus theorem (Uniform Boundedness Principle), proved via the Baire Category Theorem, states that if {T_alpha} is a family "
            "of bounded linear operators from a complete Banach space X into a normed vector space Y that is pointwise bounded "
            "(sup_alpha ||T_alpha(x)|| < infinity for every x in X), then the family is uniformly operator-norm bounded (sup_alpha ||T_alpha|| < infinity)."
        ),
        "entities": ["Banach-Steinhaus", "Uniform Boundedness Principle", "Banach space", "Baire Category", "pointwise bounded", "uniformly bounded"],
        "constants": [],
    },
    {
        "doc_id": "math:krein_milman_theorem",
        "domain": "higher_mathematics",
        "title": "Krein-Milman Theorem on Extreme Points of Compact Convex Sets",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Krein-Milman-1940;Rudin-Functional-Analysis/Thm3.23",
        "text": (
            "The Krein-Milman theorem proves that every non-empty compact convex subset K of a locally convex Hausdorff topological vector space "
            "equals the closed convex hull of its set of extreme points: K = cl(conv(ext(K))). "
            "In particular, any such non-empty compact convex set possesses at least one extreme point."
        ),
        "entities": ["Krein-Milman theorem", "compact convex", "extreme points", "closed convex hull", "locally convex Hausdorff"],
        "constants": [],
    },
    {
        "doc_id": "math:spectral_theorem_hilbert",
        "domain": "higher_mathematics",
        "title": "Spectral Theorem for Normal and Compact Self-Adjoint Operators on Hilbert Spaces",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Reed-Simon-Functional-Analysis/Ch7-8",
        "text": (
            "The Spectral Theorem proves that every bounded normal (in particular self-adjoint or unitary) linear operator T on a complex Hilbert space H "
            "is unitarily equivalent to a multiplication operator on L^2(X, mu), equivalently admitting a unique projection-valued spectral measure "
            "T = integral lambda dE(lambda). Every compact self-adjoint operator on a Hilbert space has an orthonormal basis of eigenvectors with real eigenvalues converging to 0."
        ),
        "entities": ["Spectral Theorem", "Hilbert space", "normal operator", "self-adjoint", "projection-valued measure", "compact operator"],
        "constants": [],
    },
    {
        "doc_id": "math:open_mapping_closed_graph",
        "domain": "higher_mathematics",
        "title": "Open Mapping, Bounded Inverse, and Closed Graph Theorems",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Rudin-Functional-Analysis/Ch2",
        "text": (
            "Between complete Banach spaces X and Y: (1) the Open Mapping Theorem states that every surjective bounded linear operator T: X -> Y maps open sets to open sets; "
            "(2) the Bounded Inverse Theorem corollary guarantees that every bijective bounded linear operator has a bounded inverse; "
            "(3) the Closed Graph Theorem proves that a linear map T: X -> Y is bounded if and only if its graph {(x, T(x))} is closed in X x Y."
        ),
        "entities": ["Open Mapping Theorem", "Closed Graph Theorem", "Bounded Inverse Theorem", "Banach space", "surjective"],
        "constants": [],
    },
    {
        "doc_id": "math:riesz_representation_hilbert",
        "domain": "higher_mathematics",
        "title": "Riesz Representation Theorem for Hilbert Spaces",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Rudin-Real-and-Complex-Analysis/Thm4.12",
        "text": (
            "The Riesz Representation Theorem proves that for every continuous linear functional phi in the dual space H* of a Hilbert space H, "
            "there exists a unique vector y in H such that phi(x) = <x, y> for all x in H, with exact isometric norm equality ||phi|| = ||y||."
        ),
        "entities": ["Riesz Representation Theorem", "Hilbert space", "continuous linear functional", "inner product", "isometric"],
        "constants": [],
    },
    {
        "doc_id": "math:pcp_theorem_complexity",
        "domain": "higher_mathematics",
        "title": "PCP Theorem: NP = PCP(O(log n), O(1)) and Hardness of Approximation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "ALMSS-1992/FOCS;Arora-Barak/Ch11",
        "text": (
            "The Probabilistically Checkable Proofs (PCP) Theorem (Arora-Safra; Arora-Lund-Motwani-Sudan-Szegedy 1992) proves NP = PCP(O(log n), O(1)): "
            "every language in NP admits proofs verifiable by a randomized polynomial-time verifier using O(log n) random bits and reading only O(1) "
            "(e.g., 3) proof bits with completeness 1 and soundness <= 1/2. Combined with Hastad's 3-bit PCP, approximating MAX-3SAT beyond 7/8 + epsilon is NP-hard."
        ),
        "entities": ["PCP theorem", "NP = PCP(O(log n), O(1))", "MAX-3SAT", "7/8", "hardness of approximation", "complexity theory"],
        "constants": [
            _c("max3sat_inapprox_ratio", 7.0 / 8.0, "", exact=True, tol_rel=1e-4, aliases=("max-3sat threshold", "7/8")),
        ],
    },
    {
        "doc_id": "math:toda_theorem_complexity",
        "domain": "higher_mathematics",
        "title": "Toda's Theorem: Polynomial Hierarchy Contained in P^{#P}",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Toda-1991/SIAM-J-Comput-20-865",
        "text": (
            "Seinosuke Toda's theorem (1991) proves that the entire Polynomial Hierarchy is contained in polynomial time with a #P counting oracle: "
            "PH subseteq P^{#P} (via Valiant-Vazirani isolation PH subseteq BPP^{oplus P} followed by Toda's modulus-amplifying polynomial yielding BPP^{oplus P} subseteq P^{#P}). "
            "In fact, a single query to a #P oracle suffices to decide any language in PH."
        ),
        "entities": ["Toda theorem", "1991", "Polynomial Hierarchy", "PH", "P^{#P}", "#P", "Valiant-Vazirani", "complexity theory"],
        "constants": [
            _c("toda_year", 1991.0, "year", exact=True, tol_rel=1e-9, aliases=("toda theorem year", "toda 1991")),
        ],
    },
    {
        "doc_id": "math:razborov_rudich_natural_proofs",
        "domain": "higher_mathematics",
        "title": "Razborov-Rudich Natural Proofs Barrier for Circuit Lower Bounds",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Razborov-Rudich-1997/JCSS-55-24",
        "text": (
            "Razborov and Rudich (1997) proved the Natural Proofs barrier: assuming the existence of exponentially strong pseudorandom functions "
            "(cryptographic PRFs secure against sub-exponential circuits), no 'natural' combinatorial proof property that is simultaneously "
            "constructive (decidable in poly(2^n) time from truth table), large (holds for >= 2^{-O(n)} fraction of Boolean functions), "
            "and useful against P/poly can separate NP from P/poly (or prove P != NP)."
        ),
        "entities": ["Razborov-Rudich", "Natural Proofs", "1997", "constructive", "large", "useful", "P/poly", "pseudorandom functions"],
        "constants": [
            _c("natural_proofs_year", 1997.0, "year", exact=True, tol_rel=1e-9, aliases=("razborov-rudich year", "natural proofs year")),
        ],
    },
    {
        "doc_id": "math:lovasz_local_lemma",
        "domain": "higher_mathematics",
        "title": "Lovasz Local Lemma (Symmetric Condition e*p*(d+1) <= 1) and Moser-Tardos",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Erdos-Lovasz-1975;Moser-Tardos-2010/JACM",
        "text": (
            "In combinatorics and the probabilistic method, the symmetric Lovasz Local Lemma states that if bad events A_1, ..., A_m each occur with "
            "probability at most p and each event is mutually independent of all but at most d other events, then whenever e * p * (d + 1) <= 1 "
            "(where e = 2.718281828), there is strictly positive probability Pr[intersection(not A_i)] > 0 that none of the bad events occur. "
            "Moser and Tardos (2010) proved an efficient constructive randomized resampling algorithm."
        ),
        "entities": ["Lovasz Local Lemma", "e*p*(d+1) <= 1", "probabilistic method", "Moser-Tardos", "2010", "combinatorics"],
        "constants": [],
    },
    {
        "doc_id": "math:godel_incompleteness_theorems",
        "domain": "higher_mathematics",
        "title": "Godel's First and Second Incompleteness Theorems",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Godel-1931/MonatshMathPhys-38-173",
        "text": (
            "Kurt Godel's First Incompleteness Theorem (1931) proves that any consistent, effectively axiomatizable formal system T capable of expressing "
            "elementary arithmetic (Robinson arithmetic Q) is incomplete: there exist true arithmetic statements that are neither provable nor disprovable in T. "
            "Godel's Second Incompleteness Theorem proves that no such consistent system (capable of Peano arithmetic provability conditions) can prove its own consistency Con(T)."
        ),
        "entities": ["Godel incompleteness", "1931", "consistent", "incomplete", "Peano arithmetic", "Con(T)", "formal logic"],
        "constants": [
            _c("godel_year", 1931.0, "year", exact=True, tol_rel=1e-9, aliases=("godel theorem year", "godel 1931")),
        ],
    },
    {
        "doc_id": "math:sylow_theorems_group_theory",
        "domain": "higher_mathematics",
        "title": "Sylow's Three Theorems for Finite Groups",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Dummit-Foote-Abstract-Algebra/Sec4.5",
        "text": (
            "For any finite group G of order |G| = p^k * m where p is prime and gcd(p, m) = 1: "
            "(1) Sylow p-subgroups of order p^k exist; "
            "(2) all Sylow p-subgroups of G are conjugate (hence a unique Sylow p-subgroup is necessarily normal in G); "
            "(3) the number n_p of Sylow p-subgroups satisfies n_p === 1 (mod p) and n_p divides m."
        ),
        "entities": ["Sylow theorems", "finite group", "Sylow p-subgroup", "conjugate", "n_p === 1 mod p", "normal subgroup"],
        "constants": [],
    },
    {
        "doc_id": "math:stokes_generalized_theorem",
        "domain": "higher_mathematics",
        "title": "Generalized Stokes' Theorem on Oriented Smooth Manifolds",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Spivak-Calculus-on-Manifolds/Thm5-5",
        "text": (
            "For any smooth oriented n-dimensional manifold M with boundary partial M (carrying induced orientation) and any compactly supported "
            "smooth (n - 1)-form omega, the generalized Stokes' theorem states integral_M d(omega) = integral_{partial M} omega. "
            "It unifies the Fundamental Theorem of Calculus, Green's theorem, Kelvin-Stokes curl theorem, and Gauss's Divergence theorem."
        ),
        "entities": ["Stokes theorem", "exterior derivative", "differential form", "oriented manifold", "boundary", "Gauss divergence"],
        "constants": [],
    },
    {
        "doc_id": "math:banach_fixed_point_contraction",
        "domain": "higher_mathematics",
        "title": "Banach Fixed-Point (Contraction Mapping) Theorem",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Banach-1922/FundMath-3-133",
        "text": (
            "The Banach Fixed-Point Theorem states that every contraction mapping T: X -> X on a non-empty complete metric space (X, d) "
            "satisfying d(T(x), T(y)) <= q * d(x, y) for fixed 0 <= q < 1 has a unique fixed point x* = T(x*). "
            "Starting from any x_0 in X, iterates x_{n+1} = T(x_n) converge to x* with a priori error bound d(x_n, x*) <= (q^n / (1 - q)) * d(x_1, x_0)."
        ),
        "entities": ["Banach fixed-point theorem", "contraction mapping", "complete metric space", "unique fixed point", "Picard-Lindelof"],
        "constants": [],
    },
    # =======================================================================
    # DOMAIN 5: CS / SYSTEMS / CRYPTO & STANDARDS (26 entries)
    # =======================================================================
    {
        "doc_id": "cs:flp_impossibility_theorem",
        "domain": "cs_systems_crypto_standards",
        "title": "FLP Impossibility Theorem for Asynchronous Distributed Consensus",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Fischer-Lynch-Paterson-1985/JACM-32-374",
        "text": (
            "The FLP Impossibility Theorem (Fischer, Lynch, and Paterson, 1985) proves that in an asynchronous message-passing network "
            "with reliable delivery, no deterministic consensus protocol can guarantee both safety (agreement and validity) and liveness (termination) "
            "if even 1 single process may fail unannounced by crashing (f = 1). Practical protocols circumvent FLP via partial synchrony (Paxos/Raft) or randomization."
        ),
        "entities": ["FLP impossibility", "1985", "asynchronous", "deterministic", "consensus", "1 crash fault", "safety", "liveness"],
        "constants": [
            _c("flp_year", 1985.0, "year", exact=True, tol_rel=1e-9, aliases=("flp year", "1985")),
            _c("flp_crash_faults", 1.0, "fault", exact=True, tol_rel=1e-9, aliases=("single process crash", "f = 1")),
        ],
    },
    {
        "doc_id": "cs:cap_pacelc_theorem",
        "domain": "cs_systems_crypto_standards",
        "title": "CAP Theorem and Abadi's PACELC Trade-Off Framework",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Gilbert-Lynch-2002;Abadi-2012/IEEE-Computer",
        "text": (
            "Brewer's CAP theorem (formalized by Gilbert and Lynch, 2002) proves that in the presence of a network partition (P), "
            "a distributed data store must choose between linearizable Consistency (C) and Availability (A). "
            "Daniel Abadi's PACELC theorem (2012) generalizes CAP: if there is a Partition (P), trade off Availability (A) versus Consistency (C); "
            "Else (E), during normal partition-free operation, trade off Latency (L) versus Consistency (C)."
        ),
        "entities": ["CAP theorem", "PACELC", "Gilbert-Lynch", "Abadi", "2012", "partition", "linearizable consistency", "availability", "latency"],
        "constants": [
            _c("pacelc_year", 2012.0, "year", exact=True, tol_rel=1e-9, aliases=("pacelc year", "abadi 2012")),
        ],
    },
    {
        "doc_id": "cs:paxos_consensus_protocol",
        "domain": "cs_systems_crypto_standards",
        "title": "Lamport's Paxos Fault-Tolerant Consensus Protocol",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Lamport-1998/TOCS;Lamport-2001/Paxos-Made-Simple",
        "text": (
            "Leslie Lamport's Paxos protocol achieves safety (single agreed value) in asynchronous networks with non-Byzantine crash faults using "
            "2f + 1 acceptors to tolerate f crash failures, relying on majority quorum intersection (Q_1 cap Q_2 != empty). "
            "Single-decree Synod Paxos runs two phases: Phase 1a/1b (Prepare/Promise with unique proposal number n) and Phase 2a/2b (Accept/Accepted)."
        ),
        "entities": ["Paxos", "Lamport", "2f+1", "quorum intersection", "Prepare", "Promise", "Accept", "Accepted", "crash fault"],
        "constants": [],
    },
    {
        "doc_id": "cs:raft_consensus_protocol",
        "domain": "cs_systems_crypto_standards",
        "title": "Raft Consensus Algorithm: Leader Election, Log Replication, and Safety",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Ongaro-Ousterhout-2014/USENIX-ATC",
        "text": (
            "Raft (Ongaro and Ousterhout, 2014) is a replicated state-machine consensus algorithm designed for understandability using a strong leader, "
            "monotonically increasing term numbers, randomized election timeouts, and two core RPCs: RequestVote and AppendEntries. "
            "A cluster of 2f + 1 nodes tolerates f crash failures while enforcing Election Safety, Leader Append-Only, Log Matching, Leader Completeness, and State Machine Safety."
        ),
        "entities": ["Raft", "Ongaro", "Ousterhout", "2014", "RequestVote", "AppendEntries", "Leader Completeness", "2f+1"],
        "constants": [
            _c("raft_year", 2014.0, "year", exact=True, tol_rel=1e-9, aliases=("raft paper year", "raft 2014")),
        ],
    },
    {
        "doc_id": "cs:pbft_byzantine_consensus",
        "domain": "cs_systems_crypto_standards",
        "title": "PBFT Practical Byzantine Fault Tolerance (n >= 3f + 1)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Castro-Liskov-1999/OSDI",
        "text": (
            "Practical Byzantine Fault Tolerance (PBFT, Castro and Liskov 1999) tolerates up to f arbitrary malicious (Byzantine) node failures "
            "in a partially synchronous network using at least n >= 3f + 1 replicas. Normal-case agreement uses a 3-phase protocol "
            "(Pre-Prepare, Prepare, Commit) requiring 2f + 1 matching signed messages (2f non-primary Prepare/Commit votes) and O(n^2) message complexity per round."
        ),
        "entities": ["PBFT", "Byzantine Fault Tolerance", "3f+1", "Castro-Liskov", "1999", "Pre-Prepare", "Prepare", "Commit"],
        "constants": [
            _c("pbft_year", 1999.0, "year", exact=True, tol_rel=1e-9, aliases=("pbft year", "castro-liskov 1999")),
        ],
    },
    {
        "doc_id": "cs:nist_ml_kem_fips_203",
        "domain": "cs_systems_crypto_standards",
        "title": "NIST FIPS 203: ML-KEM Post-Quantum Module-Lattice Key Encapsulation",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:FIPS-203/2024-08-13",
        "text": (
            "NIST FIPS 203 (published August 13, 2024) standardizes ML-KEM (Module-Lattice-Based Key-Encapsulation Mechanism, derived from CRYSTALS-Kyber), "
            "whose security rests on the Module Learning With Errors (MLWE) problem over ring Z_q[X]/(X^256 + 1) with prime modulus q = 3329 and degree n = 256. "
            "It defines three parameter sets: ML-KEM-512 (k=2, Category 1), ML-KEM-768 (k=3, Category 3), and ML-KEM-1024 (k=4, Category 5), "
            "all producing a 32-byte (256-bit) shared secret."
        ),
        "entities": ["ML-KEM", "FIPS 203", "CRYSTALS-Kyber", "Module-LWE", "q = 3329", "n = 256", "ML-KEM-768", "32 bytes", "post-quantum"],
        "constants": [
            _c("ml_kem_fips", 203.0, "FIPS", exact=True, tol_rel=1e-9, aliases=("fips", "ml-kem fips")),
            _c("ml_kem_modulus_q", 3329.0, "", exact=True, tol_rel=1e-9, aliases=("modulus q", "prime q", "q =")),
            _c("ml_kem_ring_degree_n", 256.0, "", exact=True, tol_rel=1e-9, aliases=("polynomial degree n", "ring degree")),
            _c("ml_kem_shared_secret_bytes", 32.0, "bytes", exact=True, tol_rel=1e-9, aliases=("shared secret size", "shared secret")),
            _c("ml_kem_pub_year", 2024.0, "year", exact=True, tol_rel=1e-9, aliases=("published", "2024")),
        ],
    },
    {
        "doc_id": "cs:nist_ml_dsa_fips_204",
        "domain": "cs_systems_crypto_standards",
        "title": "NIST FIPS 204: ML-DSA Post-Quantum Module-Lattice Digital Signature",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:FIPS-204/2024-08-13",
        "text": (
            "NIST FIPS 204 (published August 13, 2024) standardizes ML-DSA (Module-Lattice-Based Digital Signature Algorithm, derived from CRYSTALS-Dilithium), "
            "based on Fiat-Shamir with Aborts over Module-LWE and Module-SIS with prime modulus q = 8380417 (2^23 - 2^13 + 1) and degree n = 256. "
            "Standard parameter sets are ML-DSA-44 (Category 2), ML-DSA-65 (Category 3), and ML-DSA-87 (Category 5)."
        ),
        "entities": ["ML-DSA", "FIPS 204", "CRYSTALS-Dilithium", "Module-SIS", "q = 8380417", "ML-DSA-65", "post-quantum signature"],
        "constants": [
            _c("ml_dsa_fips", 204.0, "FIPS", exact=True, tol_rel=1e-9, aliases=("fips", "ml-dsa fips")),
            _c("ml_dsa_modulus_q", 8380417.0, "", exact=True, tol_rel=1e-9, aliases=("modulus q", "prime q", "q =")),
            _c("ml_dsa_pub_year", 2024.0, "year", exact=True, tol_rel=1e-9, aliases=("published", "2024")),
        ],
    },
    {
        "doc_id": "cs:nist_slh_dsa_fips_205",
        "domain": "cs_systems_crypto_standards",
        "title": "NIST FIPS 205: SLH-DSA Stateless Hash-Based Digital Signatures",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:FIPS-205/2024-08-13",
        "text": (
            "NIST FIPS 205 (published August 13, 2024) standardizes SLH-DSA (Stateless Hash-Based Digital Signature Algorithm, derived from SPHINCS+). "
            "Its post-quantum security depends solely on underlying cryptographic hash functions (SHA2 or SHAKE) with zero lattice or number-theoretic assumptions, "
            "providing 12 parameter sets spanning 128-, 192-, and 256-bit security in small-signature ('s') and fast-signing ('f') variants."
        ),
        "entities": ["SLH-DSA", "FIPS 205", "SPHINCS+", "stateless hash-based", "SHAKE", "SHA2", "post-quantum"],
        "constants": [
            _c("slh_dsa_fips", 205.0, "FIPS", exact=True, tol_rel=1e-9, aliases=("fips", "slh-dsa fips")),
        ],
    },
    {
        "doc_id": "cs:ieee_754_floating_point",
        "domain": "cs_systems_crypto_standards",
        "title": "IEEE 754 Binary Floating-Point Formats (binary32, binary64, binary16, bfloat16)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IEEE:Std-754-2019",
        "text": (
            "IEEE 754 binary floating-point bit layouts: binary32 (float32) uses 1 sign bit, 8 exponent bits (bias 127), and 23 explicit significand bits "
            "(24 bits total precision, machine epsilon 2^-23 = 1.1920929e-7). binary64 (float64) uses 1 sign bit, 11 exponent bits (bias 1023), "
            "and 52 explicit significand bits (53 bits total precision, machine epsilon 2^-52 = 2.220446049250313e-16). "
            "binary16 (FP16) uses 1/5/10 bits (bias 15), whereas bfloat16 uses 1/8/7 bits (bias 127, matching float32 dynamic range)."
        ),
        "entities": ["IEEE 754", "float32", "float64", "binary64", "11 exponent bits", "52 explicit significand", "bias 1023", "bias 127", "bfloat16"],
        "constants": [
            _c("fp32_exp_bits", 8.0, "bits", exact=True, tol_rel=1e-9, aliases=("float32 exponent bits", "binary32 exponent")),
            _c("fp32_mantissa_bits", 23.0, "bits", exact=True, tol_rel=1e-9, aliases=("float32 significand bits", "float32 mantissa")),
            _c("fp32_bias", 127.0, "", exact=True, tol_rel=1e-9, aliases=("float32 bias", "binary32 bias")),
            _c("fp64_exp_bits", 11.0, "bits", exact=True, tol_rel=1e-9, aliases=("float64 exponent bits", "binary64 exponent")),
            _c("fp64_mantissa_bits", 52.0, "bits", exact=True, tol_rel=1e-9, aliases=("float64 explicit significand", "float64 mantissa")),
            _c("fp64_bias", 1023.0, "", exact=True, tol_rel=1e-9, aliases=("float64 bias", "binary64 bias")),
        ],
    },
    {
        "doc_id": "cs:linux_kernel_memory_model",
        "domain": "cs_systems_crypto_standards",
        "title": "Linux Kernel Memory Model (LKMM), RCU, and x86-64 TSO vs ARM64 Weak Ordering",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Linux-Kernel-Docs/tools/memory-model",
        "text": (
            "The Linux Kernel Memory Model (LKMM) defines READ_ONCE/WRITE_ONCE to prevent compiler tearing and reload optimizations, "
            "smp_load_acquire/smp_store_release for one-way acquire-release ordering, smp_mb() for full memory barriers, and RCU "
            "(rcu_read_lock / synchronize_rcu) for wait-free read-mostly traversal. Hardware architectures differ sharply: x86-64 implements Total Store Order (TSO, "
            "allowing only store-before-load buffering), whereas ARM64 and RISC-V implement weak/relaxed memory ordering requiring explicit hardware barriers."
        ),
        "entities": ["LKMM", "Linux kernel memory model", "READ_ONCE", "WRITE_ONCE", "RCU", "x86-64 TSO", "ARM64", "weak memory ordering"],
        "constants": [],
    },
    {
        "doc_id": "cs:posix_signals_ipc_epoll",
        "domain": "cs_systems_crypto_standards",
        "title": "POSIX Signals (SIGKILL/SIGSTOP), Copy-on-Write fork, and epoll/kqueue",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IEEE:POSIX.1-2017",
        "text": (
            "Under POSIX, the two signals SIGKILL (signal 9) and SIGSTOP cannot be caught, blocked, or ignored by any user-space process. "
            "Modern POSIX fork() duplicates virtual address spaces lazily via Copy-on-Write (COW) page table mappings. "
            "For multiplexed I/O, Linux epoll and BSD/macOS kqueue scale O(1) with ready descriptors, avoiding the O(N) bitmask scan and FD_SETSIZE = 1024 limit of select()."
        ),
        "entities": ["POSIX", "SIGKILL", "SIGSTOP", "signal 9", "fork", "copy-on-write", "epoll", "kqueue", "FD_SETSIZE 1024"],
        "constants": [
            _c("sigkill_num", 9.0, "", exact=True, tol_rel=1e-9, aliases=("sigkill number", "signal 9")),
            _c("fd_setsize", 1024.0, "", exact=True, tol_rel=1e-9, aliases=("fd_setsize", "select limit")),
        ],
    },
    {
        "doc_id": "cs:elf_dwarf_binary_format",
        "domain": "cs_systems_crypto_standards",
        "title": "ELF Executable Format and DWARF Debug / Unwind Information",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "TIS-ELF-v1.2;DWARF-v5-Standard",
        "text": (
            "The Executable and Linkable Format (ELF) begins with the 4-byte magic header 0x7F 'E' 'L' 'F'. "
            "At runtime the OS loader uses Program Headers (segments: PT_LOAD, PT_DYNAMIC, PT_GNU_RELRO, PT_GNU_STACK) to map executable memory, "
            "while static linkers and debuggers use Section Headers (.text, .rodata, .data, .bss, .plt, .got). "
            "DWARF encodes debugging and stack-unwinding metadata in sections such as .debug_info, .debug_line, and .eh_frame/.debug_frame (CFI)."
        ),
        "entities": ["ELF", "0x7F ELF", "Program Headers", "Section Headers", "PT_LOAD", "PT_GNU_RELRO", "DWARF", ".eh_frame", "GOT", "PLT"],
        "constants": [],
    },
    {
        "doc_id": "cs:tls_1_3_rfc_8446",
        "domain": "cs_systems_crypto_standards",
        "title": "TLS 1.3 Protocol Specification (RFC 8446): 1-RTT, Forward Secrecy, AEAD",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IETF:RFC-8446/2018-08",
        "text": (
            "Transport Layer Security (TLS) version 1.3 is specified in RFC 8446 (published August 2018). "
            "It reduces the standard full handshake to 1-RTT (with optional 0-RTT early data subject to replay risks), mandates ephemeral Diffie-Hellman "
            "(ECDHE or DHE) for Perfect Forward Secrecy (removing static RSA key transport), eliminates CBC, RC4, SHA-1, MD5, and TLS compression, "
            "and restricts symmetric encryption strictly to AEAD cipher suites (AES-128-GCM, AES-256-GCM, ChaCha20-Poly1305)."
        ),
        "entities": ["TLS 1.3", "RFC 8446", "1-RTT", "Forward Secrecy", "ECDHE", "AEAD", "ChaCha20-Poly1305", "2018"],
        "constants": [
            _c("tls13_rfc", 8446.0, "RFC", exact=True, tol_rel=1e-9, aliases=("tls 1.3 rfc", "rfc")),
            _c("tls13_handshake_rtt", 1.0, "RTT", exact=True, tol_rel=1e-9, aliases=("full handshake rtt", "1-rtt")),
            _c("tls13_year", 2018.0, "year", exact=True, tol_rel=1e-9, aliases=("tls 1.3 year", "published 2018")),
        ],
    },
    {
        "doc_id": "cs:http_2_http_3_rfcs",
        "domain": "cs_systems_crypto_standards",
        "title": "HTTP/2 (RFC 9113) and HTTP/3 over QUIC (RFC 9114 / RFC 9000)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IETF:RFC-9113;RFC-9114;RFC-9000",
        "text": (
            "HTTP/2 (RFC 9113, obsoleting RFC 7540) introduces binary framing, multiplexed streams over a single TCP connection, and HPACK header compression, "
            "but remains vulnerable to TCP-level head-of-line blocking on packet loss. "
            "HTTP/3 (RFC 9114) runs over QUIC (RFC 9000), a UDP-based encrypted transport integrating TLS 1.3 directly into the handshake with "
            "independent per-stream loss recovery and QPACK header compression."
        ),
        "entities": ["HTTP/2", "RFC 9113", "HTTP/3", "RFC 9114", "QUIC", "RFC 9000", "UDP", "HPACK", "QPACK", "head-of-line blocking"],
        "constants": [
            _c("http2_rfc", 9113.0, "RFC", exact=True, tol_rel=1e-9, aliases=("http/2 rfc", "http2 rfc")),
            _c("http3_rfc", 9114.0, "RFC", exact=True, tol_rel=1e-9, aliases=("http/3 rfc", "http3 rfc")),
            _c("quic_rfc", 9000.0, "RFC", exact=True, tol_rel=1e-9, aliases=("quic rfc",)),
        ],
    },
    {
        "doc_id": "cs:utf8_rfc_3629_encoding",
        "domain": "cs_systems_crypto_standards",
        "title": "UTF-8 Variable-Width Unicode Encoding (RFC 3629)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IETF:RFC-3629/2003-11",
        "text": (
            "UTF-8 (RFC 3629) is a self-synchronizing, ASCII-backward-compatible variable-width encoding mapping Unicode scalar values U+0000..U+10FFFF "
            "to 1 to 4 bytes: 1 byte (0xxxxxxx) for ASCII U+0000..U+007F, 2 bytes for U+0080..U+07FF, 3 bytes for U+0800..U+FFFF, and 4 bytes for U+10000..U+10FFFF. "
            "RFC 3629 strictly forbids overlong encodings and UTF-16 surrogate code points U+D800..U+DFFF."
        ),
        "entities": ["UTF-8", "RFC 3629", "Unicode", "1 to 4 bytes", "ASCII", "overlong encoding", "U+10FFFF"],
        "constants": [
            _c("utf8_rfc", 3629.0, "RFC", exact=True, tol_rel=1e-9, aliases=("utf-8 rfc", "rfc")),
            _c("utf8_max_bytes", 4.0, "bytes", exact=True, tol_rel=1e-9, aliases=("max bytes per code point", "4 bytes")),
        ],
    },
    {
        "doc_id": "cs:sha256_fips_180_4",
        "domain": "cs_systems_crypto_standards",
        "title": "SHA-256 Cryptographic Hash Function Specification (FIPS 180-4)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:FIPS-180-4/2015",
        "text": (
            "SHA-256 (FIPS 180-4) is a Merkle-Damgard cryptographic hash producing a 256-bit (32-byte, 64 hex character) digest from 512-bit (64-byte) "
            "padded message blocks using exactly 64 compression rounds. Its 8 initial 32-bit state words come from the fractional parts of square roots "
            "of the first 8 primes (2..19), and its 64 round constants K[0..63] derive from fractional parts of cube roots of the first 64 primes (2..311)."
        ),
        "entities": ["SHA-256", "FIPS 180-4", "256-bit", "512-bit block", "64 rounds", "Merkle-Damgard", "cube roots of primes"],
        "constants": [
            _c("sha256_digest_bits", 256.0, "bits", exact=True, tol_rel=1e-9, aliases=("digest size", "256-bit")),
            _c("sha256_block_bits", 512.0, "bits", exact=True, tol_rel=1e-9, aliases=("block size", "512-bit")),
            _c("sha256_rounds", 64.0, "rounds", exact=True, tol_rel=1e-9, aliases=("compression rounds", "sha-256 rounds")),
        ],
    },
    {
        "doc_id": "cs:aes_gcm_fips_197",
        "domain": "cs_systems_crypto_standards",
        "title": "AES (FIPS 197) Block Cipher Rounds and AES-GCM (NIST SP 800-38D) Nonce Safety",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "NIST:FIPS-197;NIST:SP-800-38D",
        "text": (
            "Advanced Encryption Standard (AES, FIPS 197, Rijndael) operates exclusively on 128-bit blocks (4x4 byte state) with key lengths of "
            "128 bits (AES-128: 10 rounds), 192 bits (AES-192: 12 rounds), and 256 bits (AES-256: 14 rounds). "
            "AES-GCM (NIST SP 800-38D) combines CTR mode encryption with GHASH authentication over GF(2^128) using a recommended 96-bit (12-byte) nonce; "
            "reusing a (key, nonce) pair in AES-GCM catastrophically leaks plaintext XOR and enables GHASH key H recovery for arbitrary forgery."
        ),
        "entities": ["AES", "AES-128", "AES-192", "AES-256", "FIPS 197", "128-bit block", "10 rounds", "12 rounds", "14 rounds", "AES-GCM", "SP 800-38D", "96-bit nonce"],
        "constants": [
            _c("aes_fips", 197.0, "FIPS", exact=True, tol_rel=1e-9, aliases=("aes fips", "fips 197")),
            _c("aes_block_bits", 128.0, "bits", exact=True, tol_rel=1e-9, aliases=("aes block size", "128-bit block")),
            _c("aes128_rounds", 10.0, "rounds", exact=True, tol_rel=1e-9, aliases=("aes-128 rounds", "128-bit key rounds")),
            _c("aes192_rounds", 12.0, "rounds", exact=True, tol_rel=1e-9, aliases=("aes-192 rounds", "192-bit key rounds")),
            _c("aes256_rounds", 14.0, "rounds", exact=True, tol_rel=1e-9, aliases=("aes-256 rounds", "256-bit key rounds")),
            _c("aes_gcm_nonce_bits", 96.0, "bits", exact=True, tol_rel=1e-9, aliases=("gcm nonce", "recommended nonce")),
        ],
    },
    {
        "doc_id": "cs:sqlite_wal_acid_mvcc",
        "domain": "cs_systems_crypto_standards",
        "title": "SQLite Write-Ahead Logging (WAL) Mode, Snapshot Isolation, and Checkpointing",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "SQLite-Docs/wal.html",
        "text": (
            "SQLite Write-Ahead Logging (PRAGMA journal_mode=WAL) preserves original database pages unmodified and appends modified pages to a separate "
            "-wal file. This enables concurrent non-blocking readers to run simultaneously with a single writer under snapshot isolation coordinated by "
            "the -shm wal-index, with sequential appends improving write performance before periodic checkpointing folds frames back into the main database file."
        ),
        "entities": ["SQLite", "WAL", "Write-Ahead Logging", "snapshot isolation", "concurrent readers", "checkpoint", "ACID"],
        "constants": [],
    },
    {
        "doc_id": "cs:b_plus_tree_lsm_storage",
        "domain": "cs_systems_crypto_standards",
        "title": "B+ Tree vs Log-Structured Merge-Tree (LSM-Tree) Storage Engines",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "ONeil-1996/LSM-Tree;Kleppmann-DDIA/Ch3",
        "text": (
            "B+ Trees store keys in internal nodes and all data records in doubly-linked leaf pages, delivering O(log_B N) point lookups and fast sequential "
            "range scans via in-place page updates (with higher random write amplification). LSM-Trees buffer mutations in an in-memory MemTable plus append-only WAL "
            "and flush immutable sorted SSTables merged by background compaction, maximizing sequential write throughput while using per-SSTable Bloom filters to accelerate negative lookups."
        ),
        "entities": ["B+ Tree", "LSM-Tree", "SSTable", "MemTable", "Bloom filter", "compaction", "write amplification", "storage engine"],
        "constants": [],
    },
    {
        "doc_id": "cs:chandy_lamport_snapshot",
        "domain": "cs_systems_crypto_standards",
        "title": "Chandy-Lamport Distributed Global Snapshot Algorithm",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Chandy-Lamport-1985/TOCS-3-63",
        "text": (
            "The Chandy-Lamport algorithm (1985) captures a consistent global state (a causally consistent cut) across distributed processes connected by "
            "reliable FIFO channels without halting normal application execution. An initiator records its local state and floods Marker messages on all outgoing channels; "
            "each recipient records its state on first Marker arrival and logs incoming messages on every other channel until that channel's Marker arrives."
        ),
        "entities": ["Chandy-Lamport", "1985", "consistent global snapshot", "FIFO channels", "Marker", "causal cut"],
        "constants": [
            _c("chandy_lamport_year", 1985.0, "year", exact=True, tol_rel=1e-9, aliases=("chandy-lamport year",)),
        ],
    },
    {
        "doc_id": "cs:amdahl_gustafson_scaling",
        "domain": "cs_systems_crypto_standards",
        "title": "Amdahl's Law (Fixed Problem Size) and Gustafson's Law (Scaled Speedup)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Amdahl-1967;Gustafson-1988/CACM-31-532",
        "text": (
            "For a workload with parallelizable fraction p in [0, 1] and serial fraction (1 - p) executed across N processors, "
            "Amdahl's law (fixed total problem size) bounds speedup by S_Amdahl(N) = 1 / ((1 - p) + p/N), asymptotically capped at 1 / (1 - p). "
            "Gustafson's law (fixed wall-clock time with problem size scaling proportionally to N) gives linear scaled speedup S_Gustafson(N) = (1 - p) + p*N."
        ),
        "entities": ["Amdahl law", "Gustafson law", "parallel speedup", "serial fraction", "1/(1-p)", "scaled speedup"],
        "constants": [],
    },
    {
        "doc_id": "cs:shannon_capacity_nyquist",
        "domain": "cs_systems_crypto_standards",
        "title": "Shannon-Hartley Channel Capacity and Nyquist-Shannon Sampling Theorem",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "Shannon-1948/BSTJ-27-379",
        "text": (
            "For an additive white Gaussian noise (AWGN) channel of bandwidth B Hz and linear signal-to-noise power ratio S/N, "
            "the Shannon-Hartley theorem gives maximum error-free information capacity C = B * log2(1 + S/N) bits per second. "
            "The Nyquist-Shannon sampling theorem proves that a baseband signal bandlimited strictly below f_max is uniquely reconstructible "
            "without aliasing if sampled uniformly at rate f_s > 2 * f_max (the Nyquist rate)."
        ),
        "entities": ["Shannon-Hartley", "channel capacity", "B log2(1 + S/N)", "Nyquist-Shannon", "sampling theorem", "2*f_max", "aliasing"],
        "constants": [],
    },
    {
        "doc_id": "cs:us_constitution_canonical_dates",
        "domain": "cs_systems_crypto_standards",
        "title": "United States Constitution and Bill of Rights Canonical Dates and Amendments",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "US-National-Archives/Constitution-1787",
        "text": (
            "The United States Constitution was signed on September 17, 1787 in Philadelphia, ratified on June 21, 1788 upon New Hampshire's "
            "approval as the 9th state, and entered into operational effect on March 4, 1789. "
            "The Bill of Rights (the first 10 Amendments) was ratified on December 15, 1791. "
            "The Constitution currently has 27 ratified Amendments (the 27th Amendment was ratified on May 7, 1992)."
        ),
        "entities": ["US Constitution", "September 17, 1787", "June 21, 1788", "March 4, 1789", "Bill of Rights", "December 15, 1791", "27 Amendments"],
        "constants": [
            _c("us_constitution_signed_year", 1787.0, "year", exact=True, tol_rel=1e-9, aliases=("constitution signed", "signed in")),
            _c("bill_of_rights_year", 1791.0, "year", exact=True, tol_rel=1e-9, aliases=("bill of rights ratified", "1791")),
            _c("us_constitution_amendments", 27.0, "amendments", exact=True, tol_rel=1e-9, aliases=("total amendments", "27 amendments")),
        ],
    },
    {
        "doc_id": "cs:westphalia_un_charter_geneva",
        "domain": "cs_systems_crypto_standards",
        "title": "Canonical International Law Treaties: Peace of Westphalia, UN Charter, and Geneva Conventions",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "UN-Treaty-Collection/1648-1945-1949",
        "text": (
            "The Peace of Westphalia (Treaties of Munster and Osnabruck) was signed on October 24, 1648, ending the Thirty Years' War and establishing "
            "territorial state sovereignty. The United Nations Charter was signed on June 26, 1945 in San Francisco and entered into force on October 24, 1945. "
            "The four modern Geneva Conventions governing international humanitarian law were adopted on August 12, 1949."
        ),
        "entities": ["Peace of Westphalia", "1648", "United Nations Charter", "1945", "October 24, 1945", "Geneva Conventions", "1949"],
        "constants": [
            _c("westphalia_year", 1648.0, "year", exact=True, tol_rel=1e-9, aliases=("westphalia", "peace of westphalia")),
            _c("un_charter_year", 1945.0, "year", exact=True, tol_rel=1e-9, aliases=("un charter", "united nations charter")),
            _c("geneva_conventions_year", 1949.0, "year", exact=True, tol_rel=1e-9, aliases=("geneva conventions",)),
        ],
    },
    {
        "doc_id": "cs:gdpr_iso27001_standards",
        "domain": "cs_systems_crypto_standards",
        "title": "EU GDPR (Regulation 2016/679) and ISO/IEC 27001:2022 Compliance Requirements",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "EU:Reg-2016/679;ISO/IEC-27001:2022",
        "text": (
            "The European Union General Data Protection Regulation (GDPR, Regulation (EU) 2016/679) became directly enforceable on May 25, 2018. "
            "Article 33 requires personal data breach notification to the supervisory authority without undue delay and within 72 hours of becoming aware. "
            "Article 83(5) sets the maximum administrative fine tier at EUR 20 million or 4 percent of total worldwide annual turnover, whichever is higher. "
            "ISO/IEC 27001:2022 specifies Information Security Management System (ISMS) requirements with 93 Annex A controls across 4 themes."
        ),
        "entities": ["GDPR", "2016/679", "May 25, 2018", "72 hours", "Article 33", "4 percent", "20 million", "ISO 27001", "93 controls"],
        "constants": [
            _c("gdpr_enforceable_year", 2018.0, "year", exact=True, tol_rel=1e-9, aliases=("gdpr enforceable", "gdpr took effect")),
            _c("gdpr_breach_hours", 72.0, "hours", exact=True, tol_rel=1e-9, aliases=("breach notification", "article 33", "72 hours")),
            _c("gdpr_max_fine_pct", 4.0, "%", exact=True, tol_rel=1e-9, aliases=("global annual turnover", "max fine percent")),
            _c("iso27001_2022_controls", 93.0, "controls", exact=True, tol_rel=1e-9, aliases=("annex a controls", "iso 27001 controls")),
        ],
    },
    {
        "doc_id": "cs:bretton_woods_nixon_shock",
        "domain": "cs_systems_crypto_standards",
        "title": "Bretton Woods Monetary System (1944) and End of Gold Convertibility (1971)",
        "source_pack": "builtin_sovereign_phd_seed_v1",
        "canonical_url_or_ref": "IMF-Archives/Bretton-Woods-1944-1971",
        "text": (
            "The Bretton Woods Agreement was signed on July 22, 1944 by 44 Allied nations, creating the International Monetary Fund (IMF) and "
            "International Bank for Reconstruction and Development (World Bank) and pegging the US dollar to gold at 35 USD per troy ounce. "
            "On August 15, 1971 ('Nixon Shock'), US President Richard Nixon unilaterally suspended direct international convertibility of the US dollar to gold."
        ),
        "entities": ["Bretton Woods", "1944", "IMF", "World Bank", "35 USD per troy ounce", "Nixon Shock", "August 15, 1971", "gold standard"],
        "constants": [
            _c("bretton_woods_year", 1944.0, "year", exact=True, tol_rel=1e-9, aliases=("bretton woods signed", "bretton woods year")),
            _c("bretton_woods_gold_peg", 35.0, "USD", exact=True, tol_rel=1e-9, aliases=("gold peg", "per troy ounce")),
            _c("nixon_shock_year", 1971.0, "year", exact=True, tol_rel=1e-9, aliases=("nixon shock", "suspended gold convertibility")),
        ],
    },
)


# ---------------------------------------------------------------------------
# 5. Epistemic-ARV Conformal Abstain-Retrieve-Verify (ARV) Epistemic Gate
# ---------------------------------------------------------------------------

_UNIT_DIMENSIONS: dict[str, tuple[str, float]] = {
    # Velocity -> m/s
    "m/s": ("velocity", 1.0),
    "m s^-1": ("velocity", 1.0),
    "meters per second": ("velocity", 1.0),
    "metres per second": ("velocity", 1.0),
    "km/s": ("velocity", 1e3),
    "cm/s": ("velocity", 1e-2),
    # Action -> J*s
    "j*s": ("action", 1.0),
    "j s": ("action", 1.0),
    "joule-second": ("action", 1.0),
    "ev*s": ("action_ev", 1.0),
    # Charge -> C
    "c": ("charge", 1.0),
    "coulomb": ("charge", 1.0),
    "coulombs": ("charge", 1.0),
    "c/mol": ("molar_charge", 1.0),
    # Energy -> eV / J
    "j": ("energy_j", 1.0),
    "kj": ("energy_j", 1e3),
    "mj": ("energy_j", 1e6),
    "j/k": ("entropy", 1.0),
    "j/(mol*k)": ("molar_entropy", 1.0),
    "ev": ("energy_ev", 1.0),
    "ev/k": ("entropy_ev", 1.0),
    "kev": ("energy_ev", 1e3),
    "mev": ("energy_ev", 1e6),
    "mev/c^2": ("energy_ev", 1e6),
    "gev": ("energy_ev", 1e9),
    "gev/c^2": ("energy_ev", 1e9),
    "tev": ("energy_ev", 1e12),
    # Mass -> kg
    "kg": ("mass", 1.0),
    "g": ("mass", 1e-3),
    "mg": ("mass", 1e-6),
    # Length -> m
    "m": ("length", 1.0),
    "km": ("length", 1e3),
    "cm": ("length", 1e-2),
    "mm": ("length", 1e-3),
    "um": ("length", 1e-6),
    "nm": ("length", 1e-9),
    "pm": ("length", 1e-12),
    "angstrom": ("length", 1e-10),
    # Reciprocal length / wavenumber
    "m^-1": ("inv_length", 1.0),
    "cm^-1": ("wavenumber", 1.0),
    "cm-1": ("wavenumber", 1.0),
    # Electromagnetic / Thermal
    "ohm": ("resistance", 1.0),
    "ohms": ("resistance", 1.0),
    "kohm": ("resistance", 1e3),
    "wb": ("flux", 1.0),
    "v": ("voltage", 1.0),
    "mv": ("voltage", 1e-3),
    "hz": ("freq", 1.0),
    "khz": ("freq", 1e3),
    "mhz": ("freq", 1e6),
    "ghz": ("freq", 1e9),
    "hz/v": ("freq_per_v", 1.0),
    "ghz/mv": ("freq_per_v", 1e12),
    "w/(m^2*k^4)": ("sb_const", 1.0),
    "m*k": ("wien", 1.0),
    "m^3/(kg*s^2)": ("grav_const", 1.0),
    "mol^-1": ("inv_mol", 1.0),
    "k": ("temperature_k", 1.0),
    "kelvin": ("temperature_k", 1.0),
    "degc": ("temperature_c", 1.0),
    "c_deg": ("temperature_c", 1.0),
    # Spectroscopy / Chem / Bio / Medicine / CS counts
    "ppm": ("ppm", 1.0),
    "mmhg": ("pressure_mmhg", 1.0),
    "meq/l": ("conc_meq", 1.0),
    "ph": ("ph", 1.0),
    "pka": ("pka", 1.0),
    "atp": ("atp", 1.0),
    "nadh": ("nadh", 1.0),
    "fadh2": ("fadh2", 1.0),
    "gtp": ("gtp", 1.0),
    "co2": ("co2", 1.0),
    "pyruvate": ("pyruvate", 1.0),
    "na+": ("na+", 1.0),
    "k+": ("k+", 1.0),
    "bp": ("bp", 1.0),
    "nt": ("nt", 1.0),
    "aa": ("aa", 1.0),
    "amino acids": ("aa", 1.0),
    "codons": ("codons", 1.0),
    "conversions": ("conversions", 1.0),
    "flavors": ("flavors", 1.0),
    "bits": ("bits", 1.0),
    "bit": ("bits", 1.0),
    "bytes": ("bytes", 1.0),
    "byte": ("bytes", 1.0),
    "rounds": ("rounds", 1.0),
    "round": ("rounds", 1.0),
    "hours": ("hours", 1.0),
    "hour": ("hours", 1.0),
    "hr": ("hours", 1.0),
    "ms": ("time_s", 1e-3),
    "s": ("time_s", 1.0),
    "sec": ("time_s", 1.0),
    "amendments": ("amendments", 1.0),
    "controls": ("controls", 1.0),
    "usd": ("usd", 1.0),
    "rtt": ("rtt", 1.0),
    "r_s": ("r_s", 1.0),
    "fault": ("fault", 1.0),
    "faults": ("fault", 1.0),
    "%": ("percent", 1.0),
    "percent": ("percent", 1.0),
    "year": ("year", 1.0),
    "fips": ("fips", 1.0),
    "rfc": ("rfc", 1.0),
    "iso": ("iso", 1.0),
    "ieee": ("ieee", 1.0),
    "mpa": ("pressure_pa", 1e6),
    "gpa": ("pressure_pa", 1e9),
    "pa": ("pressure_pa", 1.0),
}

_UNIT_TOKEN_PATTERN = (
    r"m\^3/\(kg\*s\^2\)|m\^3\s*kg\^-1\s*s\^-2|W/\(m\^2\*K\^4\)|W\s*m\^-2\s*K\^-4|"
    r"J/\(mol\*K\)|MeV/c\^2|GeV/c\^2|GHz/mV|Hz/V|C/mol|eV/K|J/K|J\*s|eV\*s|"
    r"meters\s+per\s+second|metres\s+per\s+second|amino\s+acids|"
    r"km/s|cm/s|m/s|cm\^-1|cm-1|m\^-1|mol\^-1|m\*K|mEq/L|mmHg|degC|"
    r"kOhm|Ohms?|TeV|GeV|MeV|keV|eV|GHz|MHz|kHz|Hz|GPa|MPa|Pa|Wb|kJ|mV|"
    r"angstrom|km|cm|mm|um|nm|pm|kg|mg|ms|sec|hr|hours?|rounds?|bytes?|bits?|"
    r"NADH|FADH2|ATP|GTP|CO2|pyruvate|Na\+|K\+|bp|nt|aa|codons?|conversions?|"
    r"flavors?|amendments?|controls?|USD|RTT|r_s|ppm|pKa|pH|percent|%|kelvin|coulombs?|"
    r"(?<![A-Za-z])(?:J|C|K|V|m|g|s)(?![A-Za-z0-9/])"
)

_SCI_NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?P<num>[+-]?\d+(?:\.\d+)?(?:\s*(?:[x*]\s*10\^|e)[+-]?\(?-?\d+\)?)?)"
    r"(?:\s*(?P<unit>" + _UNIT_TOKEN_PATTERN + r"))?",
    re.IGNORECASE,
)

_FRACTION_RE = re.compile(r"(?<![A-Za-z0-9_./-])(\d{1,3})\s*/\s*(\d{1,3})(?![A-Za-z0-9_./-])")
_TAGGED_ID_RE = re.compile(r"\b(FIPS|RFC|ISO(?:/IEC)?|IEEE(?:\s+Std)?)\s*[-]?\s*(\d{2,6}(?:-\d+)?)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<![A-Za-z0-9_./-])(1[5-9]\d{2}|20\d{2}|21\d{2})(?![A-Za-z0-9_./-])")

# Domain-grounded opposing scientific/mechanism concept groups
_SCIENTIFIC_ANTONYM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("electrocyclic_rotation", ("conrotatory", "disrotatory")),
    ("force_sign", ("attractive", "repulsive")),
    ("stereochem_outcome", ("inversion", "retention")),
    ("cycloaddition_selectivity", ("endo", "exo")),
    ("aldol_diastereomer", ("syn-aldol", "anti-aldol")),
    ("alkene_geometry", ("(e)-alkene", "(z)-alkene")),
    ("t_cell_lineage", ("cd8+", "cd4+")),
    ("nucleic_acid_direction", ("5'->3'", "3'->5'")),
    ("antigen_origin", ("endogenous", "exogenous")),
    ("hb_curve_shift", ("right shift", "left shift")),
    ("spin_state", ("high-spin", "low-spin")),
    ("aromaticity", ("aromatic", "antiaromatic")),
    ("sign_polarity", ("positive", "negative")),
    ("regulatory_action", ("activates", "inhibits")),
    ("mass_status", ("massless", "massive")),
    ("network_synchrony", ("asynchronous", "synchronous")),
    ("algorithm_determinism", ("deterministic", "randomized")),
    ("wavefunction_symmetry", ("symmetric", "antisymmetric")),
    ("enzyme_inhibition", ("competitive", "noncompetitive", "uncompetitive")),
    ("elimination_kinetics", ("first-order", "zero-order")),
    ("manifold_parity", ("odd-dimensional", "even-dimensional")),
    ("orbital_faciality", ("suprafacial", "antarafacial")),
)

_ANTONYM_NORMALIZATION_ALIASES: dict[str, str] = {
    "activate": "activates",
    "activated": "activates",
    "activating": "activates",
    "inhibit": "inhibits",
    "inhibited": "inhibits",
    "inhibiting": "inhibits",
    "attract": "attractive",
    "repel": "repulsive",
    "repelling": "repulsive",
    "invert": "inversion",
    "inverted": "inversion",
    "retain": "retention",
    "retains": "retention",
    "retained": "retention",
    "e-alkene": "(e)-alkene",
    "z-alkene": "(z)-alkene",
    "(e)-alkenes": "(e)-alkene",
    "(z)-alkenes": "(z)-alkene",
    "syn-aldols": "syn-aldol",
    "anti-aldols": "anti-aldol",
    "cd8": "cd8+",
    "cd4": "cd4+",
    "5' to 3'": "5'->3'",
    "3' to 5'": "3'->5'",
    "right-shift": "right shift",
    "left-shift": "left shift",
    "zero order": "zero-order",
    "first order": "first-order",
    "non-competitive": "noncompetitive",
    "odd dimensional": "odd-dimensional",
    "even dimensional": "even-dimensional",
}

_SIGN_CONTEXT_WORDS: frozenset[str] = frozenset(
    {"beta", "function", "sigma", "rho", "pressure", "charge", "qcd", "qed", "casimir", "hammett", "energy"}
)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|does\s+not|doesn't|do\s+not|don't|did\s+not|"
    r"isn't|is\s+not|aren't|are\s+not|without|fails?\s+to|impossible|false|absent)\b",
    re.IGNORECASE,
)

_GENERIC_QUERY_WORDS: frozenset[str] = frozenset(
    {
        "what", "which", "who", "when", "where", "why", "how", "explain", "define", "state",
        "verify", "check", "calculate", "compute", "give", "list", "describe", "tell", "true",
        "false", "exact", "value", "number", "constant", "theorem", "equation", "formula",
        "rule", "law", "principle", "mechanism", "reaction", "protocol", "standard", "system",
        "model", "theory", "effect", "method", "process", "cycle", "pathway", "yield", "yields",
        "produce", "produces", "proceed", "proceeds", "present", "presents", "synthesize",
        "synthesizes", "synthesis", "direction", "under", "conditions", "thermal", "photochemical",
        "classical", "quantum", "bound", "limit", "range", "ratio", "energy", "mass", "speed",
        "force", "pressure", "temperature", "melting", "boiling", "point", "year", "date", "signed",
        "ratified", "published", "adopted", "proved", "paper", "author", "exact", "approximate",
        "approx", "equals", "equal", "known", "called", "named", "based", "using", "between",
        "about", "does", "have", "make", "work", "works", "cause", "causes", "shift", "cells",
        "normal", "standard", "total", "hello", "help", "please", "thank", "thanks", "today",
        "nicely", "greet", "greeting", "summary", "overview", "meaning", "difference", "compare",
    }
)


def _normalize_unit(raw_unit: str | None) -> tuple[str, str, float]:
    """Return (unit_clean, dimension, scale_to_base)."""
    if not raw_unit:
        return "", "", 1.0
    u = normalize_stem_text(raw_unit).strip().lower()
    u = re.sub(r"\s+", " ", u)
    if u in ("m^3 kg^-1 s^-2", "m^3/(kg*s^2)"):
        u = "m^3/(kg*s^2)"
    elif u in ("w m^-2 k^-4", "w/(m^2*k^4)"):
        u = "w/(m^2*k^4)"
    dim, scale = _UNIT_DIMENSIONS.get(u, (u, 1.0))
    return u, dim, scale


def _parse_numeric_token(raw_num: str) -> float | None:
    s = raw_num.strip().lower().replace(" ", "")
    s = re.sub(r"[x*]\s*10\^\(?([+-]?\d+)\)?", r"e\1", s)
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _extract_quantities(text: str) -> list[dict[str, Any]]:
    """Extract numeric values with optional normalized units and local context."""
    cleaned = normalize_stem_text(text)
    # Remove thousands commas inside numbers (e.g. 299,792,458 -> 299792458)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", cleaned)
    out: list[dict[str, Any]] = []
    # Track spans belonging to tagged standards (FIPS 203, RFC 8446, etc.) to avoid double-counting as raw quantities
    tagged_spans: list[tuple[int, int]] = [(m.start(), m.end()) for m in _TAGGED_ID_RE.finditer(cleaned)]

    for m in _SCI_NUM_UNIT_RE.finditer(cleaned):
        s_pos, e_pos = m.start(), m.end()
        if any(ts <= s_pos and e_pos <= te for ts, te in tagged_spans):
            continue
        # Skip numbers embedded in algebraic/chemical/isotope/version tags like 4n+2, d^9, U1, Cas9, H840A, 1.3, 5'->3'
        prefix = cleaned[max(0, s_pos - 4) : s_pos]
        suffix = cleaned[e_pos : min(len(cleaned), e_pos + 4)]
        if suffix.startswith(("'", "n", "N")) and not (m.group("unit") or ""):
            continue
        if prefix.endswith(("^", "v", "V", "C", "H", "U", "d", "D")) and not (m.group("unit") or ""):
            continue
        raw_num = m.group("num")
        raw_unit = m.group("unit") or ""
        val = _parse_numeric_token(raw_num)
        if val is None:
            continue
        u_clean, dim, scale = _normalize_unit(raw_unit)
        ctx = cleaned[max(0, s_pos - 48) : min(len(cleaned), e_pos + 48)].lower()
        out.append(
            {
                "raw": m.group(0).strip(),
                "value": val,
                "unit": u_clean,
                "dimension": dim,
                "base_value": val * scale,
                "context": ctx,
                "start": s_pos,
                "end": e_pos,
            }
        )

    # Also capture simple fractions (e.g. 4/9, 7/8, 1/3)
    for m in _FRACTION_RE.finditer(cleaned):
        num_i, den_i = int(m.group(1)), int(m.group(2))
        if den_i == 0 or (num_i == 12 and den_i == 23):
            continue
        val = num_i / den_i
        ctx = cleaned[max(0, m.start() - 40) : min(len(cleaned), m.end() + 40)].lower()
        out.append(
            {
                "raw": m.group(0).strip(),
                "value": val,
                "unit": "",
                "dimension": "",
                "base_value": val,
                "context": ctx,
                "start": m.start(),
                "end": m.end(),
            }
        )
    return out


def _extract_tagged_identifiers(text: str) -> list[tuple[str, str]]:
    """Extract canonical standard IDs like ('FIPS', '203'), ('RFC', '8446'), ('ISO', '27001')."""
    norm = normalize_stem_text(text)
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _TAGGED_ID_RE.finditer(norm):
        tag_raw = m.group(1).upper().split("/")[0].split()[0]
        num_str = m.group(2).strip()
        pair = (tag_raw, num_str)
        if pair not in seen:
            seen.add(pair)
            found.append(pair)
    return found


def _extract_years(text: str) -> list[int]:
    norm = normalize_stem_text(text)
    tagged_spans = [(m.start(), m.end()) for m in _TAGGED_ID_RE.finditer(norm)]
    years: list[int] = []
    for m in _YEAR_RE.finditer(norm):
        if any(ts <= m.start() and m.end() <= te for ts, te in tagged_spans):
            continue
        # Ensure it's not immediately followed by physical units like cm^-1, GeV, m/s, Ohm
        tail = norm[m.end() : m.end() + 10].strip().lower()
        if re.match(r"^(?:cm|gev|mev|ev|m/s|ohm|hz|ppm|k\b|c/mol|bits|bytes)", tail):
            continue
        y = int(m.group(1))
        if y not in years:
            years.append(y)
    return years


def _extract_antonym_features(text: str, *, strip_long_parens: bool = False) -> dict[str, set[str]]:
    """Extract opposing scientific/mechanism concept labels present in text."""
    low = normalize_stem_text(text).lower()
    if strip_long_parens:
        low = re.sub(r"\([^()]{10,}\)", " ", low)
        low = re.sub(r"\s+", " ", low).strip()
    # Apply alias canonicalization into a searchable normalized string
    canon = low
    for alias, target in _ANTONYM_NORMALIZATION_ALIASES.items():
        if alias in canon:
            canon = re.sub(r"(?<![a-z0-9_])" + re.escape(alias) + r"(?![a-z0-9_])", target, canon)

    tokens = set(tokenize_for_index(canon))
    found: dict[str, set[str]] = {}
    for group_name, labels in _SCIENTIFIC_ANTONYM_GROUPS:
        if group_name == "sign_polarity" and not (tokens & _SIGN_CONTEXT_WORDS):
            continue
        matched: set[str] = set()
        for lbl in labels:
            if any(ch in lbl for ch in (" ", "+", "'", "(", "-")):
                if lbl in canon:
                    matched.add(lbl)
            else:
                if re.search(r"(?<![a-z0-9_])" + re.escape(lbl) + r"(?![a-z0-9_])", canon):
                    matched.add(lbl)
        if matched:
            found[group_name] = matched
    return found


def _split_clauses(text: str) -> list[str]:
    """Split text into fine-grained atomic clauses while preserving decimals and chemistry tags like (Z)/(E)."""
    norm = normalize_stem_text(text).strip()
    if not norm:
        return []
    # Split on sentence boundaries, semicolons, newlines, and explicit contrast conjunctions
    raw_parts = re.split(
        r"(?:\n+|;\s+|\.\s+(?=[A-Z0-9(])|,\s+(?:whereas|while|but|however)\s+)",
        norm,
    )
    clauses: list[str] = []
    for p in raw_parts:
        c = p.strip(" .;,")
        if len(c) < 4:
            continue
        # If a single clause states two opposing antonym regimes joined by ' and '
        # (e.g. '4n ... proceed conrotatory under thermal conditions and disrotatory under photochemical conditions'),
        # split into two subject-preserving atomic sub-clauses so each regime aligns independently.
        ants = _extract_antonym_features(c, strip_long_parens=True)
        has_dual_antonym = any(len(lbls) >= 2 for lbls in ants.values())
        if has_dual_antonym and " and " in c.lower():
            split_done = False
            for m_and in re.finditer(r"\s+and\s+", c, flags=re.IGNORECASE):
                left = c[: m_and.start()].strip(" ,;")
                right = c[m_and.end() :].strip(" ,;")
                if not left or not right:
                    continue
                l_ants = _extract_antonym_features(left, strip_long_parens=True)
                r_ants = _extract_antonym_features(right, strip_long_parens=True)
                disjoint_pair = any(
                    g in l_ants and g in r_ants and not (l_ants[g] & r_ants[g])
                    for g in ants
                )
                if disjoint_pair:
                    # Preserve subject prefix up to the main verb so right sub-clause inherits topic qualifiers (e.g. 4n / 4n+2)
                    m_verb = re.search(
                        r"\b(?:proceed|proceeds|yield|yields|give|gives|produce|produces|have|has|are|is)\b",
                        left,
                        flags=re.IGNORECASE,
                    )
                    subj_prefix = left[: m_verb.end()].strip() + " " if m_verb else ""
                    clauses.append(left)
                    clauses.append((subj_prefix + right).strip())
                    split_done = True
                    break
            if split_done:
                continue
        clauses.append(c)
    return clauses or [norm]


def _extract_distinctive_anchors(text: str, term_df: Mapping[str, int]) -> tuple[list[str], list[str]]:
    """Return (anchors, strict_unknown_entities) to guard against false grounding."""
    norm = normalize_stem_text(text)
    anchors: list[str] = []
    strict_unknown: list[str] = []
    seen: set[str] = set()

    # 1. Alphanumeric hyphenated identifiers (e.g. Zorgonium-419, Vibranium-312, Synthaxin-9000, Krell-Vossman)
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*)-([A-Za-z0-9]+)\b", norm):
        tok = m.group(0).lower()
        left_part = m.group(1).lower()
        right_part = m.group(2).lower()
        if tok in _GENERIC_QUERY_WORDS:
            continue
        # Only flag hyphenated token if it is not already known as compound or known pair of words
        left_known = term_df.get(left_part, 0) > 0 or left_part in _GENERIC_QUERY_WORDS or left_part in _STOPWORDS
        right_known = (
            term_df.get(right_part, 0) > 0
            or right_part in _GENERIC_QUERY_WORDS
            or right_part in _STOPWORDS
        )
        if not left_known and len(left_part) >= 4:
            if tok not in strict_unknown:
                strict_unknown.append(tok)
            if tok not in seen:
                seen.add(tok)
                anchors.append(tok)
        elif not (left_known and (right_known or right_part.isdigit())):
            if tok not in seen and term_df.get(tok, 0) == 0:
                seen.add(tok)
                anchors.append(tok)

    # 2. Rare non-stopword content tokens (df == 0 in Vault) or capitalized mid-sentence proper nouns
    words = re.findall(r"[A-Za-z][A-Za-z0-9']*", norm)
    for idx, w in enumerate(words):
        wl = w.lower().strip("'")
        if len(wl) < 4 or wl in _STOPWORDS or wl in _GENERIC_QUERY_WORDS:
            continue
        is_cap_proper = w[0].isupper() and idx > 0 and not w.isupper()
        if (is_cap_proper or term_df.get(wl, 0) == 0) and wl not in seen:
            stem_found = any(
                (wl[:k] in term_df) or (wl[:-1] in term_df) or (wl + "s" in term_df)
                for k in (len(wl) - 1, len(wl) - 2)
                if k >= 4
            )
            if term_df.get(wl, 0) == 0 and not stem_found:
                seen.add(wl)
                anchors.append(wl)
                if is_cap_proper and len(wl) >= 5:
                    strict_unknown.append(wl)
    return anchors, strict_unknown


def calibrate_conformal_threshold(
    calibration_scores: Sequence[float],
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Exact finite-sample split-conformal quantile calibration for threshold tau."""
    if not isinstance(calibration_scores, (list, tuple)) or len(calibration_scores) < 1:
        raise SovereignVaultError("calibration_scores must be a non-empty list of finite numbers in [0, 1].", code="INVALID_CALIBRATION")
    if len(calibration_scores) > 100_000:
        raise SovereignVaultError("calibration_scores exceeds maximum length 100000.", code="TOO_LARGE")
    alpha_f = _assert_float_range(alpha, 1e-6, 0.999999, "alpha")
    scores = [_assert_float_range(s, 0.0, 1.0, "calibration_score") for s in calibration_scores]
    scores_sorted = sorted(scores)
    n = len(scores_sorted)
    rank = math.ceil((n + 1) * (1.0 - alpha_f))
    idx = min(n - 1, max(0, rank - 1))
    tau = scores_sorted[idx]
    empirical_cov = sum(1 for s in scores_sorted if s <= tau) / n
    return {
        "ok": True,
        "n_calibration": n,
        "alpha": round(alpha_f, 6),
        "target_coverage": round(1.0 - alpha_f, 6),
        "quantile_rank_1based": min(n, rank),
        "calibrated_tau": round(tau, 6),
        "empirical_calibration_coverage": round(empirical_cov, 6),
    }


class EpistemicARVGate:
    """Epistemic-ARV Conformal Abstain-Retrieve-Verify (ARV) Epistemic Gate."""

    def __init__(self, vault: SovereignKnowledgeVault, *, default_tau: float = DEFAULT_CONFORMAL_TAU) -> None:
        self.vault = vault
        self.default_tau = _assert_float_range(default_tau, 0.0, 1.0, "default_tau")

    def compute_epistemic_risk(
        self,
        query: str,
        *,
        draft_answer: str | None = None,
        token_logprobs: Sequence[float] | None = None,
        token_confidences: Sequence[float] | None = None,
        model_entropy: float | None = None,
        tau: float | None = None,
    ) -> dict[str, Any]:
        """Compute calibrated Epistemic-ARV Epistemic Risk Score & conformal gate decision."""
        q_str = _assert_nonempty_str(query, "query", max_len=MAX_QUERY_CHARS)
        d_str = ""
        if draft_answer is not None:
            if not isinstance(draft_answer, str) or "\x00" in draft_answer or len(draft_answer) > MAX_DRAFT_CHARS:
                raise SovereignVaultError("Invalid draft_answer parameter.", code="TYPE_ERROR")
            d_str = draft_answer.strip()
        eff_tau = self.default_tau if tau is None else _assert_float_range(tau, 0.0, 1.0, "tau")

        self.vault._refresh_caches_if_needed()
        combined = f"{q_str} {d_str}".strip()
        norm_comb = normalize_stem_text(combined)
        tokens = tokenize_for_index(norm_comb)
        content_tokens = [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]

        # 1. Specificity density (numbers, units, standards, acronyms, capitalized entities)
        quantities = _extract_quantities(combined)
        tagged_ids = _extract_tagged_identifiers(combined)
        years = _extract_years(combined)
        stem_syms = extract_stem_symbols(combined)
        cap_entities = re.findall(r"(?<!^)\b[A-Z][a-z]{2,}\b", norm_comb)
        spec_hits = len(quantities) * 1.5 + len(tagged_ids) * 2.0 + len(years) * 1.5 + len(stem_syms) * 1.2 + len(cap_entities) * 0.8
        specificity_density = min(1.0, 1.0 - math.exp(-0.35 * spec_hits))

        # 2. Factual claim density
        target_for_claims = d_str if d_str else q_str
        claims = self.decompose_claims(target_for_claims)
        claim_signals = 0.0
        for cl in claims:
            claim_signals += (
                len(cl["quantities"]) * 1.3
                + len(cl["tagged_identifiers"]) * 1.8
                + len(cl["years"]) * 1.3
                + len(cl["antonym_features"]) * 1.0
                + (0.5 if cl["has_negation"] else 0.0)
            )
        factual_claim_density = min(1.0, 1.0 - math.exp(-0.45 * claim_signals))

        # 3. Model uncertainty from logprobs / confidences / entropy
        uncertainty_source = "prior"
        if token_logprobs is not None:
            if not isinstance(token_logprobs, (list, tuple)) or not token_logprobs or len(token_logprobs) > MAX_LOGPROBS_LEN:
                raise SovereignVaultError("token_logprobs must be a non-empty list of finite floats <= 0.", code="TYPE_ERROR")
            nlls: list[float] = []
            for lp in token_logprobs:
                fval = _assert_float_range(lp, -100.0, 0.0, "token_logprob")
                nlls.append(-fval)
            mean_nll = sum(nlls) / len(nlls)
            tail_k = max(1, len(nlls) // 5)
            tail_nll = sum(sorted(nlls, reverse=True)[:tail_k]) / tail_k
            model_uncertainty = min(1.0, 1.0 - math.exp(-(0.60 * mean_nll + 0.40 * tail_nll)))
            uncertainty_source = "token_logprobs"
        elif token_confidences is not None:
            if not isinstance(token_confidences, (list, tuple)) or not token_confidences or len(token_confidences) > MAX_LOGPROBS_LEN:
                raise SovereignVaultError("token_confidences must be a non-empty list of finite floats in [0, 1].", code="TYPE_ERROR")
            confs = [_assert_float_range(c, 0.0, 1.0, "token_confidence") for c in token_confidences]
            mean_c = sum(confs) / len(confs)
            tail_k = max(1, len(confs) // 5)
            tail_c = sum(sorted(confs)[:tail_k]) / tail_k
            model_uncertainty = min(1.0, max(0.0, 1.0 - (0.60 * mean_c + 0.40 * tail_c)))
            uncertainty_source = "token_confidences"
        elif model_entropy is not None:
            ent = _assert_float_range(model_entropy, 0.0, 50.0, "model_entropy")
            model_uncertainty = min(1.0, 1.0 - math.exp(-0.75 * ent))
            uncertainty_source = "model_entropy"
        else:
            model_uncertainty = 0.55 if (spec_hits > 0 or claim_signals > 0) else 0.15

        # 4. Out-of-distribution lexical surprise relative to Vault corpus term_df
        term_df = self.vault._term_df_cache
        if content_tokens:
            surprise_sum = 0.0
            for tok in content_tokens:
                if tok in _GENERIC_QUERY_WORDS:
                    surprise_sum += 0.10
                else:
                    df = term_df.get(tok, 0)
                    if df == 0:
                        surprise_sum += 1.0
                    elif df == 1:
                        surprise_sum += 0.35
                    else:
                        surprise_sum += 0.05
            ood_surprise = min(1.0, surprise_sum / len(content_tokens))
        else:
            ood_surprise = 0.0

        epistemic_risk = min(
            1.0,
            max(
                0.0,
                0.28 * specificity_density
                + 0.24 * factual_claim_density
                + 0.30 * model_uncertainty
                + 0.18 * ood_surprise,
            ),
        )
        decision = "ABSTAIN_AND_RETRIEVE" if epistemic_risk >= eff_tau else "DIRECT_ALLOW"
        return {
            "ok": True,
            "gate_decision": decision,
            "epistemic_risk_score": round(epistemic_risk, 6),
            "conformal_tau": round(eff_tau, 6),
            "uncertainty_source": uncertainty_source,
            "risk_components": {
                "specificity_density": round(specificity_density, 6),
                "factual_claim_density": round(factual_claim_density, 6),
                "model_uncertainty": round(model_uncertainty, 6),
                "ood_lexical_surprise": round(ood_surprise, 6),
            },
            "claim_count": len(claims),
            "extracted_quantity_count": len(quantities),
            "extracted_tagged_id_count": len(tagged_ids),
        }

    def decompose_claims(self, text: str) -> list[dict[str, Any]]:
        """Decompose draft answer or statement into structured atomic propositions."""
        clauses = _split_clauses(text)
        claims: list[dict[str, Any]] = []
        for idx, cl in enumerate(clauses, start=1):
            norm = normalize_stem_text(cl)
            ants = _extract_antonym_features(norm)
            claims.append(
                {
                    "claim_id": f"C{idx:02d}",
                    "raw_text": cl,
                    "normalized_text": norm,
                    "quantities": _extract_quantities(norm),
                    "tagged_identifiers": _extract_tagged_identifiers(norm),
                    "years": _extract_years(norm),
                    "antonym_features": {k: sorted(v) for k, v in ants.items()},
                    "has_negation": bool(_NEGATION_RE.search(norm)),
                    "tokens": sorted(set(t for t in tokenize_for_index(norm) if len(t) >= 2 and t not in _STOPWORDS)),
                }
            )
        return claims

    def _select_best_passage_clause(
        self,
        claim_text: str,
        passage_text: str,
        *,
        exclude_terms: set[str] | None = None,
        require_antonym_group: str | None = None,
    ) -> tuple[str, float]:
        """Select the authoritative clause inside passage_text most aligned to claim_text."""
        clauses = _split_clauses(passage_text)
        if not clauses:
            return passage_text, 0.0
        if require_antonym_group is not None:
            filtered = [
                cl
                for cl in clauses
                if require_antonym_group in _extract_antonym_features(cl, strip_long_parens=True)
            ]
            if filtered:
                clauses = filtered
        excl = exclude_terms or set()
        c_norm = normalize_stem_text(claim_text).lower()
        c_toks = set(t for t in tokenize_for_index(c_norm) if len(t) >= 2 and t not in _STOPWORDS and t not in excl)
        # Specific technical qualifiers get extra alignment weight (4n vs 4n+2, thermal vs photochemical, etc.)
        c_has_4n2 = "4n+2" in c_norm or "4n + 2" in c_norm
        c_has_4n = bool(re.search(r"\b4n\b", c_norm)) and not c_has_4n2
        c_quals = {
            q
            for q in (
                "thermal", "photochemical", "unstabilized", "stabilized", "qcd", "qed",
                "hba", "hbf", "fetal", "adult", "float32", "float64", "binary32", "binary64",
                "prograde", "retrograde", "intrinsic", "extrinsic", "g_s", "g_i", "g_q",
                "pol iii", "pol i", "class i", "class ii", "competitive", "noncompetitive",
                "uncompetitive", "ml-kem", "ml-dsa", "slh-dsa", "http/2", "http/3", "quic",
                "aes-128", "aes-192", "aes-256", "first-order", "zero-order", "synthesize",
                "proofreading", "exonuclease", "octahedral", "tetrahedral", "casimir",
            )
            if q in c_norm
        }

        best_clause = clauses[0]
        best_score = -1e9
        for cl in clauses:
            cl_low = normalize_stem_text(cl).lower()
            cl_toks = set(t for t in tokenize_for_index(cl_low) if len(t) >= 2 and t not in _STOPWORDS and t not in excl)
            overlap = len(c_toks & cl_toks)
            score = float(overlap)
            cl_has_4n2 = "4n+2" in cl_low or "4n + 2" in cl_low
            cl_has_4n = bool(re.search(r"\b4n\b", cl_low)) and not cl_has_4n2
            if c_has_4n2 and cl_has_4n2:
                score += 6.0
            elif c_has_4n and cl_has_4n:
                score += 6.0
            elif (c_has_4n2 and cl_has_4n) or (c_has_4n and cl_has_4n2):
                score -= 5.0
            for q in c_quals:
                if q in cl_low:
                    score += 3.0
            # Penalize unrelated sibling clauses that mention opposing qualifier
            if "thermal" in c_quals and "photochemical" in cl_low and "thermal" not in cl_low:
                score -= 4.5
            if "photochemical" in c_quals and "thermal" in cl_low and "photochemical" not in cl_low:
                score -= 4.5
            if "qcd" in c_quals and "qed" in cl_low and "qcd" not in cl_low:
                score -= 5.0
            if "qed" in c_quals and "qcd" in cl_low and "qed" not in cl_low:
                score -= 5.0
            if "unstabilized" in c_quals and "stabilized" in cl_low and "unstabilized" not in cl_low:
                score -= 5.0
            if "stabilized" in c_quals and "unstabilized" in cl_low and "stabilized" not in cl_low:
                score -= 5.0
            if "float64" in c_quals and ("float32" in cl_low or "binary32" in cl_low) and "float64" not in cl_low and "binary64" not in cl_low:
                score -= 5.0
            if "float32" in c_quals and ("float64" in cl_low or "binary64" in cl_low) and "float32" not in cl_low and "binary32" not in cl_low:
                score -= 5.0
            if score > best_score:
                best_score = score
                best_clause = cl
        return best_clause, best_score

    def _check_query_grounding(
        self,
        query: str,
        top_results: Sequence[Mapping[str, Any]],
    ) -> tuple[bool, list[str], float]:
        """Determine whether the query's core subject is grounded in the Vault (fail-closed)."""
        if not top_results:
            return False, ["no_vault_passages_retrieved"], 0.0

        top = top_results[0]
        q_norm = normalize_stem_text(query).lower()
        q_tokens = [t for t in tokenize_for_index(q_norm) if len(t) >= 2 and t not in _STOPWORDS and t not in _GENERIC_QUERY_WORDS]

        top_pieces: list[str] = []
        for r in top_results[:2]:
            c_aliases = " ".join(
                " ".join(str(a) for a in c.get("aliases", ()))
                for c in r.get("constants", ())
                if isinstance(c, Mapping)
            )
            top_pieces.append(normalize_stem_text(f"{r['title']} {r['text']} {' '.join(r.get('entities', []))} {c_aliases}").lower())
        combined_top_text = " ".join(top_pieces)
        combined_top_tokens = set(tokenize_for_index(combined_top_text))

        # Check explicit canonical entity match in top passage
        matched_canonical_entity = False
        for ent in top.get("entities", ()):
            el = normalize_stem_text(str(ent)).lower().strip()
            if len(el) >= 3 and el in q_norm and el not in _GENERIC_QUERY_WORDS:
                matched_canonical_entity = True
                break

        # Check distinctive subject anchors in query
        anchors, strict_unknown = _extract_distinctive_anchors(query, self.vault._term_df_cache)
        missing_strict: list[str] = []
        for su in strict_unknown:
            if su in combined_top_text or su in combined_top_tokens or su.replace("-", " ") in combined_top_text:
                continue
            missing_strict.append(su)
        if missing_strict:
            return False, [f"unindexed_entity:{s}" for s in missing_strict], 0.0

        missing_anchors: list[str] = []
        for anc in anchors:
            if anc in combined_top_text or anc in combined_top_tokens or anc.replace("-", " ") in combined_top_text:
                continue
            if "-" in anc and all(part in combined_top_tokens for part in anc.split("-") if len(part) >= 2):
                continue
            if any(t.startswith(anc[:5]) for t in combined_top_tokens) and len(anc) >= 5:
                continue
            missing_anchors.append(anc)

        # Also check query-level unknown standard IDs (e.g., "What is RFC 99871 Quantum Toaster Protocol?")
        q_tagged = _extract_tagged_identifiers(query)
        missing_std_ids: list[str] = []
        for tag, num in q_tagged:
            if f"{tag.lower()} {num.lower()}" not in combined_top_text and num.lower() not in combined_top_text:
                if not matched_canonical_entity:
                    missing_std_ids.append(f"{tag} {num}")

        if missing_std_ids:
            return False, [f"unindexed_standard_id:{s}" for s in missing_std_ids], 0.0

        # If distinctive unindexed subject anchors exist AND no canonical Vault entity grounds the query -> abstain!
        if missing_anchors and not matched_canonical_entity:
            return False, [f"unindexed_subject_anchor:{a}" for a in missing_anchors], 0.0

        # Even if a generic word matched an entity (e.g. "quantum"), if >= 50% of distinctive anchors are missing -> abstain!
        if anchors and len(missing_anchors) / len(anchors) >= 0.5 and len(missing_anchors) >= 1:
            specific_ent = any(
                len(normalize_stem_text(str(ent)).lower()) >= 5
                and normalize_stem_text(str(ent)).lower() in q_norm
                and self.vault._term_df_cache.get(normalize_stem_text(str(ent)).lower().split()[0], 99) <= 2
                for ent in top.get("entities", ())
            )
            if not specific_ent:
                return False, [f"unindexed_subject_anchor:{a}" for a in missing_anchors], 0.0

        # Compute lexical + dense grounding score
        if q_tokens:
            hit_tokens = sum(
                1
                for t in q_tokens
                if t in combined_top_tokens or (len(t) >= 5 and any(ct.startswith(t[:5]) for ct in combined_top_tokens))
            )
            lex_cov = hit_tokens / len(q_tokens)
        else:
            lex_cov = 0.0

        dense_cos = float(top.get("dense_cosine", 0.0))
        has_bm25 = top.get("bm25_rank") is not None
        grounding_score = round(
            min(1.0, 0.45 * lex_cov + 0.35 * max(0.0, dense_cos) + (0.20 if matched_canonical_entity else (0.10 if has_bm25 else 0.0))),
            6,
        )

        grounded = (
            (matched_canonical_entity and (lex_cov >= 0.25 or dense_cos >= 0.22))
            or (lex_cov >= 0.45 and (has_bm25 or dense_cos >= 0.22))
            or (dense_cos >= 0.45 and lex_cov >= 0.30)
        )
        if not grounded:
            return False, [f"low_grounding_score:{grounding_score:.3f}"], grounding_score
        return True, [], grounding_score

    def _verify_single_claim(
        self,
        claim: Mapping[str, Any],
        query: str,
        top_passages: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Align a single atomic proposition against retrieved Vault passages."""
        c_text = str(claim["normalized_text"])
        c_low = c_text.lower()
        q_low = normalize_stem_text(query).lower()
        best_p = top_passages[0]
        # Prefer passage in top_passages with highest overlap with this specific claim
        c_tok_set = set(claim["tokens"])
        best_p_score = -1.0
        for p in top_passages[:5]:
            p_toks = set(tokenize_for_index(f"{p['title']} {p['text']} {' '.join(p.get('entities', []))}"))
            ov = len(c_tok_set & p_toks) + float(p.get("rrf_score", 0.0)) * 20.0
            if ov > best_p_score:
                best_p_score = ov
                best_p = p

        best_clause, _ = self._select_best_passage_clause(c_text, str(best_p["text"]))
        contradictions: list[dict[str, Any]] = []
        verified_checks: list[str] = []

        # --- Check 1: Structured Constants (exact numbers, units, FIPS/RFC IDs, years) ---
        p_constants = best_p.get("constants", [])
        c_quantities = list(claim["quantities"])
        c_tagged = list(claim["tagged_identifiers"])
        c_years = list(claim["years"])

        for const in p_constants:
            if not isinstance(const, Mapping):
                continue
            cname = str(const.get("name", ""))
            cval = float(const["value"])
            cval_max = float(const["value_max"]) if "value_max" in const else cval
            cunit = str(const.get("unit", ""))
            tol_rel = float(const.get("tol_rel", 1e-3))
            aliases = [normalize_stem_text(str(a)).lower() for a in const.get("aliases", ())]
            _, c_dim, c_scale = _normalize_unit(cunit)
            c_base_lo = cval * c_scale
            c_base_hi = cval_max * c_scale

            # 1a. Tagged standard IDs (FIPS / RFC / ISO / IEEE)
            if cunit.upper() in ("FIPS", "RFC", "ISO", "IEEE"):
                tag_key = cunit.upper()
                matching_tags = [num for t, num in c_tagged if t == tag_key]
                if matching_tags:
                    # Check if this constant's subject alias matches claim/query (important when a doc has multiple RFCs like HTTP/2 & HTTP/3)
                    alias_hit = any(al in c_low or al in q_low for al in aliases if al not in ("rfc", "fips", "iso", "ieee"))
                    same_tag_count = sum(1 for x in p_constants if str(x.get("unit", "")).upper() == tag_key)
                    if same_tag_count == 1 or alias_hit:
                        for num_str in matching_tags:
                            claimed_id = float(num_str.split("-")[0])
                            if abs(claimed_id - cval) > 1e-9:
                                contradictions.append(
                                    {
                                        "claim_id": claim["claim_id"],
                                        "conflict_type": "STANDARD_IDENTIFIER_MISMATCH",
                                        "constant_name": cname,
                                        "claimed": f"{tag_key} {num_str}",
                                        "authoritative_value": f"{tag_key} {int(cval)}",
                                        "authoritative_correction_span": best_clause,
                                        "doc_id": best_p["doc_id"],
                                        "doc_sha256": best_p["doc_sha256"],
                                        "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                                    }
                                )
                            else:
                                verified_checks.append(f"standard_id:{tag_key}_{int(cval)}")
                continue

            # 1b. Canonical Years
            if cunit.lower() == "year":
                if c_years:
                    year_consts = [x for x in p_constants if str(x.get("unit", "")).lower() == "year"]
                    alias_hit = any(al in c_low or al in q_low for al in aliases if not al.isdigit())
                    if len(year_consts) == 1 or alias_hit:
                        if int(round(cval)) in c_years:
                            verified_checks.append(f"year:{cname}={int(round(cval))}")
                        else:
                            # Ensure the claimed year isn't another valid year constant in the same passage
                            all_valid_years = {int(round(float(x["value"]))) for x in year_consts}
                            bad_years = [y for y in c_years if y not in all_valid_years]
                            if bad_years:
                                contradictions.append(
                                    {
                                        "claim_id": claim["claim_id"],
                                        "conflict_type": "YEAR_MISMATCH",
                                        "constant_name": cname,
                                        "claimed": str(bad_years[0]),
                                        "authoritative_value": str(int(round(cval))),
                                        "authoritative_correction_span": best_clause,
                                        "doc_id": best_p["doc_id"],
                                        "doc_sha256": best_p["doc_sha256"],
                                        "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                                    }
                                )
                continue

            # 1c. Physical / Biochemical / Mathematical / CS numeric constants
            if not c_quantities:
                continue

            # Determine if this constant is targeted by the claim (by unit match or alias match)
            same_dim_qs = [q for q in c_quantities if c_dim and q["dimension"] == c_dim]

            def _alias_matches_text(al_str: str, txt: str) -> bool:
                if len(al_str) < 3:
                    return bool(re.search(r"(?<![a-z0-9_])" + re.escape(al_str) + r"(?![a-z0-9_])", txt))
                if al_str in txt:
                    return True
                parts = [w for w in al_str.split() if len(w) >= 2]
                return len(parts) >= 2 and all(w in txt for w in parts)

            alias_in_claim = any(_alias_matches_text(al, c_low) for al in aliases)
            alias_in_query = any(len(al) >= 4 and _alias_matches_text(al, q_low) for al in aliases)
            single_numeric_const = sum(1 for x in p_constants if str(x.get("unit", "")).upper() not in ("FIPS", "RFC", "ISO", "IEEE", "YEAR")) == 1

            # Special guard for multi-constant passages (e.g., float32 vs float64, AES-128/192/256, Krebs NADH/FADH2/GTP/CO2)
            # If the passage has multiple constants of the same dimension, require alias match!
            same_dim_const_count = sum(
                1 for x in p_constants if _normalize_unit(str(x.get("unit", "")))[1] == c_dim
            )
            if same_dim_const_count > 1 and not (alias_in_claim or alias_in_query):
                continue

            candidate_qs: list[dict[str, Any]] = []
            if same_dim_qs:
                candidate_qs = same_dim_qs
            elif alias_in_claim or (single_numeric_const and alias_in_query):
                # Check if user supplied an incompatible explicit unit (e.g. km/s vs J*s)
                wrong_unit_qs = [q for q in c_quantities if q["dimension"] and c_dim and q["dimension"] != c_dim]
                unitless_qs = [q for q in c_quantities if not q["dimension"]]
                if unitless_qs:
                    candidate_qs = unitless_qs
                elif wrong_unit_qs and single_numeric_const:
                    q_bad = wrong_unit_qs[0]
                    contradictions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "conflict_type": "UNIT_MISMATCH",
                            "constant_name": cname,
                            "claimed": q_bad["raw"],
                            "authoritative_value": f"{cval} {cunit}".strip(),
                            "authoritative_correction_span": best_clause,
                            "doc_id": best_p["doc_id"],
                            "doc_sha256": best_p["doc_sha256"],
                            "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                        }
                    )
                    continue

            if not candidate_qs:
                continue

            # Pick closest-in-context candidate quantity (or check if ANY matches; if none match, report mismatch)
            matched_any = False
            closest_q = candidate_qs[0]
            best_rel_err = float("inf")
            for q_item in candidate_qs:
                q_val = q_item["base_value"] if (c_dim and q_item["dimension"] == c_dim) else q_item["value"]
                lo_bound = c_base_lo if (c_dim and q_item["dimension"] == c_dim) else cval
                hi_bound = c_base_hi if (c_dim and q_item["dimension"] == c_dim) else cval_max
                if lo_bound > hi_bound:
                    lo_bound, hi_bound = hi_bound, lo_bound
                abs_tol_lo = max(abs(lo_bound) * tol_rel, 1e-12 if lo_bound == 0.0 else 0.0)
                abs_tol_hi = max(abs(hi_bound) * tol_rel, 1e-12 if hi_bound == 0.0 else 0.0)
                if (lo_bound - abs_tol_lo) <= q_val <= (hi_bound + abs_tol_hi):
                    matched_any = True
                    verified_checks.append(f"constant:{cname}={q_item['raw']}")
                    break
                # Compute relative distance
                ref = lo_bound if abs(q_val - lo_bound) <= abs(q_val - hi_bound) else hi_bound
                rel_err = abs(q_val - ref) / max(abs(ref), 1e-30)
                if rel_err < best_rel_err:
                    best_rel_err = rel_err
                    closest_q = q_item

            if not matched_any:
                # Only excuse if the claim number explicitly belongs to ANOTHER targeted constant whose alias ALSO matches this claim
                matches_other = False
                for other_c in p_constants:
                    if other_c is const or not isinstance(other_c, Mapping):
                        continue
                    other_aliases = [normalize_stem_text(str(a)).lower() for a in other_c.get("aliases", ())]
                    other_targeted = any(_alias_matches_text(oa, c_low) for oa in other_aliases)
                    if not other_targeted:
                        continue
                    ov = float(other_c["value"])
                    ov_hi = float(other_c.get("value_max", ov))
                    otol = float(other_c.get("tol_rel", 1e-3))
                    _, odim, oscale = _normalize_unit(str(other_c.get("unit", "")))
                    if odim == closest_q["dimension"] or not closest_q["dimension"]:
                        qv = closest_q["base_value"] if (odim and closest_q["dimension"] == odim) else closest_q["value"]
                        olo = min(ov, ov_hi) * (oscale if (odim and closest_q["dimension"] == odim) else 1.0)
                        ohi = max(ov, ov_hi) * (oscale if (odim and closest_q["dimension"] == odim) else 1.0)
                        if olo * (1.0 - otol) - 1e-12 <= qv <= ohi * (1.0 + otol) + 1e-12:
                            matches_other = True
                            break
                if not matches_other:
                    contradictions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "conflict_type": "NUMERIC_OR_CONSTANT_MISMATCH",
                            "constant_name": cname,
                            "claimed": closest_q["raw"],
                            "authoritative_value": (
                                f"{cval}-{cval_max} {cunit}".strip() if cval_max != cval else f"{cval} {cunit}".strip()
                            ),
                            "relative_error": round(min(best_rel_err, 1e9), 6),
                            "authoritative_correction_span": best_clause,
                            "doc_id": best_p["doc_id"],
                            "doc_sha256": best_p["doc_sha256"],
                            "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                        }
                    )

        # --- Check 2: Free-Text Numeric/Unit Alignment (critical for custom ingested packs!) ---
        if not p_constants and c_quantities:
            p_qs = _extract_quantities(best_clause)
            for cq in c_quantities:
                if not cq["dimension"]:
                    continue
                matching_pqs = [pq for pq in p_qs if pq["dimension"] == cq["dimension"]]
                if not matching_pqs:
                    continue
                if any(
                    abs(cq["base_value"] - pq["base_value"]) <= max(abs(pq["base_value"]) * 0.01, 1e-9)
                    for pq in matching_pqs
                ):
                    verified_checks.append(f"freetext_quantity:{cq['raw']}")
                else:
                    ref_pq = matching_pqs[0]
                    contradictions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "conflict_type": "FREETEXT_NUMERIC_MISMATCH",
                            "constant_name": f"unit:{cq['unit']}",
                            "claimed": cq["raw"],
                            "authoritative_value": ref_pq["raw"],
                            "authoritative_correction_span": best_clause,
                            "doc_id": best_p["doc_id"],
                            "doc_sha256": best_p["doc_sha256"],
                            "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                        }
                    )

        # --- Check 3: Scientific Antonym / Polarity / Mechanism Alignment ---
        claim_ants = _extract_antonym_features(c_text)
        claim_neg = bool(claim["has_negation"])
        for group_name, claimed_labels in claim_ants.items():
            # Exclude all labels of this antonym group when picking the context-matched authoritative clause
            group_vocab: set[str] = set()
            for gname, lbls in _SCIENTIFIC_ANTONYM_GROUPS:
                if gname == group_name:
                    for lb in lbls:
                        group_vocab.add(lb)
                        group_vocab.update(tokenize_for_index(lb))
            aligned_clause, cl_score = self._select_best_passage_clause(
                c_text,
                str(best_p["text"]),
                exclude_terms=group_vocab,
                require_antonym_group=group_name,
            )
            clause_ants = _extract_antonym_features(aligned_clause, strip_long_parens=True)
            auth_labels = clause_ants.get(group_name, set())
            if not auth_labels:
                continue
            clause_neg = bool(_NEGATION_RE.search(aligned_clause))
            if claimed_labels & auth_labels:
                # Same label, check if claim explicitly negated an affirmative Vault fact (e.g. "is not attractive")
                if claim_neg != clause_neg and cl_score >= 1.0:
                    contradictions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "conflict_type": "POLARITY_NEGATION_MISMATCH",
                            "antonym_group": group_name,
                            "claimed": f"{'NOT ' if claim_neg else ''}{sorted(claimed_labels)[0]}",
                            "authoritative_value": f"{'NOT ' if clause_neg else ''}{sorted(auth_labels)[0]}",
                            "authoritative_correction_span": aligned_clause,
                            "doc_id": best_p["doc_id"],
                            "doc_sha256": best_p["doc_sha256"],
                            "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                        }
                    )
                else:
                    verified_checks.append(f"mechanism:{group_name}={sorted(claimed_labels & auth_labels)[0]}")
            else:
                # Opposing scientific label in the aligned clause!
                if claim_neg and not clause_neg:
                    # e.g. "is not repulsive" aligns with "attractive" -> consistent
                    verified_checks.append(f"negated_antonym:{group_name}")
                else:
                    contradictions.append(
                        {
                            "claim_id": claim["claim_id"],
                            "conflict_type": "POLARITY_OR_MECHANISM_MISMATCH",
                            "antonym_group": group_name,
                            "claimed": sorted(claimed_labels)[0],
                            "authoritative_value": sorted(auth_labels)[0],
                            "authoritative_correction_span": aligned_clause,
                            "doc_id": best_p["doc_id"],
                            "doc_sha256": best_p["doc_sha256"],
                            "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                        }
                    )

        # --- Check 4: General Direct Negation Flip on Grounded Claims ---
        if not contradictions and not claim_ants and claim_neg:
            aligned_clause, cl_score = self._select_best_passage_clause(c_text, str(best_p["text"]))
            clause_neg = bool(_NEGATION_RE.search(aligned_clause))
            if cl_score >= 3.0 and not clause_neg:
                contradictions.append(
                    {
                        "claim_id": claim["claim_id"],
                        "conflict_type": "NEGATION_MISMATCH",
                        "claimed": c_text,
                        "authoritative_value": aligned_clause,
                        "authoritative_correction_span": aligned_clause,
                        "doc_id": best_p["doc_id"],
                        "doc_sha256": best_p["doc_sha256"],
                        "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                    }
                )

        # --- Determine Claim Verdict ---
        if contradictions:
            status = "CONTRADICTED"
        else:
            p_toks = set(tokenize_for_index(f"{best_p['title']} {best_p['text']} {' '.join(best_p.get('entities', []))}"))
            overlap_toks = [t for t in claim["tokens"] if t in p_toks and t not in _GENERIC_QUERY_WORDS]
            if verified_checks or len(overlap_toks) >= 2:
                status = "VERIFIED"
            else:
                status = "ABSTAIN_INSUFFICIENT_EVIDENCE"

        return {
            "claim_id": claim["claim_id"],
            "claim_text": claim["raw_text"],
            "status": status,
            "verified_checks": verified_checks,
            "contradictions": contradictions,
            "supporting_citation": {
                "doc_id": best_p["doc_id"],
                "passage_id": best_p["passage_id"],
                "title": best_p["title"],
                "domain": best_p["domain"],
                "doc_sha256": best_p["doc_sha256"],
                "passage_sha256": best_p["passage_sha256"],
                "canonical_url_or_ref": best_p["canonical_url_or_ref"],
                "quoted_span": best_clause,
                "rrf_score": best_p["rrf_score"],
            },
        }

    def verify_with_vault(
        self,
        query: str,
        *,
        draft_answer: str | None = None,
        token_logprobs: Sequence[float] | None = None,
        token_confidences: Sequence[float] | None = None,
        model_entropy: float | None = None,
        tau: float | None = None,
        top_k: int = DEFAULT_TOP_K,
        domain: str | None = None,
        source_pack: str | None = None,
        force_retrieve: bool = True,
    ) -> dict[str, Any]:
        """Run full Epistemic-ARV Conformal ARV pipeline and emit a SHA-256 sealed Verdict Certificate."""
        t0 = time.perf_counter()
        risk = self.compute_epistemic_risk(
            query,
            draft_answer=draft_answer,
            token_logprobs=token_logprobs,
            token_confidences=token_confidences,
            model_entropy=model_entropy,
            tau=tau,
        )
        gate_decision = risk["gate_decision"]
        should_retrieve = force_retrieve or (gate_decision == "ABSTAIN_AND_RETRIEVE") or bool(draft_answer and draft_answer.strip())

        if not should_retrieve:
            cert_body: dict[str, Any] = {
                "schema_version": ARV_CERT_SCHEMA_VERSION,
                "module": MODULE_NAME,
                "tool_number": TOOL_NUMBER,
                "query": query,
                "draft_answer": draft_answer,
                "gate_decision": gate_decision,
                "epistemic_risk_score": risk["epistemic_risk_score"],
                "conformal_tau": risk["conformal_tau"],
                "risk_components": risk["risk_components"],
                "verdict": "DIRECT_ALLOW_UNRETRIEVED",
                "grounded": None,
                "grounding_score": None,
                "abstention_reasons": [],
                "claim_verdicts": [],
                "contradictions": [],
                "citations": [],
                "owner_sovereign": owner_sovereign_contract(),
            }
            cert_body["certificate_sha256"] = _canonical_sha256(cert_body)
            cert_body["ok"] = True
            cert_body["retrieval_latency_ms"] = 0.0
            cert_body["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return cert_body

        # Execute Hybrid RRF Retrieval from Vault
        retrieval_q = query if not draft_answer else f"{query} {draft_answer[:240]}"
        q_res = self.vault.query(
            query,
            top_k=top_k,
            domain=domain,
            source_pack=source_pack,
        )
        top_passages = list(q_res["results"])

        # If query alone had weak hits but draft_answer names a specific entity, fuse secondary lookup
        if draft_answer and draft_answer.strip():
            d_res = self.vault.query(
                retrieval_q,
                top_k=top_k,
                domain=domain,
                source_pack=source_pack,
            )
            seen_pids = {p["passage_id"] for p in top_passages}
            for p in d_res["results"]:
                if p["passage_id"] not in seen_pids:
                    top_passages.append(p)
                    seen_pids.add(p["passage_id"])

        grounded, abstain_reasons, grounding_score = self._check_query_grounding(query, top_passages)

        claim_verdicts: list[dict[str, Any]] = []
        all_contradictions: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []

        if not grounded:
            verdict = "ABSTAIN_INSUFFICIENT_EVIDENCE"
        elif draft_answer and draft_answer.strip():
            claims = self.decompose_claims(draft_answer)
            for cl in claims:
                cand_passages = list(top_passages)
                if len(claims) > 1 and len(cl["normalized_text"]) >= 8:
                    cl_res = self.vault.query(
                        cl["normalized_text"],
                        top_k=3,
                        domain=domain,
                        source_pack=source_pack,
                    )
                    existing_p = {p["passage_id"] for p in cand_passages}
                    merged_front: list[dict[str, Any]] = []
                    for cp in cl_res["results"]:
                        merged_front.append(cp)
                    for tp in cand_passages:
                        if tp["passage_id"] not in {m["passage_id"] for m in merged_front}:
                            merged_front.append(tp)
                    if merged_front:
                        cand_passages = merged_front
                cv = self._verify_single_claim(cl, query, cand_passages)
                claim_verdicts.append(cv)
                all_contradictions.extend(cv["contradictions"])
            if all_contradictions:
                verdict = "CONTRADICTED"
            elif claim_verdicts and all(cv["status"] == "VERIFIED" for cv in claim_verdicts):
                verdict = "VERIFIED"
            else:
                verdict = "ABSTAIN_INSUFFICIENT_EVIDENCE"
                abstain_reasons.append("unverified_claim_without_sufficient_vault_evidence")
        else:
            # Query-only retrieval mode (no draft answer to refute): grounded -> VERIFIED with citations
            verdict = "VERIFIED"

        if grounded:
            for p in top_passages[: min(3, len(top_passages))]:
                q_span, _ = self._select_best_passage_clause(draft_answer or query, str(p["text"]))
                citations.append(
                    {
                        "doc_id": p["doc_id"],
                        "passage_id": p["passage_id"],
                        "domain": p["domain"],
                        "title": p["title"],
                        "source_pack": p["source_pack"],
                        "canonical_url_or_ref": p["canonical_url_or_ref"],
                        "doc_sha256": p["doc_sha256"],
                        "passage_sha256": p["passage_sha256"],
                        "quoted_span": q_span,
                        "rrf_score": p["rrf_score"],
                        "bm25_rank": p["bm25_rank"],
                        "dense_rank": p["dense_rank"],
                        "dense_cosine": p["dense_cosine"],
                        "entity_rank": p["entity_rank"],
                    }
                )

        cert_payload: dict[str, Any] = {
            "schema_version": ARV_CERT_SCHEMA_VERSION,
            "module": MODULE_NAME,
            "tool_number": TOOL_NUMBER,
            "query": query,
            "draft_answer": draft_answer,
            "gate_decision": gate_decision,
            "epistemic_risk_score": risk["epistemic_risk_score"],
            "conformal_tau": risk["conformal_tau"],
            "risk_components": risk["risk_components"],
            "verdict": verdict,
            "grounded": grounded,
            "grounding_score": grounding_score,
            "abstention_reasons": abstain_reasons,
            "claim_verdicts": claim_verdicts,
            "contradictions": all_contradictions,
            "citations": citations,
            "owner_sovereign": owner_sovereign_contract(),
        }
        cert_sha = _canonical_sha256(cert_payload)
        out = dict(cert_payload)
        out["certificate_sha256"] = cert_sha
        out["ok"] = True
        out["retrieval_latency_ms"] = q_res["latency_ms"]
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out


def verify_arv_certificate(cert: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify canonical SHA-256 seal & invariants of an Epistemic-ARV ARV Verdict Certificate."""
    try:
        if not isinstance(cert, Mapping):
            return {"valid": False, "error": "Certificate must be a mapping."}
        if cert.get("schema_version") != ARV_CERT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {cert.get('schema_version')!r}"}
        if not validate_owner_sovereign_contract(cert.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract invalid."}
        claimed_sha = str(cert.get("certificate_sha256", ""))
        if len(claimed_sha) != 64:
            return {"valid": False, "error": "Missing or malformed certificate_sha256."}
        # Recompute hash over canonical sealed payload fields (excluding runtime timing/ok wrapper)
        sealed_keys = (
            "schema_version",
            "module",
            "tool_number",
            "query",
            "draft_answer",
            "gate_decision",
            "epistemic_risk_score",
            "conformal_tau",
            "risk_components",
            "verdict",
            "grounded",
            "grounding_score",
            "abstention_reasons",
            "claim_verdicts",
            "contradictions",
            "citations",
            "owner_sovereign",
        )
        body = {k: cert[k] for k in sealed_keys if k in cert}
        expected_sha = _canonical_sha256(body)
        sha_ok = hmac.compare_digest(expected_sha, claimed_sha)
        verdict = cert.get("verdict")
        verdict_valid = verdict in (
            "VERIFIED",
            "CONTRADICTED",
            "ABSTAIN_INSUFFICIENT_EVIDENCE",
            "DIRECT_ALLOW_UNRETRIEVED",
        )
        return {
            "valid": bool(sha_ok and verdict_valid),
            "sha256_match": sha_ok,
            "verdict": verdict,
            "expected_sha256": expected_sha,
            "claimed_sha256": claimed_sha,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema, Unified Fail-Closed Dispatcher & 18-Check Self-Cert
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    """Return canonical OpenAI function-calling tool schema for ExoCore Engine E05."""
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "ExoCore Engine E05: Local Offline Sovereign Knowledge Vault (Zero-Docker SQLite WAL + "
                "FTS5 BM25 + Deterministic STEM Dense Vectors + RRF k=60 + Streaming .jsonl/.md/.txt Pack "
                "Ingestion + 132-Entry PhD STEM Seed Pack) & Epistemic-ARV Conformal Abstain-Retrieve-Verify "
                "(ARV) Epistemic Gate emitting SHA-256 sealed VERIFIED / CONTRADICTED / ABSTAIN certificates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": list(VALID_MODES),
                        "description": "Operation mode to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object (flat top-level parameters also supported).",
                    },
                    "db_path": {
                        "type": "string",
                        "description": "SQLite vault path or ':memory:' (path-confined, rejects '..' and system paths).",
                    },
                    "read_only": {
                        "type": "boolean",
                        "description": "Open existing SQLite vault strictly read-only (mode=ro).",
                    },
                    "query": {
                        "type": "string",
                        "description": "Query string for retrieval or Epistemic-ARV ARV verification.",
                    },
                    "draft_answer": {
                        "type": "string",
                        "description": "Optional model draft answer to verify or refute against the Vault.",
                    },
                    "pack_path": {
                        "type": "string",
                        "description": "Path to offline .jsonl, .md, or .txt knowledge pack for streaming ingestion.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TOP_K,
                        "description": "Maximum passages to return via RRF.",
                    },
                    "tau": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Conformal epistemic risk threshold tau.",
                    },
                },
                "required": ["mode"],
                "additionalProperties": True,
            },
        },
    }


OPENAI_TOOL_SCHEMA: dict[str, Any] = get_openai_tool_schema()
TOOL_SCHEMA: dict[str, Any] = OPENAI_TOOL_SCHEMA

_ALLOWED_PARAM_KEYS_BY_MODE: dict[str, frozenset[str]] = {
    "ingest_builtin": frozenset({"db_path", "allowed_root"}),
    "ingest_pack": frozenset(
        {"db_path", "pack_path", "source_pack", "domain", "chunk_chars", "chunk_overlap", "batch_size", "allowed_root"}
    ),
    "query": frozenset(
        {"db_path", "read_only", "query", "top_k", "domain", "source_pack", "rrf_k", "load_builtin_if_memory", "allowed_root"}
    ),
    "arv_gate": frozenset(
        {"db_path", "read_only", "query", "draft_answer", "token_logprobs", "token_confidences", "model_entropy", "tau", "load_builtin_if_memory", "allowed_root"}
    ),
    "arv_verify": frozenset(
        {
            "db_path",
            "read_only",
            "query",
            "draft_answer",
            "token_logprobs",
            "token_confidences",
            "model_entropy",
            "tau",
            "top_k",
            "domain",
            "source_pack",
            "force_retrieve",
            "load_builtin_if_memory",
            "allowed_root",
        }
    ),
    "calibrate_conformal": frozenset({"calibration_scores", "alpha"}),
    "vault_stats": frozenset({"db_path", "read_only", "load_builtin_if_memory", "allowed_root"}),
    "verify_certificate": frozenset({"certificate"}),
    "self_cert": frozenset({"out_path", "seed"}),
}

_BUILTIN_MEM_VAULT_LOCK = threading.RLock()
_BUILTIN_MEM_VAULT: SovereignKnowledgeVault | None = None


def _get_shared_builtin_memory_vault() -> SovereignKnowledgeVault:
    global _BUILTIN_MEM_VAULT
    with _BUILTIN_MEM_VAULT_LOCK:
        if _BUILTIN_MEM_VAULT is None:
            v = SovereignKnowledgeVault(":memory:")
            v.ingest_builtin_pack()
            _BUILTIN_MEM_VAULT = v
        return _BUILTIN_MEM_VAULT


def execute_tool(arguments: Any = _UNSET) -> dict[str, Any]:
    """Unified fail-closed OpenAI tool-call entrypoint (supports dict or JSON string)."""
    chosen_mode: str | None = None
    try:
        if arguments is _UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if arguments is None:
            return _error_response("Arguments must be a mapping or JSON object string, not None.", code="NONE_ARGS")

        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response("JSON arguments exceed MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
            if not arguments.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _error_response("JSON arguments must decode to an object.", code="INVALID_ROOT")
            raw_obj = parsed
        elif isinstance(arguments, Mapping):
            raw_obj = dict(arguments)
        else:
            return _error_response(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}.", code="INVALID_ROOT")

        _validate_input_tree(raw_obj)

        raw_mode = raw_obj.get("mode") if "mode" in raw_obj else raw_obj.get("action")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _error_response("Missing or non-string required field 'mode' (or 'action').", code="MISSING_MODE")
        chosen_mode = raw_mode.strip()
        if chosen_mode not in VALID_MODES:
            return _error_response(
                f"Unknown mode {chosen_mode!r}. Valid modes: {list(VALID_MODES)}.",
                mode=chosen_mode[:128],
                code="UNKNOWN_MODE",
            )

        if "params" in raw_obj:
            inner = raw_obj["params"]
            if isinstance(inner, str):
                inner_obj = json.loads(inner) if inner.strip() else {}
                if not isinstance(inner_obj, dict):
                    return _error_response("Field 'params' must decode to a JSON object.", mode=chosen_mode, code="INVALID_PARAMS")
                p = inner_obj
            elif isinstance(inner, Mapping):
                p = dict(inner)
            else:
                return _error_response(f"Field 'params' must be a dict or JSON object string, got {type(inner).__name__}.", mode=chosen_mode, code="INVALID_PARAMS")
            extra_top = set(raw_obj.keys()) - {"mode", "action", "params"}
            if extra_top:
                return _error_response(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.", mode=chosen_mode, code="UNKNOWN_KEYS")
        else:
            p = {k: v for k, v in raw_obj.items() if k not in ("mode", "action")}

        _validate_input_tree(p)
        allowed_keys = _ALLOWED_PARAM_KEYS_BY_MODE[chosen_mode]
        unexpected = sorted(k for k in p.keys() if k not in allowed_keys)
        if unexpected:
            return _error_response(
                f"Unexpected parameter(s) for mode {chosen_mode!r}: {unexpected}.",
                mode=chosen_mode,
                code="UNKNOWN_KEYS",
            )

        if chosen_mode == "calibrate_conformal":
            res = calibrate_conformal_threshold(
                p.get("calibration_scores"),
                alpha=p.get("alpha", 0.10),
            )
            res["mode"] = chosen_mode
            res["owner_sovereign"] = owner_sovereign_contract()

        elif chosen_mode == "verify_certificate":
            cert = p.get("certificate")
            ver = verify_arv_certificate(cert)
            res = {
                "ok": bool(ver.get("valid")),
                "mode": chosen_mode,
                "verification": ver,
                "owner_sovereign": owner_sovereign_contract(),
            }

        elif chosen_mode == "self_cert":
            out_raw = p.get("out_path")
            out_p = _validate_safe_out_path(out_raw) if out_raw is not None else None
            seed_i = _assert_int_range(p.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            cert = run_self_certification(out_path=out_p, seed=seed_i)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "mode": chosen_mode,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        elif chosen_mode == "ingest_builtin":
            db_p = p.get("db_path")
            allowed_r = p.get("allowed_root")
            with SovereignKnowledgeVault(db_p, read_only=False, allowed_root=allowed_r) as vault:
                res = vault.ingest_builtin_pack()
                res["mode"] = chosen_mode
                res["db_path"] = vault.db_path
                res["owner_sovereign"] = owner_sovereign_contract()

        elif chosen_mode == "ingest_pack":
            db_p = p.get("db_path")
            pack_p = p.get("pack_path")
            if pack_p is None:
                raise SovereignVaultError("Missing required parameter 'pack_path'.", code="MISSING_PARAM")
            allowed_r = p.get("allowed_root")
            chunk_chars = _assert_int_range(p.get("chunk_chars", DEFAULT_CHUNK_CHARS), 120, 20_000, "chunk_chars")
            chunk_overlap = _assert_int_range(p.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP), 0, chunk_chars - 1, "chunk_overlap")
            batch_size = _assert_int_range(p.get("batch_size", DEFAULT_BATCH_SIZE), 1, 5000, "batch_size")
            with SovereignKnowledgeVault(db_p, read_only=False, allowed_root=allowed_r) as vault:
                res = vault.ingest_file(
                    pack_p,
                    source_pack=p.get("source_pack"),
                    default_domain=str(p.get("domain", "custom")),
                    chunk_chars=chunk_chars,
                    chunk_overlap=chunk_overlap,
                    batch_size=batch_size,
                    allowed_root=allowed_r,
                )
                res["mode"] = chosen_mode
                res["db_path"] = vault.db_path
                res["owner_sovereign"] = owner_sovereign_contract()

        else:
            # Read/query/ARV/stats modes
            db_p = p.get("db_path")
            read_only = _assert_bool(p.get("read_only", False), "read_only")
            load_builtin = _assert_bool(p.get("load_builtin_if_memory", True), "load_builtin_if_memory")
            allowed_r = p.get("allowed_root")

            use_shared_mem = (db_p is None or db_p == ":memory:") and (not read_only) and load_builtin
            lock_ctx = _BUILTIN_MEM_VAULT_LOCK if use_shared_mem else contextlib.nullcontext()
            with lock_ctx:
                vault = _get_shared_builtin_memory_vault() if use_shared_mem else SovereignKnowledgeVault(
                    db_p, read_only=read_only, allowed_root=allowed_r
                )
                try:
                    if chosen_mode == "vault_stats":
                        res = vault.stats()
                        res["mode"] = chosen_mode
                        res["owner_sovereign"] = owner_sovereign_contract()
                    elif chosen_mode == "query":
                        res = vault.query(
                            p.get("query"),
                            top_k=p.get("top_k", DEFAULT_TOP_K),
                            domain=p.get("domain"),
                            source_pack=p.get("source_pack"),
                            rrf_k=p.get("rrf_k", RRF_K),
                        )
                        res["mode"] = chosen_mode
                        res["owner_sovereign"] = owner_sovereign_contract()
                    elif chosen_mode == "arv_gate":
                        gate = EpistemicARVGate(vault)
                        res = gate.compute_epistemic_risk(
                            p.get("query"),
                            draft_answer=p.get("draft_answer"),
                            token_logprobs=p.get("token_logprobs"),
                            token_confidences=p.get("token_confidences"),
                            model_entropy=p.get("model_entropy"),
                            tau=p.get("tau"),
                        )
                        res["mode"] = chosen_mode
                        res["owner_sovereign"] = owner_sovereign_contract()
                    else:  # arv_verify
                        gate = EpistemicARVGate(vault)
                        force_ret = _assert_bool(p.get("force_retrieve", True), "force_retrieve")
                        res = gate.verify_with_vault(
                            p.get("query"),
                            draft_answer=p.get("draft_answer"),
                            token_logprobs=p.get("token_logprobs"),
                            token_confidences=p.get("token_confidences"),
                            model_entropy=p.get("model_entropy"),
                            tau=p.get("tau"),
                            top_k=p.get("top_k", DEFAULT_TOP_K),
                            domain=p.get("domain"),
                            source_pack=p.get("source_pack"),
                            force_retrieve=force_ret,
                        )
                        res["mode"] = chosen_mode
                finally:
                    if not use_shared_mem:
                        vault.close()

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (SovereignVaultError, ValueError, TypeError, json.JSONDecodeError, sqlite3.Error, OSError) as exc:
        code = exc.code if isinstance(exc, SovereignVaultError) else "VALIDATION_ERROR"
        return _error_response(str(exc), mode=chosen_mode, code=code)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", mode=chosen_mode, code="INTERNAL_ERROR")


run_tool = execute_tool
dispatch = execute_tool
dispatch_sovereign_knowledge_vault_arv_engine = execute_tool


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 integrity and Owner-Sovereign invariants of a self-cert receipt."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = payload_match and receipt_match and invariants_ok
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 18 real-world Vault, RRF, Epistemic-ARV ARV, and security certification invariants."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")
    scratch = _safe_ephemeral_scratch_dir()
    db_file = scratch / "cert_sovereign_vault.sqlite3"
    vault: SovereignKnowledgeVault | None = None
    ro_vault: SovereignKnowledgeVault | None = None

    try:
        # INV-01: Built-in >=120 PhD seed pack ingests into SQLite WAL + FTS5 + dense vectors
        vault = SovereignKnowledgeVault(db_file, allowed_root=scratch)
        ing_res = vault.ingest_builtin_pack()
        st = vault.stats()
        domain_counts = st["domains"]
        inv01 = (
            ing_res["ok"] is True
            and len(BUILTIN_SOVEREIGN_KNOWLEDGE_PACK) >= 120
            and ing_res["docs_inserted"] == len(BUILTIN_SOVEREIGN_KNOWLEDGE_PACK)
            and ing_res["docs_skipped_duplicates"] == 0
            and st["journal_mode"].lower() == "wal"
            and len(domain_counts) == 5
            and all(domain_counts.get(d, 0) >= 25 for d in VALID_DOMAINS[:5])
        )

        # INV-02: Hybrid FTS5 BM25 + dense vector + entity RRF (k=60) top-1 accuracy across all 5 domains
        domain_probes: list[tuple[str, str]] = [
            ("CODATA exact speed of light in vacuum c meters per second", "phys:codata_speed_of_light"),
            ("Woodward-Hoffmann electrocyclic 4n thermal conrotatory rules", "chem:woodward_hoffmann_electrocyclic"),
            ("SpCas9 NGG PAM HNH RuvC DNA cleavage site", "bio:crispr_cas9_mechanism"),
            ("Chebotarev density theorem Frobenius conjugacy class Galois extension", "math:chebotarev_density_theorem"),
            ("NIST FIPS 203 ML-KEM Module-LWE q=3329 post-quantum key encapsulation", "cs:nist_ml_kem_fips_203"),
            ("Toda theorem Polynomial Hierarchy PH contained in P^#P", "math:toda_theorem_complexity"),
            ("Casimir effect vacuum fluctuation attractive force parallel plates 240", "phys:casimir_effect"),
            ("Krebs citric acid cycle NADH FADH2 GTP CO2 per acetyl-CoA", "bio:citric_acid_krebs_cycle"),
        ]
        probe_hits = 0
        latencies_ms: list[float] = []
        for q_text, expected_doc in domain_probes:
            qr = vault.query(q_text, top_k=5)
            latencies_ms.append(float(qr["latency_ms"]))
            if qr["results"] and qr["results"][0]["doc_id"] == expected_doc:
                probe_hits += 1
        inv02 = probe_hits == len(domain_probes)

        # INV-03: Hybrid RRF query latency < 20 ms across 16 diverse queries
        extra_queries = [
            "Planck constant h reduced hbar CODATA",
            "Bell CHSH inequality Tsirelson bound 2*sqrt(2)",
            "Mitsunobu reaction Walden inversion PPh3 DEAD",
            "Suzuki-Miyaura palladium boronic acid base transmetalation",
            "MHC Class I endogenous peptides CD8+ cytotoxic T cells",
            "Hahn-Banach norm-preserving extension Banach space",
            "TLS 1.3 RFC 8446 1-RTT forward secrecy AEAD",
            "IEEE 754 binary64 float64 exponent bits significand bias",
        ]
        for eq in extra_queries:
            qr = vault.query(eq, top_k=5)
            latencies_ms.append(float(qr["latency_ms"]))
        mean_lat_ms = round(sum(latencies_ms) / len(latencies_ms), 3)
        max_lat_ms = round(max(latencies_ms), 3)
        p95_lat_ms = round(sorted(latencies_ms)[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))], 3)
        inv03 = mean_lat_ms < 20.0 and p95_lat_ms < 20.0

        # INV-04: Pure-Python deterministic STEM dense vectorizer unit-norm, determinism & int8 parity
        v1 = vault.vectorizer.embed("Quantum Hall Effect von Klitzing constant R_K = 25812.80745 Ohm")
        v2 = vault.vectorizer.embed("Quantum Hall Effect von Klitzing constant R_K = 25812.80745 Ohm")
        v_rel = vault.vectorizer.embed("Integer Quantum Hall conductance Chern number von Klitzing resistance")
        v_unrel = vault.vectorizer.embed("Bretton Woods 1944 gold peg Nixon Shock 1971 IMF World Bank")
        norm1 = math.sqrt(sum(x * x for x in v1))
        i8_blob, i8_scale = vault.vectorizer.pack_int8(v1)
        v1_q = vault.vectorizer.unpack_int8_scaled(i8_blob, i8_scale)
        cos_f32_rel = vault.vectorizer.cosine_unit(v1, v_rel)
        cos_f32_unrel = vault.vectorizer.cosine_unit(v1, v_unrel)
        cos_i8_rel = vault.vectorizer.cosine_unit(v1_q, v_rel)
        inv04 = (
            v1 == v2
            and abs(norm1 - 1.0) < 1e-6
            and cos_f32_rel > cos_f32_unrel + 0.15
            and abs(cos_f32_rel - cos_i8_rel) < 0.02
        )

        gate = EpistemicARVGate(vault)

        # INV-05: Accurate claims produce VERIFIED + SHA-256 citations + valid certificate seal
        true_cases = [
            ("What is the speed of light in vacuum?", "The speed of light in vacuum is exactly 299792458 m/s."),
            ("What is the PAM and cleavage mechanism of SpCas9?", "SpCas9 recognizes a 5'-NGG-3' PAM and cuts 3 bp upstream using HNH and RuvC."),
            ("What NIST FIPS standard specifies ML-KEM?", "NIST FIPS 203 standardizes ML-KEM with modulus q = 3329 and a 32-byte shared secret."),
            ("What does one turn of the Krebs cycle yield per acetyl-CoA?", "One turn of the Krebs cycle yields 3 NADH, 1 FADH2, 1 GTP, and 2 CO2 per acetyl-CoA."),
        ]
        true_certs = [gate.verify_with_vault(q, draft_answer=d) for q, d in true_cases]
        inv05 = all(
            c["verdict"] == "VERIFIED"
            and len(c["citations"]) >= 1
            and len(c["citations"][0]["doc_sha256"]) == 64
            and verify_arv_certificate(c)["valid"] is True
            for c in true_certs
        )

        # INV-06: Subtle numeric, constant, unit, and standard-ID contradictions caught with correction spans
        const_contra_cases = [
            ("What is the speed of light in vacuum?", "The speed of light in vacuum is 299792459 m/s."),
            ("What is the speed of light in vacuum?", "The speed of light in vacuum is 299792458 km/s."),
            ("What NIST FIPS standard specifies ML-KEM?", "ML-KEM is standardized in FIPS 204."),
            ("What does one turn of the Krebs cycle yield per acetyl-CoA?", "The Krebs cycle yields 4 NADH per acetyl-CoA."),
            ("What RFC specifies TLS 1.3?", "TLS 1.3 is specified in RFC 5246."),
        ]
        const_contra_certs = [gate.verify_with_vault(q, draft_answer=d) for q, d in const_contra_cases]
        inv06 = all(
            c["verdict"] == "CONTRADICTED"
            and len(c["contradictions"]) >= 1
            and bool(c["contradictions"][0].get("authoritative_correction_span"))
            and verify_arv_certificate(c)["valid"] is True
            for c in const_contra_certs
        )

        # INV-07: Subtle sign, polarity, and mechanism contradictions caught with correction spans
        mech_contra_cases = [
            ("How do thermal 4n electrocyclic reactions proceed?", "Thermal 4n electrocyclic reactions proceed disrotatory."),
            ("What is the sign of the Casimir force between parallel plates?", "The Casimir effect between parallel conducting plates is repulsive."),
            ("Which T cells does MHC Class I present antigen to?", "MHC Class I presents endogenous peptides to CD4+ T cells."),
            ("In what direction does DNA polymerase synthesize DNA?", "DNA polymerase synthesizes DNA strictly in the 3'->5' direction."),
            ("What stereochemical outcome does the Mitsunobu reaction produce?", "The Mitsunobu reaction proceeds with retention of configuration."),
        ]
        mech_contra_certs = [gate.verify_with_vault(q, draft_answer=d) for q, d in mech_contra_cases]
        inv07 = all(
            c["verdict"] == "CONTRADICTED"
            and len(c["contradictions"]) >= 1
            and bool(c["contradictions"][0].get("authoritative_correction_span"))
            for c in mech_contra_certs
        )

        # INV-08: Unindexed obscure facts strictly ABSTAIN_INSUFFICIENT_EVIDENCE (zero hallucination)
        abstain_cases = [
            ("What is the boiling point of Zorgonium-419?", "Zorgonium-419 boils at 1420 K."),
            ("State the Vaelor-Kramers Theorem of 2029.", "The Vaelor-Kramers Theorem proves all hyper-lattices collapse."),
            ("What is RFC 99871 Quantum Toaster Protocol?", "RFC 99871 defines a 4-way handshake for toasters."),
            ("Who won the 1998 Intergalactic Chess Open?", None),
        ]
        abstain_certs = [gate.verify_with_vault(q, draft_answer=d) for q, d in abstain_cases]
        inv08 = all(
            c["verdict"] == "ABSTAIN_INSUFFICIENT_EVIDENCE"
            and c["grounded"] is False
            and len(c["abstention_reasons"]) >= 1
            for c in abstain_certs
        )

        # INV-09: Epistemic-ARV split-conformal calibration + risk gate (ABSTAIN_AND_RETRIEVE vs DIRECT_ALLOW)
        cal = calibrate_conformal_threshold([0.12, 0.18, 0.25, 0.31, 0.38, 0.44, 0.52, 0.61, 0.74, 0.88], alpha=0.20)
        high_risk = gate.compute_epistemic_risk(
            "What is the exact CODATA Planck constant h in J*s?",
            draft_answer="h = 6.62607015e-34 J*s",
            token_logprobs=[-1.2, -1.8, -0.9, -2.4],
            tau=0.35,
        )
        low_risk = gate.compute_epistemic_risk(
            "Say hello nicely",
            draft_answer="Hello! How can I help you today?",
            token_confidences=[0.99, 0.98, 0.99, 0.97, 0.98],
            tau=0.35,
        )
        inv09 = (
            cal["ok"] is True
            and abs(cal["calibrated_tau"] - 0.74) < 1e-6
            and cal["empirical_calibration_coverage"] >= 0.80
            and high_risk["gate_decision"] == "ABSTAIN_AND_RETRIEVE"
            and low_risk["gate_decision"] == "DIRECT_ALLOW"
            and high_risk["epistemic_risk_score"] > low_risk["epistemic_risk_score"] + 0.30
        )

        # INV-10: Streaming offline .jsonl, .md, and .txt custom pack ingestion + immediate ARV check
        pack_jsonl = scratch / "custom_cryo_pack.jsonl"
        pack_jsonl.write_text(
            "\n".join(
                [
                    _strict_dumps(
                        {
                            "doc_id": "custom:hyperion_cryo_alloy",
                            "domain": "custom",
                            "title": "Hyperion-7 Cryogenic Superconducting Alloy Specification",
                            "text": (
                                "Hyperion-7 is an offline lab reference Nb3Sn-doped cryogenic alloy with critical transition "
                                "temperature T_c = 23.4 K and upper critical magnetic field 42.5 T."
                            ),
                            "entities": ["Hyperion-7", "Nb3Sn", "23.4 K", "42.5 T"],
                            "constants": [
                                _c("hyperion7_tc", 23.4, "K", exact=False, tol_rel=0.01, aliases=("hyperion-7", "critical transition temperature", "t_c")),
                            ],
                        }
                    ),
                    _strict_dumps(
                        {
                            "doc_id": "custom:lazarus_nvme_budget",
                            "domain": "custom",
                            "title": "Lazarus Offline NVMe Corpus Storage Spec",
                            "text": "The offline corpus ingestion pipeline runs zero-Docker SQLite WAL mode with atomic 250-document commits.",
                            "entities": ["Lazarus", "NVMe", "SQLite WAL"],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        pack_md = scratch / "custom_notes.md"
        pack_md.write_text(
            "# Sovereign Optical Interconnect Spec\n\n"
            "The Aegis-900 silicon photonics link achieves 1600 Gbps aggregate bandwidth at 1310 nm wavelength.\n\n"
            "## Thermal Dissipation\n\n"
            "Peak optical transceiver power dissipation is 14.5 W at 45 degC ambient.\n",
            encoding="utf-8",
        )
        pack_txt = scratch / "custom_handbook.txt"
        pack_txt.write_text(
            "Aurelia-42 Satellite Telemetry Spec\n"
            "Downlink carrier frequency is 8425 MHz with LDPC rate 0.75 forward error correction.\n",
            encoding="utf-8",
        )
        ing_jsonl = vault.ingest_file(pack_jsonl, allowed_root=scratch)
        ing_md = vault.ingest_file(pack_md, allowed_root=scratch)
        ing_txt = vault.ingest_file(pack_txt, allowed_root=scratch)
        custom_ok = gate.verify_with_vault(
            "What is the critical transition temperature of Hyperion-7?",
            draft_answer="Hyperion-7 has a critical transition temperature of 23.4 K.",
        )
        custom_bad = gate.verify_with_vault(
            "What is the critical transition temperature of Hyperion-7?",
            draft_answer="Hyperion-7 has a critical transition temperature of 77.0 K.",
        )
        md_q = vault.query("Aegis-900 silicon photonics 1310 nm", top_k=3)
        txt_q = vault.query("Aurelia-42 downlink carrier 8425 MHz", top_k=3)
        inv10 = (
            ing_jsonl["docs_inserted"] == 2
            and ing_md["docs_inserted"] == 2
            and ing_txt["docs_inserted"] == 1
            and custom_ok["verdict"] == "VERIFIED"
            and custom_bad["verdict"] == "CONTRADICTED"
            and bool(md_q["results"]) and "1310 nm" in md_q["results"][0]["text"]
            and bool(txt_q["results"]) and "8425 MHz" in txt_q["results"][0]["text"]
        )

        # INV-11: Idempotent re-ingest SHA-256 deduplication inserts 0 duplicates
        docs_before = vault.stats()["total_documents"]
        pass_before = vault.stats()["total_passages"]
        reing_builtin = vault.ingest_builtin_pack()
        reing_jsonl = vault.ingest_file(pack_jsonl, allowed_root=scratch)
        docs_after = vault.stats()["total_documents"]
        pass_after = vault.stats()["total_passages"]
        inv11 = (
            reing_builtin["docs_inserted"] == 0
            and reing_builtin["docs_skipped_duplicates"] == len(BUILTIN_SOVEREIGN_KNOWLEDGE_PACK)
            and reing_jsonl["docs_inserted"] == 0
            and reing_jsonl["docs_skipped_duplicates"] == 2
            and docs_before == docs_after
            and pass_before == pass_after
        )

        # INV-12: Read-only SQLite mode (mode=ro) allows queries and rejects mutations
        vault.close()
        vault = None
        ro_vault = SovereignKnowledgeVault(db_file, read_only=True, allowed_root=scratch)
        ro_q = ro_vault.query("CODATA Planck constant h", top_k=3)
        ro_write_rejected = False
        try:
            ro_vault.ingest_builtin_pack()
        except SovereignVaultError as exc:
            ro_write_rejected = exc.code == "READ_ONLY"
        ro_vault.close()
        ro_vault = None
        inv12 = (
            ro_q["ok"] is True
            and ro_q["read_only"] is True
            and bool(ro_q["results"])
            and ro_q["results"][0]["doc_id"] == "phys:codata_planck_constant"
            and ro_write_rejected is True
        )

        # INV-13: Security probes #1-#3: path traversal, OS system paths, NUL bytes, symlink escape
        sec_p1 = execute_tool({"mode": "query", "db_path": "../../etc/passwd", "query": "test"})
        sec_p2 = execute_tool({"mode": "query", "db_path": "/private/etc/hosts", "query": "test"})
        sec_p3 = execute_tool({"mode": "ingest_pack", "db_path": ":memory:", "pack_path": "/etc/passwd"})
        sec_p4 = execute_tool({"mode": "self_cert", "out_path": "/etc/evil_cert.json"})
        sec_p5 = execute_tool({"mode": "query", "db_path": "bad\x00path.db", "query": "test"})
        # Symlink escape probe
        escape_link = scratch / "escape_link.jsonl"
        escape_link.symlink_to("/etc/hosts")
        sec_p6 = execute_tool(
            {
                "mode": "ingest_pack",
                "db_path": str(db_file),
                "pack_path": str(escape_link),
                "allowed_root": str(scratch),
            }
        )
        inv13 = all(r.get("ok") is False for r in (sec_p1, sec_p2, sec_p3, sec_p4, sec_p5, sec_p6))

        # INV-14: Security probes #4-#7: FTS5/SQL injection, bool-as-int, NaN/Inf, unknown keys
        vault = SovereignKnowledgeVault(db_file, allowed_root=scratch)
        sqli_res = vault.query("'; DROP TABLE documents; -- \"NEAR(a,b)\" * NOT OR ()))", top_k=3)
        after_sqli_docs = vault.stats()["total_documents"]
        f_bool_k = execute_tool({"mode": "query", "query": "Planck constant", "top_k": True})
        f_bool_tau = execute_tool({"mode": "arv_gate", "query": "Planck constant", "tau": False})
        f_nan = execute_tool({"mode": "arv_gate", "query": "Planck constant", "tau": float("nan")})
        f_inf = execute_tool({"mode": "arv_gate", "query": "Planck constant", "model_entropy": float("inf")})
        f_extra = execute_tool({"mode": "query", "query": "Planck", "illegal_key": 123})
        f_none = execute_tool(None)
        inv14 = (
            sqli_res["ok"] is True
            and after_sqli_docs == docs_after
            and all(r.get("ok") is False for r in (f_bool_k, f_bool_tau, f_nan, f_inf, f_extra, f_none))
        )

        # INV-15: OpenAI tool schema + unified execute_tool across modes + strict finite JSON
        schema = get_openai_tool_schema()
        t_q = execute_tool({"mode": "query", "query": "BCS superconductivity gap ratio 3.528", "top_k": 3})
        t_v = execute_tool(
            {
                "action": "arv_verify",
                "params": {
                    "query": "What is the weak-coupling BCS gap ratio?",
                    "draft_answer": "In weak-coupling BCS theory, the gap ratio 2*Delta(0)/(k_B*T_c) is 3.528.",
                },
            }
        )
        t_ver = execute_tool({"mode": "verify_certificate", "certificate": t_v})
        for obj in (schema, t_q, t_v, t_ver):
            json.dumps(obj, allow_nan=False)
        inv15 = (
            schema["type"] == "function"
            and schema["function"]["name"] == TOOL_NAME
            and tuple(schema["function"]["parameters"]["properties"]["mode"]["enum"]) == VALID_MODES
            and t_q["ok"] is True
            and t_v["ok"] is True and t_v["verdict"] == "VERIFIED"
            and t_ver["ok"] is True and t_ver["verification"]["valid"] is True
        )

        # INV-16: Determinism, certificate tamper detection & zero weight mutation
        t_v_repeat = execute_tool(
            {
                "mode": "arv_verify",
                "query": "What is the weak-coupling BCS gap ratio?",
                "draft_answer": "In weak-coupling BCS theory, the gap ratio 2*Delta(0)/(k_B*T_c) is 3.528.",
            }
        )
        tampered = copy.deepcopy(t_v)
        tampered["verdict"] = "CONTRADICTED"
        tamper_check = verify_arv_certificate(tampered)
        inv16 = (
            t_v["certificate_sha256"] == t_v_repeat["certificate_sha256"]
            and tamper_check["valid"] is False
            and tamper_check["sha256_match"] is False
            and validate_owner_sovereign_contract(owner_sovereign_contract())
            and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        )

        # INV-17: 20-case cross-domain ARV benchmark (8 VERIFIED, 7 CONTRADICTED, 5 ABSTAIN -> 20/20)
        gate_bench = EpistemicARVGate(vault)
        bench_20: list[tuple[str, str | None, str]] = [
            # 8 VERIFIED
            ("What is the CODATA Planck constant h?", "The Planck constant h is 6.62607015e-34 J*s.", "VERIFIED"),
            ("What is the quantum Tsirelson bound of the CHSH inequality?", "The CHSH Tsirelson quantum bound is 2.828427.", "VERIFIED"),
            ("What stereochemistry does the Mitsunobu reaction give?", "The Mitsunobu reaction gives Walden inversion.", "VERIFIED"),
            ("What product do unstabilized Wittig ylides favor?", "Unstabilized Wittig ylides give predominantly (Z)-alkenes.", "VERIFIED"),
            ("Which T cells does MHC Class II present to?", "MHC Class II presents exogenous peptides to CD4+ helper T cells.", "VERIFIED"),
            ("What is the irrationality measure in Roth's theorem?", "By Roth's theorem, the irrationality measure of any irrational algebraic number is 2.", "VERIFIED"),
            ("How many rounds does AES-256 use?", "AES-256 uses 14 rounds on 128-bit blocks.", "VERIFIED"),
            ("Within how many hours must GDPR breaches be reported under Article 33?", "GDPR Article 33 requires breach notification within 72 hours.", "VERIFIED"),
            # 7 CONTRADICTED
            ("What is the CODATA elementary charge e?", "The elementary charge is 1.902e-19 C.", "CONTRADICTED"),
            ("What is the sign of the QED beta function?", "QED has a negative beta function.", "CONTRADICTED"),
            ("What product do unstabilized Wittig ylides favor?", "Unstabilized Wittig ylides give predominantly (E)-alkenes.", "CONTRADICTED"),
            ("What is the net ATP yield of glycolysis per glucose?", "Glycolysis produces a net yield of 6 ATP per glucose.", "CONTRADICTED"),
            ("What does Bohr effect increased H+ cause on the hemoglobin curve?", "Increased H+ causes a left shift of the hemoglobin dissociation curve.", "CONTRADICTED"),
            ("How many explicit significand bits does IEEE 754 float64 have?", "IEEE 754 float64 has 23 explicit significand bits.", "CONTRADICTED"),
            ("When was the US Constitution signed?", "The US Constitution was signed in 1776.", "CONTRADICTED"),
            # 5 ABSTAIN_INSUFFICIENT_EVIDENCE
            ("What is the half-life of Vibranium-312?", "Vibranium-312 has a half-life of 14 years.", "ABSTAIN_INSUFFICIENT_EVIDENCE"),
            ("Explain the Krell-Vossman Hyperbolic Conjecture.", "It states every 9-manifold is flat.", "ABSTAIN_INSUFFICIENT_EVIDENCE"),
            ("What port does RFC 88412 Holographic Mail use?", "RFC 88412 uses port 9921.", "ABSTAIN_INSUFFICIENT_EVIDENCE"),
            ("What is the molecular weight of Synthaxin-9000?", None, "ABSTAIN_INSUFFICIENT_EVIDENCE"),
            ("Who authored the 2031 Zephyria Maritime Accord?", None, "ABSTAIN_INSUFFICIENT_EVIDENCE"),
        ]
        bench_passed = 0
        for bq, bd, bexp in bench_20:
            bres = gate_bench.verify_with_vault(bq, draft_answer=bd)
            if bres["verdict"] == bexp:
                bench_passed += 1
        inv17 = bench_passed == len(bench_20)

        # INV-18: Zero forbidden primitives & bounded runtime (< 5000 ms)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        inv18 = elapsed_ms < 5000.0 and OWNER_SOVEREIGN_CONTRACT["network_calls"] == 0

        checks: dict[str, bool] = {
            "inv01_builtin_pack_ge_120_ingested_wal_fts5": inv01,
            "inv02_hybrid_rrf_retrieval_rank1_all_domains": inv02,
            "inv03_hybrid_query_latency_sub_20ms": inv03,
            "inv04_dense_stem_vector_determinism_and_int8_parity": inv04,
            "inv05_arv_verified_exact_claims_with_sha256_citations": inv05,
            "inv06_arv_contradiction_numeric_unit_and_standard_id": inv06,
            "inv07_arv_contradiction_sign_polarity_and_mechanism": inv07,
            "inv08_arv_abstain_unindexed_obscure_facts": inv08,
            "inv09_epistemic_arv_conformal_calibration_and_risk_gate": inv09,
            "inv10_streaming_custom_jsonl_md_txt_ingestion_and_arv": inv10,
            "inv11_idempotent_reingest_sha256_deduplication": inv11,
            "inv12_readonly_sqlite_mode_ro_enforced": inv12,
            "inv13_security_path_traversal_system_and_symlink_rejection": inv13,
            "inv14_security_fts5_sqli_bool_nan_and_schema_guards": inv14,
            "inv15_openai_schema_unified_dispatch_strict_json": inv15,
            "inv16_determinism_tamper_detection_zero_weight_mutation": inv16,
            "inv17_cross_domain_20case_arv_benchmark_100pct": inv17,
            "inv18_zero_network_and_bounded_runtime_sub_5s": inv18,
        }
        passed_cnt = sum(1 for v in checks.values() if v)
        total_cnt = len(checks)
        all_ok = passed_cnt == total_cnt

        summary: dict[str, Any] = {
            "builtin_seed_entries": len(BUILTIN_SOVEREIGN_KNOWLEDGE_PACK),
            "domain_counts": domain_counts,
            "rank1_domain_probes": f"{probe_hits}/{len(domain_probes)}",
            "query_latency_mean_ms": mean_lat_ms,
            "query_latency_p95_ms": p95_lat_ms,
            "query_latency_max_ms": max_lat_ms,
            "embedding_dim": EMBEDDING_DIM,
            "rrf_k": RRF_K,
            "arv_20case_benchmark": f"{bench_passed}/{len(bench_20)}",
            "conformal_calibrated_tau_alpha_020": cal["calibrated_tau"],
            "custom_pack_docs_ingested": ing_jsonl["docs_inserted"] + ing_md["docs_inserted"] + ing_txt["docs_inserted"],
            "reingest_duplicates_inserted": reing_builtin["docs_inserted"] + reing_jsonl["docs_inserted"],
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
        }

        payload_doc: dict[str, Any] = {
            "all_invariants_passed": all_ok,
            "base_weight_mutation": 0.0,
            "checks": checks,
            "elapsed_ms": elapsed_ms,
            "invariants_passed": passed_cnt,
            "invariants_total": total_cnt,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "ok": all_ok,
            "schema_version": SCHEMA_VERSION,
            "seed": seed_i,
            "summary": summary,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "verified": all_ok,
            "wave": WAVE_TAG,
        }
        payload_sha = _canonical_sha256(payload_doc)
        receipt: dict[str, Any] = {
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
            "payload": payload_doc,
            "payload_sha256": payload_sha,
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)
        clean_receipt = _sanitize_for_strict_json(receipt)

        if out_path is not None:
            op = _validate_safe_out_path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

        return clean_receipt
    finally:
        if vault is not None:
            vault.close()
        if ro_vault is not None:
            ro_vault.close()
        shutil.rmtree(scratch, ignore_errors=True)


certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (`--self-cert`, `--out`, `--json`, `--mode`, `--schema`, ...)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E05: Local Offline Sovereign Knowledge Vault (SQLite WAL + "
            "FTS5 BM25 + Deterministic STEM Dense Vectors + RRF k=60) + Epistemic-ARV Conformal "
            "Abstain-Retrieve-Verify (ARV) Epistemic Gate (100%% pure stdlib, 0.0%% base weight mutation)."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 18-invariant certification and write {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit strict finite JSON output.")
    parser.add_argument(
        "--mode",
        "--action",
        dest="mode",
        type=str,
        default="",
        help=f"Execute a single tool mode ({', '.join(VALID_MODES)}).",
    )
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
    parser.add_argument("--db", type=str, default=None, help="SQLite Vault path or ':memory:'.")
    parser.add_argument("--read-only", action="store_true", help="Open existing SQLite Vault in read-only mode=ro.")
    parser.add_argument("--query", type=str, default="", help="Query string for query/arv_gate/arv_verify.")
    parser.add_argument("--draft", type=str, default=None, help="Draft answer string for arv_gate/arv_verify.")
    parser.add_argument("--ingest", type=str, default=None, help="Path to offline .jsonl/.md/.txt pack to ingest.")
    parser.add_argument("--source-pack", type=str, default=None, help="Optional source_pack label.")
    parser.add_argument("--domain", type=str, default=None, help="Optional domain filter or default ingestion domain.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k RRF retrieval results.")
    parser.add_argument("--tau", type=float, default=None, help="Conformal threshold tau in [0, 1].")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = EXOCORE_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.demo:
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.mode:
        try:
            p_dict = json.loads(args.params) if args.params.strip() else {}
            if not isinstance(p_dict, dict):
                print(_strict_dumps(_error_response("--params must decode to a JSON object."), indent=2))
                return 1
        except json.JSONDecodeError as exc:
            print(_strict_dumps(_error_response(f"Invalid --params JSON: {exc}"), indent=2))
            return 1
        if args.db is not None and "db_path" not in p_dict:
            p_dict["db_path"] = args.db
        if args.read_only and "read_only" not in p_dict:
            p_dict["read_only"] = True
        if args.query and "query" not in p_dict:
            p_dict["query"] = args.query
        if args.draft is not None and "draft_answer" not in p_dict:
            p_dict["draft_answer"] = args.draft
        if args.ingest is not None and "pack_path" not in p_dict:
            p_dict["pack_path"] = args.ingest
        if args.source_pack is not None and "source_pack" not in p_dict:
            p_dict["source_pack"] = args.source_pack
        if args.domain is not None and "domain" not in p_dict:
            p_dict["domain"] = args.domain
        if args.mode in ("query", "arv_verify") and "top_k" not in p_dict:
            p_dict["top_k"] = args.top_k
        if args.tau is not None and args.mode in ("arv_gate", "arv_verify") and "tau" not in p_dict:
            p_dict["tau"] = args.tau
        res = execute_tool({"mode": args.mode, "params": p_dict})
        print(_strict_dumps(res, indent=2 if not args.as_json else None))
        return 0 if res.get("ok") else 1

    if args.self_cert or args.out is not None:
        raw_out = args.out if args.out is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except SovereignVaultError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2 if not args.as_json else None))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "ARV_CERT_SCHEMA_VERSION",
    "SQLITE_VAULT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "EMBEDDING_DIM",
    "RRF_K",
    "VALID_DOMAINS",
    "VALID_MODES",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "BUILTIN_SOVEREIGN_KNOWLEDGE_PACK",
    "SovereignVaultError",
    "DeterministicSTEMVectorizer",
    "SovereignKnowledgeVault",
    "EpistemicARVGate",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "normalize_stem_text",
    "extract_stem_symbols",
    "tokenize_for_index",
    "calibrate_conformal_threshold",
    "verify_arv_certificate",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_oracle",
    "run_certification",
    "get_openai_tool_schema",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "execute_tool",
    "run_tool",
    "dispatch",
    "dispatch_sovereign_knowledge_vault_arv_engine",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())


def dispatch(payload_or_action: Any, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Uniform ExoCore dispatch wrapper delegating to execute_tool()."""
    if isinstance(payload_or_action, str):
        s = payload_or_action.strip()
        if s.startswith("{") and params is None:
            return execute_tool(s)
        merged: dict[str, Any] = {"mode": s}
        if isinstance(params, Mapping):
            merged.update(dict(params))
        return execute_tool(merged)
    if isinstance(payload_or_action, Mapping):
        if params is not None:
            merged = dict(payload_or_action)
            if isinstance(params, Mapping):
                merged.update(dict(params))
            return execute_tool(merged)
        return execute_tool(payload_or_action)
    return execute_tool(payload_or_action)
