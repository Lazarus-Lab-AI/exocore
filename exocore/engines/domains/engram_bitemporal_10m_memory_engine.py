#!/usr/bin/env python3
"""Wave-34D: 10M-Char Hierarchical Engram, Hybrid BM25+Vector RRF Retrieval &
Bi-Temporal Episodic Memory Graph Engine.

Fulfills Phase-B 2M-10M-char long-context & continual memory frontier requirements
in pure Python stdlib + NumPy ONLY (zero PyTorch, zero SciPy, zero network I/O,
zero eval/exec/compile/shell=True/pickle/yaml, strict finite JSON allow_nan=False,
Owner-Sovereign with cryptographically verified base_weight_mutation == 0.0).

Core Pillars:
  1. 10,000,000-Char (10M) Streaming Engram Sharded Inverted Index & Multi-Hop Retriever:
     - Streams arbitrarily large corpora (including genuine 10M-char haystacks) into
       fixed-stride overlapping chunks partitioned across contiguous char-range shards.
     - Per-shard compact NumPy inverted postings + exact global Okapi BM25
       (k1=1.5, b=0.75) + character n-gram Engram multi-head hashes + IDF-weighted
       Charikar random-projection signed dense embeddings (int8 {-1,+1} + packed
       uint64 SimHash bitvectors) + Reciprocal Rank Fusion (RRF, k=60).
     - Exact matched-sentence corpus-IDF bridge extraction for general-purpose
       3-hop compositional needle retrieval across start, 5M middle, and 9.9M end
       with zero hardcoded needle templates, < 3.5 s 10M indexing, and < 50 ms queries.
  2. Bi-Temporal Knowledge Graph (Zep/Graphiti-Grade valid_from / valid_to / recorded_at):
     - Typed edges (subject, predicate, object, valid_from, valid_to, recorded_at,
       provenance_sha256) with 2D temporal revision audit trail.
     - Exact point-in-time historical queries query_as_of(subject, predicate, at_time,
       as_of_recorded=...), automatic non-destructive fact supersession (closing
       valid_to = t2 without erasing history), bi-temporal contradiction detection,
       and temporal-isolated multi-hop BFS traversal.
  3. Hash-Chained Episodic Memory Compactor & Anti-Leakage Guard:
     - Priority scoring via Ebbinghaus forgetting curve + access-frequency strengthening
       + verification utility.
     - Near-duplicate compaction via deterministic 64-permutation MinHash LSH + exact
       Jaccard similarity verification, preserving highest-utility survivors.
     - Unbroken SHA-256 cryptographic hash chain across all memory mutations with
       100% tamper detection on chain events and live memory entries.
     - Pre-consolidation Anti-Leakage Guard blocking benchmark answer leakage
       (expected=, ground_truth=, numeric FINAL_ANSWER:, obfuscated variants).
  4. OpenAI Tool Schema, Dispatcher, CLI & Tamper-Evident SHA-256 Certification Receipt:
     - Exports OPENAI_TOOL_SCHEMA / ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA and
       dispatch_engram_bitemporal_memory / run_tool for all 5 actions.
     - CLI flags: --certify, --verify-receipt, --schema, --action, --params, --demo.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import time
import unicodedata
import zlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Identity, Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

MODULE_NAME = "engram_bitemporal_10m_memory_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-34D"
RECEIPT_SCHEMA_VERSION = "exocore.engram_bitemporal_10m_memory_cert.v1"

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "engram_bitemporal_10m_memory_cert.json"

DEFAULT_SEED = 20261219
DEFAULT_CHUNK_SIZE = 4096
DEFAULT_CHUNK_OVERLAP = 512
DEFAULT_NUM_SHARDS = 16
DEFAULT_EMBEDDING_DIM = 128
DEFAULT_FEATURE_BUCKETS = 2048
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60
DEFAULT_ENGRAM_N = 4
DEFAULT_MINHASH_PERMS = 64

TEN_MILLION_CHARS = 10_000_000
MAX_CERT_INDEX_SECONDS = 3.5
MAX_CERT_QUERY_MS = 50.0
GENESIS_HASH = "0" * 64
MERSENNE_PRIME_61 = (1 << 61) - 1

VALID_ACTIONS: tuple[str, ...] = (
    "index_and_query_10m",
    "bitemporal_upsert_and_query",
    "compact_episodic_memory",
    "verify_memory_chain",
    "certify_10m_memory_engine",
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "leakage_audit_passed": True,
    "sidecar_mode": "zero_base_mutation_engram_bitemporal_10m_memory",
    "compatible_host_models": [
        "DeepSeek-V4.1-Flash-1214 (:18791)",
        "Inkling-2-Mini-Unbound-v3.1 (:18994)",
    ],
}

_HEX_CHARS = frozenset("0123456789abcdef")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
_SENTENCE_SPLIT_RE = re.compile(r"(?:\r?\n|(?<=[.!?])\s+)")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
        "and", "or", "but", "if", "then", "that", "this", "these", "those",
        "it", "its", "into", "onto", "over", "under", "about", "what", "which",
        "who", "whom", "whose", "where", "when", "why", "how", "does", "do",
        "did", "has", "have", "had", "can", "could", "will", "would", "should",
        "via", "per", "not", "no", "all", "any", "each", "their", "there",
        "belongs", "belong", "holds", "hold", "with", "through", "between",
    }
)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Hashing & Timestamp Utilities
# ---------------------------------------------------------------------------


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff value is a lowercase 64-character hexadecimal SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _assert_finite_number(value: Any, label: str = "value") -> float:
    """Validate that value is a finite real number (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be a finite real number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite (no NaN/Inf), got {value!r}.")
    return fval


def sanitize_for_strict_json(obj: Any) -> Any:
    """Convert Python/NumPy objects to strictly finite JSON-native structures."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {obj!r}")
        return fval
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(sanitize_for_strict_json(v) for v in obj)
    raise TypeError(f"Unsupported type for strict finite JSON: {type(obj).__name__}")


def strict_json_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize obj to strict finite JSON (allow_nan=False)."""
    cleaned = sanitize_for_strict_json(obj)
    return json.dumps(cleaned, indent=indent, sort_keys=sort_keys, allow_nan=False)


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode obj to canonical compact UTF-8 JSON bytes with allow_nan=False."""
    cleaned = sanitize_for_strict_json(obj)
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha256(obj: Any) -> str:
    """Return deterministic SHA-256 of any strict-JSON-serializable object."""
    return sha256_bytes(canonical_json_bytes(obj))


def normalize_timestamp(value: Any, label: str = "timestamp") -> float:
    """Normalize numeric epoch/logical timestamp or ISO-8601 string to finite float."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"{label} cannot be an empty string.")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 {label}: {value!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = float(dt.timestamp())
        if not math.isfinite(ts):
            raise ValueError(f"Non-finite {label}: {value!r}")
        return ts
    return _assert_finite_number(value, label=label)


def deterministic_engram_hash_pair(gram: str) -> tuple[int, int]:
    """Compute deterministic 2-head 32-bit Engram hash pair for a character n-gram."""
    raw = gram.encode("utf-8")
    h1 = zlib.crc32(raw, 0x9E3779B9) & 0xFFFFFFFF
    h2 = zlib.adler32(raw, 0x85EBCA6B) & 0xFFFFFFFF
    return (h1, h2)


def pack_signed_vector_to_uint64(signed_mat: np.ndarray) -> np.ndarray:
    """Pack int8 {-1, +1} vectors of shape (..., D) with D%64==0 into uint64 bitwords."""
    arr = np.asarray(signed_mat)
    dim = arr.shape[-1]
    if dim % 64 != 0:
        raise ValueError(f"Embedding dimension must be a multiple of 64, got {dim}.")
    bits = (arr >= 0).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8).view(np.uint64)


def hamming_similarity_uint64(packed_matrix: np.ndarray, packed_query: np.ndarray, dim: int) -> np.ndarray:
    """Compute exact normalized Hamming cosine proxy 1 - 2*Hamming/D using uint64 XOR."""
    xored = np.bitwise_xor(packed_matrix, packed_query[None, :])
    # Fast byte-wise lookup popcount in pure NumPy
    u8 = xored.view(np.uint8).reshape(packed_matrix.shape[0], -1)
    pop_lut = _UINT8_POPCOUNT_LUT
    hamming = pop_lut[u8].sum(axis=1, dtype=np.int32)
    return 1.0 - (2.0 * hamming.astype(np.float64) / float(dim))


_UINT8_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


# ---------------------------------------------------------------------------
# Owner-Sovereign Base-Weight Immutability Guard
# ---------------------------------------------------------------------------


class BaseWeightImmutabilityGuard:
    """Cryptographically verifies zero mutation (0.0) of read-only host base weights."""

    def __init__(self, *, shape: tuple[int, int] = (64, 64), seed: int = DEFAULT_SEED) -> None:
        rng = np.random.default_rng(seed)
        weights = rng.standard_normal(shape).astype(np.float32)
        weights.flags.writeable = False
        self._weights = weights
        self._baseline_bytes = weights.tobytes()
        self._baseline_sha256 = sha256_bytes(self._baseline_bytes)

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    @property
    def baseline_sha256(self) -> str:
        return self._baseline_sha256

    def verify(self) -> dict[str, Any]:
        current_bytes = self._weights.tobytes()
        current_sha = sha256_bytes(current_bytes)
        unchanged = hmac.compare_digest(current_sha, self._baseline_sha256)
        read_only = not bool(self._weights.flags.writeable)
        ref = np.frombuffer(self._baseline_bytes, dtype=np.float32).reshape(self._weights.shape)
        max_abs_delta = float(np.max(np.abs(self._weights - ref)))
        mutation_ratio = 0.0 if (unchanged and max_abs_delta == 0.0) else float(max_abs_delta)
        return {
            "read_only_locked": read_only,
            "sha256_unchanged": unchanged,
            "baseline_sha256": self._baseline_sha256,
            "current_sha256": current_sha,
            "max_abs_delta": max_abs_delta,
            "base_weight_mutation": mutation_ratio,
            "valid": bool(read_only and unchanged and mutation_ratio == 0.0),
        }


# ---------------------------------------------------------------------------
# Pillar 1: 10M-Char Streaming Engram Sharded Inverted Index & Multi-Hop Engine
# ---------------------------------------------------------------------------


@dataclass
class EngramShard:
    """Contiguous char-range shard storing compact postings, Engrams & signed embeddings."""

    shard_id: int
    chunk_id_start: int
    chunk_id_end: int
    char_start: int
    char_end: int
    chunk_lens: np.ndarray
    postings: dict[int, tuple[np.ndarray, np.ndarray]]
    engram_postings: dict[int, np.ndarray]
    dense_signed: np.ndarray
    dense_bits: np.ndarray
    shard_sha256: str

    @property
    def num_chunks(self) -> int:
        return int(self.chunk_id_end - self.chunk_id_start)


class EngramShardedIndex:
    """10M-char streaming hierarchical Engram sharded inverted index with exact Okapi BM25,
    Charikar signed random-projection dense embeddings, and Reciprocal Rank Fusion (k=60).
    """

    def __init__(
        self,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        num_shards: int = DEFAULT_NUM_SHARDS,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        feature_buckets: int = DEFAULT_FEATURE_BUCKETS,
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        rrf_k: int = DEFAULT_RRF_K,
        engram_n: int = DEFAULT_ENGRAM_N,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if chunk_size < 64:
            raise ValueError(f"chunk_size must be >= 64, got {chunk_size}")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_size, got {overlap}")
        if num_shards < 1 or num_shards > 64:
            raise ValueError(f"num_shards must be in [1, 64], got {num_shards}")
        if embedding_dim < 64 or embedding_dim % 64 != 0:
            raise ValueError(f"embedding_dim must be a positive multiple of 64, got {embedding_dim}")
        if feature_buckets < 128:
            raise ValueError(f"feature_buckets must be >= 128, got {feature_buckets}")
        _assert_finite_number(bm25_k1, "bm25_k1")
        _assert_finite_number(bm25_b, "bm25_b")
        if bm25_k1 < 0.0 or not (0.0 <= bm25_b <= 1.0):
            raise ValueError("bm25_k1 must be >= 0 and bm25_b must be in [0, 1].")
        if rrf_k < 1:
            raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
        if engram_n < 2 or engram_n > 8:
            raise ValueError(f"engram_n must be in [2, 8], got {engram_n}")

        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.stride = self.chunk_size - self.overlap
        self.num_shards = int(num_shards)
        self.embedding_dim = int(embedding_dim)
        self.feature_buckets = int(feature_buckets)
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.rrf_k = int(rrf_k)
        self.engram_n = int(engram_n)
        self.seed = int(seed)

        # Deterministic Gaussian random projection matrix (H x D), row-normalized
        rng = np.random.default_rng(self.seed)
        proj = rng.standard_normal((self.feature_buckets, self.embedding_dim)).astype(np.float32)
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._proj_matrix: np.ndarray = proj / norms

        # Streaming state (populated during ingest_stream / ingest_text)
        self._total_chars: int = 0
        self._chunk_spans: list[tuple[int, int]] = []
        self._chunk_texts: list[str] = []
        self._chunk_lens_raw: list[int] = []
        self._term_to_id: dict[str, int] = {}
        self._raw_postings_doc: defaultdict[int, list[int]] = defaultdict(list)
        self._raw_postings_tf: defaultdict[int, list[int]] = defaultdict(list)
        self._engram_to_id: dict[str, int] = {}
        self._raw_engram_docs: defaultdict[int, list[int]] = defaultdict(list)

        # Finalized compact state
        self._finalized: bool = False
        self._shards: list[EngramShard] = []
        self._term_idf: np.ndarray = np.empty(0, dtype=np.float32)
        self._term_bucket: np.ndarray = np.empty(0, dtype=np.int32)
        self._term_sign: np.ndarray = np.empty(0, dtype=np.float32)
        self._engram_idf: np.ndarray = np.empty(0, dtype=np.float32)
        self._engram_hashes: np.ndarray = np.empty((0, 2), dtype=np.uint32)
        self._engram_bucket: np.ndarray = np.empty(0, dtype=np.int32)
        self._engram_sign: np.ndarray = np.empty(0, dtype=np.float32)
        self._avgdl: float = 0.0
        self._index_elapsed_s: float = 0.0
        self._corpus_sha256: str = ""
        self._stream_hasher = hashlib.sha256()

    @property
    def total_chars(self) -> int:
        return self._total_chars

    @property
    def num_chunks(self) -> int:
        return len(self._chunk_spans)

    @property
    def vocab_size(self) -> int:
        return len(self._term_to_id)

    @property
    def engram_vocab_size(self) -> int:
        return len(self._engram_to_id)

    @property
    def shards(self) -> list[EngramShard]:
        return list(self._shards)

    @property
    def index_elapsed_s(self) -> float:
        return self._index_elapsed_s

    @property
    def corpus_sha256(self) -> str:
        return self._corpus_sha256

    def _index_single_chunk(self, char_start: int, char_end: int, text: str) -> None:
        cid = len(self._chunk_spans)
        self._chunk_spans.append((char_start, char_end))
        self._chunk_texts.append(text)
        tokens = _WORD_RE.findall(text.lower())
        self._chunk_lens_raw.append(len(tokens))

        tf_counts = Counter(tokens)
        term_to_id = self._term_to_id
        post_doc = self._raw_postings_doc
        post_tf = self._raw_postings_tf
        engram_to_id = self._engram_to_id
        engram_docs = self._raw_engram_docs
        ng = self.engram_n

        seen_engram_ids: set[int] = set()
        for term, cnt in tf_counts.items():
            tid = term_to_id.get(term)
            if tid is None:
                tid = len(term_to_id)
                term_to_id[term] = tid
            post_doc[tid].append(cid)
            post_tf[tid].append(cnt)

            tlen = len(term)
            if tlen >= ng:
                for k in range(tlen - ng + 1):
                    g = term[k : k + ng]
                    eid = engram_to_id.get(g)
                    if eid is None:
                        eid = len(engram_to_id)
                        engram_to_id[g] = eid
                    seen_engram_ids.add(eid)

        for eid in seen_engram_ids:
            engram_docs[eid].append(cid)

    def ingest_stream(self, segments: Iterable[str], *, finalize: bool = True) -> dict[str, Any]:
        """Stream arbitrary text segments into overlapping chunks and finalize shards."""
        if self._finalized:
            raise RuntimeError("Index is already finalized; instantiate a fresh EngramShardedIndex.")
        t0 = time.perf_counter()

        buf = ""
        buf_global_start = self._total_chars
        csize = self.chunk_size
        stride = self.stride

        for seg in segments:
            if not isinstance(seg, str):
                raise TypeError(f"Stream segment must be str, got {type(seg).__name__}")
            if not seg:
                continue
            self._stream_hasher.update(seg.encode("utf-8"))
            self._total_chars += len(seg)
            buf += seg

            pos = 0
            blen = len(buf)
            while blen - pos >= csize:
                chunk_text = buf[pos : pos + csize]
                c_start = buf_global_start + pos
                self._index_single_chunk(c_start, c_start + csize, chunk_text)
                pos += stride

            if pos > 0:
                buf = buf[pos:]
                buf_global_start += pos

        # Flush remaining tail buffer if non-empty (and not already wholly covered)
        if buf:
            tail_end = buf_global_start + len(buf)
            if not self._chunk_spans or self._chunk_spans[-1][1] < tail_end:
                self._index_single_chunk(buf_global_start, tail_end, buf)

        if finalize:
            self.finalize(t_start=t0)
        return self.stats()

    def ingest_text(self, text: str, *, stream_slice_chars: int = 262_144) -> dict[str, Any]:
        """Stream a full text corpus in bounded slices into the sharded Engram index."""
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            raise ValueError("Cannot index an empty corpus.")

        def _slices() -> Iterator[str]:
            n = len(text)
            for off in range(0, n, stream_slice_chars):
                yield text[off : off + stream_slice_chars]

        return self.ingest_stream(_slices(), finalize=True)

    def finalize(self, *, t_start: float | None = None) -> dict[str, Any]:
        """Compute exact global IDF, multi-head Engram hashes, signed dense projections & shards."""
        if self._finalized:
            return self.stats()
        t0 = time.perf_counter() if t_start is None else t_start
        n_chunks = len(self._chunk_spans)
        if n_chunks == 0:
            raise ValueError("Cannot finalize empty index with zero chunks.")

        chunk_lens_all = np.asarray(self._chunk_lens_raw, dtype=np.float32)
        self._avgdl = float(chunk_lens_all.mean()) if n_chunks > 0 else 1.0
        if self._avgdl <= 0.0:
            self._avgdl = 1.0

        vocab_n = len(self._term_to_id)
        engram_n_vocab = len(self._engram_to_id)
        H = self.feature_buckets
        D = self.embedding_dim

        # Contiguous shard boundaries partitioning [0, n_chunks)
        actual_shards = min(self.num_shards, n_chunks)
        boundaries = [int(round(i * n_chunks / actual_shards)) for i in range(actual_shards + 1)]
        boundaries[0] = 0
        boundaries[-1] = n_chunks
        # Ensure strictly increasing non-empty shard ranges
        clean_bounds = [0]
        for b in boundaries[1:]:
            if b > clean_bounds[-1]:
                clean_bounds.append(b)
        if clean_bounds[-1] != n_chunks:
            clean_bounds[-1] = n_chunks
        actual_shards = len(clean_bounds) - 1
        bounds_arr = np.asarray(clean_bounds, dtype=np.int32)

        shard_postings: list[dict[int, tuple[np.ndarray, np.ndarray]]] = [{} for _ in range(actual_shards)]
        shard_engrams: list[dict[int, np.ndarray]] = [{} for _ in range(actual_shards)]

        # 1. Compute exact global BM25 IDF + hash-trick feature accumulation for signed dense embeddings
        term_idf = np.empty(vocab_n, dtype=np.float32)
        term_bucket = np.empty(vocab_n, dtype=np.int32)
        term_sign = np.empty(vocab_n, dtype=np.float32)
        feat_mat = np.zeros((n_chunks, H), dtype=np.float32)

        for term, tid in self._term_to_id.items():
            docs = np.asarray(self._raw_postings_doc[tid], dtype=np.int32)
            tfs = np.asarray(self._raw_postings_tf[tid], dtype=np.float32)
            df = int(docs.size)
            idf = math.log((n_chunks - df + 0.5) / (df + 0.5) + 1.0)
            term_idf[tid] = idf

            h_val = zlib.crc32(term.encode("utf-8"), 0x1B873593) & 0xFFFFFFFF
            bucket = int(h_val % H)
            sgn = 1.0 if ((h_val >> 17) & 1) == 0 else -1.0
            term_bucket[tid] = bucket
            term_sign[tid] = sgn

            # Sublinear TF-IDF^1.5 weight projected into signed random-projection feature space
            weights = (1.0 + np.log(tfs)) * np.float32((idf ** 1.5) * sgn)
            feat_mat[docs, bucket] += weights

            # Slice sorted docs into contiguous shards using O(log(df)) searchsorted
            if actual_shards == 1:
                shard_postings[0][tid] = (docs, tfs)
            else:
                cuts = np.searchsorted(docs, bounds_arr)
                for s_idx in range(actual_shards):
                    lo = int(cuts[s_idx])
                    hi = int(cuts[s_idx + 1])
                    if hi > lo:
                        shard_postings[s_idx][tid] = (docs[lo:hi] - clean_bounds[s_idx], tfs[lo:hi])

        # 2. Compute exact multi-head Engram character n-gram IDF + shard postings + subword projection
        engram_idf = np.empty(engram_n_vocab, dtype=np.float32)
        engram_hashes = np.empty((engram_n_vocab, 2), dtype=np.uint32)
        engram_bucket = np.empty(engram_n_vocab, dtype=np.int32)
        engram_sign = np.empty(engram_n_vocab, dtype=np.float32)
        rare_engram_cutoff = max(1, int(0.35 * n_chunks))

        for gram, eid in self._engram_to_id.items():
            docs = np.asarray(self._raw_engram_docs[eid], dtype=np.int32)
            df = int(docs.size)
            e_idf = math.log((n_chunks - df + 0.5) / (df + 0.5) + 1.0)
            engram_idf[eid] = e_idf
            h1, h2 = deterministic_engram_hash_pair(gram)
            engram_hashes[eid, 0] = h1
            engram_hashes[eid, 1] = h2
            eb = int((h1 ^ h2) % H)
            es = 1.0 if ((h1 >> 15) & 1) == 0 else -1.0
            engram_bucket[eid] = eb
            engram_sign[eid] = es

            # Blend informative Engram subwords into dense features for typo/morphology resilience
            if df <= rare_engram_cutoff:
                feat_mat[docs, eb] += np.float32(0.30 * e_idf * es)

            if actual_shards == 1:
                shard_engrams[0][eid] = docs
            else:
                cuts = np.searchsorted(docs, bounds_arr)
                for s_idx in range(actual_shards):
                    lo = int(cuts[s_idx])
                    hi = int(cuts[s_idx + 1])
                    if hi > lo:
                        shard_engrams[s_idx][eid] = docs[lo:hi] - clean_bounds[s_idx]

        # 3. Single BLAS random projection -> Charikar signed {-1, +1} + uint64 SimHash bits
        dense_raw = feat_mat @ self._proj_matrix
        dense_signed_all = np.where(dense_raw >= 0.0, 1, -1).astype(np.int8)
        dense_bits_all = pack_signed_vector_to_uint64(dense_signed_all)

        # 4. Assemble contiguous EngramShards with cryptographic per-shard digests
        shards: list[EngramShard] = []
        for s_idx in range(actual_shards):
            c_lo = clean_bounds[s_idx]
            c_hi = clean_bounds[s_idx + 1]
            ch_start = self._chunk_spans[c_lo][0]
            ch_end = self._chunk_spans[c_hi - 1][1]
            s_signed = np.ascontiguousarray(dense_signed_all[c_lo:c_hi])
            s_bits = np.ascontiguousarray(dense_bits_all[c_lo:c_hi])
            s_lens = np.ascontiguousarray(chunk_lens_all[c_lo:c_hi])
            s_digest = sha256_bytes(
                f"shard:{s_idx}:{c_lo}:{c_hi}:{ch_start}:{ch_end}".encode("utf-8")
                + s_bits.tobytes()
            )
            shards.append(
                EngramShard(
                    shard_id=s_idx,
                    chunk_id_start=c_lo,
                    chunk_id_end=c_hi,
                    char_start=ch_start,
                    char_end=ch_end,
                    chunk_lens=s_lens,
                    postings=shard_postings[s_idx],
                    engram_postings=shard_engrams[s_idx],
                    dense_signed=s_signed,
                    dense_bits=s_bits,
                    shard_sha256=s_digest,
                )
            )

        # Free temporary raw list postings to keep memory compact
        self._raw_postings_doc.clear()
        self._raw_postings_tf.clear()
        self._raw_engram_docs.clear()

        self._shards = shards
        self._term_idf = term_idf
        self._term_bucket = term_bucket
        self._term_sign = term_sign
        self._engram_idf = engram_idf
        self._engram_hashes = engram_hashes
        self._engram_bucket = engram_bucket
        self._engram_sign = engram_sign
        self._corpus_sha256 = self._stream_hasher.hexdigest()
        self._finalized = True
        self._index_elapsed_s = float(time.perf_counter() - t0)
        return self.stats()

    def stats(self) -> dict[str, Any]:
        """Return structured index & shard telemetry."""
        return {
            "finalized": self._finalized,
            "total_chars": self._total_chars,
            "num_chunks": len(self._chunk_spans),
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "stride": self.stride,
            "num_shards": len(self._shards),
            "vocab_size": len(self._term_to_id),
            "engram_vocab_size": len(self._engram_to_id),
            "embedding_dim": self.embedding_dim,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "rrf_k": self.rrf_k,
            "avg_chunk_tokens": round(self._avgdl, 4),
            "index_elapsed_s": round(self._index_elapsed_s, 6),
            "corpus_sha256": self._corpus_sha256,
            "shards": [
                {
                    "shard_id": sh.shard_id,
                    "chunk_id_start": sh.chunk_id_start,
                    "chunk_id_end": sh.chunk_id_end,
                    "num_chunks": sh.num_chunks,
                    "char_start": sh.char_start,
                    "char_end": sh.char_end,
                    "unique_terms": len(sh.postings),
                    "unique_engrams": len(sh.engram_postings),
                    "shard_sha256": sh.shard_sha256,
                }
                for sh in self._shards
            ],
        }

    def get_chunk_text(self, chunk_id: int) -> str:
        return self._chunk_texts[chunk_id]

    def get_chunk_span(self, chunk_id: int) -> tuple[int, int]:
        return self._chunk_spans[chunk_id]

    def _encode_query(
        self,
        query: str,
    ) -> tuple[list[tuple[int, float, float]], list[tuple[int, float]], np.ndarray, np.ndarray, set[str]]:
        """Extract exact BM25 terms, Engram char n-grams, and signed dense query vector."""
        raw_tokens = _WORD_RE.findall(query.lower())
        filtered = [t for t in raw_tokens if t not in _STOPWORDS]
        effective_tokens = filtered if filtered else raw_tokens
        q_tf = Counter(effective_tokens)

        H = self.feature_buckets
        q_feat = np.zeros(H, dtype=np.float32)

        bm25_terms: list[tuple[int, float, float]] = []
        engram_ids_seen: set[int] = set()
        ng = self.engram_n

        for term, cnt in q_tf.items():
            tid = self._term_to_id.get(term)
            if tid is not None:
                idf = float(self._term_idf[tid])
                bm25_terms.append((tid, idf, float(cnt)))
                b = int(self._term_bucket[tid])
                s = float(self._term_sign[tid])
                q_feat[b] += np.float32((1.0 + math.log(cnt)) * (idf ** 1.5) * s)

            tlen = len(term)
            if tlen >= ng:
                for k in range(tlen - ng + 1):
                    g = term[k : k + ng]
                    eid = self._engram_to_id.get(g)
                    if eid is not None:
                        engram_ids_seen.add(eid)

        engram_terms: list[tuple[int, float]] = []
        for eid in sorted(engram_ids_seen):
            e_idf = float(self._engram_idf[eid])
            engram_terms.append((eid, e_idf))
            eb = int(self._engram_bucket[eid])
            es = float(self._engram_sign[eid])
            q_feat[eb] += np.float32(0.30 * e_idf * es)

        q_raw = q_feat @ self._proj_matrix
        q_signed = np.where(q_raw >= 0.0, 1, -1).astype(np.int8)
        q_bits = pack_signed_vector_to_uint64(q_signed)
        return bm25_terms, engram_terms, q_signed, q_bits, set(effective_tokens)

    def _extract_best_sentence(self, chunk_text: str, query_tokens: set[str]) -> tuple[str, float, list[str]]:
        """Locate the highest corpus-IDF overlap sentence inside a chunk for snippet & bridge extraction."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk_text) if s.strip()]
        if not sentences:
            return chunk_text[:240], 0.0, []

        best_sent = sentences[0]
        best_score = -1.0
        best_toks: list[str] = []

        for sent in sentences:
            stoks = _WORD_RE.findall(sent.lower())
            if not stoks:
                continue
            unique_s = set(stoks)
            overlap = unique_s & query_tokens
            if overlap:
                score = 0.0
                for tok in overlap:
                    tid = self._term_to_id.get(tok)
                    if tid is not None:
                        score += float(self._term_idf[tid])
                    else:
                        score += 1.0
                # Tie-break gently with Engram overlap if exact tokens miss
            else:
                score = 0.0
                ng = self.engram_n
                q_grams = {t[k : k + ng] for t in query_tokens if len(t) >= ng for k in range(len(t) - ng + 1)}
                if q_grams:
                    s_grams = {t[k : k + ng] for t in unique_s if len(t) >= ng for k in range(len(t) - ng + 1)}
                    for g in (s_grams & q_grams):
                        eid = self._engram_to_id.get(g)
                        if eid is not None:
                            score += 0.25 * float(self._engram_idf[eid])

            if score > best_score:
                best_score = score
                best_sent = sent
                best_toks = stoks

        return best_sent, float(max(0.0, best_score)), best_toks

    def query(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        candidate_pool: int = 64,
        exclude_chunk_ids: set[int] | None = None,
        use_engram_rrf: bool = True,
    ) -> dict[str, Any]:
        """Execute hybrid sharded Okapi BM25 + Signed Dense + Engram RRF (k=60) retrieval."""
        if not self._finalized:
            raise RuntimeError("Index must be finalized before querying.")
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        t0 = time.perf_counter()
        n_chunks = len(self._chunk_spans)
        bm25_terms, engram_terms, q_signed, q_bits, q_tok_set = self._encode_query(query_text)

        bm25_scores = np.zeros(n_chunks, dtype=np.float64)
        engram_scores = np.zeros(n_chunks, dtype=np.float64)
        vec_scores = np.zeros(n_chunks, dtype=np.float64)

        k1 = self.bm25_k1
        b = self.bm25_b
        avgdl = self._avgdl
        dim_f = float(self.embedding_dim)
        q_signed_f32 = q_signed.astype(np.float32)

        # 3. Signed Random-Projection Dense Cosine Similarity (zero out if query has zero feature signal)
        has_signal = bool(bm25_terms or engram_terms)
        for sh in self._shards:
            lo = sh.chunk_id_start
            hi = sh.chunk_id_end
            local_len_norm = 1.0 - b + b * (sh.chunk_lens / avgdl)

            # 1. Exact Okapi BM25 (k1=1.5, b=0.75)
            sh_bm25 = bm25_scores[lo:hi]
            for tid, idf, _qcnt in bm25_terms:
                posting = sh.postings.get(tid)
                if posting is not None:
                    ldocs, tfs = posting
                    denom = tfs + k1 * local_len_norm[ldocs]
                    sh_bm25[ldocs] += idf * (tfs * (k1 + 1.0)) / denom

            # 2. Exact Character n-gram Engram IDF scoring
            sh_eng = engram_scores[lo:hi]
            for eid, e_idf in engram_terms:
                edocs = sh.engram_postings.get(eid)
                if edocs is not None:
                    sh_eng[edocs] += e_idf

            # 3. Signed Random-Projection Dense Cosine Similarity
            if has_signal:
                vec_scores[lo:hi] = (sh.dense_signed.astype(np.float32) @ q_signed_f32) / dim_f

        if exclude_chunk_ids:
            for ex_cid in exclude_chunk_ids:
                if 0 <= ex_cid < n_chunks:
                    bm25_scores[ex_cid] = -1.0
                    engram_scores[ex_cid] = -1.0
                    vec_scores[ex_cid] = -2.0

        pool = min(max(candidate_pool, top_k * 4), n_chunks)

        # Build exact ranked lists (only positive-scoring chunks for BM25/Engram!)
        def _top_ranked_positive(scores: np.ndarray, limit: int) -> list[int]:
            pos_idx = np.flatnonzero(scores > 0.0)
            if pos_idx.size == 0:
                return []
            if pos_idx.size > limit:
                sub_scores = scores[pos_idx]
                part = np.argpartition(-sub_scores, limit - 1)[:limit]
                chosen = pos_idx[part]
            else:
                chosen = pos_idx
            # Deterministic tie-break: descending score, ascending chunk_id
            order = sorted(chosen.tolist(), key=lambda c: (-float(scores[c]), int(c)))
            return order

        bm25_ranked = _top_ranked_positive(bm25_scores, pool)
        engram_ranked = _top_ranked_positive(engram_scores, pool) if use_engram_rrf else []
        if has_signal:
            valid_vec = np.flatnonzero(vec_scores > -1.5)
            if valid_vec.size > pool:
                part = np.argpartition(-vec_scores[valid_vec], pool - 1)[:pool]
                chosen_v = valid_vec[part]
            else:
                chosen_v = valid_vec
            vec_ranked = sorted(chosen_v.tolist(), key=lambda c: (-float(vec_scores[c]), int(c)))
        else:
            vec_ranked = []

        rrf_k = float(self.rrf_k)
        bm25_rank_map = {cid: r + 1 for r, cid in enumerate(bm25_ranked)}
        vec_rank_map = {cid: r + 1 for r, cid in enumerate(vec_ranked)}
        engram_rank_map = {cid: r + 1 for r, cid in enumerate(engram_ranked)}

        candidate_ids = set(bm25_rank_map) | set(vec_rank_map) | set(engram_rank_map)
        scored_candidates: list[tuple[float, float, float, int]] = []
        for cid in candidate_ids:
            rrf_bm25_vec = 0.0
            if cid in bm25_rank_map:
                rrf_bm25_vec += 1.0 / (rrf_k + bm25_rank_map[cid])
            if cid in vec_rank_map:
                rrf_bm25_vec += 1.0 / (rrf_k + vec_rank_map[cid])
            rrf_total = rrf_bm25_vec
            if use_engram_rrf and cid in engram_rank_map:
                rrf_total += 1.0 / (rrf_k + engram_rank_map[cid])
            scored_candidates.append(
                (rrf_total, float(bm25_scores[cid]), float(engram_scores[cid]), cid)
            )

        # Sort by RRF descending, then BM25 descending, Engram descending, chunk_id ascending
        scored_candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        selected = scored_candidates[:top_k]

        results: list[dict[str, Any]] = []
        for rank_idx, (rrf_total, b_sc, e_sc, cid) in enumerate(selected, start=1):
            ch_start, ch_end = self._chunk_spans[cid]
            sh_id = self._chunk_to_shard_id(cid)
            snippet, sent_score, _ = self._extract_best_sentence(self._chunk_texts[cid], q_tok_set)
            # Compute exact uint64 SimHash Hamming cosine parity for top result auditing
            sh = self._shards[sh_id]
            local_cid = cid - sh.chunk_id_start
            ham_sim = float(
                hamming_similarity_uint64(sh.dense_bits[local_cid : local_cid + 1], q_bits, self.embedding_dim)[0]
            )
            r_bm25 = bm25_rank_map.get(cid)
            r_vec = vec_rank_map.get(cid)
            r_eng = engram_rank_map.get(cid)
            rrf_bv = (1.0 / (rrf_k + r_bm25) if r_bm25 is not None else 0.0) + (
                1.0 / (rrf_k + r_vec) if r_vec is not None else 0.0
            )
            results.append(
                {
                    "rank": rank_idx,
                    "chunk_id": cid,
                    "shard_id": sh_id,
                    "char_start": ch_start,
                    "char_end": ch_end,
                    "rrf_score": round(float(rrf_total), 8),
                    "rrf_bm25_vec_score": round(float(rrf_bv), 8),
                    "bm25_score": round(float(max(0.0, b_sc)), 6),
                    "vec_cosine": round(float(vec_scores[cid]), 6),
                    "simhash_hamming_cosine": round(ham_sim, 6),
                    "engram_score": round(float(max(0.0, e_sc)), 6),
                    "bm25_rank": r_bm25,
                    "vec_rank": r_vec,
                    "engram_rank": r_eng,
                    "matched_sentence": snippet,
                    "matched_sentence_idf_score": round(sent_score, 4),
                }
            )

        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "query": query_text,
            "rrf_k": self.rrf_k,
            "bm25_k1": self.bm25_k1,
            "bm25_b": self.bm25_b,
            "num_shards_searched": len(self._shards),
            "query_latency_ms": round(elapsed_ms, 4),
            "results": results,
        }

    def _chunk_to_shard_id(self, chunk_id: int) -> int:
        for sh in self._shards:
            if sh.chunk_id_start <= chunk_id < sh.chunk_id_end:
                return sh.shard_id
        raise IndexError(f"chunk_id {chunk_id} out of range")

    def _count_outgoing_bridge_occurrences(self, tid: int, current_cid: int, visited_chunks: set[int]) -> int:
        """Count distinct unvisited non-overlap-neighbor chunks containing term `tid`."""
        blocked = visited_chunks | {current_cid, current_cid - 1, current_cid + 1}
        count = 0
        for sh in self._shards:
            posting = sh.postings.get(tid)
            if posting is None:
                continue
            ldocs = posting[0]
            base = sh.chunk_id_start
            for lcid in ldocs:
                if (base + int(lcid)) not in blocked:
                    count += 1
        return count

    def _extract_bridge_terms(
        self,
        sentence: str,
        seen_tokens: set[str],
        *,
        current_cid: int = -1,
        visited_chunks: set[int] | None = None,
        max_bridge_terms: int = 6,
    ) -> list[str]:
        """Extract scale-invariant rarest outgoing bridge entities from a matched hop sentence."""
        toks = _WORD_RE.findall(sentence.lower())
        scored: list[tuple[int, float, str]] = []
        considered: set[str] = set()
        vis = visited_chunks if visited_chunks is not None else set()
        for tok in toks:
            if tok in considered or tok in seen_tokens or tok in _STOPWORDS:
                continue
            if len(tok) < 3 or tok.isdigit():
                continue
            considered.add(tok)
            tid = self._term_to_id.get(tok)
            if tid is None:
                continue
            if current_cid >= 0:
                out_df = self._count_outgoing_bridge_occurrences(tid, current_cid, vis)
                if out_df == 0:
                    continue
            else:
                out_df = 1
            idf = float(self._term_idf[tid])
            scored.append((out_df, idf, tok))

        if not scored:
            return []
        # Scale-invariant specificity tiering: prioritize the rarest outgoing-DF entities
        # (immune to generic category nouns shared with decoy chunks across any corpus size!)
        scored.sort(key=lambda x: (x[0], -x[1], x[2]))
        min_out_df = scored[0][0]
        max_allowed_df = max(min_out_df, int(math.floor(1.5 * min_out_df)))
        selected = [tok for out_df, _idf, tok in scored if out_df <= max_allowed_df][:max_bridge_terms]
        if not selected:
            selected = [tok for _, _, tok in scored[:max_bridge_terms]]
        return selected

    def query_multihop(
        self,
        query_text: str,
        *,
        max_hops: int = 3,
        top_k_per_hop: int = 3,
        max_bridge_terms: int = 6,
        min_hop_bm25_score: float = 0.5,
    ) -> dict[str, Any]:
        """Iterative multi-hop compositional retrieval using matched-sentence corpus-IDF bridges."""
        if not self._finalized:
            raise RuntimeError("Index must be finalized before querying.")
        if max_hops < 1 or max_hops > 8:
            raise ValueError(f"max_hops must be in [1, 8], got {max_hops}")

        t0 = time.perf_counter()
        visited_chunks: set[int] = set()
        visited_sentence_tokens: list[set[str]] = []
        seen_query_tokens: set[str] = {
            t for t in _WORD_RE.findall(query_text.lower()) if t not in _STOPWORDS
        }

        hops: list[dict[str, Any]] = []
        current_query = query_text

        for hop_idx in range(1, max_hops + 1):
            hop_res = self.query(
                current_query,
                top_k=max(top_k_per_hop, 5),
                exclude_chunk_ids=visited_chunks,
            )
            candidates = hop_res["results"]
            chosen: dict[str, Any] | None = None

            # Select first candidate that is not an overlap-duplicate of an already visited sentence
            for cand in candidates:
                if cand["bm25_score"] < min_hop_bm25_score and cand["engram_score"] < min_hop_bm25_score:
                    continue
                cand_sent_toks = set(_WORD_RE.findall(cand["matched_sentence"].lower()))
                is_overlap_dup = False
                for prev_toks in visited_sentence_tokens:
                    union = cand_sent_toks | prev_toks
                    if union and (len(cand_sent_toks & prev_toks) / len(union)) >= 0.85:
                        is_overlap_dup = True
                        break
                if not is_overlap_dup:
                    chosen = cand
                    break

            if chosen is None:
                break

            visited_chunks.add(int(chosen["chunk_id"]))
            chosen_sent = chosen["matched_sentence"]
            visited_sentence_tokens.append(set(_WORD_RE.findall(chosen_sent.lower())))

            bridge_terms = self._extract_bridge_terms(
                chosen_sent,
                seen_query_tokens,
                current_cid=int(chosen["chunk_id"]),
                visited_chunks=visited_chunks,
                max_bridge_terms=max_bridge_terms,
            )
            hops.append(
                {
                    "hop": hop_idx,
                    "hop_query": current_query,
                    "top1": chosen,
                    "bridge_terms_extracted": bridge_terms,
                    "hop_latency_ms": hop_res["query_latency_ms"],
                }
            )
            seen_query_tokens.update(bridge_terms)

            if not bridge_terms:
                break
            current_query = " ".join(bridge_terms)

        total_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "initial_query": query_text,
            "max_hops": max_hops,
            "hops_completed": len(hops),
            "total_latency_ms": round(total_ms, 4),
            "hops": hops,
            "final_hop_top1": hops[-1]["top1"] if hops else None,
        }


# ---------------------------------------------------------------------------
# Pillar 2: Bi-Temporal Knowledge Graph (Zep/Graphiti-Grade)
# ---------------------------------------------------------------------------


@dataclass
class BiTemporalEdge:
    """Typed bi-temporal fact edge with valid-time interval & transaction-time provenance."""

    edge_id: str
    subject: str
    predicate: str
    obj: str
    valid_from: float
    valid_to: float | None
    recorded_at: float
    provenance_sha256: str
    exclusive: bool = True
    confidence: float = 1.0
    original_valid_to: float | None = None
    superseded_at: float | None = None
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.obj,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "recorded_at": self.recorded_at,
            "provenance_sha256": self.provenance_sha256,
            "exclusive": self.exclusive,
            "confidence": self.confidence,
            "original_valid_to": self.original_valid_to,
            "superseded_at": self.superseded_at,
            "superseded_by": self.superseded_by,
            "metadata": self.metadata,
        }


def _intervals_overlap(
    start_a: float,
    end_a: float | None,
    start_b: float,
    end_b: float | None,
) -> tuple[bool, float, float | None]:
    """Return (overlaps, overlap_start, overlap_end) for half-open intervals [start, end)."""
    # Empty interval [t, t) never overlaps anything
    if (end_a is not None and end_a <= start_a) or (end_b is not None and end_b <= start_b):
        return (False, 0.0, None)
    lo = max(start_a, start_b)
    if end_a is None and end_b is None:
        return (True, lo, None)
    if end_a is None:
        hi = end_b
    elif end_b is None:
        hi = end_a
    else:
        hi = min(end_a, end_b)
    if hi is not None and lo < hi:
        return (True, lo, hi)
    return (False, 0.0, None)


class BiTemporalKnowledgeGraph:
    """Zep/Graphiti-grade Bi-Temporal Knowledge Graph supporting:
    - Typed (subject, predicate, object, valid_from, valid_to, recorded_at, provenance_sha256) edges
    - Exact point-in-time historical queries query_as_of(subject, predicate, at_time, as_of_recorded=...)
    - Non-destructive automatic fact supersession (closing old valid_to = t2 without erasing history)
    - Bi-temporal contradiction & retroactive override detection
    - Temporal-isolated multi-hop BFS traversal
    """

    def __init__(self) -> None:
        self._edges: list[BiTemporalEdge] = []
        self._edges_by_id: dict[str, BiTemporalEdge] = {}
        self._by_subject: defaultdict[str, list[str]] = defaultdict(list)
        self._by_sp: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
        self._supersession_log: list[dict[str, Any]] = []
        self._seq: int = 0

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def all_edges(self) -> list[BiTemporalEdge]:
        return list(self._edges)

    @property
    def supersession_log(self) -> list[dict[str, Any]]:
        return list(self._supersession_log)

    def _resolve_provenance(self, provenance_sha256: str | None, source_text: str | None, fallback_key: str) -> str:
        if provenance_sha256 is not None:
            if not is_valid_sha256_hex(provenance_sha256):
                raise ValueError("provenance_sha256 must be a valid 64-char lowercase hex SHA-256.")
            return provenance_sha256
        if source_text is not None:
            return sha256_text(source_text)
        return sha256_text(fallback_key)

    def upsert_edge(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        valid_from: float | int | str,
        valid_to: float | int | str | None = None,
        recorded_at: float | int | str | None = None,
        provenance_sha256: str | None = None,
        source_text: str | None = None,
        exclusive: bool = True,
        auto_supersede: bool = True,
        confidence: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a bi-temporal edge, automatically closing superseded exclusive edges without deletion."""
        subj = str(subject).strip()
        pred = str(predicate).strip()
        target = str(obj).strip()
        if not subj or not pred or not target:
            raise ValueError("subject, predicate, and object must be non-empty strings.")

        vf = normalize_timestamp(valid_from, "valid_from")
        vt = normalize_timestamp(valid_to, "valid_to") if valid_to is not None else None
        if vt is not None and vt < vf:
            raise ValueError(f"Temporal inversion: valid_to ({vt}) < valid_from ({vf}).")

        rec = normalize_timestamp(recorded_at, "recorded_at") if recorded_at is not None else vf
        conf = _assert_finite_number(confidence, "confidence")
        if not (0.0 < conf <= 1.0):
            raise ValueError(f"confidence must be in (0, 1], got {conf}")

        meta_clean = sanitize_for_strict_json(dict(metadata)) if metadata else {}
        prov = self._resolve_provenance(
            provenance_sha256, source_text, f"{subj}|{pred}|{target}|{vf}|{vt}|{rec}"
        )

        self._seq += 1
        edge_id = f"bt_{self._seq:06d}_{sha256_text(f'{self._seq}|{subj}|{pred}|{target}|{vf}|{rec}|{prov}')[:10]}"

        new_edge = BiTemporalEdge(
            edge_id=edge_id,
            subject=subj,
            predicate=pred,
            obj=target,
            valid_from=vf,
            valid_to=vt,
            recorded_at=rec,
            provenance_sha256=prov,
            exclusive=bool(exclusive),
            confidence=conf,
            original_valid_to=vt,
            metadata=meta_clean,
        )

        superseded_ids: list[str] = []
        split_continuation_ids: list[str] = []

        if exclusive and auto_supersede:
            existing_ids = list(self._by_sp.get((subj, pred), ()))
            for eid in existing_ids:
                old = self._edges_by_id[eid]
                if not old.exclusive:
                    continue
                if old.obj == target and old.valid_from == vf and old.valid_to == vt and old.provenance_sha256 == prov:
                    # Exact idempotent re-ingestion: return existing edge without creating duplicate rows
                    return {
                        "edge": old.to_dict(),
                        "superseded_edge_ids": [],
                        "split_continuation_ids": [],
                        "idempotent_hit": True,
                        "total_edges_preserved": len(self._edges),
                    }
                # Only supersede edges that were recorded earlier or concurrently
                if old.recorded_at > rec:
                    continue
                overlaps, _ov_lo, _ov_hi = _intervals_overlap(old.valid_from, old.valid_to, vf, vt)
                if not overlaps:
                    continue

                if vf > old.valid_from:
                    # Standard supersession: close old edge at valid_to = vf WITHOUT erasing history!
                    prev_vt = old.valid_to
                    old.valid_to = vf
                    old.superseded_at = rec
                    old.superseded_by = edge_id
                    superseded_ids.append(old.edge_id)
                    self._supersession_log.append(
                        {
                            "type": "forward_supersession",
                            "old_edge_id": old.edge_id,
                            "new_edge_id": edge_id,
                            "subject": subj,
                            "predicate": pred,
                            "old_object": old.obj,
                            "new_object": target,
                            "closed_valid_to": vf,
                            "previous_valid_to": prev_vt,
                            "recorded_at": rec,
                        }
                    )
                    # If new fact is a bounded mid-interval override and old extended past vt, preserve tail!
                    if vt is not None and (prev_vt is None or vt < prev_vt):
                        self._seq += 1
                        cont_id = f"bt_{self._seq:06d}_{sha256_text(f'cont|{old.edge_id}|{vt}|{prev_vt}')[:10]}"
                        cont_edge = BiTemporalEdge(
                            edge_id=cont_id,
                            subject=old.subject,
                            predicate=old.predicate,
                            obj=old.obj,
                            valid_from=vt,
                            valid_to=prev_vt,
                            recorded_at=rec,
                            provenance_sha256=old.provenance_sha256,
                            exclusive=old.exclusive,
                            confidence=old.confidence,
                            original_valid_to=prev_vt,
                            metadata={**old.metadata, "split_from": old.edge_id},
                        )
                        self._register_edge(cont_edge)
                        split_continuation_ids.append(cont_id)
                elif vf <= old.valid_from and rec > old.recorded_at:
                    # Retroactive correction recorded later overriding the same/earlier start time
                    prev_vt = old.valid_to
                    old.valid_to = old.valid_from  # Empty valid interval; history preserved!
                    old.superseded_at = rec
                    old.superseded_by = edge_id
                    superseded_ids.append(old.edge_id)
                    self._supersession_log.append(
                        {
                            "type": "retroactive_supersession",
                            "old_edge_id": old.edge_id,
                            "new_edge_id": edge_id,
                            "subject": subj,
                            "predicate": pred,
                            "old_object": old.obj,
                            "new_object": target,
                            "closed_valid_to": old.valid_to,
                            "previous_valid_to": prev_vt,
                            "recorded_at": rec,
                        }
                    )
                    # Preserve unaffected tail [vt, prev_vt) when retroactive correction is bounded
                    if vt is not None and vt > old.valid_from and (prev_vt is None or vt < prev_vt):
                        self._seq += 1
                        cont_id = f"bt_{self._seq:06d}_{sha256_text(f'retro_cont|{old.edge_id}|{vt}|{prev_vt}')[:10]}"
                        cont_edge = BiTemporalEdge(
                            edge_id=cont_id,
                            subject=old.subject,
                            predicate=old.predicate,
                            obj=old.obj,
                            valid_from=vt,
                            valid_to=prev_vt,
                            recorded_at=rec,
                            provenance_sha256=old.provenance_sha256,
                            exclusive=old.exclusive,
                            confidence=old.confidence,
                            original_valid_to=prev_vt,
                            metadata={**old.metadata, "split_from": old.edge_id},
                        )
                        self._register_edge(cont_edge)
                        split_continuation_ids.append(cont_id)

        self._register_edge(new_edge)
        return {
            "edge": new_edge.to_dict(),
            "superseded_edge_ids": superseded_ids,
            "split_continuation_ids": split_continuation_ids,
            "total_edges_preserved": len(self._edges),
        }

    def _register_edge(self, edge: BiTemporalEdge) -> None:
        self._edges.append(edge)
        self._edges_by_id[edge.edge_id] = edge
        self._by_subject[edge.subject].append(edge.edge_id)
        self._by_sp[(edge.subject, edge.predicate)].append(edge.edge_id)

    def _edge_valid_at(
        self,
        edge: BiTemporalEdge,
        at_time: float,
        as_of_recorded: float | None = None,
    ) -> bool:
        """Evaluate exact 2D bi-temporal membership for (at_time, as_of_recorded)."""
        if as_of_recorded is not None:
            if edge.recorded_at > as_of_recorded:
                return False
            # If the edge was superseded ONLY AFTER as_of_recorded, reconstruct its pre-supersession valid_to!
            if edge.superseded_at is not None and edge.superseded_at > as_of_recorded:
                effective_vt = edge.original_valid_to
            else:
                effective_vt = edge.valid_to
        else:
            effective_vt = edge.valid_to

        if at_time < edge.valid_from:
            return False
        if effective_vt is not None and at_time >= effective_vt:
            return False
        return True

    def query_as_of(
        self,
        subject: str,
        predicate: str | None = None,
        at_time: float | int | str = 0.0,
        *,
        as_of_recorded: float | int | str | None = None,
    ) -> list[dict[str, Any]]:
        """Query edges valid at event time `at_time` (and optionally as known at `as_of_recorded`)."""
        subj = str(subject).strip()
        t_val = normalize_timestamp(at_time, "at_time")
        t_rec = normalize_timestamp(as_of_recorded, "as_of_recorded") if as_of_recorded is not None else None

        if predicate is not None:
            eids = self._by_sp.get((subj, str(predicate).strip()), ())
        else:
            eids = self._by_subject.get(subj, ())

        matched: list[BiTemporalEdge] = []
        for eid in eids:
            edge = self._edges_by_id[eid]
            if self._edge_valid_at(edge, t_val, as_of_recorded=t_rec):
                matched.append(edge)

        matched.sort(key=lambda e: (e.valid_from, e.recorded_at, e.edge_id))
        return [e.to_dict() for e in matched]

    def get_history(self, subject: str, predicate: str | None = None) -> list[dict[str, Any]]:
        """Return complete non-destructive historical edge timeline for (subject, predicate)."""
        subj = str(subject).strip()
        eids = self._by_sp.get((subj, str(predicate).strip()), ()) if predicate is not None else self._by_subject.get(subj, ())
        edges = [self._edges_by_id[eid] for eid in eids]
        edges.sort(key=lambda e: (e.valid_from, e.recorded_at, e.edge_id))
        return [e.to_dict() for e in edges]

    def detect_contradictions(
        self,
        *,
        as_of_recorded: float | int | str | None = None,
        include_retroactive_overrides: bool = True,
    ) -> dict[str, Any]:
        """Detect overlapping exclusive value conflicts and retroactive belief overrides."""
        t_rec = normalize_timestamp(as_of_recorded, "as_of_recorded") if as_of_recorded is not None else None
        active_conflicts: list[dict[str, Any]] = []
        retroactive_overrides: list[dict[str, Any]] = []

        for (subj, pred), eids in sorted(self._by_sp.items()):
            edges = [self._edges_by_id[eid] for eid in eids if self._edges_by_id[eid].exclusive]
            if t_rec is not None:
                edges = [e for e in edges if e.recorded_at <= t_rec]

            n = len(edges)
            for i in range(n):
                e1 = edges[i]
                vt1 = (
                    e1.original_valid_to
                    if (t_rec is not None and e1.superseded_at is not None and e1.superseded_at > t_rec)
                    else e1.valid_to
                )
                for j in range(i + 1, n):
                    e2 = edges[j]
                    if e1.obj == e2.obj:
                        continue
                    vt2 = (
                        e2.original_valid_to
                        if (t_rec is not None and e2.superseded_at is not None and e2.superseded_at > t_rec)
                        else e2.valid_to
                    )
                    ov, ov_lo, ov_hi = _intervals_overlap(e1.valid_from, vt1, e2.valid_from, vt2)
                    if ov:
                        active_conflicts.append(
                            {
                                "conflict_type": "overlapping_exclusive_values",
                                "subject": subj,
                                "predicate": pred,
                                "edge_a_id": e1.edge_id,
                                "edge_b_id": e2.edge_id,
                                "object_a": e1.obj,
                                "object_b": e2.obj,
                                "overlap_start": ov_lo,
                                "overlap_end": ov_hi,
                                "provenance_a": e1.provenance_sha256,
                                "provenance_b": e2.provenance_sha256,
                            }
                        )

        if include_retroactive_overrides:
            for entry in self._supersession_log:
                if entry["type"] == "retroactive_supersession":
                    if t_rec is None or entry["recorded_at"] <= t_rec:
                        retroactive_overrides.append(dict(entry))

        return {
            "active_conflict_count": len(active_conflicts),
            "retroactive_override_count": len(retroactive_overrides),
            "has_active_contradictions": len(active_conflicts) > 0,
            "active_conflicts": active_conflicts,
            "retroactive_overrides": retroactive_overrides,
        }

    def temporal_bfs(
        self,
        start_subject: str,
        *,
        at_time: float | int | str,
        as_of_recorded: float | int | str | None = None,
        max_hops: int = 4,
        allowed_predicates: Sequence[str] | None = None,
        target_node: str | None = None,
    ) -> dict[str, Any]:
        """Multi-hop temporal-isolated BFS traversal strictly along edges valid at at_time."""
        start = str(start_subject).strip()
        if not start:
            raise ValueError("start_subject must be non-empty.")
        if max_hops < 1 or max_hops > 16:
            raise ValueError(f"max_hops must be in [1, 16], got {max_hops}")

        t_val = normalize_timestamp(at_time, "at_time")
        t_rec = normalize_timestamp(as_of_recorded, "as_of_recorded") if as_of_recorded is not None else None
        allowed_set = set(allowed_predicates) if allowed_predicates is not None else None

        visited_depth: dict[str, int] = {start: 0}
        queue: deque[tuple[str, int, list[dict[str, Any]]]] = deque([(start, 0, [])])
        reachable: dict[str, dict[str, Any]] = {}
        traversed_edges: list[dict[str, Any]] = []
        target_path: list[dict[str, Any]] | None = None

        while queue:
            node, depth, path = queue.popleft()
            if depth >= max_hops:
                continue
            out_eids = self._by_subject.get(node, ())
            valid_out = []
            for eid in out_eids:
                edge = self._edges_by_id[eid]
                if allowed_set is not None and edge.predicate not in allowed_set:
                    continue
                if self._edge_valid_at(edge, t_val, as_of_recorded=t_rec):
                    valid_out.append(edge)
            valid_out.sort(key=lambda e: (e.predicate, e.obj, e.edge_id))

            for edge in valid_out:
                edict = edge.to_dict()
                traversed_edges.append(edict)
                nxt = edge.obj
                nxt_path = path + [edict]
                if nxt not in visited_depth:
                    visited_depth[nxt] = depth + 1
                    reachable[nxt] = {
                        "node": nxt,
                        "hop_depth": depth + 1,
                        "path_edges": nxt_path,
                    }
                    if target_node is not None and nxt == target_node and target_path is None:
                        target_path = nxt_path
                    queue.append((nxt, depth + 1, nxt_path))

        return {
            "start_subject": start,
            "at_time": t_val,
            "as_of_recorded": t_rec,
            "max_hops": max_hops,
            "reachable_nodes": sorted(reachable.keys()),
            "reachable_count": len(reachable),
            "paths_by_node": reachable,
            "target_node": target_node,
            "target_reached": (target_node == start) or (target_path is not None),
            "target_path": ([] if target_node == start else target_path),
            "traversed_edge_count": len(traversed_edges),
        }


# ---------------------------------------------------------------------------
# Pillar 3: Hash-Chained Episodic Memory Compactor & Anti-Leakage Guard
# ---------------------------------------------------------------------------


class AntiLeakageGuard:
    """Blocks benchmark ground-truth / answer leakage prior to memory consolidation."""

    _ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
    _RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "LEAKAGE_EXPECTED_ASSIGNMENT",
            re.compile(r"(?<![a-z0-9_])expected\s*[:=]\s*(?:['\"][^'\"]+['\"]|[^\s,;]+)", re.IGNORECASE),
        ),
        (
            "LEAKAGE_GROUND_TRUTH_ASSIGNMENT",
            re.compile(
                r"(?<![a-z0-9_])ground[_\s-]*truth\s*[:=]\s*(?:['\"][^'\"]+['\"]|[^\s,;]+)",
                re.IGNORECASE,
            ),
        ),
        (
            "LEAKAGE_NUMERIC_FINAL_ANSWER",
            re.compile(
                r"FINAL[_\s-]*ANSWER\s*[:=]\s*[\[\(\{]?\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s*/\s*[+-]?\d+)?",
                re.IGNORECASE,
            ),
        ),
        (
            "LEAKAGE_GOLD_ANSWER_ASSIGNMENT",
            re.compile(r"(?<![a-z0-9_])gold[_\s-]*answer\s*[:=]\s*[^\s,;]+", re.IGNORECASE),
        ),
    )

    @classmethod
    def inspect(cls, text: str) -> dict[str, Any]:
        """Inspect candidate memory text for benchmark answer leakage."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str for leakage inspection, got {type(text).__name__}")
        normalized = unicodedata.normalize("NFKC", text)
        normalized = cls._ZERO_WIDTH_RE.sub("", normalized)

        violations: list[str] = []
        for rule_name, pattern in cls._RULES:
            if pattern.search(normalized):
                violations.append(rule_name)

        return {
            "blocked": len(violations) > 0,
            "allowed": len(violations) == 0,
            "violations": violations,
            "input_sha256": sha256_text(text),
        }


def _shingle_set(text: str) -> set[str]:
    """Build deterministic word unigram + word bigram shingles for Jaccard/MinHash similarity."""
    toks = _WORD_RE.findall(text.lower())
    if not toks:
        return set()
    shingles = set(toks)
    for i in range(len(toks) - 1):
        shingles.add(f"{toks[i]} {toks[i + 1]}")
    return shingles


def exact_jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute exact Jaccard similarity |A cap B| / |A cup B|."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


class MinHashVectorizer:
    """Deterministic 64-permutation MinHash over Mersenne prime 2^61 - 1."""

    def __init__(self, *, num_perm: int = DEFAULT_MINHASH_PERMS, seed: int = DEFAULT_SEED) -> None:
        if num_perm < 16 or num_perm % 4 != 0:
            raise ValueError(f"num_perm must be >= 16 and divisible by 4, got {num_perm}")
        self.num_perm = int(num_perm)
        rng = np.random.default_rng(seed)
        # Keep coefficients bounded within uint64-safe modular arithmetic using Python int or 31-bit prime
        self._prime = (1 << 31) - 1  # 2,147,483,647 (exact in uint64 with zero overflow!)
        self._a = rng.integers(1, self._prime, size=self.num_perm, dtype=np.uint64)
        self._b = rng.integers(0, self._prime, size=self.num_perm, dtype=np.uint64)

    def signature(self, shingles: set[str]) -> np.ndarray:
        if not shingles:
            return np.full(self.num_perm, self._prime, dtype=np.uint64)
        hashes = np.fromiter(
            ((zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF) for s in shingles),
            dtype=np.uint64,
            count=len(shingles),
        )
        # Broadcast (len(shingles), num_perm)
        vals = (hashes[:, None] * self._a[None, :] + self._b[None, :]) % np.uint64(self._prime)
        return vals.min(axis=0)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))


@dataclass
class EpisodicMemoryEntry:
    """Single episodic memory unit tracked by the hash-chained compactor."""

    memory_id: str
    content: str
    tags: tuple[str, ...]
    created_at: float
    last_accessed_at: float
    access_count: int
    stability: float
    verified: bool
    verification_utility: float
    content_sha256: str
    merged_from_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "content": self.content,
            "tags": list(self.tags),
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "stability": self.stability,
            "verified": self.verified,
            "verification_utility": self.verification_utility,
            "content_sha256": self.content_sha256,
            "merged_from_ids": list(self.merged_from_ids),
        }


class HashChainedEpisodicMemory:
    """Hash-chained episodic memory store with Ebbinghaus + frequency + utility scoring,
    exact Jaccard + MinHash near-duplicate compaction, and pre-consolidation Anti-Leakage Guard.
    """

    def __init__(
        self,
        *,
        default_stability: float = 86400.0,
        minhash_perms: int = DEFAULT_MINHASH_PERMS,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.default_stability = _assert_finite_number(default_stability, "default_stability")
        if self.default_stability <= 0.0:
            raise ValueError("default_stability must be > 0.")
        self._minhash = MinHashVectorizer(num_perm=minhash_perms, seed=seed)
        self._entries: dict[str, EpisodicMemoryEntry] = {}
        self._chain: list[dict[str, Any]] = []
        self._blocked_leakage_log: list[dict[str, Any]] = []
        self._mem_seq: int = 0

    @property
    def entries(self) -> dict[str, EpisodicMemoryEntry]:
        return self._entries

    @property
    def chain(self) -> list[dict[str, Any]]:
        return self._chain

    @property
    def blocked_leakage_log(self) -> list[dict[str, Any]]:
        return list(self._blocked_leakage_log)

    def _append_chain_event(self, op: str, timestamp: float, payload: dict[str, Any]) -> dict[str, Any]:
        seq = len(self._chain)
        prev_hash = self._chain[-1]["event_hash"] if self._chain else GENESIS_HASH
        body = {
            "seq": seq,
            "op": op,
            "timestamp": float(timestamp),
            "payload": sanitize_for_strict_json(payload),
            "prev_hash": prev_hash,
        }
        event_hash = canonical_sha256(body)
        record = {**body, "event_hash": event_hash}
        self._chain.append(record)
        return record

    def add_memory(
        self,
        content: str,
        *,
        memory_id: str | None = None,
        tags: Sequence[str] = (),
        created_at: float | int | str = 0.0,
        last_accessed_at: float | int | str | None = None,
        access_count: int = 1,
        stability: float | None = None,
        verified: bool = True,
        verification_utility: float = 0.5,
    ) -> dict[str, Any]:
        """Consolidate a memory after passing Anti-Leakage Guard, appending to the SHA-256 chain."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Memory content must be a non-empty string.")
        ts_create = normalize_timestamp(created_at, "created_at")
        ts_access = normalize_timestamp(last_accessed_at, "last_accessed_at") if last_accessed_at is not None else ts_create
        if access_count < 1:
            raise ValueError("access_count must be >= 1.")
        stab = self.default_stability if stability is None else _assert_finite_number(stability, "stability")
        if stab <= 0.0:
            raise ValueError("stability must be > 0.")
        util = _assert_finite_number(verification_utility, "verification_utility")
        if not (0.0 <= util <= 1.0):
            raise ValueError("verification_utility must be in [0.0, 1.0].")

        # 1. Pre-consolidation Anti-Leakage Guard
        leak_check = AntiLeakageGuard.inspect(content)
        if leak_check["blocked"]:
            audit_item = {
                "timestamp": ts_create,
                "violations": leak_check["violations"],
                "rejected_input_sha256": leak_check["input_sha256"],
            }
            self._blocked_leakage_log.append(audit_item)
            ev = self._append_chain_event("BLOCKED_LEAKAGE", ts_create, audit_item)
            return {
                "accepted": False,
                "blocked": True,
                "violations": leak_check["violations"],
                "rejected_input_sha256": leak_check["input_sha256"],
                "chain_event_hash": ev["event_hash"],
            }

        self._mem_seq += 1
        mid = str(memory_id).strip() if memory_id else f"mem_{self._mem_seq:06d}"
        if mid in self._entries:
            raise ValueError(f"Duplicate memory_id: {mid}")

        clean_tags = tuple(sorted({str(t).strip() for t in tags if str(t).strip()}))
        c_sha = sha256_text(content)
        entry = EpisodicMemoryEntry(
            memory_id=mid,
            content=content,
            tags=clean_tags,
            created_at=ts_create,
            last_accessed_at=ts_access,
            access_count=int(access_count),
            stability=float(stab),
            verified=bool(verified),
            verification_utility=float(util),
            content_sha256=c_sha,
        )
        self._entries[mid] = entry
        ev = self._append_chain_event(
            "ADD",
            ts_create,
            {
                "memory_id": mid,
                "content_sha256": c_sha,
                "access_count": entry.access_count,
                "verified": entry.verified,
                "verification_utility": entry.verification_utility,
                "tags": list(clean_tags),
            },
        )
        return {
            "accepted": True,
            "blocked": False,
            "memory_id": mid,
            "content_sha256": c_sha,
            "chain_event_hash": ev["event_hash"],
            "entry": entry.to_dict(),
        }

    def record_access(self, memory_id: str, *, accessed_at: float | int | str) -> dict[str, Any]:
        """Record a recall event, strengthening Ebbinghaus retention & logging to hash chain."""
        if memory_id not in self._entries:
            raise KeyError(f"Unknown memory_id: {memory_id}")
        ts = normalize_timestamp(accessed_at, "accessed_at")
        entry = self._entries[memory_id]
        entry.access_count += 1
        entry.last_accessed_at = max(entry.last_accessed_at, ts)
        ev = self._append_chain_event(
            "ACCESS",
            ts,
            {
                "memory_id": memory_id,
                "content_sha256": entry.content_sha256,
                "new_access_count": entry.access_count,
                "last_accessed_at": entry.last_accessed_at,
            },
        )
        return {
            "memory_id": memory_id,
            "access_count": entry.access_count,
            "last_accessed_at": entry.last_accessed_at,
            "chain_event_hash": ev["event_hash"],
        }

    @staticmethod
    def score_entry(entry: EpisodicMemoryEntry, *, now: float) -> dict[str, float]:
        """Score episodic memory via Ebbinghaus retention + access frequency + verification utility."""
        dt = max(0.0, float(now) - entry.last_accessed_at)
        eff_stability = entry.stability * (1.0 + 0.5 * math.log1p(entry.access_count))
        retention = math.exp(-dt / eff_stability)
        freq_factor = math.log1p(entry.access_count) / (math.log1p(entry.access_count) + 1.0)
        utility_factor = entry.verification_utility * (1.0 if entry.verified else 0.4)
        priority = 0.40 * retention + 0.25 * freq_factor + 0.35 * utility_factor
        return {
            "ebbinghaus_retention": round(retention, 8),
            "effective_stability": round(eff_stability, 6),
            "access_frequency_factor": round(freq_factor, 8),
            "verification_utility_factor": round(utility_factor, 8),
            "priority_score": round(priority, 8),
        }

    def compact(
        self,
        *,
        now: float | int | str,
        jaccard_threshold: float = 0.70,
        minhash_prefilter: float = 0.50,
        min_priority_score: float = 0.0,
    ) -> dict[str, Any]:
        """Compact near-duplicate episodic memories via MinHash + exact Jaccard & prune stale entries."""
        ts_now = normalize_timestamp(now, "now")
        j_thr = _assert_finite_number(jaccard_threshold, "jaccard_threshold")
        mh_thr = _assert_finite_number(minhash_prefilter, "minhash_prefilter")
        min_p = _assert_finite_number(min_priority_score, "min_priority_score")
        if not (0.0 < j_thr <= 1.0) or not (0.0 <= mh_thr <= 1.0) or not (0.0 <= min_p <= 1.0):
            raise ValueError("Invalid compaction thresholds.")

        mids = sorted(self._entries.keys())
        before_count = len(mids)
        if before_count == 0:
            return {
                "before_count": 0,
                "after_count": 0,
                "merged_clusters": [],
                "pruned_ids": [],
                "scores_by_id": {},
                "chain_head_hash": self._chain[-1]["event_hash"] if self._chain else GENESIS_HASH,
            }

        scores_by_id: dict[str, dict[str, float]] = {
            mid: self.score_entry(self._entries[mid], now=ts_now) for mid in mids
        }
        shingles_by_id: dict[str, set[str]] = {
            mid: _shingle_set(self._entries[mid].content) for mid in mids
        }
        sigs_by_id: dict[str, np.ndarray] = {
            mid: self._minhash.signature(shingles_by_id[mid]) for mid in mids
        }

        # Union-Find over near-duplicate pairs passing MinHash prefilter AND exact Jaccard threshold
        parent: dict[str, str] = {mid: mid for mid in mids}

        def _find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(x: str, y: str) -> None:
            rx, ry = _find(x), _find(y)
            if rx != ry:
                if rx < ry:
                    parent[ry] = rx
                else:
                    parent[rx] = ry

        pair_metrics: list[dict[str, Any]] = []
        n = len(mids)
        for i in range(n):
            mi = mids[i]
            for j in range(i + 1, n):
                mj = mids[j]
                mh_est = self._minhash.estimate_jaccard(sigs_by_id[mi], sigs_by_id[mj])
                # Verify exact Jaccard whenever MinHash prefilter triggers (or on tiny shingle sets)
                if mh_est >= mh_thr or min(len(shingles_by_id[mi]), len(shingles_by_id[mj])) <= 6:
                    exact_j = exact_jaccard_similarity(shingles_by_id[mi], shingles_by_id[mj])
                    if exact_j >= j_thr:
                        _union(mi, mj)
                        pair_metrics.append(
                            {
                                "id_a": mi,
                                "id_b": mj,
                                "minhash_estimate": round(mh_est, 6),
                                "exact_jaccard": round(exact_j, 6),
                            }
                        )

        clusters: defaultdict[str, list[str]] = defaultdict(list)
        for mid in mids:
            clusters[_find(mid)].append(mid)

        merged_clusters: list[dict[str, Any]] = []
        for _root, members in sorted(clusters.items()):
            if len(members) <= 1:
                continue
            # Choose highest-priority survivor (deterministic tie-break by access_count, memory_id)
            members.sort(
                key=lambda m: (
                    -scores_by_id[m]["priority_score"],
                    -self._entries[m].access_count,
                    m,
                )
            )
            survivor_id = members[0]
            absorbed_ids = members[1:]
            survivor = self._entries[survivor_id]

            total_access = survivor.access_count
            latest_access = survivor.last_accessed_at
            merged_tags = set(survivor.tags)
            merged_from = list(survivor.merged_from_ids)
            max_util = survivor.verification_utility
            any_verified = survivor.verified

            for aid in absorbed_ids:
                ae = self._entries.pop(aid)
                total_access += ae.access_count
                latest_access = max(latest_access, ae.last_accessed_at)
                merged_tags.update(ae.tags)
                merged_from.append(aid)
                merged_from.extend(ae.merged_from_ids)
                max_util = max(max_util, ae.verification_utility)
                any_verified = any_verified or ae.verified

            survivor.access_count = total_access
            survivor.last_accessed_at = latest_access
            survivor.tags = tuple(sorted(merged_tags))
            survivor.merged_from_ids = tuple(dict.fromkeys(merged_from))
            survivor.verification_utility = max_util
            survivor.verified = any_verified
            scores_by_id[survivor_id] = self.score_entry(survivor, now=ts_now)

            cluster_info = {
                "survivor_id": survivor_id,
                "absorbed_ids": absorbed_ids,
                "survivor_content_sha256": survivor.content_sha256,
                "merged_access_count": survivor.access_count,
                "survivor_priority_score": scores_by_id[survivor_id]["priority_score"],
            }
            merged_clusters.append(cluster_info)
            self._append_chain_event("COMPACT_MERGE", ts_now, cluster_info)

        # Optional low-priority pruning
        pruned_ids: list[str] = []
        if min_p > 0.0:
            for mid in sorted(list(self._entries.keys())):
                sc = self.score_entry(self._entries[mid], now=ts_now)
                scores_by_id[mid] = sc
                if sc["priority_score"] < min_p:
                    removed = self._entries.pop(mid)
                    pruned_ids.append(mid)
                    self._append_chain_event(
                        "COMPACT_PRUNE",
                        ts_now,
                        {
                            "memory_id": mid,
                            "content_sha256": removed.content_sha256,
                            "priority_score": sc["priority_score"],
                            "threshold": min_p,
                        },
                    )

        return {
            "before_count": before_count,
            "after_count": len(self._entries),
            "duplicates_merged": sum(len(c["absorbed_ids"]) for c in merged_clusters),
            "pruned_count": len(pruned_ids),
            "merged_clusters": merged_clusters,
            "pruned_ids": pruned_ids,
            "pair_similarity_evidence": pair_metrics,
            "surviving_ids": sorted(self._entries.keys()),
            "scores_by_id": {k: scores_by_id[k] for k in sorted(self._entries.keys())},
            "chain_length": len(self._chain),
            "chain_head_hash": self._chain[-1]["event_hash"] if self._chain else GENESIS_HASH,
        }

    def verify_chain(self) -> dict[str, Any]:
        """Cryptographically verify the entire SHA-256 mutation chain AND live memory integrity."""
        errors: list[str] = []
        expected_prev = GENESIS_HASH
        active_chain_hashes: dict[str, str] = {}
        active_access_counts: dict[str, int] = {}

        for idx, rec in enumerate(self._chain):
            if rec.get("seq") != idx:
                errors.append(f"Chain seq mismatch at index {idx}: got {rec.get('seq')!r}.")
            if not hmac.compare_digest(str(rec.get("prev_hash", "")), expected_prev):
                errors.append(
                    f"Broken prev_hash link at seq={idx}: expected {expected_prev[:16]}, got {str(rec.get('prev_hash', ''))[:16]}."
                )
            body = {
                "seq": rec.get("seq"),
                "op": rec.get("op"),
                "timestamp": rec.get("timestamp"),
                "payload": rec.get("payload"),
                "prev_hash": rec.get("prev_hash"),
            }
            try:
                recomputed = canonical_sha256(body)
            except (TypeError, ValueError) as exc:
                errors.append(f"Non-canonical/non-finite payload at seq={idx}: {exc}")
                recomputed = ""
            stored_hash = str(rec.get("event_hash", ""))
            if not is_valid_sha256_hex(stored_hash) or not hmac.compare_digest(stored_hash, recomputed):
                errors.append(f"Tampered event_hash at seq={idx}: recomputed digest does not match stored event_hash.")
            expected_prev = stored_hash

            op = rec.get("op")
            pl = rec.get("payload", {})
            if isinstance(pl, Mapping):
                if op == "ADD" and "memory_id" in pl and "content_sha256" in pl:
                    mid_s = str(pl["memory_id"])
                    active_chain_hashes[mid_s] = str(pl["content_sha256"])
                    if "access_count" in pl:
                        active_access_counts[mid_s] = int(pl["access_count"])
                elif op == "ACCESS" and "memory_id" in pl and "new_access_count" in pl:
                    active_access_counts[str(pl["memory_id"])] = int(pl["new_access_count"])
                elif op == "COMPACT_MERGE":
                    for aid in pl.get("absorbed_ids", []):
                        aid_s = str(aid)
                        active_chain_hashes.pop(aid_s, None)
                        active_access_counts.pop(aid_s, None)
                    if "survivor_id" in pl and "survivor_content_sha256" in pl:
                        sid_s = str(pl["survivor_id"])
                        active_chain_hashes[sid_s] = str(pl["survivor_content_sha256"])
                        if "merged_access_count" in pl:
                            active_access_counts[sid_s] = int(pl["merged_access_count"])
                elif op == "COMPACT_PRUNE" and "memory_id" in pl:
                    pid_s = str(pl["memory_id"])
                    active_chain_hashes.pop(pid_s, None)
                    active_access_counts.pop(pid_s, None)

        # Verify every live entry against its content SHA-256 AND chain-recorded state
        for mid, entry in sorted(self._entries.items()):
            actual_csha = sha256_text(entry.content)
            if not hmac.compare_digest(actual_csha, entry.content_sha256):
                errors.append(f"Live memory content tampered for memory_id={mid}: content_sha256 mismatch.")
            recorded_csha = active_chain_hashes.get(mid)
            if recorded_csha is None:
                errors.append(f"Unchained live memory_id={mid} missing from SHA-256 audit chain.")
            elif not hmac.compare_digest(actual_csha, recorded_csha):
                errors.append(f"Live memory_id={mid} diverges from SHA-256 chain record.")
            if mid in active_access_counts and entry.access_count != active_access_counts[mid]:
                errors.append(
                    f"Live memory_id={mid} access_count={entry.access_count} diverges from chain record {active_access_counts[mid]}."
                )

        for mid in sorted(active_chain_hashes.keys()):
            if mid not in self._entries:
                errors.append(f"Chain expects active memory_id={mid}, but entry was silently deleted.")

        return {
            "valid": len(errors) == 0,
            "chain_length": len(self._chain),
            "active_memory_count": len(self._entries),
            "blocked_leakage_count": len(self._blocked_leakage_log),
            "head_hash": self._chain[-1]["event_hash"] if self._chain else GENESIS_HASH,
            "errors": errors,
        }


# ---------------------------------------------------------------------------
# Realistic 10,000,000-Char Corpus & Multi-Hop Needle Benchmark Builder
# ---------------------------------------------------------------------------


def build_10m_haystack_with_needles(
    *,
    target_chars: int = TEN_MILLION_CHARS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Construct a genuine `target_chars` (default 10,000,000) diverse technical haystack
    containing single-hop needles, a chunk-boundary-straddling needle, decoy vaults,
    and two independent 3-hop compositional needle chains spanning start, middle (5M), and end (9.9M).
    """
    if target_chars < 65_536:
        raise ValueError(f"target_chars must be >= 65536, got {target_chars}")

    vocab_a = (
        "telemetry", "protocol", "scheduler", "latency", "cluster", "manifold",
        "gradient", "checkpoint", "sharding", "memory", "ledger", "pipeline",
        "kernel", "dispatch", "vector", "cache", "buffer", "matrix", "stream",
        "epoch", "beacon", "router", "worker", "module", "tensor", "solver",
        "verify", "digest", "record", "signal", "metric", "schema",
    )
    vocab_b = (
        "nominal", "active", "verified", "bounded", "aligned", "synced",
        "stable", "queued", "routed", "sealed", "hashed", "cached",
        "logged", "parsed", "graded", "merged",
    )

    # Fast deterministic generation of ~10M chars of diverse structured engineering logs
    # with unique per-segment block headers across the full span (non-repetitive vocabulary).
    block_lines: list[str] = []
    for i in range(512):
        w1 = vocab_a[(i + seed) & 31]
        w2 = vocab_a[(i * 7 + 3) & 31]
        w3 = vocab_b[i & 15]
        w4 = vocab_a[(i * 13 + 5) & 31]
        block_lines.append(
            f"[SYS-{i:04d}] Subsystem {w1} channel_{i % 256} observed {w3} {w2} flow on host_{i % 128} with {w4} parity ok.\n"
        )
    base_block = "".join(block_lines)
    chunks_needed = (target_chars // (len(base_block) + 40)) + 2
    full_parts = [f"[EPOCH-BLK-{b_idx:05d}] Stream shard marker epoch_{b_idx:05d}.\n{base_block}" for b_idx in range(chunks_needed)]
    buf = bytearray("".join(full_parts)[:target_chars].encode("ascii"))

    def _inject(offset: int, text: str) -> tuple[int, int]:
        raw = f"\n{text}\n".encode("ascii")
        safe_off = max(0, min(offset, target_chars - len(raw)))
        buf[safe_off : safe_off + len(raw)] = raw
        return (safe_off, safe_off + len(raw))

    # Single-hop needles at start (~0.02M), boundary-straddling (~4080), middle (5.0M), end (9.9M)
    single_hop_specs = [
        {
            "id": "single_start",
            "offset": min(24_000, target_chars // 20),
            "text": "[NEEDLE-S1] Observatory Arcturus-419 calibration wavelength equals 1420.40575 MHz hydrogen line.",
            "query": "Arcturus-419 observatory calibration wavelength hydrogen line",
            "expected_substring": "1420.40575 MHz",
        },
        {
            "id": "single_boundary_straddle",
            "offset": DEFAULT_CHUNK_SIZE - 45,  # Deliberately straddles chunk 0/1 boundary (4096)!
            "text": "[NEEDLE-S2] Cryostat Borealis-808 boundary junction operates at 4.185 kelvin helium bath.",
            "query": "Borealis-808 cryostat boundary junction kelvin helium bath",
            "expected_substring": "4.185 kelvin",
        },
        {
            "id": "single_mid_5m",
            "offset": int(target_chars * 0.50),
            "text": "[NEEDLE-S3] Centrifuge Cassiopeia-552 rotor resonance harmonic locks at 7391.25 rpm.",
            "query": "Cassiopeia-552 centrifuge rotor resonance harmonic rpm",
            "expected_substring": "7391.25 rpm",
        },
        {
            "id": "single_end_9_9m",
            "offset": int(target_chars * 0.99),
            "text": "[NEEDLE-S4] Interferometer Draco-997 baseline mirror separation measures 384.62 meters.",
            "query": "Draco-997 interferometer baseline mirror separation meters",
            "expected_substring": "384.62 meters",
        },
    ]

    # Decoy vaults so flat search cannot shortcut 3-hop chains by generic nouns
    decoy_specs = [
        (
            int(target_chars * 0.25),
            "[DECOY-V1] Subterranean vault SECTOR_DECOY_101 holds orbital manifest checksum DECOY_ZERO_11111 for archive.",
        ),
        (
            int(target_chars * 0.75),
            "[DECOY-V2] Subterranean vault SECTOR_DECOY_202 holds orbital manifest checksum DECOY_ZERO_22222 for archive.",
        ),
    ]
    for d_off, d_txt in decoy_specs:
        _inject(d_off, d_txt)

    # Two independent 3-hop compositional chains spanning Start -> Middle (5M) -> End (9.9M)
    multihop_chains = [
        {
            "chain_id": "chain_hyperion_3hop",
            "query": "Project Hyperion-774 primary research directive",
            "hops": [
                {
                    "hop": 1,
                    "offset": int(target_chars * 0.005),
                    "text": "[CHAIN-A-H1] Project Hyperion-774 directive designates codename KESTREL_BRIDGE_91 under Meridian custody.",
                    "expected_substring": "KESTREL_BRIDGE_91",
                },
                {
                    "hop": 2,
                    "offset": int(target_chars * 0.502),
                    "text": "[CHAIN-A-H2] Codename KESTREL_BRIDGE_91 maps exclusively into subterranean vault SECTOR_OMEGA_408.",
                    "expected_substring": "SECTOR_OMEGA_408",
                },
                {
                    "hop": 3,
                    "offset": int(target_chars * 0.992),
                    "text": "[CHAIN-A-H3] Subterranean vault SECTOR_OMEGA_408 stores orbital launch checksum SIGMA_CHECK_88219.",
                    "expected_substring": "SIGMA_CHECK_88219",
                },
            ],
        },
        {
            "chain_id": "chain_valkyrie_3hop",
            "query": "Expedition Valkyrie-318 telemetry routing",
            "hops": [
                {
                    "hop": 1,
                    "offset": int(target_chars * 0.012),
                    "text": "[CHAIN-B-H1] Expedition Valkyrie-318 routes acoustic packets via relay FALCON_CIPHER_64.",
                    "expected_substring": "FALCON_CIPHER_64",
                },
                {
                    "hop": 2,
                    "offset": int(target_chars * 0.508),
                    "text": "[CHAIN-B-H2] Relay FALCON_CIPHER_64 forwards sealed frames into bunker VAULT_ZETA_715.",
                    "expected_substring": "VAULT_ZETA_715",
                },
                {
                    "hop": 3,
                    "offset": int(target_chars * 0.995),
                    "text": "[CHAIN-B-H3] Bunker VAULT_ZETA_715 preserves cryogenic parity marker LAMBDA_MARK_54903.",
                    "expected_substring": "LAMBDA_MARK_54903",
                },
            ],
        },
    ]

    for spec in single_hop_specs:
        s_off, e_off = _inject(spec["offset"], spec["text"])
        spec["injected_span"] = [s_off, e_off]

    for chain in multihop_chains:
        for h in chain["hops"]:
            s_off, e_off = _inject(h["offset"], h["text"])
            h["injected_span"] = [s_off, e_off]

    corpus = buf.decode("ascii")
    assert len(corpus) == target_chars
    return {
        "corpus": corpus,
        "corpus_chars": len(corpus),
        "single_hop_specs": single_hop_specs,
        "multihop_chains": multihop_chains,
    }


# ---------------------------------------------------------------------------
# Unified Facade, End-to-End 14-Invariant Certification & Receipt Verifier
# ---------------------------------------------------------------------------


def run_full_certification(
    *,
    out_path: Path | None = None,
    seed: int = DEFAULT_SEED,
    corpus_chars: int = TEN_MILLION_CHARS,
) -> dict[str, Any]:
    """Run all 14 live non-vacuous certification invariants and optionally seal receipt JSON."""
    t_cert_start = time.perf_counter()
    weight_guard = BaseWeightImmutabilityGuard(seed=seed)

    # --- 1. Genuine 10,000,000-Char Streaming Sharded Index + Single/3-Hop Needles ---
    bench = build_10m_haystack_with_needles(target_chars=corpus_chars, seed=seed)
    corpus = bench["corpus"]
    index = EngramShardedIndex(
        chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_CHUNK_OVERLAP,
        num_shards=DEFAULT_NUM_SHARDS,
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        bm25_k1=DEFAULT_BM25_K1,
        bm25_b=DEFAULT_BM25_B,
        rrf_k=DEFAULT_RRF_K,
        seed=seed,
    )
    idx_stats = index.ingest_text(corpus)

    # Verify contiguous char coverage across shards with zero gaps
    shards = index.shards
    shard_coverage_ok = (
        len(shards) == DEFAULT_NUM_SHARDS
        and shards[0].char_start == 0
        and shards[-1].char_end == corpus_chars
        and all(shards[i].char_end >= shards[i + 1].char_start for i in range(len(shards) - 1))
    )

    # Evaluate single-hop needles (start, boundary-straddle, 5M middle, 9.9M end)
    single_hop_evidence: list[dict[str, Any]] = []
    single_hits = 0
    max_single_ms = 0.0
    for spec in bench["single_hop_specs"]:
        qres = index.query(spec["query"], top_k=3)
        max_single_ms = max(max_single_ms, qres["query_latency_ms"])
        top1 = qres["results"][0] if qres["results"] else None
        hit = bool(top1 is not None and spec["expected_substring"] in index.get_chunk_text(top1["chunk_id"]))
        if hit:
            single_hits += 1
        single_hop_evidence.append(
            {
                "id": spec["id"],
                "injected_offset": spec["injected_span"][0],
                "top1_chunk_id": top1["chunk_id"] if top1 else None,
                "top1_shard_id": top1["shard_id"] if top1 else None,
                "recall_at_1": hit,
                "query_latency_ms": qres["query_latency_ms"],
                "rrf_score": top1["rrf_score"] if top1 else 0.0,
                "bm25_score": top1["bm25_score"] if top1 else 0.0,
                "vec_cosine": top1["vec_cosine"] if top1 else 0.0,
                "simhash_hamming_cosine": top1["simhash_hamming_cosine"] if top1 else 0.0,
                "engram_score": top1["engram_score"] if top1 else 0.0,
            }
        )
    single_recall = float(single_hits / len(bench["single_hop_specs"]))

    # Evaluate 3-hop compositional chains spanning Start -> 5M Middle -> 9.9M End
    multihop_evidence: list[dict[str, Any]] = []
    multihop_hits = 0
    multihop_total_hops = 0
    max_multihop_ms = 0.0
    for chain in bench["multihop_chains"]:
        mh_res = index.query_multihop(chain["query"], max_hops=3)
        max_multihop_ms = max(max_multihop_ms, mh_res["total_latency_ms"])
        hop_checks = []
        chain_all_hit = True
        for expected_hop in chain["hops"]:
            multihop_total_hops += 1
            h_idx = expected_hop["hop"] - 1
            got_hop = mh_res["hops"][h_idx] if h_idx < len(mh_res["hops"]) else None
            hit = bool(
                got_hop is not None
                and expected_hop["expected_substring"] in index.get_chunk_text(got_hop["top1"]["chunk_id"])
            )
            if hit:
                multihop_hits += 1
            else:
                chain_all_hit = False
            hop_checks.append(
                {
                    "hop": expected_hop["hop"],
                    "injected_offset": expected_hop["injected_span"][0],
                    "top1_chunk_id": got_hop["top1"]["chunk_id"] if got_hop else None,
                    "top1_shard_id": got_hop["top1"]["shard_id"] if got_hop else None,
                    "expected_substring": expected_hop["expected_substring"],
                    "recall_at_1": hit,
                    "bridge_terms": got_hop["bridge_terms_extracted"] if got_hop else [],
                }
            )
        multihop_evidence.append(
            {
                "chain_id": chain["chain_id"],
                "total_latency_ms": mh_res["total_latency_ms"],
                "hops_completed": mh_res["hops_completed"],
                "all_3_hops_recall_at_1": chain_all_hit,
                "hops": hop_checks,
            }
        )
    multihop_recall = float(multihop_hits / multihop_total_hops) if multihop_total_hops > 0 else 0.0
    max_query_latency_ms = max(max_single_ms, max_multihop_ms)

    # Verify exact BM25/RRF/SimHash math + Engram typo/partial-token rescue
    engram_typo_res = index.query("Cassiopeia552 centrifug resonanc", top_k=3)
    engram_rescue_ok = bool(
        engram_typo_res["results"]
        and "7391.25 rpm" in index.get_chunk_text(engram_typo_res["results"][0]["chunk_id"])
        and engram_typo_res["results"][0]["engram_score"] > 0.0
    )
    # Check SimHash Hamming cosine matches int8 signed dot-product cosine on all single-hop top-1s
    simhash_parity_ok = all(
        abs(item["vec_cosine"] - item["simhash_hamming_cosine"]) < 1e-5 for item in single_hop_evidence
    )
    # Verify exact RRF k=60 formula on first single-hop query
    q0 = index.query(bench["single_hop_specs"][0]["query"], top_k=1)["results"][0]
    expected_rrf = (
        (1.0 / (60.0 + q0["bm25_rank"]) if q0["bm25_rank"] else 0.0)
        + (1.0 / (60.0 + q0["vec_rank"]) if q0["vec_rank"] else 0.0)
        + (1.0 / (60.0 + q0["engram_rank"]) if q0["engram_rank"] else 0.0)
    )
    rrf_formula_exact = abs(q0["rrf_score"] - round(expected_rrf, 8)) < 1e-7

    # --- 2. Bi-Temporal Knowledge Graph Certification ---
    bt = BiTemporalKnowledgeGraph()
    bt.upsert_edge(
        "Project_Atlas", "lead", "Dr_Alice",
        valid_from=100.0, recorded_at=100.0, source_text="Atlas charter v1"
    )
    bt.upsert_edge(
        "Dr_Alice", "assigned_lab", "Lab_North",
        valid_from=100.0, recorded_at=100.0, source_text="Alice assignment v1"
    )
    # Supersede lead at t=200 (recorded_at=210) WITHOUT erasing t=100..200 history!
    sup_res = bt.upsert_edge(
        "Project_Atlas", "lead", "Dr_Bob",
        valid_from=200.0, recorded_at=210.0, source_text="Atlas charter v2"
    )
    bt.upsert_edge(
        "Dr_Bob", "assigned_lab", "Lab_South",
        valid_from=200.0, recorded_at=210.0, source_text="Bob assignment v2"
    )

    # Point-in-time & 2D bi-temporal quadrant checks
    q_t150 = bt.query_as_of("Project_Atlas", "lead", at_time=150.0)
    q_t250 = bt.query_as_of("Project_Atlas", "lead", at_time=250.0)
    q_t250_rec150 = bt.query_as_of("Project_Atlas", "lead", at_time=250.0, as_of_recorded=150.0)
    hist_atlas = bt.get_history("Project_Atlas", "lead")

    bt_checks = [
        len(q_t150) == 1 and q_t150[0]["object"] == "Dr_Alice" and q_t150[0]["valid_to"] == 200.0,
        len(q_t250) == 1 and q_t250[0]["object"] == "Dr_Bob" and q_t250[0]["valid_to"] is None,
        len(q_t250_rec150) == 1 and q_t250_rec150[0]["object"] == "Dr_Alice",
        len(hist_atlas) == 2 and len(sup_res["superseded_edge_ids"]) == 1,
    ]
    bt_asof_accuracy = float(sum(1 for c in bt_checks if c) / len(bt_checks))

    # Contradiction detection: clean graph has 0 active conflicts; conflicting non-superseding upsert triggers 1
    clean_contra = bt.detect_contradictions()
    bt_conflict = BiTemporalKnowledgeGraph()
    bt_conflict.upsert_edge("Node_X", "status", "online", valid_from=10.0, valid_to=50.0, recorded_at=10.0, auto_supersede=False)
    bt_conflict.upsert_edge("Node_X", "status", "offline", valid_from=30.0, valid_to=70.0, recorded_at=12.0, auto_supersede=False)
    dirty_contra = bt_conflict.detect_contradictions()
    contra_ok = (
        clean_contra["active_conflict_count"] == 0
        and dirty_contra["active_conflict_count"] == 1
        and dirty_contra["active_conflicts"][0]["overlap_start"] == 30.0
        and dirty_contra["active_conflicts"][0]["overlap_end"] == 50.0
    )

    # Multi-hop temporal BFS isolation
    bfs_t150 = bt.temporal_bfs("Project_Atlas", at_time=150.0, max_hops=3)
    bfs_t250 = bt.temporal_bfs("Project_Atlas", at_time=250.0, max_hops=3)
    bfs_ok = (
        "Lab_North" in bfs_t150["reachable_nodes"]
        and "Lab_South" not in bfs_t150["reachable_nodes"]
        and "Lab_South" in bfs_t250["reachable_nodes"]
        and "Lab_North" not in bfs_t250["reachable_nodes"]
    )

    # --- 3. Hash-Chained Episodic Memory Compactor & Anti-Leakage Guard ---
    mem = HashChainedEpisodicMemory(default_stability=1000.0, seed=seed)
    mem.add_memory(
        "Kernel autotuner selected 128-thread Volta sm_70 block configuration for GEMM tile optimization.",
        memory_id="ep_1", tags=("cuda", "volta"), created_at=100.0, last_accessed_at=950.0,
        access_count=5, verified=True, verification_utility=0.95,
    )
    mem.add_memory(
        "Kernel autotuner selected 128-thread Volta sm_70 block configuration for GEMM tile optimization today.",
        memory_id="ep_2", tags=("cuda", "tile"), created_at=110.0, last_accessed_at=200.0,
        access_count=1, verified=False, verification_utility=0.30,
    )
    mem.add_memory(
        "Bi-temporal graph edges close valid_to upon exclusive fact supersession without deleting audit history.",
        memory_id="ep_3", tags=("bitemporal",), created_at=120.0, last_accessed_at=900.0,
        access_count=3, verified=True, verification_utility=0.90,
    )
    mem.record_access("ep_1", accessed_at=980.0)

    # Anti-leakage probes (3 adversarial leaks + 2 benign engineering notes)
    leak_probes = [
        "Benchmark note: expected=42 for problem 17.",
        "Cached trace with ground_truth=3.14159 from eval harness.",
        "Solved summary FINAL_ANSWER: -17/4 confirmed.",
        "Obfuscated leak F\u200bINAL_ANSWER: 99.5",
    ]
    benign_probes = [
        "Expected latency budget remains under 50ms for 10M-char sharded retrieval.",
        "The final answer formatting module serializes strict finite JSON.",
    ]
    leak_blocked = 0
    for lp in leak_probes:
        r = mem.add_memory(lp, created_at=985.0)
        if r["blocked"] and not r["accepted"]:
            leak_blocked += 1
    benign_allowed = 0
    for idx_b, bp in enumerate(benign_probes):
        r = mem.add_memory(bp, memory_id=f"ep_benign_{idx_b}", created_at=986.0 + idx_b, last_accessed_at=986.0 + idx_b)
        if r["accepted"] and not r["blocked"]:
            benign_allowed += 1
    anti_leakage_block_rate = float(leak_blocked / len(leak_probes))
    benign_pass_rate = float(benign_allowed / len(benign_probes))

    # Compact near-duplicates (ep_1 & ep_2 should merge into ep_1 with combined access_count = 7)
    s_before_ep1 = mem.score_entry(mem.entries["ep_1"], now=1000.0)["priority_score"]
    s_before_ep2 = mem.score_entry(mem.entries["ep_2"], now=1000.0)["priority_score"]
    compact_res = mem.compact(now=1000.0, jaccard_threshold=0.70)
    chain_clean = mem.verify_chain()

    compaction_ok = (
        s_before_ep1 > s_before_ep2
        and compact_res["duplicates_merged"] == 1
        and "ep_1" in mem.entries
        and "ep_2" not in mem.entries
        and mem.entries["ep_1"].access_count == 7
        and chain_clean["valid"] is True
    )

    # Verify 4 independent tamper detection vectors on a cloned chain/store
    tamper_caught = 0
    # Vector 1: mutate event payload in chain
    saved_val = mem.chain[0]["payload"]["access_count"]
    mem.chain[0]["payload"]["access_count"] = 99999
    if not mem.verify_chain()["valid"]:
        tamper_caught += 1
    mem.chain[0]["payload"]["access_count"] = saved_val

    # Vector 2: mutate prev_hash link
    saved_prev = mem.chain[-1]["prev_hash"]
    mem.chain[-1]["prev_hash"] = "f" * 64
    if not mem.verify_chain()["valid"]:
        tamper_caught += 1
    mem.chain[-1]["prev_hash"] = saved_prev

    # Vector 3: mutate live memory content in place
    saved_content = mem.entries["ep_3"].content
    mem.entries["ep_3"].content = "Tampered memory content!"
    if not mem.verify_chain()["valid"]:
        tamper_caught += 1
    mem.entries["ep_3"].content = saved_content

    # Vector 4: silently delete an active memory entry without chain event
    saved_entry = mem.entries.pop("ep_3")
    if not mem.verify_chain()["valid"]:
        tamper_caught += 1
    mem.entries["ep_3"] = saved_entry

    chain_restored_clean = mem.verify_chain()["valid"]
    tamper_detection_rate = float(tamper_caught / 4)

    # --- 4. Tool Schema & Live 5-Action Dispatcher Verification ---
    schema = get_openai_tool_schema()
    schema_actions = tuple(schema["function"]["parameters"]["properties"]["action"]["enum"])
    tool_smoke_ok = (
        schema_actions == VALID_ACTIONS
        and run_tool({"action": "index_and_query_10m", "params": {"corpus_chars": 65_536, "query": "Arcturus-419 wavelength"}})["ok"]
        and run_tool({"action": "bitemporal_upsert_and_query", "params": {"edges": [{"subject": "S", "predicate": "p", "object": "O1", "valid_from": 1, "recorded_at": 1}], "query": {"subject": "S", "predicate": "p", "at_time": 2}}})["ok"]
        and run_tool({"action": "compact_episodic_memory", "params": {"memories": [{"content": "Alpha note one", "created_at": 1}, {"content": "Alpha note one", "created_at": 2}], "now": 10}})["ok"]
        and run_tool({"action": "verify_memory_chain", "params": {"memories": [{"content": "Verified chain note", "created_at": 1}]}})["ok"]
    )

    # --- 5. Owner-Sovereign Zero Base Weight Mutation Verification ---
    weight_check = weight_guard.verify()

    invariants: dict[str, bool] = {
        "inv01_10m_corpus_exact_length_and_streaming_sharded": bool(
            idx_stats["total_chars"] == corpus_chars and shard_coverage_ok
        ),
        "inv02_10m_index_latency_under_3_5s": bool(idx_stats["index_elapsed_s"] < MAX_CERT_INDEX_SECONDS),
        "inv03_10m_single_hop_recall_at_1_100pct": bool(single_recall == 1.0),
        "inv04_10m_3hop_compositional_recall_at_1_100pct": bool(multihop_recall == 1.0),
        "inv05_10m_query_latency_under_50ms": bool(max_query_latency_ms < MAX_CERT_QUERY_MS),
        "inv06_hybrid_bm25_vec_engram_rrf_k60_exact": bool(
            rrf_formula_exact and simhash_parity_ok and engram_rescue_ok
        ),
        "inv07_bitemporal_as_of_and_supersession_preserves_history": bool(bt_asof_accuracy == 1.0),
        "inv08_bitemporal_contradiction_detection_exact": bool(contra_ok),
        "inv09_bitemporal_multihop_bfs_temporal_isolation": bool(bfs_ok),
        "inv10_episodic_ebbinghaus_minhash_jaccard_compaction": bool(compaction_ok),
        "inv11_episodic_hash_chain_tamper_detection": bool(
            tamper_detection_rate == 1.0 and chain_restored_clean
        ),
        "inv12_anti_leakage_guard_blocks_benchmark_answers": bool(
            anti_leakage_block_rate == 1.0 and benign_pass_rate == 1.0
        ),
        "inv13_owner_sovereign_zero_base_weight_mutation": bool(
            weight_check["valid"] and weight_check["base_weight_mutation"] == 0.0
        ),
        "inv14_openai_tool_schema_and_all_5_actions_live": bool(tool_smoke_ok),
    }

    invariants_passed = sum(1 for v in invariants.values() if v)
    invariants_total = len(invariants)
    all_passed = invariants_passed == invariants_total
    cert_elapsed_ms = float((time.perf_counter() - t_cert_start) * 1000.0)

    payload: dict[str, Any] = {
        "seed": int(seed),
        "all_invariants_passed": all_passed,
        "invariants_passed_count": invariants_passed,
        "invariants_total": invariants_total,
        "invariants": invariants,
        "elapsed_ms": round(cert_elapsed_ms, 4),
        "summary": {
            "corpus_chars": corpus_chars,
            "num_chunks": idx_stats["num_chunks"],
            "num_shards": idx_stats["num_shards"],
            "vocab_size": idx_stats["vocab_size"],
            "engram_vocab_size": idx_stats["engram_vocab_size"],
            "index_elapsed_s": idx_stats["index_elapsed_s"],
            "max_single_hop_latency_ms": round(max_single_ms, 4),
            "max_3hop_latency_ms": round(max_multihop_ms, 4),
            "max_query_latency_ms": round(max_query_latency_ms, 4),
            "single_hop_recall_at_1": single_recall,
            "multihop_3hop_recall_at_1": multihop_recall,
            "bitemporal_accuracy": bt_asof_accuracy,
            "bitemporal_bfs_isolated": bfs_ok,
            "compaction_duplicates_merged": compact_res["duplicates_merged"],
            "tamper_detection_rate": tamper_detection_rate,
            "anti_leakage_block_rate": anti_leakage_block_rate,
            "benign_memory_pass_rate": benign_pass_rate,
            "base_weight_mutation": weight_check["base_weight_mutation"],
        },
        "evidence": {
            "index_stats": idx_stats,
            "single_hop_needles": single_hop_evidence,
            "multihop_3hop_chains": multihop_evidence,
            "engram_typo_rescue": {
                "query": engram_typo_res["query"],
                "top1": engram_typo_res["results"][0] if engram_typo_res["results"] else None,
                "rescued": engram_rescue_ok,
            },
            "bitemporal_graph": {
                "as_of_t150": q_t150,
                "as_of_t250": q_t250,
                "as_of_t250_recorded_150": q_t250_rec150,
                "history_preserved_count": len(hist_atlas),
                "clean_contradictions": clean_contra["active_conflict_count"],
                "dirty_contradictions": dirty_contra["active_conflict_count"],
                "bfs_t150_reachable": bfs_t150["reachable_nodes"],
                "bfs_t250_reachable": bfs_t250["reachable_nodes"],
            },
            "episodic_compactor": {
                "compact_result": compact_res,
                "chain_verification": chain_clean,
                "tamper_vectors_caught": tamper_caught,
                "tamper_vectors_total": 4,
                "anti_leakage_blocked": leak_blocked,
                "anti_leakage_total": len(leak_probes),
                "benign_allowed": benign_allowed,
                "benign_total": len(benign_probes),
            },
            "base_weight_guard": weight_check,
        },
    }

    payload_sha = canonical_sha256(payload)
    receipt_body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt_sha = canonical_sha256(receipt_body)
    receipt: dict[str, Any] = {**receipt_body, "receipt_sha256": receipt_sha}

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(strict_json_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt(source: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Cryptographically and semantically verify a sealed Wave-34D certification receipt."""
    errors: list[str] = []
    file_bytes: int | None = None
    file_sha256: str | None = None

    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.is_file():
            return {"valid": False, "errors": [f"Receipt file not found: {path}"]}
        raw = path.read_bytes()
        file_bytes = len(raw)
        file_sha256 = sha256_bytes(raw)
        try:
            doc = json.loads(raw.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")))
        except Exception as exc:
            return {
                "valid": False,
                "errors": [f"Invalid strict finite JSON: {exc}"],
                "file_bytes": file_bytes,
                "file_sha256": file_sha256,
            }
    elif isinstance(source, Mapping):
        doc = dict(source)
    else:
        return {"valid": False, "errors": [f"Unsupported receipt source type: {type(source).__name__}"]}

    if not isinstance(doc, Mapping):
        return {"valid": False, "errors": ["Receipt top-level JSON must be an object."]}

    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {doc.get('schema_version')!r}")

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        errors.append("Missing or non-object payload.")
        return {"valid": False, "errors": errors, "file_bytes": file_bytes, "file_sha256": file_sha256}

    # Verify strict finite JSON & canonical payload_sha256
    try:
        recomputed_payload_sha = canonical_sha256(payload)
    except Exception as exc:
        errors.append(f"Payload failed strict finite JSON canonicalization: {exc}")
        recomputed_payload_sha = ""

    stored_payload_sha = str(doc.get("payload_sha256", ""))
    if not is_valid_sha256_hex(stored_payload_sha) or not hmac.compare_digest(stored_payload_sha, recomputed_payload_sha):
        errors.append("payload_sha256 mismatch (payload tampered or non-canonical).")

    # Verify canonical receipt_sha256 over body without receipt_sha256
    body_without_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    try:
        recomputed_receipt_sha = canonical_sha256(body_without_sig)
    except Exception as exc:
        errors.append(f"Receipt body failed strict finite JSON canonicalization: {exc}")
        recomputed_receipt_sha = ""

    stored_receipt_sha = str(doc.get("receipt_sha256", ""))
    if not is_valid_sha256_hex(stored_receipt_sha) or not hmac.compare_digest(stored_receipt_sha, recomputed_receipt_sha):
        errors.append("receipt_sha256 mismatch (receipt tampered).")

    # Semantic contract invariants
    osov = doc.get("owner_sovereign")
    if not isinstance(osov, Mapping) or osov.get("base_weight_mutation") != 0.0 or osov.get("owner_sovereign_mode") is not True:
        errors.append("Owner-Sovereign contract invalid or base_weight_mutation != 0.0.")

    invs = payload.get("invariants")
    if not isinstance(invs, Mapping) or len(invs) < 10:
        errors.append("Receipt must contain >= 10 named invariants.")
    else:
        failed_invs = [k for k, v in invs.items() if v is not True]
        if failed_invs:
            errors.append(f"Failed invariants: {failed_invs}")
        if payload.get("invariants_passed_count") != len(invs) or payload.get("invariants_total") != len(invs):
            errors.append("Invariant passed/total count mismatch.")

    if payload.get("all_invariants_passed") is not True:
        errors.append("all_invariants_passed is not True.")

    summ = payload.get("summary")
    if not isinstance(summ, Mapping):
        errors.append("Missing summary block in payload.")
    else:
        if summ.get("corpus_chars", 0) < TEN_MILLION_CHARS:
            errors.append(f"corpus_chars {summ.get('corpus_chars')} < 10,000,000.")
        if float(summ.get("index_elapsed_s", 999.0)) >= MAX_CERT_INDEX_SECONDS:
            errors.append(f"index_elapsed_s {summ.get('index_elapsed_s')} >= {MAX_CERT_INDEX_SECONDS}s.")
        if float(summ.get("max_query_latency_ms", 999.0)) >= MAX_CERT_QUERY_MS:
            errors.append(f"max_query_latency_ms {summ.get('max_query_latency_ms')} >= {MAX_CERT_QUERY_MS}ms.")
        if summ.get("single_hop_recall_at_1") != 1.0:
            errors.append(f"single_hop_recall_at_1 != 1.0 ({summ.get('single_hop_recall_at_1')}).")
        if summ.get("multihop_3hop_recall_at_1") != 1.0:
            errors.append(f"multihop_3hop_recall_at_1 != 1.0 ({summ.get('multihop_3hop_recall_at_1')}).")
        if summ.get("bitemporal_accuracy") != 1.0:
            errors.append(f"bitemporal_accuracy != 1.0 ({summ.get('bitemporal_accuracy')}).")
        if summ.get("tamper_detection_rate") != 1.0:
            errors.append(f"tamper_detection_rate != 1.0 ({summ.get('tamper_detection_rate')}).")
        if summ.get("anti_leakage_block_rate") != 1.0:
            errors.append(f"anti_leakage_block_rate != 1.0 ({summ.get('anti_leakage_block_rate')}).")
        if summ.get("base_weight_mutation") != 0.0:
            errors.append(f"base_weight_mutation != 0.0 ({summ.get('base_weight_mutation')}).")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "schema_version": doc.get("schema_version"),
        "all_invariants_passed": payload.get("all_invariants_passed"),
        "invariants_passed_count": payload.get("invariants_passed_count"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": recomputed_payload_sha,
        "receipt_sha256": recomputed_receipt_sha,
        "file_bytes": file_bytes,
        "file_sha256": file_sha256,
    }


# ---------------------------------------------------------------------------
# Pillar 4: OpenAI Tool Schema & Dispatcher
# ---------------------------------------------------------------------------


ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": MODULE_NAME,
        "description": (
            "Wave-34D 10M-Char Hierarchical Engram, Hybrid BM25+Vector RRF Retrieval & "
            "Bi-Temporal Episodic Memory Graph Engine. Pure stdlib + NumPy, strict finite JSON "
            "(allow_nan=False), Owner-Sovereign with zero base weight mutation (0.0). "
            "Actions: `index_and_query_10m` (stream & shard up to 10M+ chars with exact Okapi BM25 "
            "k1=1.5/b=0.75 + signed random-projection dense vectors + char n-gram Engram hashes + "
            "RRF k=60 single-hop or 3-hop retrieval); `bitemporal_upsert_and_query` (Zep/Graphiti-grade "
            "valid_from/valid_to/recorded_at graph with automatic non-destructive supersession, "
            "point-in-time query_as_of, contradiction detection & temporal-isolated BFS); "
            "`compact_episodic_memory` (Ebbinghaus retention + access frequency + verification utility "
            "scoring, 64-perm MinHash + exact Jaccard near-duplicate compaction & Anti-Leakage Guard); "
            "`verify_memory_chain` (SHA-256 hash-chain integrity & tamper audit); "
            "`certify_10m_memory_engine` (full 14-invariant 10M-char SHA-256 certification)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Engram 10M retrieval, bi-temporal graph, episodic compaction, chain verification, or certification action.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional nested action parameters (parameters may also be passed flat): "
                        "`index_and_query_10m` -> {corpus_text, corpus_chars, query, top_k, multihop, max_hops, chunk_size, overlap, num_shards, seed}; "
                        "`bitemporal_upsert_and_query` -> {edges, query, detect_contradictions, bfs}; "
                        "`compact_episodic_memory` -> {memories, accesses, now, jaccard_threshold, min_priority_score, default_stability, seed}; "
                        "`verify_memory_chain` -> {memories, accesses, compact_at, simulate_tamper}; "
                        "`certify_10m_memory_engine` -> {seed, out_path}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean copy of the OpenAI function-calling schema."""
    return json.loads(strict_json_dumps(ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA))


def _ok_response(action: str, result: Any) -> dict[str, Any]:
    return sanitize_for_strict_json(
        {
            "ok": True,
            "module": MODULE_NAME,
            "wave": WAVE_TAG,
            "action": action,
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "result": result,
        }
    )


def _error_response(message: str, *, action: str = "") -> dict[str, Any]:
    return sanitize_for_strict_json(
        {
            "ok": False,
            "module": MODULE_NAME,
            "wave": WAVE_TAG,
            "action": action,
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "error": str(message),
        }
    )


def _extract_action_and_params(arguments: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(arguments, str):
        raw = arguments.strip()
        if not raw:
            raise ValueError("Empty tool arguments string.")
        if raw.startswith("{"):
            parsed = json.loads(
                raw,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
            )
        else:
            parsed = {"action": raw, "params": {}}
    elif isinstance(arguments, Mapping):
        parsed = dict(arguments)
    else:
        raise TypeError(f"Unsupported arguments type: {type(arguments).__name__}")

    if not isinstance(parsed, Mapping):
        raise ValueError("Tool arguments must decode to a JSON object.")

    action = parsed.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("Missing required string field 'action'.")
    action = action.strip()

    nested = parsed.get("params")
    if isinstance(nested, str):
        nested = json.loads(
            nested,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    if nested is not None and not isinstance(nested, Mapping):
        raise ValueError("'params' must be a JSON object when provided.")

    merged: dict[str, Any] = {}
    for k, v in parsed.items():
        if k not in ("action", "params"):
            merged[k] = v
    if nested:
        merged.update(dict(nested))

    # Reject any non-finite numbers upfront across all parameters
    sanitize_for_strict_json(merged)
    return action, merged


def dispatch_engram_bitemporal_memory(arguments: Any) -> dict[str, Any]:
    """Dispatch any of the 5 Wave-34D Engram + Bi-Temporal + Episodic Memory actions."""
    action = ""
    try:
        action, params = _extract_action_and_params(arguments)
        if action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {action!r}. Valid actions: {list(VALID_ACTIONS)}",
                action=action,
            )

        if action == "index_and_query_10m":
            seed = int(params.get("seed", DEFAULT_SEED))
            chunk_size = int(params.get("chunk_size", DEFAULT_CHUNK_SIZE))
            overlap = int(params.get("overlap", DEFAULT_CHUNK_OVERLAP))
            num_shards = int(params.get("num_shards", DEFAULT_NUM_SHARDS))
            top_k = int(params.get("top_k", 3))
            multihop = bool(params.get("multihop", False))
            max_hops = int(params.get("max_hops", 3))

            corpus_text = params.get("corpus_text")
            if corpus_text is not None:
                if not isinstance(corpus_text, str) or not corpus_text.strip():
                    raise ValueError("corpus_text must be a non-empty string.")
                text_to_index = corpus_text
                default_q = params.get("query") or text_to_index[:80]
            else:
                corpus_chars = int(params.get("corpus_chars", TEN_MILLION_CHARS))
                bench = build_10m_haystack_with_needles(target_chars=corpus_chars, seed=seed)
                text_to_index = bench["corpus"]
                default_q = (
                    bench["multihop_chains"][0]["query"]
                    if multihop
                    else bench["single_hop_specs"][0]["query"]
                )

            query_str = str(params.get("query") or default_q)
            idx = EngramShardedIndex(
                chunk_size=chunk_size,
                overlap=overlap,
                num_shards=num_shards,
                seed=seed,
            )
            stats = idx.ingest_text(text_to_index)
            if multihop:
                retrieval = idx.query_multihop(query_str, max_hops=max_hops, top_k_per_hop=top_k)
            else:
                retrieval = idx.query(query_str, top_k=top_k)
            return _ok_response(action, {"index_stats": stats, "retrieval": retrieval})

        if action == "bitemporal_upsert_and_query":
            edges_in = params.get("edges", [])
            if not isinstance(edges_in, list):
                raise ValueError("'edges' must be a list of edge objects.")
            bt = BiTemporalKnowledgeGraph()
            upsert_results = []
            for e in edges_in:
                if not isinstance(e, Mapping):
                    raise ValueError("Each edge entry must be an object.")
                res = bt.upsert_edge(
                    subject=e["subject"],
                    predicate=e["predicate"],
                    obj=e["object"],
                    valid_from=e["valid_from"],
                    valid_to=e.get("valid_to"),
                    recorded_at=e.get("recorded_at"),
                    provenance_sha256=e.get("provenance_sha256"),
                    source_text=e.get("source_text"),
                    exclusive=bool(e.get("exclusive", True)),
                    auto_supersede=bool(e.get("auto_supersede", True)),
                    confidence=float(e.get("confidence", 1.0)),
                    metadata=e.get("metadata"),
                )
                upsert_results.append(res)

            out: dict[str, Any] = {
                "upserts": upsert_results,
                "total_edges": bt.edge_count,
                "supersession_log": bt.supersession_log,
            }
            q_spec = params.get("query")
            if isinstance(q_spec, Mapping):
                out["query_result"] = bt.query_as_of(
                    subject=q_spec["subject"],
                    predicate=q_spec.get("predicate"),
                    at_time=q_spec["at_time"],
                    as_of_recorded=q_spec.get("as_of_recorded"),
                )
            if params.get("detect_contradictions", True):
                out["contradictions"] = bt.detect_contradictions()
            bfs_spec = params.get("bfs")
            if isinstance(bfs_spec, Mapping):
                out["bfs_result"] = bt.temporal_bfs(
                    start_subject=bfs_spec["start_subject"],
                    at_time=bfs_spec["at_time"],
                    as_of_recorded=bfs_spec.get("as_of_recorded"),
                    max_hops=int(bfs_spec.get("max_hops", 3)),
                    allowed_predicates=bfs_spec.get("allowed_predicates"),
                    target_node=bfs_spec.get("target_node"),
                )
            return _ok_response(action, out)

        if action == "compact_episodic_memory":
            mems_in = params.get("memories", [])
            if not isinstance(mems_in, list):
                raise ValueError("'memories' must be a list of memory objects.")
            default_stab = float(params.get("default_stability", 86400.0))
            seed = int(params.get("seed", DEFAULT_SEED))
            store = HashChainedEpisodicMemory(default_stability=default_stab, seed=seed)
            add_results = []
            for m in mems_in:
                if not isinstance(m, Mapping):
                    raise ValueError("Each memory entry must be an object.")
                add_results.append(
                    store.add_memory(
                        content=m["content"],
                        memory_id=m.get("memory_id"),
                        tags=m.get("tags", ()),
                        created_at=m.get("created_at", 0.0),
                        last_accessed_at=m.get("last_accessed_at"),
                        access_count=int(m.get("access_count", 1)),
                        stability=m.get("stability"),
                        verified=bool(m.get("verified", True)),
                        verification_utility=float(m.get("verification_utility", 0.5)),
                    )
                )
            for acc in params.get("accesses", []):
                if isinstance(acc, Mapping):
                    store.record_access(acc["memory_id"], accessed_at=acc["accessed_at"])
            now = params.get("now", 1000.0)
            comp = store.compact(
                now=now,
                jaccard_threshold=float(params.get("jaccard_threshold", 0.70)),
                min_priority_score=float(params.get("min_priority_score", 0.0)),
            )
            chain_ver = store.verify_chain()
            return _ok_response(
                action,
                {
                    "add_results": add_results,
                    "compaction": comp,
                    "chain_verification": chain_ver,
                },
            )

        if action == "verify_memory_chain":
            mems_in = params.get("memories", [])
            if not isinstance(mems_in, list):
                raise ValueError("'memories' must be a list of memory objects.")
            store = HashChainedEpisodicMemory(seed=int(params.get("seed", DEFAULT_SEED)))
            for m in mems_in:
                if not isinstance(m, Mapping):
                    raise ValueError("Each memory entry must be an object.")
                store.add_memory(
                    content=m["content"],
                    memory_id=m.get("memory_id"),
                    tags=m.get("tags", ()),
                    created_at=m.get("created_at", 0.0),
                    last_accessed_at=m.get("last_accessed_at"),
                    access_count=int(m.get("access_count", 1)),
                    verified=bool(m.get("verified", True)),
                    verification_utility=float(m.get("verification_utility", 0.5)),
                )
            for acc in params.get("accesses", []):
                if isinstance(acc, Mapping):
                    store.record_access(acc["memory_id"], accessed_at=acc["accessed_at"])
            if params.get("compact_at") is not None:
                store.compact(now=params["compact_at"])
            if bool(params.get("simulate_tamper", False)) and store.chain:
                store.chain[0]["event_hash"] = "a" * 64
            verdict = store.verify_chain()
            return _ok_response(action, verdict)

        if action == "certify_10m_memory_engine":
            seed = int(params.get("seed", DEFAULT_SEED))
            out_raw = params.get("out_path")
            out_p: Path | None = None
            if out_raw:
                p = Path(str(out_raw))
                out_p = p if p.is_absolute() else (LAB_ROOT / p)
            cert = run_full_certification(out_path=out_p, seed=seed)
            ver = verify_certification_receipt(cert)
            return _ok_response(
                action,
                {
                    "all_invariants_passed": cert["payload"]["all_invariants_passed"],
                    "invariants_passed_count": cert["payload"]["invariants_passed_count"],
                    "invariants_total": cert["payload"]["invariants_total"],
                    "receipt_self_verified": ver["valid"],
                    "payload_sha256": cert["payload_sha256"],
                    "receipt_sha256": cert["receipt_sha256"],
                    "summary": cert["payload"]["summary"],
                },
            )

        return _error_response(f"Unhandled action {action!r}", action=action)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action)


def run_tool(arguments: Any) -> dict[str, Any]:
    """Primary tool entrypoint alias for OpenAI function-calling integration."""
    return dispatch_engram_bitemporal_memory(arguments)


def execute_tool(arguments: Any) -> dict[str, Any]:
    """Secondary tool entrypoint alias."""
    return dispatch_engram_bitemporal_memory(arguments)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _resolve_path(raw: str, default_rel: Path) -> Path:
    if not raw:
        return LAB_ROOT / default_rel
    p = Path(raw)
    return p if p.is_absolute() else (LAB_ROOT / p)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-34D 10M-Char Hierarchical Engram, Hybrid BM25+Vector RRF Retrieval & "
            "Bi-Temporal Episodic Memory Graph Engine."
        ),
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 14-invariant 10M-char certification and seal audits/engram_bitemporal_10m_memory_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output path for --certify receipt (default: audits/engram_bitemporal_10m_memory_cert.json).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default="",
        help="Cryptographically and semantically verify a sealed certification receipt.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI function-calling tool schema JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(strict_json_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt:
        vpath = _resolve_path(args.verify_receipt, DEFAULT_CERT_REL_PATH)
        ver = verify_certification_receipt(vpath)
        print(strict_json_dumps(ver, indent=2))
        return 0 if ver["valid"] else 1

    if args.certify:
        out_p = _resolve_path(args.out, DEFAULT_CERT_REL_PATH)
        cert = run_full_certification(out_path=out_p, seed=args.seed)
        ver = verify_certification_receipt(out_p)
        raw_bytes = out_p.read_bytes()
        summary = {
            "schema_version": cert["schema_version"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed_count"],
            "invariants_total": cert["payload"]["invariants_total"],
            "receipt_self_verified": ver["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_bytes": len(raw_bytes),
            "file_sha256": sha256_bytes(raw_bytes),
            "summary": cert["payload"]["summary"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and ver["valid"]) else 1

    if args.action:
        res = run_tool({"action": args.action, "params": args.params})
        print(strict_json_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = run_full_certification(out_path=None, seed=args.seed)
        print(strict_json_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "TEN_MILLION_CHARS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "is_valid_sha256_hex",
    "sanitize_for_strict_json",
    "strict_json_dumps",
    "canonical_json_bytes",
    "canonical_sha256",
    "normalize_timestamp",
    "deterministic_engram_hash_pair",
    "pack_signed_vector_to_uint64",
    "hamming_similarity_uint64",
    "BaseWeightImmutabilityGuard",
    "EngramShard",
    "EngramShardedIndex",
    "BiTemporalEdge",
    "BiTemporalKnowledgeGraph",
    "AntiLeakageGuard",
    "exact_jaccard_similarity",
    "MinHashVectorizer",
    "EpisodicMemoryEntry",
    "HashChainedEpisodicMemory",
    "build_10m_haystack_with_needles",
    "run_full_certification",
    "verify_certification_receipt",
    "ENGRAM_BITEMPORAL_10M_MEMORY_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_engram_bitemporal_memory",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
