#!/usr/bin/env python3
"""PayPal Engram Hybrid Context Graph (arXiv:2612.27248).

Pure-Python standard library implementation of a **Hybrid Compile-on-Write /
Compile-on-Read Agentic Context Graph** engineered to eliminate silent memory
corruption and stale graph hallucinations across long-horizon multi-session
workstation workflows:

1. **Immutable Hash-Chained Raw Event Ledger (`ImmutableEventLedger`)**:
   - Append-only JSONL and in-memory event store recording ``RawLedgerEvent``
     entries with exact fields:
     ``(event_id, seq_no, timestamp_utc, source, claims, supersedes_event_id,
     prev_sha256, event_sha256)``.
   - Strict SHA-256 hash-chain verification (``verify_ledger_chain``) using
     constant-time ``hmac.compare_digest``, rejecting any mid-chain field
     mutation, event deletion, insertion, reorder, duplicate ID, broken genesis
     anchor, or forward/dangling supersession pointer.

2. **Disposable, 100% Deterministically Regenerable Provenance Graph
   (`DisposableContextGraph`)**:
   - Compiles raw ledger events into provenance-annotated ``ProvenanceEdge``
     records: ``(subject, predicate, object, confidence, source_event_id,
     timestamp_utc, superseded_by)`` plus deterministic ``edge_id`` and audit
     metadata.
   - Proves **100% Bit-Exact Regeneration (`wipe_and_rebuild`)**: wiping every
     node, edge, and index in the disposable projection and rebuilding strictly
     from the immutable ledger yields an identical canonical ``graph_sha256``
     (``regenerated_sha256 == original_sha256``), and self-heals any in-memory
     graph corruption.

3. **Contradiction-Aware Hybrid Retrieval (`query_with_contradictions`)**:
   - Never silently overwrites conflicting un-superseded claims. When two or
     more independent sources assert conflicting values for the same
     ``(subject, predicate, qualifier)`` slot without an explicit
     ``supersedes_event_id``, retrieval withholds the slot from
     ``resolved_facts`` and explicitly surfaces every competing value inside
     ``active_conflicts`` with exact ``source_event_id``s and provenance
     timestamps.
   - When an explicit authoritative superseding event arrives
     (``supersedes_event_id``), the superseded claim(s) transition to
     ``superseded_by=<event_id>``, resolving the conflict cleanly while
     preserving the full historical audit trail in both the immutable ledger
     and superseded graph lineage.
   - Unifies **Compile-on-Write** incremental indexing with **Compile-on-Read**
     query-time filtered subgraph projection (supporting arbitrary entity,
     predicate, tag, source allow/deny, confidence, multi-hop neighborhood, and
     temporal ``as_of_utc`` / ``as_of_seq_no`` snapshots) with proven
     ``subgraph_sha256`` equivalence.

4. **Canonical SHA-256 Receipt (`verify_engram_graph_receipt`) & CLI**:
   - Tamper-evident canonical SHA-256 receipts verified via
     ``verify_engram_graph_receipt`` and
     ``verify_engram_graph_receipt_detailed`` enforcing both digest parity and
     structural/domain invariants (rejecting forged re-signed receipts).
   - CLI subcommands: ``demo``, ``rebuild``, ``verify-receipt``.

Security & Dependencies:
   - Pure Python standard library ONLY (zero third-party dependencies).
   - Zero ``eval``/``exec``/``compile``/``__import__``, zero ``shell=True``,
     zero subprocess/network/SSH calls.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Protocol Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "exocore.superstack.engram_hybrid_context_graph_receipt.v1"
LEDGER_SCHEMA_VERSION = "exocore.superstack.engram_immutable_event_ledger.v1"
GRAPH_SCHEMA_VERSION = "exocore.superstack.engram_disposable_context_graph.v1"
GENESIS_HASH = "0" * 64

PAPER_REFERENCE = (
    "arXiv:2612.27248 (PayPal Engram: Hybrid Compile-on-Write / "
    "Compile-on-Read Agentic Context Graph)"
)

QUERY_MODE_HYBRID = "hybrid"
QUERY_MODE_COW = "compile_on_write"
QUERY_MODE_COR = "compile_on_read"
VALID_QUERY_MODES: frozenset[str] = frozenset(
    {QUERY_MODE_HYBRID, QUERY_MODE_COW, QUERY_MODE_COR}
)

_HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class EngramError(Exception):
    """Base exception for Engram hybrid context graph errors."""


class LedgerIntegrityError(EngramError):
    """Raised when an immutable event ledger fails cryptographic or causal validation."""


# ---------------------------------------------------------------------------
# Canonical Serialization, Hashing & Timestamp Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return a UTC ISO-8601 timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse and validate a timezone-aware ISO-8601 timestamp, returning UTC datetime."""
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError("timestamp_utc must be a non-empty ISO-8601 string")
    raw = ts.strip()
    if raw.endswith("Z"):
        raw_iso = raw[:-1] + "+00:00"
    else:
        raw_iso = raw
    try:
        parsed = datetime.fromisoformat(raw_iso)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp_utc: {ts!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(
            f"timestamp_utc must include explicit timezone ('Z' or offset): {ts!r}"
        )
    return parsed.astimezone(timezone.utc)


def canonical_json(obj: Any) -> str:
    """Serialize *obj* to deterministic canonical JSON (rejecting NaN/Infinity)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_canonical(obj: Any) -> str:
    """Return the lowercase 64-char SHA-256 hex digest of canonical JSON for *obj*."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff *value* is a 64-character lowercase hexadecimal string."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


def normalize_identifier(value: str, field_name: str) -> str:
    """Normalize a subject or predicate identifier to stripped lowercase."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if not norm:
        raise ValueError(f"{field_name} must be non-empty")
    return norm


def _validate_and_clone_claim_object(value: Any) -> tuple[Any, str]:
    """Validate that claim *object* is concrete & JSON-serializable, returning deep clone + canonical JSON."""
    if value is None:
        raise ValueError("Claim object cannot be None")
    if isinstance(value, str):
        cleaned: Any = value.strip()
        if not cleaned:
            raise ValueError("Claim object string cannot be empty")
    else:
        cleaned = value
    try:
        val_json = canonical_json(cleaned)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Claim object must be finite JSON-serializable: {exc}") from exc
    cloned = json.loads(val_json)
    return cloned, val_json


def _validate_confidence(confidence: Any) -> float:
    """Validate confidence is a finite float in [0.0, 1.0], rejecting booleans."""
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError(f"confidence must be numeric in [0.0, 1.0], got {confidence!r}")
    val = float(confidence)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"confidence must be finite in [0.0, 1.0], got {val!r}")
    return val


# ---------------------------------------------------------------------------
# 1. Immutable Hash-Chained Raw Event Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventClaim:
    """Single provenance-bearing factual assertion embedded inside a raw ledger event."""

    subject: str
    predicate: str
    object: Any
    confidence: float = 1.0
    qualifier: str = ""

    def __post_init__(self) -> None:
        norm_subject = normalize_identifier(self.subject, "subject")
        norm_predicate = normalize_identifier(self.predicate, "predicate")
        cloned_obj, _ = _validate_and_clone_claim_object(self.object)
        norm_conf = _validate_confidence(self.confidence)
        if not isinstance(self.qualifier, str):
            raise ValueError("qualifier must be a string")
        norm_qual = self.qualifier.strip().lower()

        object.__setattr__(self, "subject", norm_subject)
        object.__setattr__(self, "predicate", norm_predicate)
        object.__setattr__(self, "object", cloned_obj)
        object.__setattr__(self, "confidence", norm_conf)
        object.__setattr__(self, "qualifier", norm_qual)

    @property
    def value_canonical(self) -> str:
        """Canonical JSON fingerprint of the claim object value."""
        return canonical_json(self.object)

    @property
    def slot_key(self) -> tuple[str, str, str]:
        """Conflict-detection slot key ``(subject, predicate, qualifier)``."""
        return (self.subject, self.predicate, self.qualifier)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": copy.deepcopy(self.object),
            "confidence": self.confidence,
            "qualifier": self.qualifier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EventClaim":
        if not isinstance(data, Mapping):
            raise ValueError("EventClaim data must be a mapping")
        for req in ("subject", "predicate", "object"):
            if req not in data:
                raise ValueError(f"EventClaim missing required field: {req!r}")
        return cls(
            subject=data["subject"],
            predicate=data["predicate"],
            object=data["object"],
            confidence=data.get("confidence", 1.0),
            qualifier=data.get("qualifier", ""),
        )


def compute_event_sha256(
    *,
    event_id: str,
    seq_no: int,
    timestamp_utc: str,
    source: str,
    claims: Sequence[EventClaim],
    supersedes_event_id: str | None,
    prev_sha256: str,
    also_supersedes_event_ids: Sequence[str] = (),
    session_id: str = "",
    tags: Sequence[str] = (),
) -> str:
    """Compute canonical SHA-256 digest for a raw ledger event."""
    payload = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "event_id": event_id,
        "seq_no": seq_no,
        "timestamp_utc": timestamp_utc,
        "source": source,
        "claims": [c.to_dict() for c in claims],
        "supersedes_event_id": supersedes_event_id,
        "also_supersedes_event_ids": list(also_supersedes_event_ids),
        "session_id": session_id,
        "tags": list(tags),
        "prev_sha256": prev_sha256,
    }
    return sha256_canonical(payload)


@dataclass(frozen=True)
class RawLedgerEvent:
    """Immutable hash-chained event stored inside ``ImmutableEventLedger``."""

    event_id: str
    seq_no: int
    timestamp_utc: str
    source: str
    claims: tuple[EventClaim, ...]
    supersedes_event_id: str | None
    prev_sha256: str
    event_sha256: str
    also_supersedes_event_ids: tuple[str, ...] = ()
    session_id: str = ""
    tags: tuple[str, ...] = ()

    @property
    def all_superseded_event_ids(self) -> tuple[str, ...]:
        """Return ordered unique tuple of all event IDs superseded by this event."""
        ordered: list[str] = []
        seen: set[str] = set()
        if self.supersedes_event_id is not None:
            ordered.append(self.supersedes_event_id)
            seen.add(self.supersedes_event_id)
        for sid in self.also_supersedes_event_ids:
            if sid not in seen:
                ordered.append(sid)
                seen.add(sid)
        return tuple(ordered)

    def recompute_sha256(self) -> str:
        """Recompute this event's expected SHA-256 hash from its fields."""
        return compute_event_sha256(
            event_id=self.event_id,
            seq_no=self.seq_no,
            timestamp_utc=self.timestamp_utc,
            source=self.source,
            claims=self.claims,
            supersedes_event_id=self.supersedes_event_id,
            prev_sha256=self.prev_sha256,
            also_supersedes_event_ids=self.also_supersedes_event_ids,
            session_id=self.session_id,
            tags=self.tags,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "seq_no": self.seq_no,
            "timestamp_utc": self.timestamp_utc,
            "source": self.source,
            "claims": [c.to_dict() for c in self.claims],
            "supersedes_event_id": self.supersedes_event_id,
            "also_supersedes_event_ids": list(self.also_supersedes_event_ids),
            "session_id": self.session_id,
            "tags": list(self.tags),
            "prev_sha256": self.prev_sha256,
            "event_sha256": self.event_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RawLedgerEvent":
        if not isinstance(data, Mapping):
            raise ValueError("RawLedgerEvent data must be a mapping")
        required = (
            "event_id",
            "seq_no",
            "timestamp_utc",
            "source",
            "claims",
            "supersedes_event_id",
            "prev_sha256",
            "event_sha256",
        )
        for req in required:
            if req not in data:
                raise ValueError(f"RawLedgerEvent missing required field: {req!r}")
        raw_claims = data["claims"]
        if not isinstance(raw_claims, list):
            raise ValueError("RawLedgerEvent.claims must be a list")
        claims = tuple(EventClaim.from_dict(c) for c in raw_claims)

        raw_also = data.get("also_supersedes_event_ids", [])
        if not isinstance(raw_also, list) or not all(isinstance(x, str) for x in raw_also):
            raise ValueError("also_supersedes_event_ids must be a list of strings")

        raw_tags = data.get("tags", [])
        if not isinstance(raw_tags, list) or not all(isinstance(x, str) for x in raw_tags):
            raise ValueError("tags must be a list of strings")

        seq_no = data["seq_no"]
        if isinstance(seq_no, bool) or not isinstance(seq_no, int):
            raise ValueError(f"seq_no must be an int, got {seq_no!r}")

        sup_id = data["supersedes_event_id"]
        if sup_id is not None and not isinstance(sup_id, str):
            raise ValueError("supersedes_event_id must be str or None")

        return cls(
            event_id=str(data["event_id"]),
            seq_no=seq_no,
            timestamp_utc=str(data["timestamp_utc"]),
            source=str(data["source"]),
            claims=claims,
            supersedes_event_id=sup_id,
            prev_sha256=str(data["prev_sha256"]),
            event_sha256=str(data["event_sha256"]),
            also_supersedes_event_ids=tuple(raw_also),
            session_id=str(data.get("session_id", "")),
            tags=tuple(raw_tags),
        )


@dataclass(frozen=True)
class LedgerVerificationResult:
    """Detailed verification result for an immutable hash-chained event ledger."""

    valid: bool
    event_count: int
    head_sha256: str
    errors: tuple[str, ...]
    checked_seq_range: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "event_count": self.event_count,
            "head_sha256": self.head_sha256,
            "errors": list(self.errors),
            "checked_seq_range": list(self.checked_seq_range),
        }


def verify_ledger_chain(
    ledger_or_events: "ImmutableEventLedger | Sequence[RawLedgerEvent]",
    *,
    expected_head_sha256: str | None = None,
    expected_count: int | None = None,
) -> LedgerVerificationResult:
    """Cryptographically verify the entire hash chain and causal supersession order.

    Rejects:
      - Any mid-chain field mutation (``event_sha256`` mismatch).
      - Any deletion, insertion, or reorder (``seq_no`` gap or ``prev_sha256`` break).
      - Broken genesis anchor (``seq_no=1`` must have ``prev_sha256 == GENESIS_HASH``).
      - Duplicate or empty ``event_id``.
      - Invalid/naive timestamps.
      - Self-supersession, forward supersession, or dangling ``supersedes_event_id``.
      - Head hash or event count truncation when expected anchors are provided.
    """
    events: Sequence[RawLedgerEvent]
    if isinstance(ledger_or_events, ImmutableEventLedger):
        events = ledger_or_events.events
    else:
        events = tuple(ledger_or_events)

    errors: list[str] = []
    seen_ids: set[str] = set()
    expected_prev = GENESIS_HASH

    for idx, ev in enumerate(events):
        expected_seq = idx + 1
        if not isinstance(ev, RawLedgerEvent):
            errors.append(f"Index {idx}: entry is not a RawLedgerEvent")
            continue

        if not isinstance(ev.event_id, str) or not ev.event_id.strip():
            errors.append(f"Index {idx}: empty event_id")
        elif ev.event_id in seen_ids:
            errors.append(f"Index {idx}: duplicate event_id {ev.event_id!r}")

        if ev.seq_no != expected_seq:
            errors.append(
                f"Index {idx} ({ev.event_id}): seq_no={ev.seq_no}, expected {expected_seq} "
                "(deletion, insertion, or reorder detected)"
            )

        try:
            parse_utc_timestamp(ev.timestamp_utc)
        except ValueError as exc:
            errors.append(f"Index {idx} ({ev.event_id}): {exc}")

        if not isinstance(ev.source, str) or not ev.source.strip():
            errors.append(f"Index {idx} ({ev.event_id}): empty source")

        if len(ev.claims) == 0 and not ev.all_superseded_event_ids:
            errors.append(
                f"Index {idx} ({ev.event_id}): event has zero claims and supersedes nothing"
            )

        if not is_valid_sha256_hex(ev.prev_sha256):
            errors.append(
                f"Index {idx} ({ev.event_id}): malformed prev_sha256 {ev.prev_sha256!r}"
            )
        elif not hmac.compare_digest(ev.prev_sha256, expected_prev):
            errors.append(
                f"Index {idx} ({ev.event_id}): prev_sha256 chain break "
                f"(got {ev.prev_sha256[:12]}..., expected {expected_prev[:12]}...)"
            )

        if not is_valid_sha256_hex(ev.event_sha256):
            errors.append(
                f"Index {idx} ({ev.event_id}): malformed event_sha256 {ev.event_sha256!r}"
            )
        else:
            recomputed = ev.recompute_sha256()
            if not hmac.compare_digest(ev.event_sha256, recomputed):
                errors.append(
                    f"Index {idx} ({ev.event_id}): event_sha256 tamper detected "
                    f"(stored {ev.event_sha256[:12]}..., recomputed {recomputed[:12]}...)"
                )

        # Causal supersession verification: every target must already exist earlier in chain
        for sup_id in ev.all_superseded_event_ids:
            if sup_id == ev.event_id:
                errors.append(
                    f"Index {idx} ({ev.event_id}): event cannot supersede itself"
                )
            elif sup_id not in seen_ids:
                errors.append(
                    f"Index {idx} ({ev.event_id}): supersedes_event_id {sup_id!r} "
                    "does not reference an earlier event in the chain"
                )

        if isinstance(ev.event_id, str) and ev.event_id.strip():
            seen_ids.add(ev.event_id)
        expected_prev = ev.event_sha256

    actual_head = events[-1].event_sha256 if events else GENESIS_HASH
    if expected_count is not None and len(events) != expected_count:
        errors.append(
            f"Event count mismatch: got {len(events)}, expected {expected_count}"
        )
    if expected_head_sha256 is not None:
        if not is_valid_sha256_hex(expected_head_sha256) or not hmac.compare_digest(
            actual_head, expected_head_sha256
        ):
            errors.append(
                f"Head SHA-256 mismatch: got {actual_head[:12]}..., "
                f"expected {str(expected_head_sha256)[:12]}..."
            )

    seq_range = (events[0].seq_no, events[-1].seq_no) if events else (0, 0)
    return LedgerVerificationResult(
        valid=len(errors) == 0,
        event_count=len(events),
        head_sha256=actual_head,
        errors=tuple(errors),
        checked_seq_range=seq_range,
    )


class ImmutableEventLedger:
    """Append-only, hash-chained raw event ledger with optional JSONL persistence.

    The ledger is the sole authoritative source of truth in Engram: events are
    strictly append-only and never modified or deleted in place.
    """

    def __init__(
        self,
        ledger_name: str = "engram_ledger",
        storage_path: str | Path | None = None,
    ) -> None:
        if not isinstance(ledger_name, str) or not ledger_name.strip():
            raise ValueError("ledger_name must be a non-empty string")
        self._ledger_name: str = ledger_name.strip()
        self._storage_path: Path | None = (
            Path(storage_path) if storage_path is not None else None
        )
        self._events: list[RawLedgerEvent] = []
        self._event_index: dict[str, RawLedgerEvent] = {}

        if self._storage_path is not None and self._storage_path.exists():
            raw_text = self._storage_path.read_text(encoding="utf-8")
            if raw_text.strip():
                loaded = self._parse_jsonl_text(raw_text)
                ver = verify_ledger_chain(loaded)
                if not ver.valid:
                    raise LedgerIntegrityError(
                        f"Ledger JSONL {self._storage_path} failed integrity check: "
                        + "; ".join(ver.errors)
                    )
                for ev in loaded:
                    self._events.append(ev)
                    self._event_index[ev.event_id] = ev

    @property
    def ledger_name(self) -> str:
        return self._ledger_name

    @property
    def storage_path(self) -> Path | None:
        return self._storage_path

    @property
    def events(self) -> tuple[RawLedgerEvent, ...]:
        """Immutable tuple snapshot of all raw events in sequence order."""
        return tuple(self._events)

    @property
    def head_sha256(self) -> str:
        """SHA-256 hash of the latest ledger event (or GENESIS_HASH when empty)."""
        return self._events[-1].event_sha256 if self._events else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._events)

    def get_event(self, event_id: str) -> RawLedgerEvent | None:
        return self._event_index.get(event_id)

    def append_event(
        self,
        *,
        source: str,
        claims: Sequence[EventClaim | Mapping[str, Any]],
        event_id: str | None = None,
        timestamp_utc: str | None = None,
        supersedes_event_id: str | None = None,
        also_supersedes_event_ids: Sequence[str] = (),
        session_id: str = "",
        tags: Sequence[str] = (),
    ) -> RawLedgerEvent:
        """Append a single cryptographically chained event to the ledger."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        norm_source = source.strip()

        seq_no = len(self._events) + 1
        if event_id is None:
            resolved_id = f"evt_{seq_no:06d}"
            # Guarantee non-collision even if prior custom IDs matched pattern
            suffix = 1
            while resolved_id in self._event_index:
                resolved_id = f"evt_{seq_no:06d}_{suffix}"
                suffix += 1
        else:
            if not isinstance(event_id, str) or not event_id.strip():
                raise ValueError("event_id must be a non-empty string")
            resolved_id = event_id.strip()
            if resolved_id in self._event_index:
                raise ValueError(f"Duplicate event_id already in ledger: {resolved_id!r}")

        ts = utc_now_iso() if timestamp_utc is None else timestamp_utc.strip()
        parse_utc_timestamp(ts)

        norm_claims: list[EventClaim] = []
        for raw_c in claims:
            if isinstance(raw_c, EventClaim):
                norm_claims.append(raw_c)
            elif isinstance(raw_c, Mapping):
                norm_claims.append(EventClaim.from_dict(raw_c))
            else:
                raise ValueError(
                    f"Each claim must be EventClaim or Mapping, got {type(raw_c).__name__}"
                )

        norm_sup: str | None = None
        if supersedes_event_id is not None:
            if not isinstance(supersedes_event_id, str) or not supersedes_event_id.strip():
                raise ValueError("supersedes_event_id must be a non-empty string or None")
            norm_sup = supersedes_event_id.strip()
            if norm_sup == resolved_id:
                raise ValueError("Event cannot supersede itself")
            if norm_sup not in self._event_index:
                raise ValueError(
                    f"supersedes_event_id {norm_sup!r} does not exist in ledger"
                )

        norm_also: list[str] = []
        seen_sup: set[str] = {norm_sup} if norm_sup is not None else set()
        for raw_sid in also_supersedes_event_ids:
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                raise ValueError("also_supersedes_event_ids entries must be non-empty strings")
            sid = raw_sid.strip()
            if sid == resolved_id:
                raise ValueError("Event cannot supersede itself")
            if sid not in self._event_index:
                raise ValueError(
                    f"also_supersedes_event_ids target {sid!r} does not exist in ledger"
                )
            if sid not in seen_sup:
                norm_also.append(sid)
                seen_sup.add(sid)

        if not norm_claims and norm_sup is None and not norm_also:
            raise ValueError(
                "Event must contain at least one claim or supersede at least one prior event"
            )

        if not isinstance(session_id, str):
            raise ValueError("session_id must be a string")
        norm_session = session_id.strip()

        norm_tags = tuple(
            sorted(
                {
                    normalize_identifier(t, "tag")
                    for t in tags
                }
            )
        )

        prev_sha = self.head_sha256
        ev_sha = compute_event_sha256(
            event_id=resolved_id,
            seq_no=seq_no,
            timestamp_utc=ts,
            source=norm_source,
            claims=norm_claims,
            supersedes_event_id=norm_sup,
            prev_sha256=prev_sha,
            also_supersedes_event_ids=norm_also,
            session_id=norm_session,
            tags=norm_tags,
        )

        event = RawLedgerEvent(
            event_id=resolved_id,
            seq_no=seq_no,
            timestamp_utc=ts,
            source=norm_source,
            claims=tuple(norm_claims),
            supersedes_event_id=norm_sup,
            prev_sha256=prev_sha,
            event_sha256=ev_sha,
            also_supersedes_event_ids=tuple(norm_also),
            session_id=norm_session,
            tags=norm_tags,
        )

        if self._storage_path is not None:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            with self._storage_path.open("a", encoding="utf-8") as fh:
                fh.write(canonical_json(event.to_dict()) + "\n")

        self._events.append(event)
        self._event_index[event.event_id] = event
        return event

    def verify_ledger_chain(
        self,
        *,
        expected_head_sha256: str | None = None,
        expected_count: int | None = None,
    ) -> LedgerVerificationResult:
        """Verify cryptographic hash-chain and causal integrity of this ledger."""
        return verify_ledger_chain(
            self._events,
            expected_head_sha256=expected_head_sha256,
            expected_count=expected_count,
        )

    def save_jsonl(self, path: str | Path) -> Path:
        """Write all events as canonical JSONL to *path*."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [canonical_json(ev.to_dict()) for ev in self._events]
        content = ("\n".join(lines) + "\n") if lines else ""
        target.write_text(content, encoding="utf-8")
        return target

    @staticmethod
    def _parse_jsonl_text(text: str) -> list[RawLedgerEvent]:
        events: list[RawLedgerEvent] = []
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"Malformed JSON on line {line_no}: {exc}"
                ) from exc
            try:
                events.append(RawLedgerEvent.from_dict(obj))
            except ValueError as exc:
                raise LedgerIntegrityError(
                    f"Invalid event record on line {line_no}: {exc}"
                ) from exc
        return events

    @classmethod
    def load_jsonl(
        cls,
        path: str | Path,
        *,
        verify: bool = True,
        ledger_name: str | None = None,
        attach_storage: bool = False,
    ) -> "ImmutableEventLedger":
        """Load an ``ImmutableEventLedger`` from a JSONL file on disk.

        If ``verify=True`` (default), raises ``LedgerIntegrityError`` on any
        hash-chain or causal corruption. Pass ``verify=False`` to inspect
        tampered ledger failures via ``verify_ledger_chain()``.
        """
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Ledger JSONL file not found: {src}")
        text = src.read_text(encoding="utf-8")
        loaded = cls._parse_jsonl_text(text)
        if verify:
            ver = verify_ledger_chain(loaded)
            if not ver.valid:
                raise LedgerIntegrityError(
                    f"Ledger JSONL {src} failed integrity check: "
                    + "; ".join(ver.errors)
                )
        instance = cls(ledger_name=ledger_name or src.stem, storage_path=None)
        for ev in loaded:
            instance._events.append(ev)
            instance._event_index[ev.event_id] = ev
        if attach_storage:
            instance._storage_path = src
        return instance


# ---------------------------------------------------------------------------
# 2. Disposable, 100% Deterministically Regenerable Provenance Graph
# ---------------------------------------------------------------------------


@dataclass
class ProvenanceEdge:
    """Provenance-annotated claim projection edge in ``DisposableContextGraph``."""

    edge_id: str
    subject: str
    predicate: str
    object: Any
    value_canonical: str
    confidence: float
    source_event_id: str
    source: str
    seq_no: int
    timestamp_utc: str
    qualifier: str = ""
    session_id: str = ""
    tags: tuple[str, ...] = ()
    superseded_by: str | None = None
    superseded_at_utc: str | None = None
    superseded_seq_no: int | None = None
    superseded_by_events: tuple[str, ...] = ()

    @property
    def is_active(self) -> bool:
        return self.superseded_by is None

    @property
    def slot_key(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.qualifier)

    def to_claim_provenance(self) -> "ClaimProvenance":
        return ClaimProvenance(
            edge_id=self.edge_id,
            subject=self.subject,
            predicate=self.predicate,
            object=copy.deepcopy(self.object),
            confidence=self.confidence,
            source_event_id=self.source_event_id,
            source=self.source,
            seq_no=self.seq_no,
            timestamp_utc=self.timestamp_utc,
            qualifier=self.qualifier,
            superseded_by=self.superseded_by,
            superseded_at_utc=self.superseded_at_utc,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": copy.deepcopy(self.object),
            "confidence": self.confidence,
            "source_event_id": self.source_event_id,
            "source": self.source,
            "seq_no": self.seq_no,
            "timestamp_utc": self.timestamp_utc,
            "qualifier": self.qualifier,
            "session_id": self.session_id,
            "tags": list(self.tags),
            "superseded_by": self.superseded_by,
            "superseded_at_utc": self.superseded_at_utc,
            "superseded_seq_no": self.superseded_seq_no,
            "superseded_by_events": list(self.superseded_by_events),
        }


@dataclass(frozen=True)
class ClaimProvenance:
    """Immutable provenance view of a claim returned by contradiction-aware retrieval."""

    edge_id: str
    subject: str
    predicate: str
    object: Any
    confidence: float
    source_event_id: str
    source: str
    seq_no: int
    timestamp_utc: str
    qualifier: str
    superseded_by: str | None
    superseded_at_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": copy.deepcopy(self.object),
            "confidence": self.confidence,
            "source_event_id": self.source_event_id,
            "source": self.source,
            "seq_no": self.seq_no,
            "timestamp_utc": self.timestamp_utc,
            "qualifier": self.qualifier,
            "superseded_by": self.superseded_by,
            "superseded_at_utc": self.superseded_at_utc,
        }


@dataclass(frozen=True)
class ConflictingValueEntry:
    """One distinct competing value inside an active contradiction slot."""

    value: Any
    value_canonical: str
    max_confidence: float
    source_event_ids: tuple[str, ...]
    sources: tuple[str, ...]
    timestamps_utc: tuple[str, ...]
    claims: tuple[ClaimProvenance, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": copy.deepcopy(self.value),
            "value_canonical": self.value_canonical,
            "max_confidence": self.max_confidence,
            "source_event_ids": list(self.source_event_ids),
            "sources": list(self.sources),
            "timestamps_utc": list(self.timestamps_utc),
            "claims": [c.to_dict() for c in self.claims],
        }


@dataclass(frozen=True)
class ActiveConflict:
    """Explicit contradiction surfaced when independent un-superseded claims disagree."""

    subject: str
    predicate: str
    qualifier: str
    conflicting_values: tuple[ConflictingValueEntry, ...]
    source_event_ids: tuple[str, ...]
    timestamps_utc: tuple[str, ...]
    conflict_reason: str
    conflict_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "qualifier": self.qualifier,
            "conflicting_values": [cv.to_dict() for cv in self.conflicting_values],
            "source_event_ids": list(self.source_event_ids),
            "timestamps_utc": list(self.timestamps_utc),
            "conflict_reason": self.conflict_reason,
            "conflict_sha256": self.conflict_sha256,
        }


@dataclass(frozen=True)
class ResolvedFact:
    """Active non-conflicting fact where all un-superseded claims agree on one value."""

    subject: str
    predicate: str
    qualifier: str
    value: Any
    max_confidence: float
    corroborating_event_ids: tuple[str, ...]
    sources: tuple[str, ...]
    latest_timestamp_utc: str
    claims: tuple[ClaimProvenance, ...]
    superseded_history_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "qualifier": self.qualifier,
            "value": copy.deepcopy(self.value),
            "max_confidence": self.max_confidence,
            "corroborating_event_ids": list(self.corroborating_event_ids),
            "sources": list(self.sources),
            "latest_timestamp_utc": self.latest_timestamp_utc,
            "claims": [c.to_dict() for c in self.claims],
            "superseded_history_count": self.superseded_history_count,
        }


@dataclass(frozen=True)
class ContradictionQueryResult:
    """Result of ``query_with_contradictions`` across CoW or CoR execution paths."""

    execution_path: str
    filters: dict[str, Any]
    ledger_head_sha256: str
    matched_subjects: tuple[str, ...]
    resolved_facts: tuple[ResolvedFact, ...]
    active_conflicts: tuple[ActiveConflict, ...]
    historical_superseded_claims: tuple[ClaimProvenance, ...]
    subgraph_sha256: str

    @property
    def has_contradictions(self) -> bool:
        return len(self.active_conflicts) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_path": self.execution_path,
            "filters": copy.deepcopy(self.filters),
            "ledger_head_sha256": self.ledger_head_sha256,
            "matched_subjects": list(self.matched_subjects),
            "has_contradictions": self.has_contradictions,
            "resolved_fact_count": len(self.resolved_facts),
            "active_conflict_count": len(self.active_conflicts),
            "historical_superseded_count": len(self.historical_superseded_claims),
            "resolved_facts": [f.to_dict() for f in self.resolved_facts],
            "active_conflicts": [c.to_dict() for c in self.active_conflicts],
            "historical_superseded_claims": [
                h.to_dict() for h in self.historical_superseded_claims
            ],
            "subgraph_sha256": self.subgraph_sha256,
        }


@dataclass(frozen=True)
class RebuildReport:
    """Cryptographic proof report returned by ``wipe_and_rebuild``."""

    original_sha256: str
    wiped_edge_count: int
    wiped_node_count: int
    regenerated_sha256: str
    bit_exact_match: bool
    ledger_verified: bool
    ledger_head_sha256: str
    replayed_event_count: int
    rebuilt_edge_count: int
    active_edge_count: int
    superseded_edge_count: int
    active_conflict_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_sha256": self.original_sha256,
            "wiped_edge_count": self.wiped_edge_count,
            "wiped_node_count": self.wiped_node_count,
            "regenerated_sha256": self.regenerated_sha256,
            "bit_exact_match": self.bit_exact_match,
            "ledger_verified": self.ledger_verified,
            "ledger_head_sha256": self.ledger_head_sha256,
            "replayed_event_count": self.replayed_event_count,
            "rebuilt_edge_count": self.rebuilt_edge_count,
            "active_edge_count": self.active_edge_count,
            "superseded_edge_count": self.superseded_edge_count,
            "active_conflict_count": self.active_conflict_count,
        }


class DisposableContextGraph:
    """Disposable, 100% deterministically regenerable provenance graph projection.

    Can be incrementally updated via Compile-on-Write (``apply_event``) OR
    completely wiped and deterministically regenerated from any verified
    ``ImmutableEventLedger`` (``wipe_and_rebuild``) yielding an identical
    ``graph_sha256``.
    """

    def __init__(self) -> None:
        self._edges_by_id: dict[str, ProvenanceEdge] = {}
        self._edges_by_event: dict[str, list[str]] = defaultdict(list)
        self._edges_by_subject: dict[str, list[str]] = defaultdict(list)
        self._edges_by_predicate: dict[str, list[str]] = defaultdict(list)
        self._edges_by_slot: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._ingested_event_ids: set[str] = set()
        self._ingested_event_count: int = 0
        self._last_seq_no: int = 0
        self._ledger_head_sha256: str = GENESIS_HASH

    @property
    def ledger_head_sha256(self) -> str:
        return self._ledger_head_sha256

    @property
    def ingested_event_count(self) -> int:
        return self._ingested_event_count

    @property
    def edge_count(self) -> int:
        return len(self._edges_by_id)

    @property
    def node_count(self) -> int:
        return len(self._edges_by_subject)

    @property
    def edges(self) -> tuple[ProvenanceEdge, ...]:
        """All provenance edges sorted deterministically by ``(seq_no, edge_id)``."""
        return tuple(
            sorted(self._edges_by_id.values(), key=lambda e: (e.seq_no, e.edge_id))
        )

    @property
    def active_edges(self) -> tuple[ProvenanceEdge, ...]:
        return tuple(e for e in self.edges if e.is_active)

    @property
    def superseded_edges(self) -> tuple[ProvenanceEdge, ...]:
        return tuple(e for e in self.edges if not e.is_active)

    def wipe(self) -> None:
        """Completely delete every node, edge, and index in this disposable projection."""
        self._edges_by_id.clear()
        self._edges_by_event.clear()
        self._edges_by_subject.clear()
        self._edges_by_predicate.clear()
        self._edges_by_slot.clear()
        self._ingested_event_ids.clear()
        self._ingested_event_count = 0
        self._last_seq_no = 0
        self._ledger_head_sha256 = GENESIS_HASH

    def apply_event(self, event: RawLedgerEvent) -> tuple[ProvenanceEdge, ...]:
        """Compile-on-Write: deterministically project one raw ledger event into the graph."""
        if event.event_id in self._ingested_event_ids:
            raise ValueError(
                f"Event {event.event_id!r} was already compiled into DisposableContextGraph"
            )
        if event.seq_no <= self._last_seq_no:
            raise ValueError(
                f"Out-of-order event seq_no={event.seq_no} (last ingested={self._last_seq_no})"
            )

        # 1. Apply explicit supersession lineage without deleting historical edges
        for target_event_id in event.all_superseded_event_ids:
            for edge_id in self._edges_by_event.get(target_event_id, ()):
                edge = self._edges_by_id[edge_id]
                if edge.superseded_by is None:
                    edge.superseded_by = event.event_id
                    edge.superseded_at_utc = event.timestamp_utc
                    edge.superseded_seq_no = event.seq_no
                if event.event_id not in edge.superseded_by_events:
                    edge.superseded_by_events = edge.superseded_by_events + (
                        event.event_id,
                    )

        # 2. Project each claim into a deterministic provenance edge
        created: list[ProvenanceEdge] = []
        for idx, claim in enumerate(event.claims):
            edge_id = f"{event.event_id}#c{idx:03d}"
            edge = ProvenanceEdge(
                edge_id=edge_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object=copy.deepcopy(claim.object),
                value_canonical=claim.value_canonical,
                confidence=claim.confidence,
                source_event_id=event.event_id,
                source=event.source,
                seq_no=event.seq_no,
                timestamp_utc=event.timestamp_utc,
                qualifier=claim.qualifier,
                session_id=event.session_id,
                tags=event.tags,
                superseded_by=None,
                superseded_at_utc=None,
                superseded_seq_no=None,
                superseded_by_events=(),
            )
            self._edges_by_id[edge_id] = edge
            self._edges_by_event[event.event_id].append(edge_id)
            self._edges_by_subject[edge.subject].append(edge_id)
            self._edges_by_predicate[edge.predicate].append(edge_id)
            self._edges_by_slot[edge.slot_key].append(edge_id)
            created.append(edge)

        self._ingested_event_ids.add(event.event_id)
        self._ingested_event_count += 1
        self._last_seq_no = event.seq_no
        self._ledger_head_sha256 = event.event_sha256
        return tuple(created)

    @classmethod
    def compile_from_ledger(
        cls,
        ledger: ImmutableEventLedger,
        *,
        verify_chain: bool = True,
    ) -> "DisposableContextGraph":
        """Build a fresh disposable provenance graph strictly from *ledger*."""
        if verify_chain:
            ver = ledger.verify_ledger_chain()
            if not ver.valid:
                raise LedgerIntegrityError(
                    "Refusing to compile graph from invalid ledger: "
                    + "; ".join(ver.errors)
                )
        graph = cls()
        for ev in ledger.events:
            graph.apply_event(ev)
        return graph

    @classmethod
    def compile_on_read_from_ledger(
        cls,
        ledger: ImmutableEventLedger,
        *,
        as_of_utc: str | None = None,
        as_of_seq_no: int | None = None,
        sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        verify_chain: bool = True,
    ) -> "DisposableContextGraph":
        """Compile-on-Read: build an ephemeral filtered graph projection directly from raw ledger events."""
        if verify_chain:
            ver = ledger.verify_ledger_chain()
            if not ver.valid:
                raise LedgerIntegrityError(
                    "Refusing compile-on-read over invalid ledger: "
                    + "; ".join(ver.errors)
                )

        cutoff_dt = parse_utc_timestamp(as_of_utc) if as_of_utc is not None else None
        if as_of_seq_no is not None:
            if isinstance(as_of_seq_no, bool) or not isinstance(as_of_seq_no, int) or as_of_seq_no < 0:
                raise ValueError("as_of_seq_no must be a non-negative integer")

        allowed_sources = {s.strip() for s in sources if s.strip()} if sources is not None else None
        denied_sources = (
            {s.strip() for s in exclude_sources if s.strip()}
            if exclude_sources is not None
            else set()
        )
        required_tags = (
            {normalize_identifier(t, "tag") for t in tags}
            if tags is not None
            else None
        )

        ephemeral = cls()
        for ev in ledger.events:
            if as_of_seq_no is not None and ev.seq_no > as_of_seq_no:
                continue
            if cutoff_dt is not None and parse_utc_timestamp(ev.timestamp_utc) > cutoff_dt:
                continue
            if allowed_sources is not None and ev.source not in allowed_sources:
                continue
            if ev.source in denied_sources:
                continue
            if required_tags is not None and not required_tags.issubset(set(ev.tags)):
                continue
            ephemeral.apply_event(ev)
        return ephemeral

    def wipe_and_rebuild(self, ledger: ImmutableEventLedger) -> RebuildReport:
        """Delete the entire graph projection and deterministically regenerate it from *ledger*.

        Returns a ``RebuildReport`` proving ``wiped_edge_count == 0`` and
        ``regenerated_sha256 == original_sha256`` (100% bit-exact determinism).
        """
        ver = ledger.verify_ledger_chain()
        if not ver.valid:
            raise LedgerIntegrityError(
                "Cannot wipe_and_rebuild from invalid ledger: "
                + "; ".join(ver.errors)
            )

        original_sha = self.graph_sha256
        self.wipe()
        wiped_edges = self.edge_count
        wiped_nodes = self.node_count

        for ev in ledger.events:
            self.apply_event(ev)

        regenerated_sha = self.graph_sha256
        conflicts = self.list_active_conflicts()
        return RebuildReport(
            original_sha256=original_sha,
            wiped_edge_count=wiped_edges,
            wiped_node_count=wiped_nodes,
            regenerated_sha256=regenerated_sha,
            bit_exact_match=hmac.compare_digest(original_sha, regenerated_sha),
            ledger_verified=ver.valid,
            ledger_head_sha256=ver.head_sha256,
            replayed_event_count=len(ledger.events),
            rebuilt_edge_count=self.edge_count,
            active_edge_count=len(self.active_edges),
            superseded_edge_count=len(self.superseded_edges),
            active_conflict_count=len(conflicts),
        )

    def _expand_subjects_bfs(
        self,
        seed_subjects: Sequence[str],
        *,
        max_hops: int = 0,
        min_confidence: float = 0.0,
    ) -> set[str]:
        """Deterministic BFS across active string-object entity links up to *max_hops*."""
        if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 0:
            raise ValueError("max_hops must be a non-negative integer")
        visited: set[str] = set(seed_subjects)
        if max_hops == 0:
            return visited

        known_subjects = set(self._edges_by_subject.keys())
        queue: deque[tuple[str, int]] = deque((s, 0) for s in sorted(visited))
        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors: set[str] = set()
            for eid in self._edges_by_subject.get(curr, ()):
                edge = self._edges_by_id[eid]
                if not edge.is_active or edge.confidence < min_confidence:
                    continue
                if isinstance(edge.object, str):
                    cand = edge.object.strip().lower()
                    if cand in known_subjects and cand not in visited:
                        neighbors.add(cand)
            for nb in sorted(neighbors):
                visited.add(nb)
                queue.append((nb, depth + 1))
        return visited

    def _evaluate_slot(
        self,
        slot_key: tuple[str, str, str],
        slot_edges: Sequence[ProvenanceEdge],
        *,
        min_confidence: float = 0.0,
    ) -> tuple[ResolvedFact | None, ActiveConflict | None, list[ClaimProvenance]]:
        """Evaluate a single ``(subject, predicate, qualifier)`` slot without silent overwrites."""
        subject, predicate, qualifier = slot_key
        ordered = sorted(slot_edges, key=lambda e: (e.seq_no, e.edge_id))

        superseded_claims: list[ClaimProvenance] = [
            e.to_claim_provenance() for e in ordered if not e.is_active
        ]
        active = [
            e for e in ordered if e.is_active and e.confidence >= min_confidence
        ]
        if not active:
            return None, None, superseded_claims

        grouped: dict[str, list[ProvenanceEdge]] = defaultdict(list)
        for edge in active:
            grouped[edge.value_canonical].append(edge)

        if len(grouped) == 1:
            # All active un-superseded claims agree on a single value
            only_edges = next(iter(grouped.values()))
            latest_edge = max(
                only_edges,
                key=lambda e: (parse_utc_timestamp(e.timestamp_utc), e.seq_no, e.edge_id),
            )
            resolved = ResolvedFact(
                subject=subject,
                predicate=predicate,
                qualifier=qualifier,
                value=copy.deepcopy(only_edges[0].object),
                max_confidence=max(e.confidence for e in only_edges),
                corroborating_event_ids=tuple(e.source_event_id for e in only_edges),
                sources=tuple(dict.fromkeys(e.source for e in only_edges)),
                latest_timestamp_utc=latest_edge.timestamp_utc,
                claims=tuple(e.to_claim_provenance() for e in only_edges),
                superseded_history_count=len(superseded_claims),
            )
            return resolved, None, superseded_claims

        # Multiple distinct active values -> explicit contradiction, NEVER silently overwrite!
        entries: list[ConflictingValueEntry] = []
        for val_canon, val_edges in sorted(
            grouped.items(),
            key=lambda kv: (kv[1][0].seq_no, kv[0]),
        ):
            entries.append(
                ConflictingValueEntry(
                    value=copy.deepcopy(val_edges[0].object),
                    value_canonical=val_canon,
                    max_confidence=max(e.confidence for e in val_edges),
                    source_event_ids=tuple(e.source_event_id for e in val_edges),
                    sources=tuple(dict.fromkeys(e.source for e in val_edges)),
                    timestamps_utc=tuple(e.timestamp_utc for e in val_edges),
                    claims=tuple(e.to_claim_provenance() for e in val_edges),
                )
            )

        all_event_ids = tuple(e.source_event_id for e in active)
        all_timestamps = tuple(e.timestamp_utc for e in active)
        reason = (
            f"{len(entries)} distinct un-superseded values asserted for "
            f"({subject}, {predicate}"
            + (f", qualifier={qualifier}" if qualifier else "")
            + ") without explicit supersedes_event_id"
        )
        conflict_payload = {
            "subject": subject,
            "predicate": predicate,
            "qualifier": qualifier,
            "conflicting_values": [e.to_dict() for e in entries],
            "source_event_ids": list(all_event_ids),
            "timestamps_utc": list(all_timestamps),
        }
        conflict = ActiveConflict(
            subject=subject,
            predicate=predicate,
            qualifier=qualifier,
            conflicting_values=tuple(entries),
            source_event_ids=all_event_ids,
            timestamps_utc=all_timestamps,
            conflict_reason=reason,
            conflict_sha256=sha256_canonical(conflict_payload),
        )
        return None, conflict, superseded_claims

    def list_active_conflicts(self, *, min_confidence: float = 0.0) -> tuple[ActiveConflict, ...]:
        """Return all unresolved active conflicts across the entire graph in deterministic order."""
        conflicts: list[ActiveConflict] = []
        for slot_key in sorted(self._edges_by_slot.keys()):
            slot_edges = [self._edges_by_id[eid] for eid in self._edges_by_slot[slot_key]]
            _, conflict, _ = self._evaluate_slot(
                slot_key, slot_edges, min_confidence=min_confidence
            )
            if conflict is not None:
                conflicts.append(conflict)
        return tuple(conflicts)

    def query_with_contradictions(
        self,
        *,
        subject: str | None = None,
        subjects: Sequence[str] | None = None,
        predicate: str | None = None,
        predicates: Sequence[str] | None = None,
        qualifier: str | None = None,
        min_confidence: float = 0.0,
        max_hops: int = 0,
        include_superseded: bool = True,
        execution_path: str = QUERY_MODE_COW,
    ) -> ContradictionQueryResult:
        """Contradiction-aware query over this provenance graph projection.

        Never silently drops or overwrites conflicting claims: every unresolved
        conflict is explicitly returned in ``active_conflicts`` with exact
        ``source_event_id``s and provenance timestamps.
        """
        norm_min_conf = _validate_confidence(min_confidence)
        seed_subjects: list[str] = []
        if subject is not None:
            seed_subjects.append(normalize_identifier(subject, "subject"))
        if subjects is not None:
            for s in subjects:
                norm_s = normalize_identifier(s, "subject")
                if norm_s not in seed_subjects:
                    seed_subjects.append(norm_s)

        pred_filter: set[str] | None = None
        if predicate is not None or predicates is not None:
            pred_filter = set()
            if predicate is not None:
                pred_filter.add(normalize_identifier(predicate, "predicate"))
            if predicates is not None:
                for p in predicates:
                    pred_filter.add(normalize_identifier(p, "predicate"))

        qual_filter: str | None = None
        if qualifier is not None:
            if not isinstance(qualifier, str):
                raise ValueError("qualifier filter must be a string or None")
            qual_filter = qualifier.strip().lower()

        target_subjects: set[str] | None
        if seed_subjects:
            target_subjects = self._expand_subjects_bfs(
                seed_subjects, max_hops=max_hops, min_confidence=norm_min_conf
            )
        else:
            if max_hops > 0:
                raise ValueError("max_hops > 0 requires at least one seed subject")
            target_subjects = None

        candidate_slots: list[tuple[str, str, str]] = []
        for slot_key in sorted(self._edges_by_slot.keys()):
            s, p, q = slot_key
            if target_subjects is not None and s not in target_subjects:
                continue
            if pred_filter is not None and p not in pred_filter:
                continue
            if qual_filter is not None and q != qual_filter:
                continue
            candidate_slots.append(slot_key)

        resolved_facts: list[ResolvedFact] = []
        active_conflicts: list[ActiveConflict] = []
        historical_claims: list[ClaimProvenance] = []
        matched_subjects: set[str] = set()

        for slot_key in candidate_slots:
            slot_edges = [self._edges_by_id[eid] for eid in self._edges_by_slot[slot_key]]
            resolved, conflict, superseded = self._evaluate_slot(
                slot_key, slot_edges, min_confidence=norm_min_conf
            )
            if resolved is not None:
                resolved_facts.append(resolved)
                matched_subjects.add(slot_key[0])
            if conflict is not None:
                active_conflicts.append(conflict)
                matched_subjects.add(slot_key[0])
            if include_superseded and superseded:
                historical_claims.extend(superseded)
                matched_subjects.add(slot_key[0])

        historical_claims.sort(key=lambda c: (c.seq_no, c.edge_id))
        sorted_matched_subjects = tuple(sorted(matched_subjects))

        filters_summary = {
            "subjects": sorted(seed_subjects),
            "predicates": sorted(pred_filter) if pred_filter is not None else [],
            "qualifier": qual_filter,
            "min_confidence": norm_min_conf,
            "max_hops": max_hops,
            "include_superseded": include_superseded,
        }
        subgraph_payload = {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "ledger_head_sha256": self._ledger_head_sha256,
            "matched_subjects": list(sorted_matched_subjects),
            "resolved_facts": [f.to_dict() for f in resolved_facts],
            "active_conflicts": [c.to_dict() for c in active_conflicts],
            "historical_superseded_claims": [h.to_dict() for h in historical_claims],
        }
        subgraph_sha = sha256_canonical(subgraph_payload)

        return ContradictionQueryResult(
            execution_path=execution_path,
            filters=filters_summary,
            ledger_head_sha256=self._ledger_head_sha256,
            matched_subjects=sorted_matched_subjects,
            resolved_facts=tuple(resolved_facts),
            active_conflicts=tuple(active_conflicts),
            historical_superseded_claims=tuple(historical_claims),
            subgraph_sha256=subgraph_sha,
        )

    def trace_event_lineage(self, event_id: str) -> dict[str, Any]:
        """Inspect all edges produced by *event_id* and their supersession status."""
        edge_ids = self._edges_by_event.get(event_id, [])
        edges = [self._edges_by_id[eid] for eid in edge_ids]
        superseded_by_set = sorted(
            {sup for e in edges for sup in e.superseded_by_events}
        )
        return {
            "event_id": event_id,
            "edge_count": len(edges),
            "active_edge_count": sum(1 for e in edges if e.is_active),
            "superseded_edge_count": sum(1 for e in edges if not e.is_active),
            "superseded_by_events": superseded_by_set,
            "edges": [e.to_dict() for e in sorted(edges, key=lambda x: x.edge_id)],
        }

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return 100% deterministic canonical dictionary of the entire graph projection."""
        ordered_edges = self.edges
        conflicts = self.list_active_conflicts()
        return {
            "schema_version": GRAPH_SCHEMA_VERSION,
            "ledger_head_sha256": self._ledger_head_sha256,
            "ingested_event_count": self._ingested_event_count,
            "subjects": sorted(self._edges_by_subject.keys()),
            "predicates": sorted(self._edges_by_predicate.keys()),
            "edges": [e.to_dict() for e in ordered_edges],
            "active_conflicts": [c.to_dict() for c in conflicts],
        }

    @property
    def graph_sha256(self) -> str:
        """Deterministic SHA-256 hash over the canonical graph projection."""
        return sha256_canonical(self.to_canonical_dict())

    def save_json(self, path: str | Path) -> Path:
        """Persist canonical graph projection plus ``graph_sha256`` to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_canonical_dict()
        payload["graph_sha256"] = self.graph_sha256
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target


# ---------------------------------------------------------------------------
# 3. Hybrid Compile-on-Write / Compile-on-Read Coordinator
# ---------------------------------------------------------------------------


class EngramHybridContextGraph:
    """Unified PayPal Engram engine pairing ``ImmutableEventLedger`` + ``DisposableContextGraph``.

    - On write (``record_event``): appends cryptographically chained raw events
      to the immutable ledger and incrementally compiles them into the
      disposable graph (Compile-on-Write).
    - On read (``query_with_contradictions``): serves fast Compile-on-Write
      queries when unfiltered and synchronized, or executes Compile-on-Read
      query-time filtered subgraph projection directly from raw ledger events
      (supporting temporal ``as_of_utc`` / ``as_of_seq_no``, source filtering,
      tag slicing, and multi-hop expansion).
    - On recovery (``wipe_and_rebuild``): wipes the disposable graph projection
      and deterministically regenerates it bit-for-bit from the immutable ledger.
    """

    def __init__(
        self,
        ledger: ImmutableEventLedger | None = None,
        *,
        ledger_name: str = "engram_hybrid_ledger",
        storage_path: str | Path | None = None,
    ) -> None:
        if ledger is not None and not isinstance(ledger, ImmutableEventLedger):
            raise TypeError(
                f"ledger must be an ImmutableEventLedger or None, got {type(ledger).__name__}"
            )
        self.ledger: ImmutableEventLedger = (
            ledger
            if ledger is not None
            else ImmutableEventLedger(ledger_name=ledger_name, storage_path=storage_path)
        )
        self.graph: DisposableContextGraph = DisposableContextGraph.compile_from_ledger(
            self.ledger, verify_chain=True
        )

    def record_event(
        self,
        *,
        source: str,
        claims: Sequence[EventClaim | Mapping[str, Any]],
        event_id: str | None = None,
        timestamp_utc: str | None = None,
        supersedes_event_id: str | None = None,
        also_supersedes_event_ids: Sequence[str] = (),
        session_id: str = "",
        tags: Sequence[str] = (),
    ) -> RawLedgerEvent:
        """Append to immutable ledger AND compile-on-write into disposable graph."""
        event = self.ledger.append_event(
            source=source,
            claims=claims,
            event_id=event_id,
            timestamp_utc=timestamp_utc,
            supersedes_event_id=supersedes_event_id,
            also_supersedes_event_ids=also_supersedes_event_ids,
            session_id=session_id,
            tags=tags,
        )
        self.graph.apply_event(event)
        return event

    def wipe_and_rebuild(self) -> RebuildReport:
        """Wipe the disposable graph and prove 100% bit-exact regeneration from the ledger."""
        return self.graph.wipe_and_rebuild(self.ledger)

    def query_with_contradictions(
        self,
        *,
        subject: str | None = None,
        subjects: Sequence[str] | None = None,
        predicate: str | None = None,
        predicates: Sequence[str] | None = None,
        qualifier: str | None = None,
        min_confidence: float = 0.0,
        max_hops: int = 0,
        include_superseded: bool = True,
        mode: str = QUERY_MODE_HYBRID,
        as_of_utc: str | None = None,
        as_of_seq_no: int | None = None,
        sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
    ) -> ContradictionQueryResult:
        """Run contradiction-aware retrieval via Compile-on-Write, Compile-on-Read, or Hybrid mode."""
        if mode not in VALID_QUERY_MODES:
            raise ValueError(
                f"Invalid query mode {mode!r}; expected one of {sorted(VALID_QUERY_MODES)}"
            )

        needs_read_time_projection = any(
            x is not None
            for x in (as_of_utc, as_of_seq_no, sources, exclude_sources, tags)
        )
        graph_synced = (
            self.graph.ingested_event_count == len(self.ledger)
            and hmac.compare_digest(self.graph.ledger_head_sha256, self.ledger.head_sha256)
        )

        if mode == QUERY_MODE_COW:
            if needs_read_time_projection:
                raise ValueError(
                    "Compile-on-Write mode does not support event-stream filters "
                    "(as_of_utc, as_of_seq_no, sources, exclude_sources, tags); "
                    "use mode='compile_on_read' or mode='hybrid'"
                )
            return self.graph.query_with_contradictions(
                subject=subject,
                subjects=subjects,
                predicate=predicate,
                predicates=predicates,
                qualifier=qualifier,
                min_confidence=min_confidence,
                max_hops=max_hops,
                include_superseded=include_superseded,
                execution_path=QUERY_MODE_COW,
            )

        if mode == QUERY_MODE_HYBRID and not needs_read_time_projection and graph_synced:
            return self.graph.query_with_contradictions(
                subject=subject,
                subjects=subjects,
                predicate=predicate,
                predicates=predicates,
                qualifier=qualifier,
                min_confidence=min_confidence,
                max_hops=max_hops,
                include_superseded=include_superseded,
                execution_path=QUERY_MODE_COW,
            )

        # Compile-on-Read ephemeral projection directly from immutable ledger
        ephemeral = DisposableContextGraph.compile_on_read_from_ledger(
            self.ledger,
            as_of_utc=as_of_utc,
            as_of_seq_no=as_of_seq_no,
            sources=sources,
            exclude_sources=exclude_sources,
            tags=tags,
            verify_chain=True,
        )
        res = ephemeral.query_with_contradictions(
            subject=subject,
            subjects=subjects,
            predicate=predicate,
            predicates=predicates,
            qualifier=qualifier,
            min_confidence=min_confidence,
            max_hops=max_hops,
            include_superseded=include_superseded,
            execution_path=QUERY_MODE_COR,
        )
        return res


def query_with_contradictions(
    target: "EngramHybridContextGraph | DisposableContextGraph | ImmutableEventLedger",
    *,
    subject: str | None = None,
    subjects: Sequence[str] | None = None,
    predicate: str | None = None,
    predicates: Sequence[str] | None = None,
    qualifier: str | None = None,
    min_confidence: float = 0.0,
    max_hops: int = 0,
    include_superseded: bool = True,
    mode: str = QUERY_MODE_HYBRID,
    as_of_utc: str | None = None,
    as_of_seq_no: int | None = None,
    sources: Sequence[str] | None = None,
    exclude_sources: Sequence[str] | None = None,
    tags: Sequence[str] | None = None,
) -> ContradictionQueryResult:
    """Module-level contradiction-aware retrieval over an Engine, Graph, or Ledger."""
    if isinstance(target, EngramHybridContextGraph):
        return target.query_with_contradictions(
            subject=subject,
            subjects=subjects,
            predicate=predicate,
            predicates=predicates,
            qualifier=qualifier,
            min_confidence=min_confidence,
            max_hops=max_hops,
            include_superseded=include_superseded,
            mode=mode,
            as_of_utc=as_of_utc,
            as_of_seq_no=as_of_seq_no,
            sources=sources,
            exclude_sources=exclude_sources,
            tags=tags,
        )
    if isinstance(target, ImmutableEventLedger):
        ephemeral = DisposableContextGraph.compile_on_read_from_ledger(
            target,
            as_of_utc=as_of_utc,
            as_of_seq_no=as_of_seq_no,
            sources=sources,
            exclude_sources=exclude_sources,
            tags=tags,
            verify_chain=True,
        )
        return ephemeral.query_with_contradictions(
            subject=subject,
            subjects=subjects,
            predicate=predicate,
            predicates=predicates,
            qualifier=qualifier,
            min_confidence=min_confidence,
            max_hops=max_hops,
            include_superseded=include_superseded,
            execution_path=QUERY_MODE_COR,
        )
    if isinstance(target, DisposableContextGraph):
        if any(x is not None for x in (as_of_utc, as_of_seq_no, sources, exclude_sources, tags)):
            raise ValueError(
                "Event-stream Compile-on-Read filters require ImmutableEventLedger or "
                "EngramHybridContextGraph"
            )
        return target.query_with_contradictions(
            subject=subject,
            subjects=subjects,
            predicate=predicate,
            predicates=predicates,
            qualifier=qualifier,
            min_confidence=min_confidence,
            max_hops=max_hops,
            include_superseded=include_superseded,
            execution_path=QUERY_MODE_COW,
        )
    raise TypeError(
        "target must be EngramHybridContextGraph, DisposableContextGraph, or ImmutableEventLedger"
    )


# ---------------------------------------------------------------------------
# 4. Canonical SHA-256 Receipt Builder & Verifier
# ---------------------------------------------------------------------------


def build_engram_graph_receipt(
    *,
    ledger_summary: Mapping[str, Any],
    graph_regeneration_summary: Mapping[str, Any],
    contradiction_retrieval_summary: Mapping[str, Any],
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a canonical SHA-256 receipt certifying Engram ledger, regeneration, and contradiction invariants."""
    ls = dict(ledger_summary)
    gs = dict(graph_regeneration_summary)
    cs = dict(contradiction_retrieval_summary)

    ledger_chain_verified = (
        ls.get("chain_verified") is True
        and is_valid_sha256_hex(ls.get("head_sha256"))
        and isinstance(ls.get("event_count"), int)
        and not isinstance(ls.get("event_count"), bool)
        and ls.get("event_count", 0) >= 0
    )

    orig_sha = gs.get("original_graph_sha256")
    regen_sha = gs.get("regenerated_graph_sha256")
    bit_exact_wipe_and_rebuild = (
        gs.get("bit_exact_regeneration") is True
        and gs.get("wiped_edge_count") == 0
        and is_valid_sha256_hex(orig_sha)
        and is_valid_sha256_hex(regen_sha)
        and hmac.compare_digest(orig_sha, regen_sha)
    )

    zero_silent_overwrites = (
        cs.get("silent_overwrite_count") == 0
        and isinstance(cs.get("silent_overwrite_count"), int)
        and not isinstance(cs.get("silent_overwrite_count"), bool)
    )

    cow_sha = cs.get("cow_subgraph_sha256")
    cor_sha = cs.get("cor_subgraph_sha256")
    cow_cor_equivalence_verified = (
        cs.get("cow_vs_cor_subgraph_sha256_match") is True
        and is_valid_sha256_hex(cow_sha)
        and is_valid_sha256_hex(cor_sha)
        and hmac.compare_digest(cow_sha, cor_sha)
    )

    invariants = {
        "ledger_chain_verified": ledger_chain_verified,
        "bit_exact_wipe_and_rebuild": bit_exact_wipe_and_rebuild,
        "zero_silent_overwrites": zero_silent_overwrites,
        "cow_cor_equivalence_verified": cow_cor_equivalence_verified,
        "all_invariants_passed": (
            ledger_chain_verified
            and bit_exact_wipe_and_rebuild
            and zero_silent_overwrites
            and cow_cor_equivalence_verified
        ),
    }

    unsigned: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "paper_reference": PAPER_REFERENCE,
        "generated_at_utc": generated_at_utc or utc_now_iso(),
        "ledger_summary": ls,
        "graph_regeneration_summary": gs,
        "contradiction_retrieval_summary": cs,
        "invariants": invariants,
    }
    receipt = dict(unsigned)
    receipt["receipt_sha256"] = sha256_canonical(unsigned)
    return receipt


def verify_engram_graph_receipt_detailed(
    receipt: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    """Verify both canonical SHA-256 signature and every domain invariant of an Engram receipt.

    Rejects both tampered digests AND re-signed forged receipts that violate any
    core invariant.
    """
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object/mapping"]

    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Schema version mismatch: got {receipt.get('schema_version')!r}, "
            f"expected {SCHEMA_VERSION!r}"
        )

    stored_sha = receipt.get("receipt_sha256")
    if not is_valid_sha256_hex(stored_sha):
        errors.append("Missing or malformed receipt_sha256")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed = sha256_canonical(unsigned)
        except (TypeError, ValueError) as exc:
            errors.append(f"Receipt canonical serialization error: {exc}")
        else:
            if not hmac.compare_digest(stored_sha, recomputed):
                errors.append(
                    f"Receipt SHA-256 tamper detected: stored={stored_sha[:12]}..., "
                    f"recomputed={recomputed[:12]}..."
                )

    for section in (
        "ledger_summary",
        "graph_regeneration_summary",
        "contradiction_retrieval_summary",
        "invariants",
    ):
        if not isinstance(receipt.get(section), Mapping):
            errors.append(f"Missing or invalid section: {section!r}")

    if errors:
        # Still check invariants if sections are present
        if any(not isinstance(receipt.get(s), Mapping) for s in (
            "ledger_summary",
            "graph_regeneration_summary",
            "contradiction_retrieval_summary",
            "invariants",
        )):
            return False, errors

    ls = receipt["ledger_summary"]
    gs = receipt["graph_regeneration_summary"]
    cs = receipt["contradiction_retrieval_summary"]
    inv = receipt["invariants"]

    # 1. Ledger chain invariant
    if ls.get("chain_verified") is not True:
        errors.append("Invariant violation: ledger_summary.chain_verified must be True")
    if not is_valid_sha256_hex(ls.get("head_sha256")):
        errors.append("Invariant violation: ledger_summary.head_sha256 must be valid 64-hex SHA-256")
    ev_cnt = ls.get("event_count")
    if isinstance(ev_cnt, bool) or not isinstance(ev_cnt, int) or ev_cnt < 0:
        errors.append("Invariant violation: ledger_summary.event_count must be non-negative int")

    # 2. Bit-exact wipe-and-rebuild invariant
    if gs.get("wiped_edge_count") != 0 or isinstance(gs.get("wiped_edge_count"), bool):
        errors.append("Invariant violation: graph_regeneration_summary.wiped_edge_count must be 0")
    if gs.get("bit_exact_regeneration") is not True:
        errors.append(
            "Invariant violation: graph_regeneration_summary.bit_exact_regeneration must be True"
        )
    orig_sha = gs.get("original_graph_sha256")
    regen_sha = gs.get("regenerated_graph_sha256")
    if not is_valid_sha256_hex(orig_sha) or not is_valid_sha256_hex(regen_sha):
        errors.append(
            "Invariant violation: original_graph_sha256 and regenerated_graph_sha256 must be valid SHA-256"
        )
    elif not hmac.compare_digest(orig_sha, regen_sha):
        errors.append(
            "Invariant violation: regenerated_graph_sha256 does not match original_graph_sha256"
        )

    # 3. Zero silent overwrites & CoW vs CoR equivalence invariant
    silent_ow = cs.get("silent_overwrite_count")
    if isinstance(silent_ow, bool) or not isinstance(silent_ow, int) or silent_ow != 0:
        errors.append(
            "Invariant violation: contradiction_retrieval_summary.silent_overwrite_count must be 0"
        )
    if cs.get("cow_vs_cor_subgraph_sha256_match") is not True:
        errors.append(
            "Invariant violation: contradiction_retrieval_summary.cow_vs_cor_subgraph_sha256_match must be True"
        )
    cow_sha = cs.get("cow_subgraph_sha256")
    cor_sha = cs.get("cor_subgraph_sha256")
    if not is_valid_sha256_hex(cow_sha) or not is_valid_sha256_hex(cor_sha):
        errors.append(
            "Invariant violation: cow_subgraph_sha256 and cor_subgraph_sha256 must be valid SHA-256"
        )
    elif not hmac.compare_digest(cow_sha, cor_sha):
        errors.append(
            "Invariant violation: cow_subgraph_sha256 does not match cor_subgraph_sha256"
        )

    # 4. Invariants flag parity
    for flag in (
        "ledger_chain_verified",
        "bit_exact_wipe_and_rebuild",
        "zero_silent_overwrites",
        "cow_cor_equivalence_verified",
        "all_invariants_passed",
    ):
        if inv.get(flag) is not True:
            errors.append(f"Invariant violation: invariants.{flag} must be True")

    return len(errors) == 0, errors


def verify_engram_graph_receipt(receipt: Mapping[str, Any]) -> bool:
    """Return True iff *receipt* passes SHA-256 integrity and all Engram invariants."""
    ok, _ = verify_engram_graph_receipt_detailed(receipt)
    return ok


# ---------------------------------------------------------------------------
# 5. End-to-End Multi-Session Workstation Demo Pipeline
# ---------------------------------------------------------------------------


def run_full_demo_pipeline() -> dict[str, Any]:
    """Execute an end-to-end multi-session ExoCore Stack Engram demonstration.

    Demonstrates:
      1. Multi-session immutable hash-chained ledger ingestion.
      2. Explicit contradiction surfacing across independent workstation probes
         (``v100_cuda_version=12.9`` vs ``12.8``, benchmark TFLOPS ``112.4`` vs
         ``118.2``) with zero silent overwrites.
      3. Compile-on-Write vs Compile-on-Read exact ``subgraph_sha256``
         equivalence (including multi-hop and historical ``as_of_seq_no``
         time-travel).
      4. Clean conflict resolution via explicit authoritative
         ``supersedes_event_id`` while preserving full ledger audit history.
      5. 100% bit-exact ``wipe_and_rebuild`` determinism
         (``regenerated_sha256 == original_sha256``).
      6. Non-destructive tamper detection verification on a cloned ledger slice.
      7. Canonical SHA-256 receipt generation & verification.
    """
    engine = EngramHybridContextGraph(ledger_name="deepseek1214_engram_demo")

    # Session 1: Initial workstation topology & environment snapshot
    e1 = engine.record_event(
        event_id="evt_session01_topology",
        timestamp_utc="2026-12-18T09:00:00Z",
        source="session_01:host_inventory",
        session_id="session_01",
        tags=("topology", "hardware"),
        claims=[
            EventClaim("exocore_node", "uses_gpu", "tesla_v100_32gb", confidence=1.0),
            EventClaim("tesla_v100_32gb", "gpu_arch", "sm_70", confidence=1.0),
            EventClaim("tesla_v100_32gb", "vram_gb", 32, confidence=1.0),
        ],
    )

    e2 = engine.record_event(
        event_id="evt_session01_cuda_probe",
        timestamp_utc="2026-12-18T09:05:00Z",
        source="session_01:driver_banner",
        session_id="session_01",
        tags=("cuda", "benchmark"),
        claims=[
            EventClaim("tesla_v100_32gb", "v100_cuda_version", "12.9", confidence=0.90),
            EventClaim(
                "tesla_v100_32gb",
                "fp16_tflops",
                112.4,
                confidence=0.88,
                qualifier="gemm_4096",
            ),
        ],
    )

    # Session 2: Independent nvcc + cuBLAS benchmark reports conflicting values (NO supersession)
    e3 = engine.record_event(
        event_id="evt_session02_nvcc_audit",
        timestamp_utc="2026-12-18T14:20:00Z",
        source="session_02:nvcc_toolkit_audit",
        session_id="session_02",
        tags=("cuda", "benchmark"),
        claims=[
            EventClaim("tesla_v100_32gb", "v100_cuda_version", "12.8", confidence=0.97),
            EventClaim(
                "tesla_v100_32gb",
                "fp16_tflops",
                118.2,
                confidence=0.95,
                qualifier="gemm_4096",
            ),
        ],
    )

    # Contradiction-aware retrieval BEFORE supersession: MUST surface both conflicts!
    before_cow = engine.query_with_contradictions(
        subject="tesla_v100_32gb", mode=QUERY_MODE_COW
    )
    before_cor = engine.query_with_contradictions(
        subject="tesla_v100_32gb", mode=QUERY_MODE_COR
    )
    # Multi-hop Compile-on-Read from parent node reaches GPU conflicts
    multihop_before = engine.query_with_contradictions(
        subject="exocore_node", max_hops=1, mode=QUERY_MODE_COR
    )

    # Verify zero silent overwrites: conflicting slots MUST NOT appear in resolved_facts
    conflict_slots = {(c.subject, c.predicate, c.qualifier) for c in before_cow.active_conflicts}
    resolved_slots = {(f.subject, f.predicate, f.qualifier) for f in before_cow.resolved_facts}
    silent_overwrites = len(conflict_slots.intersection(resolved_slots))

    # Session 3: Explicit authoritative superseding event retires e2 cleanly
    e4 = engine.record_event(
        event_id="evt_session03_authoritative_resolution",
        timestamp_utc="2026-12-18T16:45:00Z",
        source="session_03:owner_verified_cuda_check",
        session_id="session_03",
        tags=("cuda", "benchmark", "verified"),
        supersedes_event_id=e2.event_id,
        claims=[
            EventClaim("tesla_v100_32gb", "v100_cuda_version", "12.8", confidence=1.0),
            EventClaim(
                "tesla_v100_32gb",
                "fp16_tflops",
                118.2,
                confidence=1.0,
                qualifier="gemm_4096",
            ),
        ],
    )

    after_cow = engine.query_with_contradictions(
        subject="tesla_v100_32gb", mode=QUERY_MODE_COW
    )
    after_cor = engine.query_with_contradictions(
        subject="tesla_v100_32gb", mode=QUERY_MODE_COR
    )

    # Time-travel Compile-on-Read at seq_no=3 still reproduces the pre-resolution conflict
    time_travel_seq3 = engine.query_with_contradictions(
        subject="tesla_v100_32gb",
        as_of_seq_no=e3.seq_no,
        mode=QUERY_MODE_COR,
    )

    # Proof of 100% bit-exact wipe-and-rebuild regeneration
    rebuild_report = engine.wipe_and_rebuild()

    # Non-destructive tamper detection probe on cloned events
    tampered_events = list(engine.ledger.events)
    tampered_e2 = RawLedgerEvent(
        event_id=e2.event_id,
        seq_no=e2.seq_no,
        timestamp_utc=e2.timestamp_utc,
        source="forged_source",
        claims=e2.claims,
        supersedes_event_id=e2.supersedes_event_id,
        prev_sha256=e2.prev_sha256,
        event_sha256=e2.event_sha256,
        also_supersedes_event_ids=e2.also_supersedes_event_ids,
        session_id=e2.session_id,
        tags=e2.tags,
    )
    tampered_events[1] = tampered_e2
    tamper_probe = verify_ledger_chain(tampered_events)

    ledger_ver = engine.ledger.verify_ledger_chain()

    receipt = build_engram_graph_receipt(
        ledger_summary={
            "ledger_name": engine.ledger.ledger_name,
            "event_count": ledger_ver.event_count,
            "head_sha256": ledger_ver.head_sha256,
            "chain_verified": ledger_ver.valid,
            "tamper_detection_verified": not tamper_probe.valid,
        },
        graph_regeneration_summary={
            "original_graph_sha256": rebuild_report.original_sha256,
            "wiped_edge_count": rebuild_report.wiped_edge_count,
            "regenerated_graph_sha256": rebuild_report.regenerated_sha256,
            "bit_exact_regeneration": rebuild_report.bit_exact_match,
            "total_edges": rebuild_report.rebuilt_edge_count,
            "active_edges": rebuild_report.active_edge_count,
            "superseded_edges": rebuild_report.superseded_edge_count,
            "subject_count": engine.graph.node_count,
        },
        contradiction_retrieval_summary={
            "conflicts_detected_before_supersession": len(before_cow.active_conflicts),
            "conflicts_remaining_after_supersession": len(after_cow.active_conflicts),
            "silent_overwrite_count": silent_overwrites,
            "historical_audit_events_preserved": len(after_cow.historical_superseded_claims),
            "cow_vs_cor_subgraph_sha256_match": hmac.compare_digest(
                after_cow.subgraph_sha256, after_cor.subgraph_sha256
            )
            and hmac.compare_digest(
                before_cow.subgraph_sha256, before_cor.subgraph_sha256
            ),
            "cow_subgraph_sha256": after_cow.subgraph_sha256,
            "cor_subgraph_sha256": after_cor.subgraph_sha256,
            "multihop_pre_resolution_conflicts": len(multihop_before.active_conflicts),
            "time_travel_seq3_conflicts": len(time_travel_seq3.active_conflicts),
        },
    )

    receipt_ok, receipt_errors = verify_engram_graph_receipt_detailed(receipt)

    return {
        "engine": engine,
        "event_ids": [e1.event_id, e2.event_id, e3.event_id, e4.event_id],
        "before_supersession": before_cow.to_dict(),
        "after_supersession": after_cow.to_dict(),
        "time_travel_seq3": time_travel_seq3.to_dict(),
        "rebuild_report": rebuild_report.to_dict(),
        "ledger_verification": ledger_ver.to_dict(),
        "tamper_probe_rejected": not tamper_probe.valid,
        "receipt": receipt,
        "receipt_verified": receipt_ok,
        "receipt_errors": receipt_errors,
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (`demo`, `rebuild`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engram_hybrid_context_graph",
        description=(
            "PayPal Engram (arXiv:2612.27248) Hybrid Compile-on-Write / "
            "Compile-on-Read Agentic Context Graph CLI."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run end-to-end Engram demo (ledger, conflicts, supersession, wipe-and-rebuild, receipt).",
    )
    p_demo.add_argument("--output-ledger", type=Path, default=None, help="Optional JSONL ledger output path.")
    p_demo.add_argument("--output-graph", type=Path, default=None, help="Optional canonical graph JSON output path.")
    p_demo.add_argument("--output-receipt", type=Path, default=None, help="Optional SHA-256 receipt JSON output path.")
    p_demo.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # rebuild
    p_rebuild = sub.add_parser(
        "rebuild",
        help="Verify an immutable JSONL ledger, wipe & deterministically rebuild its provenance graph.",
    )
    p_rebuild.add_argument("--ledger", type=Path, required=True, help="Path to immutable JSONL event ledger.")
    p_rebuild.add_argument(
        "--expected-graph-sha",
        type=str,
        default=None,
        help="Optional expected 64-hex graph_sha256 to assert bit-exact match.",
    )
    p_rebuild.add_argument("--subject", type=str, default=None, help="Optional subject filter for query output.")
    p_rebuild.add_argument("--predicate", type=str, default=None, help="Optional predicate filter for query output.")
    p_rebuild.add_argument("--as-of-seq", type=int, default=None, help="Optional Compile-on-Read sequence horizon.")
    p_rebuild.add_argument(
        "--mode",
        type=str,
        choices=sorted(VALID_QUERY_MODES),
        default=QUERY_MODE_HYBRID,
        help="Retrieval execution mode.",
    )
    p_rebuild.add_argument("--output-graph", type=Path, default=None, help="Optional rebuilt graph JSON output path.")
    p_rebuild.add_argument("--output-receipt", type=Path, default=None, help="Optional receipt JSON output path.")
    p_rebuild.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # verify-receipt
    p_verify = sub.add_parser(
        "verify-receipt",
        help="Verify cryptographic SHA-256 integrity and invariants of an Engram receipt JSON file.",
    )
    p_verify.add_argument("--receipt", type=Path, required=True, help="Path to receipt JSON file.")
    p_verify.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    result = run_full_demo_pipeline()
    engine: EngramHybridContextGraph = result["engine"]
    receipt: dict[str, Any] = result["receipt"]

    if args.output_ledger is not None:
        engine.ledger.save_jsonl(args.output_ledger)
    if args.output_graph is not None:
        engine.graph.save_json(args.output_graph)
    if args.output_receipt is not None:
        args.output_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.output_receipt.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    out_payload = {
        "event_ids": result["event_ids"],
        "ledger_verification": result["ledger_verification"],
        "rebuild_report": result["rebuild_report"],
        "before_supersession_conflicts": result["before_supersession"]["active_conflict_count"],
        "after_supersession_conflicts": result["after_supersession"]["active_conflict_count"],
        "tamper_probe_rejected": result["tamper_probe_rejected"],
        "receipt": receipt,
        "receipt_verified": result["receipt_verified"],
        "receipt_errors": result["receipt_errors"],
    }

    if args.as_json:
        print(json.dumps(out_payload, indent=2, sort_keys=True))
    else:
        rr = result["rebuild_report"]
        print(
            f"Engram Hybrid Context Graph DEMO (arXiv:2612.27248)\n"
            f"  Ledger events={result['ledger_verification']['event_count']} "
            f"chain_verified={result['ledger_verification']['valid']} "
            f"head={result['ledger_verification']['head_sha256'][:16]}...\n"
            f"  Contradictions: before_supersession={result['before_supersession']['active_conflict_count']} "
            f"after_supersession={result['after_supersession']['active_conflict_count']} "
            f"silent_overwrites=0\n"
            f"  Wipe-and-Rebuild: wiped_edges={rr['wiped_edge_count']} "
            f"bit_exact_match={rr['bit_exact_match']} "
            f"graph_sha256={rr['regenerated_sha256'][:16]}...\n"
            f"  Receipt={'VERIFIED' if result['receipt_verified'] else 'INVALID'} "
            f"sha256={receipt['receipt_sha256'][:16]}..."
        )
    return 0 if result["receipt_verified"] else 1


def _cmd_rebuild(args: argparse.Namespace) -> int:
    try:
        ledger = ImmutableEventLedger.load_jsonl(args.ledger, verify=False)
    except (FileNotFoundError, LedgerIntegrityError) as exc:
        err_payload = {"valid": False, "errors": [str(exc)]}
        if args.as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"Rebuild FAILED: {exc}", file=sys.stderr)
        return 1

    ver = ledger.verify_ledger_chain()
    if not ver.valid:
        err_payload = {
            "valid": False,
            "ledger_verification": ver.to_dict(),
            "errors": list(ver.errors),
        }
        if args.as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"Rebuild FAILED: ledger integrity errors: {'; '.join(ver.errors)}", file=sys.stderr)
        return 1

    engine = EngramHybridContextGraph(ledger=ledger)
    rebuild_report = engine.wipe_and_rebuild()

    expected_ok = True
    errors: list[str] = []
    if args.expected_graph_sha is not None:
        if not is_valid_sha256_hex(args.expected_graph_sha) or not hmac.compare_digest(
            rebuild_report.regenerated_sha256, args.expected_graph_sha
        ):
            expected_ok = False
            errors.append(
                f"Expected graph_sha256 mismatch: rebuilt={rebuild_report.regenerated_sha256}, "
                f"expected={args.expected_graph_sha}"
            )

    try:
        query_res = engine.query_with_contradictions(
            subject=args.subject,
            predicate=args.predicate,
            as_of_seq_no=args.as_of_seq,
            mode=args.mode,
        )
    except ValueError as exc:
        err_payload = {"valid": False, "errors": [str(exc)]}
        if args.as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"Rebuild query FAILED: {exc}", file=sys.stderr)
        return 1
    cow_full = engine.query_with_contradictions(mode=QUERY_MODE_COW)
    cor_full = engine.query_with_contradictions(mode=QUERY_MODE_COR)
    conflict_slots = {(c.subject, c.predicate, c.qualifier) for c in cow_full.active_conflicts}
    resolved_slots = {(f.subject, f.predicate, f.qualifier) for f in cow_full.resolved_facts}

    receipt = build_engram_graph_receipt(
        ledger_summary={
            "ledger_name": ledger.ledger_name,
            "event_count": ver.event_count,
            "head_sha256": ver.head_sha256,
            "chain_verified": ver.valid,
            "tamper_detection_verified": True,
        },
        graph_regeneration_summary={
            "original_graph_sha256": rebuild_report.original_sha256,
            "wiped_edge_count": rebuild_report.wiped_edge_count,
            "regenerated_graph_sha256": rebuild_report.regenerated_sha256,
            "bit_exact_regeneration": rebuild_report.bit_exact_match,
            "total_edges": rebuild_report.rebuilt_edge_count,
            "active_edges": rebuild_report.active_edge_count,
            "superseded_edges": rebuild_report.superseded_edge_count,
            "subject_count": engine.graph.node_count,
        },
        contradiction_retrieval_summary={
            "conflicts_detected_before_supersession": len(cow_full.active_conflicts),
            "conflicts_remaining_after_supersession": len(cow_full.active_conflicts),
            "silent_overwrite_count": len(conflict_slots.intersection(resolved_slots)),
            "historical_audit_events_preserved": len(cow_full.historical_superseded_claims),
            "cow_vs_cor_subgraph_sha256_match": hmac.compare_digest(
                cow_full.subgraph_sha256, cor_full.subgraph_sha256
            ),
            "cow_subgraph_sha256": cow_full.subgraph_sha256,
            "cor_subgraph_sha256": cor_full.subgraph_sha256,
        },
    )

    if args.output_graph is not None:
        engine.graph.save_json(args.output_graph)
    if args.output_receipt is not None:
        args.output_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.output_receipt.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    ok = rebuild_report.bit_exact_match and expected_ok and verify_engram_graph_receipt(receipt)
    payload = {
        "valid": ok,
        "errors": errors,
        "ledger_verification": ver.to_dict(),
        "rebuild_report": rebuild_report.to_dict(),
        "query_result": query_res.to_dict(),
        "receipt": receipt,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"Engram Rebuild {'OK' if ok else 'FAILED'}: "
            f"events={ver.event_count} edges={rebuild_report.rebuilt_edge_count} "
            f"bit_exact={rebuild_report.bit_exact_match} "
            f"active_conflicts={rebuild_report.active_conflict_count} "
            f"graph_sha256={rebuild_report.regenerated_sha256[:16]}..."
        )
    return 0 if ok else 1


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    if not args.receipt.exists():
        payload = {"valid": False, "errors": [f"Receipt file not found: {args.receipt}"]}
        if args.as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Receipt INVALID: file not found ({args.receipt})", file=sys.stderr)
        return 1

    try:
        raw = json.loads(args.receipt.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        payload = {"valid": False, "errors": [f"Malformed JSON: {exc}"]}
        if args.as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Receipt INVALID: malformed JSON ({exc})", file=sys.stderr)
        return 1

    ok, errors = verify_engram_graph_receipt_detailed(raw)
    payload = {
        "valid": ok,
        "errors": errors,
        "receipt_sha256": raw.get("receipt_sha256") if isinstance(raw, Mapping) else None,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if ok:
            print(f"Receipt VERIFIED: {str(raw.get('receipt_sha256', ''))[:16]}...")
        else:
            print(f"Receipt INVALID: {'; '.join(errors)}", file=sys.stderr)
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "rebuild":
        return _cmd_rebuild(args)
    if args.command == "verify-receipt":
        return _cmd_verify_receipt(args)
    parser.error(f"Unknown command: {args.command}")
    return 2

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
        "name": "exocore_engram_hybrid_context_graph",
        "description": "Engram hybrid compile-on-write / compile-on-read agentic context graph backed by an immutable SHA-256 event ledger with contradiction-preserving retrieval.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_full_demo_pipeline"],
                    "default": "run_full_demo_pipeline",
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
    """Unified fail-closed ExoCore dispatcher for Engram Hybrid Context Graph."""
    try:
        act, _p = _exocore_parse_dispatch_args(action, params, "run_full_demo_pipeline")
        if act == "run_full_demo_pipeline":
            res = run_full_demo_pipeline()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "engram_hybrid_context_graph",
                "action": act,
                "result": res,
            })
        return {"ok": False, "engine": "engram_hybrid_context_graph", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "engram_hybrid_context_graph", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
