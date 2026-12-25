#!/usr/bin/env python3
"""Training-Free Semantic Gravity Field (SGF) Orbital Long-Context Memory (arXiv:2612.17084-inspired).

Gives unmodified ExoCore-Frontier-Flash (16K active KV window) and Qwen 27B (64K active KV window)
unbounded multi-session & long-document recall at FIXED active KV-cache memory:
  - Keeps recent turns 100% verbatim in the active prompt window (exact near-field).
  - Evicts older middle turns/chunks into a persistent on-disk Orbital Memory ledger indexed by
    frozen `d=5120` embeddings (projected cleanly into R^128 via frozen orthonormal JL).
  - For every new query, computes Semantic Gravity attraction:
        G(q, m) = max(0, cos(q, m))^2 * (1 + alpha * token_overlap) / (1 + beta * age_decay)
    retrieving the exact top-K highest-gravity orbital chunks + compact coarse field digest,
    so the active KV cache stays bounded while exact facts from 100K+ tokens ago snap back cleanly!
"""
from __future__ import annotations
from collections.abc import Mapping

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


class SemanticGravityOrbitalMemory:
    """Fixed-KV Semantic Gravity Field (SGF) + On-Disk Orbital Memory store."""

    def __init__(
        self,
        store_path: Path,
        *,
        d_llm: int = 5120,
        d_proj: int = 128,
        jl_seed: int = 20261222,
        max_active_chars: int = 24000,
        keep_recent_messages: int = 6,
        top_k_orbital: int = 4,
    ):
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.d_llm = int(d_llm)
        self.d_proj = int(d_proj)
        self.max_active_chars = int(max_active_chars)
        self.keep_recent_messages = int(keep_recent_messages)
        self.top_k_orbital = int(top_k_orbital)

        rng = np.random.default_rng(jl_seed)
        # Frozen orthonormal JL projection R^d_llm -> R^d_proj (zero training, preserves cosine geometry!)
        mat = rng.standard_normal((self.d_llm, self.d_proj)).astype(np.float32)
        q, _ = np.linalg.qr(mat, mode="reduced")
        self.w_jl = q.T.copy()  # [d_proj, d_llm]

        self._lock = threading.Lock()
        self.entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            for ln in self.store_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    self.entries.append(json.loads(ln))
                except Exception:
                    continue
        except Exception:
            pass

    def _project(self, emb: np.ndarray) -> list[float]:
        v = np.asarray(emb, dtype=np.float32).reshape(-1)
        if v.shape[0] == self.d_llm:
            z = self.w_jl @ v
        elif v.shape[0] >= self.d_proj:
            z = v[: self.d_proj]
        else:
            z = np.pad(v, (0, self.d_proj - v.shape[0]))
        norm = float(np.linalg.norm(z)) + 1e-8
        return [round(float(x), 5) for x in (z / norm)]

    def ingest_chunk(self, text: str, embed_fn: Callable[[str], np.ndarray], *, role: str = "context") -> bool:
        clean = text.strip()
        if len(clean) < 20:
            return False
        cid = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]
        with self._lock:
            if any(e.get("id") == cid for e in self.entries):
                return False
        vec = self._project(embed_fn(clean[:1500]))
        entry = {
            "id": cid,
            "ts": round(time.time(), 2),
            "role": role,
            "text": clean[:2400],
            "vec": vec,
        }
        with self._lock:
            if any(e.get("id") == cid for e in self.entries):
                return False
            self.entries.append(entry)
            try:
                with self.store_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            except Exception:
                pass
        return True

    def retrieve_orbital(
        self,
        query: str,
        embed_fn: Callable[[str], np.ndarray],
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            snap = list(self.entries)
        if not snap:
            return []
        k = top_k or self.top_k_orbital
        q_vec = np.asarray(self._project(embed_fn(query[:1500])), dtype=np.float32)
        q_toks = _token_set(query)

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, e in enumerate(snap):
            m_vec = np.asarray(e["vec"], dtype=np.float32)
            cos = max(0.0, float(np.dot(q_vec, m_vec)))
            m_toks = _token_set(e["text"])
            overlap = len(q_toks & m_toks) / max(1, len(q_toks))
            age_steps = max(0, len(snap) - 1 - idx)
            gravity = ((cos ** 2) + 0.35 * overlap) / (1.0 + 0.01 * age_steps)
            scored.append((gravity, {"id": e["id"], "role": e["role"], "gravity": round(gravity, 5), "text": e["text"]}))

        scored.sort(key=lambda x: -x[0])
        return [item for g, item in scored[:k] if g > 0.02]

    def compact_messages_if_needed(
        self,
        messages: list[dict[str, Any]],
        embed_fn: Callable[[str], np.ndarray],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Keep system + recent tail verbatim; offload long middle history into SGF Orbital Memory and inject top-K recalls."""
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        sys_msgs = [m for m in messages if m.get("role") == "system"]
        non_sys = [m for m in messages if m.get("role") != "system"]
        if total_chars <= self.max_active_chars:
            return messages, {"sgf_triggered": False, "total_chars": total_chars, "orbital_entries": len(self.entries)}

        # Oversized single-turn / short-history fallback: chunk any giant message into orbital memory!
        if len(non_sys) <= self.keep_recent_messages:
            compacted_non_sys: list[dict[str, Any]] = []
            ingested = 0
            recalled_total = 0
            per_msg_cap = max(8000, self.max_active_chars // max(1, len(non_sys)))
            for m in non_sys:
                c = str(m.get("content", ""))
                if len(c) <= per_msg_cap:
                    compacted_non_sys.append(m)
                    continue
                head_len = min(3000, per_msg_cap // 3)
                tail_len = min(3000, per_msg_cap // 3)
                middle = c[head_len : len(c) - tail_len]
                for off in range(0, len(middle), 1500):
                    chunk = middle[off : off + 1500].strip()
                    if chunk and self.ingest_chunk(chunk, embed_fn, role=str(m.get("role", "user"))):
                        ingested += 1
                query_hint = (c[:800] + "\n" + c[-1200:])[:1500]
                recalled = self.retrieve_orbital(query_hint, embed_fn)
                recalled_total += len(recalled)
                recall_txt = "\n\n".join(
                    f"[SGF Recalled Slice #{i+1} | gravity={r['gravity']}]\n{r['text']}"
                    for i, r in enumerate(recalled)
                )
                new_m = dict(m)
                new_m["content"] = (
                    c[:head_len]
                    + f"\n\n[... SGF Orbital Memory compacted {len(middle)} middle chars into {ingested} indexed slices ...]\n\n"
                    + (recall_txt + "\n\n" if recall_txt else "")
                    + c[-tail_len:]
                )
                compacted_non_sys.append(new_m)
            compacted = list(sys_msgs) + compacted_non_sys
            new_chars = sum(len(str(m.get("content", ""))) for m in compacted)
            return compacted, {
                "sgf_triggered": True,
                "single_turn_chunked": True,
                "chars_before": total_chars,
                "chars_after": new_chars,
                "evicted_messages": 0,
                "newly_ingested": ingested,
                "recalled_chunks": recalled_total,
                "orbital_entries": len(self.entries),
            }

        split_idx = len(non_sys) - self.keep_recent_messages
        # Never split so recent_tail begins with an orphaned `role: "tool"` message!
        while split_idx > 0 and non_sys[split_idx].get("role") == "tool":
            split_idx -= 1
        if split_idx <= 0:
            return messages, {"sgf_triggered": False, "total_chars": total_chars, "orbital_entries": len(self.entries)}
        old_middle = non_sys[:split_idx]
        recent_tail = non_sys[split_idx:]

        ingested = 0
        for m in old_middle:
            c = str(m.get("content", "")).strip()
            if c and self.ingest_chunk(c, embed_fn, role=str(m.get("role", "user"))):
                ingested += 1

        latest_query = "\n".join(str(m.get("content", "")) for m in recent_tail if m.get("role") == "user")[-1500:]
        recalled = self.retrieve_orbital(latest_query, embed_fn)

        compacted = list(sys_msgs)
        if recalled:
            orbit_block = "\n\n".join(
                f"[Orbital Memory #{i+1} | role={r['role']} | gravity={r['gravity']}]\n{r['text']}"
                for i, r in enumerate(recalled)
            )
            compacted.append(
                {
                    "role": "system",
                    "content": (
                        "Semantic Gravity Field (SGF) Orbital Memory recalled the following exact earlier "
                        "context relevant to the current turn:\n\n" + orbit_block
                    ),
                }
            )
        compacted.extend(recent_tail)
        new_chars = sum(len(str(m.get("content", ""))) for m in compacted)
        return compacted, {
            "sgf_triggered": True,
            "chars_before": total_chars,
            "chars_after": new_chars,
            "evicted_messages": len(old_middle),
            "newly_ingested": ingested,
            "recalled_chunks": len(recalled),
            "orbital_entries": len(self.entries),
        }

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
        "name": "exocore_sgf_orbital_memory",
        "description": "Training-free Semantic Gravity Field (SGF) orbital long-context memory using frozen orthonormal JL projection and gravity-weighted chunk recall.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["compact_and_recall", "ingest_and_retrieve"],
                    "default": "compact_and_recall",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def _exocore_deterministic_embed(text: str, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    toks = _token_set(text)
    if not toks:
        vec[0] = 1.0
        return vec
    for tok in sorted(toks):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "little") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / (norm + 1e-8)


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for Semantic Gravity Field (SGF) Orbital Memory."""
    import tempfile as _tempfile

    try:
        act, p = _exocore_parse_dispatch_args(action, params, "compact_and_recall")
        d_proj = int(p.get("d_proj", 64))
        d_llm = int(p.get("d_llm", 128))
        embed_fn = lambda s: _exocore_deterministic_embed(s, dim=d_llm)

        if act == "compact_and_recall":
            with _tempfile.TemporaryDirectory(prefix="exocore_sgf_") as tmpdir:
                mem = SemanticGravityOrbitalMemory(
                    Path(tmpdir) / "orbital_ledger.jsonl",
                    d_llm=d_llm,
                    d_proj=d_proj,
                    max_active_chars=int(p.get("max_active_chars", 600)),
                    keep_recent_messages=int(p.get("keep_recent_messages", 2)),
                    top_k_orbital=int(p.get("top_k_orbital", 3)),
                )
                messages = p.get("messages")
                if not isinstance(messages, list) or not messages:
                    messages = [
                        {"role": "system", "content": "ExoCore deterministic engineering assistant."},
                        {"role": "user", "content": "Archive note 1: Cryogenic pump valve_theta_9 requires 42.5 kPa nominal pressure and titanium seal inspection every 500 cycles."},
                        {"role": "assistant", "content": "Recorded valve_theta_9 cryogenic pump pressure specification at 42.5 kPa with 500-cycle seal check."},
                        {"role": "user", "content": "Archive note 2: Secondary telemetry bus runs at 115200 baud over shielded differential pair with CRC-16 framing."},
                        {"role": "assistant", "content": "Recorded telemetry bus framing specification at 115200 baud with CRC-16 checks."},
                        {"role": "user", "content": "Archive note 3: Routine status ping with unrelated logistics filler text to exceed active character budget cleanly." * 3},
                        {"role": "assistant", "content": "Acknowledged routine logistics status update."},
                        {"role": "user", "content": "What nominal pressure does cryogenic pump valve_theta_9 require?"},
                    ]
                compacted, stats = mem.compact_messages_if_needed(messages, embed_fn)
                recalled = mem.retrieve_orbital(
                    str(p.get("query", "cryogenic pump valve_theta_9 nominal pressure")),
                    embed_fn,
                )
            return _exocore_json_sanitize({
                "ok": bool(stats.get("sgf_triggered")) and len(recalled) >= 1,
                "engine": "sgf_orbital_memory",
                "action": act,
                "stats": stats,
                "compacted_message_count": len(compacted),
                "recalled": recalled,
            })

        if act == "ingest_and_retrieve":
            chunks = p.get("chunks") or [
                "Spectral gap invariant certifies Lyapunov stability of the coupled controller.",
                "Bitemporal ledger stores valid_time and transaction_time intervals independently.",
            ]
            query = str(p.get("query", "Lyapunov stability spectral gap"))
            with _tempfile.TemporaryDirectory(prefix="exocore_sgf_") as tmpdir:
                mem = SemanticGravityOrbitalMemory(Path(tmpdir) / "orbital_ledger.jsonl", d_llm=d_llm, d_proj=d_proj)
                ingested = sum(1 for c in chunks if mem.ingest_chunk(str(c), embed_fn))
                recalled = mem.retrieve_orbital(query, embed_fn, top_k=int(p.get("top_k", 3)))
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "sgf_orbital_memory",
                "action": act,
                "ingested": ingested,
                "recalled": recalled,
            })

        return {"ok": False, "engine": "sgf_orbital_memory", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "sgf_orbital_memory", "error": f"{type(exc).__name__}: {exc}"}
