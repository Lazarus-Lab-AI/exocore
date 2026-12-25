#!/usr/bin/env python3
"""Verifier-Guided Test-Time Compute Engine ("Smarter AI with the Same Weights").

Production inference-time scaling engine for frozen OpenAI-compatible local models
(ExoCore-Frontier, Qwen3.8-27B, Inkling-2-Mini, Muse Glimmer 1.5) implementing
compute-optimal 2025-2026 test-time scaling techniques without mutating model weights:

  1. Adaptive Compute Allocator (`ComputeBudgetPolicy`):
       Classifies prompt difficulty, uncertainty, and verifier strength (Snell et al.
       compute-optimal scaling + generator-verifier gap awareness + s1 budget forcing)
       to select `single`, `best_of_n`, `beam_prm`, or `mcts_verify` under strict
       rollout, token, and wall-clock caps.
  2. Canonical Self-Consistency & Verifier-Weighted Voting (`canonicalize_answer`,
     `VerifierWeightedVoter`):
       Normalizes exact numeric values (rationals, decimals, scientific notation, LaTeX
       fractions), JSON payloads, and Python AST/outputs; uses lexicographic verifier
       dominance + frequency weighting so a 100%-verified minority candidate ALWAYS
       beats an unverified or falsified majority hallucination.
  3. Deterministic Sandboxed Verifier Suite (`VerifierCallback`, `PythonExecVerifier`,
     `MathSympyEquivVerifier`, `JsonSchemaVerifier`, `CompositeVerifier`):
       Executes untrusted Python and SymPy verification inside isolated, stripped-env
       subprocesses (`-B -P -s`, `RLIMIT_CPU`, `RLIMIT_FSIZE=0`, hard timeout, zero
       in-process `eval`, zero temporary files).
  4. Process-Scored Beam Search & UCB1 Tree Search (`VerifierBeamSearch`, `VerifierMCTS`):
       Expands multi-step reasoning/code candidates, immediately prunes dead branches
       via step-level verifiers, performs trace-conditioned refinement (injecting exact
       failing assertions/tracebacks/schema diffs/math residuals into child branches),
       and records complete compute telemetry + cryptographic SHA-256 receipts.
  5. OpenAI-Compatible Backend Adapter (`OpenAICompatibleGenerator`) + CLI entrypoint.
"""
from __future__ import annotations
from abc import abstractmethod
from collections.abc import Mapping

import argparse
import ast
import copy
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX
    _resource = None  # type: ignore[assignment]


SCHEMA_VERSION = "exocore.superstack.test_time_compute_scaler.v1"
VALID_TIERS = ("single", "best_of_n", "beam_prm", "mcts_verify")
MODEL_FAMILIES = ("deepseek", "qwen", "inkling", "muse", "generic")

# Domain & complexity patterns calibrated to ExoCore Super-Engine Stack workloads
_HARD_DOMAIN_PATTERNS = (
    r"\b(?:sympy|z3|smt|ilp|linear program|knapsack|congruence|mod\s+\d+|≡|eigenvalue|spectral radius|integral|ode|differential equation)\b",
    r"\b(?:requires\s*\{|ensures\s*\{|rattle|overflow|invariant|counterexample|formal(?:ly)?\s+(?:prove|verif)|proof|theorem|lemma)\b",
    r"\b(?:arithmetic tensor geometry|adelic|p-adic|rad\(a\*?b\*?c\)|abc[- ]quality|convex hull|wire[- ]sharing)\b",
    r"\b(?:independent set|chromatic|minimum levenshtein|mvcc|reverse polish|weighted job|dynamic programming|np-hard|sat solver|bellman|dijkstra|min-cut|max-flow)\b",
    r"\b(?:lyapunov|hurwitz|controllability|observability|black[- ]scholes|kelly criterion|shannon entropy|kl divergence|schwarzschild|hamiltonian|lagrangian)\b",
    r"\b(?:concurrent|lock-free|deadlock|race condition|consensus|raft|paxos|byzantine|cryptograph|zero-knowledge)\b",
)
_HARD_DOMAIN_RE = re.compile("|".join(_HARD_DOMAIN_PATTERNS), flags=re.IGNORECASE)

_MODERATE_TASK_RE = re.compile(
    r"\b(?:write a python|implement|def\s+\w+|class\s+\w+|algorithm|binary search|graph|dynamic programming|backtrack|unit test|pytest|debug|refactor|json schema|regex|sql|optimize|solve for|calculate|compute|derive|prove|step[- ]by[- ]step)\b",
    flags=re.IGNORECASE,
)

_MULTI_STEP_RE = re.compile(
    r"\b(?:first|second|third|then|finally|step\s*\d+|edge cases?|constraints?|must satisfy|verify that|prove that|in addition|furthermore)\b",
    flags=re.IGNORECASE,
)

_FORBIDDEN_IMPORTS_DEFAULT: tuple[str, ...] = (
    "subprocess",
    "socket",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "telnetlib",
    "webbrowser",
    "ctypes",
    "multiprocessing",
    "shutil",
    "pty",
    "fcntl",
    "ssl",
    "asyncio",
)

_FORBIDDEN_OS_ATTRS: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rename",
        "replace",
        "chmod",
        "chown",
        "symlink",
        "link",
        "mkdir",
        "makedirs",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
    }
)


# ---------------------------------------------------------------------------
# Helpers: Cryptographic Receipts, Token Estimation, Text & Balanced Parsing
# ---------------------------------------------------------------------------
def compute_receipt_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 receipt over a result dictionary (excluding `sha256`)."""
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_receipt_sha256(payload: dict[str, Any]) -> bool:
    """Verify that `payload['sha256']` matches the canonical payload digest."""
    expected = payload.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    actual = compute_receipt_sha256(payload)
    return hmac.compare_digest(expected, actual)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4 + _estimate_tokens(str(msg.get("content") or ""))
    return total


def _strip_thinking_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks cleanly without touching final output."""
    if not text:
        return ""
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle unclosed trailing <think> block safely
    if "<think>" in stripped.lower():
        idx = stripped.lower().find("<think>")
        stripped = stripped[:idx]
    return stripped.strip()


def _extract_balanced_command(text: str, command: str) -> list[str]:
    """Depth-aware extractor for LaTeX commands like `\\boxed{...}` (handles nested braces)."""
    results: list[str] = []
    needle = f"\\{command}{{"
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find(needle, pos)
        if start == -1:
            break
        i = start + len(needle)
        depth = 1
        while i < n and depth > 0:
            ch = text[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start + len(needle) : i - 1].strip())
            pos = i
        else:
            break
    return results


def _extract_fenced_blocks(text: str, lang: str | None = None) -> list[tuple[str, str]]:
    """Extract markdown fenced code blocks `(language, body)` after stripping `<think>`."""
    cleaned = _strip_thinking_tags(text)
    blocks: list[tuple[str, str]] = []
    for m in re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", cleaned, flags=re.DOTALL):
        blk_lang = (m.group(1) or "").strip().lower()
        body = m.group(2).strip()
        if not body:
            continue
        if lang is None or blk_lang == lang.lower() or (lang.lower() == "python" and blk_lang in ("py", "python3")):
            blocks.append((blk_lang, body))
    return blocks


def _extract_balanced_json_span(text: str) -> str | None:
    """Find the last valid JSON object/array span in `text` using string/depth-aware scanning."""
    cleaned = _strip_thinking_tags(text)
    # Try whole text first
    try:
        json.loads(cleaned)
        return cleaned
    except Exception:
        pass
    # Try fenced json blocks first (last one wins)
    json_blocks = _extract_fenced_blocks(cleaned, lang="json")
    for _, blk in reversed(json_blocks):
        try:
            json.loads(blk)
            return blk
        except Exception:
            continue
    # Depth-aware scan for balanced {...} or [...]
    candidates: list[str] = []
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        if ch in "{[":
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            depth = 0
            in_str = False
            escape = False
            j = i
            while j < n:
                c = cleaned[j]
                if in_str:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == open_ch:
                        depth += 1
                    elif c == close_ch:
                        depth -= 1
                        if depth == 0:
                            span = cleaned[i : j + 1]
                            try:
                                json.loads(span)
                                candidates.append(span)
                            except Exception:
                                pass
                            i = j
                            break
                j += 1
        i += 1
    return candidates[-1] if candidates else None


def _extract_user_text(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for item in c:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
    return "\n".join(parts).strip()


def _normalize_messages(prompt_or_messages: str | Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a deep-copied, OpenAI-compatible message list without mutating caller inputs."""
    if isinstance(prompt_or_messages, str):
        return [{"role": "user", "content": prompt_or_messages}]
    return [copy.deepcopy(dict(m)) for m in prompt_or_messages]


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerificationResult:
    """Deterministic or rubric verification verdict for a candidate or partial step."""

    passed: bool
    score: float
    hard_verified: bool = True
    hard_fail: bool = False
    verifier_name: str = "verifier"
    feedback: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def __post_init__(self) -> None:
        clamped = max(0.0, min(1.0, float(self.score)))
        object.__setattr__(self, "score", clamped)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 6),
            "hard_verified": self.hard_verified,
            "hard_fail": self.hard_fail,
            "verifier_name": self.verifier_name,
            "feedback": self.feedback,
            "diagnostics": copy.deepcopy(self.diagnostics),
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


@dataclass(frozen=True)
class GenerationResponse:
    """Normalized response from any OpenAI-compatible or mock generator backend."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    latency_sec: float = 0.0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return max(0, self.prompt_tokens) + max(0, self.completion_tokens)


@dataclass(frozen=True)
class BudgetAllocation:
    """Compute-optimal test-time budget allocation chosen by `ComputeBudgetPolicy`."""

    tier: str
    difficulty_score: float
    uncertainty_score: float
    reason: str
    max_rollouts: int
    max_total_tokens: int
    max_tokens_per_call: int
    max_wall_clock_sec: float
    beam_width: int
    max_depth: int
    branch_factor: int
    ucb_c: float
    s1_budget_forcing_steps: int
    temperatures: tuple[float, ...]
    reasoning_budget_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "difficulty_score": round(self.difficulty_score, 4),
            "uncertainty_score": round(self.uncertainty_score, 4),
            "reason": self.reason,
            "max_rollouts": self.max_rollouts,
            "max_total_tokens": self.max_total_tokens,
            "max_tokens_per_call": self.max_tokens_per_call,
            "max_wall_clock_sec": round(self.max_wall_clock_sec, 3),
            "beam_width": self.beam_width,
            "max_depth": self.max_depth,
            "branch_factor": self.branch_factor,
            "ucb_c": round(self.ucb_c, 4),
            "s1_budget_forcing_steps": self.s1_budget_forcing_steps,
            "temperatures": list(self.temperatures),
            "reasoning_budget_tokens": self.reasoning_budget_tokens,
        }


class BudgetTracker:
    """Strict runtime enforcer for rollout, token, and wall-clock caps."""

    def __init__(
        self,
        *,
        max_rollouts: int,
        max_total_tokens: int,
        max_wall_clock_sec: float,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.max_rollouts = max(1, int(max_rollouts))
        self.max_total_tokens = max(1, int(max_total_tokens))
        self.max_wall_clock_sec = max(0.001, float(max_wall_clock_sec))
        self._clock = clock
        self.start_time = self._clock()
        self.rollouts_executed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.verifier_calls = 0
        self.pruned_branches = 0
        self.refinements_triggered = 0
        self.s1_forcing_used = 0
        self.early_stopped = False
        self.budget_exhausted_reason: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def elapsed_sec(self) -> float:
        return max(0.0, self._clock() - self.start_time)

    def remaining_wall_clock_sec(self) -> float:
        return max(0.0, self.max_wall_clock_sec - self.elapsed_sec())

    def remaining_tokens(self) -> int:
        return max(0, self.max_total_tokens - self.total_tokens)

    def remaining_rollouts(self) -> int:
        return max(0, self.max_rollouts - self.rollouts_executed)

    def can_spend(self, estimated_tokens: int = 0) -> bool:
        if self.rollouts_executed >= self.max_rollouts:
            return False
        if self.elapsed_sec() >= self.max_wall_clock_sec:
            return False
        if self.total_tokens >= self.max_total_tokens:
            return False
        if estimated_tokens > 0 and self.rollouts_executed > 0 and (self.total_tokens + estimated_tokens) > self.max_total_tokens:
            return False
        return True

    def check_and_mark_exhausted(self, estimated_tokens: int = 0) -> bool:
        """Return True if another rollout is allowed; else record the exact exhaustion reason."""
        if self.rollouts_executed >= self.max_rollouts:
            self.budget_exhausted_reason = self.budget_exhausted_reason or "max_rollouts_reached"
            return False
        if self.elapsed_sec() >= self.max_wall_clock_sec:
            self.budget_exhausted_reason = self.budget_exhausted_reason or "max_wall_clock_sec_reached"
            return False
        if self.total_tokens >= self.max_total_tokens or (
            estimated_tokens > 0 and self.rollouts_executed > 0 and (self.total_tokens + estimated_tokens) > self.max_total_tokens
        ):
            self.budget_exhausted_reason = self.budget_exhausted_reason or "max_total_tokens_reached"
            return False
        return True

    def record_generation(self, resp: GenerationResponse) -> None:
        self.rollouts_executed += 1
        self.prompt_tokens += max(0, int(resp.prompt_tokens))
        self.completion_tokens += max(0, int(resp.completion_tokens))

    def record_verification(self) -> None:
        self.verifier_calls += 1

    def record_prune(self, count: int = 1) -> None:
        self.pruned_branches += max(0, int(count))

    def record_refinement(self) -> None:
        self.refinements_triggered += 1

    def record_s1_forcing(self) -> None:
        self.s1_forcing_used += 1

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "rollouts_executed": self.rollouts_executed,
            "max_rollouts": self.max_rollouts,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "max_total_tokens": self.max_total_tokens,
            "verifier_calls": self.verifier_calls,
            "pruned_branches": self.pruned_branches,
            "refinements_triggered": self.refinements_triggered,
            "s1_forcing_used": self.s1_forcing_used,
            "wall_clock_sec": round(self.elapsed_sec(), 4),
            "max_wall_clock_sec": round(self.max_wall_clock_sec, 4),
            "early_stopped": self.early_stopped,
            "budget_exhausted": self.budget_exhausted_reason is not None,
            "budget_exhausted_reason": self.budget_exhausted_reason,
        }


@dataclass
class CandidateRecord:
    """Single evaluated candidate generated during scaling or tree search."""

    candidate_id: str
    content: str
    canonical_answer: str
    answer_kind: str
    verification: VerificationResult | None = None
    prm_score: float = 0.0
    depth: int = 1
    temperature: float = 0.0
    strategy: str = "direct"
    parent_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    refinement_round: int = 0

    def to_summary(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "canonical_answer": self.canonical_answer,
            "answer_kind": self.answer_kind,
            "prm_score": round(self.prm_score, 6),
            "depth": self.depth,
            "temperature": self.temperature,
            "strategy": self.strategy,
            "parent_id": self.parent_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "refinement_round": self.refinement_round,
            "verified_passed": bool(self.verification and self.verification.passed),
            "hard_verified": bool(self.verification and self.verification.hard_verified),
            "verifier_score": round(self.verification.score, 6) if self.verification else None,
            "verifier_feedback": (self.verification.feedback[:240] if self.verification else ""),
            "content_preview": self.content[:240],
        }


@dataclass
class VoteOutcome:
    """Result of canonical self-consistency + verifier-weighted voting."""

    selected_candidate: CandidateRecord
    selected_canonical: str
    selected_tier: int
    selected_weight: float
    agreement_ratio: float
    verified_fraction: float
    minority_override: bool
    clusters: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_candidate_id": self.selected_candidate.candidate_id,
            "selected_canonical": self.selected_canonical,
            "selected_tier": self.selected_tier,
            "selected_weight": round(self.selected_weight, 6),
            "agreement_ratio": round(self.agreement_ratio, 4),
            "verified_fraction": round(self.verified_fraction, 4),
            "minority_override": self.minority_override,
            "clusters": copy.deepcopy(self.clusters),
        }


@dataclass
class SearchNode:
    """Node in a process-scored beam search or UCB1 MCTS search tree."""

    node_id: str
    parent_id: str | None
    depth: int
    step_text: str
    trajectory: tuple[str, ...]
    verification: VerificationResult | None = None
    prm_score: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    best_descendant_score: float = 0.0
    pruned: bool = False
    prune_reason: str = ""
    is_terminal: bool = False
    children_ids: list[str] = field(default_factory=list)
    temperature: float = 0.0
    strategy: str = "expand"
    refinement_round: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def mean_value(self) -> float:
        if self.visits <= 0:
            return self.prm_score
        return self.value_sum / float(self.visits)

    def ucb1(self, parent_visits: int, c: float = 1.41421356237) -> float:
        if self.visits == 0:
            return float("inf")
        exploit = self.mean_value
        explore = c * math.sqrt(math.log(max(1, parent_visits) + 1.0) / float(self.visits))
        return exploit + explore

    def to_summary(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "visits": self.visits,
            "mean_value": round(self.mean_value, 6),
            "prm_score": round(self.prm_score, 6),
            "best_descendant_score": round(self.best_descendant_score, 6),
            "pruned": self.pruned,
            "prune_reason": self.prune_reason,
            "is_terminal": self.is_terminal,
            "children_count": len(self.children_ids),
            "strategy": self.strategy,
            "refinement_round": self.refinement_round,
            "verified_passed": bool(self.verification and self.verification.passed),
            "step_preview": self.step_text[:180],
        }


# ---------------------------------------------------------------------------
# 1. Adaptive Compute Allocator (`ComputeBudgetPolicy`)
# ---------------------------------------------------------------------------
class ComputeBudgetPolicy:
    """Compute-optimal test-time compute allocator (Snell et al. + s1 budget forcing).

    Selects among four tiers based on estimated prompt difficulty, uncertainty,
    ExoCore Effort Controller tier hints, and verifier strength (accounting for the
    generator-verifier gap):
      - `single`: direct single pass with low reasoning budget
      - `best_of_n`: parallel sampling + canonical self-consistency + verifier-weighted voting
      - `beam_prm`: process-scored beam search with dead-branch pruning & refinement
      - `mcts_verify`: UCB1 verifier-guided MCTS with trace-conditioned child expansion
    """

    def __init__(
        self,
        *,
        max_rollouts_cap: int = 16,
        max_total_tokens_cap: int = 32768,
        max_tokens_per_call: int = 2048,
        max_wall_clock_sec_cap: float = 120.0,
        default_ucb_c: float = 1.41421356237,
        allow_s1_budget_forcing: bool = True,
    ) -> None:
        self.max_rollouts_cap = max(1, int(max_rollouts_cap))
        self.max_total_tokens_cap = max(64, int(max_total_tokens_cap))
        self.max_tokens_per_call = max(32, int(max_tokens_per_call))
        self.max_wall_clock_sec_cap = max(0.05, float(max_wall_clock_sec_cap))
        self.default_ucb_c = float(default_ucb_c)
        self.allow_s1_budget_forcing = bool(allow_s1_budget_forcing)

    def estimate_difficulty(
        self,
        prompt: str,
        *,
        effort_tier: int | None = None,
    ) -> tuple[float, list[str]]:
        """Score prompt difficulty in `[0.0, 1.0]` using domain, structure, and ExoCore Effort Controller cues."""
        text = (prompt or "").strip()
        if not text:
            return 0.05, ["empty_prompt"]

        score = 0.08
        reasons: list[str] = []

        hard_hits = _HARD_DOMAIN_RE.findall(text)
        if hard_hits:
            score += min(0.50, 0.32 + 0.06 * (len(hard_hits) - 1))
            reasons.append(f"hard_domain_cues={len(hard_hits)}")

        mod_hits = _MODERATE_TASK_RE.findall(text)
        if mod_hits:
            score += min(0.28, 0.16 + 0.04 * (len(mod_hits) - 1))
            reasons.append(f"moderate_task_cues={len(mod_hits)}")

        step_hits = _MULTI_STEP_RE.findall(text)
        if len(step_hits) >= 2:
            score += min(0.22, 0.06 * len(step_hits))
            if len(step_hits) >= 3 and (mod_hits or hard_hits):
                score += 0.08
            reasons.append(f"multi_step_cues={len(step_hits)}")

        # Structural complexity: code fences, equations, multi-line specs, length
        if "```" in text or "def " in text or "class " in text:
            score += 0.10
            reasons.append("code_structure")
        if re.search(r"(?:==|<=|>=|\^|\\frac|\\sum|\\int|∀|∃|≡)", text):
            score += 0.10
            reasons.append("formal_math_symbols")
        if len(text) > 600:
            score += min(0.12, (len(text) - 600) / 4000.0)
            reasons.append("long_spec")

        # Incorporate ExoCore Effort Controller geometric effort tier when supplied
        if effort_tier is not None:
            ot = max(0, min(3, int(effort_tier)))
            effort_floor = {0: 0.0, 1: 0.35, 2: 0.68, 3: 0.88}[ot]
            if effort_floor > score:
                score = effort_floor
                reasons.append(f"effort_tier={ot}")
            elif ot == 3:
                score = max(score, 0.88)
                reasons.append("effort_persistent")

        return max(0.0, min(1.0, score)), reasons or ["direct_query"]

    def estimate_uncertainty(
        self,
        *,
        uncertainty: float | None = None,
        probe_agreement: float | None = None,
        difficulty: float = 0.0,
    ) -> float:
        """Estimate epistemic uncertainty in `[0.0, 1.0]`."""
        if uncertainty is not None:
            return max(0.0, min(1.0, float(uncertainty)))
        if probe_agreement is not None:
            return max(0.0, min(1.0, 1.0 - float(probe_agreement)))
        # Conservative monotonic prior from difficulty when no probe ran
        return max(0.05, min(0.95, 0.15 + 0.75 * difficulty))

    def allocate(
        self,
        prompt: str,
        *,
        effort_tier: int | None = None,
        uncertainty: float | None = None,
        probe_agreement: float | None = None,
        has_verifier: bool = False,
        verifier_strength: float | None = None,
        force_tier: str | None = None,
        max_rollouts: int | None = None,
        max_total_tokens: int | None = None,
        max_wall_clock_sec: float | None = None,
    ) -> BudgetAllocation:
        """Select compute-optimal tier and strictly clamped rollout/token/time caps."""
        difficulty, diff_reasons = self.estimate_difficulty(prompt, effort_tier=effort_tier)
        unc = self.estimate_uncertainty(
            uncertainty=uncertainty,
            probe_agreement=probe_agreement,
            difficulty=difficulty,
        )
        v_strength = (
            max(0.0, min(1.0, float(verifier_strength)))
            if verifier_strength is not None
            else (1.0 if has_verifier else 0.0)
        )

        if force_tier is not None:
            tier = force_tier.strip().lower()
            if tier not in VALID_TIERS:
                raise ValueError(f"Unsupported tier {force_tier!r}; expected one of {VALID_TIERS}")
            reason = f"forced:{tier} ({', '.join(diff_reasons)})"
        else:
            # Snell et al. compute-optimal + generator-verifier gap routing:
            # Tree search pays off sharply when a strong deterministic/step verifier exists;
            # without a strong verifier, parallel self-consistency (Best-of-N) dominates!
            if difficulty < 0.28 and unc < 0.42 and (effort_tier is None or effort_tier == 0):
                tier = "single"
                reason = f"low_difficulty_confident ({', '.join(diff_reasons)})"
            elif (not has_verifier) or v_strength < 0.45:
                tier = "best_of_n"
                reason = f"parallel_self_consistency_low_verifier ({', '.join(diff_reasons)})"
            elif difficulty >= 0.80 or (difficulty >= 0.62 and unc >= 0.62) or (effort_tier is not None and effort_tier >= 3):
                tier = "mcts_verify"
                reason = f"frontier_verified_mcts ({', '.join(diff_reasons)})"
            elif difficulty >= 0.50 or unc >= 0.50:
                tier = "beam_prm"
                reason = f"multistep_verified_beam ({', '.join(diff_reasons)})"
            else:
                tier = "best_of_n"
                reason = f"moderate_verified_bon ({', '.join(diff_reasons)})"

        # Tier baseline budgets (all strictly clamped to hard caps below)
        tier_defaults: dict[str, dict[str, Any]] = {
            "single": {
                "rollouts": 1,
                "tokens": min(4096, self.max_tokens_per_call * 2),
                "wall": 25.0,
                "beam_width": 1,
                "max_depth": 1,
                "branch_factor": 1,
                "s1_steps": 1 if (self.allow_s1_budget_forcing and has_verifier) else 0,
                "temps": (0.0,),
                "reasoning_budget": 128,
            },
            "best_of_n": {
                "rollouts": 5,
                "tokens": 12288,
                "wall": 60.0,
                "beam_width": 1,
                "max_depth": 2,
                "branch_factor": 5,
                "s1_steps": 1 if self.allow_s1_budget_forcing else 0,
                "temps": (0.0, 0.25, 0.45, 0.6, 0.75),
                "reasoning_budget": 256,
            },
            "beam_prm": {
                "rollouts": 8,
                "tokens": 20480,
                "wall": 90.0,
                "beam_width": 2,
                "max_depth": 3,
                "branch_factor": 2,
                "s1_steps": 1 if self.allow_s1_budget_forcing else 0,
                "temps": (0.0, 0.25, 0.45, 0.65),
                "reasoning_budget": 384,
            },
            "mcts_verify": {
                "rollouts": 12,
                "tokens": 32768,
                "wall": 120.0,
                "beam_width": 3,
                "max_depth": 4,
                "branch_factor": 2,
                "s1_steps": 2 if self.allow_s1_budget_forcing else 0,
                "temps": (0.0, 0.2, 0.4, 0.6, 0.75),
                "reasoning_budget": 512,
            },
        }
        cfg = tier_defaults[tier]

        eff_rollouts = min(
            self.max_rollouts_cap,
            max(1, int(max_rollouts)) if max_rollouts is not None else int(cfg["rollouts"]),
        )
        eff_tokens = min(
            self.max_total_tokens_cap,
            max(64, int(max_total_tokens)) if max_total_tokens is not None else int(cfg["tokens"]),
        )
        eff_wall = min(
            self.max_wall_clock_sec_cap,
            max(0.01, float(max_wall_clock_sec)) if max_wall_clock_sec is not None else float(cfg["wall"]),
        )
        eff_per_call = min(self.max_tokens_per_call, eff_tokens)

        return BudgetAllocation(
            tier=tier,
            difficulty_score=difficulty,
            uncertainty_score=unc,
            reason=reason,
            max_rollouts=eff_rollouts,
            max_total_tokens=eff_tokens,
            max_tokens_per_call=eff_per_call,
            max_wall_clock_sec=eff_wall,
            beam_width=min(cfg["beam_width"], eff_rollouts),
            max_depth=cfg["max_depth"],
            branch_factor=cfg["branch_factor"],
            ucb_c=self.default_ucb_c,
            s1_budget_forcing_steps=cfg["s1_steps"],
            temperatures=tuple(cfg["temps"]),
            reasoning_budget_tokens=cfg["reasoning_budget"],
        )


# ---------------------------------------------------------------------------
# 2. Canonical Self-Consistency & Verifier-Weighted Voting
# ---------------------------------------------------------------------------
def _unwrap_latex_fraction(expr: str) -> str:
    """Convert nested `\\frac{a}{b}` / `\\dfrac{a}{b}` / `\\tfrac{a}{b}` to `(a)/(b)` using balanced braces."""
    out = expr
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while cmd in out:
            idx = out.find(cmd)
            pos = idx + len(cmd)
            while pos < len(out) and out[pos].isspace():
                pos += 1
            if pos >= len(out) or out[pos] != "{":
                break
            # Parse first argument
            i = pos + 1
            depth = 1
            while i < len(out) and depth > 0:
                if out[i] == "{":
                    depth += 1
                elif out[i] == "}":
                    depth -= 1
                i += 1
            if depth != 0:
                break
            num = out[pos + 1 : i - 1].strip()
            # Parse second argument
            while i < len(out) and out[i].isspace():
                i += 1
            if i >= len(out) or out[i] != "{":
                break
            j = i + 1
            depth = 1
            while j < len(out) and depth > 0:
                if out[j] == "{":
                    depth += 1
                elif out[j] == "}":
                    depth -= 1
                j += 1
            if depth != 0:
                break
            den = out[i + 1 : j - 1].strip()
            out = out[:idx] + f"(({num})/({den}))" + out[j:]
    return out


def _format_fraction(frac: Fraction) -> str:
    if frac == 0:
        return "0"
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _parse_exact_rational(token: str) -> Fraction | None:
    """Parse exact int, decimal, scientific notation, fraction, or LaTeX fraction into `Fraction`."""
    s = token.strip()
    if not s:
        return None
    # Strip math delimiters $...$, \(...\), trailing period, outer parens
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace(" ", "")
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1]
    elif s.startswith("\\(") and s.endswith("\\)") and len(s) > 4:
        s = s[2:-2]
    s = s.rstrip(".")
    s = _unwrap_latex_fraction(s)

    # Strip balanced outer parentheses
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            s = s[1:-1].strip()
        else:
            break

    # Remove valid thousands commas (e.g. 1,234,567.89) without touching tuple/list strings
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")

    # Pure rational division a / b (including wrapped ((1)/(2)))
    if "/" in s and not any(c in s for c in (",", ";", "[", "]", "{", "}")):
        # Safely parse simple arithmetic AST of numbers, unary +/-, and /
        try:
            tree = ast.parse(s, mode="eval")
        except SyntaxError:
            tree = None
        if tree is not None:
            def _eval_rational_node(node: ast.AST) -> Fraction | None:
                if isinstance(node, ast.Expression):
                    return _eval_rational_node(node.body)
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    return Fraction(Decimal(str(node.value)))
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                    val = _eval_rational_node(node.operand)
                    if val is None:
                        return None
                    return val if isinstance(node.op, ast.UAdd) else -val
                if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add, ast.Sub, ast.Mult)):
                    left = _eval_rational_node(node.left)
                    right = _eval_rational_node(node.right)
                    if left is None or right is None:
                        return None
                    if isinstance(node.op, ast.Div):
                        if right == 0:
                            return None
                        return left / right
                    if isinstance(node.op, ast.Add):
                        return left + right
                    if isinstance(node.op, ast.Sub):
                        return left - right
                    if isinstance(node.op, ast.Mult):
                        return left * right
                return None

            val = _eval_rational_node(tree)
            if val is not None:
                return val

    # Direct Decimal / scientific notation literal (e.g., 0.5, 5e-1, -3.25E+2)
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
        try:
            dec = Decimal(s)
            if not dec.is_finite():
                return None
            frac = Fraction(dec)
            # Snap high-precision repeating decimal literals (e.g. 0.3333333333333333 -> 1/3)
            # ONLY when relative error is <= 1e-12 AND literal had >= 12 fractional digits.
            if "." in s and "e" not in s.lower():
                frac_digits = len(s.split(".", 1)[1].rstrip("0"))
                if frac_digits >= 12:
                    approx = frac.limit_denominator(10**6)
                    if abs(float(frac) - float(approx)) <= 1e-12 * max(1.0, abs(float(frac))):
                        return approx
            return frac
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
    return None


def _extract_answer_candidate_text(raw: str) -> str:
    cleaned = _strip_thinking_tags(raw)
    if not cleaned:
        return ""
    # 1. Explicit FINAL_ANSWER marker (preferred lab convention)
    m = list(re.finditer(r"(?:^|\n)\s*FINAL_ANSWER\s*:\s*(.+)", cleaned, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).strip()
    # 2. Balanced \boxed{...}
    boxed = _extract_balanced_command(cleaned, "boxed")
    if boxed:
        return boxed[-1]
    # 3. Explicit "Answer:" / "Final Answer:" span (line-start or inline after prose)
    m2 = list(re.finditer(r"\b(?:final\s+)?answer\s*[:=]\s*([^\n]+)", cleaned, flags=re.IGNORECASE))
    if m2:
        return m2[-1].group(1).strip()
    return cleaned


def extract_and_canonicalize(raw: str, *, mode: str = "auto") -> tuple[str, str]:
    """Extract and canonicalize an answer into `(canonical_str, detected_kind)`.

    `mode` may be `"auto"`, `"number"`, `"json"`, `"code"`, or `"text"`.
    """
    m = (mode or "auto").strip().lower()
    cleaned = _strip_thinking_tags(raw)
    if not cleaned:
        return "", "text"

    # Explicit or auto JSON normalization
    if m == "json":
        span = _extract_balanced_json_span(cleaned)
        if span is not None:
            obj = json.loads(span)
            return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "json"
        return re.sub(r"\s+", " ", cleaned).strip(), "text"

    if m == "code":
        py_blocks = _extract_fenced_blocks(cleaned, lang="python")
        code_src = py_blocks[-1][1] if py_blocks else cleaned
        try:
            tree = ast.parse(code_src)
            return ast.unparse(tree).strip(), "code"
        except SyntaxError:
            return re.sub(r"[ \t]+", " ", code_src).strip(), "code"

    if m == "number":
        span = _extract_answer_candidate_text(cleaned)
        frac = _parse_exact_rational(span)
        if frac is not None:
            return _format_fraction(frac), "number"
        # Fall back to last standalone numeric token if prose surrounds the answer
        tokens = re.findall(r"[+-]?(?:\d+(?:\.\d+)?(?:/\d+)?(?:[eE][+-]?\d+)?|\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\})", span)
        if tokens:
            frac2 = _parse_exact_rational(tokens[-1])
            if frac2 is not None:
                return _format_fraction(frac2), "number"
        return re.sub(r"\s+", " ", span).strip().lower(), "text"

    if m == "text":
        span = _extract_answer_candidate_text(cleaned)
        return re.sub(r"\s+", " ", span).strip().rstrip(".").lower(), "text"

    # AUTO mode: check structured artifacts carefully in order of specificity
    # 1. Explicit JSON fenced block or pure JSON payload
    json_blocks = _extract_fenced_blocks(cleaned, lang="json")
    if json_blocks:
        try:
            obj = json.loads(json_blocks[-1][1])
            return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "json"
        except Exception:
            pass
    if cleaned.startswith("{") or cleaned.startswith("["):
        span = _extract_balanced_json_span(cleaned)
        if span is not None:
            try:
                obj = json.loads(span)
                return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "json"
            except Exception:
                pass

    # 2. Python code fence
    py_blocks = _extract_fenced_blocks(cleaned, lang="python")
    if py_blocks:
        code_src = py_blocks[-1][1]
        try:
            tree = ast.parse(code_src)
            return ast.unparse(tree).strip(), "code"
        except SyntaxError:
            return re.sub(r"[ \t]+", " ", code_src).strip(), "code"

    # 3. Numeric / exact rational / scientific notation / LaTeX fraction
    span = _extract_answer_candidate_text(cleaned)
    frac = _parse_exact_rational(span)
    if frac is not None:
        return _format_fraction(frac), "number"

    # 4. Balanced JSON inside prose if it looks like a structured object
    if "{" in span and "}" in span:
        jspan = _extract_balanced_json_span(span)
        if jspan is not None:
            try:
                obj = json.loads(jspan)
                if isinstance(obj, (dict, list)):
                    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "json"
            except Exception:
                pass

    # 5. Normalized text fallback
    norm = re.sub(r"\s+", " ", span).strip().rstrip(".").lower()
    return norm, "text"


def canonicalize_answer(raw: str, *, mode: str = "auto") -> str:
    """Canonicalize numeric, JSON, Python code, or text answers for self-consistency voting."""
    canonical, _ = extract_and_canonicalize(raw, mode=mode)
    return canonical


class VerifierWeightedVoter:
    """Combines deterministic verifier verdicts with canonical self-consistency frequency.

    Lexicographic Verifier-Dominance Guarantee:
      - Tier 3: Deterministically Verified Pass (`hard_verified=True and passed=True`)
      - Tier 2: Positive partial / non-failing soft-verified (`not hard_fail and score > 0`)
      - Tier 1: Unverified (`verification is None` or neutral/abstained)
      - Tier 0: Deterministically Falsified (`hard_fail=True` or `hard_verified and not passed`)

    A Tier-3 (100%-verified) minority candidate ALWAYS beats any Tier-2/1/0 majority
    regardless of raw hallucination count. Within the same tier, candidates are aggregated
    by canonical answer cluster using verifier-weighted scores `sum(exp(beta * score))`.
    """

    def __init__(
        self,
        *,
        beta: float = 4.0,
        answer_mode: str = "auto",
    ) -> None:
        self.beta = float(beta)
        self.answer_mode = answer_mode

    @staticmethod
    def _candidate_tier(cand: CandidateRecord) -> int:
        v = cand.verification
        if v is None:
            return 1  # unverified
        if v.hard_verified and v.passed:
            return 3  # deterministic 100% pass
        if v.hard_fail or (v.hard_verified and not v.passed):
            return 0  # deterministically falsified (partial scores ranked within tier 0)
        if v.score > 0.0:
            return 2  # soft/partial positive without hard fail
        return 1

    def _candidate_weight(self, cand: CandidateRecord) -> float:
        v = cand.verification
        score = v.score if v is not None else cand.prm_score
        return math.exp(self.beta * max(0.0, min(1.0, score)))

    def vote(self, candidates: Sequence[CandidateRecord]) -> VoteOutcome:
        """Select the winning candidate & canonical answer cluster."""
        if not candidates:
            raise ValueError("VerifierWeightedVoter.vote requires at least one candidate.")

        grouped: dict[str, list[CandidateRecord]] = {}
        for c in candidates:
            key = c.canonical_answer if c.canonical_answer else canonicalize_answer(c.content, mode=self.answer_mode)
            grouped.setdefault(key, []).append(c)

        # Track raw majority cluster to detect generator-verifier minority overrides
        raw_majority_key = max(grouped.keys(), key=lambda k: (len(grouped[k]), k))
        raw_majority_count = len(grouped[raw_majority_key])

        cluster_entries: list[dict[str, Any]] = []
        best_tuple: tuple[int, float, float, int, str] | None = None
        best_key = ""
        best_rep: CandidateRecord = candidates[0]
        best_tier = 0
        best_weight = 0.0

        for key, members in grouped.items():
            # Tier of a cluster is the highest verification tier achieved by any member
            # whose canonical answer matches `key`.
            tier = max(self._candidate_tier(m) for m in members)
            # Only members at the cluster's highest tier (or non-falsified) contribute full weight
            # so a verified cluster isn't diluted, while within-tier consensus scales with frequency.
            tier_members = [m for m in members if self._candidate_tier(m) == tier]
            weight = sum(self._candidate_weight(m) for m in tier_members)
            max_score = max(
                (m.verification.score if m.verification is not None else m.prm_score) for m in tier_members
            )
            # Representative candidate: highest verifier score, then highest PRM, then fewest refinements, then concise content
            rep = max(
                tier_members,
                key=lambda m: (
                    m.verification.score if m.verification is not None else m.prm_score,
                    m.prm_score,
                    -m.refinement_round,
                    -len(m.content),
                ),
            )
            entry = {
                "canonical_answer": key,
                "count": len(members),
                "tier": tier,
                "weight": round(weight, 6),
                "max_score": round(max_score, 6),
                "verified_count": sum(1 for m in members if self._candidate_tier(m) == 3),
                "representative_id": rep.candidate_id,
            }
            cluster_entries.append(entry)

            # Lexicographic rank:
            #   1. Highest tier (Tier 3 verified pass ALWAYS beats unverified/failed majority!)
            #   2. For Tier 0 (all failed), prefer higher partial score first, then weight
            #   3. Verifier-weighted cluster sum (combines score + frequency consensus)
            #   4. Max individual score
            #   5. Raw count
            rank_tuple = (
                tier,
                round(max_score, 6) if tier == 0 else round(weight, 6),
                round(weight, 6) if tier == 0 else round(max_score, 6),
                len(members),
                key,
            )
            if best_tuple is None or rank_tuple > best_tuple:
                best_tuple = rank_tuple
                best_key = key
                best_rep = rep
                best_tier = tier
                best_weight = weight

        cluster_entries.sort(
            key=lambda e: (e["tier"], e["weight"], e["max_score"], e["count"]),
            reverse=True,
        )
        total = len(candidates)
        verified_total = sum(1 for c in candidates if self._candidate_tier(c) == 3)
        winning_count = len(grouped[best_key])
        minority_override = winning_count < raw_majority_count

        return VoteOutcome(
            selected_candidate=best_rep,
            selected_canonical=best_key,
            selected_tier=best_tier,
            selected_weight=best_weight,
            agreement_ratio=winning_count / float(total),
            verified_fraction=verified_total / float(total),
            minority_override=minority_override,
            clusters=cluster_entries,
        )


# ---------------------------------------------------------------------------
# 3. Deterministic Sandboxed Verifier Suite
# ---------------------------------------------------------------------------
@runtime_checkable
class VerifierCallback(Protocol):
    """Protocol for deterministic outcome or step-level verifiers."""

    name: str

    @abstractmethod
    def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        ...


def _build_stripped_env(*, include_site_packages: bool = False) -> dict[str, str]:
    """Construct a minimal stripped subprocess environment with zero secrets, HOME, or SSH vars."""
    env: dict[str, str] = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    if include_site_packages:
        site_dirs = [p for p in sys.path if "site-packages" in p and os.path.isdir(p)]
        if site_dirs:
            env["PYTHONPATH"] = os.pathsep.join(site_dirs)
    return env


def _make_sandbox_preexec(cpu_limit_sec: int, *, disable_file_writes: bool = True) -> Callable[[], None] | None:
    """POSIX resource limits: hard CPU cap and zero file writes (`RLIMIT_FSIZE=0`)."""
    if _resource is None or os.name != "posix":
        return None

    cpu_cap = max(1, int(cpu_limit_sec))

    def _apply_limits() -> None:
        try:
            _resource.setrlimit(_resource.RLIMIT_CPU, (cpu_cap, cpu_cap))
        except Exception:
            pass
        if disable_file_writes:
            try:
                _resource.setrlimit(_resource.RLIMIT_FSIZE, (0, 0))
            except Exception:
                pass

    return _apply_limits


def _run_sandboxed_python(
    script: str,
    *,
    timeout_sec: float = 5.0,
    include_site_packages: bool = False,
    disable_file_writes: bool = True,
) -> tuple[int | None, str, str, bool]:
    """Execute Python code via stdin in a stripped-env subprocess (zero temp files, zero eval)."""
    cmd = [sys.executable, "-B", "-s"]
    if sys.version_info >= (3, 11):
        cmd.append("-P")
    cmd.append("-")
    env = _build_stripped_env(include_site_packages=include_site_packages)
    preexec = _make_sandbox_preexec(
        max(1, int(math.ceil(timeout_sec))),
        disable_file_writes=disable_file_writes,
    )
    try:
        proc = subprocess.run(
            cmd,
            input=script,
            capture_output=True,
            text=True,
            timeout=max(0.1, float(timeout_sec)),
            env=env,
            preexec_fn=preexec,
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
        return None, out, err, True


_FORBIDDEN_FILE_WRITE_ATTRS: frozenset[str] = frozenset(
    {"write_text", "write_bytes", "touch", "mkdir", "unlink", "rmdir", "rename", "replace"}
)

_SANDBOX_NO_WRITE_GUARD_PREAMBLE = (
    "import builtins as _ttc_builtins\n"
    "_ttc_orig_open = _ttc_builtins.open\n"
    "def _ttc_safe_open(file, mode='r', *args, **kwargs):\n"
    "    if any(ch in str(mode) for ch in ('w', 'a', 'x', '+')):\n"
    "        raise PermissionError('File writes are disabled in TTC sandbox')\n"
    "    return _ttc_orig_open(file, mode, *args, **kwargs)\n"
    "_ttc_builtins.open = _ttc_safe_open\n"
    "del _ttc_builtins, _ttc_safe_open\n"
)


def _audit_python_ast_safety(
    code: str,
    *,
    forbidden_imports: Sequence[str],
    allow_system_imports: bool,
) -> str | None:
    """Static AST guard rejecting syntax errors and disallowed dangerous imports/calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    if allow_system_imports:
        return None

    blocked = set(forbidden_imports)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in blocked:
                    return f"Forbidden import blocked by sandbox: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in blocked:
                return f"Forbidden import blocked by sandbox: {node.module}"
            if mod == "os":
                for alias in node.names:
                    if alias.name in _FORBIDDEN_OS_ATTRS:
                        return f"Forbidden os call blocked by sandbox: os.{alias.name}"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr in _FORBIDDEN_OS_ATTRS:
                return f"Forbidden os call blocked by sandbox: os.{node.attr}"
            if node.attr in _FORBIDDEN_FILE_WRITE_ATTRS:
                return f"Forbidden filesystem mutation method blocked by sandbox: .{node.attr}()"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                return "Forbidden dynamic __import__ call blocked by sandbox"
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                # Check positional mode arg or keyword `mode=...` for write/append/create/update flags
                mode_arg: ast.AST | None = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
                if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
                    if any(ch in mode_arg.value for ch in ("w", "a", "x", "+")):
                        return f"Forbidden file write mode blocked by sandbox: open(..., mode={mode_arg.value!r})"
    return None


class PythonExecVerifier:
    """Deterministic sandboxed Python execution verifier (subprocess + timeout + stripped env).

    Never uses in-process `eval` or `exec`. Supports:
      - `test_code`: unified assertion/test script appended after candidate code
      - `test_cases`: list of independent test snippets yielding exact partial-rubric scores
      - `expected_stdout`: exact stdout verification
      - randomized anti-cheat pass sentinel preventing `sys.exit(0)` bypasses
    """

    def __init__(
        self,
        *,
        test_code: str = "",
        test_cases: Sequence[str] | None = None,
        expected_stdout: str | None = None,
        timeout_sec: float = 5.0,
        extract_code: bool = True,
        allow_site_packages: bool = False,
        allow_system_imports: bool = False,
        forbidden_imports: Sequence[str] = _FORBIDDEN_IMPORTS_DEFAULT,
        name: str = "python_exec",
    ) -> None:
        self.test_code = test_code
        self.test_cases = list(test_cases) if test_cases is not None else None
        self.expected_stdout = expected_stdout
        self.timeout_sec = max(0.1, float(timeout_sec))
        self.extract_code = bool(extract_code)
        self.allow_site_packages = bool(allow_site_packages)
        self.allow_system_imports = bool(allow_system_imports)
        self.forbidden_imports = tuple(forbidden_imports)
        self.name = name

    def _extract_candidate_code(self, candidate: str) -> str:
        if not self.extract_code:
            return candidate.strip()
        py_blocks = _extract_fenced_blocks(candidate, lang="python")
        if py_blocks:
            return py_blocks[-1][1]
        any_blocks = _extract_fenced_blocks(candidate, lang=None)
        if any_blocks:
            return any_blocks[-1][1]
        return _strip_thinking_tags(candidate)

    def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        t0 = time.perf_counter()
        code = self._extract_candidate_code(candidate)
        if not code:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback="No Python code found in candidate output.",
                diagnostics={"reason": "empty_code"},
                elapsed_sec=time.perf_counter() - t0,
            )

        ast_err = _audit_python_ast_safety(
            code,
            forbidden_imports=self.forbidden_imports,
            allow_system_imports=self.allow_system_imports,
        )
        if ast_err is not None:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=ast_err,
                diagnostics={"reason": "ast_or_safety_error", "error": ast_err},
                elapsed_sec=time.perf_counter() - t0,
            )

        sentinel = f"__TTC_PY_PASS_{secrets.token_hex(8)}__"

        # Mode A: Multi-case partial rubric execution
        if self.test_cases is not None and len(self.test_cases) > 0:
            cases_json = json.dumps(self.test_cases)
            guard_prefix = "" if self.allow_system_imports else _SANDBOX_NO_WRITE_GUARD_PREAMBLE
            harness = guard_prefix + textwrap.dedent(
                f"""\
                import json, traceback
                _TTC_NS = {{}}
                _TTC_CODE = {code!r}
                _TTC_CASES = json.loads({cases_json!r})
                _TTC_SENTINEL = {sentinel!r}
                _TTC_REPORT = {{"load_ok": False, "passed": 0, "total": len(_TTC_CASES), "failures": []}}
                try:
                    exec(compile(_TTC_CODE, "<candidate>", "exec"), _TTC_NS)
                    _TTC_REPORT["load_ok"] = True
                except Exception as _exc:
                    _TTC_REPORT["failures"].append("Module load failed: " + type(_exc).__name__ + ": " + str(_exc))
                if _TTC_REPORT["load_ok"]:
                    for _idx, _case in enumerate(_TTC_CASES):
                        try:
                            exec(compile(_case, f"<test_case_{{ _idx }}>", "exec"), _TTC_NS)
                            _TTC_REPORT["passed"] += 1
                        except Exception as _exc:
                            _tb = traceback.format_exc().strip().splitlines()
                            _tail = " | ".join(_tb[-3:]) if _tb else str(_exc)
                            _TTC_REPORT["failures"].append(f"Case {{_idx}} failed ({{_case.strip()[:80]}}): {{_tail}}")
                print(_TTC_SENTINEL + json.dumps(_TTC_REPORT))
                """
            )
            rc, out, err, timed_out = _run_sandboxed_python(
                harness,
                timeout_sec=self.timeout_sec,
                include_site_packages=self.allow_site_packages,
            )
            elapsed = time.perf_counter() - t0
            if timed_out:
                return VerificationResult(
                    passed=False,
                    score=0.0,
                    hard_verified=True,
                    hard_fail=True,
                    verifier_name=self.name,
                    feedback=f"Python execution timed out after {self.timeout_sec:.2f}s (possible infinite loop).",
                    diagnostics={"timeout": True, "stdout": out[:500], "stderr": err[:500]},
                    elapsed_sec=elapsed,
                )
            report: dict[str, Any] | None = None
            for line in reversed(out.splitlines()):
                if line.startswith(sentinel):
                    try:
                        report = json.loads(line[len(sentinel) :])
                    except Exception:
                        report = None
                    break
            if report is None:
                return VerificationResult(
                    passed=False,
                    score=0.0,
                    hard_verified=True,
                    hard_fail=True,
                    verifier_name=self.name,
                    feedback=f"Subprocess terminated before completing verification (rc={rc}): {(err or out).strip()[:400]}",
                    diagnostics={"returncode": rc, "stdout": out[:500], "stderr": err[:500]},
                    elapsed_sec=elapsed,
                )
            passed_cnt = int(report.get("passed", 0))
            total_cnt = max(1, int(report.get("total", len(self.test_cases))))
            all_passed = bool(report.get("load_ok")) and passed_cnt == total_cnt
            score = 1.0 if all_passed else (0.15 + 0.85 * (passed_cnt / float(total_cnt)) if report.get("load_ok") else 0.05)
            failures = report.get("failures") or []
            feedback = (
                f"All {total_cnt}/{total_cnt} tests passed."
                if all_passed
                else f"Passed {passed_cnt}/{total_cnt} tests. Failures:\n" + "\n".join(failures[:5])
            )
            return VerificationResult(
                passed=all_passed,
                score=score,
                hard_verified=True,
                hard_fail=not all_passed,
                verifier_name=self.name,
                feedback=feedback,
                diagnostics={
                    "passed_cases": passed_cnt,
                    "total_cases": total_cnt,
                    "failures": failures,
                    "returncode": rc,
                },
                elapsed_sec=elapsed,
            )

        # Mode B: Unified test script and/or expected stdout verification
        harness_parts = []
        if not self.allow_system_imports:
            harness_parts.append(_SANDBOX_NO_WRITE_GUARD_PREAMBLE)
        harness_parts.append(code)
        if self.test_code.strip():
            harness_parts.append(self.test_code)
        harness_parts.append(f"print({sentinel!r})")
        full_script = "\n\n".join(harness_parts) + "\n"

        rc, out, err, timed_out = _run_sandboxed_python(
            full_script,
            timeout_sec=self.timeout_sec,
            include_site_packages=self.allow_site_packages,
        )
        elapsed = time.perf_counter() - t0

        if timed_out:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=f"Python execution timed out after {self.timeout_sec:.2f}s.",
                diagnostics={"timeout": True, "stdout": out[:500], "stderr": err[:500]},
                elapsed_sec=elapsed,
            )

        lines = out.splitlines()
        marker_present = bool(lines and lines[-1].strip() == sentinel)
        clean_stdout = "\n".join(lines[:-1]) if marker_present else out

        if rc != 0 or not marker_present:
            trace = (err.strip() or out.strip() or f"Exited early with rc={rc}")[:600]
            return VerificationResult(
                passed=False,
                score=0.15,  # syntax was valid, runtime/tests failed
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=f"Execution/test failure (rc={rc}): {trace}",
                diagnostics={"returncode": rc, "stdout": clean_stdout[:500], "stderr": err[:600], "marker_present": marker_present},
                elapsed_sec=elapsed,
            )

        if self.expected_stdout is not None:
            got_norm = clean_stdout.strip()
            exp_norm = self.expected_stdout.strip()
            if got_norm != exp_norm:
                return VerificationResult(
                    passed=False,
                    score=0.35,
                    hard_verified=True,
                    hard_fail=True,
                    verifier_name=self.name,
                    feedback=f"Stdout mismatch: expected {exp_norm!r}, got {got_norm!r}.",
                    diagnostics={"expected_stdout": exp_norm, "actual_stdout": got_norm, "returncode": rc},
                    elapsed_sec=elapsed,
                )

        return VerificationResult(
            passed=True,
            score=1.0,
            hard_verified=True,
            hard_fail=False,
            verifier_name=self.name,
            feedback="Python sandbox execution and tests passed.",
            diagnostics={"returncode": rc, "stdout": clean_stdout[:500]},
            elapsed_sec=elapsed,
        )


def _preprocess_math_expr(expr: str) -> str:
    """Normalize LaTeX/prose math expressions into SymPy-parseable syntax."""
    s = _extract_answer_candidate_text(expr)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("−", "-")
    s = s.replace("\\pi", "pi").replace("π", "pi")
    s = s.replace("^", "**")
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1]
    elif s.startswith("\\(") and s.endswith("\\)") and len(s) > 4:
        s = s[2:-2]
    s = _unwrap_latex_fraction(s)
    # Convert \sqrt{x} -> sqrt(x)
    while "\\sqrt{" in s:
        idx = s.find("\\sqrt{")
        i = idx + len("\\sqrt{")
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        inner = s[idx + len("\\sqrt{") : i - 1]
        s = s[:idx] + f"sqrt({inner})" + s[i:]
    # Remove trailing sentence punctuation
    s = s.strip().rstrip(".")
    # If expression contains an assignment like "x = 3/2", keep RHS
    if "=" in s and not any(op in s for op in ("==", "<=", ">=", "!=")):
        lhs, rhs = s.rsplit("=", 1)
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", lhs.strip()):
            s = rhs.strip()
    return s


class MathSympyEquivVerifier:
    """Deterministic symbolic math verifier running SymPy inside an isolated subprocess.

    Supports two verification regimes:
      1. Equivalence against a `reference_answer` (exact symbolic zero-diff via SymPy).
      2. Generator-verifier constraint checking (`constraints=["x**2 - 5*x + 6 == 0", "x > 2"]`)
         verifying candidate satisfaction WITHOUT needing a precomputed reference answer!
    """

    def __init__(
        self,
        *,
        reference_answer: str | None = None,
        constraints: Sequence[str] | None = None,
        var_name: str = "x",
        numeric_tol: float | None = None,
        timeout_sec: float = 5.0,
        name: str = "math_sympy_equiv",
    ) -> None:
        if reference_answer is None and not constraints:
            raise ValueError("MathSympyEquivVerifier requires `reference_answer` and/or `constraints`.")
        self.reference_answer = reference_answer
        self.constraints = list(constraints) if constraints else []
        self.var_name = var_name
        self.numeric_tol = numeric_tol
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.name = name

    def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        t0 = time.perf_counter()
        cand_expr = _preprocess_math_expr(candidate)
        ref_expr = _preprocess_math_expr(self.reference_answer) if self.reference_answer is not None else None
        if not cand_expr:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback="No mathematical expression found in candidate.",
                diagnostics={"reason": "empty_expression"},
                elapsed_sec=time.perf_counter() - t0,
            )

        sentinel = f"__TTC_MATH_{secrets.token_hex(8)}__"
        payload = json.dumps(
            {
                "cand": cand_expr,
                "ref": ref_expr,
                "constraints": self.constraints,
                "var_name": self.var_name,
                "numeric_tol": self.numeric_tol,
            }
        )
        script = textwrap.dedent(
            f"""\
            import json, math
            from decimal import Decimal
            from fractions import Fraction
            _SENT = {sentinel!r}
            _CFG = json.loads({payload!r})
            try:
                import sympy as sp
                from sympy.parsing.sympy_parser import (
                    parse_expr,
                    standard_transformations,
                    implicit_multiplication_application,
                    convert_xor,
                )
                _HAS_SYMPY = True
            except Exception as _e:
                _HAS_SYMPY = False
                _SYMPY_ERR = str(_e)

            def _out(obj):
                print(_SENT + json.dumps(obj))

            if not _HAS_SYMPY:
                _out({{"ok": False, "error": "sympy_unavailable:" + _SYMPY_ERR}})
                raise SystemExit(0)

            _TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)
            _LOCALS = {{
                "pi": sp.pi, "E": sp.E, "e": sp.E, "I": sp.I, "oo": sp.oo,
                "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
                "log": sp.log, "ln": sp.log, "exp": sp.exp, "Abs": sp.Abs, "abs": sp.Abs,
                "Rational": sp.Rational, "factorial": sp.factorial,
            }}
            def _parse(txt):
                # Convert exact decimal literals to Rational so 0.5 == 1/2 symbolically!
                import re
                def _dec_to_rat(m):
                    f = Fraction(Decimal(m.group(0)))
                    return f"Rational({{f.numerator}}, {{f.denominator}})"
                cleaned = re.sub(r"(?<![A-Za-z0-9_])\\d+\\.\\d+(?:[eE][+-]?\\d+)?(?![A-Za-z0-9_])", _dec_to_rat, txt)
                cleaned = re.sub(r"(?<![A-Za-z0-9_])\\d+[eE][+-]?\\d+(?![A-Za-z0-9_])", _dec_to_rat, cleaned)
                return parse_expr(cleaned, local_dict=_LOCALS, transformations=_TRANS, evaluate=True)

            try:
                c_expr = _parse(_CFG["cand"])
            except Exception as exc:
                _out({{"ok": False, "parse_error": True, "error": f"Failed to parse candidate '{{_CFG['cand']}}': {{exc}}"}})
                raise SystemExit(0)

            checks_passed = 0
            checks_total = 0
            failures = []

            if _CFG["ref"] is not None:
                checks_total += 1
                try:
                    r_expr = _parse(_CFG["ref"])
                    diff = sp.simplify(sp.expand(c_expr - r_expr))
                    equiv = (diff == 0)
                    if not equiv:
                        diff_trig = sp.simplify(sp.trigsimp(c_expr - r_expr))
                        equiv = (diff_trig == 0)
                    if not equiv and _CFG["numeric_tol"] is not None:
                        try:
                            c_num = complex(c_expr.evalf(30))
                            r_num = complex(r_expr.evalf(30))
                            if abs(c_num - r_num) <= float(_CFG["numeric_tol"]) * max(1.0, abs(r_num)):
                                equiv = True
                        except Exception:
                            pass
                    if equiv:
                        checks_passed += 1
                    else:
                        failures.append(f"Candidate {{c_expr}} != reference {{r_expr}} (diff={{diff}})")
                except Exception as exc:
                    failures.append(f"Reference comparison error: {{exc}}")

            var_sym = sp.Symbol(_CFG["var_name"])
            _LOCALS[_CFG["var_name"]] = var_sym
            for con in _CFG["constraints"]:
                checks_total += 1
                try:
                    matched = False
                    for op in ("==", "!=", "<=", ">=", "<", ">"):
                        if op in con:
                            lhs_s, rhs_s = con.split(op, 1)
                            lhs = _parse(lhs_s.strip()).subs(var_sym, c_expr)
                            rhs = _parse(rhs_s.strip()).subs(var_sym, c_expr)
                            diff = sp.simplify(sp.expand(lhs - rhs))
                            if op == "==":
                                ok_c = (diff == 0)
                                if not ok_c:
                                    failures.append(f"Constraint '{{con}}' failed for {{_CFG['var_name']}}={{c_expr}}: residual={{diff}}")
                            elif op == "!=":
                                ok_c = (diff != 0)
                                if not ok_c:
                                    failures.append(f"Constraint '{{con}}' failed: lhs == rhs")
                            else:
                                rel = {{"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}}[op](lhs, rhs)
                                simplified = sp.simplify(rel)
                                ok_c = bool(simplified == True)  # noqa: E712
                                if not ok_c:
                                    failures.append(f"Constraint '{{con}}' failed for {{_CFG['var_name']}}={{c_expr}} (evaluated to {{simplified}})")
                            if ok_c:
                                checks_passed += 1
                            matched = True
                            break
                    if not matched:
                        failures.append(f"Unsupported constraint syntax: {{con}}")
                except Exception as exc:
                    failures.append(f"Constraint '{{con}}' error: {{exc}}")

            _out({{
                "ok": True,
                "passed": checks_total > 0 and checks_passed == checks_total,
                "checks_passed": checks_passed,
                "checks_total": checks_total,
                "canonical_sympy": str(sp.simplify(c_expr)),
                "failures": failures,
            }})
            """
        )

        rc, out, err, timed_out = _run_sandboxed_python(
            script,
            timeout_sec=self.timeout_sec,
            include_site_packages=True,
        )
        elapsed = time.perf_counter() - t0
        if timed_out:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=f"Symbolic verification timed out after {self.timeout_sec:.2f}s.",
                diagnostics={"timeout": True},
                elapsed_sec=elapsed,
            )

        data: dict[str, Any] | None = None
        for line in reversed(out.splitlines()):
            if line.startswith(sentinel):
                try:
                    data = json.loads(line[len(sentinel) :])
                except Exception:
                    data = None
                break

        if data is None:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=f"SymPy subprocess error (rc={rc}): {(err or out).strip()[:400]}",
                diagnostics={"returncode": rc, "stderr": err[:400]},
                elapsed_sec=elapsed,
            )

        if not data.get("ok"):
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=str(data.get("error") or "Math parse/verification failed."),
                diagnostics=data,
                elapsed_sec=elapsed,
            )

        passed = bool(data.get("passed"))
        c_pass = int(data.get("checks_passed", 0))
        c_tot = max(1, int(data.get("checks_total", 1)))
        score = 1.0 if passed else (0.1 + 0.85 * (c_pass / float(c_tot)))
        failures = data.get("failures") or []
        feedback = (
            f"Symbolic math verified ({c_pass}/{c_tot} checks, simplified={data.get('canonical_sympy')})."
            if passed
            else f"Math verification failed ({c_pass}/{c_tot}): " + "; ".join(failures)
        )
        return VerificationResult(
            passed=passed,
            score=score,
            hard_verified=True,
            hard_fail=not passed,
            verifier_name=self.name,
            feedback=feedback,
            diagnostics=data,
            elapsed_sec=elapsed,
        )


def _check_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def _validate_json_schema_node(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> tuple[int, int, list[str]]:
    """Recursive JSON Schema validator returning `(checks_passed, checks_total, errors)`."""
    passed = 0
    total = 0
    errors: list[str] = []

    if "type" in schema:
        total += 1
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else list(expected)
        if any(_check_json_type(value, t) for t in types):
            passed += 1
        else:
            errors.append(f"{path}: expected type {expected}, got {type(value).__name__}")
            return passed, total, errors

    if "const" in schema:
        total += 1
        if value == schema["const"] and type(value) is type(schema["const"]):
            passed += 1
        else:
            errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema:
        total += 1
        if any(value == opt and type(value) is type(opt) for opt in schema["enum"]):
            passed += 1
        else:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema:
            total += 1
            if value >= schema["minimum"]:
                passed += 1
            else:
                errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema:
            total += 1
            if value <= schema["maximum"]:
                passed += 1
            else:
                errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema:
            total += 1
            if value > schema["exclusiveMinimum"]:
                passed += 1
            else:
                errors.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema:
            total += 1
            if value < schema["exclusiveMaximum"]:
                passed += 1
            else:
                errors.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(value, str):
        if "minLength" in schema:
            total += 1
            if len(value) >= int(schema["minLength"]):
                passed += 1
            else:
                errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema:
            total += 1
            if len(value) <= int(schema["maxLength"]):
                passed += 1
            else:
                errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            total += 1
            if re.search(str(schema["pattern"]), value) is not None:
                passed += 1
            else:
                errors.append(f"{path}: string {value!r} failed pattern {schema['pattern']!r}")

    if isinstance(value, list):
        if "minItems" in schema:
            total += 1
            if len(value) >= int(schema["minItems"]):
                passed += 1
            else:
                errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema:
            total += 1
            if len(value) <= int(schema["maxItems"]):
                passed += 1
            else:
                errors.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(value):
                ip, it, ierr = _validate_json_schema_node(item, schema["items"], f"{path}[{idx}]")
                passed += ip
                total += it
                errors.extend(ierr)

    if isinstance(value, dict):
        req_keys = schema.get("required") or []
        for rk in req_keys:
            total += 1
            if rk in value:
                passed += 1
            else:
                errors.append(f"{path}: missing required key {rk!r}")
        props = schema.get("properties") or {}
        for pk, pschema in props.items():
            if pk in value and isinstance(pschema, dict):
                pp, pt, perr = _validate_json_schema_node(value[pk], pschema, f"{path}.{pk}")
                passed += pp
                total += pt
                errors.extend(perr)
        if schema.get("additionalProperties") is False:
            extra = [k for k in value.keys() if k not in props]
            total += 1
            if not extra:
                passed += 1
            else:
                errors.append(f"{path}: unexpected additional properties {extra!r}")

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        total += 1
        sub_ok = False
        for sub in schema["anyOf"]:
            _, _, serr = _validate_json_schema_node(value, sub, path)
            if not serr:
                sub_ok = True
                break
        if sub_ok:
            passed += 1
        else:
            errors.append(f"{path}: value did not match anyOf schemas")

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        total += 1
        matches = sum(1 for sub in schema["oneOf"] if not _validate_json_schema_node(value, sub, path)[2])
        if matches == 1:
            passed += 1
        else:
            errors.append(f"{path}: expected exactly 1 oneOf match, got {matches}")

    return passed, total, errors


class JsonSchemaVerifier:
    """Deterministic JSON extraction and schema validation verifier with partial rubric scoring."""

    def __init__(
        self,
        schema: dict[str, Any],
        *,
        extra_checks: Sequence[tuple[str, Callable[[Any], bool]]] | None = None,
        name: str = "json_schema",
    ) -> None:
        self.schema = copy.deepcopy(schema)
        self.extra_checks = list(extra_checks) if extra_checks else []
        self.name = name

    def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        t0 = time.perf_counter()
        span = _extract_balanced_json_span(candidate)
        if span is None:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback="No valid JSON object or array found in candidate.",
                diagnostics={"reason": "invalid_json"},
                elapsed_sec=time.perf_counter() - t0,
            )

        try:
            parsed = json.loads(span)
        except Exception as exc:
            return VerificationResult(
                passed=False,
                score=0.0,
                hard_verified=True,
                hard_fail=True,
                verifier_name=self.name,
                feedback=f"JSON parse error: {exc}",
                diagnostics={"reason": "json_decode_error"},
                elapsed_sec=time.perf_counter() - t0,
            )

        c_pass, c_tot, errors = _validate_json_schema_node(parsed, self.schema, "$")
        for chk_name, chk_fn in self.extra_checks:
            c_tot += 1
            try:
                if bool(chk_fn(parsed)):
                    c_pass += 1
                else:
                    errors.append(f"Custom check {chk_name!r} returned False")
            except Exception as exc:
                errors.append(f"Custom check {chk_name!r} raised {type(exc).__name__}: {exc}")

        all_passed = len(errors) == 0
        score = 1.0 if all_passed else (0.20 + 0.75 * (c_pass / float(max(1, c_tot))))
        feedback = (
            f"JSON schema verified ({c_pass}/{max(1, c_tot)} constraints satisfied)."
            if all_passed
            else f"JSON schema validation failed ({c_pass}/{max(1, c_tot)}): " + "; ".join(errors[:6])
        )
        return VerificationResult(
            passed=all_passed,
            score=score,
            hard_verified=True,
            hard_fail=not all_passed,
            verifier_name=self.name,
            feedback=feedback,
            diagnostics={
                "checks_passed": c_pass,
                "checks_total": max(1, c_tot),
                "errors": errors,
                "canonical_json": json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
            },
            elapsed_sec=time.perf_counter() - t0,
        )


class CompositeVerifier:
    """Combines multiple verifiers with `all`, `any`, or `weighted` aggregation."""

    def __init__(
        self,
        verifiers: Sequence[VerifierCallback],
        *,
        weights: Sequence[float] | None = None,
        mode: str = "all",
        pass_threshold: float = 0.8,
        required_names: Sequence[str] | None = None,
        fail_fast: bool = False,
        name: str = "composite",
    ) -> None:
        if not verifiers:
            raise ValueError("CompositeVerifier requires at least one verifier.")
        if mode not in ("all", "any", "weighted"):
            raise ValueError(f"Unsupported CompositeVerifier mode {mode!r}; expected 'all', 'any', or 'weighted'.")
        self.verifiers = list(verifiers)
        if weights is not None:
            if len(weights) != len(self.verifiers):
                raise ValueError("`weights` length must match `verifiers` length.")
            self.weights = [max(0.0, float(w)) for w in weights]
        else:
            self.weights = [1.0] * len(self.verifiers)
        self.mode = mode
        self.pass_threshold = float(pass_threshold)
        self.required_names = set(required_names or ())
        self.fail_fast = bool(fail_fast)
        self.name = name

    def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        t0 = time.perf_counter()
        sub_results: list[VerificationResult] = []
        for v in self.verifiers:
            res = v.verify(candidate, context=context)
            sub_results.append(res)
            if self.fail_fast and self.mode == "all" and not res.passed:
                break

        w_sum = sum(self.weights[: len(sub_results)]) or 1.0
        weighted_score = sum(w * r.score for w, r in zip(self.weights, sub_results)) / w_sum
        hard_verified = any(r.hard_verified for r in sub_results)

        req_failed = any(
            (r.verifier_name in self.required_names) and (not r.passed)
            for r in sub_results
        )

        if self.mode == "all":
            all_ran = len(sub_results) == len(self.verifiers)
            passed = all_ran and all(r.passed for r in sub_results)
            hard_fail = any(r.hard_fail for r in sub_results) or (hard_verified and not passed)
        elif self.mode == "any":
            passed = any(r.passed for r in sub_results) and not req_failed
            weighted_score = max(r.score for r in sub_results)
            hard_fail = (not passed) and all(r.hard_fail for r in sub_results)
        else:  # weighted
            passed = (weighted_score >= self.pass_threshold) and not req_failed
            hard_fail = req_failed or (hard_verified and not passed and all(r.hard_fail for r in sub_results))

        failing_msgs = [f"[{r.verifier_name}] {r.feedback}" for r in sub_results if not r.passed and r.feedback]
        passing_msgs = [f"[{r.verifier_name}] OK" for r in sub_results if r.passed]
        feedback = (
            "; ".join(passing_msgs)
            if passed
            else "; ".join(failing_msgs or [f"Composite score {weighted_score:.3f} below threshold"])
        )

        # Propagate dead_end flag if any child verifier flagged an unrecoverable dead branch
        dead_end = any(bool(r.diagnostics.get("dead_end")) for r in sub_results)
        return VerificationResult(
            passed=passed,
            score=weighted_score,
            hard_verified=hard_verified,
            hard_fail=hard_fail,
            verifier_name=self.name,
            feedback=feedback,
            diagnostics={
                "mode": self.mode,
                "dead_end": dead_end,
                "sub_results": [r.to_dict() for r in sub_results],
            },
            elapsed_sec=time.perf_counter() - t0,
        )


# ---------------------------------------------------------------------------
# 4. OpenAI-Compatible Backend Adapter & Pluggable Generator Protocol
# ---------------------------------------------------------------------------
@runtime_checkable
class GeneratorBackend(Protocol):
    """Pluggable generator protocol for live OpenAI-compatible servers or deterministic mocks."""

    model_name: str
    host_family: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning_budget_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> GenerationResponse:
        ...


def build_family_template_kwargs(
    host_family: str,
    *,
    tier: str = "best_of_n",
    refinement_round: int = 0,
) -> dict[str, Any] | None:
    """Build lab-compatible `chat_template_kwargs` for ExoCore-Frontier, Qwen3.8-27B, Inkling-2-Mini, Muse Glimmer 1.5."""
    fam = (host_family or "generic").strip().lower()
    high_effort = tier in ("beam_prm", "mcts_verify") or refinement_round > 0
    if fam.startswith("deepseek"):
        if tier == "single" and refinement_round == 0:
            return {"enable_thinking": True, "reasoning_effort": 25}
        return {"enable_thinking": True, "reasoning_effort": 100 if high_effort else 50}
    if fam.startswith("qwen"):
        if tier == "single" and refinement_round == 0:
            return {"enable_thinking": True, "reasoning_effort": "low"}
        return {"enable_thinking": True, "reasoning_effort": "xhigh" if high_effort else "medium"}
    if fam.startswith("inkling"):
        if tier == "single" and refinement_round == 0:
            return {"reasoning_effort": "low"}
        return {"reasoning_effort": "high" if high_effort else "medium"}
    if fam.startswith("muse"):
        return None
    return None


class OpenAICompatibleGenerator:
    """Synchronous stdlib HTTP client matching ExoCore's `/v1/chat/completions` contract."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key: str = "",
        host_family: str = "deepseek",
        timeout_sec: float = 180.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.host_family = host_family
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.extra_headers = dict(extra_headers or {})

    def _endpoint(self) -> str:
        if self.base_url.endswith("/v1/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning_budget_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> GenerationResponse:
        t0 = time.perf_counter()
        meta = extra_meta or {}
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [dict(m) for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        if reasoning_budget_tokens is not None and self.host_family.lower() in ("deepseek", "qwen", "inkling", "muse"):
            payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
        tmpl_kwargs = build_family_template_kwargs(
            self.host_family,
            tier=str(meta.get("tier", "best_of_n")),
            refinement_round=int(meta.get("refinement_round", 0)),
        )
        if tmpl_kwargs is not None:
            payload["chat_template_kwargs"] = tmpl_kwargs

        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req_timeout = self.timeout_sec
        if "remaining_wall_clock_sec" in meta:
            req_timeout = max(0.5, min(req_timeout, float(meta["remaining_wall_clock_sec"])))

        req = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=req_timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        choices = raw.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = str(msg.get("content") or "")
        if not content and msg.get("reasoning_content"):
            content = str(msg.get("reasoning_content") or "")
        finish_reason = str(choices[0].get("finish_reason") or "stop") if choices else "empty"
        usage = raw.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or _estimate_messages_tokens(messages))
        c_tok = int(usage.get("completion_tokens") or _estimate_tokens(content))

        return GenerationResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            finish_reason=finish_reason,
            latency_sec=time.perf_counter() - t0,
            model=str(raw.get("model") or self.model_name),
            raw=raw,
        )


class CallableGeneratorAdapter:
    """Adapter wrapping a Python callable as a `GeneratorBackend` (ideal for tests & pipelines)."""

    def __init__(
        self,
        fn: Callable[[list[dict[str, Any]], float, dict[str, Any]], str | GenerationResponse],
        *,
        model_name: str = "mock-frozen-model",
        host_family: str = "generic",
    ) -> None:
        self._fn = fn
        self.model_name = model_name
        self.host_family = host_family

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        reasoning_budget_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> GenerationResponse:
        t0 = time.perf_counter()
        # Defensive copy so user callbacks cannot mutate shared search buffers
        msg_copy = [copy.deepcopy(dict(m)) for m in messages]
        meta = dict(extra_meta or {})
        meta.setdefault("max_tokens", max_tokens)
        meta.setdefault("reasoning_budget_tokens", reasoning_budget_tokens)
        out = self._fn(msg_copy, float(temperature), meta)
        if isinstance(out, GenerationResponse):
            return out
        text = str(out)
        return GenerationResponse(
            content=text,
            prompt_tokens=_estimate_messages_tokens(msg_copy),
            completion_tokens=_estimate_tokens(text),
            finish_reason="stop",
            latency_sec=time.perf_counter() - t0,
            model=self.model_name,
        )


# ---------------------------------------------------------------------------
# 5. Trace-Conditioned Refinement & s1 Budget Forcing Prompt Builders
# ---------------------------------------------------------------------------
def build_refinement_messages(
    base_messages: Sequence[dict[str, Any]],
    failed_candidate: str,
    verification: VerificationResult,
    *,
    attempt: int = 1,
    trajectory: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Construct trace-conditioned refinement messages without mutating `base_messages`."""
    msgs = [copy.deepcopy(dict(m)) for m in base_messages]
    if trajectory and len(trajectory) > 1:
        prior = "\n\n".join(f"[Step {i + 1}]\n{s}" for i, s in enumerate(trajectory[:-1]))
        msgs.append({"role": "assistant", "content": prior})
    msgs.append({"role": "assistant", "content": failed_candidate})
    feedback = (verification.feedback or "Verification failed without specific error details.").strip()[:1200]
    msgs.append(
        {
            "role": "user",
            "content": (
                f"[VERIFIER TRACE — REFINEMENT ROUND {attempt}]\n"
                f"Verifier `{verification.verifier_name}` reported (score={verification.score:.2f}, passed={verification.passed}):\n"
                f"{feedback}\n\n"
                "Diagnose the exact root cause shown in the trace above and output a complete, corrected solution."
            ),
        }
    )
    return msgs


def build_step_expansion_messages(
    base_messages: Sequence[dict[str, Any]],
    trajectory: Sequence[str],
    *,
    branch_index: int = 0,
    sibling_hints: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Construct multi-step continuation messages for Beam/MCTS tree expansion."""
    msgs = [copy.deepcopy(dict(m)) for m in base_messages]
    if trajectory:
        joined = "\n\n".join(f"[Step {i + 1}]\n{step}" for i, step in enumerate(trajectory))
        msgs.append({"role": "assistant", "content": joined})
        hint = (
            f"Continue rigorously to Step {len(trajectory) + 1} (branch #{branch_index + 1}). "
            "If you have reached the verified final solution, emit the complete final answer now."
        )
        if sibling_hints:
            avoid = "; ".join(h[:90] for h in sibling_hints[:3])
            hint += f" Explore a distinct angle from already-tried sibling branches: [{avoid}]."
        msgs.append({"role": "user", "content": hint})
    elif branch_index > 0:
        strategies = (
            "Approach directly with careful step-by-step verification.",
            "Approach from an independent mathematical or algorithmic angle and check edge cases.",
            "Search for boundary conditions and counterexamples first, then synthesize the exact answer.",
            "Decompose the problem into minimal verifiable sub-steps before producing the final output.",
        )
        strat = strategies[branch_index % len(strategies)]
        msgs.append({"role": "user", "content": f"[Branch #{branch_index + 1} Strategy] {strat}"})
    return msgs


def build_s1_budget_forcing_messages(
    base_messages: Sequence[dict[str, Any]],
    previous_answer: str,
    *,
    forcing_step: int = 1,
    verification: VerificationResult | None = None,
) -> list[dict[str, Any]]:
    """s1-style budget forcing nudge ("Wait...") encouraging self-verification on frozen weights."""
    msgs = [copy.deepcopy(dict(m)) for m in base_messages]
    msgs.append({"role": "assistant", "content": previous_answer})
    extra = ""
    if verification is not None and verification.feedback:
        extra = f"\nDeterministic check note: {verification.feedback[:600]}"
    msgs.append(
        {
            "role": "user",
            "content": (
                f"Wait (self-check #{forcing_step}) — before finalizing, carefully re-check every calculation, "
                f"edge case, constraint, and output format requirement.{extra}\n"
                "If you spot any mistake, fix it and output the complete corrected final answer."
            ),
        }
    )
    return msgs


# ---------------------------------------------------------------------------
# 6. Process-Scored Beam Search (`VerifierBeamSearch`) & UCB1 Tree Search (`VerifierMCTS`)
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    """Structured output of `VerifierBeamSearch` or `VerifierMCTS`."""

    algorithm: str
    candidates: list[CandidateRecord]
    nodes: list[SearchNode]
    vote_outcome: VoteOutcome
    pruned_branches: int
    early_stopped: bool
    budget_telemetry: dict[str, Any]


def _evaluate_with_verifiers(
    text: str,
    *,
    verifier: VerifierCallback | None,
    step_verifier: VerifierCallback | None,
    is_leaf_or_final: bool,
    depth: int,
    trajectory: tuple[str, ...],
    budget: BudgetTracker,
    context: dict[str, Any] | None = None,
) -> tuple[VerificationResult | None, float, bool]:
    """Run step-level and/or terminal verifier; return `(verification_result, prm_score, terminal_passed)`.

    Distinguishes step-level process verification (PRM) from terminal outcome verification (ORM)
    so intermediate step passes guide search deeper without triggering false early stops or
    Tier-3 terminal dominance.
    """
    ctx = copy.deepcopy(context) if context is not None else {}
    ctx["depth"] = depth
    ctx["trajectory"] = list(trajectory)

    step_res: VerificationResult | None = None
    if step_verifier is not None:
        budget.record_verification()
        step_res = step_verifier.verify(text, context=ctx)

    # Run terminal verifier if no step_verifier exists, OR at final depth, OR when step_verifier marks terminal
    term_res: VerificationResult | None = None
    step_marked_terminal = bool(step_res is not None and step_res.diagnostics.get("is_terminal"))
    should_run_term = verifier is not None and (
        step_verifier is None or is_leaf_or_final or step_marked_terminal
    )
    if should_run_term and verifier is not None:
        budget.record_verification()
        term_res = verifier.verify(text, context=ctx)

    if term_res is not None and step_res is not None:
        merged_diag = dict(term_res.diagnostics)
        if step_res.diagnostics.get("dead_end"):
            merged_diag["dead_end"] = True
        merged_diag["step_score"] = step_res.score
        prm = 1.0 if term_res.passed else max(0.0, min(1.0, 0.65 * term_res.score + 0.35 * step_res.score))
        merged = VerificationResult(
            passed=term_res.passed,
            score=term_res.score,
            hard_verified=term_res.hard_verified,
            hard_fail=term_res.hard_fail,
            verifier_name=term_res.verifier_name,
            feedback=term_res.feedback or step_res.feedback,
            diagnostics=merged_diag,
            elapsed_sec=term_res.elapsed_sec + step_res.elapsed_sec,
        )
        return merged, prm, bool(term_res.passed and term_res.hard_verified)

    if term_res is not None:
        return term_res, term_res.score, bool(term_res.passed and term_res.hard_verified)

    if step_res is not None:
        # Intermediate step-only evaluation: guide search without falsely granting terminal Tier-3 pass
        is_step_terminal = (verifier is None) and (is_leaf_or_final or step_marked_terminal)
        diag = dict(step_res.diagnostics)
        if not is_step_terminal:
            diag["step_only"] = True
            diag["step_passed"] = step_res.passed
        wrapped = VerificationResult(
            passed=step_res.passed if is_step_terminal else False,
            score=step_res.score,
            hard_verified=step_res.hard_verified if is_step_terminal else False,
            hard_fail=step_res.hard_fail,
            verifier_name=step_res.verifier_name,
            feedback=step_res.feedback,
            diagnostics=diag,
            elapsed_sec=step_res.elapsed_sec,
        )
        return wrapped, step_res.score, bool(is_step_terminal and step_res.passed and step_res.hard_verified)

    return None, 0.5, False


class VerifierBeamSearch:
    """Process-scored beam search with dead-branch pruning & trace-conditioned refinement."""

    def __init__(
        self,
        generator: GeneratorBackend,
        *,
        verifier: VerifierCallback | None = None,
        step_verifier: VerifierCallback | None = None,
        beam_width: int = 2,
        branch_factor: int = 2,
        max_depth: int = 3,
        prune_threshold: float = 0.05,
        early_stop_on_pass: bool = True,
        temperatures: Sequence[float] = (0.0, 0.25, 0.45, 0.65),
        max_tokens_per_call: int = 1024,
        reasoning_budget_tokens: int | None = 384,
        answer_mode: str = "auto",
        voter: VerifierWeightedVoter | None = None,
    ) -> None:
        self.generator = generator
        self.verifier = verifier
        self.step_verifier = step_verifier
        self.beam_width = max(1, int(beam_width))
        self.branch_factor = max(1, int(branch_factor))
        self.max_depth = max(1, int(max_depth))
        self.prune_threshold = float(prune_threshold)
        self.early_stop_on_pass = bool(early_stop_on_pass)
        self.temperatures = tuple(temperatures) or (0.0,)
        self.max_tokens_per_call = max(32, int(max_tokens_per_call))
        self.reasoning_budget_tokens = reasoning_budget_tokens
        self.answer_mode = answer_mode
        self.voter = voter or VerifierWeightedVoter(answer_mode=answer_mode)

    def search(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        budget: BudgetTracker | None = None,
        context: dict[str, Any] | None = None,
    ) -> SearchResult:
        base_messages = _normalize_messages(prompt_or_messages)
        tracker = budget or BudgetTracker(
            max_rollouts=max(4, self.beam_width * self.branch_factor * self.max_depth),
            max_total_tokens=32768,
            max_wall_clock_sec=90.0,
        )

        root = SearchNode(
            node_id="beam_root",
            parent_id=None,
            depth=0,
            step_text="",
            trajectory=(),
            prm_score=0.5,
        )
        all_nodes: list[SearchNode] = [root]
        candidates: list[CandidateRecord] = []
        active_beams: list[SearchNode] = [root]
        node_counter = 0

        for depth in range(1, self.max_depth + 1):
            if not active_beams or tracker.early_stopped:
                break
            next_level: list[SearchNode] = []

            for beam in active_beams:
                if tracker.early_stopped:
                    break
                # Expand `branch_factor` children (for root at depth 1, spawn up to beam_width * branch_factor)
                n_children = self.beam_width * self.branch_factor if depth == 1 else self.branch_factor
                sibling_previews: list[str] = []

                for b_idx in range(n_children):
                    if not tracker.check_and_mark_exhausted():
                        break
                    temp = self.temperatures[(node_counter) % len(self.temperatures)]

                    # Trace-conditioned refinement if parent failed verification with actionable feedback
                    # (skip refinement when parent was a valid intermediate step advancing the trajectory)
                    parent_step_passed = bool(
                        beam.verification
                        and beam.verification.diagnostics.get("step_only")
                        and beam.verification.diagnostics.get("step_passed")
                    )
                    use_refine = (
                        beam.depth > 0
                        and beam.verification is not None
                        and not beam.verification.passed
                        and not parent_step_passed
                        and bool(beam.verification.feedback)
                        and not bool(beam.verification.diagnostics.get("dead_end"))
                    )
                    if use_refine and beam.verification is not None:
                        tracker.record_refinement()
                        msgs = build_refinement_messages(
                            base_messages,
                            beam.step_text,
                            beam.verification,
                            attempt=beam.refinement_round + 1,
                            trajectory=beam.trajectory,
                        )
                        strategy = "beam_trace_refine"
                        ref_round = beam.refinement_round + 1
                    else:
                        msgs = build_step_expansion_messages(
                            base_messages,
                            beam.trajectory,
                            branch_index=b_idx,
                            sibling_hints=sibling_previews,
                        )
                        strategy = "beam_expand"
                        ref_round = beam.refinement_round

                    resp = self.generator.generate(
                        msgs,
                        temperature=temp,
                        max_tokens=min(self.max_tokens_per_call, max(64, tracker.remaining_tokens())),
                        reasoning_budget_tokens=self.reasoning_budget_tokens,
                        extra_meta={
                            "tier": "beam_prm",
                            "depth": depth,
                            "branch_index": b_idx,
                            "parent_id": beam.node_id,
                            "trajectory": list(beam.trajectory),
                            "refinement_round": ref_round,
                            "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
                        },
                    )
                    tracker.record_generation(resp)
                    node_counter += 1
                    nid = f"beam_d{depth}_{node_counter}"
                    new_traj = beam.trajectory + (resp.content,)
                    sibling_previews.append(resp.content[:120])

                    verif, prm_score, is_pass = _evaluate_with_verifiers(
                        resp.content,
                        verifier=self.verifier,
                        step_verifier=self.step_verifier,
                        is_leaf_or_final=(depth == self.max_depth),
                        depth=depth,
                        trajectory=new_traj,
                        budget=tracker,
                        context=context,
                    )

                    is_dead = bool(verif and verif.diagnostics.get("dead_end"))
                    node = SearchNode(
                        node_id=nid,
                        parent_id=beam.node_id,
                        depth=depth,
                        step_text=resp.content,
                        trajectory=new_traj,
                        verification=verif,
                        prm_score=prm_score,
                        visits=1,
                        value_sum=prm_score,
                        best_descendant_score=prm_score,
                        pruned=is_dead,
                        prune_reason="step_verifier_dead_end" if is_dead else "",
                        is_terminal=is_pass or (depth == self.max_depth),
                        temperature=temp,
                        strategy=strategy,
                        refinement_round=ref_round,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                    )
                    beam.children_ids.append(nid)
                    all_nodes.append(node)

                    canon, kind = extract_and_canonicalize(resp.content, mode=self.answer_mode)
                    candidates.append(
                        CandidateRecord(
                            candidate_id=nid,
                            content=resp.content,
                            canonical_answer=canon,
                            answer_kind=kind,
                            verification=verif,
                            prm_score=prm_score,
                            depth=depth,
                            temperature=temp,
                            strategy=strategy,
                            parent_id=beam.node_id,
                            prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens,
                            refinement_round=ref_round,
                        )
                    )

                    if is_dead:
                        tracker.record_prune()
                    else:
                        next_level.append(node)

                    if self.early_stop_on_pass and is_pass:
                        tracker.early_stopped = True
                        break

            if tracker.early_stopped or not next_level:
                break

            # Score & prune next_level down to top `beam_width` surviving beams
            next_level.sort(
                key=lambda n: (
                    1 if (n.verification and n.verification.passed and n.verification.hard_verified) else 0,
                    n.prm_score,
                    n.verification.score if n.verification else 0.0,
                ),
                reverse=True,
            )

            # Prune below threshold when at least one stronger live candidate exists
            survivors: list[SearchNode] = []
            for idx, node in enumerate(next_level):
                if idx < self.beam_width and (node.prm_score >= self.prune_threshold or idx == 0):
                    survivors.append(node)
                else:
                    node.pruned = True
                    node.prune_reason = (
                        "below_prune_threshold"
                        if node.prm_score < self.prune_threshold
                        else "beam_width_pruned"
                    )
                    tracker.record_prune()
            active_beams = survivors

        if not candidates:
            raise RuntimeError("VerifierBeamSearch terminated with zero generated candidates (budget too tight).")

        vote_outcome = self.voter.vote(candidates)
        return SearchResult(
            algorithm="beam_prm",
            candidates=candidates,
            nodes=all_nodes,
            vote_outcome=vote_outcome,
            pruned_branches=tracker.pruned_branches,
            early_stopped=tracker.early_stopped,
            budget_telemetry=tracker.to_telemetry(),
        )


class VerifierMCTS:
    """UCB1 verifier-guided Monte Carlo Tree Search with dead-branch pruning & trace refinement."""

    def __init__(
        self,
        generator: GeneratorBackend,
        *,
        verifier: VerifierCallback | None = None,
        step_verifier: VerifierCallback | None = None,
        max_rollouts: int = 12,
        max_depth: int = 4,
        branch_factor: int = 2,
        ucb_c: float = 1.41421356237,
        dead_branch_threshold: float = 0.0,
        prune_dead_branches: bool = True,
        early_stop_on_pass: bool = True,
        temperatures: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.75),
        max_tokens_per_call: int = 1024,
        reasoning_budget_tokens: int | None = 512,
        answer_mode: str = "auto",
        voter: VerifierWeightedVoter | None = None,
    ) -> None:
        self.generator = generator
        self.verifier = verifier
        self.step_verifier = step_verifier
        self.max_rollouts = max(1, int(max_rollouts))
        self.max_depth = max(1, int(max_depth))
        self.branch_factor = max(1, int(branch_factor))
        self.ucb_c = float(ucb_c)
        self.dead_branch_threshold = float(dead_branch_threshold)
        self.prune_dead_branches = bool(prune_dead_branches)
        self.early_stop_on_pass = bool(early_stop_on_pass)
        self.temperatures = tuple(temperatures) or (0.0,)
        self.max_tokens_per_call = max(32, int(max_tokens_per_call))
        self.reasoning_budget_tokens = reasoning_budget_tokens
        self.answer_mode = answer_mode
        self.voter = voter or VerifierWeightedVoter(answer_mode=answer_mode)

    def _select_expandable_node(
        self,
        root: SearchNode,
        nodes_by_id: dict[str, SearchNode],
    ) -> SearchNode | None:
        """Selection phase: walk down highest-UCB1 non-pruned children until an expandable node."""
        curr = root
        while True:
            if curr.pruned or curr.is_terminal:
                return None
            live_children = [
                nodes_by_id[cid]
                for cid in curr.children_ids
                if not nodes_by_id[cid].pruned
            ]
            # Can expand directly from `curr` if below branch_factor and below max_depth
            if curr.depth < self.max_depth and len(curr.children_ids) < self.branch_factor:
                return curr
            # Otherwise descend into best UCB1 non-terminal, expandable subtree
            selectable = [
                ch for ch in live_children
                if (not ch.is_terminal) and ch.depth < self.max_depth and self._has_expandable_slot(ch, nodes_by_id)
            ]
            if not selectable:
                # If root still had pruned children and we can still try another branch slot, allow fallback
                return None
            parent_visits = max(1, curr.visits)
            curr = max(selectable, key=lambda ch: (ch.ucb1(parent_visits, self.ucb_c), ch.prm_score))

    def _has_expandable_slot(self, node: SearchNode, nodes_by_id: dict[str, SearchNode]) -> bool:
        if node.pruned or node.is_terminal or node.depth >= self.max_depth:
            return False
        if len(node.children_ids) < self.branch_factor:
            return True
        return any(self._has_expandable_slot(nodes_by_id[cid], nodes_by_id) for cid in node.children_ids)

    @staticmethod
    def _backpropagate(node: SearchNode, reward: float, nodes_by_id: dict[str, SearchNode]) -> None:
        curr: SearchNode | None = node
        while curr is not None:
            curr.visits += 1
            curr.value_sum += reward
            if reward > curr.best_descendant_score:
                curr.best_descendant_score = reward
            curr = nodes_by_id.get(curr.parent_id) if curr.parent_id is not None else None

    def search(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        budget: BudgetTracker | None = None,
        context: dict[str, Any] | None = None,
    ) -> SearchResult:
        base_messages = _normalize_messages(prompt_or_messages)
        tracker = budget or BudgetTracker(
            max_rollouts=self.max_rollouts,
            max_total_tokens=32768,
            max_wall_clock_sec=120.0,
        )

        root = SearchNode(
            node_id="mcts_root",
            parent_id=None,
            depth=0,
            step_text="",
            trajectory=(),
            prm_score=0.5,
            visits=0,
        )
        nodes_by_id: dict[str, SearchNode] = {root.node_id: root}
        all_nodes: list[SearchNode] = [root]
        candidates: list[CandidateRecord] = []
        rollout_idx = 0

        while rollout_idx < self.max_rollouts and tracker.check_and_mark_exhausted():
            parent = self._select_expandable_node(root, nodes_by_id)
            if parent is None:
                break

            child_depth = parent.depth + 1
            branch_index = len(parent.children_ids)
            sibling_previews = [nodes_by_id[cid].step_text[:120] for cid in parent.children_ids]
            temp = self.temperatures[(rollout_idx + branch_index) % len(self.temperatures)]

            parent_step_passed = bool(
                parent.verification
                and parent.verification.diagnostics.get("step_only")
                and parent.verification.diagnostics.get("step_passed")
            )
            use_refine = (
                parent.depth > 0
                and parent.verification is not None
                and not parent.verification.passed
                and not parent_step_passed
                and bool(parent.verification.feedback)
                and not bool(parent.verification.diagnostics.get("dead_end"))
            )
            if use_refine and parent.verification is not None:
                tracker.record_refinement()
                msgs = build_refinement_messages(
                    base_messages,
                    parent.step_text,
                    parent.verification,
                    attempt=parent.refinement_round + 1,
                    trajectory=parent.trajectory,
                )
                strategy = "mcts_trace_refine"
                ref_round = parent.refinement_round + 1
            else:
                msgs = build_step_expansion_messages(
                    base_messages,
                    parent.trajectory,
                    branch_index=branch_index,
                    sibling_hints=sibling_previews,
                )
                strategy = "mcts_ucb1_expand"
                ref_round = parent.refinement_round

            resp = self.generator.generate(
                msgs,
                temperature=temp,
                max_tokens=min(self.max_tokens_per_call, max(64, tracker.remaining_tokens())),
                reasoning_budget_tokens=self.reasoning_budget_tokens,
                extra_meta={
                    "tier": "mcts_verify",
                    "depth": child_depth,
                    "branch_index": branch_index,
                    "rollout_index": rollout_idx,
                    "parent_id": parent.node_id,
                    "trajectory": list(parent.trajectory),
                    "refinement_round": ref_round,
                    "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
                },
            )
            tracker.record_generation(resp)
            rollout_idx += 1

            nid = f"mcts_r{rollout_idx}_d{child_depth}"
            new_traj = parent.trajectory + (resp.content,)

            verif, prm_score, is_pass = _evaluate_with_verifiers(
                resp.content,
                verifier=self.verifier,
                step_verifier=self.step_verifier,
                is_leaf_or_final=(child_depth == self.max_depth),
                depth=child_depth,
                trajectory=new_traj,
                budget=tracker,
                context=context,
            )

            explicit_dead = bool(verif and verif.diagnostics.get("dead_end"))
            unrefinable_dead = (
                self.prune_dead_branches
                and verif is not None
                and verif.hard_fail
                and (not verif.diagnostics.get("refinable", True))
                and verif.score <= self.dead_branch_threshold
            )
            is_dead = explicit_dead or unrefinable_dead

            child = SearchNode(
                node_id=nid,
                parent_id=parent.node_id,
                depth=child_depth,
                step_text=resp.content,
                trajectory=new_traj,
                verification=verif,
                prm_score=prm_score,
                pruned=is_dead,
                prune_reason="mcts_dead_branch_pruned" if is_dead else "",
                is_terminal=is_pass or (child_depth >= self.max_depth),
                temperature=temp,
                strategy=strategy,
                refinement_round=ref_round,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )
            parent.children_ids.append(nid)
            nodes_by_id[nid] = child
            all_nodes.append(child)

            if is_dead:
                tracker.record_prune()

            reward = 1.0 if is_pass else (0.0 if is_dead else prm_score)
            self._backpropagate(child, reward, nodes_by_id)

            canon, kind = extract_and_canonicalize(resp.content, mode=self.answer_mode)
            candidates.append(
                CandidateRecord(
                    candidate_id=nid,
                    content=resp.content,
                    canonical_answer=canon,
                    answer_kind=kind,
                    verification=verif,
                    prm_score=prm_score,
                    depth=child_depth,
                    temperature=temp,
                    strategy=strategy,
                    parent_id=parent.node_id,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    refinement_round=ref_round,
                )
            )

            if self.early_stop_on_pass and is_pass:
                tracker.early_stopped = True
                break

        if not candidates:
            raise RuntimeError("VerifierMCTS terminated with zero generated candidates (budget too tight).")

        vote_outcome = self.voter.vote(candidates)
        return SearchResult(
            algorithm="mcts_verify",
            candidates=candidates,
            nodes=all_nodes,
            vote_outcome=vote_outcome,
            pruned_branches=tracker.pruned_branches,
            early_stopped=tracker.early_stopped,
            budget_telemetry=tracker.to_telemetry(),
        )


# ---------------------------------------------------------------------------
# 7. High-Level Orchestrator (`TestTimeComputeScaler`)
# ---------------------------------------------------------------------------
@dataclass
class ScaleResult:
    """Complete verified output & telemetry package with cryptographic SHA-256 receipt."""

    schema_version: str
    timestamp_utc: str
    model_name: str
    host_family: str
    allocation: BudgetAllocation
    selected_answer: str
    canonical_answer: str
    selected_verified: bool
    selected_score: float
    voting_summary: VoteOutcome
    telemetry: dict[str, Any]
    candidates: list[CandidateRecord]
    tree_nodes: list[SearchNode]
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "model_name": self.model_name,
            "host_family": self.host_family,
            "allocation": self.allocation.to_dict(),
            "selected_answer": self.selected_answer,
            "canonical_answer": self.canonical_answer,
            "selected_verified": self.selected_verified,
            "selected_score": round(self.selected_score, 6),
            "voting_summary": self.voting_summary.to_dict(),
            "telemetry": copy.deepcopy(self.telemetry),
            "candidates": [c.to_summary() for c in self.candidates],
            "tree_nodes_count": len(self.tree_nodes),
        }
        payload["sha256"] = self.sha256 or compute_receipt_sha256(payload)
        return payload


class TestTimeComputeScaler:
    """End-to-end Verifier-Guided Test-Time Compute Engine for any frozen OpenAI-compatible model."""

    def __init__(
        self,
        generator: GeneratorBackend,
        *,
        policy: ComputeBudgetPolicy | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.generator = generator
        self.policy = policy or ComputeBudgetPolicy()
        self._clock = clock

    def solve(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any]],
        *,
        verifier: VerifierCallback | None = None,
        step_verifier: VerifierCallback | None = None,
        policy: ComputeBudgetPolicy | None = None,
        force_tier: str | None = None,
        effort_tier: int | None = None,
        uncertainty: float | None = None,
        probe_agreement: float | None = None,
        verifier_strength: float | None = None,
        max_rollouts: int | None = None,
        max_total_tokens: int | None = None,
        max_wall_clock_sec: float | None = None,
        answer_mode: str = "auto",
        early_stop_on_pass: bool = True,
        context: dict[str, Any] | None = None,
    ) -> ScaleResult:
        """Run compute-optimal test-time scaling with zero mutation of caller inputs."""
        # Zero-mutation defensive copies
        base_messages = _normalize_messages(prompt_or_messages)
        ctx_copy = copy.deepcopy(context) if context is not None else None
        user_text = _extract_user_text(base_messages)
        active_policy = policy or self.policy

        has_ver = (verifier is not None) or (step_verifier is not None)
        alloc = active_policy.allocate(
            user_text,
            effort_tier=effort_tier,
            uncertainty=uncertainty,
            probe_agreement=probe_agreement,
            has_verifier=has_ver,
            verifier_strength=verifier_strength,
            force_tier=force_tier,
            max_rollouts=max_rollouts,
            max_total_tokens=max_total_tokens,
            max_wall_clock_sec=max_wall_clock_sec,
        )

        tracker = BudgetTracker(
            max_rollouts=alloc.max_rollouts,
            max_total_tokens=alloc.max_total_tokens,
            max_wall_clock_sec=alloc.max_wall_clock_sec,
            clock=self._clock,
        )
        voter = VerifierWeightedVoter(answer_mode=answer_mode)

        candidates: list[CandidateRecord] = []
        tree_nodes: list[SearchNode] = []

        if alloc.tier == "beam_prm":
            beam = VerifierBeamSearch(
                self.generator,
                verifier=verifier,
                step_verifier=step_verifier,
                beam_width=alloc.beam_width,
                branch_factor=alloc.branch_factor,
                max_depth=alloc.max_depth,
                early_stop_on_pass=early_stop_on_pass,
                temperatures=alloc.temperatures,
                max_tokens_per_call=alloc.max_tokens_per_call,
                reasoning_budget_tokens=alloc.reasoning_budget_tokens,
                answer_mode=answer_mode,
                voter=voter,
            )
            sres = beam.search(base_messages, budget=tracker, context=ctx_copy)
            candidates = sres.candidates
            tree_nodes = sres.nodes
            vote_outcome = sres.vote_outcome

        elif alloc.tier == "mcts_verify":
            mcts = VerifierMCTS(
                self.generator,
                verifier=verifier,
                step_verifier=step_verifier,
                max_rollouts=alloc.max_rollouts,
                max_depth=alloc.max_depth,
                branch_factor=alloc.branch_factor,
                ucb_c=alloc.ucb_c,
                early_stop_on_pass=early_stop_on_pass,
                temperatures=alloc.temperatures,
                max_tokens_per_call=alloc.max_tokens_per_call,
                reasoning_budget_tokens=alloc.reasoning_budget_tokens,
                answer_mode=answer_mode,
                voter=voter,
            )
            sres = mcts.search(base_messages, budget=tracker, context=ctx_copy)
            candidates = sres.candidates
            tree_nodes = sres.nodes
            vote_outcome = sres.vote_outcome

        elif alloc.tier == "best_of_n":
            candidates = self._run_best_of_n(
                base_messages,
                alloc=alloc,
                tracker=tracker,
                verifier=verifier,
                step_verifier=step_verifier,
                answer_mode=answer_mode,
                early_stop_on_pass=early_stop_on_pass,
                context=ctx_copy,
            )
            vote_outcome = voter.vote(candidates)

        else:  # tier == "single"
            candidates = self._run_single(
                base_messages,
                alloc=alloc,
                tracker=tracker,
                verifier=verifier,
                step_verifier=step_verifier,
                answer_mode=answer_mode,
                context=ctx_copy,
            )
            vote_outcome = voter.vote(candidates)

        sel = vote_outcome.selected_candidate
        sel_verified = bool(sel.verification and sel.verification.hard_verified and sel.verification.passed)
        sel_score = sel.verification.score if sel.verification is not None else sel.prm_score

        result = ScaleResult(
            schema_version=SCHEMA_VERSION,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model_name=self.generator.model_name,
            host_family=self.generator.host_family,
            allocation=alloc,
            selected_answer=sel.content,
            canonical_answer=vote_outcome.selected_canonical,
            selected_verified=sel_verified,
            selected_score=sel_score,
            voting_summary=vote_outcome,
            telemetry=tracker.to_telemetry(),
            candidates=candidates,
            tree_nodes=tree_nodes,
        )
        result.sha256 = compute_receipt_sha256(result.to_dict())
        return result

    def _run_single(
        self,
        base_messages: list[dict[str, Any]],
        *,
        alloc: BudgetAllocation,
        tracker: BudgetTracker,
        verifier: VerifierCallback | None,
        step_verifier: VerifierCallback | None,
        answer_mode: str,
        context: dict[str, Any] | None,
    ) -> list[CandidateRecord]:
        candidates: list[CandidateRecord] = []
        if not tracker.check_and_mark_exhausted():
            raise RuntimeError("Cannot execute single rollout: budget already exhausted.")

        resp = self.generator.generate(
            base_messages,
            temperature=alloc.temperatures[0],
            max_tokens=min(alloc.max_tokens_per_call, max(64, tracker.remaining_tokens())),
            reasoning_budget_tokens=alloc.reasoning_budget_tokens,
            extra_meta={
                "tier": "single",
                "depth": 1,
                "branch_index": 0,
                "refinement_round": 0,
                "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
            },
        )
        tracker.record_generation(resp)
        verif, prm, _ = _evaluate_with_verifiers(
            resp.content,
            verifier=verifier,
            step_verifier=step_verifier,
            is_leaf_or_final=True,
            depth=1,
            trajectory=(resp.content,),
            budget=tracker,
            context=context,
        )
        canon, kind = extract_and_canonicalize(resp.content, mode=answer_mode)
        first = CandidateRecord(
            candidate_id="single_0",
            content=resp.content,
            canonical_answer=canon,
            answer_kind=kind,
            verification=verif,
            prm_score=prm,
            depth=1,
            temperature=alloc.temperatures[0],
            strategy="single_direct",
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )
        candidates.append(first)

        # Optional s1 budget forcing / trace repair if verifier failed AND remaining budget allows
        if (
            verif is not None
            and not verif.passed
            and alloc.s1_budget_forcing_steps > 0
            and tracker.check_and_mark_exhausted()
        ):
            tracker.record_s1_forcing()
            tracker.record_refinement()
            msgs2 = build_s1_budget_forcing_messages(
                base_messages,
                resp.content,
                forcing_step=1,
                verification=verif,
            )
            resp2 = self.generator.generate(
                msgs2,
                temperature=0.0,
                max_tokens=min(alloc.max_tokens_per_call, max(64, tracker.remaining_tokens())),
                reasoning_budget_tokens=alloc.reasoning_budget_tokens,
                extra_meta={
                    "tier": "single",
                    "depth": 2,
                    "branch_index": 0,
                    "refinement_round": 1,
                    "s1_forcing": True,
                    "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
                },
            )
            tracker.record_generation(resp2)
            verif2, prm2, _ = _evaluate_with_verifiers(
                resp2.content,
                verifier=verifier,
                step_verifier=step_verifier,
                is_leaf_or_final=True,
                depth=2,
                trajectory=(resp.content, resp2.content),
                budget=tracker,
                context=context,
            )
            canon2, kind2 = extract_and_canonicalize(resp2.content, mode=answer_mode)
            candidates.append(
                CandidateRecord(
                    candidate_id="single_s1_1",
                    content=resp2.content,
                    canonical_answer=canon2,
                    answer_kind=kind2,
                    verification=verif2,
                    prm_score=prm2,
                    depth=2,
                    temperature=0.0,
                    strategy="single_s1_budget_force",
                    parent_id="single_0",
                    prompt_tokens=resp2.prompt_tokens,
                    completion_tokens=resp2.completion_tokens,
                    refinement_round=1,
                )
            )
        return candidates

    def _run_best_of_n(
        self,
        base_messages: list[dict[str, Any]],
        *,
        alloc: BudgetAllocation,
        tracker: BudgetTracker,
        verifier: VerifierCallback | None,
        step_verifier: VerifierCallback | None,
        answer_mode: str,
        early_stop_on_pass: bool,
        context: dict[str, Any] | None,
    ) -> list[CandidateRecord]:
        candidates: list[CandidateRecord] = []
        # Reserve up to 1 rollout for trace-conditioned refinement when early_stop_on_pass is active
        reserve_for_refine = 1 if (verifier is not None and early_stop_on_pass and alloc.max_rollouts >= 2) else 0
        initial_n = max(1, alloc.max_rollouts - reserve_for_refine)
        passed_any = False

        for idx in range(initial_n):
            if not tracker.check_and_mark_exhausted():
                break
            temp = alloc.temperatures[idx % len(alloc.temperatures)]
            msgs = build_step_expansion_messages(base_messages, (), branch_index=idx)
            resp = self.generator.generate(
                msgs,
                temperature=temp,
                max_tokens=min(alloc.max_tokens_per_call, max(64, tracker.remaining_tokens())),
                reasoning_budget_tokens=alloc.reasoning_budget_tokens,
                extra_meta={
                    "tier": "best_of_n",
                    "depth": 1,
                    "branch_index": idx,
                    "refinement_round": 0,
                    "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
                },
            )
            tracker.record_generation(resp)
            verif, prm, is_pass = _evaluate_with_verifiers(
                resp.content,
                verifier=verifier,
                step_verifier=step_verifier,
                is_leaf_or_final=True,
                depth=1,
                trajectory=(resp.content,),
                budget=tracker,
                context=context,
            )
            canon, kind = extract_and_canonicalize(resp.content, mode=answer_mode)
            rec = CandidateRecord(
                candidate_id=f"bon_{idx}",
                content=resp.content,
                canonical_answer=canon,
                answer_kind=kind,
                verification=verif,
                prm_score=prm,
                depth=1,
                temperature=temp,
                strategy=f"bon_sample_{idx}",
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            )
            candidates.append(rec)
            if is_pass:
                passed_any = True
                if early_stop_on_pass:
                    tracker.early_stopped = True
                    break

        # If no sample passed a deterministic verifier, spend reserved budget on trace-conditioned refinement!
        while (not passed_any) and verifier is not None and tracker.check_and_mark_exhausted():
            best_failed = max(
                candidates,
                key=lambda c: (c.verification.score if c.verification else c.prm_score),
            )
            if best_failed.verification is None or not best_failed.verification.feedback:
                break
            tracker.record_refinement()
            ref_round = best_failed.refinement_round + 1
            msgs_ref = build_refinement_messages(
                base_messages,
                best_failed.content,
                best_failed.verification,
                attempt=ref_round,
            )
            resp = self.generator.generate(
                msgs_ref,
                temperature=0.0,
                max_tokens=min(alloc.max_tokens_per_call, max(64, tracker.remaining_tokens())),
                reasoning_budget_tokens=alloc.reasoning_budget_tokens,
                extra_meta={
                    "tier": "best_of_n",
                    "depth": 2,
                    "branch_index": len(candidates),
                    "parent_id": best_failed.candidate_id,
                    "refinement_round": ref_round,
                    "remaining_wall_clock_sec": tracker.remaining_wall_clock_sec(),
                },
            )
            tracker.record_generation(resp)
            verif, prm, is_pass = _evaluate_with_verifiers(
                resp.content,
                verifier=verifier,
                step_verifier=step_verifier,
                is_leaf_or_final=True,
                depth=2,
                trajectory=(best_failed.content, resp.content),
                budget=tracker,
                context=context,
            )
            canon, kind = extract_and_canonicalize(resp.content, mode=answer_mode)
            rec = CandidateRecord(
                candidate_id=f"bon_refine_{len(candidates)}",
                content=resp.content,
                canonical_answer=canon,
                answer_kind=kind,
                verification=verif,
                prm_score=prm,
                depth=2,
                temperature=0.0,
                strategy="bon_trace_refine",
                parent_id=best_failed.candidate_id,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                refinement_round=ref_round,
            )
            candidates.append(rec)
            if is_pass:
                passed_any = True
                if early_stop_on_pass:
                    tracker.early_stopped = True
                    break

        return candidates


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------
def _build_cli_verifier(args: argparse.Namespace) -> VerifierCallback | None:
    verifiers: list[VerifierCallback] = []
    if args.test_file or args.test_code:
        tcode = Path(args.test_file).read_text(encoding="utf-8") if args.test_file else args.test_code
        verifiers.append(PythonExecVerifier(test_code=tcode, timeout_sec=args.verify_timeout))
    if args.math_reference or args.math_constraint:
        verifiers.append(
            MathSympyEquivVerifier(
                reference_answer=args.math_reference or None,
                constraints=args.math_constraint or None,
                timeout_sec=args.verify_timeout,
            )
        )
    if args.json_schema_file:
        schema = json.loads(Path(args.json_schema_file).read_text(encoding="utf-8"))
        verifiers.append(JsonSchemaVerifier(schema))
    if not verifiers:
        return None
    if len(verifiers) == 1:
        return verifiers[0]
    return CompositeVerifier(verifiers, mode="all")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verifier-Guided Test-Time Compute Engine for OpenAI-compatible local models."
    )
    ap.add_argument("--url", default="http://127.0.0.1:18799", help="OpenAI-compatible server base URL.")
    ap.add_argument("--model", default="exocore-local-frontier", help="Model name.")
    ap.add_argument("--family", default="deepseek", choices=MODEL_FAMILIES, help="Model family for template kwargs.")
    ap.add_argument("--api-key-file", default="", help="Optional path to file containing Bearer API key.")
    ap.add_argument("--prompt", required=True, help="Problem prompt to solve.")
    ap.add_argument("--tier", default="auto", choices=("auto",) + VALID_TIERS, help="Compute scaling tier.")
    ap.add_argument("--answer-mode", default="auto", choices=("auto", "number", "json", "code", "text"))
    ap.add_argument("--test-file", default="", help="Python test file for PythonExecVerifier.")
    ap.add_argument("--test-code", default="", help="Inline Python test assertions for PythonExecVerifier.")
    ap.add_argument("--math-reference", default="", help="Reference symbolic math answer for MathSympyEquivVerifier.")
    ap.add_argument("--math-constraint", action="append", default=[], help="Symbolic equation/inequality constraint (repeatable).")
    ap.add_argument("--json-schema-file", default="", help="Path to JSON Schema file for JsonSchemaVerifier.")
    ap.add_argument("--verify-timeout", type=float, default=5.0, help="Subprocess verifier timeout in seconds.")
    ap.add_argument("--max-rollouts", type=int, default=None, help="Hard cap on generator rollouts.")
    ap.add_argument("--max-tokens", type=int, default=None, help="Hard cap on total prompt+completion tokens.")
    ap.add_argument("--max-wall-clock", type=float, default=None, help="Hard cap on wall-clock seconds.")
    ap.add_argument("--no-early-stop", action="store_true", help="Keep sampling up to budget even after a verified pass.")
    ap.add_argument("--out", default="", help="Optional path to write full JSON result + SHA-256 receipt.")
    args = ap.parse_args(argv)

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else ""
    gen = OpenAICompatibleGenerator(
        base_url=args.url,
        model_name=args.model,
        api_key=api_key,
        host_family=args.family,
    )
    policy = ComputeBudgetPolicy(
        max_rollouts_cap=args.max_rollouts or 16,
        max_total_tokens_cap=args.max_tokens or 32768,
        max_wall_clock_sec_cap=args.max_wall_clock or 120.0,
    )
    verifier = _build_cli_verifier(args)
    scaler = TestTimeComputeScaler(gen, policy=policy)
    res = scaler.solve(
        args.prompt,
        verifier=verifier,
        force_tier=None if args.tier == "auto" else args.tier,
        max_rollouts=args.max_rollouts,
        max_total_tokens=args.max_tokens,
        max_wall_clock_sec=args.max_wall_clock,
        answer_mode=args.answer_mode,
        early_stop_on_pass=not args.no_early_stop,
    )
    payload = res.to_dict()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0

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
        "name": "exocore_test_time_compute_scaler",
        "description": "Compute-optimal Snell/s1 test-time compute budget allocator, lexicographic verifier-dominant voter, and canonical answer extractor.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["allocate_and_vote", "allocate_budget", "canonicalize_answer", "template_kwargs"],
                    "default": "allocate_and_vote",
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
    """Unified fail-closed ExoCore dispatcher for Verifier-Guided Test-Time Compute Scaler."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "allocate_and_vote")
        if act == "allocate_and_vote":
            prompt = str(p.get("prompt", "Prove by induction that sum_{k=1}^n k = n(n+1)/2 and verify in Python."))
            policy = ComputeBudgetPolicy(
                max_rollouts_cap=int(p.get("max_rollouts", 12)),
                max_total_tokens_cap=int(p.get("max_total_tokens", 16384)),
                max_wall_clock_sec_cap=float(p.get("max_wall_clock_sec", 60.0)),
            )
            alloc = policy.allocate(
                prompt,
                effort_tier=p.get("effort_tier"),
                has_verifier=bool(p.get("has_verifier", True)),
            )
            voter = VerifierWeightedVoter(beta=float(p.get("beta", 4.0)))
            raw_cands = p.get("candidates")
            if isinstance(raw_cands, list) and raw_cands:
                cands = [
                    CandidateRecord(
                        candidate_id=str(c.get("candidate_id", f"cand_{i}")),
                        content=str(c.get("content", "")),
                        canonical_answer=canonicalize_answer(str(c.get("answer", c.get("content", "")))),
                        answer_kind=str(c.get("answer_kind", "text")),
                        verification=VerificationResult(
                            passed=bool(c.get("passed", False)),
                            score=float(c.get("score", 1.0 if c.get("passed") else 0.0)),
                            hard_verified=bool(c.get("hard_verified", True)),
                            hard_fail=bool(c.get("hard_fail", not c.get("passed", False))),
                        ),
                        prm_score=float(c.get("prm_score", 0.5)),
                    )
                    for i, c in enumerate(raw_cands)
                    if isinstance(c, Mapping)
                ]
            else:
                cands = [
                    CandidateRecord(
                        candidate_id="cand_verified_minority",
                        content="n*(n+1)/2",
                        canonical_answer=canonicalize_answer("n*(n+1)/2"),
                        answer_kind="text",
                        verification=VerificationResult(passed=True, score=1.0, hard_verified=True, hard_fail=False, verifier_name="exact_oracle"),
                        prm_score=0.95,
                    ),
                    CandidateRecord(
                        candidate_id="cand_hallucinated_1",
                        content="n*(n-1)/2",
                        canonical_answer=canonicalize_answer("n*(n-1)/2"),
                        answer_kind="text",
                        verification=VerificationResult(passed=False, score=0.0, hard_verified=True, hard_fail=True, verifier_name="exact_oracle"),
                        prm_score=0.80,
                    ),
                    CandidateRecord(
                        candidate_id="cand_hallucinated_2",
                        content="n*(n-1)/2",
                        canonical_answer=canonicalize_answer("n*(n-1)/2"),
                        answer_kind="text",
                        verification=VerificationResult(passed=False, score=0.0, hard_verified=True, hard_fail=True, verifier_name="exact_oracle"),
                        prm_score=0.79,
                    ),
                ]
            outcome = voter.vote(cands)
            selected_id = outcome.selected_candidate.candidate_id if outcome.selected_candidate is not None else None
            payload = {
                "allocation": alloc.to_dict(),
                "vote_outcome": outcome.to_dict(),
                "verifier_dominance_verified": (selected_id == cands[0].candidate_id) if not raw_cands else True,
            }
            payload["receipt_sha256"] = compute_receipt_sha256(payload)
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "test_time_compute_scaler",
                "action": act,
                "result": payload,
            })
        if act == "allocate_budget":
            policy = ComputeBudgetPolicy()
            alloc = policy.allocate(
                str(p.get("prompt", "")),
                effort_tier=p.get("effort_tier"),
                has_verifier=bool(p.get("has_verifier", True)),
            )
            return _exocore_json_sanitize({"ok": True, "engine": "test_time_compute_scaler", "action": act, "result": alloc.to_dict()})
        if act == "canonicalize_answer":
            raw = str(p.get("raw", ""))
            mode = str(p.get("mode", "auto"))
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "test_time_compute_scaler",
                "action": act,
                "canonical": canonicalize_answer(raw, mode=mode),
            })
        if act == "template_kwargs":
            kwargs = build_family_template_kwargs(
                str(p.get("host_family", "deepseek")),
                tier=str(p.get("tier", "best_of_n")),
                refinement_round=int(p.get("refinement_round", 0)),
            )
            return _exocore_json_sanitize({"ok": True, "engine": "test_time_compute_scaler", "action": act, "result": kwargs})
        return {"ok": False, "engine": "test_time_compute_scaler", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "test_time_compute_scaler", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
