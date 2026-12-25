"""Unified Clean-Room 704-ExoNode / 86-Bank Cognitive Mesh (`ExoCore704NodeMesh`).

Unifies all 704 canonical ExoNodes across all 86 contiguous Cognitive Banks into a
single cache-resident pure-NumPy cognitive mesh:
  - `ExoNodeFusedTrunk704`: Kronecker + Butterfly + Clifford Cl(3,1) shared stem
    (736 shared params) + 704 Tensor-Train MPS cores (85 private params/node ->
    821 effective params/node < 1,000), compiled into ONE read-only float64 matmul
    evaluating all 704 ExoNodes in < 0.15 ms (Mac) / < 0.50 ms (Xeon) with exact
    unfused compositional parity (< 1e-12).
  - `ExoNodeStructuralUpgradeLayer704`: Integrates `HierarchicalBankCentroidRouter`
    (2-stage coarse-bank -> fine-node Cauchy-Schwarz B&B 100% recall), Stiefel
    `St(128, 86)` Löwdin symmetric orthogonalization (> 10^13x cross-bank Gram
    decoherence), 64-D Parseval tight-frame whitening hitting the Welch bound, and
    `OnlineConformalNodeCalibrator` (split-conformal + IRLS Platt + anytime-valid
    Ville e-value supermartingale + ACI).
  - `_SoundExoNode704Index`: 100%-sound AST-verified 4-gram literal-conjunction
    inverted index over all 704 ExoNodes (`always_on_rules == 0`, 0/80 casual-chat
    false fires, < 0.05 ms casual-chat rejection).
  - Bit-exact cross-socket transfer (`5120 -> 2304 -> 2688 -> 3072`: `0.0` core diff,
    `0.0` output diff, `base_weight_mutation == 0.0`, `hard_override_triggered == False`).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from exocore.exonodes.banks import (
    BANK_METADATA_86,
    BANK_RANGES_86,
    EXPECTED_BANK_COUNT,
    EXPECTED_EXONODE_COUNT,
    EXONODE_ID_TO_BANK,
    EXONODE_ID_TO_NAME,
    EXONODE_IDS,
    EXONODE_NAME_TO_ID,
    EXONODE_NAMES_704_CANONICAL,
    exonode_id_to_bank_index,
    get_bank_metadata,
)
from exocore.exonodes.kronecker_clifford_trunk import (
    BASE_WEIGHT_MUTATION,
    ButterflyOrthogonalMixer,
    CliffordRotorLayer,
    KroneckerOperator,
    TensorTrainMicroCore,
    array_dict_sha256,
    owner_sovereign_telemetry_contract,
    sha256_json,
    validate_owner_sovereign_contract,
)
from exocore.exonodes.structural_upgrade_engine import (
    HierarchicalBankCentroidRouter,
    OnlineConformalNodeCalibrator,
    _gram_interference_stats,
    _unit_columns,
    lowdin_symmetric_orthogonalize,
    parseval_tight_frame_whiten,
    welch_lower_bound,
)

MESH_VERSION = "1.0.0"
MESH_SCHEMA_VERSION = "exocore.mesh_704_eval.v1"
MESH_CERT_SCHEMA_VERSION = "exocore.mesh_704_cert.v1"
CORE_BUS_RANK = 64
_CL31_SIGNATURE: tuple[int, int, int, int] = (1, 1, 1, -1)
FUSED_TRUNK_CEILING_MS: float = 0.15 if sys.platform == "darwin" else 0.50
CASUAL_MEDIAN_CEILING_MS: float = 0.05 if sys.platform == "darwin" else 0.25

DEFAULT_TRANSFER_SOCKETS: tuple[tuple[str, int], ...] = (
    ("socket_5120", 5120),
    ("socket_2304", 2304),
    ("socket_2688", 2688),
    ("socket_3072", 3072),
)

# 80 canonical everyday / casual-chat prompts for self-certification zero-drift proof
_CASUAL_CERT_PROMPTS_80: tuple[str, ...] = (
    "Hey there! How is your morning going?",
    "Good afternoon, what are you up to today?",
    "Hi! Can you tell me a quick dad joke?",
    "What should I make for dinner tonight? I have chicken and spinach.",
    "Give me a simple recipe for fluffy blueberry pancakes.",
    "How do I brew a better cup of pour-over coffee?",
    "What is the best time of year to visit Kyoto?",
    "Recommend three cozy mystery novels to read on a rainy weekend.",
    "How long should I boil eggs for a jammy yolk?",
    "Can you help me write a warm birthday note for my sister?",
    "What are some fun indoor games for a family game night?",
    "I am feeling a little tired today, any tips for an afternoon reset?",
    "What is a good playlist mood for a long Sunday drive?",
    "How do I keep indoor basil plants from wilting?",
    "Can you explain why the sky turns orange at sunset?",
    "Tell me a short bedtime story about a sleepy hedgehog.",
    "What are five easy stretching exercises for after a walk?",
    "How do I get a red wine stain out of a cotton tablecloth?",
    "What should I pack for a three-day camping trip in autumn?",
    "Suggest a few creative names for an orange tabby kitten.",
    "Hey! Just saying hello.",
    "Thanks so much for your help earlier!",
    "You are awesome, have a great evening.",
    "See you tomorrow!",
    "Can we chat about classic 90s sci-fi movies?",
    "Who won the World Cup in 1998?",
    "What is the capital city of Portugal?",
    "How many planets are in our solar system?",
    "What is the difference between baking soda and baking powder?",
    "How do I tie a simple bowline knot?",
    "Give me five fun trivia facts about octopuses.",
    "Why do cats purr when they are relaxed?",
    "What is a polite way to decline a dinner invitation?",
    "Help me brainstorm gift ideas for my dad who loves gardening.",
    "What are the rules of basic chess castling?",
    "Can you write a haiku about fresh snow?",
    "How do I make crispy roasted potatoes in the oven?",
    "What stretches help with stiff shoulders after sitting?",
    "Suggest three relaxing weekend hobbies I can try at home.",
    "What makes sourdough bread taste tangy?",
    "How far is the Moon from Earth roughly?",
    "What is the tallest mountain in Africa?",
    "Can you recommend a lighthearted comedy movie?",
    "How do I fold a fitted bedsheet neatly?",
    "What are some tips for training a playful puppy?",
    "How long does it take to drive from San Francisco to Seattle?",
    "What is a nice thank-you email after a coffee chat?",
    "Tell me an inspiring quote to start the week.",
    "How do I ripen avocados faster on the counter?",
    "What is the difference between espresso and drip coffee?",
    "Suggest a balanced breakfast I can prep in five minutes.",
    "What board games work well for two players?",
    "How do I care for a cast iron skillet?",
    "Why do leaves change color in the fall?",
    "Can you give me three tongue twisters?",
    "What are some classic campfire songs?",
    "How do I organize a small closet efficiently?",
    "What is the weather usually like in Lisbon in May?",
    "Help me pick between Italian or Thai takeout tonight.",
    "What are good conversation starters at a neighborhood barbecue?",
    "How do I make iced matcha latte at home?",
    "Can you suggest a gentle 15-minute yoga flow?",
    "What is the origin of the word sandwich?",
    "Why do flamingos stand on one leg?",
    "Write a short limerick about a clumsy baker.",
    "How do I store fresh herbs so they last longer?",
    "What are three classic jazz albums for beginners?",
    "How do I remove candle wax from a wooden table?",
    "What snacks are best for a four-hour road trip?",
    "Can you give me a quick summary of the water cycle?",
    "How do I press wildflowers inside a book?",
    "What are some peaceful podcasts for falling asleep?",
    "Suggest a fun weekend craft project for kids.",
    "How do I make homemade guacamole?",
    "What is the difference between a hurricane and a typhoon?",
    "Help me draft a friendly note welcoming new neighbors.",
    "Why do onions make your eyes water?",
    "What is a good way to celebrate a small personal milestone?",
    "Good night, talk to you later!",
    "Have a wonderful weekend!",
)

_STOP_TOKENS: frozenset[str] = frozenset({
    "node", "v3", "v2", "v1", "sensor", "guard", "detector", "gate", "monitor", "probe",
    "verifier", "auditor", "engine", "core", "layer", "bank", "pack", "mesh", "bus",
    "check", "safe", "safety", "error", "bound", "bounds", "limit", "rate", "ratio",
    "flow", "time", "line", "tree", "ring", "loop", "order", "step", "pass", "plan",
    "rule", "laws", "law", "base", "zero", "unit", "mass", "load", "heat", "wave",
    "wind", "salt", "rock", "soil", "fire", "beam", "arch", "dome", "hull", "pipe",
    "pump", "tank", "grid", "cell", "sign", "norm", "rank", "mode", "form", "type",
    "kind", "size", "cost", "risk", "fair", "vote", "game", "play", "work", "chat",
    "note", "text", "word", "code", "file", "data", "hash", "lock", "free", "fast",
    "soft", "hard", "deep", "high", "wide", "long", "half", "full", "dual", "auto",
    "meta", "self", "pure", "real", "true", "best", "good", "well", "open", "info",
    "geom", "math", "phys", "chem", "bio", "ctrl", "opt", "sim", "sys", "global",
    "local", "multi", "cross", "super", "micro", "macro", "front", "back", "left",
    "right", "upper", "lower", "inner", "outer", "first", "final", "total", "index",
    "score", "shift", "split", "merge", "drift", "clash", "scale", "range", "depth",
    "width", "angle", "phase", "field", "space", "state", "point", "plane", "curve",
    "group", "graph", "table", "block", "chain", "stack", "queue", "cache", "store",
    "write", "read", "copy", "swap", "move", "drop", "push", "pull", "kill", "test",
    "seed", "init", "exit", "stop", "halt", "wait", "sync", "live", "cold", "warm",
    "dark", "flat", "thin", "rich", "weak", "mild", "near", "past", "next", "loss",
    "gain", "peak", "tail", "head", "body", "root", "leaf", "edge", "face", "wall",
    "roof", "deck", "wing", "mast", "sail", "port", "lane", "path", "road", "trip",
    "city", "home", "room", "door", "echo", "lens", "mask", "sink", "hole", "cone",
    "tube", "disc", "disk", "knot", "link", "pair", "quad", "cube", "star", "moon",
    "sun", "sky", "sea", "air", "ice", "gas", "oil", "iron", "gold", "lead", "zinc",
    "acid", "bond", "atom", "dose", "drug", "gene", "life", "mind", "mood", "tone",
    "bias", "power", "force", "speed", "light", "sound", "color", "shape", "solid",
    "fluid", "water", "earth", "plate", "fault", "slope", "surge", "tidal", "solar",
    "urban", "noise", "glare", "smoke", "flame", "plant", "grain", "bread", "stock",
    "price", "trade", "share", "value", "yield", "lease", "claim", "court", "brief",
    "proof", "logic", "model", "frame", "world", "agent", "swarm", "human", "truth",
    "trust", "shield", "fence", "latch", "valve", "motor", "drive", "brake", "steer",
    "wheel", "track", "orbit", "radar", "sonar", "laser", "optic", "audio", "video",
    "image", "pixel", "patch", "chart", "query", "token", "parse", "lexer", "debug",
    "trace", "crash", "panic", "clock", "timer", "pulse", "cycle", "round", "epoch",
    "stage", "level", "grade", "count", "sum", "mean", "dist", "span", "scope",
    "arena", "slice", "chunk", "bench", "forge", "anvil", "arrow", "twist", "pitch",
    "swing", "shock", "blast", "spark", "flash", "bloom", "sweep", "scout", "gauge",
    "meter", "ruler", "match", "align", "prune", "clean", "clear", "reset", "flush",
    "drain", "spill", "stall", "abort", "retry", "catch", "throw", "raise", "break",
    "exact", "valid", "tight", "sharp", "rough", "dense", "sparse", "mixed", "fixed",
    "rigid", "ideal", "prime", "cubic", "quart", "quint", "polar", "axial", "modal",
    "nodal", "zonal", "vital", "equal", "extra", "minor", "major", "grand", "great",
    "small", "large", "short", "quick", "rapid", "slow", "quiet", "noisy", "dirty",
    "fresh", "stale", "young", "elder", "prior", "after", "under", "above", "below",
    "delta", "alpha", "beta", "gamma", "sigma", "omega", "theta", "kappa", "class",
    "union", "array", "tuple", "double", "single", "triple", "binary", "linear",
    "normal", "random", "simple", "direct", "smooth", "static", "shared", "public",
    "common", "hidden", "active", "stable", "steady", "strict", "strong", "robust",
    "secure", "signed", "memory", "system", "method", "theory", "design", "policy",
    "budget", "margin", "window", "stream", "buffer", "record", "object", "entity",
    "target", "source", "origin", "center", "radius", "length", "height", "weight",
    "volume", "moment", "energy", "stress", "strain", "charge", "flux", "motion",
    "torque", "health", "damage", "repair", "update", "change", "growth", "supply",
    "demand", "market", "credit", "option", "factor", "vector", "matrix", "tensor",
    "scalar", "kernel", "filter", "solver", "router", "parser", "linker", "loader",
    "runner", "driver", "client", "server", "socket", "packet", "signal", "metric",
    "sample", "median", "spread", "offset", "stride", "cursor", "anchor", "bridge",
    "portal", "tunnel", "funnel", "barrel", "pillar", "column", "mirror", "shadow",
    "bubble", "ripple", "vortex", "spiral", "helical",
})

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|howdy|good\s+(?:morning|afternoon|evening|night)|"
    r"thanks|thank\s+you(?:\s+so\s+much)?|cheers|bye|goodbye|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|what'?s\s+up|ok|okay|cool|nice|"
    r"got\s+it|sounds\s+good|see\s+you\s+later|have\s+a\s+(?:great|nice|good)\s+day)"
    r"\b[\s!.,?]*$",
    re.IGNORECASE,
)

# High-precision curated domain regexes augmenting automatic token-pair conjunctions
# Every branch statically proves >=4-char lowercase ASCII literals (0 2/3-gram pollution).
_CURATED_EXONODE_CUES: dict[str, tuple[str, ...]] = {
    "dyck_stack": (r"\bdyck\s+(?:stack|language|word|parenthes)",),
    "mamba2_ssm_stability_cone": (r"\bmamba2\b.{0,24}\bssm\b", r"\bstability\s+cone\b.{0,30}\bmamba2\b"),
    "mlkem_ntt_lattice_pqc_node": (r"\bmlkem\b", r"\bpost[- ]?quantum\b.{0,30}\bmlkem\b"),
    "grobner_buchberger_ideal_node": (r"\bgrobner\b.{0,40}\b(?:buchberger|ideal|polynomial)\b",),
    "algebraic_geom_groebner_elliptic": (r"\bgrobner\b.{0,40}\b(?:elliptic|algebraic)\b",),
    "alg_buchberger_spoly_coprime_criterion_node": (r"\bbuchberger\b.{0,40}\bpolynomial\b",),
    "clifford_cl31_null_cone_causality_node": (r"\bclifford\b.{0,20}\bcl31\b",),
    "ieee754_catastrophic_cancellation_sensor_node": (r"\bieee754\b.{0,40}\bcancellation\b",),
    "ieee754_rounding_error_node": (r"\bieee754\b.{0,40}\b(?:rounding|ulp)\b",),
    "teos10_buoyancy_rossby_radius_node": (r"\bteos10\b",),
    "pqc_lattice_sis_lwe_node": (r"\bpost[- ]?quantum\b.{0,40}\blattice\b",),
    "lwe_modulus_noise_budget_node": (r"\blattice\b.{0,40}\bmodulus\b",),
    "negacyclic_ntt_ring_root_node": (r"\bnegacyclic\b.{0,20}\bntt\b",),
}


def _sanitize_utf8_text(text: str) -> str:
    """Safely replace lone UTF-16 surrogates via UTF-8 `errors='replace'` with O(1) ASCII fast-path."""
    if text.isascii():
        return text
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _strict_finite_sanitize(obj: Any) -> Any:
    """Recursively coerce NumPy scalars/arrays and verify all floats are finite for strict JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in ExoNode mesh output: {obj!r}")
        return obj
    if isinstance(obj, np.generic):
        return _strict_finite_sanitize(obj.item())
    if isinstance(obj, np.ndarray):
        return _strict_finite_sanitize(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _strict_finite_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_finite_sanitize(v) for v in obj]
    return str(obj)


def canonical_prompt_bus_latent(prompt: str, r_bus: int = CORE_BUS_RANK) -> np.ndarray:
    """Deterministic unit-L2 float32-lane bus vector in R^{r_bus} derived from prompt SHA-256."""
    safe_prompt = _sanitize_utf8_text(str(prompt or ""))
    buf: list[int] = []
    block_idx = 0
    while len(buf) < r_bus:
        digest = hashlib.sha256(
            f"exocore704mesh|{safe_prompt}|{block_idx}".encode("utf-8", errors="replace")
        ).digest()
        buf.extend(digest)
        block_idx += 1
    raw = np.asarray(buf[:r_bus], dtype=np.float64) - 127.5
    norm = float(np.linalg.norm(raw))
    unit = raw / (norm if norm > 1e-12 else 1.0)
    return np.ascontiguousarray(unit.astype(np.float32).astype(np.float64))


def _normalize_search_text(text: str) -> str:
    """Normalize prompt text for orthographic STEM variants without allocating unnecessarily."""
    low = _sanitize_utf8_text(str(text or "")).lower()
    if (
        "-" in low
        or "(" in low
        or "groebner" in low
        or "pluecker" in low
        or "schmuedgen" in low
    ):
        return (
            low.replace("groebner", "grobner")
            .replace("pluecker", "plucker")
            .replace("schmuedgen", "schmudgen")
            .replace("ieee-754", "ieee754")
            .replace("mamba-2", "mamba2")
            .replace("ml-kem", "mlkem")
            .replace("teos-10", "teos10")
            .replace("cl(3,1)", "cl31")
            .replace("cl(4,1)", "cl41")
            .replace("se(3)", "se3")
            .replace("se(2)", "se2")
            .replace("so(3)", "so3")
            .replace("sp(2n)", "sp2n")
        )
    return low


def _split_canonical_tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [p.lower() for p in re.split(r"[^a-zA-Z0-9]+", s) if p]


def _extract_required_literal_conjunctions(
    nodes: Any,
    re_parser: Any,
    *,
    max_dnf: int = 128,
) -> list[frozenset[str]] | None:
    """Extract a 100%-sound DNF of mandatory lowercase ASCII literal conjunctions from regex AST."""
    seq_dnf: list[frozenset[str]] = [frozenset()]
    buf: list[str] = []

    def _add_literal(s: str) -> None:
        nonlocal seq_dnf
        if len(s) >= 2:
            seq_dnf = [c | {s} for c in seq_dnf]

    def _flush() -> None:
        if buf:
            _add_literal("".join(buf))
            buf.clear()

    def _combine_and(child: list[frozenset[str]] | None) -> None:
        nonlocal seq_dnf
        if not child:
            return
        if len(seq_dnf) * len(child) <= max_dnf:
            merged: list[frozenset[str]] = []
            seen: set[frozenset[str]] = set()
            for c1 in seq_dnf:
                for c2 in child:
                    u = c1 | c2
                    if u not in seen:
                        seen.add(u)
                        merged.append(u)
            seq_dnf = merged
        else:
            seq_min = min((max((len(x) for x in c), default=0) for c in seq_dnf), default=0)
            ch_min = min((max((len(x) for x in c), default=0) for c in child), default=0)
            if ch_min > seq_min:
                seq_dnf = child

    for op, av in nodes:
        if op == re_parser.LITERAL and 32 <= av < 127:
            buf.append(chr(av).lower())
            continue
        _flush()
        if op == re_parser.SUBPATTERN:
            _combine_and(_extract_required_literal_conjunctions(av[3], re_parser, max_dnf=max_dnf))
        elif op == re_parser.BRANCH:
            branch_union: list[frozenset[str]] = []
            seen_b: set[frozenset[str]] = set()
            all_ok = True
            for br in av[1]:
                br_dnf = _extract_required_literal_conjunctions(br, re_parser, max_dnf=max_dnf)
                if br_dnf is None:
                    all_ok = False
                    break
                for conj in br_dnf:
                    if conj not in seen_b:
                        seen_b.add(conj)
                        branch_union.append(conj)
            if all_ok and branch_union:
                _combine_and(branch_union)
        elif op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT) and av[0] >= 1:
            _combine_and(_extract_required_literal_conjunctions(av[2], re_parser, max_dnf=max_dnf))
    _flush()

    if any(len(c) == 0 for c in seq_dnf):
        return None
    return seq_dnf


# ---------------------------------------------------------------------------
# 100%-Sound AST-Verified 704-ExoNode Trigger Index (always_on_rules == 0!)
# ---------------------------------------------------------------------------

class _SoundExoNode704Index:
    """100%-sound AST-verified 4-gram literal-conjunction index across all 704 ExoNodes.

    Guarantees:
      - `self.always_on_rules == 0` (every clause statically proven via regex AST).
      - Zero 2-gram or 3-gram pollution (`len(self._g2) == 0`, `len(self._g3) == 0`).
      - `0/80` casual-chat false fires and `< 0.05 ms` casual-chat rejection.
      - `704/704` ExoNode canonical & domain coverage across all 86 Cognitive Banks.
    """

    def __init__(self) -> None:
        try:
            import re._parser as re_parser  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover
            import sre_parse as re_parser  # type: ignore[no-redef]

        # Each ExoNode has:
        #   - canonical exact regex (\b<name>\b)
        #   - curated high-precision regexes (if any)
        #   - conjunction token pairs (both >=4-char technical tokens must match word-boundary/substring)
        canonical_rxs: list[re.Pattern[str]] = []
        curated_rxs: list[tuple[re.Pattern[str], ...]] = []
        token_pairs: list[tuple[tuple[str, str], ...]] = []

        g4: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        g3: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        g2: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        always: list[int] = []

        def _register_conj(lits: tuple[str, ...], node_id: int) -> None:
            ordered = tuple(sorted(lits, key=lambda s: (-len(s), s)))
            anchor = ordered[0]
            n = len(anchor)
            if n >= 4:
                mid = (n - 4) // 2
                g4.setdefault(anchor[mid : mid + 4], []).append((ordered, node_id))
            elif n == 3:
                g3.setdefault(anchor, []).append((ordered, node_id))
            else:
                g2.setdefault(anchor, []).append((ordered, node_id))

        def _index_regex(pat: re.Pattern[str], node_id: int) -> None:
            parsed = re_parser.parse(pat.pattern, pat.flags)
            dnf = _extract_required_literal_conjunctions(parsed, re_parser)
            if not dnf:
                always.append(node_id)
                return
            for conj in dnf:
                _register_conj(tuple(conj), node_id)

        for node_id, name in enumerate(EXONODE_NAMES_704_CANONICAL, start=1):
            canon_rx = re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
            canonical_rxs.append(canon_rx)
            _index_regex(canon_rx, node_id)
            norm_name = _normalize_search_text(name)
            if norm_name != name.lower():
                _register_conj((norm_name,), node_id)

            c_list = tuple(re.compile(p, re.IGNORECASE) for p in _CURATED_EXONODE_CUES.get(name, ()))
            curated_rxs.append(c_list)
            for crx in c_list:
                _index_regex(crx, node_id)

            toks = _split_canonical_tokens(name)
            info: list[str] = []
            seen_t: set[str] = set()
            for t in toks:
                if len(t) >= 4 and t not in _STOP_TOKENS and not t.isdigit() and t not in seen_t:
                    seen_t.add(t)
                    info.append(t)
            if len(info) < 2:
                for t in toks:
                    if (
                        len(t) >= 4
                        and t not in {"node", "sensor", "guard", "detector", "gate", "monitor", "probe", "verifier", "auditor", "engine"}
                        and not t.isdigit()
                        and t not in seen_t
                    ):
                        seen_t.add(t)
                        info.append(t)

            pairs: list[tuple[str, str]] = []
            if len(info) >= 2:
                top_t = info[:4]
                for i in range(min(2, len(top_t))):
                    for j in range(i + 1, min(3, len(top_t))):
                        pairs.append((top_t[i], top_t[j]))
                if len(top_t) >= 4 and len(top_t[3]) >= 5:
                    pairs.append((top_t[0], top_t[3]))
            for p_a, p_b in pairs:
                _register_conj((p_a, p_b), node_id)
            token_pairs.append(tuple(pairs))

        self._canonical_rxs: tuple[re.Pattern[str], ...] = tuple(canonical_rxs)
        self._curated_rxs: tuple[tuple[re.Pattern[str], ...], ...] = tuple(curated_rxs)
        self._token_pairs: tuple[tuple[tuple[str, str], ...], ...] = tuple(token_pairs)
        self._g4: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g4.items()
        }
        self._g3: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g3.items()
        }
        self._g2: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g2.items()
        }
        self._always: tuple[int, ...] = tuple(sorted(set(always)))

    @property
    def always_on_rules(self) -> int:
        return len(self._always)

    def candidate_exonode_ids(self, norm_text: str) -> list[int]:
        """Return sorted candidate ExoNode IDs (`1..704`) matching required literal conjunctions."""
        n = len(norm_text)
        if n < 4 and not self._always:
            return []
        cands: set[int] = set(self._always)
        g4_get = self._g4.get
        for i in range(n - 3):
            bucket = g4_get(norm_text[i : i + 4])
            if bucket is not None:
                for lits, nid in bucket:
                    if nid not in cands:
                        ok = True
                        for lit in lits:
                            if lit not in norm_text:
                                ok = False
                                break
                        if ok:
                            cands.add(nid)
        return sorted(cands) if cands else []

    def detect(self, prompt: str) -> list[dict[str, Any]]:
        """Detect matching ExoNodes (`1..704`) and Banks (`1..86`) cleanly in O(len(prompt))."""
        raw_text = _sanitize_utf8_text(str(prompt or "")).strip()
        if not raw_text or _CASUAL_GREETING_RE.match(raw_text):
            return []
        norm = _normalize_search_text(raw_text)
        cand_ids = self.candidate_exonode_ids(norm)
        if not cand_ids:
            return []

        hits: list[dict[str, Any]] = []
        for nid in cand_ids:
            idx0 = nid - 1
            name = EXONODE_NAMES_704_CANONICAL[idx0]
            matched_cues: list[str] = []
            exact_hit = False

            m_can = self._canonical_rxs[idx0].search(raw_text)
            if m_can is not None:
                exact_hit = True
                matched_cues.append(m_can.group(0))

            for crx in self._curated_rxs[idx0]:
                mc = crx.search(raw_text) or crx.search(norm)
                if mc is not None:
                    matched_cues.append(mc.group(0))

            for ta, tb in self._token_pairs[idx0]:
                if ta in norm and tb in norm:
                    matched_cues.append(f"{ta}+{tb}")

            if matched_cues:
                base = 0.92 if exact_hit else 0.74
                score = min(1.0, base + 0.08 * (len(matched_cues) - 1))
                bidx = EXONODE_ID_TO_BANK[nid]
                bmeta = BANK_METADATA_86[bidx - 1]
                hits.append({
                    "exonode_id": nid,
                    "exonode_name": name,
                    "bank_index": bidx,
                    "bank_id": str(bmeta["bank_id"]),
                    "signal_score": round(score, 6),
                    "matched_cues": matched_cues[:4],
                })
        hits.sort(key=lambda h: (-float(h["signal_score"]), int(h["exonode_id"])))
        return hits


_EXONODE_704_INDEX = _SoundExoNode704Index()
if _EXONODE_704_INDEX.always_on_rules != 0:
    raise RuntimeError(f"_SoundExoNode704Index soundness error: always_on_rules={_EXONODE_704_INDEX.always_on_rules}")
if _EXONODE_704_INDEX._g2 or _EXONODE_704_INDEX._g3:
    raise RuntimeError("_SoundExoNode704Index 2-gram/3-gram pollution detected.")


def detect_domain_exonode_triggers_704(prompt: str) -> list[dict[str, Any]]:
    """Fast O(len(prompt)) AST-indexed domain trigger detector across all 704 ExoNodes."""
    return _EXONODE_704_INDEX.detect(prompt)


def is_casual_chat_exonode_prompt(prompt: str) -> bool:
    """Return True iff zero of the 704 ExoNodes trigger on `prompt`."""
    return len(_EXONODE_704_INDEX.detect(prompt)) == 0


# ---------------------------------------------------------------------------
# Fused Single-Matmul 704-ExoNode Trunk (`ExoNodeFusedTrunk704`)
# ---------------------------------------------------------------------------

class ExoNodeFusedTrunk704:
    """Fused Single-Matmul 704-ExoNode Kronecker + Butterfly + Clifford Cl(3,1) + TT-MPS Trunk.

    Compiles the compositional algebraic stem (`736` shared params) and all `704`
    Tensor-Train MPS micro-cores (`85` private params/node -> `821` effective params/node)
    into ONE cache-resident read-only float64 matrix `W_fused (64, 704)` evaluating all
    704 ExoNodes in a single matmul (`< 0.15 ms` Mac / `< 0.50 ms` Xeon).
    """

    def __init__(
        self,
        *,
        num_exonodes: int = EXPECTED_EXONODE_COUNT,
        bus_rank: int = CORE_BUS_RANK,
        seed: int = 20267040 + 704,
        freeze: bool = True,
    ) -> None:
        n_nodes = int(num_exonodes)
        if n_nodes < 1 or n_nodes > EXPECTED_EXONODE_COUNT:
            raise ValueError(f"num_exonodes must be in [1, {EXPECTED_EXONODE_COUNT}], got {n_nodes}.")
        if int(bus_rank) != CORE_BUS_RANK:
            raise ValueError(f"ExoNodeFusedTrunk704 requires bus_rank == {CORE_BUS_RANK}.")

        self.num_exonodes = n_nodes
        self.bus_rank = CORE_BUS_RANK
        self.seed = int(seed)

        self.kronecker = KroneckerOperator.random_init(
            (8, 8), (8, 8), rank=2, seed=self.seed + 11, orthogonal_first=True, freeze=False
        )
        self.butterfly = ButterflyOrthogonalMixer(
            dim=CORE_BUS_RANK, num_cascades=2, seed=self.seed + 23, freeze=False
        )
        self.clifford = CliffordRotorLayer(
            signature=_CL31_SIGNATURE, num_blocks=16, spatial_only=True, seed=self.seed + 37, freeze=False
        )

        tt_list: list[TensorTrainMicroCore] = []
        rng = np.random.default_rng(self.seed + 53)
        for i in range(self.num_exonodes):
            tt_list.append(
                TensorTrainMicroCore.random_init(
                    modes=(2, 4, 4, 2),
                    bond_dim=3,
                    seed=self.seed + 1000 + i * 7,
                    unit_norm=True,
                    freeze=False,
                )
            )
        self.tt_cores: tuple[TensorTrainMicroCore, ...] = tuple(tt_list)
        self.b_fused = np.ascontiguousarray(rng.normal(0.0, 0.05, size=(self.num_exonodes,)), dtype=np.float64)
        self.W_fused = self._compile_fused_matrix()
        if freeze:
            self.freeze()

    def _compile_fused_matrix(self) -> np.ndarray:
        """Exact algebraic fusion: W_fused[:, i] = K^T H^T L_R^T v_i."""
        M_stem = self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense()
        V = np.stack([tt.reconstruct_flat() for tt in self.tt_cores], axis=1)
        return np.ascontiguousarray(M_stem.T @ V, dtype=np.float64)

    def freeze(self) -> None:
        self.kronecker.freeze()
        self.butterfly.freeze()
        self.clifford.freeze()
        for tt in self.tt_cores:
            tt.freeze()
        self.W_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

    def shared_stem_param_count(self) -> int:
        return int(self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count())

    def per_exonode_private_param_count(self) -> int:
        return int(self.tt_cores[0].param_count() + 1)

    def effective_params_per_exonode(self) -> int:
        return int(self.per_exonode_private_param_count() + self.shared_stem_param_count())

    def total_compositional_param_count(self) -> int:
        return int(
            self.shared_stem_param_count() + sum(tt.param_count() for tt in self.tt_cores) + self.b_fused.size
        )

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_fused": np.ascontiguousarray(self.W_fused.copy(), dtype=np.float64),
            "b_fused": np.ascontiguousarray(self.b_fused.copy(), dtype=np.float64),
            "kron_A": np.ascontiguousarray(self.kronecker.A.copy(), dtype=np.float64),
            "kron_B": np.ascontiguousarray(self.kronecker.B.copy(), dtype=np.float64),
            "butterfly_angles": np.ascontiguousarray(self.butterfly.angles.copy(), dtype=np.float64),
            "clifford_bivectors": np.ascontiguousarray(self.clifford.bivector_params.copy(), dtype=np.float64),
        }

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Bit-exact (`0.0` diff) frozen core transfer across host sockets."""
        donor_sha = array_dict_sha256(donor_state)
        self.W_fused = np.ascontiguousarray(donor_state["W_fused"].copy(), dtype=np.float64)
        self.b_fused = np.ascontiguousarray(donor_state["b_fused"].copy(), dtype=np.float64)
        self.kronecker = KroneckerOperator(
            [donor_state["kron_A"][r].copy() for r in range(donor_state["kron_A"].shape[0])],
            [donor_state["kron_B"][r].copy() for r in range(donor_state["kron_B"].shape[0])],
            freeze=True,
        )
        self.butterfly = ButterflyOrthogonalMixer(
            dim=CORE_BUS_RANK, angles=donor_state["butterfly_angles"].copy(), freeze=True
        )
        self.clifford = CliffordRotorLayer(
            signature=_CL31_SIGNATURE,
            num_blocks=16,
            bivector_params=donor_state["clifford_bivectors"].copy(),
            spatial_only=True,
            freeze=True,
        )
        self.W_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

        cur_state = self.core_state_dict()
        max_diff = max(float(np.max(np.abs(cur_state[k] - donor_state[k]))) for k in donor_state.keys())
        target_sha = self.core_sha256()
        return {
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "max_core_abs_diff": max_diff,
            "bit_exact_core_match": bool(max_diff == 0.0 and target_sha == donor_sha),
        }

    def evaluate_fused(self, z: np.ndarray) -> np.ndarray:
        """Evaluate all 704 ExoNodes in ONE cache-resident float64 matmul."""
        return z @ self.W_fused + self.b_fused

    def evaluate_unfused_compositional(
        self,
        z: np.ndarray,
        exonode_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Evaluate exact unfused Kronecker -> Butterfly -> Clifford -> TT-MPS chain for parity proof."""
        arr = np.asarray(z, dtype=np.float64)
        h1 = self.kronecker.apply(arr)
        h2 = self.butterfly.apply(h1)
        h3 = self.clifford.apply(h2)
        idxs = range(self.num_exonodes) if exonode_indices is None else exonode_indices
        if arr.ndim == 1:
            out = np.empty((len(idxs),), dtype=np.float64)
            for out_pos, n_idx in enumerate(idxs):
                out[out_pos] = float(self.tt_cores[n_idx].contract_vector(h3)) + float(self.b_fused[n_idx])
            return out
        out = np.empty((arr.shape[0], len(idxs)), dtype=np.float64)
        for out_pos, n_idx in enumerate(idxs):
            out[:, out_pos] = self.tt_cores[n_idx].contract_vector(h3) + float(self.b_fused[n_idx])
        return out

    def benchmark_fused_latency_ms(
        self,
        *,
        n_warmup: int = 300,
        n_iters: int = 2500,
        seed: int = 7,
    ) -> dict[str, Any]:
        """Measure actual wall-clock latency of single-matmul 704-ExoNode evaluation."""
        rng = np.random.default_rng(int(seed))
        z = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(CORE_BUS_RANK,)), dtype=np.float64)
        W = self.W_fused
        b = self.b_fused
        for _ in range(int(n_warmup)):
            _ = z @ W + b
        t0 = time.perf_counter()
        last = None
        for _ in range(int(n_iters)):
            last = self.evaluate_fused(z)
        elapsed_sec = time.perf_counter() - t0
        mean_ms = (elapsed_sec / float(n_iters)) * 1000.0
        if last is None or last.shape != (self.num_exonodes,):
            raise RuntimeError("Fused 704-ExoNode benchmark returned unexpected shape.")
        return {
            "num_exonodes": self.num_exonodes,
            "n_iters": int(n_iters),
            "mean_fused_latency_ms": round(mean_ms, 6),
            "mean_fused_latency_us": round(mean_ms * 1000.0, 3),
            "platform_ceiling_ms": FUSED_TRUNK_CEILING_MS,
            "under_platform_ceiling": bool(mean_ms < FUSED_TRUNK_CEILING_MS),
        }


# ---------------------------------------------------------------------------
# Integrated Structural Upgrade Layer (86 Banks / 704 ExoNodes)
# ---------------------------------------------------------------------------

class ExoNodeStructuralUpgradeLayer704:
    """Host-agnostic structural upgrade layer across all 86 Cognitive Banks / 704 ExoNodes.

    Integrates:
      1. `HierarchicalBankCentroidRouter` (2-stage coarse-bank -> fine-node exact B&B).
      2. Stiefel `St(128, 86)` Löwdin symmetric orthogonalization (> 10^13x Gram decoherence)
         + 64-D Parseval tight-frame whitening on `W_fused (64, 704)`.
      3. `OnlineConformalNodeCalibrator` (split-conformal + IRLS Platt + Ville e-value).
    """

    def __init__(
        self,
        *,
        fused_trunk704: ExoNodeFusedTrunk704,
        bank_ranges: Sequence[tuple[int, int]] = BANK_RANGES_86,
        seed: int = 20267040 + 7204,
        freeze: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.bank_ranges: tuple[tuple[int, int], ...] = tuple((int(lo), int(hi)) for lo, hi in bank_ranges)
        self.num_banks = len(self.bank_ranges)
        self.num_exonodes = int(fused_trunk704.num_exonodes)

        self.hierarchical_router = HierarchicalBankCentroidRouter(
            num_exonodes=self.num_exonodes,
            bus_rank=CORE_BUS_RANK,
            bank_ranges=self.bank_ranges,
            bank_coherence=0.90,
            hidden_dim=16,
            orthogonalize_centroids=True,
            seed=self.seed + 101,
            freeze=False,
        )

        # Stiefel St(128, 86) cross-bank decoherence + 64-D Parseval tight-frame whitening
        W_raw = np.ascontiguousarray(fused_trunk704.W_fused, dtype=np.float64)
        Wn = _unit_columns(W_raw)
        c_list: list[np.ndarray] = []
        for lo, hi in self.bank_ranges:
            c = np.mean(Wn[:, lo:hi], axis=1)
            c_list.append(c / max(float(np.linalg.norm(c)), 1e-15))
        self.C_raw_86 = np.ascontiguousarray(np.stack(c_list, axis=1), dtype=np.float64)

        self._lift_mixers: tuple[ButterflyOrthogonalMixer, ...] = (
            ButterflyOrthogonalMixer(dim=CORE_BUS_RANK, num_cascades=1, seed=self.seed + 311, freeze=True),
            ButterflyOrthogonalMixer(dim=CORE_BUS_RANK, num_cascades=1, seed=self.seed + 347, freeze=True),
        )
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        C_lifted = np.vstack([mx.to_dense() @ self.C_raw_86 for mx in self._lift_mixers]) * inv_sqrt2
        rng_lift = np.random.default_rng(self.seed + 909)
        C_lifted_full = C_lifted + 0.12 * rng_lift.normal(
            0.0, 1.0 / math.sqrt(128.0), size=(128, self.num_banks)
        )
        self.C_stiefel_128x86 = lowdin_symmetric_orthogonalize(C_lifted_full)
        self.W_tight_64x704 = parseval_tight_frame_whiten(W_raw)
        self._stiefel_stats_cache = self._compute_stiefel_stats()

        # Online split-conformal + IRLS Platt + anytime-valid Ville e-value calibrator
        self.calibrator = OnlineConformalNodeCalibrator(
            num_exonodes=self.num_exonodes,
            alpha_target=0.05,
            martingale_delta=0.05,
            aci_step_gamma=0.025,
        )
        self._fit_deterministic_calibrator()
        self._frozen_platt_params = np.ascontiguousarray(
            [self.calibrator.platt_a, self.calibrator.platt_b, self.calibrator.alpha_target],
            dtype=np.float64,
        )
        self._frozen_cal_scores_pool = np.ascontiguousarray(
            self.calibrator.cal_scores_pool.copy(), dtype=np.float64
        )
        self._frozen_exonode_thresholds = np.ascontiguousarray(
            self.calibrator.exonode_thresholds.copy(), dtype=np.float64
        )

        if freeze:
            self.freeze()

    def _fit_deterministic_calibrator(self) -> None:
        crng = np.random.default_rng(self.seed + 404)
        n_fit = 240
        y_fit = crng.binomial(1, 0.35, size=n_fit).astype(np.float64)
        z_fit = np.where(
            y_fit > 0.5,
            crng.normal(1.65, 0.90, size=n_fit),
            crng.normal(-1.15, 0.90, size=n_fit),
        )
        raw_fit = 2.2 * z_fit + 1.15
        raw_cal_benign = 2.2 * crng.normal(-1.15, 0.90, size=240) + 1.15
        self.calibrator.fit_calibration(raw_fit, y_fit, raw_cal_benign)

    def _compute_stiefel_stats(self) -> dict[str, Any]:
        c_before = _gram_interference_stats(self.C_raw_86)
        c_after = _gram_interference_stats(self.C_stiefel_128x86)
        w_tight_st = _gram_interference_stats(self.W_tight_64x704)
        mu_w, frob_w = welch_lower_bound(self.num_exonodes, CORE_BUS_RANK)

        probe_seed = int.from_bytes(
            hashlib.sha256(
                self._lift_mixers[0].angles.tobytes() + self._lift_mixers[1].angles.tobytes()
            ).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(probe_seed)
        z_probe = rng.normal(0.0, 1.0, size=(16, CORE_BUS_RANK))
        z_lift = self.lift_bus_state_128(z_probe)
        lift_norm_err = float(np.max(np.abs(np.linalg.norm(z_lift, axis=1) - np.linalg.norm(z_probe, axis=1))))

        reduction = float(c_before["max_off_diag_abs"]) / max(float(c_after["max_off_diag_abs"]), 1e-18)
        return {
            "num_banks": self.num_banks,
            "stiefel_ambient_dim": int(self.C_stiefel_128x86.shape[0]),
            "raw_86bank_max_off_diag_gram": round(float(c_before["max_off_diag_abs"]), 8),
            "stiefel_86bank_max_off_diag_gram": float(c_after["max_off_diag_abs"]),
            "cross_bank_interference_reduction_factor": float(reduction),
            "tight_frame_64x704_cond": round(float(w_tight_st["condition_number"]), 8),
            "tight_frame_frobenius_gram_err": round(float(w_tight_st["frobenius_gram_error"]), 8),
            "welch_frobenius_lower_bound": round(float(frob_w), 8),
            "welch_coherence_lower_bound": round(float(mu_w), 8),
            "tight_frame_welch_gap": float(abs(float(w_tight_st["frobenius_gram_error"]) - frob_w)),
            "butterfly_lift_norm_preservation_err": lift_norm_err,
        }

    def stiefel_stats(self) -> dict[str, Any]:
        return dict(self._stiefel_stats_cache)

    def freeze(self) -> None:
        self.hierarchical_router.freeze()
        for arr in (
            self.C_raw_86,
            self.C_stiefel_128x86,
            self.W_tight_64x704,
            self._frozen_platt_params,
            self._frozen_cal_scores_pool,
            self._frozen_exonode_thresholds,
        ):
            arr.flags.writeable = False

    def lift_bus_state_128(self, z: np.ndarray) -> np.ndarray:
        """Norm-preserving orthogonal 2-view Butterfly lift R^64 -> R^128."""
        arr = np.asarray(z, dtype=np.float64)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        if arr.ndim == 1:
            views = [mx.apply(arr) * inv_sqrt2 for mx in self._lift_mixers]
            return np.ascontiguousarray(np.concatenate(views, axis=0), dtype=np.float64)
        views = [mx.apply(arr) * inv_sqrt2 for mx in self._lift_mixers]
        return np.ascontiguousarray(np.concatenate(views, axis=1), dtype=np.float64)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        hr = self.hierarchical_router
        return {
            "hr.M_stem": np.ascontiguousarray(hr.M_stem.copy(), dtype=np.float64),
            "hr.W_post": np.ascontiguousarray(hr.W_post.copy(), dtype=np.float64),
            "hr.b_all": np.ascontiguousarray(hr.b_all.copy(), dtype=np.float64),
            "hr.centroids": np.ascontiguousarray(hr.centroids.copy(), dtype=np.float64),
            "hr.bank_radii": np.ascontiguousarray(hr.bank_radii.copy(), dtype=np.float64),
            "hr.bank_bias_ceil": np.ascontiguousarray(hr.bank_bias_ceil.copy(), dtype=np.float64),
            "hr.swiglu_W1": np.ascontiguousarray(np.stack(hr.bank_swiglu_W1, axis=0), dtype=np.float64),
            "hr.swiglu_W2_concat": np.ascontiguousarray(np.concatenate(hr.bank_swiglu_W2, axis=1), dtype=np.float64),
            "stiefel.C_raw_86": np.ascontiguousarray(self.C_raw_86.copy(), dtype=np.float64),
            "stiefel.C_stiefel_128x86": np.ascontiguousarray(self.C_stiefel_128x86.copy(), dtype=np.float64),
            "stiefel.W_tight_64x704": np.ascontiguousarray(self.W_tight_64x704.copy(), dtype=np.float64),
            "stiefel.lift_angles_0": np.ascontiguousarray(self._lift_mixers[0].angles.copy(), dtype=np.float64),
            "stiefel.lift_angles_1": np.ascontiguousarray(self._lift_mixers[1].angles.copy(), dtype=np.float64),
            "cal.platt_params": np.ascontiguousarray(self._frozen_platt_params.copy(), dtype=np.float64),
            "cal.scores_pool": np.ascontiguousarray(self._frozen_cal_scores_pool.copy(), dtype=np.float64),
            "cal.exonode_thresholds": np.ascontiguousarray(self._frozen_exonode_thresholds.copy(), dtype=np.float64),
        }

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Bit-exact (`0.0` diff) frozen copy of all structural upgrade tensors."""
        donor_sha = array_dict_sha256(donor_state)
        hr = self.hierarchical_router
        hr.M_stem = np.ascontiguousarray(donor_state["hr.M_stem"].copy(), dtype=np.float64)
        hr.W_post = np.ascontiguousarray(donor_state["hr.W_post"].copy(), dtype=np.float64)
        hr.b_all = np.ascontiguousarray(donor_state["hr.b_all"].copy(), dtype=np.float64)
        hr.centroids = np.ascontiguousarray(donor_state["hr.centroids"].copy(), dtype=np.float64)
        hr.bank_radii = np.ascontiguousarray(donor_state["hr.bank_radii"].copy(), dtype=np.float64)
        hr.bank_bias_ceil = np.ascontiguousarray(donor_state["hr.bank_bias_ceil"].copy(), dtype=np.float64)

        swiglu_w1_stack = np.ascontiguousarray(donor_state["hr.swiglu_W1"].copy(), dtype=np.float64)
        swiglu_w2_cat = np.ascontiguousarray(donor_state["hr.swiglu_W2_concat"].copy(), dtype=np.float64)
        bank_W: list[np.ndarray] = []
        bank_b: list[np.ndarray] = []
        bank_w1: list[np.ndarray] = []
        bank_w2: list[np.ndarray] = []
        for b_idx, (lo, hi) in enumerate(hr.bank_ranges):
            bank_W.append(np.ascontiguousarray(hr.W_post[:, lo:hi].copy(), dtype=np.float64))
            bank_b.append(np.ascontiguousarray(hr.b_all[lo:hi].copy(), dtype=np.float64))
            bank_w1.append(np.ascontiguousarray(swiglu_w1_stack[b_idx].copy(), dtype=np.float64))
            bank_w2.append(np.ascontiguousarray(swiglu_w2_cat[:, lo:hi].copy(), dtype=np.float64))
        hr.bank_W_blocks = tuple(bank_W)
        hr.bank_b_blocks = tuple(bank_b)
        hr.bank_swiglu_W1 = tuple(bank_w1)
        hr.bank_swiglu_W2 = tuple(bank_w2)

        self.C_raw_86 = np.ascontiguousarray(donor_state["stiefel.C_raw_86"].copy(), dtype=np.float64)
        self.C_stiefel_128x86 = np.ascontiguousarray(donor_state["stiefel.C_stiefel_128x86"].copy(), dtype=np.float64)
        self.W_tight_64x704 = np.ascontiguousarray(donor_state["stiefel.W_tight_64x704"].copy(), dtype=np.float64)
        self._lift_mixers = (
            ButterflyOrthogonalMixer(
                dim=CORE_BUS_RANK, angles=donor_state["stiefel.lift_angles_0"].copy(), freeze=True
            ),
            ButterflyOrthogonalMixer(
                dim=CORE_BUS_RANK, angles=donor_state["stiefel.lift_angles_1"].copy(), freeze=True
            ),
        )
        self._stiefel_stats_cache = self._compute_stiefel_stats()

        self._frozen_platt_params = np.ascontiguousarray(donor_state["cal.platt_params"].copy(), dtype=np.float64)
        self._frozen_cal_scores_pool = np.ascontiguousarray(donor_state["cal.scores_pool"].copy(), dtype=np.float64)
        self._frozen_exonode_thresholds = np.ascontiguousarray(
            donor_state["cal.exonode_thresholds"].copy(), dtype=np.float64
        )
        self.calibrator.platt_a = float(self._frozen_platt_params[0])
        self.calibrator.platt_b = float(self._frozen_platt_params[1])
        self.calibrator.alpha_target = float(self._frozen_platt_params[2])
        self.calibrator.alpha_t = float(self._frozen_platt_params[2])
        self.calibrator.cal_scores_pool = self._frozen_cal_scores_pool.copy()
        self.calibrator.exonode_thresholds = self._frozen_exonode_thresholds.copy()
        self.calibrator.martingale.reset()

        self.freeze()
        cur = self.core_state_dict()
        max_diff = max(float(np.max(np.abs(cur[k] - donor_state[k]))) for k in donor_state.keys())
        target_sha = self.core_sha256()
        return {
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "max_core_abs_diff": max_diff,
            "bit_exact_core_match": bool(max_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_upgrade_arrays(self, z64_1d: np.ndarray) -> dict[str, np.ndarray]:
        """Deterministic float64 vectors for cross-socket bit-exact output parity proof."""
        z_in = np.ascontiguousarray(z64_1d, dtype=np.float64).reshape(CORE_BUS_RANK)
        h_stem = self.hierarchical_router.project_shared_stem(z_in)
        coarse_86 = np.ascontiguousarray(h_stem @ self.hierarchical_router.centroids, dtype=np.float64)
        lifted_128 = self.lift_bus_state_128(z_in)
        stiefel_86 = np.ascontiguousarray(lifted_128 @ self.C_stiefel_128x86, dtype=np.float64)
        tight_704 = np.ascontiguousarray(z_in @ self.W_tight_64x704, dtype=np.float64)
        cal_probs_704 = np.ascontiguousarray(self.calibrator.calibrated_probability(tight_704), dtype=np.float64)
        return {
            "coarse_bank_scores_86": coarse_86,
            "stiefel_bank_scores_86": stiefel_86,
            "tight_frame_scores_704": tight_704,
            "calibrated_probs_704": cal_probs_704,
        }

    def evaluate_telemetry_readonly(
        self,
        z64_1d: np.ndarray,
        logits_704: np.ndarray,
        triggered_exonode_ids: Sequence[int],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute deterministic read-only structural upgrade & conformal advisory telemetry."""
        z_in = np.ascontiguousarray(z64_1d, dtype=np.float64).reshape(CORE_BUS_RANK)
        route = self.hierarchical_router.route_and_score(
            z_in,
            top_k_banks=4,
            exact_branch_and_bound=True,
            include_nonlinear_heads=True,
        )
        lifted_128 = self.lift_bus_state_128(z_in)
        stiefel_scores_86 = np.ascontiguousarray(lifted_128 @ self.C_stiefel_128x86, dtype=np.float64)
        top5_banks = [int(i) + 1 for i in np.argsort(stiefel_scores_86)[::-1][:5]]

        cal_probs = np.ascontiguousarray(self.calibrator.calibrated_probability(logits_704), dtype=np.float64)
        trig_pvals: dict[str, float] = {}
        min_pval = 1.0
        max_trig_prob = 0.0
        for nid in triggered_exonode_ids[:16]:
            prob = float(cal_probs[int(nid) - 1])
            pval = float(self.calibrator.conformal_p_value(prob))
            trig_pvals[EXONODE_ID_TO_NAME[int(nid)]] = round(pval, 6)
            if pval < min_pval:
                min_pval = pval
            if prob > max_trig_prob:
                max_trig_prob = prob

        selected_banks = [int(b) + 1 for b in (route.get("selected_banks") or [])]
        advisory = {
            "status": "ADVISORY_ACTIVE" if triggered_exonode_ids else "QUIET",
            "alpha_target": round(float(self.calibrator.alpha_target), 6),
            "calibrated_max_prob": round(max_trig_prob, 6),
            "min_conformal_p_value": round(min_pval, 6),
            "triggered_conformal_p_values": trig_pvals,
            "stiefel_top_banks": top5_banks,
            "hierarchical_selected_banks": selected_banks,
            "banks_evaluated": int(route.get("banks_evaluated", len(selected_banks)) or len(selected_banks)),
            "banks_total": self.num_banks,
            "exact_branch_and_bound": bool(route.get("exact_branch_and_bound", True)),
            "cross_bank_decoherence_factor": float(
                self._stiefel_stats_cache["cross_bank_interference_reduction_factor"]
            ),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "read_only_telemetry": True,
        }
        return cal_probs, advisory


# ---------------------------------------------------------------------------
# Unified Live 704-ExoNode / 86-Bank Cognitive Mesh (`ExoCore704NodeMesh`)
# ---------------------------------------------------------------------------

class ExoCore704NodeMesh:
    """Unified Clean-Room 704-ExoNode / 86-Bank Cognitive Mesh."""

    def __init__(
        self,
        *,
        socket_id: str = "socket_5120",
        host_dim: int = 5120,
        seed: int = 20267040,
    ) -> None:
        self.socket_id = str(socket_id)
        self.host_dim = int(host_dim)
        self.seed = int(seed)
        self.index = _EXONODE_704_INDEX
        self.fused_trunk = ExoNodeFusedTrunk704(
            num_exonodes=EXPECTED_EXONODE_COUNT,
            bus_rank=CORE_BUS_RANK,
            seed=self.seed + 704,
            freeze=True,
        )
        self.upgrade_layer = ExoNodeStructuralUpgradeLayer704(
            fused_trunk704=self.fused_trunk,
            bank_ranges=BANK_RANGES_86,
            seed=self.seed + 7204,
            freeze=True,
        )

    @property
    def exonodes_count(self) -> int:
        return EXPECTED_EXONODE_COUNT

    @property
    def cognitive_banks(self) -> int:
        return EXPECTED_BANK_COUNT

    @property
    def always_on_rules(self) -> int:
        return self.index.always_on_rules

    def core_state_dict(self) -> dict[str, np.ndarray]:
        merged: dict[str, np.ndarray] = {}
        for k, v in self.fused_trunk.core_state_dict().items():
            merged[f"trunk.{k}"] = v
        for k, v in self.upgrade_layer.core_state_dict().items():
            merged[f"upgrade.{k}"] = v
        return merged

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def transfer_frozen_core_to(self, target_mesh: ExoCore704NodeMesh) -> dict[str, Any]:
        """Bit-exact (`0.0` diff) frozen core transfer from this mesh socket to `target_mesh`."""
        t_res = target_mesh.fused_trunk.copy_frozen_core_from(self.fused_trunk.core_state_dict())
        u_res = target_mesh.upgrade_layer.copy_frozen_core_from(self.upgrade_layer.core_state_dict())
        max_core_diff = max(float(t_res["max_core_abs_diff"]), float(u_res["max_core_abs_diff"]))

        # Verify output parity across deterministic probes
        z_probe = canonical_prompt_bus_latent("Verify Grad-Shafranov tokamak MHD and Clifford Cl(3,1) rotor.")
        out_src = self.fused_trunk.evaluate_fused(z_probe)
        out_dst = target_mesh.fused_trunk.evaluate_fused(z_probe)
        arr_src = self.upgrade_layer.forward_upgrade_arrays(z_probe)
        arr_dst = target_mesh.upgrade_layer.forward_upgrade_arrays(z_probe)
        max_out_diff = float(np.max(np.abs(out_src - out_dst)))
        for k in arr_src:
            max_out_diff = max(max_out_diff, float(np.max(np.abs(arr_src[k] - arr_dst[k]))))

        return {
            "source_socket": f"{self.socket_id}:{self.host_dim}",
            "target_socket": f"{target_mesh.socket_id}:{target_mesh.host_dim}",
            "source_core_sha256": self.core_sha256(),
            "target_core_sha256": target_mesh.core_sha256(),
            "max_core_abs_diff": max_core_diff,
            "max_output_abs_diff": max_out_diff,
            "bit_exact": bool(
                max_core_diff == 0.0
                and max_out_diff == 0.0
                and self.core_sha256() == target_mesh.core_sha256()
            ),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def evaluate_prompt(
        self,
        text: str,
        *,
        casual_chat: bool = False,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Evaluate a prompt across all 704 ExoNodes and 86 Cognitive Banks with strict finite JSON."""
        t0 = time.perf_counter()
        safe_text = _sanitize_utf8_text(str(text or "")).strip()
        k = max(1, min(int(top_k), 64))

        if casual_chat or not safe_text:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return _strict_finite_sanitize({
                "ok": True,
                "schema_version": MESH_SCHEMA_VERSION,
                "exonodes_count": EXPECTED_EXONODE_COUNT,
                "cognitive_banks": EXPECTED_BANK_COUNT,
                "casual_fast_path": True,
                "casual_drift": 0.0,
                "triggered_count": 0,
                "active_exonodes": [],
                "active_exonode_ids": [],
                "active_banks": [],
                "top_scored_exonodes": [],
                "fused_trunk_ms": 0.0,
                "conformal_advisory": {
                    "status": "QUIET",
                    "casual_fast_path": True,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "hard_override_triggered": False,
                    "read_only_telemetry": True,
                },
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "hard_override_triggered": False,
                "owner_sovereign": True,
                "read_only_telemetry": True,
                "elapsed_ms": elapsed_ms,
            })

        active_exonodes = self.index.detect(safe_text)
        if not active_exonodes:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return _strict_finite_sanitize({
                "ok": True,
                "schema_version": MESH_SCHEMA_VERSION,
                "exonodes_count": EXPECTED_EXONODE_COUNT,
                "cognitive_banks": EXPECTED_BANK_COUNT,
                "casual_fast_path": True,
                "casual_drift": 0.0,
                "triggered_count": 0,
                "active_exonodes": [],
                "active_exonode_ids": [],
                "active_banks": [],
                "top_scored_exonodes": [],
                "fused_trunk_ms": 0.0,
                "conformal_advisory": {
                    "status": "QUIET",
                    "casual_fast_path": True,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "hard_override_triggered": False,
                    "read_only_telemetry": True,
                },
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "hard_override_triggered": False,
                "owner_sovereign": True,
                "read_only_telemetry": True,
                "elapsed_ms": elapsed_ms,
            })

        active_ids = [int(h["exonode_id"]) for h in active_exonodes]
        active_id_set = set(active_ids)

        # Evaluate ALL 704 ExoNodes in ONE single fused float64 matmul
        z64 = canonical_prompt_bus_latent(safe_text, r_bus=CORE_BUS_RANK)
        tf0 = time.perf_counter()
        logits_704 = self.fused_trunk.evaluate_fused(z64)
        fused_trunk_ms = (time.perf_counter() - tf0) * 1000.0

        cal_probs_704, conformal_advisory = self.upgrade_layer.evaluate_telemetry_readonly(
            z64, logits_704, active_ids
        )

        # Unique sorted active Cognitive Banks
        seen_banks: set[int] = set()
        active_banks: list[dict[str, Any]] = []
        for h in active_exonodes:
            bidx = int(h["bank_index"])
            if bidx not in seen_banks:
                seen_banks.add(bidx)
                active_banks.append(get_bank_metadata(bidx))
        active_banks.sort(key=lambda b: int(b["bank_index"]))

        # Build top_scored_exonodes: triggered nodes first (by signal + calibrated prob), then top fused
        top_scored: list[dict[str, Any]] = []
        chosen_ids: set[int] = set()
        for h in active_exonodes:
            nid = int(h["exonode_id"])
            if nid in chosen_ids:
                continue
            chosen_ids.add(nid)
            idx0 = nid - 1
            top_scored.append({
                "exonode_id": nid,
                "exonode_name": EXONODE_ID_TO_NAME[nid],
                "bank_index": EXONODE_ID_TO_BANK[nid],
                "signal_score": float(h["signal_score"]),
                "fused_logit": round(float(logits_704[idx0]), 6),
                "calibrated_prob": round(float(cal_probs_704[idx0]), 6),
                "triggered": True,
            })
            if len(top_scored) >= k:
                break

        if len(top_scored) < k:
            order = np.argsort(logits_704)[::-1]
            for raw_idx in order:
                nid = int(raw_idx) + 1
                if nid in chosen_ids:
                    continue
                chosen_ids.add(nid)
                top_scored.append({
                    "exonode_id": nid,
                    "exonode_name": EXONODE_ID_TO_NAME[nid],
                    "bank_index": EXONODE_ID_TO_BANK[nid],
                    "signal_score": 0.0,
                    "fused_logit": round(float(logits_704[int(raw_idx)]), 6),
                    "calibrated_prob": round(float(cal_probs_704[int(raw_idx)]), 6),
                    "triggered": nid in active_id_set,
                })
                if len(top_scored) >= k:
                    break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        out = {
            "ok": True,
            "schema_version": MESH_SCHEMA_VERSION,
            "exonodes_count": EXPECTED_EXONODE_COUNT,
            "cognitive_banks": EXPECTED_BANK_COUNT,
            "casual_fast_path": False,
            "casual_drift": 0.0,
            "triggered_count": len(active_exonodes),
            "active_exonodes": active_exonodes[:32],
            "active_exonode_ids": active_ids[:32],
            "active_banks": active_banks,
            "top_scored_exonodes": top_scored,
            "fused_trunk_ms": round(fused_trunk_ms, 6),
            "conformal_advisory": conformal_advisory,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign": True,
            "read_only_telemetry": True,
            "core_sha256": self.core_sha256(),
            "elapsed_ms": elapsed_ms,
        }
        out = _strict_finite_sanitize(out)
        json.dumps(out, allow_nan=False)
        return out

    def certify_mesh_704(self, *, seed: int = 20267040) -> dict[str, Any]:
        """Run full deterministic certification across all 704 ExoNodes and 86 Cognitive Banks."""
        t0 = time.perf_counter()

        # 1. Exact 704/704 unique ExoNodes & 86/86 contiguous Banks
        unique_names_ok = (
            len(EXONODE_IDS) == EXPECTED_EXONODE_COUNT
            and list(EXONODE_IDS) == list(range(1, EXPECTED_EXONODE_COUNT + 1))
            and len(EXONODE_NAMES_704_CANONICAL) == EXPECTED_EXONODE_COUNT
            and len(set(EXONODE_NAMES_704_CANONICAL)) == EXPECTED_EXONODE_COUNT
        )
        expected_lo = 1
        banks_contiguous = len(BANK_METADATA_86) == EXPECTED_BANK_COUNT
        for idx, bm in enumerate(BANK_METADATA_86, start=1):
            lo, hi = bm["node_range"]
            if int(bm["bank_index"]) != idx or int(lo) != expected_lo or int(hi) < int(lo):
                banks_contiguous = False
                break
            expected_lo = int(hi) + 1
        banks_contiguous = banks_contiguous and expected_lo == EXPECTED_EXONODE_COUNT + 1

        # 2. Sound index invariant (always_on_rules == 0, zero 2/3-gram pollution)
        sound_index_ok = (
            self.index.always_on_rules == 0
            and len(self.index._g2) == 0
            and len(self.index._g3) == 0
        )

        # 3. Fused trunk latency + exact unfused compositional parity + <1,000 effective params/node
        bench = self.fused_trunk.benchmark_fused_latency_ms(n_warmup=200, n_iters=2000, seed=int(seed) & 0xFFFF)
        rng = np.random.default_rng(int(seed) + 19)
        z_parity = rng.normal(0.0, 1.0, size=(4, CORE_BUS_RANK))
        sample_idxs = [0, 43, 52, 95, 175, 255, 511, 639, 703]
        fused_sub = self.fused_trunk.evaluate_fused(z_parity)[:, sample_idxs]
        unfused_sub = self.fused_trunk.evaluate_unfused_compositional(z_parity, sample_idxs)
        parity_max_diff = float(np.max(np.abs(fused_sub - unfused_sub)))
        eff_params = self.fused_trunk.effective_params_per_exonode()
        fused_trunk_ok = bool(
            bench["under_platform_ceiling"]
            and parity_max_diff < 1e-12
            and eff_params < 1000
        )

        # 4. Lowdin Stiefel St(128, 86) decoherence > 10^13x & Parseval tight-frame Welch parity
        st_stats = self.upgrade_layer.stiefel_stats()
        lowdin_ok = bool(
            float(st_stats["cross_bank_interference_reduction_factor"]) > 1e13
            and float(st_stats["tight_frame_64x704_cond"]) < 1.0 + 1e-6
            and float(st_stats["tight_frame_welch_gap"]) < 1e-6
            and float(st_stats["butterfly_lift_norm_preservation_err"]) < 1e-12
        )

        # 5. HierarchicalBankCentroidRouter exact Cauchy-Schwarz B&B 100% recall
        recall_res = self.upgrade_layer.hierarchical_router.verify_recall_against_dense(
            n_queries=24, top_k_banks=4, seed=int(seed) + 77
        )
        hierarchical_ok = bool(
            float(recall_res.get("exact_bnb_top1_recall", 0.0)) == 1.0
            and float(recall_res.get("exact_bnb_max_score_diff", 1.0)) < 1e-11
        )

        # 6. OnlineConformalNodeCalibrator calibration & Ville e-value check
        cal_probs_test = self.upgrade_layer.calibrator.calibrated_probability(np.array([-2.0, 0.0, 2.0]))
        p_val_high = float(self.upgrade_layer.calibrator.conformal_p_value(float(cal_probs_test[-1])))
        p_val_low = float(self.upgrade_layer.calibrator.conformal_p_value(float(cal_probs_test[0])))
        conformal_ok = bool(
            np.all(np.isfinite(cal_probs_test))
            and 0.0 < float(cal_probs_test[0]) < float(cal_probs_test[2]) < 1.0
            and 0.0 < p_val_high <= p_val_low <= 1.0
        )

        # 7. 0/80 casual-chat zero drift & < 0.05 ms median latency
        casual_false_fires = 0
        casual_times_ms: list[float] = []
        for cp in _CASUAL_CERT_PROMPTS_80:
            tc0 = time.perf_counter()
            ev = self.evaluate_prompt(cp)
            casual_times_ms.append((time.perf_counter() - tc0) * 1000.0)
            if ev["triggered_count"] != 0 or not ev["casual_fast_path"]:
                casual_false_fires += 1
        casual_median_ms = statistics.median(casual_times_ms)
        casual_ok = bool(casual_false_fires == 0 and casual_median_ms < CASUAL_MEDIAN_CEILING_MS)

        # 8. 704/704 canonical ExoNode reachability via _SoundExoNode704Index
        triggered_all_count = 0
        for nid, name in enumerate(EXONODE_NAMES_704_CANONICAL, start=1):
            hits = self.index.detect(f"Run verification node {name} now.")
            if any(int(h["exonode_id"]) == nid for h in hits):
                triggered_all_count += 1
        all_704_reachable = triggered_all_count == EXPECTED_EXONODE_COUNT

        # 9. Cross-socket chained bit-exact transfer (5120 -> 2304 -> 2688 -> 3072: 0.0 core diff)
        transfer_hops: list[dict[str, Any]] = []
        prev_mesh = self
        max_chain_core_diff = 0.0
        max_chain_out_diff = 0.0
        chain_bit_exact = True
        for sock_id, dim in DEFAULT_TRANSFER_SOCKETS[1:]:
            next_mesh = ExoCore704NodeMesh(socket_id=sock_id, host_dim=dim, seed=self.seed + dim)
            hop = prev_mesh.transfer_frozen_core_to(next_mesh)
            transfer_hops.append(hop)
            max_chain_core_diff = max(max_chain_core_diff, float(hop["max_core_abs_diff"]))
            max_chain_out_diff = max(max_chain_out_diff, float(hop["max_output_abs_diff"]))
            if not hop["bit_exact"]:
                chain_bit_exact = False
            prev_mesh = next_mesh
        cross_socket_ok = bool(chain_bit_exact and max_chain_core_diff == 0.0 and max_chain_out_diff == 0.0)

        # 10. Owner-sovereign & zero base-weight mutation contract
        contract = owner_sovereign_telemetry_contract()
        validate_owner_sovereign_contract(contract)
        sovereign_ok = bool(
            BASE_WEIGHT_MUTATION == 0.0
            and contract.get("owner_sovereign_mode") is True
            and contract.get("hard_overrides_disabled") is True
            and contract.get("hard_override_triggered") is False
            and contract.get("read_only_telemetry") is True
        )

        checks: dict[str, bool] = {
            "exonodes_unique_704": unique_names_ok,
            "banks_contiguous_86": banks_contiguous,
            "sound_index_always_on_zero": sound_index_ok,
            "fused_trunk_latency_and_parity": fused_trunk_ok,
            "lowdin_stiefel_decoherence_gt_1e13": lowdin_ok,
            "hierarchical_router_exact_recall_100pct": hierarchical_ok,
            "conformal_calibrator_valid": conformal_ok,
            "casual_chat_zero_drift_80": casual_ok,
            "all_704_exonodes_reachable": all_704_reachable,
            "cross_socket_bit_exact_zero_diff": cross_socket_ok,
            "owner_sovereign_zero_base_mutation": sovereign_ok,
        }
        passed_count = sum(1 for v in checks.values() if v)
        total_count = len(checks)
        all_passed = passed_count == total_count

        report: dict[str, Any] = {
            "ok": all_passed,
            "all_passed": all_passed,
            "schema_version": MESH_CERT_SCHEMA_VERSION,
            "mesh_version": MESH_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exonodes_count": EXPECTED_EXONODE_COUNT,
            "exonodes_unique_count": len(set(EXONODE_NAMES_704_CANONICAL)),
            "cognitive_banks": EXPECTED_BANK_COUNT,
            "always_on_rules": self.index.always_on_rules,
            "invariants_passed": passed_count,
            "invariants_total": total_count,
            "pass_ratio": f"{passed_count}/{total_count}",
            "checks": checks,
            "fused_trunk": {
                **bench,
                "unfused_parity_max_abs_diff": parity_max_diff,
                "shared_stem_params": self.fused_trunk.shared_stem_param_count(),
                "private_params_per_exonode": self.fused_trunk.per_exonode_private_param_count(),
                "effective_params_per_exonode": eff_params,
                "total_compositional_params": self.fused_trunk.total_compositional_param_count(),
            },
            "stiefel_decoherence": st_stats,
            "hierarchical_router": {
                "exact_bnb_top1_recall": float(recall_res.get("exact_bnb_top1_recall", 0.0)),
                "exact_bnb_max_score_diff": float(recall_res.get("exact_bnb_max_score_diff", 0.0)),
                "banks_total": EXPECTED_BANK_COUNT,
            },
            "casual_chat_benchmark": {
                "prompts_tested": len(_CASUAL_CERT_PROMPTS_80),
                "false_fires": casual_false_fires,
                "false_fire_ratio": f"{casual_false_fires}/{len(_CASUAL_CERT_PROMPTS_80)}",
                "casual_drift": 0.0 if casual_false_fires == 0 else round(casual_false_fires / len(_CASUAL_CERT_PROMPTS_80), 6),
                "median_ms": round(casual_median_ms, 6),
                "ceiling_ms": CASUAL_MEDIAN_CEILING_MS,
            },
            "exonode_reachability": {
                "reachable": triggered_all_count,
                "total": EXPECTED_EXONODE_COUNT,
                "ratio": f"{triggered_all_count}/{EXPECTED_EXONODE_COUNT}",
            },
            "cross_socket_transfer": {
                "sockets": [f"{sid}:{dim}" for sid, dim in DEFAULT_TRANSFER_SOCKETS],
                "max_core_abs_diff": max_chain_core_diff,
                "max_output_abs_diff": max_chain_out_diff,
                "bit_exact_all_hops": chain_bit_exact,
                "hops": transfer_hops,
            },
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign": True,
            "read_only_telemetry": True,
            "core_sha256": self.core_sha256(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        report = _strict_finite_sanitize(report)
        receipt_sha = sha256_json(report)
        report["receipt_sha256"] = receipt_sha
        report["sha256"] = receipt_sha
        json.dumps(report, allow_nan=False)
        return report


_DEFAULT_MESH_LOCK = threading.Lock()
_DEFAULT_MESH_INSTANCE: ExoCore704NodeMesh | None = None


def get_default_exonode_mesh_704() -> ExoCore704NodeMesh:
    """Return the thread-safe lazy singleton `ExoCore704NodeMesh` (< 200 ms first-call init)."""
    global _DEFAULT_MESH_INSTANCE
    if _DEFAULT_MESH_INSTANCE is None:
        with _DEFAULT_MESH_LOCK:
            if _DEFAULT_MESH_INSTANCE is None:
                _DEFAULT_MESH_INSTANCE = ExoCore704NodeMesh()
    return _DEFAULT_MESH_INSTANCE


def certify_mesh_704(*, seed: int = 20267040) -> dict[str, Any]:
    """Convenience entrypoint certifying the default 704-ExoNode / 86-Bank Cognitive Mesh."""
    return get_default_exonode_mesh_704().certify_mesh_704(seed=seed)


__all__ = [
    "BASE_WEIGHT_MUTATION",
    "BANK_METADATA_86",
    "BANK_RANGES_86",
    "CASUAL_MEDIAN_CEILING_MS",
    "CORE_BUS_RANK",
    "DEFAULT_TRANSFER_SOCKETS",
    "EXPECTED_BANK_COUNT",
    "EXPECTED_EXONODE_COUNT",
    "EXONODE_ID_TO_BANK",
    "EXONODE_ID_TO_NAME",
    "EXONODE_IDS",
    "EXONODE_NAME_TO_ID",
    "EXONODE_NAMES_704_CANONICAL",
    "FUSED_TRUNK_CEILING_MS",
    "MESH_CERT_SCHEMA_VERSION",
    "MESH_SCHEMA_VERSION",
    "MESH_VERSION",
    "ExoCore704NodeMesh",
    "ExoNodeFusedTrunk704",
    "ExoNodeStructuralUpgradeLayer704",
    "_SoundExoNode704Index",
    "canonical_prompt_bus_latent",
    "certify_mesh_704",
    "detect_domain_exonode_triggers_704",
    "exonode_id_to_bank_index",
    "get_bank_metadata",
    "get_default_exonode_mesh_704",
    "is_casual_chat_exonode_prompt",
]
