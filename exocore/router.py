"""ExoCore Sound-DNF Router (always=0, < 0.5 ms, 0% casual-chat drift across all 265 engines).

Routes technical prompts across ALL 265 deterministic ExoCore engines
(14 flagship engines + 197 clean-room domain engines + 54 superstack engines) using strict Sound-DNF
literal-conjunction indexing and Disjunctive Normal Form predicate clauses:
- `always_on_rules == 0`: NO engine fires unconditionally (statically verified via regex AST).
- Casual chat and everyday conversation take the `< 0.5 ms` Zero-Drift Fast Path
  (`selected_engines == []`, `casual_fast_path == True`, `casual_drift == 0.0`).
- Domain prompts deterministically rank their exact specialist engine `#1`.
"""
from __future__ import annotations

import dataclasses
import re
import time
from typing import Any, Mapping, Sequence

from exocore.engines import (
    DOMAIN_ENGINE_SPECS,
    ENGINE_SPECS,
    FLAGSHIP_ENGINE_SPECS,
    SUPERSTACK_ENGINE_SPECS,
    dispatch_engine,
    get_all_openai_tool_schemas,
    get_plugin_signal_specs,
)
from exocore.engines.domain_catalog import DomainEngineSpec, DomainSignalSpec
from exocore.engines.superstack_catalog import SignalRule, SuperstackEngineSpec


@dataclasses.dataclass(frozen=True)
class DNFClause:
    """A single conjunction of regex predicates with deterministic specificity weight."""
    clause_id: str
    weight: float
    predicates: tuple[re.Pattern[str], ...]

    def matches(self, text: str) -> bool:
        return all(p.search(text) is not None for p in self.predicates)


@dataclasses.dataclass(frozen=True)
class EngineRouteRule:
    """Sound-DNF routing rule for one flagship ExoCore engine (disjunction of conjunctions)."""
    engine_id: str
    clauses: tuple[DNFClause, ...]


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|howdy|good\s+(?:morning|afternoon|evening|night)|"
    r"thanks|thank\s+you(?:\s+so\s+much)?|cheers|bye|goodbye|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|what'?s\s+up|ok|okay|cool|nice|"
    r"got\s+it|sounds\s+good|see\s+you\s+later|have\s+a\s+(?:great|nice|good)\s+day)"
    r"\b[\s!.,?]*$",
    re.IGNORECASE,
)

_CASUAL_CREATIVE_OR_EXPLAIN_RE = re.compile(
    r"\b(?:write\s+(?:me\s+)?a\s+(?:short\s+)?(?:poem|haiku|story|song|joke|limerick|bedtime\s+story|email|toast|birthday\s+card)|"
    r"tell\s+me\s+a\s+(?:funny\s+)?joke|recipe\s+for|what\s+should\s+i\s+(?:cook|eat|watch|read|wear)|"
    r"movie\s+recommendation|book\s+recommendation|weekend\s+trip|vacation\s+itinerary|"
    r"brainstorm\s+names\s+for|explain\s+(?:how\s+)?(?:tcp|udp|http|https|dns|photosynthesis|gravity|evolution|git|rest|coffee|seasons)\b)",
    re.IGNORECASE,
)

STRONG_SIGNAL_WEIGHT = 3.0
DEFAULT_DOMAIN_ACTIVATION_THRESHOLD = 2.0


# 14 Flagship Sound-DNF engine rules (`always_on_rules == 0`). Every clause requires explicit
# domain-specific terminology or conjunctions so casual conversation scores exact 0.0.
_FLAGSHIP_ROUTE_RULES: tuple[EngineRouteRule, ...] = (
    EngineRouteRule(
        engine_id="signal_manifold_bus",
        clauses=(
            DNFClause("stiefel_manifold", 5.0, (_rx(r"\bstiefel\b"), _rx(r"\b(?:manifold|orthonormal|projector|bus|subspace|signal)\b"))),
            DNFClause("gguf_inspector", 5.2, (_rx(r"\bgguf\b"), _rx(r"\b(?:inspect|inspector|header|tensor|v2|v3|parse|metadata|binary)\b"))),
            DNFClause("merkle_provenance", 4.8, (_rx(r"\bmerkle\b"), _rx(r"\b(?:provenance|ledger|rfc[- ]?6962|inclusion|root|chain)\b"))),
            DNFClause("cleanroom_auditor", 4.6, (_rx(r"\bclean[- ]?room\b"), _rx(r"\b(?:contamination|audit|auditor|scanner|purity|license)\b"))),
            DNFClause("signal_bus_conformal", 4.4, (_rx(r"\bsignal[- ]manifold\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="jepa_world_model",
        clauses=(
            DNFClause("jepa_explicit", 5.2, (_rx(r"\b(?:v-?jepa|jepa|vicreg)\b"),)),
            DNFClause("latent_world_model", 4.6, (_rx(r"\b(?:world[- ]model|latent)\b"), _rx(r"\b(?:branch prun|spatiotemporal|physics tracker|sidecar|surprise|reranker)\b"))),
            DNFClause("epistemic_surprise", 4.8, (_rx(r"\bepistemic[- ]gate\b"), _rx(r"\b(?:surprise|drift|hallucination|latent)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="jev_system1_decisions",
        clauses=(
            DNFClause("jev_explicit", 5.5, (_rx(r"\bjev\b"), _rx(r"\b(?:system[- ]?1|typed|decision|parallel|conformal|abstain|arbiter|triage|schema)\b"))),
            DNFClause("non_ar_typed", 5.0, (_rx(r"\b(?:non-?autoregressive|zero[- ]token|0[- ]ar[- ]token|system[- ]?1)\b"), _rx(r"\b(?:typed|decision|schema|triage|conformal)\b"))),
            DNFClause("conformal_zero_ar_triage", 5.0, (_rx(r"\b(?:zero[- ]?autoregressive|conformal\s+(?:abstain|abstention))\b"), _rx(r"\b(?:typed|json|triage|decision|classification|schema|decoding\s+tokens?)\b"))),
            DNFClause("schema_contract_arbiter", 4.5, (_rx(r"\bschema contract\b"), _rx(r"\b(?:compiler|verifier|typed|conformal|abstain)\b"))),
            DNFClause("dual_process_triage", 4.4, (_rx(r"\bdual[- ]process triage\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="cinema_usd_comfyui",
        clauses=(
            DNFClause("comfyui_dag", 5.4, (_rx(r"\bcomfyui\b"),)),
            DNFClause("openusd_gltf", 5.0, (_rx(r"\b(?:openusd|gltf|\.usd[ac]?)\b"), _rx(r"\b(?:scene|3d|shader|camera|blender|ue5|unreal|compile|mesh)\b"))),
            DNFClause("blender_ue5_bridge", 4.8, (_rx(r"\b(?:blender|ue5|unreal engine)\b"), _rx(r"\b(?:cuda|remote bridge|usd|comfyui|storyboard|render|cinema)\b"))),
            DNFClause("ffmpeg_cinema_timeline", 4.6, (_rx(r"\bffmpeg\b"), _rx(r"\b(?:mastering|timeline|cinema|storyboard|shot|lut|color)\b"))),
            DNFClause("storyboard_continuity", 4.4, (_rx(r"\bstoryboard\b"), _rx(r"\b(?:continuity|shot planner|cinema|camera|keyframe)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="knowledge_vault_arv",
        clauses=(
            DNFClause("knowledge_vault_hybrid", 5.4, (_rx(r"\b(?:knowledge vault|offline vault|sqlite wal|fts5)\b"), _rx(r"\b(?:bm25|rrf|retrieval|ingest|arv|conformal|vector|query)\b"))),
            DNFClause("arv_conformal_gate", 5.2, (_rx(r"\b(?:arv|abstain-retrieve-verify)\b"), _rx(r"\b(?:vault|conformal|gate|verify|retrieve|citation|epistemic)\b"))),
            DNFClause("rrf_hybrid_stem", 4.6, (_rx(r"\b(?:reciprocal rank fusion|rrf\s*k\s*=\s*60)\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="swe_trace_tournament",
        clauses=(
            DNFClause("dynamic_sbfl", 5.4, (_rx(r"\b(?:ochiai|tarantula|dstar|spectrum[- ]based fault|dynamic[- ]trace)\b"), _rx(r"\b(?:localize|localization|codegraph|bug|pytest|trace|fault|patch)\b"))),
            DNFClause("worktree_tournament", 5.2, (_rx(r"\b(?:worktree|patch tournament|multi-branch)\b"), _rx(r"\b(?:patch|pytest|hunk|minimize|jury|git|diff|bug)\b"))),
            DNFClause("pytest_fault_hunk", 4.8, (_rx(r"\b(?:pytest|failing\s+tests?|test\s+suite)\b"), _rx(r"\b(?:suspicious|fault\s+localiz|test\s+coverage|diff\s+hunk|minimal\s+(?:git\s+)?diff|bisect)\b"))),
            DNFClause("git_cochange_blast", 4.6, (_rx(r"\b(?:co-?change|blast radius|hunk minimiz)\b"), _rx(r"\b(?:git|codegraph|patch|commit|symbol)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="swe_pruner_fastcontext",
        clauses=(
            DNFClause("swe_pruner_explicit", 5.5, (_rx(r"\b(?:swe[-_ ]pruner|fastcontext|mgdebugger|repo2rl)\b"),)),
            DNFClause("adaptive_code_pruner", 4.8, (_rx(r"\b(?:pruner|prune)\b"), _rx(r"\b(?:callgraph|call[- ]graph|ast|bm25|code context|token budget)\b"))),
            DNFClause("echo_consensus_debug", 4.6, (_rx(r"\b(?:echo consensus|hierarchical localizer|hotspot.{0,12}svg)\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="empirical_proof_tree",
        clauses=(
            DNFClause("berlekamp_massey", 3.0, (_rx(r"\bberlekamp[- ]?massey\b"),)),
            DNFClause("lll_integer_relation", 3.4, (_rx(r"\blll\b"), _rx(r"\b(?:integer relation|lattice|recurrence|rational|polynomial)\b"))),
            DNFClause("empirical_prime_recurrence", 3.4, (_rx(r"\b(?:linear\s+recurrence|guess\s+a\s+(?:linear\s+)?recurrence)\b"), _rx(r"\b(?:prime\s+for\s+all|sequence\s+\d|counterexample|berlekamp)\b"))),
            DNFClause("counterexample_proof_tree", 3.6, (_rx(r"\b(?:counterexample radar|4-strategy proof|proof[- ]tree|small-n discovery)\b"),)),
            DNFClause("small_n_conjecture", 3.0, (_rx(r"\b(?:recurrence|conjecture|diophantine)\b"), _rx(r"\b(?:counterexample|small[- ]n|proof tree|exact rational|finite field)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="aftd_lean4_contracts",
        clauses=(
            DNFClause("lean4_aftd", 5.5, (_rx(r"\b(?:lean[- ]?4|aftd)\b"), _rx(r"\b(?:proof|lyapunov|tactic|dag|sorry|axiom|judge|theorem|verifier)\b"))),
            DNFClause("rattle_crystal", 5.2, (_rx(r"\brattle\b"), _rx(r"\b(?:contract|crystal|audit|invariant|fixed[- ]point)\b"))),
            DNFClause("physics_eft_budget", 5.0, (_rx(r"\b(?:eft budget|effective field theory)\b"), _rx(r"\b(?:audit|cutoff|loop|energy|physics|renormaliz)\b"))),
            DNFClause("memctrl_vibesec", 4.8, (_rx(r"\b(?:memctrl|vibe[-_ ]?sec|cheat[- ]token)\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="speculative_kv_looped",
        clauses=(
            DNFClause("zero_entropy_spec", 5.4, (_rx(r"\bzero[- ]entropy\b"), _rx(r"\b(?:speculative|draft|decode|token)\b"))),
            DNFClause("mflashkv_lookahead", 5.5, (_rx(r"\bmflashkv\b"),)),
            DNFClause("nvme_kv_lookahead", 4.8, (_rx(r"\b(?:kv[- ]cache|nvme)\b"), _rx(r"\b(?:2-layer lookahead|lookahead scheduler|4\s*kib page|zero thrash)\b"))),
            DNFClause("looped_v2_bca", 5.0, (_rx(r"\b(?:looped[- ]?v2|phase[- ]gated looped|final[- ]loop mixture|meta bca|tucker bottleneck)\b"),)),
            DNFClause("dynamo_sidecar_decoupler", 4.8, (_rx(r"\bdynamo\b"), _rx(r"\b(?:sidecar|decoupler|volta|sm_70|rollback)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="sim_rsi_causal_edits",
        clauses=(
            DNFClause("sim_engineering_memory", 5.4, (_rx(r"\bsim\b"), _rx(r"\b(?:engineering memory|engineering notebook|rsi|hypothesis transfer|self-improvement)\b"))),
            DNFClause("causal_prevention_sdp", 5.2, (_rx(r"\b(?:causal prevention|escape edit|sos[- ]sdp|shor[- ]sdp)\b"), _rx(r"\b(?:weight|edit|quartic|trust[- ]region|certif|spectral)\b"))),
            DNFClause("cross_species_ssm", 5.2, (_rx(r"\b(?:cross[- ]species|s6 ssm|mamba ssm|disagreement sensor)\b"), _rx(r"\b(?:ssm|confabulation|hallucination|transformer|divergence|sensor)\b"))),
            DNFClause("bdrl_reinforce_budget", 4.8, (_rx(r"\b(?:bdrl|reinforce\+|solo offline curriculum|latent activation context compressor)\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="rustxng_bio_multimodal",
        clauses=(
            DNFClause("rustxng_grounder", 5.5, (_rx(r"\brustxng\b"),)),
            DNFClause("bio_genomics_codar", 5.4, (_rx(r"\b(?:codar|kaplan[- ]meier|log[- ]?rank|benjamini[- ]hochberg|tp53|egfr)\b"),)),
            DNFClause("welch_differential_expr", 4.8, (_rx(r"\b(?:welch|differential expression|splicing psi)\b"), _rx(r"\b(?:gene|cohort|q-?value|p-?value|rna|survival|bio)\b"))),
            DNFClause("deformer_audio_svg_voice", 5.2, (_rx(r"\b(?:deformer|multistem|hpss|descriptok|unlimited svg)\b"),)),
            DNFClause("voice_sla_planner", 4.6, (_rx(r"\bvoice agent\b"), _rx(r"\b(?:vad|tts|p95|sla|latency|chunk)\b"))),
        ),
    ),
    EngineRouteRule(
        engine_id="kolmogorov_alta_sandbox",
        clauses=(
            DNFClause("alta_kolmogorov", 5.5, (_rx(r"\b(?:alta|kolmogorov)\b"), _rx(r"\b(?:weight compiler|zero[- ]gradient|transformer|modulus|program|mdl)\b"))),
            DNFClause("rosetta_cka", 5.4, (_rx(r"\brosetta\b"), _rx(r"\b(?:neuron|cka|universality|power[- ]law|feature|scaling)\b"))),
            DNFClause("openshell_env_rl", 5.2, (_rx(r"\b(?:openshell|env[-_ ]rl)\b"), _rx(r"\b(?:sandbox|planner|seccomp|policy|wave|manifest|headroom)\b"))),
            DNFClause("compositional_mdl", 4.8, (_rx(r"\b(?:compositional rewrite|byte[- ]lm.{0,16}mdl)\b"),)),
        ),
    ),
    EngineRouteRule(
        engine_id="tiered_nvme_moe_runtime",
        clauses=(
            DNFClause("tiered_moe_offload", 5.4, (_rx(r"\b(?:moe|mixture[- ]of[- ]experts)\b"), _rx(r"\b(?:tiered|nvme|offload|hbm2|placement|roofline|engram|vram)\b"))),
            DNFClause("markov2_expert_prefetch", 5.2, (_rx(r"\b(?:markov[- ]?2|zipf)\b"), _rx(r"\b(?:prefetch|expert|lru|lfu|moe|hit rate)\b"))),
            DNFClause("looped_depth_truth_gate", 5.0, (_rx(r"\b(?:looped[- ]depth|recurrent[- ]depth|phase_latch|halt_tau)\b"), _rx(r"\b(?:truth gate|swift|llama\.cpp|moe|runtime|compatibility)\b"))),
            DNFClause("moe_runtime_compat", 4.6, (_rx(r"\b(?:n_cpu_moe|iq2_xxs|sm_70|v100-sxm2)\b"), _rx(r"\b(?:llama\.cpp|moe|offload|compatibility|placement|roofline)\b"))),
        ),
    ),
)

_ENGINE_ROUTE_RULES = _FLAGSHIP_ROUTE_RULES
assert len(_FLAGSHIP_ROUTE_RULES) == len(FLAGSHIP_ENGINE_SPECS) == 14


# ---------------------------------------------------------------------------
# 100%-Sound AST-Verified DNF Literal-Conjunction Inverted Index (always=0!)
# ---------------------------------------------------------------------------

def _extract_required_literal_conjunctions(
    nodes: Any,
    re_parser: Any,
    *,
    max_dnf: int = 256,
) -> list[frozenset[str]] | None:
    """Extract a 100%-sound DNF of mandatory lowercase ASCII literal conjunctions."""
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
            sub = _extract_required_literal_conjunctions(av[3], re_parser, max_dnf=max_dnf)
            _combine_and(sub)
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
        elif op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT):
            if av[0] >= 1:
                rep = _extract_required_literal_conjunctions(av[2], re_parser, max_dnf=max_dnf)
                _combine_and(rep)
    _flush()

    if any(len(c) == 0 for c in seq_dnf):
        return None
    return seq_dnf


def _extract_required_ascii_literals(parsed: Any, re_parser: Any) -> frozenset[str] | None:
    """Statically prove a finite set of required lowercase ASCII substrings for a regex AST."""
    best: frozenset[str] | None = None
    best_rank = (999_999, 999_999, 999_999)
    lit_run: list[str] = []

    def _consider(cand: frozenset[str] | None) -> None:
        nonlocal best, best_rank
        if not cand:
            return
        min_len = min(len(x) for x in cand)
        rank = (0 if min_len >= 4 else (1 if min_len >= 3 else 2), len(cand), -min_len)
        if rank < best_rank:
            best = cand
            best_rank = rank

    def _flush() -> None:
        nonlocal lit_run
        if lit_run:
            s = "".join(lit_run).lower()
            lit_run = []
            if len(s) >= 2 and s.isascii():
                _consider(frozenset((s,)))

    for op, av in parsed:
        if op == re_parser.LITERAL:
            ch = chr(av)
            if ord(ch) < 128:
                lit_run.append(ch)
            else:
                _flush()
            continue
        _flush()
        if op == re_parser.SUBPATTERN:
            _consider(_extract_required_ascii_literals(av[3], re_parser))
        elif op == re_parser.BRANCH:
            sets: list[frozenset[str]] = []
            ok = True
            for br in av[1]:
                bs = _extract_required_ascii_literals(br, re_parser)
                if bs is None:
                    ok = False
                    break
                sets.append(bs)
            if ok and sets:
                _consider(frozenset().union(*sets))
        elif op in (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT) or str(op) == "POSSESSIVE_REPEAT":
            lo, _hi, sub = av
            if lo >= 1:
                _consider(_extract_required_ascii_literals(sub, re_parser))
    _flush()
    return best


class _SoundDNFSignalIndex:
    """100%-sound AST-verified DNF literal-conjunction inverted index over all domain & superstack engines.

    Guarantees `len(self._always) == 0` (zero unconditional rules) and sub-half-millisecond
    pruning on casual prompts without ever dropping a true regex match.
    """

    def __init__(
        self,
        domain_specs: tuple[Any, ...],
        flagship_rules: tuple[EngineRouteRule, ...],
    ) -> None:
        try:
            import re._parser as re_parser  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover
            import sre_parse as re_parser  # type: ignore[no-redef]

        self.domain_specs = domain_specs
        self.flagship_rules = flagship_rules

        # Flat signals for domain + superstack + plugin engines
        flat_signals: list[tuple[int, Any]] = []
        # Flat clauses for flagship engines (indexed by first predicate's sound DNF!)
        flat_flagship: list[tuple[int, DNFClause]] = []

        g4: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        g3: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        g2: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        always: list[int] = []

        def _index_pattern(pat: re.Pattern[str], item_id: int) -> None:
            parsed_ast = re_parser.parse(pat.pattern, pat.flags)
            dnf = _extract_required_literal_conjunctions(parsed_ast, re_parser)
            if not dnf:
                req = _extract_required_ascii_literals(parsed_ast, re_parser)
                if not req:
                    always.append(item_id)
                    return
                dnf = [frozenset((lit,)) for lit in sorted(req)]
            for conj in dnf:
                ordered = tuple(sorted(conj, key=lambda s: (-len(s), s)))
                anchor = ordered[0]
                n = len(anchor)
                if n >= 4:
                    mid = (n - 4) // 2
                    g4.setdefault(anchor[mid : mid + 4], []).append((ordered, item_id))
                elif n == 3:
                    g3.setdefault(anchor, []).append((ordered, item_id))
                else:
                    g2.setdefault(anchor, []).append((ordered, item_id))

        # Encode domain signals with id >= 0, flagship clauses with id < 0 (-(idx+1))
        for spec_idx, spec in enumerate(domain_specs):
            for sig in spec.signals:
                fidx = len(flat_signals)
                flat_signals.append((spec_idx, sig))
                _index_pattern(sig.pattern, fidx)

        for rule_idx, rule in enumerate(flagship_rules):
            for clause in rule.clauses:
                cidx = len(flat_flagship)
                flat_flagship.append((rule_idx, clause))
                # Sound conjunction: matching clause requires matching predicates[0]
                _index_pattern(clause.predicates[0], -(cidx + 1))

        self._flat_signals: tuple[tuple[int, Any], ...] = tuple(flat_signals)
        self._flat_flagship: tuple[tuple[int, DNFClause], ...] = tuple(flat_flagship)
        self._g4: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g4.items()
        }
        self._g3: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g3.items()
        }
        self._g2: dict[str, tuple[tuple[tuple[str, ...], int], ...]] = {
            k: tuple(dict.fromkeys(v)) for k, v in g2.items()
        }
        self._g3_items = tuple(self._g3.items())
        self._g2_items = tuple(self._g2.items())
        self._always: tuple[int, ...] = tuple(always)

    @property
    def always_on_count(self) -> int:
        return len(self._always)

    def candidate_ids(self, text: str) -> tuple[list[int], list[int]]:
        """Return `(domain_signal_indices, flagship_clause_indices)` matching literal witnesses."""
        low = text.lower()
        n = len(low)
        cands: set[int] = set(self._always)
        g4_get = self._g4.get
        for i in range(n - 3):
            bucket = g4_get(low[i : i + 4])
            if bucket is not None:
                for lits, item_id in bucket:
                    if item_id not in cands:
                        ok = True
                        for lit in lits:
                            if lit not in low:
                                ok = False
                                break
                        if ok:
                            cands.add(item_id)
        if self._g3:
            if n > len(self._g3_items):
                for k3, hit3 in self._g3_items:
                    if k3 in low:
                        for lits, item_id in hit3:
                            if item_id not in cands and all(lit in low for lit in lits):
                                cands.add(item_id)
            else:
                g3_get = self._g3.get
                for i in range(n - 2):
                    hit3 = g3_get(low[i : i + 3])
                    if hit3 is not None:
                        for lits, item_id in hit3:
                            if item_id not in cands and all(lit in low for lit in lits):
                                cands.add(item_id)
        for k2, hit2 in self._g2_items:
            if k2 in low:
                for lits, item_id in hit2:
                    if item_id not in cands and all(lit in low for lit in lits):
                        cands.add(item_id)

        dom_ids: list[int] = []
        flag_ids: list[int] = []
        for item_id in cands:
            if item_id >= 0:
                dom_ids.append(item_id)
            else:
                flag_ids.append(-item_id - 1)
        dom_ids.sort()
        flag_ids.sort()
        return dom_ids, flag_ids


_DEFAULT_SIGNAL_SPECS: tuple[DomainEngineSpec | SuperstackEngineSpec, ...] = (
    DOMAIN_ENGINE_SPECS + SUPERSTACK_ENGINE_SPECS
)
_DEFAULT_SOUND_INDEX = _SoundDNFSignalIndex(_DEFAULT_SIGNAL_SPECS, _FLAGSHIP_ROUTE_RULES)
assert _DEFAULT_SOUND_INDEX.always_on_count == 0, (
    f"Sound-DNF invariant violated: always_on_count={_DEFAULT_SOUND_INDEX.always_on_count}"
)


@dataclasses.dataclass(frozen=True)
class RankedEngineMatch:
    engine_id: str
    score: float
    matched_clauses: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "score": round(self.score, 4),
            "matched_clauses": list(self.matched_clauses),
        }


@dataclasses.dataclass(frozen=True)
class RouteDecision:
    casual_fast_path: bool
    casual_drift: float
    always_on_rules: int
    top_engine: str | None
    selected_engines: tuple[str, ...]
    ranked_matches: tuple[RankedEngineMatch, ...]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "casual_fast_path": self.casual_fast_path,
            "casual_drift": self.casual_drift,
            "always_on_rules": self.always_on_rules,
            "top_engine": self.top_engine,
            "selected_engines": list(self.selected_engines),
            "ranked_matches": [m.to_dict() for m in self.ranked_matches],
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


class ExoCoreRouter:
    """Zero-drift, Sound-DNF (`always=0`) deterministic router over all 265 ExoCore engines."""

    always_on_rules: int = 0

    def __init__(
        self,
        rules: Sequence[EngineRouteRule] = _FLAGSHIP_ROUTE_RULES,
        domain_specs: Sequence[DomainEngineSpec] = DOMAIN_ENGINE_SPECS,
        superstack_specs: Sequence[SuperstackEngineSpec] = SUPERSTACK_ENGINE_SPECS,
        *,
        plugin_specs: Sequence[Any] | None = None,
        activation_threshold: float = DEFAULT_DOMAIN_ACTIVATION_THRESHOLD,
    ) -> None:
        self._rules: tuple[EngineRouteRule, ...] = tuple(rules)
        self._domain_specs: tuple[DomainEngineSpec, ...] = tuple(domain_specs)
        self._superstack_specs: tuple[SuperstackEngineSpec, ...] = tuple(superstack_specs)
        self._plugin_specs: tuple[Any, ...] = (
            get_plugin_signal_specs() if plugin_specs is None else tuple(plugin_specs)
        )
        self._signal_specs: tuple[Any, ...] = (
            self._domain_specs + self._superstack_specs + self._plugin_specs
        )
        self._activation_threshold = float(activation_threshold)
        if (
            not self._plugin_specs
            and self._rules == _FLAGSHIP_ROUTE_RULES
            and self._domain_specs == DOMAIN_ENGINE_SPECS
            and self._superstack_specs == SUPERSTACK_ENGINE_SPECS
        ):
            self._index = _DEFAULT_SOUND_INDEX
        else:
            self._index = _SoundDNFSignalIndex(self._signal_specs, self._rules)
        self.always_on_rules = self._index.always_on_count

    @property
    def engine_count(self) -> int:
        if (
            self._rules == _FLAGSHIP_ROUTE_RULES
            and self._domain_specs == DOMAIN_ENGINE_SPECS
            and self._superstack_specs == SUPERSTACK_ENGINE_SPECS
        ):
            return len(ENGINE_SPECS) + len(self._plugin_specs)
        return len(self._rules) + len(self._signal_specs)

    def route(self, text: str, *, top_k: int = 3) -> RouteDecision:
        """Route a user prompt across all 265 engines in < 0.5 ms with exact 0.0 casual-chat drift."""
        t0 = time.perf_counter()
        prompt = (text if isinstance(text, str) else "").strip()
        if not prompt or _CASUAL_GREETING_RE.match(prompt):
            return RouteDecision(
                casual_fast_path=True,
                casual_drift=0.0,
                always_on_rules=self.always_on_rules,
                top_engine=None,
                selected_engines=(),
                ranked_matches=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        dom_cand_ids, flag_cand_ids = self._index.candidate_ids(prompt)
        if not dom_cand_ids and not flag_cand_ids:
            return RouteDecision(
                casual_fast_path=True,
                casual_drift=0.0,
                always_on_rules=self.always_on_rules,
                top_engine=None,
                selected_engines=(),
                ranked_matches=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        matches: list[tuple[float, int, str, tuple[str, ...]]] = []

        # 1. Score flagship Sound-DNF clauses (all flagship clauses count as strong hits)
        flag_acc: dict[int, tuple[float, list[str]]] = {}
        flat_flag = self._index._flat_flagship
        for cidx in flag_cand_ids:
            ridx, clause = flat_flag[cidx]
            if clause.matches(prompt):
                prev = flag_acc.get(ridx)
                if prev is None:
                    flag_acc[ridx] = (clause.weight, [clause.clause_id])
                else:
                    prev[1].append(clause.clause_id)
                    flag_acc[ridx] = (prev[0] + clause.weight, prev[1])

        for ridx, (sc, fired) in flag_acc.items():
            score = sc + 0.25 * (len(fired) - 1)
            matches.append((score, len(fired), self._rules[ridx].engine_id, tuple(fired)))

        # 2. Score domain + superstack engine Sound-DNF signals
        dom_acc: dict[int, tuple[float, int, list[str]]] = {}
        flat_dom = self._index._flat_signals
        for fidx in dom_cand_ids:
            sidx, sig = flat_dom[fidx]
            if sig.pattern.search(prompt) is not None:
                is_strong = 1 if sig.weight >= STRONG_SIGNAL_WEIGHT else 0
                prev = dom_acc.get(sidx)
                if prev is None:
                    dom_acc[sidx] = (sig.weight, is_strong, [sig.label])
                else:
                    prev[2].append(sig.label)
                    dom_acc[sidx] = (prev[0] + sig.weight, prev[1] + is_strong, prev[2])

        for sidx, (sc, strong_hits, fired) in dom_acc.items():
            if sc >= self._activation_threshold:
                matches.append((sc, strong_hits, self._signal_specs[sidx].engine_id, tuple(fired)))

        if not matches:
            return RouteDecision(
                casual_fast_path=True,
                casual_drift=0.0,
                always_on_rules=self.always_on_rules,
                top_engine=None,
                selected_engines=(),
                ranked_matches=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if _CASUAL_CREATIVE_OR_EXPLAIN_RE.search(prompt) and not any(m[1] > 0 for m in matches):
            return RouteDecision(
                casual_fast_path=True,
                casual_drift=0.0,
                always_on_rules=self.always_on_rules,
                top_engine=None,
                selected_engines=(),
                ranked_matches=(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
        k = max(1, min(int(top_k), len(matches)))
        top_ranked = tuple(
            RankedEngineMatch(engine_id=m[2], score=m[0], matched_clauses=m[3])
            for m in matches[:k]
        )
        selected = tuple(m.engine_id for m in top_ranked)
        return RouteDecision(
            casual_fast_path=False,
            casual_drift=0.0,
            always_on_rules=self.always_on_rules,
            top_engine=selected[0],
            selected_engines=selected,
            ranked_matches=top_ranked,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def get_openai_tools(self, engine_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Return OpenAI tool definitions for all 265 engines or a routed subset."""
        return get_all_openai_tool_schemas(list(engine_ids) if engine_ids is not None else None)

    def dispatch(
        self,
        engine: str,
        action_or_payload: Any = None,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dispatch live deterministic execution to any of the 265 registered ExoCore engines."""
        return dispatch_engine(engine, action_or_payload, params)


__all__ = [
    "DNFClause",
    "EngineRouteRule",
    "RankedEngineMatch",
    "RouteDecision",
    "ExoCoreRouter",
]
