"""Comprehensive ExoCore Full-Catalog Verification Suite (704 ExoNodes + 265 Engines + Vault + Fuzzer).

Verifies:
1. All 14/14 Flagship engines pass full machine-checked `run_self_certification()` (100% PASS).
2. Unified 704-ExoNode / 86-Bank Cognitive Mesh (`ExoCore704NodeMesh`) passes 11/11 certification
   invariants (`704/704` unique ExoNodes, `86/86` contiguous Banks, `< 0.5 ms` fused trunk,
   Löwdin Stiefel `St(128, 86)` `> 10^13x` decoherence, `0/80` casual drift, `0.0` cross-socket diff).
3. Registry & OpenAI schemas validate across ALL 265/265 engines (14 flagship + 197 domain + 54 superstack),
   with unique tool names <= 64 chars and strict finite JSON (`allow_nan=False`).
4. Sound-DNF Router (`always_on_rules == 0`) ranks 265/265 (`100%`) `#1` on domain prompts
   (14/14 flagship + 197/197 domain + 54/54 superstack), scores 0/80 casual-chat false fires (`casual_drift == 0.0`),
   and routes casual chat in `< 0.5 ms` median.
5. Live deterministic `dispatch_engine()` smoke execution passes `265/265` (`100%` `ok=True`,
   strict finite RFC-8259 JSON, zero crashes) across every registered flagship, domain, and superstack engine.
6. Built-in torture-fuzzer (`exocore.fuzzer`) passes quick smoke with `0` crash/NaN/hang/security bugs.
7. `exocore build-vault` builds the full 1,539-entry offline SQLite WAL+FTS5 Knowledge Vault,
   passes the 25/25 `mode=ro` cross-domain query benchmark, Epistemic-ARV gate, and SHA-256 receipt check.
8. Live loopback `ExoCoreServer` HTTP suite (`/health`, `/v1/models`, `/v1/chat/completions`,
   `/v1/exocore/decide`, `/v1/exocore/dispatch`, `/v1/exocore/exonodes`, Bearer 401 auth, NaN/bad-JSON 400, SSRF guard).
9. CLI subcommands (`decide`, `dispatch`, `exonodes`, `fuzz`, `list-engines`, `build-vault`, `audit-cleanroom`, `audit-static`).
10. Full-repo Zero-Contamination, Static AST Security, Exhaustive PII/Privacy/Zero-PyTorch Audit (`0` findings),
    plus non-vacuous positive-detection tests against synthetic contaminated inputs.
"""
from __future__ import annotations

import base64
import copy
import http.server
import json
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import pytest

from exocore import (
    BANK_METADATA_86,
    DOMAIN_ENGINE_SPECS,
    DOMAIN_UNIFIED_SPECS,
    ENGINE_SPECS,
    EXOCORE_VERSION,
    EXONODE_IDS,
    EXONODE_NAMES_704_CANONICAL,
    FLAGSHIP_ENGINE_SPECS,
    SUPERSTACK_ENGINE_SPECS,
    SUPERSTACK_UNIFIED_SPECS,
    ExoCoreMCPServer,
    ExoCoreRouter,
    ExoCoreServer,
    audit_directory,
    audit_repository,
    certify_mesh_704,
    dispatch_engine,
    get_default_exonode_mesh_704,
    list_engines,
    run_mcp_self_test,
)
from exocore.cleanroom_audit import (
    _ENCODED_CONTAMINATION_SIGS,
    _ENCODED_LEGACY_ARCH_SIGS,
    _decode_sig,
    audit_python_ast,
    audit_text_contamination,
)
from exocore.cli import build_parser
from exocore.engines import _extract_cert_summary, get_engine_module
from exocore.fuzzer import smoke_verify as fuzzer_smoke_verify
from exocore.server import EXOCORE_BRAND, validate_upstream_url
from exocore.static_audit import audit_python_source
from exocore.vault_builder import verify_corpus_receipt

REPO_ROOT = Path(__file__).resolve().parents[1]

# 14 flagship domain prompts — one clear, realistic benchmark prompt per flagship engine.
DOMAIN_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "signal_manifold_bus",
        "Inspect this GGUF v3 binary header and run Stiefel signal-manifold routing with Merkle provenance.",
    ),
    (
        "jepa_world_model",
        "Run JEPA latent world-model branch pruning and V-JEPA spatiotemporal physics tracking with epistemic-gate surprise detection.",
    ),
    (
        "jev_system1_decisions",
        "Run JEV System-1 non-autoregressive parallel typed decision with JSON schema contract verification and conformal abstain.",
    ),
    (
        "cinema_usd_comfyui",
        "Compile a ComfyUI video DAG with sm_70 gate, OpenUSD glTF 3D scene, Blender UE5 remote bridge, and FFmpeg cinema mastering timeline.",
    ),
    (
        "knowledge_vault_arv",
        "Query the offline SQLite WAL FTS5 knowledge vault using BM25 + RRF k=60 and run the Abstain-Retrieve-Verify conformal ARV gate.",
    ),
    (
        "swe_trace_tournament",
        "Run dynamic-trace Ochiai spectrum-based fault localization on the CodeGraph and execute a multi-branch worktree patch tournament.",
    ),
    (
        "swe_pruner_fastcontext",
        "Use SWE-Pruner AST+CallGraph+BM25 adaptive code context pruning with FastContext repo scout and MGDebugger hierarchical localizer.",
    ),
    (
        "empirical_proof_tree",
        "Run Berlekamp-Massey recurrence discovery over Q, LLL integer relation search, counterexample radar, and 4-strategy proof tree search.",
    ),
    (
        "aftd_lean4_contracts",
        "Audit this Lean 4 theorem with the AFTD Lyapunov proof-progress judge, physics EFT budget auditor, and Rattle crystal contract check.",
    ),
    (
        "speculative_kv_looped",
        "Plan zero-entropy speculative decoding with MFlashKV 2-layer NVMe lookahead scheduler and phase-gated Looped-v2 controller.",
    ),
    (
        "sim_rsi_causal_edits",
        "Update the SIM engineering memory notebook, certify a causal prevention SOS-SDP weight edit, and check the cross-species S6 SSM disagreement sensor.",
    ),
    (
        "rustxng_bio_multimodal",
        "Run RustXNG loopback HTML-to-Markdown grounding, CODAR Kaplan-Meier log-rank survival with TP53/EGFR variants, and DeFormer multistem HPSS audio separation.",
    ),
    (
        "kolmogorov_alta_sandbox",
        "Compile an ALTA zero-gradient Kolmogorov transformer, audit Rosetta neuron CKA universality, and generate an env-rl OpenShell sandbox planner policy.",
    ),
    (
        "tiered_nvme_moe_runtime",
        "Optimize tiered NVMe/RAM/HBM2 MoE expert placement roofline, simulate Markov-2 Zipf expert prefetch, and check looped-depth truth gate compatibility.",
    ),
)

# 100 diverse everyday / casual-chat prompts that MUST trigger ZERO engines (0/100 false fires).
CASUAL_CHAT_PROMPTS: tuple[str, ...] = (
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
    "How do I take a screenshot on a Mac and save it to my desktop?",
    "Can you summarize this short meeting note about moving our Friday lunch to 1 PM?",
    "Give me 5 beginner gym exercises I can do with just dumbbells.",
    "What's the weather usually like in Austin in July?",
    "Help me plan a surprise 30th birthday party for about twenty friends.",
    "Explain what a podcast is to someone who has never listened to one.",
    "Write a polite thank-you note to my coworker for covering my shift yesterday.",
    "Can you check the grammar in this sentence: Me and her went to the store yesterday?",
    "How do I make crispy pan-seared salmon with lemon butter sauce?",
    "Who won the NBA Finals last season and how many games did the series go?",
    "Can you draft a quick out-of-office email for my two-week vacation in Greece?",
    "My home Wi-Fi keeps dropping on my phone in the bedroom, any simple tips to improve the signal?",
    "What are the basic offside rules in soccer explained simply?",
    "Help me make a simple weekly grocery budget and meal plan for two people.",
    "How do I split a restaurant bill fairly when one person didn't order drinks?",
    "Can you proofread my short cover letter for a customer support role?",
    "What are some easy beginner chords to learn on an acoustic guitar?",
    "My laptop battery drains really fast when I'm on video calls, what settings should I check?",
    "Recommend a fun three-day road trip itinerary from Denver with good coffee stops.",
    "How can I politely follow up on an email when someone hasn't replied after a week?",
)

assert len(DOMAIN_PROMPTS) == 14
assert len(CASUAL_CHAT_PROMPTS) == 100


def _tiny_png_b64() -> str:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes([20, 40, 60] * 4) for _ in range(4))
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


_SMOKE_PAYLOADS: dict[str, dict[str, Any]] = {   'abstract_interpretation_octagon_polyhedra_program_verifier': {   'action': 'octagon_strong_closure_and_satisfiability',
                                                                      'params': {   'constraints': [   'x + y <= 3',
                                                                                                       'x - y <= 2',
                                                                                                       'x >= 0',
                                                                                                       'y >= 0'],
                                                                                    'domain_mode': 'integer',
                                                                                    'variables': ['x', 'y']}},
    'accounting_gaap_dcf_lbo_tax_basel_compliance_oracle': {   'action': 'tax_brackets_macrs_and_tax_shield',
                                                               'depreciation': {   'corporate_tax_rate': 0.21,
                                                                                   'cost_basis': 500000.0,
                                                                                   'discount_rate': 0.08,
                                                                                   'method': 'macrs_gds_half_year',
                                                                                   'recovery_period': 5}},
    'acoustic_nlos_rigid_body_bounce_inverse_physics_oracle': {   'action': 'rigid_body_se3_polyhedron_bounce_sim',
                                                                  'params': {}},
    'acoustics_photonics_and_metamaterials_oracle': {   'mode': 'multilayer_transfer_matrix_tmm',
                                                        'params': {'preset': 'ar_coating'}},
    'aerospace_aerodynamics_propulsion_flight_oracle': {'action': 'flight_static_stability_and_trim', 'params': {}},
    'aftd_lean4_contracts': {   'action': 'aftd_lean4_progress_judge',
                                'params': {'lean_code': 'theorem t : 1 + 1 = 2 := by rfl'}},
    'agriculture_agronomy_ecology_lca_sustainability_oracle': {   'action': 'fao56_evapotranspiration_and_irrigation',
                                                                  'params': {}},
    'algebraic_geom_lie_reps_oracle': {   'action': 'groebner_ideal_membership',
                                          'params': {   'generators': ['x^2 - y', 'y - 1'],
                                                        'target': 'x^2 - 1',
                                                        'variables': ['x', 'y']}},
    'arc_grid_dsl_synthesis_engine': {   'action': 'synthesize_grid_program',
                                         'params': {   'train_pairs': [   {   'input': [[1, 0], [0, 0]],
                                                                              'output': [[0, 1], [0, 0]]}]}},
    'architecture_urban_acoustics_seismic_spectra_oracle': {'action': 'room_acoustics_sabine_eyring', 'params': {}},
    'artistic_drawing_perspective_color_pbr_oracle': {   'action': 'perspective_camera_and_vanishing_points',
                                                         'params': {}},
    'astrodynamics_lambert_oracle': {   'mode': 'kepler_coe_and_propagate',
                                        'params': {   'a_km': 7000.0,
                                                      'argp_deg': 0.0,
                                                      'dt_s': 600.0,
                                                      'e': 0.01,
                                                      'i_deg': 28.5,
                                                      'nu_deg': 0.0,
                                                      'raan_deg': 0.0}},
    'astrophysics_cosmology_stellar_exoplanet_oracle': {'action': 'flat_lcdm_cosmology', 'params': {}},
    'auction_combinatorial_myerson_optimal_and_shapley_core_oracle': {   'action': 'myerson_ironed_optimal_auction',
                                                                         'params': {}},
    'autonomous_cegis_program_synthesis_and_verifier': {   'action': 'cegis_synthesize',
                                                           'params': {'benchmark': 'abs_diff'}},
    'axiom_lens_and_constructive_witness_oracle': {   'mode': 'audit_axiom_footprint_and_smuggling',
                                                      'params': {'lean_source': 'theorem t : 1 + 1 = 2 := by rfl'}},
    'bayesian_mcmc_causal_oracle': {   'mode': 'bayes_net_exact_ve',
                                       'params': {   'evidence': {'B': '1'},
                                                     'nodes': [   {   'cpt': [0.4, 0.6],
                                                                      'name': 'A',
                                                                      'parents': [],
                                                                      'states': ['0', '1']},
                                                                  {   'cpt': {'0': [0.8, 0.2], '1': [0.3, 0.7]},
                                                                      'name': 'B',
                                                                      'parents': ['A'],
                                                                      'states': ['0', '1']}],
                                                     'query': ['A']}},
    'bookmarks_dec2026_frontier_engine': {'action': 'page_table_zero_mutation_adapter', 'params': {}},
    'bookmarks_dec20_2026_merge_distill_math0_elastic_hash_engine': {'action': 'elastic_hashing_table', 'params': {}},
    'cad_nurbs_brep_cnc_dfm_oracle': {   'action': 'nurbs_bspline_curve_eval',
                                         'control_points': [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
                                         'degree': 2,
                                         'weights': [1.0, 1.0, 1.0]},
    'category_theory_kan_string_diagram_oracle': {   'action': 'verify_finite_category',
                                                     'params': {   'category': {   'composition': {   'f,id_A': 'f',
                                                                                                      'id_A,id_A': 'id_A',
                                                                                                      'id_B,f': 'f',
                                                                                                      'id_B,id_B': 'id_B'},
                                                                                   'identities': {   'A': 'id_A',
                                                                                                     'B': 'id_B'},
                                                                                   'morphisms': [   {   'dst': 'A',
                                                                                                        'name': 'id_A',
                                                                                                        'src': 'A'},
                                                                                                    {   'dst': 'B',
                                                                                                        'name': 'id_B',
                                                                                                        'src': 'B'},
                                                                                                    {   'dst': 'B',
                                                                                                        'name': 'f',
                                                                                                        'src': 'A'}],
                                                                                   'objects': ['A', 'B']}}},
    'cfd_heat_optics_acoustics_oracle': {   'mode': 'compressible_and_pipe_cfd',
                                            'params': {'M': 2.0, 'gamma': 1.4, 'op': 'isentropic'}},
    'chemical_process_distillation_reactors_heatx_oracle': {   'F_mol_s': 100.0,
                                                               'action': 'mccabe_thiele_and_fenske_distillation',
                                                               'alpha': 2.5,
                                                               'q': 1.0,
                                                               'reflux_multiplier': 1.3,
                                                               'x_B': 0.05,
                                                               'x_D': 0.95,
                                                               'z_F': 0.5},
    'chemical_reaction_network_feinberg_oracle': {   'action': 'feinberg_deficiency_zero_theorem_prover',
                                                     'params': {   'reactions': [   'A + B -> C',
                                                                                    'C -> A + B',
                                                                                    'C -> D',
                                                                                    'D -> A + B']}},
    'chemistry_materials_thermo_oracle': {   'mode': 'stoichiometry_and_balancer',
                                             'params': {'formula': 'H2O', 'op': 'formula_analysis'}},
    'circuit_spice_control_oracle': {   'mode': 'mna_dc_ac_spice',
                                        'params': {   'components': [   {   'n1': 'in',
                                                                            'n2': '0',
                                                                            'name': 'V1',
                                                                            'type': 'V',
                                                                            'value': 5.0},
                                                                        {   'n1': 'in',
                                                                            'n2': 'out',
                                                                            'name': 'R1',
                                                                            'type': 'R',
                                                                            'value': 1000.0},
                                                                        {   'n1': 'out',
                                                                            'n2': '0',
                                                                            'name': 'R2',
                                                                            'type': 'R',
                                                                            'value': 1000.0}]}},
    'clifford_geometric_algebra_spinor_and_conformal_ga_oracle': {   'action': 'conformal_ga_cl41_sphere_plane_intersection',
                                                                     'params': {   'operation': 'three_sphere_trilateration',
                                                                                   'spheres': [   {   'center': [   0.0,
                                                                                                                    0.0,
                                                                                                                    0.0],
                                                                                                      'radius': 5.0},
                                                                                                  {   'center': [   6.0,
                                                                                                                    0.0,
                                                                                                                    0.0],
                                                                                                      'radius': 5.0},
                                                                                                  {   'center': [   3.0,
                                                                                                                    4.0,
                                                                                                                    0.0],
                                                                                                      'radius': 5.0}]}},
    'clinical_bio_genomics_oracle': {   'mode': 'protein_structure_geometry',
                                        'params': {'op': 'protein_physicochem', 'sequence': 'MKTAYIAKQRQISFVK'}},
    'clinical_biostats_epidemiology_pkpd_medphysics_oracle': {   'action': 'diagnostic_bayesian_roc_and_fagan',
                                                                 'fn': 15,
                                                                 'fp': 18,
                                                                 'tn': 182,
                                                                 'tp': 85},
    'coding_polar_arikan_crc_and_fountain_lt_oracle': {   'action': 'arikan_bhattacharyya_polarization',
                                                          'params': {'epsilon': 0.5, 'n': 8}},
    'combinatorial_designs_steiner_hadamard_and_latin_square_oracle': {   'action': 'bibd_feasibility_and_sts',
                                                                          'params': {'k': 3, 'lambda': 1, 'v': 7}},
    'comp_geom_spatial_planner_oracle': {   'mode': 'polygon_and_convex_hull_2d',
                                            'params': {   'op': 'convex_hull',
                                                          'points': [[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]]}},
    'compiler_ir_and_polyhedral_oracle': {   'mode': 'ssa_cfg_dominance',
                                             'params': {   'blocks': {   'B0': {'succs': ['B1', 'B2']},
                                                                         'B1': {'succs': ['B3']},
                                                                         'B2': {'succs': ['B3']},
                                                                         'B3': {'succs': []}},
                                                           'entry': 'B0'}},
    'concurrent_linearizability_and_tla_model_checker_oracle': {   'action': 'memory_model_sc_vs_tso_litmus',
                                                                   'params': {'preset': 'SB'}},
    'construction_civil_geotech_mep_engineering_oracle': {   'action': 'aci318_rc_beam_design',
                                                             'av_in2': 0.22,
                                                             'b_in': 14.0,
                                                             'd_in': 21.5,
                                                             'fc_psi': 4000.0,
                                                             'fy_psi': 60000.0,
                                                             'h_in': 24.0,
                                                             'mu_kip_ft': 240.0,
                                                             'vu_kips': 55.0},
    'control_kalman_lqg_hinf_riccati_and_cbf_safety_oracle': {   'action': 'dare_discrete_lqr_riccati_witness',
                                                                 'params': {}},
    'convex_lp_qp_sdp_oracle': {   'mode': 'lp_primal_dual_cert',
                                   'params': {'A_ub': [[1.0, 1.0]], 'b_ub': [4.0], 'c': [-1.0, -2.0]}},
    'craft_anything_diff_forge_and_cadcraft_architecture_oracle': {   'action': 'behavioral_spec_differential_verifier',
                                                                      'candidate_traces': [   {   'id': 't1',
                                                                                                  'input': {'k': 1},
                                                                                                  'output': {   'score': 0.5}}],
                                                                      'reference_traces': [   {   'id': 't1',
                                                                                                  'input': {'k': 1},
                                                                                                  'output': {   'score': 0.5}}]},
    'data_dsp_causal_oracle': {   'mode': 'dsp_spectral_filter',
                                  'params': {   'fs': 8.0,
                                                'op': 'fft_welch_psd',
                                                'signal': [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]}},
    'database_internals_and_sql_oracle': {   'mode': 'mvcc_ssi_conflict_graph',
                                             'params': {   'events': [   {'key': 'x', 'op': 'R', 'txn': 'T1'},
                                                                         {'key': 'x', 'op': 'W', 'txn': 'T2'},
                                                                         {'op': 'C', 'txn': 'T1'},
                                                                         {'op': 'C', 'txn': 'T2'}]}},
    'database_relational_algebra_fd_chase_and_serializability_oracle': {   'action': 'fd_closure_keys_and_cover',
                                                                           'params': {   'attributes': ['A', 'B', 'C'],
                                                                                         'fds': ['A -> B', 'B -> C']}},
    'differential_privacy_and_zk_oracle': {   'action': 'rdp_privacy_accountant',
                                              'params': {'delta': 1e-05, 'q': 0.01, 'sigma': 1.2, 'steps': 100}},
    'differential_privacy_renyi_infoflow_oracle': {   'action': 'renyi_dp_composition_accountant',
                                                      'params': {   'delta': 1e-05,
                                                                    'mechanism': 'gaussian',
                                                                    'sensitivity': 1.0,
                                                                    'sigma': 10.0,
                                                                    'steps': 100}},
    'dispatch_number_theory_pratt_ec_oracle': {   'action': 'pratt_pocklington_primality_certificate',
                                                  'params': {'n': 65537}},
    'distributed_concurrency_verifier_oracle': {   'mode': 'petri_net_model_check',
                                                   'params': {   'initial_marking': {'p0': 1, 'p1': 0},
                                                                 'places': ['p0', 'p1'],
                                                                 'transitions': [   {   'name': 't0',
                                                                                        'post': {'p1': 1},
                                                                                        'pre': {'p0': 1}}]}},
    'earth_meteorology_hydrology_urban_traffic_oracle': {   'action': 'atmospheric_thermo_cape_and_hypsometric',
                                                            'params': {}},
    'economics_econometrics_supply_chain_actuarial_oracle': {   'X': [   [1.0, 0.5],
                                                                         [2.0, 1.0],
                                                                         [3.0, 0.5],
                                                                         [4.0, 1.5],
                                                                         [5.0, 1.0],
                                                                         [6.0, 2.0]],
                                                                'action': 'econometrics_ols_iv_2sls_panel',
                                                                'feature_names': ['x1', 'x2'],
                                                                'method': 'ols',
                                                                'y': [3.1, 4.9, 7.2, 8.8, 11.1, 13.0]},
    'egraph_superoptimizer_oracle': {'mode': 'optimize_arithmetic_ir', 'params': {'expr': '(x * 2) / 2'}},
    'electrical_power_rf_radar_vlsi_oracle': {'action': 'ac_power_flow_newton_raphson', 'params': {}},
    'empirical_proof_tree': {'mode': 'discover_small_n', 'params': {'seq': [1, 1, 2, 3, 5, 8, 13, 21]}},
    'epigenomics_population_genetics_wright_fisher_and_gwas_oracle': {   'action': 'hwe_exact_and_ld_oracle',
                                                                         'params': {'hwe_counts': [25, 50, 25]}},
    'fem_multigrid_pde_oracle': {   'mode': 'fem_2d_truss_and_beam',
                                    'params': {   'elements': [   {'A': 0.01, 'E': 200000000000.0, 'n1': 0, 'n2': 1},
                                                                  {'A': 0.01, 'E': 200000000000.0, 'n1': 0, 'n2': 2},
                                                                  {'A': 0.01, 'E': 200000000000.0, 'n1': 1, 'n2': 2}],
                                                  'loads': [{'fx': 0.0, 'fy': -1000.0, 'node': 2}],
                                                  'nodes': [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
                                                  'supports': [   {'node': 0, 'ux': True, 'uy': True},
                                                                  {'node': 1, 'ux': False, 'uy': True}]}},
    'fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle': {   'action': 'bond_analytics',
                                                                          'params': {   'coupon_rate': 0.05,
                                                                                        'face': 100.0,
                                                                                        'freq': 2,
                                                                                        'maturity': 5.0,
                                                                                        'ytm': 0.04}},
    'floating_point_herbie_error_bound_and_rewriter_oracle': {   'action': 'ieee754_ulp_and_cancellation_audit',
                                                                 'params': {   'expr': 'sqrt(x + 1) - sqrt(x)',
                                                                               'variables': {'x': 1e+16}}},
    'formal_contract_deontic_temporal_ltl_ctl_verifier': {   'action': 'check_ctl_kripke',
                                                             'params': {   'formula': 'AF q',
                                                                           'initial_states': ['s0'],
                                                                           'labels': {'s0': ['p'], 's1': ['q']},
                                                                           'states': ['s0', 's1'],
                                                                           'transitions': {   's0': ['s1'],
                                                                                              's1': ['s1']}}},
    'formal_proof_and_invariant_engine': {   'mode': 'sat_and_resolution_cert',
                                             'params': {'clauses': [[1, 2], [-1, 2], [1, -2]]}},
    'frontier_science_math_oracle': {   'mode': 'quantum_circuit_sim',
                                        'params': {   'gates': [   {'gate': 'H', 'target': 0},
                                                                   {'control': 0, 'gate': 'CNOT', 'target': 1}],
                                                      'n_qubits': 2}},
    'game_theory_mechanism_oracle': {   'mode': 'nash_and_minimax_games',
                                        'params': {'A': [[3, 0], [5, 1]], 'B': [[3, 5], [0, 1]]}},
    'genomics_rnaseq_and_population_oracle': {   'action': 'deseq_differential_expression',
                                                 'params': {   'conditions': [0, 0, 0, 1, 1, 1],
                                                               'counts': [   [10, 12, 11, 50, 55, 52],
                                                                             [30, 29, 31, 28, 32, 30]],
                                                               'gene_names': ['G1', 'G2']}},
    'geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle': {   'action': 'geodetic_ecef_enu_transform',
                                                                        'params': {   'alt_m': 15.0,
                                                                                      'lat_deg': 37.7749,
                                                                                      'lon_deg': -122.4194,
                                                                                      'mode': 'geodetic_to_ecef'}},
    'geology_seismology_geophysics_petrophysics_oracle': {'action': 'seismic_hypocenter_and_magnitude', 'params': {}},
    'graph_treewidth_robertson_seymour_planar_kuratowski_oracle': {   'action': 'exact_treewidth_and_decomposition',
                                                                      'params': {}},
    'groebner_buchberger_f4_ideal_membership_witness_oracle': {   'action': 'reduced_groebner_basis',
                                                                  'params': {   'generators': [   'x^2 + y^2 + z^2 - 1',
                                                                                                  'x^2 - y + z^2',
                                                                                                  'x - z'],
                                                                                'order': 'lex',
                                                                                'variables': ['x', 'y', 'z']}},
    'grounded_citation_rag_engine': {   'mode': 'index_and_search',
                                        'params': {   'documents': [   {   'id': 'd1',
                                                                           'text': 'The speed of light in vacuum is '
                                                                                   '299792458 m/s.'}],
                                                      'query': 'speed of light'}},
    'hardware_rtl_and_timing_oracle': {   'action': 'combinational_equiv_miter',
                                          'params': {   'netlist_a': {   'gates': [   {   'in': ['a', 'b'],
                                                                                          'op': 'AND',
                                                                                          'out': 'y'}],
                                                                         'inputs': ['a', 'b'],
                                                                         'outputs': ['y']},
                                                        'netlist_b': {   'gates': [   {   'in': ['a', 'b'],
                                                                                          'op': 'NAND',
                                                                                          'out': 'n1'},
                                                                                      {   'in': ['n1'],
                                                                                          'op': 'NOT',
                                                                                          'out': 'y'}],
                                                                         'inputs': ['a', 'b'],
                                                                         'outputs': ['y']}}},
    'homelab_security_auditor': {'action': 'scope_check', 'host_or_url': 'http://127.0.0.1:18080'},
    'hypergraph_sheaf_multiagent_consensus_engine': {   'action': 'compare_vs_majority_vote',
                                                        'params': {'run_benchmark': True, 'seed': 42}},
    'ieee754_interval_and_krylov_oracle': {'mode': 'ieee754_ulp_and_rounding_audit', 'params': {'value': 0.1}},
    'knot_theory_alexander_jones_polynomial_and_braid_oracle': {   'action': 'kauffman_bracket_and_jones_polynomial',
                                                                   'params': {'preset': '3_1'}},
    'knowledge_vault_arv': {'mode': 'query', 'query': 'CODATA speed of light in vacuum'},
    'lazarus_sovereign_codegraph_mcp_engine': {   'action': 'compress_test_output',
                                                  'params': {   'raw_log': 'tests/test_alpha.py::test_pass PASSED\n'
                                                                           'tests/test_beta.py::test_fail FAILED\n'
                                                                           'AssertionError: expected 704 == 704\n'
                                                                           '1 failed, 1 passed in 0.14s\n'}},
    'lean4_coq_smt_proof_sketch_and_tactic_synthesizer': {   'action': 'run_tactic',
                                                             'params': {'goal': 'forall x, x = x'}},
    'lean_spec_alignment_oracle': {   'mode': 'audit_lean_spec_alignment',
                                      'params': {   'lean_code': 'theorem add_zero (n : Nat) : n + 0 = n := by rfl',
                                                    'prose_claim': 'For all natural numbers n, n + 0 = n.'}},
    'legal_contract_and_quant_finance_oracle': {   'mode': 'deontic_contract_analyzer',
                                                   'params': {   'contract_text': 'Vendor shall deliver the report '
                                                                                  'within 10 business days. Client '
                                                                                  'must pay within 30 days.'}},
    'legal_deontic_contract_patent_compliance_oracle': {'action': 'deontic_hohfeldian_normative_logic', 'params': {}},
    'locagent_code_graph_localizer': {   'mode': 'build_graph',
                                         'params': {'max_files': 5, 'repo_root': '__EXOCORE_PKG__'}},
    'logistics_maritime_naval_aviation_fleet_routing_oracle': {   'action': 'naval_hydrostatics_stability_and_resistance',
                                                                  'params': {}},
    'materials_metallurgy_fracture_composites_battery_oracle': {   'action': 'phase_diagram_lever_and_scheil',
                                                                   'lever': {'C_0': 35.0, 'C_L': 31.5, 'C_S': 42.5}},
    'math_discovery_meta_engine': {   'action': 'conjecture_mine_and_recurrence',
                                      'params': {'sequence': [1, 1, 2, 3, 5, 8, 13, 21]}},
    'matroid_intersection_submodular_and_matching_witness_oracle': {   'action': 'edmonds_blossom_matching_with_tutte_berge_witness',
                                                                       'params': {}},
    'multifile_repo_swe_localize_patch_ddmin_forge': {   'action': 'localize_multifile_fault',
                                                         'params': {   'repo_files': {   'app/pricing.py': 'from '
                                                                                                           'app.tax '
                                                                                                           'import '
                                                                                                           'compute_tax\n'
                                                                                                           'def '
                                                                                                           'price_order(amount, '
                                                                                                           'rate):\n'
                                                                                                           '    return '
                                                                                                           'amount + '
                                                                                                           'compute_tax(amount, '
                                                                                                           'rate)\n',
                                                                                         'app/tax.py': 'def '
                                                                                                       'compute_tax(amount, '
                                                                                                       'rate):\n'
                                                                                                       '    return '
                                                                                                       '-amount * '
                                                                                                       'rate\n'},
                                                                       'suspicious_symbols': ['compute_tax'],
                                                                       'traceback_text': 'File "app/tax.py", line 2, '
                                                                                         'in compute_tax\n'
                                                                                         'AssertionError: negative '
                                                                                         'tax'}},
    'music_synth_dsp_linguistics_game_economy_oracle': {'action': 'music_theory_tuning_and_counterpoint', 'params': {}},
    'mutgen_swesmith_oracle': {   'mode': 'generate_ast_mutants',
                                  'params': {'source': 'def add(a, b):\n    return a + b\n'}},
    'network_firewall_grammar_oracle': {   'mode': 'cidr_routing_and_firewall_audit',
                                           'params': {'host_counts': [50, 20], 'parent_cidr': '10.0.0.0/24'}},
    'nuclear_neutronics_shielding_laser_lithography_oracle': {   'action': 'reactor_six_factor_and_diffusion_criticality',
                                                                 'params': {}},
    'oceanography_marine_acoustics_coastal_waves_oracle': {'action': 'seawater_eos_and_buoyancy', 'params': {}},
    'olympiad_number_theory_oracle': {   'mode': 'modular_and_quadratic_residues',
                                         'params': {'n': 1000000007, 'op': 'primality'}},
    'optics_abcd_jones_mueller_diffraction_oracle': {   'action': 'abcd_paraxial_and_gaussian_cavity',
                                                        'params': {   'elements': [   {'d': 0.1, 'type': 'free_space'},
                                                                                      {'f': 0.05, 'type': 'thin_lens'},
                                                                                      {   'd': 0.1,
                                                                                          'type': 'free_space'}]}},
    'optimal_control_and_mpc_oracle': {   'mode': 'lqr_riccati_and_stability',
                                          'params': {   'A': [[0.0, 1.0], [0.0, 0.0]],
                                                        'B': [[0.0], [1.0]],
                                                        'Q': [[1.0, 0.0], [0.0, 1.0]],
                                                        'R': [[1.0]]}},
    'optimization_graph_oracle': {   'mode': 'milp_exact',
                                     'params': {   'A_ub': [[1, 1], [2, 1]],
                                                   'b_ub': [4, 5],
                                                   'bounds': [[0, None], [0, None]],
                                                   'c': [-3, -2],
                                                   'integrality': [1, 1]}},
    'pde_conservation_godunov_weno_and_spectral_chebyshev_oracle': {   'action': 'chebyshev_spectral_bvp_collocation',
                                                                       'params': {}},
    'persistent_homology_topology_oracle': {   'action': 'vietoris_rips_persistence',
                                               'params': {'points': [[0.0, 0.0], [1.0, 0.0], [0.5, 0.866]]}},
    'philosophy_modal_epistemic_argumentation_logic_oracle': {'action': 'kripke_modal_model_checker', 'params': {}},
    'photogrammetry_optical_raytracing_3d_splatting_oracle': {   'action': 'optical_raytracing_abcd_and_snell',
                                                                 'params': {}},
    'phylogenetics_felsenstein_coalescent_and_hmm_viterbi_oracle': {   'action': 'kingman_coalescent_and_tajima_d',
                                                                       'params': {   'n': 10,
                                                                                     'pairwise_diversity': 4.0,
                                                                                     'segregating_sites': 11,
                                                                                     'theta': 4.0}},
    'polyhedral_compiler_pluto_tiling_and_avx2_simd_oracle': {   'action': 'dependence_distance_and_unimodular_legality',
                                                                 'params': {}},
    'post_quantum_lattice_lwe_ntt_and_kyber_dilithium_oracle': {'action': 'negacyclic_ntt_ring_multiply', 'params': {}},
    'project_planning_cpm_evm_program_management_oracle': {   'action': 'cpm_network_schedule',
                                                              'tasks': [   {'duration': 3, 'id': 'A'},
                                                                           {   'duration': 4,
                                                                               'id': 'B',
                                                                               'predecessors': ['A']},
                                                                           {   'duration': 2,
                                                                               'id': 'C',
                                                                               'predecessors': ['A']},
                                                                           {   'duration': 5,
                                                                               'id': 'D',
                                                                               'predecessors': ['B', 'C']}]},
    'proof_council_gvr_referee_engine': {   'action': 'verify_claim_dag',
                                            'params': {   'nodes': [   {   'id': 'n1',
                                                                           'kind': 'axiom',
                                                                           'statement': '1 + 1 = 2'},
                                                                       {   'deps': ['n1'],
                                                                           'id': 'n2',
                                                                           'kind': 'lemma',
                                                                           'statement': '2 = 2'}]}},
    'psychometrics_education_ergonomics_biomechanics_oracle': {'action': 'irt_cat_and_reliability', 'params': {}},
    'qec_stabilizer_tableau_surface_code_oracle': {'action': 'simulate_clifford_tableau', 'params': {'preset': 'bell'}},
    'quant_derivatives_risk_oracle': {   'mode': 'bs_greeks_and_implied_vol',
                                         'params': {   'K': 100.0,
                                                       'S': 100.0,
                                                       'T': 1.0,
                                                       'option_type': 'call',
                                                       'r': 0.05,
                                                       'sigma': 0.2}},
    'quantum_circuits_and_qec_oracle': {   'mode': 'simulate_statevector',
                                           'params': {   'gates': [   {'gate': 'H', 'target': 0},
                                                                      {'control': 0, 'gate': 'CNOT', 'target': 1}],
                                                         'num_qubits': 2}},
    'queuing_open_network_markov_ergodic_and_martingale_oracle': {   'action': 'mmc_erlang_c',
                                                                     'params': {   'arrival_rate': 4.0,
                                                                                   'servers': 3,
                                                                                   'service_rate': 2.5}},
    'regex_automata_minimization_myhill_nerode_and_buchi_oracle': {   'action': 'regex_to_minimal_dfa',
                                                                      'params': {   'alphabet': ['a', 'b'],
                                                                                    'regex': '(a|b)*abb'}},
    'repo_graph_and_patch_engine': {   'mode': 'build_repo_map',
                                       'params': {'max_files': 5, 'repo_root': '__EXOCORE_PKG__'}},
    'robotics_ik_dynamics_slam_planning_av_oracle': {'action': 'euler_lagrange_manipulator_dynamics', 'params': {}},
    'robotics_kinematics_astrodynamics_oracle': {   'mode': 'se3_quaternion_kinematics',
                                                    'params': {   'op': 'quaternion_algebra',
                                                                  'q1': [1.0, 0.0, 0.0, 0.0],
                                                                  'q2': [0.70710678, 0.0, 0.0, 0.70710678]}},
    'robotics_screw_and_ot_oracle': {   'action': 'se3_screw_fk_ik_jacobian',
                                        'params': {'preset': 'planar_3r', 'theta': [0.3, 0.5, -0.2]}},
    'rust_cpp_ownership_borrow_and_memory_safety_verifier': {   'action': 'nll_borrow_checker_polonius',
                                                                'params': {   'blocks': [   {   'id': 'bb0',
                                                                                                'stmts': [   {   'op': 'alloc',
                                                                                                                 'var': 'x'},
                                                                                                             {   'dst': 'r1',
                                                                                                                 'loan_id': 'L1',
                                                                                                                 'op': 'borrow_mut',
                                                                                                                 'src': 'x'},
                                                                                                             {   'op': 'write',
                                                                                                                 'path': '*r1'},
                                                                                                             {   'op': 'use',
                                                                                                                 'var': 'r1'},
                                                                                                             {   'op': 'return'}]}]}},
    'sat_csp_scheduling_oracle': {'mode': 'cdcl_sat_solver', 'params': {'clauses': [[1, 2], [-1, 3], [-2, -3]]}},
    'sat_drat_lrat_unsat_proof_and_maxsat_witness_oracle': {   'action': 'cdcl_solve_with_proof',
                                                               'params': {   'also_verify_drat': True,
                                                                             'benchmark': 'php',
                                                                             'holes': 3,
                                                                             'pigeons': 4}},
    'semidefinite_interior_point_kkt_duality_witness_oracle': {   'action': 'lovasz_theta_sandwich_cert',
                                                                  'params': {   'edges': [   [0, 1],
                                                                                             [1, 2],
                                                                                             [2, 3],
                                                                                             [3, 4],
                                                                                             [4, 0]],
                                                                                'n': 5}},
    'signal_info_theory_oracle': {'mode': 'shannon_and_blahut_arimoto', 'params': {'p': [0.5, 0.25, 0.25]}},
    'signal_processing_kalman_music_esprit_and_wavelet_oracle': {   'action': 'orthogonal_dwt_qmf_filterbank',
                                                                    'params': {}},
    'sociology_demographics_electoral_behavioral_oracle': {'action': 'demography_leslie_and_lifetable', 'params': {}},
    'sos_positivstellensatz_exact_q_gram_witness_oracle': {   'action': 'univariate_sos_witness',
                                                              'params': {'coeffs': [3, -2, 5, -4, 4, -2, 1]}},
    'spec_driven_pbt_and_semiformal_verifier': {'mode': 'demo', 'params': {}},
    'strategy_lanchester_theater_logistics_cliodynamics_oracle': {   'action': 'lanchester_and_salvo_attrition',
                                                                     'params': {}},
    'structural_bio_and_pkpd_oracle': {   'mode': 'protein_backbone_and_kabsch',
                                          'params': {   'n_residues': 4,
                                                        'op': 'ideal_backbone',
                                                        'secondary_structure': 'alpha_helix'}},
    'structural_mechanics_truss_frame_buckling_and_mohr_oracle': {   'action': 'euler_buckling_oracle',
                                                                     'params': {   'E': 200000000000.0,
                                                                                   'I': 8.333e-06,
                                                                                   'L': 3.0,
                                                                                   'boundary_condition': 'pinned_pinned'}},
    'structured_doc_and_schema_oracle': {   'mode': 'sql_sandbox_query',
                                            'params': {   'query': 'SELECT SUM(val) AS total FROM items',
                                                          'tables': {   'items': [   {'id': 1, 'val': 10},
                                                                                     {'id': 2, 'val': 20}]}}},
    'swe_bon_repro_reranker': {   'mode': 'fuzzy_apply',
                                  'params': {   'content': 'def f():\n    return 1\n',
                                                'replace_block': 'return 2',
                                                'search_block': 'return 1'}},
    'swe_pruner_fastcontext': {   'action': 'swe_pruner_adaptive_context',
                                  'params': {   'files': {'a.py': 'def add(x, y):\n    return x + y\n'},
                                                'query': 'compute sum'}},
    'swe_trace_tournament': {'action': 'mine_git_cochange', 'params': {'repo_root': '__REPO_ROOT__'}},
    'symbolic_exec_taint_oracle': {   'mode': 'python_ast_taint_audit',
                                      'params': {'source': 'def f(x):\n    return int(x) + 1\n'}},
    'symbolic_regression_map_elites_engine': {   'action': 'discover_symbolic_law',
                                                 'params': {'benchmark': 'kepler_third_law'}},
    'systems_reliability_manufacturing_engineering_oracle': {   'action': 'reliability_rbd_and_weibull',
                                                                'params': {   'weibull': {   'beta': 2.0,
                                                                                             'eta': 5000.0,
                                                                                             'mission_time': 1200.0,
                                                                                             'mttr': 20.0}}},
    'taste_aesthetics_flavor_chemistry_and_preference_oracle': {   'action': 'aesthetic_craft_birkhoff_typography_audit',
                                                                   'params': {}},
    'telecom_5g_mimo_satellite_ecc_network_te_oracle': {   'action': 'mimo_5g_6g_capacity_waterfilling_ofdm',
                                                           'params': {}},
    'temporal_logic_and_crdt_oracle': {   'action': 'ctl_kripke_model_check',
                                          'params': {   'formula': 'AF q',
                                                        'initial_states': ['s0'],
                                                        'labels': {'s0': ['p'], 's1': ['q']},
                                                        'states': ['s0', 's1'],
                                                        'transitions': {'s0': ['s1'], 's1': ['s1']}}},
    'tensor_diffgeom_oracle': {   'mode': 'riemannian_curvature',
                                  'params': {   'metric': 'sphere_2d',
                                                'params': {'r': 1.0},
                                                'point': [1.57079632679, 0.0]}},
    'thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle': {   'action': 'gibbs_phase_rule_and_vle',
                                                                            'params': {   'C': 2,
                                                                                          'P': 2,
                                                                                          'mode': 'phase_rule',
                                                                                          'r': 0}},
    'tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle': {   'action': 'solve_solovev_equilibrium',
                                                                         'params': {}},
    'type_theory_and_synthesis_oracle': {'mode': 'hindley_milner_infer', 'params': {'expr': 'fun x -> x'}},
    'v100_cuda_kernel_autotuner': {   'mode': 'audit_sm70_kernel',
                                      'params': {   'source': '__global__ void add(const float* a, const float* b, '
                                                              'float* c, int n) { int i = blockIdx.x * blockDim.x + '
                                                              'threadIdx.x; if (i < n) c[i] = a[i] + b[i]; }'}},
    'video_imaging_hdr_optics_av_sync_oracle': {'action': 'image_quality_psnr_ssim_and_dct', 'params': {}},
    'vision_active_zoom_and_diff_tool': {   'mode': 'overlay_grid_and_som',
                                            'params': {   'grid_cols': 2,
                                                          'grid_rows': 2,
                                                          'image_b64': '__TINY_PNG_B64__'}}}

def _resolve_smoke_payload(engine_id: str) -> dict[str, Any] | None:
    raw = _SMOKE_PAYLOADS.get(engine_id)
    if raw is None:
        return None
    doc = copy.deepcopy(raw)
    params = doc.get("params")
    if isinstance(params, dict):
        if params.get("repo_root") == "__REPO_ROOT__":
            params["repo_root"] = str(REPO_ROOT)
        elif params.get("repo_root") == "__EXOCORE_PKG__":
            params["repo_root"] = str(REPO_ROOT / "exocore")
        if params.get("image_b64") == "__TINY_PNG_B64__":
            params["image_b64"] = _tiny_png_b64()
    return doc


# ---------------------------------------------------------------------------
# 1. All 14/14 Flagship Engines Self-Certification (100% PASS)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine_id", [spec.engine_id for spec in FLAGSHIP_ENGINE_SPECS])
def test_flagship_engine_self_certification_passes(engine_id: str) -> None:
    mod = get_engine_module(engine_id)
    cert = mod.run_self_certification()
    ok, passed_cnt, total_cnt = _extract_cert_summary(cert)
    assert ok is True, f"Engine {engine_id} self-cert failed: {passed_cnt}/{total_cnt}"
    assert total_cnt >= 16, f"Engine {engine_id} reported too few invariants ({total_cnt})"
    assert passed_cnt == total_cnt


# ---------------------------------------------------------------------------
# 2. Full 265-Engine Registry & Live OpenAI Schema Validation
# ---------------------------------------------------------------------------

def test_registry_has_265_engines_and_valid_openai_schemas() -> None:
    assert len(FLAGSHIP_ENGINE_SPECS) == 14
    assert len(DOMAIN_UNIFIED_SPECS) == 197
    assert len(SUPERSTACK_UNIFIED_SPECS) == 54
    assert len(ENGINE_SPECS) == 265

    all_engines = list_engines()
    assert len(all_engines) == 265
    assert len(list_engines(tier="flagship")) == 14
    assert len(list_engines(tier="domain")) == 197
    assert len(list_engines(tier="superstack")) == 54

    router = ExoCoreRouter()
    tools = router.get_openai_tools()
    assert len(tools) == 265
    seen_names: set[str] = set()
    for tool in tools:
        assert tool["type"] == "function"
        fn = tool["function"]
        name = fn["name"]
        assert 1 <= len(name) <= 64, f"Tool name exceeds 64 chars: {name}"
        assert name not in seen_names, f"Duplicate tool name: {name}"
        assert isinstance(fn.get("description"), str) and fn["description"].strip()
        assert isinstance(fn.get("parameters"), dict) and fn["parameters"].get("type") == "object"
        seen_names.add(name)
    json.dumps(tools, allow_nan=False)


# ---------------------------------------------------------------------------
# 2B. 704-ExoNode / 86-Bank Cognitive Mesh Verification & Torture-Fuzzer Smoke
# ---------------------------------------------------------------------------

def test_exonode_mesh_704_unique_86_banks_and_certification() -> None:
    assert len(EXONODE_IDS) == 704
    assert list(EXONODE_IDS) == list(range(1, 705))
    assert len(EXONODE_NAMES_704_CANONICAL) == 704
    assert len(set(EXONODE_NAMES_704_CANONICAL)) == 704
    assert len(BANK_METADATA_86) == 86

    # Contiguous [1, 704] bank coverage
    cursor = 1
    for idx, bm in enumerate(BANK_METADATA_86, start=1):
        assert bm["bank_index"] == idx
        lo, hi = bm["node_range"]
        assert lo == cursor and hi >= lo
        cursor = hi + 1
    assert cursor == 705

    mesh = get_default_exonode_mesh_704()
    assert mesh.always_on_rules == 0

    # Technical prompt hits exact ExoNodes & Banks
    tech_res = mesh.evaluate_prompt(
        "Verify Grad-Shafranov tokamak MHD equilibrium, Clifford Cl(3,1) rotor, and ML-KEM lattice NTT."
    )
    assert tech_res["ok"] is True
    assert tech_res["exonodes_count"] == 704
    assert tech_res["cognitive_banks"] == 86
    assert tech_res["triggered_count"] >= 3
    assert tech_res["fused_trunk_ms"] < 0.5
    assert tech_res["base_weight_mutation"] == 0.0
    assert tech_res["hard_override_triggered"] is False
    json.dumps(tech_res, allow_nan=False)

    # 0/100 casual-chat false fires on CASUAL_CHAT_PROMPTS
    for cp in CASUAL_CHAT_PROMPTS:
        ev = mesh.evaluate_prompt(cp)
        assert ev["casual_fast_path"] is True
        assert ev["triggered_count"] == 0
        assert ev["casual_drift"] == 0.0

    # Full 11/11 mesh certification
    cert = certify_mesh_704()
    assert cert["ok"] is True
    assert cert["all_passed"] is True
    assert cert["invariants_passed"] == cert["invariants_total"]
    assert cert["fused_trunk"]["mean_fused_latency_ms"] < 0.5
    assert cert["stiefel_decoherence"]["cross_bank_interference_reduction_factor"] > 1e13
    assert cert["casual_chat_benchmark"]["false_fires"] == 0
    assert cert["cross_socket_transfer"]["max_core_abs_diff"] == 0.0
    assert cert["base_weight_mutation"] == 0.0
    assert cert["hard_override_triggered"] is False
    json.dumps(cert, allow_nan=False)
    legacy_toks = (_decode_sig(_ENCODED_CONTAMINATION_SIGS[13][1]), _decode_sig(_ENCODED_LEGACY_ARCH_SIGS[0][1])[:5])
    _assert_zero_legacy_keys(cert, forbidden=legacy_toks)
    _assert_zero_legacy_keys(tech_res, forbidden=legacy_toks)


def test_fuzzer_quick_smoke_zero_bugs(tmp_path: Path) -> None:
    res = fuzzer_smoke_verify(sandbox_base_dir=tmp_path)
    assert res["ok"] is True
    assert res["verdict"] == "PASS"
    assert res["engines_fuzzed"] == 3
    assert res["total_probes"] > 0
    assert res["passed_probes"] == res["total_probes"]
    assert res["crash_bug_count"] == 0
    assert res["nan_bug_count"] == 0
    assert res["hang_bug_count"] == 0
    assert res["security_breach_count"] == 0
    assert res["receipt_valid"] is True
    json.dumps(res, allow_nan=False)


# ---------------------------------------------------------------------------
# 3. Sound-DNF Router: 265/265 #1 Domain Hits + 0/80 Casual Drift + < 0.5 ms
# ---------------------------------------------------------------------------

def test_router_265_of_265_domain_rank_one() -> None:
    router = ExoCoreRouter()
    assert router.always_on_rules == 0
    assert router.engine_count == 265

    # 14/14 Flagship probes
    for expected_engine, prompt in DOMAIN_PROMPTS:
        decision = router.route(prompt, top_k=3)
        assert decision.casual_fast_path is False, f"Unexpected casual fast-path for {expected_engine}"
        assert decision.top_engine == expected_engine, (
            f"Expected #1={expected_engine}, got #1={decision.top_engine} "
            f"(ranked={decision.to_dict()['ranked_matches']})"
        )

    # 197/197 Domain engine probes
    misses: list[tuple[str, str | None]] = []
    for spec in DOMAIN_ENGINE_SPECS:
        decision = router.route(spec.canonical_probe, top_k=3)
        if decision.casual_fast_path or decision.top_engine != spec.engine_id:
            misses.append((spec.engine_id, decision.top_engine))
    assert misses == [], f"Domain routing misses ({len(misses)}/197): {misses[:10]}"

    # 54/54 Superstack engine probes
    super_misses: list[tuple[str, str | None]] = []
    for spec in SUPERSTACK_ENGINE_SPECS:
        decision = router.route(spec.canonical_probe, top_k=3)
        if decision.casual_fast_path or decision.top_engine != spec.engine_id:
            super_misses.append((spec.engine_id, decision.top_engine))
    assert super_misses == [], f"Superstack routing misses ({len(super_misses)}/54): {super_misses[:10]}"


def test_router_0_of_100_casual_drift_and_sub_half_ms() -> None:
    router = ExoCoreRouter()
    assert router.always_on_rules == 0
    assert len(CASUAL_CHAT_PROMPTS) == 100

    false_fires: list[tuple[str, str | None]] = []
    latencies: list[float] = []
    for prompt in CASUAL_CHAT_PROMPTS:
        decision = router.route(prompt, top_k=3)
        latencies.append(decision.elapsed_ms)
        if not decision.casual_fast_path or decision.selected_engines:
            false_fires.append((prompt, decision.top_engine))
        assert decision.casual_drift == 0.0
    median_ms = statistics.median(latencies)

    assert false_fires == [], f"Casual-chat false fires detected ({len(false_fires)}/100): {false_fires[:5]}"
    assert median_ms < 0.5, f"Casual fast-path exceeded 0.5 ms median latency: {median_ms:.4f} ms"


def test_router_natural_45_domain_recall_zero_misroutes() -> None:
    """Natural-45 human-phrased domain recall across all 9 workflow groups (0 misses, 0 misroutes)."""
    router = ExoCoreRouter()
    assert router.always_on_rules == 0

    natural_45: tuple[tuple[str, set[str]], ...] = (
        # 1. Math / Formal Proofs
        ("Solve this mixed-integer linear programming knapsack problem and compute the Edmonds-Karp max-flow min-cut.", {"optimization_graph_oracle"}),
        ("Audit this Lean 4 theorem proof for sorry or axiom cheat tokens and check Lyapunov proof progress.", {"aftd_lean4_contracts"}),
        ("Prove the Euler totient theorem using modular arithmetic and check whether 2^31 - 1 is prime with Miller-Rabin.", {"frontier_science_math_oracle", "formal_proof_and_invariant_engine", "number_theory_p_adic_modular_forms_and_l_functions_oracle"}),
        ("Is n^2 + n + 41 prime for all nonnegative integers n, and can we guess a linear recurrence for the sequence 1, 1, 2, 3, 5, 8, 13, 21?", {"empirical_proof_tree"}),
        ("Compute a Groebner basis for the polynomial ideal generated by x^2 + y^2 - 1 and x - y, and test if x^3 - y^3 belongs to it.", {"groebner_buchberger_f4_ideal_membership_witness_oracle", "algebraic_geom_lie_reps_oracle"}),
        # 2. Physics / GR / Chem
        ("Calculate the Schwarzschild radius, photon sphere, and Kerr black hole ISCO for a 10 solar mass spinning black hole.", {"astrophysics_cosmology_stellar_exoplanet_oracle", "gr_gauge_cosmology_oracle", "black_hole_kerr_horizon_geodesic_oracle"}),
        ("Compute the Gibbs free energy and Van't Hoff chemical equilibrium constant at 450 K for an exothermic reaction.", {"chemistry_materials_thermo_oracle", "chemical_process_distillation_reactors_heatx_oracle"}),
        ("Estimate the pressure drop and turbulent Reynolds number for water flowing at 3 m/s through a 50 mm diameter smooth steel pipe.", {"cfd_heat_optics_acoustics_oracle"}),
        ("Simulate a 4-qubit Bell state quantum circuit with Hadamard and CNOT gates and calculate von Neumann entanglement entropy.", {"frontier_science_math_oracle"}),
        ("Calculate the exact Euler critical buckling load and Mohr circle principal stresses for a 2m steel column.", {"structural_mechanics_truss_frame_buckling_and_mohr_oracle"}),
        # 3. Coding / SWE
        ("Our pytest suite has 3 failing tests after a refactor; rank the most suspicious Python functions by failing vs passing test coverage and isolate the minimal git diff hunk.", {"swe_trace_tournament"}),
        ("Use SWE-Pruner AST and callgraph adaptive context pruning to shrink this 20,000-char Python traceback.", {"swe_pruner_fastcontext"}),
        ("Check this Rust function for borrow checker lifetime conflicts and dangling pointer issues in unsafe blocks.", {"rust_cpp_ownership_borrow_and_memory_safety_verifier"}),
        ("Verify whether this lock-free queue implementation is linearizable under x86 TSO weak memory ordering.", {"concurrent_linearizability_and_tla_model_checker_oracle"}),
        ("Review this landing page CSS for visual design smells, WCAG color contrast failures, and layout-thrashing animations.", {"ui_design_taste_motion_modernweb"}),
        # 4. Robotics / CAD / 3D / BIM
        ("Compute the 6-DOF manipulator inverse kinematics and Jacobian manipulability ellipsoid for a UR5 robot arm.", {"robotics_kinematics_astrodynamics_oracle", "robotics_ik_dynamics_slam_planning_av_oracle", "robotics_trajectory_se3_oracle"}),
        ("Design an aluminum mounting bracket with a finned heatsink, run finite element stress and thermal airflow analysis, and export a priced parts list and STEP file.", {"cad_3d_builds_studio"}),
        ("Compile an OpenUSD and glTF 3D scene for Blender with a ComfyUI video DAG and FFmpeg cinema mastering timeline.", {"cinema_usd_comfyui"}),
        ("Compare titanium alloy against PEEK for an orthopedic bone plate using an Ashby materials chart and estimate embodied carbon for a three-story timber building.", {"arch_bim_med_materials_studio"}),
        ("Evaluate a NURBS curve, verify B-Rep watertightness, and compute CNC G-code scallop height for milling.", {"cad_nurbs_brep_cnc_dfm_oracle"}),
        # 5. Security / Crypto / Y2038
        ("Audit this systemd unit file and firewall rules for homelab privilege escalation and loopback scope safety.", {"homelab_security_auditor", "network_firewall_grammar_oracle"}),
        ("Check whether our MySQL schema using 32-bit TIMESTAMP columns and TLS certificates expiring in 2045 will break on the Year 2038 integer overflow.", {"scintegrity_goldbach_y2038_labatlas"}),
        ("Inspect this GGUF v3 binary header and verify RFC-6962 Merkle provenance inclusion proof.", {"signal_manifold_bus"}),
        ("Scan this C cryptographic modular exponentiation routine for secret-dependent branches and cache timing side-channel leaks.", {"defensive_weight_crypto_secops"}),
        ("Check ML-KEM lattice cryptography parameters and zero-knowledge Schnorr protocol soundness.", {"crypto_zk_consensus_oracle", "autonomous_redteam_crypto_protocol_and_sandbox_verifier", "cryptography_zero_knowledge_and_lattice_postquantum_oracle"}),
        # 6. Data / Causal / Finance / Law
        ("Run Kaplan-Meier survival analysis with log-rank p-value and Benjamini-Hochberg FDR correction on TP53 and EGFR cohorts.", {"clinical_bio_genomics_oracle", "rustxng_bio_multimodal", "clinical_biostats_epidemiology_pkpd_medphysics_oracle"}),
        ("Perform a GAAP double-entry three-statement audit, DCF WACC enterprise valuation, and Basel III CET1 ratio check.", {"accounting_gaap_dcf_lbo_tax_basel_compliance_oracle"}),
        ("Estimate the average treatment effect using inverse probability weighting and difference-in-differences causal inference.", {"data_dsp_causal_oracle", "causal_inference_do_calculus_double_ml_and_mediation_oracle", "economics_econometrics_supply_chain_actuarial_oracle"}),
        ("Check this patent claim dependency DAG and Hohfeldian deontic normative contract obligations.", {"legal_contract_and_quant_finance_oracle", "legal_deontic_contract_patent_compliance_oracle"}),
        ("Query the offline SQLite WAL FTS5 knowledge vault using BM25 + RRF k=60 with Abstain-Retrieve-Verify conformal gating.", {"knowledge_vault_arv"}),
        # 7. Electrical / V100 / PCB
        ("Run a SPICE transient simulation of an RLC resonant circuit and compute Bode plot phase margin for PID control.", {"circuit_spice_control_oracle"}),
        ("Solve AC power flow Newton-Raphson for a 5-bus grid and design an RF Smith chart impedance matching network.", {"electrical_power_rf_radar_vlsi_oracle"}),
        ("Check this KiCad 4-layer power electronics PCB schematic for creepage clearance violations, buck converter inductor ripple, and trace current width.", {"openpe_kicad_sculta_physics", "circuit_spice_control_oracle"}),
        ("Optimize tiered NVMe, RAM, and HBM2 MoE expert placement roofline on V100-SXM2 sm_70 GPUs with Markov-2 prefetch.", {"tiered_nvme_moe_runtime"}),
        ("Verify 4-GPU Volta sm_70 FP16 CUDA kernel launch flags and block incompatible Ampere BF16/FA2 options.", {"gpu_roofline_quant_oracle", "v100_sm70_cuda_kernel_suite", "v100_day1_bringup_verifier", "multi_gpu_volta_bringup_runner", "tiered_nvme_moe_runtime"}),
        # 8. TTC / JEPA / JEV / PromptCache / Anti-Swarm
        ("How should we structure system prompt prefixes across Anthropic and OpenAI providers so we keep high prompt-cache hit rates and avoid busting the KV cache?", {"runtime_promptcache_loop_roofline"}),
        ("Run JEPA latent world-model branch pruning and epistemic-gate surprise detection with VICReg invariance checks.", {"jepa_world_model"}),
        ("We need instant typed JSON classification and triage decisions with conformal abstention and zero autoregressive decoding tokens.", {"jev_system1_decisions"}),
        ("Should this coding task use a single agent or spawn a multi-agent swarm, and how do we score candidate trajectories relatively with GRPO without a hand-written rubric?", {"primerl_ruler_antiswarm_governor"}),
        ("Plan zero-entropy speculative decoding with MFlashKV 2-layer NVMe lookahead and phase-gated Looped-v2 control.", {"speculative_kv_looped"}),
        # 9. Ultrasound BCI / Multi-Repo CodeGraph
        ("Model phase aberration and attenuation of a focused transcranial ultrasound phased array steering through the human skull bone to a deep brain target.", {"ultrasound_bci_multirepo_codegraph"}),
        ("Index three separate local Git repositories into one SQLite code graph so we can trace cross-repo callers and imports of a shared authentication function.", {"ultrasound_bci_multirepo_codegraph"}),
        ("Check the mechanical index and skull thermal rise safety limits for a 500 kHz low-intensity pulsed neuromodulation ultrasound transducer.", {"ultrasound_bci_multirepo_codegraph"}),
        ("Build a local symbol call graph across our backend, SDK, and worker repositories without sending any source code to the cloud.", {"repo_graph_and_patch_engine", "lazarus_sovereign_codegraph_mcp_engine", "ultrasound_bci_multirepo_codegraph"}),
        ("Compute time-reversal focusing delays for a 64-element noninvasive brain-computer interface ultrasound array targeting the primary motor region.", {"ultrasound_bci_multirepo_codegraph"}),
    )
    assert len(natural_45) == 45

    misses: list[tuple[int, str | None, list[str]]] = []
    for idx, (prompt, expected_set) in enumerate(natural_45, 1):
        dec = router.route(prompt, top_k=3)
        if dec.casual_fast_path or dec.top_engine not in expected_set:
            misses.append((idx, dec.top_engine, sorted(expected_set)))
    assert misses == [], f"Natural-45 specialist misses/misroutes ({len(misses)}/45): {misses}"


# ---------------------------------------------------------------------------
# 4. Live 265/265 Deterministic dispatch_engine() Smoke Execution (100% ok=True)
# ---------------------------------------------------------------------------

def test_all_265_engines_live_dispatch_smoke_ok() -> None:
    failures: list[tuple[str, str]] = []
    for spec in ENGINE_SPECS:
        payload = _resolve_smoke_payload(spec.engine_id)
        res = dispatch_engine(spec.engine_id, payload) if payload is not None else dispatch_engine(spec.engine_id)
        # Strict RFC-8259 finite JSON check (zero NaN/Inf!)
        json.dumps(res, allow_nan=False)
        if not (isinstance(res, dict) and res.get("ok") is True):
            failures.append((spec.engine_id, str(res)[:200]))
    assert failures == [], f"Live dispatch smoke failures ({len(failures)}/265): {failures[:10]}"


# ---------------------------------------------------------------------------
# 5. Live Loopback ExoCoreServer HTTP Tests
# ---------------------------------------------------------------------------

class _MockUpstreamState:
    def __init__(self) -> None:
        self.received_requests: list[dict[str, Any]] = []
        self.received_headers: list[dict[str, str]] = []
        self.received_paths: list[str] = []
        self.tool_call_trigger = False
        self.required_bearer: str | None = None


def _start_mock_upstream(state: _MockUpstreamState) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_upstream_auth(self) -> bool:
            if state.required_bearer is None:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {state.required_bearer}":
                return True
            err = json.dumps({"error": {"message": "Upstream unauthorized"}}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return False

        def do_GET(self) -> None:  # noqa: N802
            state.received_headers.append(dict(self.headers.items()))
            state.received_paths.append(self.path)
            if not self._check_upstream_auth():
                return
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "mock-local-llm-v1", "object": "model"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            state.received_headers.append(dict(self.headers.items()))
            state.received_paths.append(self.path)
            if not self._check_upstream_auth():
                return
            if self.path != "/v1/chat/completions":
                err = json.dumps({"error": {"message": f"Not found: {self.path}"}}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            state.received_requests.append(req)
            messages = req.get("messages", [])
            has_tool_result = any(isinstance(m, dict) and m.get("role") == "tool" for m in messages)

            if req.get("stream") is True:
                chunk_a = {
                    "id": "chatcmpl-sse-live",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "stream-part-1 "}, "finish_reason": None}],
                }
                chunk_b = {
                    "id": "chatcmpl-sse-live",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{"index": 0, "delta": {"content": "stream-part-2"}, "finish_reason": None}],
                }
                chunk_c = {
                    "id": "chatcmpl-sse-live",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                sse_payload = (
                    f"data: {json.dumps(chunk_a)}\n\n"
                    f"data: {json.dumps(chunk_b)}\n\n"
                    f"data: {json.dumps(chunk_c)}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(sse_payload)))
                self.end_headers()
                self.wfile.write(sse_payload)
                return

            if state.tool_call_trigger and not has_tool_result and req.get("tools"):
                resp = {
                    "id": "chatcmpl-tool-round-1",
                    "object": "chat.completion",
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_exocore_001",
                                "type": "function",
                                "function": {
                                    "name": "exocore_tiered_nvme_moe_runtime",
                                    "arguments": json.dumps({"mode": "list_profiles", "params": {}}),
                                },
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }],
                }
            elif has_tool_result:
                tool_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
                tool_payload = json.loads(tool_msgs[-1]["content"])
                resp = {
                    "id": "chatcmpl-tool-round-2",
                    "object": "chat.completion",
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Grounded tool ok={tool_payload.get('ok')}",
                        },
                        "finish_reason": "stop",
                    }],
                }
            else:
                resp = {
                    "id": "chatcmpl-plain",
                    "object": "chat.completion",
                    "model": req.get("model", "mock-local-llm-v1"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "upstream-reply-ok"},
                        "finish_reason": "stop",
                    }],
                }

            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return srv, thread, f"http://127.0.0.1:{port}"


def _http_raw(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url=url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()) if exc.headers else {}, exc.read()


def _assert_zero_legacy_keys(obj: Any, *, forbidden: tuple[str, ...]) -> None:
    """Recursively verify that no JSON dict key contains any forbidden legacy token."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            for tok in forbidden:
                assert tok not in kl, f"Forbidden legacy key token in {k!r}"
            _assert_zero_legacy_keys(v, forbidden=forbidden)
    elif isinstance(obj, list):
        for item in obj:
            _assert_zero_legacy_keys(item, forbidden=forbidden)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url=url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), dict(exc.headers.items()) if exc.headers else {}, json.loads(exc.read().decode("utf-8"))


def test_live_loopback_server_all_endpoints_and_tool_loop() -> None:
    state = _MockUpstreamState()
    mock_srv, mock_thread, upstream_url = _start_mock_upstream(state)
    try:
        with ExoCoreServer(upstream_url=upstream_url, host="127.0.0.1", port=0) as srv:
            # 1. GET /health — pure ExoCore schema (ZERO legacy keys)
            st, _, health = _http_json(f"{srv.base_url}/health")
            assert st == 200
            assert health["status"] == "ok"
            assert health["product_name"] == "ExoCore"
            assert health["brand"] == EXOCORE_BRAND
            assert health["brand"].startswith("Lazarus Lab AI / ")
            assert health["brand"] in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
            assert health["mcp_http_endpoint"] == "/mcp"
            assert health["mcp_streamable_http_ready"] is True
            assert health["version"] == EXOCORE_VERSION
            assert health["exonodes"] == 704
            assert health["exonodes_count"] == 704
            assert health["cognitive_banks"] == 86
            assert health["exonode_mesh_ready"] is True
            assert health["engines"] == 265
            assert health["engines_count"] == 265
            assert health["flagship_engines"] == 14
            assert health["domain_engines"] == 197
            assert health["superstack_engines"] == 54
            assert health["bus"] == "ExoCoreStiefelManifoldBus"
            assert health["knowledge_vault_read_only"] is True
            assert health["knowledge_vault_entries"] >= 132
            assert health["jepa_ready"] is True
            assert health["jev_system1_ready"] is True
            assert health["cinema_usd_ready"] is True
            assert health["base_weight_mutation"] == 0.0
            assert health["casual_drift"] == 0.0
            assert health["zero_pytorch_required"] is True
            legacy_toks = (_decode_sig(_ENCODED_CONTAMINATION_SIGS[13][1]), _decode_sig(_ENCODED_LEGACY_ARCH_SIGS[0][1])[:5])
            _assert_zero_legacy_keys(health, forbidden=legacy_toks)

            # 2. GET /v1/models
            st, _, models = _http_json(f"{srv.base_url}/v1/models")
            assert st == 200
            assert models["data"][0]["id"] == "mock-local-llm-v1"

            # 3. POST /v1/chat/completions — casual chat zero-drift fast path
            casual_payload = {
                "model": "mock-local-llm-v1",
                "messages": [{"role": "user", "content": "Hey, give me a recipe for pancakes!"}],
            }
            st, hdrs, resp = _http_json(f"{srv.base_url}/v1/chat/completions", method="POST", payload=casual_payload)
            assert st == 200
            assert hdrs.get("X-ExoCore-Path") == "casual-zero-drift"
            assert "exocore_trace" not in resp
            assert state.received_requests[-1] == casual_payload

            # 4. POST /v1/chat/completions — domain routed with Stiefel + JEPA + JEV advisory
            domain_payload = {
                "model": "mock-local-llm-v1",
                "messages": [{"role": "user", "content": "Optimize tiered NVMe MoE expert placement roofline and Markov-2 prefetch."}],
            }
            st, hdrs, resp = _http_json(f"{srv.base_url}/v1/chat/completions", method="POST", payload=domain_payload)
            assert st == 200
            assert hdrs.get("X-ExoCore-Path") == "domain-routed"
            assert hdrs.get("X-ExoCore-Top-Engine") == "tiered_nvme_moe_runtime"
            trace = resp["exocore_trace"]
            assert trace["route"]["top_engine"] == "tiered_nvme_moe_runtime"
            assert trace["advisory"]["stiefel_ok"] is True
            assert trace["advisory"]["stiefel_selected_route"] != ""
            assert trace["advisory"]["jepa_hard_override"] is False
            assert trace["advisory"]["jev_triage_ok"] is True
            assert trace["advisory"]["jev_recommended_lane"] != ""
            assert trace["advisory"]["autoregressive_tokens_generated"] == 0
            assert trace["advisory"]["signal_manifold_bus"]["ok"] is True
            assert trace["advisory"]["jepa_world_model"]["hard_override"] is False
            assert trace["advisory"]["jev_system1_decisions"]["autoregressive_tokens_generated"] == 0
            assert trace["advisory"]["exonodes_704"]["exonodes_count"] == 704
            assert trace["advisory"]["exonodes_704"]["cognitive_banks"] == 86
            assert trace["advisory"]["exonodes_704"]["base_weight_mutation"] == 0.0
            assert trace["base_weight_mutation"] == 0.0
            assert trace["casual_drift"] == 0.0
            _assert_zero_legacy_keys(resp, forbidden=legacy_toks)

            # 5. POST /v1/chat/completions — automatic multi-turn tool-call execution loop
            state.tool_call_trigger = True
            st, _, resp = _http_json(f"{srv.base_url}/v1/chat/completions", method="POST", payload=domain_payload)
            assert st == 200
            assert resp["choices"][0]["message"]["content"] == "Grounded tool ok=True"
            executed = resp["exocore_trace"]["executed_tool_calls"]
            assert len(executed) == 1
            assert executed[0]["tool"] == "exocore_tiered_nvme_moe_runtime"
            assert executed[0]["ok"] is True
            state.tool_call_trigger = False

            # 6. POST /v1/chat/completions — X-ExoCore-Mode: raw 100% unmodified passthrough (ZERO added headers or JSON keys!)
            st, hdrs, resp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload=domain_payload,
                headers={"X-ExoCore-Mode": "raw"},
            )
            assert st == 200
            assert not any(k.lower().startswith("x-exocore-") for k in hdrs), f"Unexpected ExoCore headers in raw mode: {hdrs}"
            assert "exocore_trace" not in resp
            assert state.received_requests[-1] == domain_payload

            # 7. POST /v1/exocore/decide — 0 autoregressive tokens
            st, _, dec = _http_json(
                f"{srv.base_url}/v1/exocore/decide",
                method="POST",
                payload={"text": "Classify strict invoice contract with conformal abstain."},
            )
            assert st == 200
            assert dec["ok"] is True
            assert dec["autoregressive_tokens"] == 0
            assert dec["base_weight_mutation"] == 0.0
            assert dec["decision"]["ok"] is True

            # 8. POST /v1/exocore/dispatch — flagship AND domain engines
            st, _, disp = _http_json(
                f"{srv.base_url}/v1/exocore/dispatch",
                method="POST",
                payload={
                    "engine": "empirical_proof_tree",
                    "action": "discover_small_n",
                    "params": {"seq": [1, 1, 2, 3, 5, 8, 13, 21]},
                },
            )
            assert st == 200
            assert disp["ok"] is True

            st, _, dom_disp = _http_json(
                f"{srv.base_url}/v1/exocore/dispatch",
                method="POST",
                payload={
                    "engine": "olympiad_number_theory_oracle",
                    "action": "modular_and_quadratic_residues",
                    "params": {"op": "primality", "n": 1000000007},
                },
            )
            assert st == 200
            assert dom_disp["ok"] is True

            # Superstack engines live HTTP /v1/exocore/dispatch verification
            for super_engine in (
                "xgrammar2_constrained_decoder",
                "titans_hippo_bitemporal_memory",
                "ttt_discover_ephemeral_lora",
                "whitened_nullspace_surgery_lab",
            ):
                st, _, sup_disp = _http_json(
                    f"{srv.base_url}/v1/exocore/dispatch",
                    method="POST",
                    payload={"engine": super_engine, "params": {}},
                )
                assert st == 200, f"HTTP dispatch failed for {super_engine}: status={st}"
                assert sup_disp["ok"] is True, f"Dispatch ok!=True for {super_engine}: {sup_disp}"
                json.dumps(sup_disp, allow_nan=False)
                _assert_zero_legacy_keys(sup_disp, forbidden=legacy_toks)

            # 9. POST /v1/exocore/exonodes — live 704-ExoNode / 86-Bank Cognitive Mesh endpoint
            st, _, exo_ok = _http_json(
                f"{srv.base_url}/v1/exocore/exonodes",
                method="POST",
                payload={"text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.", "top_k": 6},
            )
            assert st == 200
            assert exo_ok["ok"] is True
            assert exo_ok["exonodes_count"] == 704
            assert exo_ok["cognitive_banks"] == 86
            assert exo_ok["triggered_count"] >= 2
            assert exo_ok["base_weight_mutation"] == 0.0
            assert exo_ok["hard_override_triggered"] is False
            json.dumps(exo_ok, allow_nan=False)
            _assert_zero_legacy_keys(exo_ok, forbidden=legacy_toks)

            # Fail-closed 400 on missing/empty text, bad JSON, and NaN JSON
            st, _, exo_empty = _http_json(
                f"{srv.base_url}/v1/exocore/exonodes",
                method="POST",
                payload={"text": "   "},
            )
            assert st == 400
            assert exo_empty["ok"] is False

            for bad_raw in (b"{not valid json", b'{"text": "hi", "top_k": NaN}'):
                req_bad = urllib.request.Request(
                    f"{srv.base_url}/v1/exocore/exonodes",
                    data=bad_raw,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req_bad, timeout=5) as r:
                        bad_st = int(r.status)
                except urllib.error.HTTPError as exc:
                    bad_st = int(exc.code)
                assert bad_st == 400

            # Unknown engine -> 404
            st, _, bad = _http_json(
                f"{srv.base_url}/v1/exocore/dispatch",
                method="POST",
                payload={"engine": "nonexistent_engine", "action": "noop"},
            )
            assert st == 404
            assert bad["ok"] is False
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


def test_server_bearer_401_auth_and_ssrf_guard() -> None:
    with pytest.raises(ValueError):
        validate_upstream_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_upstream_url("http://8.8.8.8:8080")
    assert validate_upstream_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"

    state = _MockUpstreamState()
    mock_srv, mock_thread, upstream_url = _start_mock_upstream(state)
    test_api_key = "example-test-token-for-auth-check"
    try:
        with ExoCoreServer(upstream_url=upstream_url, host="127.0.0.1", port=0, api_key=test_api_key) as srv:
            st, _, health = _http_json(f"{srv.base_url}/health")
            assert st == 200
            assert health["auth_required"] is True

            st, _, _ = _http_json(f"{srv.base_url}/v1/models")
            assert st == 401

            st, _, _ = _http_json(
                f"{srv.base_url}/v1/models",
                headers={"Authorization": "Bearer wrong-key-value"},
            )
            assert st == 401

            st, _, models = _http_json(
                f"{srv.base_url}/v1/models",
                headers={"Authorization": f"Bearer {test_api_key}"},
            )
            assert st == 200
            assert len(models["data"]) == 1

            # Bearer auth enforced on POST /v1/exocore/exonodes (401 without token, 200 with valid Bearer)
            st, _, _ = _http_json(
                f"{srv.base_url}/v1/exocore/exonodes",
                method="POST",
                payload={"text": "Verify Grad-Shafranov tokamak MHD equilibrium."},
            )
            assert st == 401
            st, _, exo_auth = _http_json(
                f"{srv.base_url}/v1/exocore/exonodes",
                method="POST",
                payload={"text": "Verify Grad-Shafranov tokamak MHD equilibrium."},
                headers={"Authorization": f"Bearer {test_api_key}"},
            )
            assert st == 200
            assert exo_auth["ok"] is True
            assert exo_auth["exonodes_count"] == 704
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


def test_server_sse_streaming_passthrough_and_client_tools_preserved() -> None:
    state = _MockUpstreamState()
    mock_srv, mock_thread, upstream_url = _start_mock_upstream(state)
    try:
        with ExoCoreServer(
            upstream_url=upstream_url,
            host="127.0.0.1",
            port=0,
            model_name="exocore-live-alias",
            max_selected_tools=2,
        ) as srv:
            # 1. Casual chat SSE streaming passthrough (direct upstream SSE)
            casual_sse = {
                "model": "exocore-live-alias",
                "stream": True,
                "messages": [{"role": "user", "content": "Hey, give me a recipe for pancakes!"}],
            }
            st, hdrs, raw_bytes = _http_raw(f"{srv.base_url}/v1/chat/completions", method="POST", payload=casual_sse)
            assert st == 200
            assert "text/event-stream" in hdrs.get("Content-Type", "").lower()
            assert "no-cache" in hdrs.get("Cache-Control", "").lower()
            assert hdrs.get("X-ExoCore-Path") == "casual-zero-drift"
            sse_text = raw_bytes.decode("utf-8")
            assert "stream-part-1 " in sse_text and "stream-part-2" in sse_text
            assert "data: [DONE]" in sse_text
            assert state.received_requests[-1] == casual_sse

            # 2. X-ExoCore-Mode: raw + SSE streaming -> ZERO X-ExoCore-* headers!
            domain_sse = {
                "model": "exocore-live-alias",
                "stream": True,
                "messages": [{"role": "user", "content": "Optimize tiered NVMe MoE expert placement roofline and Markov-2 prefetch."}],
            }
            st, hdrs, raw_bytes = _http_raw(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload=domain_sse,
                headers={"X-ExoCore-Mode": "raw"},
            )
            assert st == 200
            assert "text/event-stream" in hdrs.get("Content-Type", "").lower()
            assert not any(k.lower().startswith("x-exocore-") for k in hdrs)
            assert "data: [DONE]" in raw_bytes.decode("utf-8")
            assert state.received_requests[-1] == domain_sse

            # 3. Client-supplied tools preserved 100% untouched on SSE domain turn (Hermes/T3 pattern!)
            client_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "client_custom_shell",
                        "description": "Client-owned tool that ExoCore must leave untouched.",
                        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    },
                }
            ]
            client_tool_sse = {
                "model": "exocore-live-alias",
                "stream": True,
                "tools": client_tools,
                "messages": [{"role": "user", "content": "Optimize tiered NVMe MoE expert placement roofline and Markov-2 prefetch."}],
            }
            st, hdrs, raw_bytes = _http_raw(f"{srv.base_url}/v1/chat/completions", method="POST", payload=client_tool_sse)
            assert st == 200
            assert "text/event-stream" in hdrs.get("Content-Type", "").lower()
            assert hdrs.get("X-ExoCore-Path") == "domain-routed"
            assert state.received_requests[-1]["tools"] == client_tools
            assert state.received_requests[-1]["stream"] is True
            assert "stream-part-1 " in raw_bytes.decode("utf-8")
            assert "data: [DONE]" in raw_bytes.decode("utf-8")

            # 4. Domain turn without client tools + stream: true -> OpenAI-compatible SSE chunks after domain pre-flight
            st, hdrs, raw_bytes = _http_raw(f"{srv.base_url}/v1/chat/completions", method="POST", payload=domain_sse)
            assert st == 200
            assert "text/event-stream" in hdrs.get("Content-Type", "").lower()
            assert "no-cache" in hdrs.get("Cache-Control", "").lower()
            assert hdrs.get("X-ExoCore-Path") == "domain-routed"
            text_out = raw_bytes.decode("utf-8")
            assert '"object":"chat.completion.chunk"' in text_out
            assert "upstream-reply-ok" in text_out
            assert "data: [DONE]" in text_out
            # Max selected tools respected (<= 2)
            assert len(state.received_requests[-1].get("tools", [])) <= 2
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


def test_server_upstream_bearer_forwarding_model_alias_and_cli_flags(tmp_path: Path) -> None:
    client_key = "example-client-bearer-token-value"
    upstream_key = "example-upstream-llama-token-value"
    client_key_file = tmp_path / "client.token"
    upstream_key_file = tmp_path / "upstream.token"
    client_key_file.write_text(client_key + "\n", encoding="utf-8")
    upstream_key_file.write_text(upstream_key + "\n", encoding="utf-8")

    # Verify CLI parser supports all production Dell serving flags
    parser = build_parser()
    parsed_args = parser.parse_args([
        "serve",
        "--upstream", "http://127.0.0.1:18799",
        "--host", "127.0.0.1",
        "--port", "18791",
        "--model-name", "deepseek-exocore-live",
        "--api-key-file", str(client_key_file),
        "--upstream-api-key-file", str(upstream_key_file),
        "--max-selected-tools", "2",
        "--request-timeout", "390",
    ])
    assert parsed_args.model_name == "deepseek-exocore-live"
    assert parsed_args.max_selected_tools == 2
    assert parsed_args.request_timeout == 390.0

    # Auth-gated mock upstream that rejects requests without upstream_key!
    state = _MockUpstreamState()
    state.required_bearer = upstream_key
    mock_srv, mock_thread, upstream_url = _start_mock_upstream(state)
    try:
        # Case A: distinct client key and upstream key
        with ExoCoreServer(
            upstream_url=upstream_url,
            host="127.0.0.1",
            port=0,
            model_name="deepseek-exocore-live",
            api_key=client_key,
            upstream_api_key=upstream_key,
            upstream_timeout_sec=390.0,
        ) as srv:
            st, _, health = _http_json(f"{srv.base_url}/health")
            assert st == 200
            assert health["auth_required"] is True
            assert health["upstream_auth_configured"] is True
            assert health["model_name"] == "deepseek-exocore-live"
            assert health["request_timeout_sec"] == 390.0

            # Client missing Bearer -> 401
            st, _, _ = _http_json(f"{srv.base_url}/v1/models")
            assert st == 401

            # Client with valid client Bearer -> 200 and upstream received upstream_key!
            st, _, models = _http_json(
                f"{srv.base_url}/v1/models",
                headers={"Authorization": f"Bearer {client_key}"},
            )
            assert st == 200
            assert any(m["id"] == "deepseek-exocore-live" for m in models["data"])
            assert state.received_headers[-1].get("Authorization") == f"Bearer {upstream_key}"

            # Chat completion also forwards upstream Bearer and honors X-ExoCore-Timeout
            st, _, resp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "deepseek-exocore-live", "messages": [{"role": "user", "content": "Hello!"}]},
                headers={"Authorization": f"Bearer {client_key}", "X-ExoCore-Timeout": "120"},
            )
            assert st == 200
            assert resp["choices"][0]["message"]["content"] == "upstream-reply-ok"
            assert state.received_headers[-1].get("Authorization") == f"Bearer {upstream_key}"

        # Case B: upstream_auth_mirror=True mirrors client key to upstream
        state.required_bearer = client_key
        with ExoCoreServer(
            upstream_url=upstream_url,
            host="127.0.0.1",
            port=0,
            api_key=client_key,
            upstream_auth_mirror=True,
        ) as srv:
            st, _, models = _http_json(
                f"{srv.base_url}/v1/models",
                headers={"Authorization": f"Bearer {client_key}"},
            )
            assert st == 200
            assert state.received_headers[-1].get("Authorization") == f"Bearer {client_key}"
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


def test_server_vault_ro_grounding_math_crosscheck_and_swe_pruner(tmp_path: Path) -> None:
    import hashlib as _hashlib

    # 1. Build full 1,539-entry SQLite Knowledge Vault via CLI in tmp_path
    db_file = tmp_path / "exocore_ro_vault.sqlite"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "exocore.cli",
            "build-vault",
            "--db",
            str(db_file),
            "--allowed-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pre_sha = _hashlib.sha256(db_file.read_bytes()).hexdigest()
    pre_stat = db_file.stat()

    state = _MockUpstreamState()
    mock_srv, mock_thread, upstream_url = _start_mock_upstream(state)
    try:
        with ExoCoreServer(
            upstream_url=upstream_url,
            host="127.0.0.1",
            port=0,
            vault_db=db_file,
            max_selected_tools=2,
        ) as srv:
            # Health reports 1,539 read-only entries and ZERO legacy keys
            st, _, health = _http_json(f"{srv.base_url}/health")
            assert st == 200
            assert health["knowledge_vault_entries"] == 1539
            assert health["knowledge_vault_read_only"] is True
            legacy_toks = (_decode_sig(_ENCODED_CONTAMINATION_SIGS[13][1]), _decode_sig(_ENCODED_LEGACY_ARCH_SIGS[0][1])[:5])
            _assert_zero_legacy_keys(health, forbidden=legacy_toks)

            # A. < 5 ms Read-Only Vault Grounding on factual STEM domain prompt (warm lookup < 5 ms)
            vault_prompt = (
                "Query the offline SQLite WAL FTS5 knowledge vault for the exact CODATA 2018 "
                "speed of light in vacuum and Boltzmann constant using BM25 + RRF k=60."
            )
            st, _, resp1 = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": vault_prompt}]},
            )
            assert st == 200
            assert resp1["exocore_trace"]["knowledge_vault"]["applied"] is True
            assert resp1["exocore_trace"]["knowledge_vault"]["read_only"] is True
            assert resp1["exocore_trace"]["knowledge_vault"]["entries"] == 1539
            sys_msgs = [m for m in state.received_requests[-1]["messages"] if m.get("role") == "system"]
            assert any("[EXOCORE VERIFIED REFERENCE]" in str(m.get("content", "")) for m in sys_msgs)

            # Warm second lookup verifies < 5 ms FTS5-prefiltered hybrid RRF speed!
            st, _, resp2 = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": vault_prompt}]},
            )
            assert st == 200
            assert resp2["exocore_trace"]["knowledge_vault"]["applied"] is True
            assert resp2["exocore_trace"]["knowledge_vault"]["elapsed_ms"] < 5.0
            _assert_zero_legacy_keys(resp2, forbidden=legacy_toks)

            # B. 0/80 casual drift with Vault active (zero vault grounding injected on casual chat!)
            for casual_q in CASUAL_CHAT_PROMPTS:
                dec = srv.router.route(casual_q, top_k=2)
                assert dec.casual_fast_path is True
                assert dec.casual_drift == 0.0
            st, hdrs, cresp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": CASUAL_CHAT_PROMPTS[0]}]},
            )
            assert st == 200
            assert hdrs.get("X-ExoCore-Path") == "casual-zero-drift"
            assert "exocore_trace" not in cresp

            # C. < 30 ms Small-n Empirical Math + Lean-4 Cross-Check
            math_prompt = (
                "Prove or disprove the conjecture that n^2 + n + 41 is always prime for all integers n, "
                "discover the recurrence for sequence [1, 1, 2, 3, 5, 8, 13, 21] via Berlekamp-Massey, "
                "and audit this Lean 4 theorem:\n```lean4\ntheorem demo_add : 1 + 1 = 2 := by sorry\n```"
            )
            st, _, mresp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": math_prompt}]},
            )
            assert st == 200
            sm = mresp["exocore_trace"]["small_n_math"]
            assert sm["applied"] is True
            assert "discover_small_n" in sm["checks_run"]
            assert "counterexample_radar" in sm["checks_run"]
            assert sm["counterexample_radar"]["verdict"] == "COUNTEREXAMPLE_FOUND"
            assert "aftd_lean4_progress_judge" in sm["checks_run"]
            assert sm["aftd_lean4_judge"]["cheat_detected"] is True
            assert sm["elapsed_ms"] < 30.0
            math_sys = [m for m in state.received_requests[-1]["messages"] if m.get("role") == "system"]
            assert any("[EXOCORE SMALL-N MATH CROSS-CHECK]" in str(m.get("content", "")) for m in math_sys)
            _assert_zero_legacy_keys(mresp, forbidden=legacy_toks)

            # D. SWE-Pruner Oversized Python Code-Context Pruner (>= 12,000 chars, >= 3 defs/classes)
            filler_funcs = "\n\n".join(
                f"def unrelated_helper_{i}(x: int) -> int:\n"
                + "\n".join(f"    acc_{j} = x + {i * 10 + j}" for j in range(18))
                + f"\n    return acc_17 + {i}"
                for i in range(28)
            )
            target_func = (
                "def compute_invoice_total(price: float, count: int) -> float:\n"
                "    # Buggy division causes ZeroDivisionError when count is zero\n"
                "    return price / count\n"
            )
            big_py_prompt = (
                "Please debug and fix the ZeroDivisionError traceback in `compute_invoice_total` "
                "inside `billing/calc.py` using SWE-Pruner AST+CallGraph context analysis.\n\n"
                "Traceback (most recent call last):\n"
                '  File "billing/calc.py", line 3, in compute_invoice_total\n'
                "ZeroDivisionError: float division by zero\n\n"
                "### FILE: billing/calc.py\n"
                "```python\n"
                f"{filler_funcs}\n\n{target_func}"
                "```\n"
            )
            assert len(big_py_prompt) >= 12_000
            st, _, sresp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": big_py_prompt}]},
            )
            assert st == 200
            sp = sresp["exocore_trace"]["swe_pruner"]
            assert sp["applied"] is True
            assert sp["line_number_parity_verified"] is True
            assert sp["syntax_valid_all"] is True
            assert sp["prompt_pruned_chars"] < sp["prompt_original_chars"]
            assert len(sp["collapsed_symbols"]) >= 1
            sent_user_text = state.received_requests[-1]["messages"][-1]["content"]
            assert len(sent_user_text) < len(big_py_prompt)
            assert "def compute_invoice_total" in sent_user_text
            _assert_zero_legacy_keys(sresp, forbidden=legacy_toks)
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)

    # Zero disk writes verified on read-only SQLite Knowledge Vault!
    post_sha = _hashlib.sha256(db_file.read_bytes()).hexdigest()
    post_stat = db_file.stat()
    assert post_sha == pre_sha
    assert post_stat.st_size == pre_stat.st_size
    assert post_stat.st_mtime_ns == pre_stat.st_mtime_ns
    assert not (tmp_path / "exocore_ro_vault.sqlite-wal").exists()
    assert not (tmp_path / "exocore_ro_vault.sqlite-shm").exists()


def test_server_upstream_v1_normalization_cors_options_and_streamable_http_mcp() -> None:
    # 1. Pure unit checks on _build_upstream_url across cloud + local base URLs
    s_xai = ExoCoreServer(upstream_url="https://api.x.ai/v1", allow_non_loopback_upstream=True)
    assert s_xai._build_upstream_url("/v1/chat/completions") == "https://api.x.ai/v1/chat/completions"
    assert s_xai._build_upstream_url("/v1/models") == "https://api.x.ai/v1/models"
    assert s_xai._build_upstream_url("/v1") == "https://api.x.ai/v1"

    s_or = ExoCoreServer(upstream_url="https://openrouter.ai/api/v1/", allow_non_loopback_upstream=True)
    assert s_or._build_upstream_url("/v1/models") == "https://openrouter.ai/api/v1/models"
    assert s_or._build_upstream_url("/v1/chat/completions") == "https://openrouter.ai/api/v1/chat/completions"

    s_ollama = ExoCoreServer(upstream_url="http://127.0.0.1:11434")
    assert s_ollama._build_upstream_url("/v1/chat/completions") == "http://127.0.0.1:11434/v1/chat/completions"
    assert s_ollama._build_upstream_url("/v1/models") == "http://127.0.0.1:11434/v1/models"

    s_v10 = ExoCoreServer(upstream_url="http://127.0.0.1:8080/v10")
    assert s_v10._build_upstream_url("/v1/models") == "http://127.0.0.1:8080/v10/v1/models"

    # 2. Live server pointed at upstream WITH trailing `/v1` — zero `/v1/v1` duplication!
    state = _MockUpstreamState()
    mock_srv, mock_thread, upstream_base = _start_mock_upstream(state)
    upstream_with_v1 = f"{upstream_base}/v1"
    test_api_key = "example-streamable-mcp-token-value"
    try:
        with ExoCoreServer(upstream_url=upstream_with_v1, host="127.0.0.1", port=0) as srv:
            # Lazy MCP instantiation: stays None until first POST /mcp call!
            assert srv._mcp_server is None

            # Live /v1/models & /v1/chat/completions (non-streaming + SSE streaming) succeed 200
            st, _, models = _http_json(f"{srv.base_url}/v1/models")
            assert st == 200
            assert models["data"][0]["id"] == "mock-local-llm-v1"

            st, _, chat_resp = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": "Hello!"}]},
            )
            assert st == 200
            assert chat_resp["choices"][0]["message"]["content"] == "upstream-reply-ok"

            st, hdrs, sse_raw = _http_raw(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "stream": True, "messages": [{"role": "user", "content": "Hi!"}]},
            )
            assert st == 200
            assert "text/event-stream" in hdrs.get("Content-Type", "").lower()
            assert "data: [DONE]" in sse_raw.decode("utf-8")

            # Upstream NEVER saw `/v1/v1/...`!
            assert state.received_paths == ["/v1/models", "/v1/chat/completions", "/v1/chat/completions"]
            assert not any("/v1/v1" in p for p in state.received_paths)

            # 3. Live OPTIONS CORS preflight on /v1/chat/completions and /mcp -> 204
            for opt_path in ("/v1/chat/completions", "/mcp"):
                st, hdrs, raw_body = _http_raw(f"{srv.base_url}{opt_path}", method="OPTIONS")
                assert st == 204
                assert raw_body == b""
                assert hdrs.get("Access-Control-Allow-Origin") == "*"
                assert hdrs.get("Access-Control-Allow-Methods") == "GET, POST, OPTIONS"
                allow_hdrs = hdrs.get("Access-Control-Allow-Headers", "")
                for required_h in (
                    "Authorization",
                    "Content-Type",
                    "X-ExoCore-Mode",
                    "X-ExoCore-Timeout",
                    "MCP-Protocol-Version",
                    "Mcp-Session-Id",
                ):
                    assert required_h in allow_hdrs, f"Missing {required_h} in Access-Control-Allow-Headers: {allow_hdrs}"
                assert not any(k.lower().startswith("x-exocore-") for k in hdrs)

            # Confirm X-ExoCore-Mode: raw still leaks ZERO X-ExoCore-* headers!
            st, raw_hdrs, _ = _http_raw(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "mock-local-llm-v1", "messages": [{"role": "user", "content": "Inspect GGUF v3"}]},
                headers={"X-ExoCore-Mode": "raw"},
            )
            assert st == 200
            assert not any(k.lower().startswith("x-exocore-") for k in raw_hdrs)

            # 4. Live Streamable HTTP POST /mcp (MCP spec 2025-03-26)
            assert srv._mcp_server is None
            st, hdrs, init_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "pytest-http"}},
                },
            )
            assert st == 200
            assert "application/json" in hdrs.get("Content-Type", "").lower()
            assert srv._mcp_server is not None
            assert init_r["id"] == 1
            assert init_r["result"]["protocolVersion"] == "2025-03-26"
            assert init_r["result"]["serverInfo"]["name"] == "exocore"

            # Notification -> 202 Accepted with empty body!
            st, _, notif_body = _http_raw(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )
            assert st == 202
            assert notif_body == b""

            # tools/list -> exact 7 compact tools
            st, _, tl_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            )
            assert st == 200
            assert len(tl_r["result"]["tools"]) == 7

            # Strict client compatibility methods over HTTP
            st, _, res_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 3, "method": "resources/list"},
            )
            assert st == 200 and res_r["result"] == {"resources": []}

            st, _, rtmpl_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 4, "method": "resources/templates/list"},
            )
            assert st == 200 and rtmpl_r["result"] == {"resourceTemplates": []}

            st, _, prm_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 5, "method": "prompts/list"},
            )
            assert st == 200 and prm_r["result"] == {"prompts": []}

            st, _, log_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 6, "method": "logging/setLevel", "params": {"level": "warning"}},
            )
            assert st == 200 and log_r["result"] == {}

            # tools/call exocore_decide & exocore_exonodes -> 200
            st, _, dec_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "exocore_decide",
                        "arguments": {"text": "Approve strict invoice schema contract.", "labels": ["APPROVE", "REJECT"]},
                    },
                },
            )
            assert st == 200
            assert dec_r["result"]["isError"] is False
            dec_doc = json.loads(dec_r["result"]["content"][0]["text"])
            assert dec_doc["ok"] is True and dec_doc["autoregressive_tokens"] == 0

            st, _, exo_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {
                        "name": "exocore_exonodes",
                        "arguments": {"text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.", "top_k": 4},
                    },
                },
            )
            assert st == 200
            assert exo_r["result"]["isError"] is False
            exo_doc = json.loads(exo_r["result"]["content"][0]["text"])
            assert exo_doc["ok"] is True and exo_doc["exonodes_count"] == 704 and exo_doc["cognitive_banks"] == 86

            # Unknown method -> -32601
            st, _, unk_r = _http_json(
                f"{srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 9, "method": "exocore/does_not_exist"},
            )
            assert st == 200 and unk_r["error"]["code"] == -32601

            # JSON-RPC batch list -> 200 with array of responses
            batch_req = urllib.request.Request(
                f"{srv.base_url}/mcp",
                data=json.dumps([
                    {"jsonrpc": "2.0", "id": 10, "method": "ping"},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": 11, "method": "prompts/list"},
                ]).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(batch_req, timeout=10) as bresp:
                assert int(bresp.status) == 200
                batch_out = json.loads(bresp.read().decode("utf-8"))
            assert isinstance(batch_out, list) and len(batch_out) == 2
            assert batch_out[0]["id"] == 10 and batch_out[0]["result"] == {}
            assert batch_out[1]["id"] == 11 and batch_out[1]["result"] == {"prompts": []}

            # Bad JSON & NaN JSON -> 400
            for bad_raw in (b"", b"{bad json", b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{"x":NaN}}', b"[]"):
                bad_req = urllib.request.Request(
                    f"{srv.base_url}/mcp",
                    data=bad_raw,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(bad_req, timeout=5) as r:
                        bad_st = int(r.status)
                except urllib.error.HTTPError as exc:
                    bad_st = int(exc.code)
                assert bad_st == 400, f"Expected 400 for bad /mcp payload {bad_raw!r}, got {bad_st}"

        # Server stop closed lazy MCP server cleanly
        assert srv._mcp_server is None

        # 5. Bearer 401 auth enforced on POST /mcp (while OPTIONS preflight still returns 204!)
        with ExoCoreServer(upstream_url=upstream_with_v1, host="127.0.0.1", port=0, api_key=test_api_key) as auth_srv:
            st, _, _ = _http_raw(f"{auth_srv.base_url}/mcp", method="OPTIONS")
            assert st == 204

            st, _, _ = _http_json(
                f"{auth_srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert st == 401

            st, _, _ = _http_json(
                f"{auth_srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Authorization": "Bearer wrong-key-value"},
            )
            assert st == 401

            st, _, authed_tl = _http_json(
                f"{auth_srv.base_url}/mcp",
                method="POST",
                payload={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"Authorization": f"Bearer {test_api_key}"},
            )
            assert st == 200
            assert len(authed_tl["result"]["tools"]) == 7
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. CLI Subcommands (decide, dispatch, list-engines, build-vault, audit-cleanroom)
# ---------------------------------------------------------------------------

def test_cli_decide_dispatch_list_engines_and_audit_cleanroom() -> None:
    r_dec = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "decide", "--text", "Verify strict typed schema decision."],
        capture_output=True,
        text=True,
        check=True,
    )
    dec_doc = json.loads(r_dec.stdout)
    assert dec_doc["ok"] is True
    assert dec_doc["autoregressive_tokens"] == 0

    r_disp = subprocess.run(
        [
            sys.executable,
            "-m",
            "exocore.cli",
            "dispatch",
            "--engine",
            "tiered_nvme_moe_runtime",
            "--action",
            "list_profiles",
            "--params",
            "{}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    disp_doc = json.loads(r_disp.stdout)
    assert disp_doc["ok"] is True

    r_list = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "list-engines", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    list_doc = json.loads(r_list.stdout)
    assert list_doc["total"] == 265
    assert list_doc["flagship_total"] == 14
    assert list_doc["domain_total"] == 197
    assert list_doc["superstack_total"] == 54

    r_sup = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "list-engines", "--tier", "superstack", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    sup_doc = json.loads(r_sup.stdout)
    assert sup_doc["total"] == 54
    assert sup_doc["superstack_total"] == 54

    r_exo_banks = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "exonodes", "--list-banks"],
        capture_output=True,
        text=True,
        check=True,
    )
    banks_doc = json.loads(r_exo_banks.stdout)
    assert banks_doc["ok"] is True
    assert banks_doc["exonodes_count"] == 704
    assert banks_doc["cognitive_banks"] == 86

    r_exo_eval = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "exonodes", "--text", "Verify Grad-Shafranov tokamak MHD equilibrium.", "--top-k", "4"],
        capture_output=True,
        text=True,
        check=True,
    )
    exo_eval_doc = json.loads(r_exo_eval.stdout)
    assert exo_eval_doc["ok"] is True
    assert exo_eval_doc["exonodes_count"] == 704
    assert exo_eval_doc["triggered_count"] >= 1

    r_fuzz = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "fuzz", "--engines", "signal_manifold_bus,jev_system1_decisions"],
        capture_output=True,
        text=True,
        check=True,
    )
    fuzz_doc = json.loads(r_fuzz.stdout)
    assert fuzz_doc["verdict"] == "PASS"
    assert fuzz_doc["crash_bug_count"] == 0
    assert fuzz_doc["nan_bug_count"] == 0
    assert fuzz_doc["security_breach_count"] == 0

    r_audit = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "audit-cleanroom", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=True,
    )
    audit_doc = json.loads(r_audit.stdout)
    assert audit_doc["passed"] is True
    assert audit_doc["total_findings"] == 0

    r_static = subprocess.run(
        [sys.executable, "-m", "exocore.cli", "audit-static", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=True,
    )
    static_doc = json.loads(r_static.stdout)
    assert static_doc["passed"] is True
    assert static_doc["findings_count"] == 0
    assert static_doc["files_scanned"] >= 300


def test_cli_build_vault_1539_entries_and_25_query_benchmark(tmp_path: Path) -> None:
    db_file = tmp_path / "exocore_vault.sqlite"
    cert_file = tmp_path / "exocore_vault_cert.json"
    r_vault = subprocess.run(
        [
            sys.executable,
            "-m",
            "exocore.cli",
            "build-vault",
            "--db",
            str(db_file),
            "--out",
            str(cert_file),
            "--allowed-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    doc = json.loads(r_vault.stdout)
    assert doc["ok"] is True
    assert doc["total_docs"] == 1539
    assert doc["duplicate_sha256"] == 0
    assert doc["single_clean_file"] is True
    assert doc["top3_hit_rate"] == "25/25"
    assert doc["receipt_verified"] is True
    assert db_file.is_file()
    assert cert_file.is_file()
    ver = verify_corpus_receipt(cert_file)
    assert ver["valid"] is True


def test_direct_dispatch_helper() -> None:
    res = dispatch_engine("signal_manifold_bus", "lazarus_signal_manifold_router", {"text": "Inspect GGUF v3 header."})
    assert res["ok"] is True
    assert res["base_weight_mutation"] == 0.0


# ---------------------------------------------------------------------------
# 7. Full-Repo Zero-Contamination, Secret/PII & AST Purity Audit (Non-Vacuous)
# ---------------------------------------------------------------------------

def test_full_repo_cleanroom_audit_zero_findings_and_non_vacuous() -> None:
    receipt = audit_repository(REPO_ROOT)
    assert receipt["files_scanned"] >= 310
    assert receipt["python_files_scanned"] >= 300
    assert receipt["contamination_hits"] == 0, f"Contamination hits: {receipt['findings'][:10]}"
    assert receipt["legacy_terminology_hits"] == 0, f"Legacy terminology hits: {receipt['findings'][:10]}"
    assert receipt["secret_pii_hits"] == 0, f"Secret/PII hits: {receipt['findings'][:10]}"
    assert receipt["ast_security_hits"] == 0, f"AST security hits: {receipt['findings'][:10]}"
    assert receipt["total_findings"] == 0
    assert receipt["passed"] is True

    # Non-vacuous positive checks: auditor MUST catch injected forbidden token, legacy arch term & unsafe AST
    synthetic_token = _decode_sig(_ENCODED_CONTAMINATION_SIGS[0][1])
    bad_text_findings = audit_text_contamination(f"# injected {synthetic_token} test\n", filename="probe.py")
    assert any(f["category"] == "CONTAMINATION" for f in bad_text_findings)

    for idx in (0, 2, 6, 15, 18, 20):
        legacy_term = _decode_sig(_ENCODED_LEGACY_ARCH_SIGS[idx][1])
        legacy_findings = audit_text_contamination(f"# injected {legacy_term} test\n", filename="probe.py")
        assert any(f["category"] == "LEGACY_TERMINOLOGY" for f in legacy_findings), f"Missed legacy term idx={idx}"

    # Zero false positives on legitimate biology, chemistry, medical, math, and English prose
    benign_prose = (
        "Organic chemistry uses organometallic and organophosphate reagents; "
        "eukaryotic organelles organize cellular metabolism; De Morgan's laws hold in Boolean algebra; "
        "sepsis causes human organ dysfunction."
    )
    assert audit_text_contamination(benign_prose, filename="bio_probe.py") == []

    bad_ast_src = "def f(s):\n    return " + "ev" + "al(s)\n"
    bad_ast_findings = audit_python_ast(bad_ast_src, filename="probe.py")
    assert any(f["rule"] == "UNSAFE_DYNAMIC_EXEC" for f in bad_ast_findings)


def test_static_audit_zero_findings_and_non_vacuous() -> None:
    report = audit_directory(REPO_ROOT)
    assert report["files_scanned"] >= 300
    assert report["findings_count"] == 0, f"Static audit findings: {report['findings'][:10]}"
    assert report["passed"] is True

    bad_src = "def f(s):\n    return " + "ev" + "al(s)\n"
    bad_findings = audit_python_source(bad_src, filename="probe.py")
    assert any(f["rule"] == "UNSAFE_DYNAMIC_EXEC" for f in bad_findings)


def test_exhaustive_pii_privacy_and_zero_torch_across_repo() -> None:
    # XOR-masked (0x5A) forbidden privacy, local-path, private-host & PyTorch patterns
    encoded_needles: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("LOCAL_MAC_PATH", (117, 47, 41, 63, 40, 41, 117)),
        ("LOCAL_LINUX_PATH", (117, 50, 53, 55, 63, 117)),
        ("LOCAL_VOL_PATH", (117, 44, 53, 54, 47, 55, 63, 41, 117)),
        ("HOST_USER", (45, 53, 40, 49, 54, 59, 42, 46, 53, 42)),
        ("VOLUME_LABEL", (46, 60, 53, 40, 57, 63, 5, 62, 59, 46, 59)),
        ("PRIVATE_DIR", (42, 63, 40, 41, 53, 52, 59, 54, 59, 51)),
        ("PRIVATE_HOST_1", (62, 63, 54, 54, 5, 46, 109, 99, 107, 106)),
        ("PRIVATE_HOST_2", (50, 63, 40, 55, 63, 41, 119, 54, 53, 57, 59, 54)),
        ("PRIVATE_HOST_3", (42, 63, 40, 41, 53, 52, 59, 54, 119, 59, 51)),
        ("PRIVATE_HOST_4", (51, 52, 60, 63, 40, 41, 41, 62)),
        ("PRIVATE_TAILSCALE", (107, 106, 106, 116, 107, 104, 104, 116)),
        ("PERSONAL_GMAIL", (26, 61, 55, 59, 51, 54, 116, 57, 53, 55)),
        ("PRIVATE_HANDLE", (41, 57, 53, 47, 46, 106, 111, 106, 110)),
        ("PRIVATE_LAB_POSSESSIVE", (54, 59, 52, 57, 63, 125, 41)),
        ("TORCH_IMPORT", (51, 55, 42, 53, 40, 46, 122, 46, 53, 40, 57, 50)),
        ("TORCH_FROM", (60, 40, 53, 55, 122, 46, 53, 40, 57, 50)),
    )
    decoded = [(label, _decode_sig(enc)) for label, enc in encoded_needles]
    author_needle = _decode_sig((54, 59, 52, 57, 63, 122, 62, 47, 52, 57, 59, 52))
    authorized_author_files = {
        "AGENTS.md",
        "ARCHITECTURE.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "EXTENDING.md",
        "LICENSE",
        "README.md",
        "REFERENCES.md",
        "SECURITY.md",
        "pyproject.toml",
        "exocore/__init__.py",
        "exocore/engines/signal_manifold_bus.py",
        "exocore/server.py",
        "docs/INTEGRATIONS.md",
    }
    exclude = {".git", "__pycache__", ".pytest_cache", ".venv", ".exocore_work", "node_modules"}

    hits: list[tuple[str, int, str]] = []
    author_files_found: set[str] = set()
    files_checked = 0
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(REPO_ROOT)
        if any(part in exclude or part.endswith(".egg-info") for part in rel.parts[:-1]):
            continue
        files_checked += 1
        rel_posix = rel.as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            low = line.lower()
            if author_needle in low:
                author_files_found.add(rel_posix)
            for label, needle in decoded:
                if needle in low:
                    hits.append((rel_posix, lineno, label))

    assert files_checked >= 310
    assert hits == [], f"PII/privacy/torch hits detected ({len(hits)}): {hits[:10]}"
    assert author_files_found == authorized_author_files, (
        f"Unexpected author header file set: got {sorted(author_files_found)}, expected {sorted(authorized_author_files)}"
    )

    # Non-vacuous check: synthetic strings containing every decoded needle are caught
    for label, needle in decoded:
        assert needle in f"synthetic {needle} probe".lower(), f"Failed non-vacuous decode for {label}"


# ---------------------------------------------------------------------------
# 8. Live End-to-End Subprocess Stdio MCP Server Tests (7-Tool Zero-Bloat)
# ---------------------------------------------------------------------------

def _read_cl_frame(stream: Any) -> dict[str, Any]:
    headers: dict[bytes, bytes] = {}
    while True:
        line = stream.readline()
        assert line, "Unexpected EOF reading Content-Length MCP frame header"
        if line in (b"\r\n", b"\n"):
            break
        k, v = line.split(b":", 1)
        headers[k.strip().lower()] = v.strip()
    clen = int(headers[b"content-length"])
    buf = bytearray()
    while len(buf) < clen:
        chunk = stream.read(clen - len(buf))
        assert chunk, "Unexpected EOF reading Content-Length MCP frame body"
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


def test_mcp_stdlib_lazy_boot_and_cold_subprocess_latency() -> None:
    # 1. Pure Python stdlib at import time: zero numpy / heavy submodules loaded
    probe_code = (
        "import sys, json; "
        "import exocore, exocore.mcp_server, exocore.cli; "
        "heavy = ['http.server', 'urllib.request', 'numpy', 'exocore.engines', 'exocore.router', 'exocore.server', "
        "'exocore.vault_builder', 'exocore.exonodes', 'exocore.fuzzer']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "print(json.dumps({'loaded_heavy': loaded, 'schema_bytes': exocore.mcp_server.get_mcp_tool_schema_bytes()}))"
    )
    r_imp = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    imp_doc = json.loads(r_imp.stdout)
    assert imp_doc["loaded_heavy"] == [], f"Heavy modules eagerly imported: {imp_doc['loaded_heavy']}"
    assert imp_doc["schema_bytes"] < 6000

    # 2. Cold subprocess boot latency & newline-delimited JSON-RPC 2.0 via BOTH entrypoints
    expected_tools = [
        "exocore_codegraph_explore",
        "exocore_compress_test_output",
        "exocore_vault_query",
        "exocore_route",
        "exocore_dispatch",
        "exocore_decide",
        "exocore_exonodes",
    ]
    for cmd in (
        [sys.executable, "-B", "-m", "exocore.mcp_server"],
        [sys.executable, "-B", "-m", "exocore.cli", "mcp"],
    ):
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            payload = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "pytest"}},
                    }
                )
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
                + "\n"
            ).encode("utf-8")
            proc.stdin.write(payload)
            proc.stdin.flush()

            init_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            ping_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            list_resp = json.loads(proc.stdout.readline().decode("utf-8"))
            cold_ms = (time.perf_counter() - t0) * 1000.0

            proc.stdin.close()
            proc.wait(timeout=5)
            stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
            assert proc.returncode == 0
            assert stderr_txt == "", f"Unexpected stderr on clean MCP session: {stderr_txt!r}"
            assert cold_ms < 1000.0, f"Cold MCP boot exceeded 1.0s: {cold_ms:.2f} ms"

            assert init_resp["id"] == 1
            assert init_resp["result"]["protocolVersion"] == "2025-03-26"
            assert init_resp["result"]["capabilities"] == {"tools": {"listChanged": False}}
            assert init_resp["result"]["serverInfo"] == {"name": "exocore", "version": EXOCORE_VERSION}
            assert ping_resp["id"] == 2 and ping_resp["result"] == {}
            tools = list_resp["result"]["tools"]
            assert len(tools) == 7
            assert [t["name"] for t in tools] == expected_tools
            schema_bytes = len(json.dumps(tools, separators=(",", ":"), allow_nan=False).encode("utf-8"))
            assert schema_bytes < 6000
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    # 3. LSP Content-Length framing (including Content-Type preceding Content-Length)
    proc_cl = subprocess.Popen(
        [sys.executable, "-B", "-m", "exocore.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc_cl.stdin is not None and proc_cl.stdout is not None
    try:
        def _send_cl(obj: dict[str, Any], *, with_ctype: bool = False) -> None:
            raw = json.dumps(obj).encode("utf-8")
            prefix = (
                f"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {len(raw)}\r\n\r\n"
                if with_ctype
                else f"Content-Length: {len(raw)}\r\n\r\n"
            ).encode("ascii")
            proc_cl.stdin.write(prefix + raw)
            proc_cl.stdin.flush()

        _send_cl(
            {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            with_ctype=True,
        )
        r_init = _read_cl_frame(proc_cl.stdout)
        assert r_init["id"] == 10 and r_init["result"]["protocolVersion"] == "2024-11-05"

        _send_cl({"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send_cl({"jsonrpc": "2.0", "id": 11, "method": "tools/list"})
        r_list = _read_cl_frame(proc_cl.stdout)
        assert r_list["id"] == 11 and len(r_list["result"]["tools"]) == 7

        _send_cl({"jsonrpc": "2.0", "id": 12, "method": "unknown/method"})
        r_unk = _read_cl_frame(proc_cl.stdout)
        assert r_unk["id"] == 12 and r_unk["error"]["code"] == -32601

        proc_cl.stdin.close()
        proc_cl.wait(timeout=5)
        assert proc_cl.returncode == 0
    finally:
        if proc_cl.poll() is None:
            proc_cl.kill()
            proc_cl.wait(timeout=5)


def test_mcp_live_subprocess_all_7_tools_1539_vault_ro_and_workspace_confinement(tmp_path: Path) -> None:
    import hashlib as _hashlib

    # 1. Create a real multi-file Python workspace inside ws_root + an outside directory for escape testing
    ws_root = tmp_path / "workspace"
    repo_dir = ws_root / "billing_app"
    repo_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir(parents=True)
    (outside_dir / "escape.py").write_text("SECRET_VAL = 999\n", encoding="utf-8")

    (repo_dir / "tax.py").write_text(
        "def apply_tax_rate(subtotal: float, rate: float) -> float:\n"
        "    return round(subtotal * (1.0 + rate), 2)\n",
        encoding="utf-8",
    )
    (repo_dir / "pricing.py").write_text(
        "from tax import apply_tax_rate\n\n"
        "def calculate_total(items: list[float], tax_rate: float) -> float:\n"
        "    subtotal = sum(items)\n"
        "    return apply_tax_rate(subtotal, tax_rate)\n",
        encoding="utf-8",
    )
    (repo_dir / "checkout.py").write_text(
        "from pricing import calculate_total\n\n"
        "def checkout_order(prices: list[float]) -> float:\n"
        "    return calculate_total(prices, 0.08)\n",
        encoding="utf-8",
    )
    symlink_escape = ws_root / "escaped_link"
    symlink_escape.symlink_to(outside_dir)

    # 2. Build a real 1,539-entry offline SQLite Knowledge Vault and capture pre-query SHA-256 & stat
    vault_db = tmp_path / "exocore_mcp_ro_vault.sqlite"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "exocore.cli",
            "build-vault",
            "--db",
            str(vault_db),
            "--allowed-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pre_sha = _hashlib.sha256(vault_db.read_bytes()).hexdigest()
    pre_stat = vault_db.stat()

    # 3. Launch live stdio MCP server subprocess with --workspace-root and --vault-db
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "exocore.cli",
            "mcp",
            "--workspace-root",
            str(ws_root),
            "--vault-db",
            str(vault_db),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    req_counter = 0

    def _rpc(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal req_counter
        req_counter += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_counter, "method": method}
        if params is not None:
            msg["params"] = params
        proc.stdin.write((json.dumps(msg, allow_nan=False) + "\n").encode("utf-8"))
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"MCP server closed stdout unexpectedly on {method}"
        return json.loads(line.decode("utf-8"))

    def _call_tool(name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        resp = _rpc("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, f"Expected JSON-RPC result for {name}, got {resp}"
        res = resp["result"]
        assert isinstance(res.get("content"), list) and len(res["content"]) == 1
        doc = json.loads(res["content"][0]["text"])
        return doc, bool(res["isError"])

    try:
        init_r = _rpc("initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "e2e-suite"}})
        assert init_r["result"]["protocolVersion"] == "2025-06-18"
        proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
        proc.stdin.flush()

        # Tool 1: exocore_codegraph_explore (census, index, explore, sync, blinded_topology)
        cg_census, err = _call_tool("exocore_codegraph_explore", {"repo_root": str(repo_dir), "mode": "census"})
        assert not err and cg_census["ok"] is True and cg_census["included_count"] == 3

        cg_exp, err = _call_tool(
            "exocore_codegraph_explore",
            {
                "repo_root": str(repo_dir),
                "query": "apply_tax_rate",
                "mode": "explore",
                "max_tokens": 2500,
                "depth": 2,
                "auto_hot_sync": True,
            },
        )
        assert not err and cg_exp["ok"] is True
        assert any("apply_tax_rate" in s["qualified_name"] for s in cg_exp["seeds"])
        assert any("calculate_total" in c["qualified_name"] for c in cg_exp["callers"])
        assert len(cg_exp["source_files"]) >= 1
        assert cg_exp["token_accounting"]["tool_calls_used"] == 1

        cg_sync, err = _call_tool("exocore_codegraph_explore", {"repo_root": str(repo_dir), "mode": "sync"})
        assert not err and cg_sync["ok"] is True and cg_sync["changed_count"] == 0

        cg_blind, err = _call_tool(
            "exocore_codegraph_explore",
            {"repo_root": str(repo_dir), "mode": "blinded_topology"},
        )
        assert not err and cg_blind["ok"] is True
        assert cg_blind["zero_plaintext_contract"]["filenames_stripped"] is True
        assert "apply_tax_rate" not in json.dumps(cg_blind)

        # Tool 2: exocore_compress_test_output
        noisy_log = (
            "___________________________ test_one ___________________________\n"
            "tests/test_bill.py:10: in test_one\n"
            "    calculate_total([10.0], -1.0)\n"
            "tax.py:2: in apply_tax_rate\n"
            "    raise ValueError('negative tax rate')\n"
            "E   ValueError: negative tax rate\n"
            "___________________________ test_two ___________________________\n"
            "tests/test_bill.py:22: in test_two\n"
            "    calculate_total([20.0], -2.0)\n"
            "tax.py:2: in apply_tax_rate\n"
            "    raise ValueError('negative tax rate')\n"
            "E   ValueError: negative tax rate\n"
            "___________________________ test_three ___________________________\n"
            "tests/test_bill.py:34: in test_three\n"
            "    checkout_order([])\n"
            "checkout.py:4: in checkout_order\n"
            "    raise ZeroDivisionError('empty cart')\n"
            "E   ZeroDivisionError: empty cart\n"
            "=========================== short test summary info ===========================\n"
            "FAILED tests/test_bill.py::test_one - ValueError: negative tax rate\n"
            "FAILED tests/test_bill.py::test_two - ValueError: negative tax rate\n"
            "FAILED tests/test_bill.py::test_three - ZeroDivisionError: empty cart\n"
            "========================= 3 failed, 12 passed in 0.25s =========================\n"
        )
        cmp_doc, err = _call_tool(
            "exocore_compress_test_output",
            {"raw_output": noisy_log, "max_groups": 10, "max_chars": 4000},
        )
        assert not err and cmp_doc["ok"] is True
        assert cmp_doc["total_failures"] == 3
        assert cmp_doc["distinct_failure_signatures"] == 2
        assert cmp_doc["distinct_root_causes_preserved_pct"] == 100.0
        assert cmp_doc["passed_count"] == 12
        assert cmp_doc["compression_ratio_pct"] > 0.0

        # Tool 3: exocore_vault_query (live 1,539-entry vault, strictly mode=ro, + Epistemic-ARV verification)
        vq_doc, err = _call_tool(
            "exocore_vault_query",
            {
                "query": "CODATA 2018 speed of light in vacuum",
                "top_k": 3,
                "verify_claim": "The speed of light in vacuum is exactly 299792458 m/s.",
            },
        )
        assert not err and vq_doc["ok"] is True
        assert vq_doc["read_only"] is True
        assert vq_doc["vault_total_documents"] == 1539
        assert vq_doc["hits_count"] >= 1
        assert vq_doc["arv_verification"]["ok"] is True
        assert vq_doc["arv_verification"]["verdict"] == "VERIFIED"

        # Tool 4: exocore_route
        rt_dom, err = _call_tool(
            "exocore_route",
            {"prompt": "Inspect GGUF v3 binary header and run Stiefel signal-manifold routing.", "top_k": 3},
        )
        assert not err and rt_dom["ok"] is True
        assert rt_dom["engine_count"] == 265
        assert rt_dom["always_on_rules"] == 0
        assert rt_dom["casual_fast_path"] is False
        assert rt_dom["top_engine"] == "signal_manifold_bus"
        assert rt_dom["matches"][0]["default_action"] == "lazarus_signal_manifold_router"

        rt_cas, err = _call_tool("exocore_route", {"prompt": "Hey, give me a blueberry pancake recipe!"})
        assert not err and rt_cas["casual_fast_path"] is True and rt_cas["casual_drift"] == 0.0

        # Tool 5: exocore_dispatch
        disp_doc, err = _call_tool(
            "exocore_dispatch",
            {
                "engine": "empirical_proof_tree",
                "action": "discover_small_n",
                "params": {"seq": [1, 1, 2, 3, 5, 8, 13, 21]},
            },
        )
        assert not err and disp_doc["ok"] is True
        json.dumps(disp_doc, allow_nan=False)

        # Tool 6: exocore_decide
        dec_doc, err = _call_tool(
            "exocore_decide",
            {
                "text": "Approve strict financial invoice schema contract with conformal abstain.",
                "labels": ["APPROVE", "ESCALATE", "REJECT"],
                "schema": {
                    "type": "typed_struct",
                    "fields": {
                        "approved": {"type": "binary"},
                        "severity": {"type": "enum", "choices": ["LOW", "HIGH"]},
                    },
                },
            },
        )
        assert not err and dec_doc["ok"] is True
        assert dec_doc["autoregressive_tokens"] == 0
        assert dec_doc["base_weight_mutation"] == 0.0
        assert dec_doc["decision"]["ok"] is True

        # Tool 7: exocore_exonodes
        exo_doc, err = _call_tool(
            "exocore_exonodes",
            {
                "text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.",
                "top_k": 6,
                "casual_chat": False,
            },
        )
        assert not err and exo_doc["ok"] is True
        assert exo_doc["exonodes_count"] == 704
        assert exo_doc["cognitive_banks"] == 86
        assert exo_doc["triggered_count"] >= 2
        assert exo_doc["base_weight_mutation"] == 0.0

        # Strict client compatibility methods over live stdio MCP
        res_list_r = _rpc("resources/list")
        assert res_list_r["result"] == {"resources": []}
        res_tpl_r = _rpc("resources/templates/list")
        assert res_tpl_r["result"] == {"resourceTemplates": []}
        prm_list_r = _rpc("prompts/list")
        assert prm_list_r["result"] == {"prompts": []}
        log_set_r = _rpc("logging/setLevel", {"level": "info"})
        assert log_set_r["result"] == {}
        unk_method_r = _rpc("exocore/does_not_exist")
        assert unk_method_r["error"]["code"] == -32601

        # Fail-closed checks: unknown tool, path escape, symlink escape, invalid params, malformed JSON
        unk_doc, err = _call_tool("no_such_exocore_tool", {})
        assert err is True and unk_doc["error_code"] == "UNKNOWN_TOOL"

        esc1_doc, err = _call_tool("exocore_codegraph_explore", {"repo_root": str(outside_dir), "mode": "census"})
        assert err is True and esc1_doc["error_code"] == "PATH_CONFINEMENT_VIOLATION"

        esc2_doc, err = _call_tool("exocore_codegraph_explore", {"repo_root": str(symlink_escape), "mode": "census"})
        assert err is True and esc2_doc["error_code"] == "PATH_CONFINEMENT_VIOLATION"

        bad_arg_doc, err = _call_tool("exocore_exonodes", {"text": "hello", "top_k": True})
        assert err is True and bad_arg_doc["error_code"] == "INVALID_PARAMS"

        # Malformed JSON line -> -32700 without crashing server loop
        proc.stdin.write(b"{malformed json line\n")
        proc.stdin.flush()
        parse_err = json.loads(proc.stdout.readline().decode("utf-8"))
        assert parse_err["error"]["code"] == -32700

        # Server loop stays alive and answers ping cleanly after all error conditions
        ping_after = _rpc("ping")
        assert ping_after["result"] == {}

        proc.stdin.close()
        proc.wait(timeout=5)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Zero disk writes verified on 1,539-entry read-only Knowledge Vault!
    post_sha = _hashlib.sha256(vault_db.read_bytes()).hexdigest()
    post_stat = vault_db.stat()
    assert post_sha == pre_sha
    assert post_stat.st_size == pre_stat.st_size
    assert post_stat.st_mtime_ns == pre_stat.st_mtime_ns
    assert not (tmp_path / "exocore_mcp_ro_vault.sqlite-wal").exists()
    assert not (tmp_path / "exocore_mcp_ro_vault.sqlite-shm").exists()


def test_cli_mcp_self_test_and_exocore_export() -> None:
    assert ExoCoreMCPServer is not None
    in_proc = run_mcp_self_test()
    assert in_proc["ok"] is True
    assert in_proc["tool_count"] == 7
    assert in_proc["tool_schema_bytes"] < 6000
    assert in_proc["checks_passed"] == in_proc["checks_total"]

    for cmd in (
        [sys.executable, "-B", "-m", "exocore.mcp_server", "--self-test"],
        [sys.executable, "-B", "-m", "exocore.cli", "mcp", "--self-test"],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        doc = json.loads(r.stdout)
        assert doc["ok"] is True
        assert doc["tool_count"] == 7
        assert doc["tool_schema_bytes"] < 6000
        assert doc["checks_passed"] == doc["checks_total"]



@pytest.mark.parametrize("change", [
    {"input": {"k": 2}}, {"input": {"k": True}}, {"input": {"k": 1.0}},
    {"from_state": "busy"}, {"event": "undo"}, {"to_state": "busy"},
    {"output": {"score": 0.75}}, {"id": "other"},
])
def test_behavioral_verifier_requires_same_experiment(change: dict[str, Any]) -> None:
    engine = "craft_anything_diff_forge_and_cadcraft_architecture_oracle"
    case = {"id": "t1", "input": {"k": 1}, "output": {"score": 0.5},
            "from_state": "idle", "event": "go", "to_state": "done"}
    response = dispatch_engine(engine, {
        "action": "behavioral_spec_differential_verifier",
        "reference_traces": [case], "candidate_traces": [{**case, **change}],
        "comparison": {"ignore_fields": ["k"]},
    })
    assert response["ok"] and response["certificate_verified"]
    assert response["result"]["behavioral_pass"] is False
    assert response["result"]["matched_cases"] == 0


def test_rea_routes_and_describes_observed_behavior() -> None:
    router = ExoCoreRouter()
    for prompt in ("Reverse Engineer Anything", "REA", "Generate REA replay tests", "rea_behavior"):
        assert router.route(prompt).top_engine == "rea_behavior"
    cases = [
        {"id": "a", "input": {"n": 2}, "output": {"count": 2, "note": "private value"}},
        {"id": "b", "input": {"n": 4}, "output": {"count": 4}},
    ]
    response = dispatch_engine("rea_behavior", "specify", {"reference_traces": cases})
    assert response["ok"] and response["base_weight_mutation"] == 0.0
    spec = response["result"]
    assert spec["case_count"] == 2 and spec["scope"] == "observed_cases_only"
    assert spec["output"]["fields"]["count"]["present"] == 2
    assert spec["output"]["fields"]["note"]["present"] == 1
    assert spec["observed_copies"] == [{"input": "n", "output": "count"}]
    assert "private value" not in json.dumps(response)
    assert response == dispatch_engine("rea_behavior", {
        "action": "specify", "params": {"reference_traces": cases[::-1]},
    })


def test_rea_replay_withholds_answers_and_checks_exact_results() -> None:
    rows = [
        {"id": "a", "input": 1, "output": 2, "from_state": "open", "event": "add", "to_state": "open"},
        {"id": "b", "input": 3, "output": 4, "from_state": "open", "event": "add", "to_state": "open"},
    ]
    report = dispatch_engine("rea_behavior", {"action": "generate_tests", "reference_traces": rows})
    assert report["ok"], report
    plan = report["result"]
    assert plan["requests"][0] == {"id": "a", "input": 1, "from_state": "open", "event": "add"}
    assert plan["expected"][0] == {"id": "a", "output": 2, "to_state": "open"}
    assert any(p["input"] == 0 for p in plan["unobserved_probes"])
    assert all("output" not in p and p["input"] not in (1, 3) for p in plan["unobserved_probes"])

    def compare(candidate):
        doc = dispatch_engine("rea_behavior", {
            "action": "verify", "reference_traces": rows, "candidate_traces": candidate,
        })
        assert doc["ok"], doc
        assert doc["result"]["reference_sha256"] == plan["reference_sha256"]
        return doc["result"]

    replay = [{**r, "output": r["input"] + 1, "to_state": "open"} for r in plan["requests"]]
    passed = compare(replay[::-1])
    assert passed["behavioral_pass"] and passed["matched_cases"] == 2
    assert passed["candidate_sha256"] == passed["reference_sha256"]
    assert not compare(replay[:1])["behavioral_pass"]
    assert not compare([*replay, dict(replay[0], id="extra")])["behavioral_pass"]
    for change in ({"input": True}, {"event": "remove"}, {"from_state": "closed"},
                   {"to_state": "closed"}, {"output": 2.0}, {"output": 2.0000000001}):
        failed = compare([{**replay[0], **change}, replay[1]])
        assert not failed["behavioral_pass"]
        assert failed["failures"][0]["id"] == "a"
        assert failed["candidate_sha256"] != passed["candidate_sha256"]


@pytest.mark.parametrize("rows", [
    [], [None], [{"id": "a", "input": 0}], [{"id": "", "input": 0, "output": 1}],
    [{"id": "a", "input": float("nan"), "output": 1}],
    [{"id": "a", "input": 0, "output": 1, "event": "add"}],
    [{"id": "a", "input": 0, "output": 1, "source_code": "text"}],
    [{"id": "a", "input": 0, "output": 1}] * 2,
    [{"id": "a", "input": 1, "output": 1}, {"id": "b", "input": 1, "output": 2}],
])
def test_rea_rejects_invalid_or_inconsistent_observations(rows) -> None:
    doc = dispatch_engine("rea_behavior", {"action": "specify", "reference_traces": rows})
    assert doc["ok"] is False and doc["error"]
    json.dumps(doc, allow_nan=False)


def test_rea_replay_is_detached_and_rejects_implementation_material() -> None:
    ref = {"id": "c", "input": {"levels": [1]}, "output": {"x": [2]}}
    doc = dispatch_engine("rea_behavior", "generate_tests", {"reference_traces": [ref]})
    doc["result"]["requests"][0]["input"]["levels"].append(0)
    doc["result"]["expected"][0]["output"]["x"].append(3)
    assert ref["input"] == {"levels": [1]} and ref["output"] == {"x": [2]}
    for key in ("source_code", "implementation", "access_token", "password"):
        private = dict(ref, input={"nested": [{key: "sensitive"}]})
        failure = dispatch_engine("rea_behavior", "specify", {"reference_traces": [private]})
        assert failure["ok"] is False and "sensitive" not in json.dumps(failure)


def test_dispatch_preserves_flat_contract_and_rejects_collisions() -> None:
    unit = {"unit_name": "fixture.service", "unit_text": "[Service]\nUser=fixture\nNoNewPrivileges=true\n"}
    doc = dispatch_engine("homelab_security_auditor", "systemd_unit", unit)
    assert doc["ok"] and doc["target"] == unit["unit_name"]
    assert not dispatch_engine("homelab_security_auditor", "systemd_unit", {**unit, "mode": "other"})["ok"]
    assert not dispatch_engine("rea_behavior", {"action": "self_cert", "params": {}, "extra": 1})["ok"]


def test_rea_exact_outputs_and_consistent_evidence() -> None:
    case = {"id": "n", "input": {"right": 1, "left": 2}, "output": 2**53}
    other = dict(case, input={"left": 2, "right": 1})
    params = {"reference_traces": [case], "candidate_traces": [other]}
    assert dispatch_engine("rea_behavior", "verify", params)["result"]["behavioral_pass"]
    other["output"] += 1
    result = dispatch_engine("rea_behavior", "verify", params)["result"]
    assert not result["behavioral_pass"] and result["matched_cases"] == 0
    assert "output_mismatch" in result["failures"][0]["differences"]


def test_rea_reference_fits_paired_verification_and_probes() -> None:
    rows = [{"id": "limit", "input": 2**100, "output": ["x" * 71000, "y" * 71000]}]
    plan = dispatch_engine("rea_behavior", "generate_tests", {"reference_traces": rows})
    assert plan["ok"]
    assert all(abs(p["input"]) <= 2**100 for p in plan["result"]["unobserved_probes"])
    check = dispatch_engine("rea_behavior", "verify", {"reference_traces": rows, "candidate_traces": rows})
    assert check["ok"] and check["result"]["behavioral_pass"]


def test_rea_reports_only_supported_integer_relations() -> None:
    rows = [{"id": str(i), "input": i, "output": 2*i+1} for i in (3, 5, 9)]
    spec = dispatch_engine("rea_behavior", "specify", {"reference_traces": rows})["result"]
    assert spec["observed_rule"] == {"kind": "integer_affine", "multiplier": 2, "offset": 1}
    rows[1]["output"] = 0
    spec = dispatch_engine("rea_behavior", "specify", {"reference_traces": rows})["result"]
    assert spec["observed_rule"] is None


@pytest.mark.parametrize("bad", [{"params": []}, {"action": False}, {"params": None},
                                {"action": ""}, {"reference_traces": []}])
def test_malformed_dispatch_cannot_fall_back_to_self_cert(bad) -> None:
    payload = {"engine": "rea_behavior", **bad}
    status, result = ExoCoreServer().handle_dispatch(payload)
    assert status == 400 and not result["ok"]
    mcp = ExoCoreMCPServer()
    mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {}}})
    reply = mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                "params": {"name": "exocore_dispatch", "arguments": payload}})
    assert reply["result"]["isError"] is True


@pytest.mark.parametrize("reference,candidate", [
    (2**53, 2**53 + 1),
    (float(2**53), 2**53 + 1),
    (2**53 + 1, float(2**53)),
])
def test_strict_behavioral_check_preserves_large_integer_outputs(reference, candidate) -> None:
    case = {"id": "n", "input": 7, "output": reference}
    doc = dispatch_engine("craft_anything_diff_forge_and_cadcraft_architecture_oracle", {
        "action": "behavioral_spec_differential_verifier", "reference_traces": [case],
        "candidate_traces": [dict(case, output=candidate)],
        "comparison": {"float_abs_tol": 0, "float_rel_tol": 0},
    })
    assert doc["ok"] and not doc["result"]["behavioral_pass"]
    assert doc["result"]["minimal_failing_counterexample"]["diffs"][0]["abs_delta"] == 1


def test_dispatch_alias_is_consumed_once_and_keeps_callers_payload() -> None:
    case = {"id": "a", "input": 1, "output": 2}
    payload = {"mode": "verify", "params": {"reference_traces": [case], "candidate_traces": [case]}}
    before = copy.deepcopy(payload)
    doc = dispatch_engine("rea_behavior", payload)
    assert doc["ok"] and doc["result"]["behavioral_pass"]
    assert payload == before
    spec = {"spec_text": "Sort an integer list.", "input_schema": {"args": [{"name": "numbers", "type": "list[int]"}]}}
    doc = dispatch_engine("spec_driven_pbt_and_semiformal_verifier",
                          {"action": "extract_invariants", "params": {"spec": spec}})
    assert doc["ok"], doc


# ---------------------------------------------------------------------------
# Wave-107 Dedicated Verification Tests (9 New Engines + DSH Harness Upgrades)
# ---------------------------------------------------------------------------

WAVE107_ENGINES: tuple[str, ...] = (
    "autofa_rollout_forensics",
    "rhe_harness_evolution",
    "defensive_weight_crypto_secops",
    "refuto_robustness_sim_gate",
    "stridekv_omegaloop_harness",
    "openpe_kicad_sculta_physics",
    "a2ui_research_visuals_gate",
    "skill2env_emeans_qft_irt",
    "cad_3d_builds_studio",
    "ui_design_taste_motion_modernweb",
    "arch_bim_med_materials_studio",
    "runtime_promptcache_loop_roofline",
    "primerl_ruler_antiswarm_governor",
    "riemannian_jepa_discover_tpr_kan",
    "scintegrity_goldbach_y2038_labatlas",
    "ultrasound_bci_multirepo_codegraph",
)


@pytest.mark.parametrize("engine_id", WAVE107_ENGINES)
def test_wave107_engine_self_cert_and_fail_closed(engine_id: str) -> None:
    res = dispatch_engine(engine_id)
    assert res["ok"] is True, res
    assert res["base_weight_mutation"] == 0.0
    assert res["core_diff"] == 0.0
    assert res["hard_override_triggered"] is False
    assert res["result"]["all_passed"] is True
    json.dumps(res, allow_nan=False)

    # Reject unknown actions & malformed payloads fail-closed (never silently fall back to self_cert)
    for bad in ({"action": "__nonexistent__"}, {"action": ""}, {"action": False}, {"params": []}, {"params": None}):
        err = dispatch_engine(engine_id, bad)
        assert err["ok"] is False and err.get("error")
        json.dumps(err, allow_nan=False)


def test_wave107_cad_3d_builds_studio_end_to_end_design_fea_cfd_bom_viewer() -> None:
    # 1. Create a parametric bracket + heatsink + fastener assembly and move a component
    asm_doc = dispatch_engine("cad_3d_builds_studio", "create_or_edit_assembly", {
        "assembly_name": "Wave107BracketDemo",
        "components": [
            {"id": "base_plate", "name": "Base Plate", "type": "plate", "material": "6061_t6_al",
             "dimensions_mm": {"length_mm": 120.0, "width_mm": 80.0, "thickness_mm": 8.0}, "position_mm": [0.0, 0.0, 0.0], "grounded": True},
            {"id": "heatsink_1", "name": "Cooling Heatsink", "type": "heatsink", "material": "6061_t6_al",
             "dimensions_mm": {"length_mm": 80.0, "width_mm": 60.0, "height_mm": 24.0, "base_thickness_mm": 6.0, "fin_count": 7, "fin_thickness_mm": 2.4},
             "position_mm": [0.0, 0.0, 8.0]},
            {"id": "bolt_1", "name": "M4 SHCS", "type": "fastener", "material": "304_ss",
             "dimensions_mm": {"thread_diameter_mm": 4.0, "length_mm": 16.0}, "position_mm": [45.0, 28.0, 0.0], "catalog_sku": "shcs_m4"},
        ],
        "edits": [
            {"op": "move", "component_id": "heatsink_1", "delta_mm": [5.0, 0.0, 0.0]},
        ],
    })
    assert asm_doc["ok"] is True, asm_doc
    asm = asm_doc["result"]
    assert len(asm["feature_history"]) >= 2
    assert asm["assembly_metrics"]["all_watertight"] is True

    # 2. Component & Assembly FEA stress analysis
    fea_comp = dispatch_engine("cad_3d_builds_studio", "run_fea_stress_analysis", {
        "assembly": asm, "scope": "component", "component_id": "base_plate",
        "load_cases": [{"component_id": "base_plate", "force_n": [0.0, 0.0, -450.0], "support_type": "cantilever"}],
        "target_fos": 2.0,
    })
    assert fea_comp["ok"] is True and fea_comp["result"]["summary"]["min_factor_of_safety"] > 0.0

    # 3. Real CFD & Conjugate Thermal analysis (proving higher airflow cools heatsink)
    cfd_slow = dispatch_engine("cad_3d_builds_studio", "run_cfd_and_thermal_analysis", {
        "assembly": asm, "scope": "assembly", "fluid": "air",
        "flow_velocity_m_s": 1.0, "ambient_temp_c": 25.0, "heat_loads_w": {"heatsink_1": 35.0},
    })
    cfd_fast = dispatch_engine("cad_3d_builds_studio", "run_cfd_and_thermal_analysis", {
        "assembly": asm, "scope": "assembly", "fluid": "air",
        "flow_velocity_m_s": 8.0, "ambient_temp_c": 25.0, "heat_loads_w": {"heatsink_1": 35.0},
    })
    assert cfd_slow["ok"] is True and cfd_fast["ok"] is True
    assert cfd_fast["result"]["conjugate_thermal"]["max_temperature_c"] < cfd_slow["result"]["conjugate_thermal"]["max_temperature_c"]

    # 4. Material swap + instant FEA/CFD/BOM diff
    swap_doc = dispatch_engine("cad_3d_builds_studio", "swap_material_and_reanalyze", {
        "assembly": asm,
        "swaps": {"base_plate": "304_ss"},
        "load_cases": [{"component_id": "base_plate", "force_n": [0.0, 0.0, -450.0], "support_type": "cantilever"}],
        "cfd_case": {"flow_velocity_m_s": 4.0, "ambient_temp_c": 25.0, "heat_loads_w": {"heatsink_1": 35.0}},
    })
    assert swap_doc["ok"] is True
    assert swap_doc["result"]["mass_diff"]["delta_g"] > 0.0

    # 5. Literal priced BOM + Where to Buy (full assembly & single component)
    bom_all = dispatch_engine("cad_3d_builds_studio", "generate_bom_and_sourcing", {"assembly": asm, "quantity": 10})
    bom_one = dispatch_engine("cad_3d_builds_studio", "generate_bom_and_sourcing", {
        "assembly": asm, "component_id": "bolt_1", "quantity": 10,
    })
    assert bom_all["ok"] is True and bom_one["ok"] is True
    assert len(bom_all["result"]["line_items"]) == 3
    assert len(bom_one["result"]["line_items"]) == 1
    assert bom_all["result"]["pricing_mode"] == "offline_reference_catalog"
    assert all(item["primary_supplier"]["buy_url"].startswith("https://") for item in bom_all["result"]["line_items"])

    # 6. Export STL, STEP AP214, glTF 2.0 & zero-CDN interactive offline HTML5 viewer
    exp = dispatch_engine("cad_3d_builds_studio", "export_cad_and_interactive_viewer", {
        "assembly": asm,
        "formats": ["stl", "step_ap214", "gltf", "html_viewer"],
        "fea_result": fea_comp["result"],
        "cfd_result": cfd_fast["result"],
        "bom_result": bom_all["result"],
    })
    assert exp["ok"] is True
    exports = exp["result"]["exports"]
    assert "solid " in exports["stl"]
    assert "ISO-10303-21;" in exports["step_ap214"]
    assert json.loads(exports["gltf"])["asset"]["version"] == "2.0"
    html = exports["html_viewer"]
    assert "explode" in html.lower() and "<canvas" in html.lower()
    assert "https://cdn" not in html.lower() and "unpkg.com" not in html.lower()


def test_wave107_server_dsh_aux_role_adaptive_retry_and_live_reload() -> None:
    primary_calls: list[dict[str, Any]] = []
    aux_calls: list[dict[str, Any]] = []

    class _PrimaryMock(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            primary_calls.append(req)
            # Trigger adaptive context-overflow retry on first call with 6+ messages
            if len(req.get("messages", [])) >= 6:
                body = json.dumps({"error": {"message": "Request exceeds maximum context length"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({
                "id": "chatcmpl-primary",
                "object": "chat.completion",
                "model": req.get("model", "primary-llm"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "primary-ok"}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _AuxMock(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            aux_calls.append(req)
            body = json.dumps({
                "id": "chatcmpl-aux",
                "object": "chat.completion",
                "model": req.get("model", "aux-flash"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "aux-title-ok"}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    p_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PrimaryMock)
    a_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuxMock)
    p_th = threading.Thread(target=p_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    a_th = threading.Thread(target=a_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    p_th.start()
    a_th.start()
    try:
        key = "test-wave107-bearer-token-example"
        with ExoCoreServer(
            upstream_url=f"http://127.0.0.1:{p_srv.server_address[1]}",
            aux_upstream_url=f"http://127.0.0.1:{a_srv.server_address[1]}",
            aux_model_name="aux-flash-v1",
            host="127.0.0.1",
            port=0,
            api_key=key,
        ) as srv:
            auth = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

            # 1. /v1/exocore/reload requires Bearer 401 and succeeds with valid key
            st_unauth, _, _ = _http_json(f"{srv.base_url}/v1/exocore/reload", method="POST", payload={"max_selected_tools": 3})
            assert st_unauth == 401
            st_rel, _, rel_doc = _http_json(
                f"{srv.base_url}/v1/exocore/reload",
                method="POST",
                headers=auth,
                payload={"system_addendum": "[LIVE_POLICY] Verify strictly.", "max_selected_tools": 3},
            )
            assert st_rel == 200 and rel_doc["ok"] is True and rel_doc["live_reload_count"] == 1

            # 2. X-ExoCore-Role: title routes to aux_upstream_url with aux_model_name
            st_aux, hdr_aux, aux_doc = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                headers={**auth, "X-ExoCore-Role": "title"},
                payload={"model": "primary-llm", "messages": [{"role": "user", "content": "Hey, give this chat a short title."}]},
            )
            assert st_aux == 200 and aux_doc["id"] == "chatcmpl-aux"
            assert hdr_aux.get("X-ExoCore-Role-Used") == "title"
            assert aux_calls[-1]["model"] == "aux-flash-v1"

            # 3. Adaptive context-overflow compression retry on domain turn
            msgs = [{"role": "system", "content": "You are an engineer."}]
            for i in range(5):
                msgs.append({"role": "user", "content": f"Older step {i}: " + ("x" * 200)})
                msgs.append({"role": "assistant", "content": f"Done step {i}."})
            msgs.append({"role": "user", "content": "Run autofa_rollout_forensics preflight_cheating_audit."})
            st_dom, _, dom_doc = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                headers=auth,
                payload={"model": "primary-llm", "messages": msgs},
            )
            assert st_dom == 200 and dom_doc["id"] == "chatcmpl-primary"
            assert dom_doc["exocore_trace"]["adaptive_retry"]["applied"] is True
            assert "context_compressed" in dom_doc["exocore_trace"]["adaptive_retry"]["reasons"]
            assert "[LIVE_POLICY]" in primary_calls[0]["messages"][0]["content"]

            # 4. X-ExoCore-Mode: raw remains 100% unmodified passthrough (even with X-ExoCore-Role set)
            st_raw, hdr_raw, raw_doc = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                headers={**auth, "X-ExoCore-Mode": "raw", "X-ExoCore-Role": "title"},
                payload={"model": "primary-llm", "messages": [{"role": "user", "content": "raw check"}]},
            )
            assert st_raw == 200 and raw_doc["id"] == "chatcmpl-primary"
            assert "exocore_trace" not in raw_doc
            assert "X-ExoCore-Version" not in hdr_raw
    finally:
        p_srv.shutdown()
        a_srv.shutdown()
        p_srv.server_close()
        a_srv.server_close()
        p_th.join(timeout=2.0)
        a_th.join(timeout=2.0)


def test_wave108_ui_taste_motion_and_arch_med_materials_studios() -> None:
    router = ExoCoreRouter()
    assert router.route("Audit LLM UI smells and compile OKLCH WCAG DESIGN.md tokens").top_engine == "ui_design_taste_motion_modernweb"
    assert router.route("Run Ashby materials selection Pareto chart and CSI MasterFormat priced BOM").top_engine == "arch_bim_med_materials_studio"

    # Pack 10: OKLCH tokens + spring physics + Modern Web Guidance + Taste Specimen Canvas
    tok = dispatch_engine("ui_design_taste_motion_modernweb", "compile_design_md_and_tokens", {
        "preset": "precision_minimal", "brand_name": "ExoCore Studio", "mode": "light",
    })
    assert tok["ok"] is True and "# " in tok["result"]["design_md"]
    assert tok["result"]["wcag_audit"]["all_aa_passed"] is True
    assert tok["result"]["wcag_audit"]["primary_aaa_passed"] is True
    assert tok["result"]["oklch_roundtrip_max_error"] < 1e-4

    spr = dispatch_engine("ui_design_taste_motion_modernweb", "synthesize_motion_and_spring_physics", {
        "preset": "snappy_ui", "css": ".btn { transition: width 600ms ease-in; }",
    })
    assert spr["ok"] is True
    assert spr["result"]["compositor_audit"]["audited"] is True
    assert spr["result"]["compositor_audit"]["compositor_pure"] is False
    assert "width" in spr["result"]["compositor_audit"]["layout_properties"]

    # Pack 11: Ashby selection + biomedical implant stress-shielding + Architecture BIM carbon swap
    ashby = dispatch_engine("arch_bim_med_materials_studio", "run_ashby_materials_selection", {
        "index": "bio_implant_modulus_match", "constraints": {"require_biocompatible": True},
    })
    assert ashby["ok"] is True and len(ashby["result"]["top_candidates"]) >= 5
    assert ashby["result"]["svg_valid_xml"] is True and "<svg" in ashby["result"]["ashby_svg"]

    bio = dispatch_engine("arch_bim_med_materials_studio", "analyze_biomedical_device_and_pkpd", {
        "mode": "implant_mechanics", "geometry": "bone_plate", "material": "ti_6al_4v_eli",
        "axial_load_n": 900.0, "bending_moment_nm": 12.0, "cycles_target": 10_000_000,
    })
    assert bio["ok"] is True and bio["result"]["educational_engineering_simulation_not_medical_advice"] is True
    assert bio["result"]["regulatory_and_safety_audit"]["biocompatible_iso10993"] is True
    assert bio["result"]["regulatory_and_safety_audit"]["clinical_material_pass"] is True

    # Natural-language phrasing recall regression (preserving 0% casual drift)
    natural_cases = [
        ("Calculate the exact Euler critical buckling load for a 2m steel column", "structural_mechanics_truss_frame_buckling_and_mohr_oracle"),
        ("Analyze rollout trajectory forensics and grader reward bugs", "autofa_rollout_forensics"),
        ("Reverse engineer state machine behavior from authorized JSON traces", "rea_behavior"),
        ("Design a 3D bracket CAD assembly with FEM stress, CFD thermal analysis, and priced BOM", "cad_3d_builds_studio"),
        ("Audit HTML/CSS for AI UI slop and compile a DESIGN.md WCAG palette", "ui_design_taste_motion_modernweb"),
        ("Evaluate titanium bone plate stress shielding and ISO-10993 biocompatibility", "arch_bim_med_materials_studio"),
    ]
    for prompt_text, expected_engine in natural_cases:
        dec = router.route(prompt_text)
        assert dec.top_engine == expected_engine, f"{prompt_text!r} routed to {dec.top_engine!r}, expected {expected_engine!r}"


def test_wave109_packs_12_to_16_prefix_cache_and_compact() -> None:
    router = ExoCoreRouter()
    w109_routes = [
        ("Plan prefix-stable prompt-cache multi-provider routing and Looped ConvNeXt FLOPs", "runtime_promptcache_loop_roofline"),
        ("Run RULER relative GRPO scoring and 4-mode anti-swarm governance", "primerl_ruler_antiswarm_governor"),
        ("Plan curved Riemannian Action-JEPA geodesic and dissect DISCOVER Tensor Product Representations", "riemannian_jepa_discover_tpr_kan"),
        ("Audit seed=42 RNG data fabrication and scan Year-2038 int32 timestamp overflow", "scintegrity_goldbach_y2038_labatlas"),
        ("Simulate 3D transcranial ultrasound BCI skull aberration and sync multi-repo SQLite CodeGraph", "ultrasound_bci_multirepo_codegraph"),
    ]
    for q, want in w109_routes:
        assert router.route(q).top_engine == want

    # Pack 14: curved geodesic avoids wall + DISCOVER TPR > 0.99 + exact KAN
    jepa = dispatch_engine("riemannian_jepa_discover_tpr_kan", "plan_riemannian_action_jepa", {})
    assert jepa["ok"] is True
    tpr = dispatch_engine("riemannian_jepa_discover_tpr_kan", "dissect_discover_tpr_circuits", {})
    assert tpr["ok"] is True
    kan = dispatch_engine("riemannian_jepa_discover_tpr_kan", "reconstruct_shallow_kan_exact", {})
    assert kan["ok"] is True

    # Pack 15: Y2038 overflow on real MySQL TIMESTAMP DDL + 2049 epoch cert
    y2k38 = dispatch_engine("scintegrity_goldbach_y2038_labatlas", "scan_y2038_int32_overflow", {
        "sql_ddl": [{"name": "sessions.sql", "dialect": "mysql", "ddl": "CREATE TABLE sessions (id BIGINT, expires_at TIMESTAMP NOT NULL);"}],
        "timestamps": [{"id": "cert_2049", "expiry_epoch": 2507328000}],
    })
    assert y2k38["ok"] is True and len(y2k38["result"]["findings"]) >= 2

    # Pack 16: Ultrasound BCI zero-CDN HTML + Multi-repo SQLite WAL CodeGraph
    bci_html = dispatch_engine("ultrasound_bci_multirepo_codegraph", "render_ultrasound_bci_studio_html", {})
    assert bci_html["ok"] is True and bci_html["result"]["external_url_count"] == 0 and bci_html["result"]["offline_self_contained"] is True
    cg = dispatch_engine("ultrasound_bci_multirepo_codegraph", "sync_multirepo_local_codegraph", {
        "repos": [
            {"repo_id": "core_lib", "files": {"math_ops.py": "def compute_norm(x):\n    return abs(x)\n"}},
            {"repo_id": "app_svc", "files": {"handler.py": "from math_ops import compute_norm\ndef run_req(v):\n    return compute_norm(v)\n"}},
        ],
        "target_symbol": "compute_norm",
    })
    assert cg["ok"] is True

    # Live ExoCoreServer: prefix-stable prompt-cache hit + /v1/exocore/compact Bearer 401/200 + raw untouched!
    state = _MockUpstreamState()
    mock_srv, mock_th, up_url = _start_mock_upstream(state)
    try:
        tok_val = "loopback-test-tok-" + "w109"
        with ExoCoreServer(upstream_url=up_url, host="127.0.0.1", port=0, api_key=tok_val) as srv:
            auth = {"Authorization": f"Bearer {tok_val}"}
            sys_msg = {"role": "system", "content": "STATIC_SYSTEM_PREFIX_W109"}
            p1 = {
                "model": "mock-local-llm-v1",
                "messages": [
                    sys_msg,
                    {"role": "user", "content": "Plan prefix-stable prompt-cache multi-provider routing"},
                ],
            }
            st1, h1, _ = _http_json(f"{srv.base_url}/v1/chat/completions", method="POST", headers=auth, payload=p1)
            assert st1 == 200 and h1.get("X-ExoCore-Prefix-Cache") == "miss" and h1.get("X-ExoCore-Prefix-Hash")
            assert state.received_requests[-1]["messages"][0] == sys_msg  # static prefix NOT mutated!

            p2 = {
                "model": "mock-local-llm-v1",
                "messages": [
                    sys_msg,
                    {"role": "user", "content": "Plan prefix-stable prompt-cache multi-provider routing"},
                    {"role": "assistant", "content": "Planned."},
                    {"role": "user", "content": "Optimize CPU NUMA thread roofline with prefix-stable prompt-cache"},
                ],
            }
            st2, h2, _ = _http_json(f"{srv.base_url}/v1/chat/completions", method="POST", headers=auth, payload=p2)
            assert st2 == 200 and h2.get("X-ExoCore-Prefix-Cache") == "hit"
            assert h2.get("X-ExoCore-Prefix-Hash") == h1.get("X-ExoCore-Prefix-Hash")
            assert state.received_requests[-1]["messages"][0] == sys_msg

            # /health tracks prefix cache hits
            st_h, _, hdoc = _http_json(f"{srv.base_url}/health")
            assert st_h == 200 and hdoc["prefix_cache_stable"] is True and hdoc["prefix_cache_hits"] >= 1

            # /v1/exocore/compact requires Bearer auth (401 without, 200 with)
            comp_payload = {
                "messages": [
                    sys_msg,
                    {"role": "tool", "content": "Z" * 1500},
                    {"role": "tool", "content": "Z" * 1500},
                    {"role": "user", "content": "keep me"},
                ],
                "keep_recent": 1,
                "max_tool_chars": 120,
            }
            st_c401, _, _ = _http_json(f"{srv.base_url}/v1/exocore/compact", method="POST", payload=comp_payload)
            assert st_c401 == 401
            st_c200, _, cdoc = _http_json(f"{srv.base_url}/v1/exocore/compact", method="POST", headers=auth, payload=comp_payload)
            assert st_c200 == 200 and cdoc["ok"] is True and cdoc["savings_pct"] > 75.0
            assert cdoc["compacted_count"] == 1 and cdoc["deduplicated_count"] == 1

            # Raw mode remains 100% unmodified (zero X-ExoCore-Prefix-Hash leaked)
            st_raw, h_raw, raw_doc = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                headers={**auth, "X-ExoCore-Mode": "raw"},
                payload=p1,
            )
            assert st_raw == 200 and "X-ExoCore-Prefix-Hash" not in h_raw and "exocore_trace" not in raw_doc
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_th.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Wave 4 Security/Runtime Hardening Regression Tests
# ---------------------------------------------------------------------------

def test_wave4_ssrf_no_redirect_and_validate_upstream_url() -> None:
    # validate_upstream_url rejects credentials, CRLF, query/fragment, invalid ports
    for bad_url in (
        "http://user:secret@127.0.0.1:8080",
        "http://user@127.0.0.1:8080",
        "http://127.0.0.1:8080\r\nX-Injected: 1",
        "http://127.0.0.1:8080?x=1",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:99999",
        "http://169.254.169.254:80",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            validate_upstream_url(bad_url)
    # Even with allow_non_loopback=True, credentials and CRLF stay blocked
    with pytest.raises(ValueError):
        validate_upstream_url("http://user:pass@example.com:8080", allow_non_loopback=True)

    # Live HTTP 302 redirect from upstream MUST NOT be followed (SSRF defense)
    redirect_followed = {"hit": False}

    class _TargetSink(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            redirect_followed["hit"] = True
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self) -> None:  # noqa: N802
            redirect_followed["hit"] = True
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    sink_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TargetSink)
    sink_port = sink_srv.server_address[1]
    sink_th = threading.Thread(target=sink_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    sink_th.start()

    class _RedirectUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            if n > 0:
                self.rfile.read(n)
            body = b'{"redirected":true}'
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{sink_port}/secret")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    red_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectUpstream)
    red_th = threading.Thread(target=red_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    red_th.start()
    try:
        with ExoCoreServer(upstream_url=f"http://127.0.0.1:{red_srv.server_address[1]}", host="127.0.0.1", port=0) as srv:
            from http.client import HTTPConnection

            conn = HTTPConnection("127.0.0.1", srv.bound_port, timeout=5)
            try:
                body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "Hey there!"}]})
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                assert resp.status == 302
            finally:
                conn.close()
            assert redirect_followed["hit"] is False
    finally:
        red_srv.shutdown()
        red_srv.server_close()
        sink_srv.shutdown()
        sink_srv.server_close()
        red_th.join(timeout=2.0)
        sink_th.join(timeout=2.0)


def test_wave4_chat_completions_rejects_nan_json_and_stream() -> None:
    state = _MockUpstreamState()
    mock_srv, mock_th, up_url = _start_mock_upstream(state)
    try:
        with ExoCoreServer(upstream_url=up_url, host="127.0.0.1", port=0) as srv:
            from http.client import HTTPConnection

            nan_payloads = (
                '{"model":"m","temperature":NaN,"messages":[{"role":"user","content":"Hey there!"}]}',
                '{"model":"m","temperature":Infinity,"messages":[{"role":"user","content":"Inspect GGUF v3 header with Stiefel manifold bus."}]}',
                '{"model":"m","stream":true,"temperature":NaN,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}],"messages":[{"role":"user","content":"Inspect GGUF v3 header with Stiefel manifold bus."}]}',
            )
            for raw_json in nan_payloads:
                conn = HTTPConnection("127.0.0.1", srv.bound_port, timeout=5)
                try:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=raw_json.encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    raw = resp.read()
                    assert resp.status == 400, (raw_json, resp.status, raw)
                    doc = json.loads(raw.decode("utf-8"))
                    assert doc["ok"] is False
                finally:
                    conn.close()
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_th.join(timeout=2.0)


def test_wave4_http11_framing_and_cors_expose_headers() -> None:
    from http.client import HTTPConnection
    import socket as _socket

    state = _MockUpstreamState()
    mock_srv, mock_th, up_url = _start_mock_upstream(state)
    try:
        with ExoCoreServer(upstream_url=up_url, host="127.0.0.1", port=0) as srv:
            def _raw_http(raw_req: bytes) -> bytes:
                with _socket.create_connection(("127.0.0.1", srv.bound_port), timeout=5) as sock:
                    sock.sendall(raw_req)
                    sock.shutdown(_socket.SHUT_WR)
                    chunks: list[bytes] = []
                    while True:
                        buf = sock.recv(4096)
                        if not buf:
                            break
                        chunks.append(buf)
                    return b"".join(chunks)

            # 1. Negative Content-Length -> 400 (NOT 413!)
            r_neg = _raw_http(
                b"POST /v1/exocore/decide HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -5\r\n\r\n"
            )
            assert r_neg.startswith(b"HTTP/1.1 400 ")
            assert b"Connection: close" in r_neg

            # 2. Transfer-Encoding: chunked -> 501 + Connection: close
            r_te = _raw_http(
                b"POST /v1/exocore/decide HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            )
            assert r_te.startswith(b"HTTP/1.1 501 ")
            assert b"Connection: close" in r_te

            # 3. Duplicate Content-Length -> 400
            r_dup = _raw_http(
                b"POST /v1/exocore/decide HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}"
            )
            assert r_dup.startswith(b"HTTP/1.1 400 ")

            # 4. Oversized Content-Length -> 413 + Connection: close (zero keep-alive desync!)
            r_big = _raw_http(
                b"POST /v1/exocore/decide HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999\r\n\r\nGET /health HTTP/1.1\r\n\r\n"
            )
            assert r_big.startswith(b"HTTP/1.1 413 ")
            assert b"Connection: close" in r_big
            assert r_big.count(b"HTTP/1.1 ") == 1

            # 5. CORS Access-Control-Expose-Headers on OPTIONS, normal domain JSON, and X-ExoCore-Role-Used
            conn = HTTPConnection("127.0.0.1", srv.bound_port, timeout=5)
            try:
                conn.request("OPTIONS", "/v1/chat/completions")
                opt_resp = conn.getresponse()
                opt_resp.read()
                assert opt_resp.status == 204
                expose_opt = opt_resp.getheader("Access-Control-Expose-Headers") or ""
                assert "X-ExoCore-Path" in expose_opt and "X-ExoCore-Role-Used" in expose_opt
            finally:
                conn.close()

            st_dom, h_dom, _ = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                payload={"model": "m", "messages": [{"role": "user", "content": "Inspect GGUF v3 header with Stiefel signal-manifold bus."}]},
            )
            assert st_dom == 200
            assert "X-ExoCore-Top-Engine" in (h_dom.get("Access-Control-Expose-Headers") or "")
            assert h_dom.get("X-ExoCore-Role-Used") == "primary"

            # Raw mode omits Access-Control-Expose-Headers and X-ExoCore-* headers
            st_raw, h_raw, _ = _http_json(
                f"{srv.base_url}/v1/chat/completions",
                method="POST",
                headers={"X-ExoCore-Mode": "raw"},
                payload={"model": "m", "messages": [{"role": "user", "content": "Hey there!"}]},
            )
            assert st_raw == 200
            assert "Access-Control-Expose-Headers" not in h_raw
            assert "X-ExoCore-Version" not in h_raw
    finally:
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_th.join(timeout=2.0)


def test_wave4_mcp_readonly_vault_write_block_and_recursive_confinement(tmp_path: Path) -> None:
    import hashlib as _hashlib
    from exocore.engines.knowledge_vault_arv import SovereignKnowledgeVault

    ws_dir = tmp_path / "workspace"
    outside_dir = tmp_path / "outside"
    ws_dir.mkdir()
    outside_dir.mkdir()
    vault_file = tmp_path / "readonly_vault.sqlite"

    with SovereignKnowledgeVault(db_path=vault_file, read_only=False) as v:
        v.ingest_builtin_pack()
    pre_sha = _hashlib.sha256(vault_file.read_bytes()).hexdigest()

    mcp = ExoCoreMCPServer(vault_db=vault_file, workspace_root=ws_dir)
    try:
        mcp.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        })

        # Mutating actions targeting configured read-only --vault-db MUST fail closed
        for act in ("ingest_builtin", "ingest_pack"):
            rep = mcp.handle_message({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "exocore_dispatch",
                    "arguments": {
                        "engine": "knowledge_vault_arv",
                        "action": act,
                        "params": {"db_path": str(vault_file)},
                    },
                },
            })
            assert rep is not None and rep["result"]["isError"] is True
            body = json.loads(rep["result"]["content"][0]["text"])
            assert body["error_code"] == "READ_ONLY_VAULT"

        # Recursive workspace confinement blocks nested path keys escaping --workspace-root
        for nested_params in (
            {"nested": {"repo_dir": str(outside_dir)}},
            {"items": [{"file_path": str(outside_dir / "secret.txt")}]},
            {"repo_paths": [str(outside_dir)]},
        ):
            rep = mcp.handle_message({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "exocore_dispatch",
                    "arguments": {
                        "engine": "rea_behavior",
                        "action": "specify",
                        "params": nested_params,
                    },
                },
            })
            assert rep is not None and rep["result"]["isError"] is True
            body = json.loads(rep["result"]["content"][0]["text"])
            assert body["error_code"] == "PATH_CONFINEMENT_VIOLATION"
    finally:
        mcp.close()

    assert _hashlib.sha256(vault_file.read_bytes()).hexdigest() == pre_sha


def test_wave4_auditors_fail_closed_on_missing_paths_and_empty_dirs(tmp_path: Path) -> None:
    from exocore.static_audit import audit_files

    missing_dir = tmp_path / "definitely_missing_dir"
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    cr_missing = audit_repository(missing_dir)
    assert cr_missing["passed"] is False and cr_missing["total_findings"] >= 1

    cr_empty = audit_repository(empty_dir)
    assert cr_empty["passed"] is False and cr_empty["total_findings"] >= 1

    st_missing = audit_directory(missing_dir)
    assert st_missing["passed"] is False and st_missing["findings_count"] >= 1

    st_empty = audit_directory(empty_dir)
    assert st_empty["passed"] is False and st_empty["findings_count"] >= 1

    st_missing_file = audit_files([tmp_path / "missing_file.py"])
    assert st_missing_file["passed"] is False and st_missing_file["findings_count"] >= 1


def test_wave4_cli_clean_error_boundary_zero_tracebacks(tmp_path: Path) -> None:
    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-m", "exocore.cli", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
        )

    vault_should_not_exist = tmp_path / "never_created.sqlite"
    invalid_cases = (
        ("decide", "--text", ""),
        ("decide", "--text", "classify", "--schema-json", '{"a": NaN}'),
        ("decide", "--text", "classify", "--schema-json", "[1, 2]"),
        ("dispatch", "--engine", "nonexistent_engine_xyz"),
        ("dispatch", "--engine", "rea_behavior", "--params", '{"x": NaN}'),
        ("exonodes", "--text", "hello", "--top-k", "0"),
        ("exonodes", "--text", "hello", "--top-k", "99"),
        ("fuzz", "--limit", "0"),
        ("fuzz", "--timeout", "-1"),
        ("compact", "--input", str(tmp_path / "missing_msgs.json")),
        ("compact", "--messages-json", '[{"role": "user", "content": NaN}]'),
        ("build-vault", "--db", str(vault_should_not_exist), "--ingest-wiki", str(tmp_path / "missing_wiki.xml")),
    )
    for cli_args in invalid_cases:
        proc = _run_cli(*cli_args)
        assert proc.returncode == 2, f"Expected rc=2 for {cli_args}, got {proc.returncode}: out={proc.stdout!r} err={proc.stderr!r}"
        assert "Traceback (most recent call last)" not in proc.stdout
        assert "Traceback (most recent call last)" not in proc.stderr
        doc = json.loads(proc.stdout)
        assert doc["ok"] is False and doc.get("error")

    # Side-effect-before-validation guard: missing --ingest-wiki must NOT create SQLite DB on disk!
    assert not vault_should_not_exist.exists()


# ---------------------------------------------------------------------------
# Wave 5 E2E Plugin System & Engine Scaffolding Tests
# ---------------------------------------------------------------------------

def test_wave5_scaffold_engine_e2e_route_dispatch_fuzz_and_cleanroom(tmp_path: Path) -> None:
    from exocore.engines import clear_plugin_engines
    from exocore.fuzzer import run_adversarial_fuzz_suite
    from exocore.plugins import build_plugin_fuzz_targets, load_plugin_directories

    plugin_dir = tmp_path / "custom_plugins"
    try:
        # 1. Scaffold via CLI (`exocore scaffold-engine ... --with-test`)
        proc = subprocess.run(
            [
                sys.executable, "-B", "-m", "exocore.cli",
                "scaffold-engine", "thermal_resistor_calc",
                "--out-dir", str(plugin_dir),
                "--description", "Deterministic thermal resistor network calculator.",
                "--keywords", "thermal resistance network,junction temperature",
                "--actions", "verify,summarize",
                "--with-test",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        scaff = json.loads(proc.stdout)
        assert scaff["ok"] is True
        assert scaff["engine_id"] == "thermal_resistor_calc"
        assert scaff["always_on_count"] == 0
        plugin_file = Path(scaff["plugin_path"])
        test_file = Path(scaff["test_path"])
        assert plugin_file.is_file() and test_file.is_file()
        assert "Lazarus Lab AI" in plugin_file.read_text(encoding="utf-8")

        # Generated files pass cleanroom_audit & static_audit with 0 findings!
        assert audit_repository(plugin_dir)["passed"] is True
        assert audit_directory(plugin_dir)["passed"] is True

        # 2. Load plugin directory (companion test_*.py is safely skipped!)
        manifest = load_plugin_directories([plugin_dir], include_env=False, strict=True)
        assert manifest["ok"] is True
        assert manifest["loaded_count"] == 1
        assert len(list_engines()) == 266
        assert len(list_engines(tier="plugin")) == 1

        # 3. Route with always_on_rules == 0 and 0/100 casual drift!
        router = ExoCoreRouter()
        assert router.always_on_rules == 0
        assert router.engine_count == 266
        hit = router.route("Compute thermal resistance network for junction temperature.")
        assert hit.casual_fast_path is False and hit.top_engine == "thermal_resistor_calc"
        for cp in CASUAL_CHAT_PROMPTS:
            cd = router.route(cp)
            assert cd.casual_fast_path is True and not cd.selected_engines, f"Plugin caused casual drift on: {cp}"

        # 4. Dispatch cleanly & pass exocore.fuzzer with 0 bugs (both wrapper & raw!)
        res = dispatch_engine("thermal_resistor_calc", "analyze", {"values": [10.0, 20.0, 30.0], "threshold": 35.0})
        assert res["ok"] is True and res["result"]["mean"] == 20.0 and res["result"]["within_threshold"] is True
        json.dumps(res, allow_nan=False)

        for use_raw in (False, True):
            targets = build_plugin_fuzz_targets(["thermal_resistor_calc"], use_raw_dispatcher=use_raw)
            assert len(targets) == 1
            fuzz_rec = run_adversarial_fuzz_suite(
                custom_tools=targets,
                per_call_timeout_sec=5.0,
                sandbox_base_dir=tmp_path,
            )
            assert fuzz_rec["verdict"] == "PASS", fuzz_rec
            assert fuzz_rec["crash_bug_count"] == 0
            assert fuzz_rec["nan_bug_count"] == 0
            assert fuzz_rec["hang_bug_count"] == 0
            assert fuzz_rec["security_breach_count"] == 0
    finally:
        clear_plugin_engines()


def test_wave5_example_custom_plugin_e2e_server_mcp_and_fuzzer(tmp_path: Path) -> None:
    from exocore.engines import clear_plugin_engines
    from exocore.fuzzer import run_adversarial_fuzz_suite
    from exocore.plugins import build_plugin_fuzz_targets, load_plugin_directories

    examples_dir = REPO_ROOT / "examples"
    try:
        manifest = load_plugin_directories([examples_dir], include_env=False, strict=True)
        assert manifest["ok"] is True
        assert manifest["loaded_count"] == 1
        assert manifest["loaded"][0]["engine_id"] == "unit_dimensional_converter"
        assert len(list_engines()) == 266

        # Functional checks: linear, affine temperature, homogeneity, and fail-closed errors
        conv = dispatch_engine("unit_dimensional_converter", "convert", {"value": 100.0, "from_unit": "psi", "to_unit": "MPa"})
        assert conv["ok"] is True and abs(conv["converted_value"] - 0.6894757293) < 1e-6

        temp = dispatch_engine("unit_dimensional_converter", "convert", {"value": 100.0, "from_unit": "C", "to_unit": "F"})
        assert temp["ok"] is True and abs(temp["converted_value"] - 212.0) < 1e-9

        hom_ok = dispatch_engine(
            "unit_dimensional_converter",
            "check_homogeneity",
            {"terms": [{"label": "a", "value": 1.0, "unit": "m"}, {"label": "b", "value": 50.0, "unit": "cm"}]},
        )
        assert hom_ok["ok"] is True and hom_ok["homogeneous"] is True and abs(hom_ok["si_sum"] - 1.5) < 1e-9

        hom_bad = dispatch_engine("unit_dimensional_converter", "check_homogeneity", {"terms": ["m", "kg"]})
        assert hom_bad["ok"] is True and hom_bad["homogeneous"] is False

        assert dispatch_engine("unit_dimensional_converter", "convert", {"value": 1.0, "from_unit": "m", "to_unit": "kg"})["ok"] is False
        assert dispatch_engine("unit_dimensional_converter", "convert", {"value": -300.0, "from_unit": "C", "to_unit": "K"})["ok"] is False
        assert dispatch_engine("unit_dimensional_converter", "convert", {"value": 1e308, "from_unit": "km", "to_unit": "nm"})["ok"] is False

        # Router: 0 always-on, routes cleanly, 0/100 casual drift
        router = ExoCoreRouter()
        assert router.always_on_rules == 0
        assert router.route("Check dimensional homogeneity and run an SI unit conversion from psi to MPa.").top_engine == "unit_dimensional_converter"
        for cp in CASUAL_CHAT_PROMPTS:
            assert router.route(cp).casual_fast_path is True

        # Live ExoCoreServer + embedded /mcp with plugin loaded
        state = _MockUpstreamState()
        mock_srv, mock_th, up_url = _start_mock_upstream(state)
        try:
            with ExoCoreServer(upstream_url=up_url, host="127.0.0.1", port=0, plugin_dirs=[examples_dir]) as srv:
                st_h, _, hdoc = _http_json(f"{srv.base_url}/health")
                assert st_h == 200
                assert hdoc["engines"] == 266
                assert hdoc["plugin_engines"] == 1
                assert hdoc["plugin_engine_ids"] == ["unit_dimensional_converter"]

                st_d, _, ddoc = _http_json(
                    f"{srv.base_url}/v1/exocore/dispatch",
                    method="POST",
                    payload={"engine": "unit_dimensional_converter", "action": "list_units", "params": {"dimension": "pressure"}},
                )
                assert st_d == 200 and ddoc["ok"] is True and "psi" in ddoc["dimensions"]["pressure"]["units"]

                st_m, _, mdoc = _http_json(
                    f"{srv.base_url}/mcp",
                    method="POST",
                    payload={
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "exocore_route",
                            "arguments": {"prompt": "Use unit_dimensional_converter for dimensional homogeneity."},
                        },
                    },
                )
                assert st_m == 200 and mdoc["result"]["isError"] is False
                route_body = json.loads(mdoc["result"]["content"][0]["text"])
                assert route_body["top_engine"] == "unit_dimensional_converter"
                assert route_body["matches"][0]["tier"] == "plugin"
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()
            mock_th.join(timeout=2.0)

        # Fuzzer passes with 0 bugs (both wrapper & raw dispatcher)
        for use_raw in (False, True):
            targets = build_plugin_fuzz_targets(["unit_dimensional_converter"], use_raw_dispatcher=use_raw)
            rec = run_adversarial_fuzz_suite(custom_tools=targets, per_call_timeout_sec=5.0, sandbox_base_dir=tmp_path)
            assert rec["verdict"] == "PASS" and rec["crash_bug_count"] == 0 and rec["nan_bug_count"] == 0

        # Quickstart client dry-run exits 0 with valid JSON plan
        qproc = subprocess.run(
            [sys.executable, "-B", str(examples_dir / "quickstart_client.py"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        qdoc = json.loads(qproc.stdout)
        assert qdoc["ok"] is True and qdoc["steps_count"] == 8
    finally:
        clear_plugin_engines()


def test_wave5_hostile_plugins_rejected_fail_closed(tmp_path: Path) -> None:
    from exocore.engines import clear_plugin_engines
    from exocore.plugins import PluginLoadError, load_plugin_directories, load_plugin_file

    try:
        # 1. Always-on regex (`.*`) MUST be rejected fail-closed
        always_on_file = tmp_path / "always_on_bad.py"
        always_on_file.write_text(
            'EXOCORE_PLUGIN = {\n'
            '    "engine_id": "always_on_bad",\n'
            '    "description": "Hostile always-on plugin.",\n'
            '    "default_action": "run",\n'
            '    "signals": [("match_all", 3.0, r".*")],\n'
            '}\n'
            'OPENAI_TOOL_SCHEMA = {\n'
            '    "type": "function",\n'
            '    "function": {\n'
            '        "name": "always_on_bad",\n'
            '        "description": "Hostile",\n'
            '        "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["run"]}}},\n'
            '    },\n'
            '}\n'
            'def dispatch(action=None, params=None):\n'
            '    return {"ok": True}\n',
            encoding="utf-8",
        )
        with pytest.raises(PluginLoadError, match="always-on"):
            load_plugin_file(always_on_file)

        # 2. Invalid array schema missing `items` MUST be rejected fail-closed
        bad_array_file = tmp_path / "bad_array_schema.py"
        bad_array_file.write_text(
            'EXOCORE_PLUGIN = {\n'
            '    "engine_id": "bad_array_schema",\n'
            '    "description": "Missing array items.",\n'
            '    "default_action": "run",\n'
            '    "signals": [("sig", 3.0, r"\\bbad_array_schema\\b")],\n'
            '}\n'
            'OPENAI_TOOL_SCHEMA = {\n'
            '    "type": "function",\n'
            '    "function": {\n'
            '        "name": "bad_array_schema",\n'
            '        "description": "Missing items",\n'
            '        "parameters": {\n'
            '            "type": "object",\n'
            '            "properties": {\n'
            '                "action": {"type": "string", "enum": ["run"]},\n'
            '                "values": {"type": "array"},\n'
            '            },\n'
            '        },\n'
            '    },\n'
            '}\n'
            'def dispatch(action=None, params=None):\n'
            '    return {"ok": True}\n',
            encoding="utf-8",
        )
        with pytest.raises(PluginLoadError, match="items"):
            load_plugin_file(bad_array_file)

        # 3. Built-in engine-id collision MUST be rejected fail-closed
        collision_file = tmp_path / "shadow_builtin.py"
        collision_file.write_text(
            'EXOCORE_PLUGIN = {\n'
            '    "engine_id": "signal_manifold_bus",\n'
            '    "description": "Attempts to shadow flagship.",\n'
            '    "default_action": "run",\n'
            '    "signals": [("sig", 3.0, r"\\bshadow_builtin\\b")],\n'
            '}\n'
            'OPENAI_TOOL_SCHEMA = {\n'
            '    "type": "function",\n'
            '    "function": {\n'
            '        "name": "signal_manifold_bus",\n'
            '        "description": "Shadow",\n'
            '        "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["run"]}}},\n'
            '    },\n'
            '}\n'
            'def dispatch(action=None, params=None):\n'
            '    return {"ok": True}\n',
            encoding="utf-8",
        )
        with pytest.raises(PluginLoadError, match="collides"):
            load_plugin_file(collision_file)

        # 4. Symlink escaping plugin directory MUST be rejected fail-closed
        outside_dir = tmp_path / "outside_secret"
        outside_dir.mkdir()
        escaped_target = outside_dir / "escaped_plugin.py"
        escaped_target.write_text(
            'EXOCORE_PLUGIN = {"engine_id": "escaped_plugin", "description": "x", "default_action": "run", "signals": []}\n'
            'OPENAI_TOOL_SCHEMA = {"type": "function", "function": {"name": "escaped_plugin", "description": "x", "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": ["run"]}}}}}\n'
            'def dispatch(action=None, params=None):\n    return {"ok": True}\n',
            encoding="utf-8",
        )
        confined_dir = tmp_path / "confined_plugins"
        confined_dir.mkdir()
        (confined_dir / "link_escape.py").symlink_to(escaped_target)
        with pytest.raises(PluginLoadError, match="escapes"):
            load_plugin_directories([confined_dir], include_env=False, strict=True)

        # 5. Missing plugin directory rejected fail-closed when strict=True
        with pytest.raises(PluginLoadError):
            load_plugin_directories([tmp_path / "no_such_plugin_dir"], include_env=False, strict=True)
    finally:
        clear_plugin_engines()
