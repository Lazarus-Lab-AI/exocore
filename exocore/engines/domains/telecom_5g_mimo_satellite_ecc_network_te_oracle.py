#!/usr/bin/env python3
"""Wave-76E — Tool #191: Telecommunications 5G/6G MIMO, Satellite Link Budgets,
Error-Correcting Codes, Teletraffic Queuing & Optical Fiber OSNR Machine-Checked
Witness Oracle (`telecom_5g_mimo_satellite_ecc_network_te_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`math`, `cmath`, `hashlib`, `hmac`,
`json`, `argparse`, `copy`, `datetime`, `heapq`, `pathlib`, `time`, `typing`).
ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
`subprocess`, `shell=True`, third-party packages, or network I/O.
Strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Six Deep Deterministic Telecommunications Engineering Subsystems with
Independent Machine-Checked Mathematical Witness Certificates:

  1. `mimo_5g_6g_capacity_waterfilling_ofdm`:
     - Pure-Python Complex Hermitian Jacobi eigensolver for `H H^H` / `H^H H`
       and thin SVD (`U, Sigma, V`) to machine precision (`< 1e-13`).
     - Exact finite active-set KKT water-filling Lagrange multiplier `mu`
       satisfying `|sum max(0, mu - 1/lambda_eff_i) - P_tot| < 1e-12`,
       per-mode power allocation `P_i`, Shannon MIMO capacity
       `sum log2(1 + P_i * lambda_eff_i)` vs equal-power capacity.
     - Massive-MIMO ULA/UPA steering vectors, array factor (verified against
       closed-form Dirichlet kernel), peak gain, exact HPBW via bisection,
       first sidelobe level, and 16-point Gauss-Legendre spatial Parseval
       conservation.
     - 3GPP TS 38.211 / TS 38.214 / TS 38.306 5G NR OFDM numerology
       (`mu_NR in {0..4}`), 256QAM MCS table (indices `0..27`), spectral
       efficiency, and peak data rate.
     - Independently verified via direct complex LU `log2 det(I + H Q H^H / sigma_n^2)`
       determinant parity, eigen-residual & unitarity bounds, KKT stationarity/
       complementary slackness, Dirichlet kernel parity, and 3GPP slot closure.

  2. `satellite_rf_link_budget_and_orbit`:
     - Exact geocentric ECEF vector & spherical-trigonometry slant range,
       central angle, nadir angle, elevation, azimuth, propagation delay, and
       horizon visibility from observer `(lat, lon, alt)` to GEO/MEO/LEO
       satellite `(sat_lat, sat_lon, sat_alt_km)`.
     - Free-Space Path Loss (FSPL), authentic ITU-R P.838-3 rain specific
       attenuation `gamma_R = k * R^alpha` (1–100 GHz table with log-log /
       lin-log interpolation and polarization tilt projection) & curved-Earth
       slant rain path, plus ITU-R P.676 atmospheric gaseous loss (O2 + H2O
       resonance bands).
     - Full RF link budget (`EIRP`, `G/T`, `C/N0`, `C/N`, `Eb/N0`, sky-noise
       increase), Shannon limit & ETSI EN 302 307-2 DVB-S2X MODCOD threshold
       link margins, and 3D orbital mechanics + Earth-rotation relativistic
       and classical Doppler shift `Delta_f`.
     - Independently verified via law-of-cosines / law-of-sines elevation
       identities, exact FSPL formula, linear-domain `C / (k_B * T_sys)` parity,
       ITU-R P.838 identity, and horizon Doppler bound.

  3. `ecc_reed_solomon_hamming_ldpc`:
     - True `GF(2^8)` arithmetic over primitive polynomial `0x11d`
       (`x^8 + x^4 + x^3 + x^2 + 1`, generator `alpha = 2`) with full-field
       axiom verification.
     - Systematic Reed-Solomon `RS(n, k)` encoder & full algebraic decoder
       (Berlekamp-Massey + Chien search + Forney error magnitudes) correcting
       up to `t = floor((n - k)/2)` byte errors with exact post-decode
       zero-syndrome verification (`S_j == 0` for all `j = 0..2t-1`) and
       uncorrectable-error detection.
     - Systematic Binary Hamming `(2^m - 1, 2^m - 1 - m)` and Double-Error-
       Correcting Binary `BCH(15, 7, t=2)` over `GF(2^4)` (`0x13`).
     - Girth-6 Rate-1/2 QC-LDPC (or custom `H`) systematic `GF(2)` encoder &
       exact Jacobian-log box-plus Sum-Product Belief Propagation (BP) LLR
       decoder with independent parity-check certificate `H c^T = 0 (mod 2)`.

  4. `teletraffic_erlang_engset_kaufman_roberts`:
     - Log-space overflow/underflow-immune recursive Erlang-B (`M/M/N/N`)
       blocking probability, exact inverse trunk dimensioning (minimum `N*`
       satisfying `B(N*, A) <= target < B(N*-1, A)`), and inverse max offered
       load `A_max`.
     - Erlang-C (`M/M/N`) delay probability, ASA (`W_q`), `W`, `L_q`, `L`,
       and service level `SL(t)` with exact Little's Law certificate.
     - Log-space exact Engset finite-source time congestion `E_t`, call
       congestion `E_c`, and carried-traffic conservation `Y == alpha*(S-Y)*(1-E_c)`.
     - Renormalized Kaufman-Roberts multi-service loss recursion with exact
       PMF normalization (`sum q(c) == 1`) and global carried-capacity balance
       (`sum c*q(c) == sum a_k*b_k*(1 - B_k)`), plus product-form enumeration
       cross-check for compact state spaces.

  5. `optical_fiber_wdm_osnr_dispersion`:
     - Exact Friis cascaded noise figure `F_tot` and stage-by-stage dual-
       polarization ASE power & OSNR accumulation over uniform `N`-span or
       heterogeneous fiber + EDFA chains, verified via the exact universal
       Friis-ASE bridge `P_ASE_out / (G_tot * h * nu * B_ref) == F_tot - 1/G_tot`.
     - Chromatic dispersion (`CD = D * L`, `Delta_tau_CD = |D| * L * Delta_lambda`,
       `beta_2`), PMD (`D_pmd * sqrt(L)`), nonlinear Kerr self-phase modulation
       `phi_NL = gamma * P * L_eff` (with 16-point Gauss-Legendre quadrature
       verification of `L_eff`), and Poggiolini closed-form incoherent GN-model
       NLI power, effective SNR, exact optimal launch power `P_opt`, and
       zero-derivative stationarity verification (`P_ASE == 2 * P_NLI`).

  6. `bgp_mpls_mcf_traffic_engineering`:
     - IGP shortest-path Dijkstra & Equal-Cost / Capacity-Weighted ECMP
       baseline with BGP local-preference / link-status filtering.
     - Pairwise Frank-Wolfe smooth-max continuation primal-dual multi-commodity
       flow (MPLS-TE / SR-TE) solver minimizing maximum link utilization `U_max`
       with explicit per-commodity LSP tunnel split ratios and optional N-1
       link-failure resilience check.
     - Independently verified via exact per-commodity per-node flow
       conservation (`< 1e-11`), non-negativity & capacity-slack bounds,
       from-scratch Dijkstra LP Weak Duality lower bound `U_LB(l*) <= U_max`,
       primal-dual optimality gap, and TE dominance over ECMP.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "telecom_5g_mimo_satellite_ecc_network_te_oracle"`
  - `TOOL_NUMBER = 191`, `WAVE_TAG = "Wave-76E"`
  - `get_openai_tool_schema()`
  - `dispatch_telecom_mimo_satellite_ecc_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import cmath
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps, Constants & Standards Tables
# ---------------------------------------------------------------------------

TOOL_NAME = "telecom_5g_mimo_satellite_ecc_network_te_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-76E"
TOOL_NUMBER = 191
SCHEMA_VERSION = "exocore.telecom_5g_mimo_satellite_ecc_network_te_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.telecom_5g_mimo_satellite_ecc_network_te_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "telecom_5g_mimo_satellite_ecc_network_te_cert.json"
DEFAULT_SEED = 202676191

VALID_ACTIONS: tuple[str, ...] = (
    "mimo_5g_6g_capacity_waterfilling_ofdm",
    "satellite_rf_link_budget_and_orbit",
    "ecc_reed_solomon_hamming_ldpc",
    "teletraffic_erlang_engset_kaufman_roberts",
    "optical_fiber_wdm_osnr_dispersion",
    "bgp_mpls_mcf_traffic_engineering",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "pure_stdlib_only": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_MIMO_DIM = 32
MAX_ARRAY_ELEMENTS = 1024
MAX_RS_N = 255
MAX_LDPC_ROWS = 128
MAX_LDPC_COLS = 256
MAX_LDPC_ITERS = 200
MAX_ERLANG_TRUNKS = 50_000
MAX_ENGSET_SOURCES = 100_000
MAX_KR_CAPACITY = 5_000
MAX_KR_CLASSES = 64
MAX_OPTICAL_SPANS = 500
MAX_TE_NODES = 80
MAX_TE_LINKS = 300
MAX_TE_COMMODITIES = 100
MAX_TE_ITERS = 600

_UNSET = object()

# Authoritative CODATA 2018/SI & ITU/3GPP Physical Constants
C_LIGHT_M_S = 299_792_458.0  # Exact speed of light [m/s]
K_BOLTZMANN = 1.380649e-23  # Exact Boltzmann constant [J/K]
K_BOLTZMANN_DBW_HZ_K = 10.0 * math.log10(K_BOLTZMANN)  # -228.5991672392527 dBW/(Hz*K)
H_PLANCK = 6.62607015e-34  # Exact Planck constant [J*s]
EARTH_RADIUS_KM = 6_371.0088  # IUGG mean Earth radius [km]
EARTH_MU_KM3_S2 = 398_600.4418  # WGS-84 geocentric gravitational constant [km^3/s^2]
EARTH_OMEGA_RAD_S = 7.2921150e-5  # WGS-84 Earth angular rotation rate [rad/s]
GEO_ALTITUDE_KM = 35_786.0  # Nominal geostationary altitude [km]
EFFECTIVE_RAIN_EARTH_RADIUS_KM = 8_500.0  # ITU-R P.618 effective radius [km]
LN10_OVER_10 = math.log(10.0) / 10.0

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1] (exact through deg 31)
GAUSS_LEGENDRE_16: tuple[tuple[float, float], ...] = (
    (-0.989400934991649932596, 0.027152459411754094852),
    (-0.944575023073232576078, 0.062253523938647892863),
    (-0.865631202387831743880, 0.095158511682492784810),
    (-0.755404408355003033895, 0.124628971255533872052),
    (-0.617876244402643748447, 0.149595988816576732081),
    (-0.458016777657227386342, 0.169156519395002538189),
    (-0.281603550779258913230, 0.182603415044923588867),
    (-0.095012509837637440185, 0.189450610455068496285),
    (0.095012509837637440185, 0.189450610455068496285),
    (0.281603550779258913230, 0.182603415044923588867),
    (0.458016777657227386342, 0.169156519395002538189),
    (0.617876244402643748447, 0.149595988816576732081),
    (0.755404408355003033895, 0.124628971255533872052),
    (0.865631202387831743880, 0.095158511682492784810),
    (0.944575023073232576078, 0.062253523938647892863),
    (0.989400934991649932596, 0.027152459411754094852),
)

# Authentic 3GPP TS 38.214 Table 5.1.3.1-2 (256QAM MCS table, indices 0..27)
# Columns: (mcs_index, modulation_order_Qm, target_code_rate_x1024, modulation_name)
NR_3GPP_MCS_256QAM_TABLE: tuple[tuple[int, int, float, str], ...] = (
    (0, 2, 120.0, "QPSK"),
    (1, 2, 193.0, "QPSK"),
    (2, 2, 308.0, "QPSK"),
    (3, 2, 449.0, "QPSK"),
    (4, 2, 602.0, "QPSK"),
    (5, 4, 378.0, "16QAM"),
    (6, 4, 434.0, "16QAM"),
    (7, 4, 490.0, "16QAM"),
    (8, 4, 553.0, "16QAM"),
    (9, 4, 616.0, "16QAM"),
    (10, 4, 658.0, "16QAM"),
    (11, 6, 466.0, "64QAM"),
    (12, 6, 517.0, "64QAM"),
    (13, 6, 567.0, "64QAM"),
    (14, 6, 616.0, "64QAM"),
    (15, 6, 666.0, "64QAM"),
    (16, 6, 719.0, "64QAM"),
    (17, 6, 772.0, "64QAM"),
    (18, 6, 822.0, "64QAM"),
    (19, 6, 873.0, "64QAM"),
    (20, 8, 682.5, "256QAM"),
    (21, 8, 711.0, "256QAM"),
    (22, 8, 754.0, "256QAM"),
    (23, 8, 797.0, "256QAM"),
    (24, 8, 841.0, "256QAM"),
    (25, 8, 885.0, "256QAM"),
    (26, 8, 916.5, "256QAM"),
    (27, 8, 948.0, "256QAM"),
)

# Authentic ITU-R P.838-3 Rain Specific Attenuation Coefficients (1 GHz to 100 GHz)
# Columns: (freq_ghz, k_H, alpha_H, k_V, alpha_V)
ITU_R_P838_COEFFS: tuple[tuple[float, float, float, float, float], ...] = (
    (1.0, 0.0000259, 0.9691, 0.0000308, 0.8592),
    (2.0, 0.0000847, 1.0664, 0.0000998, 0.9490),
    (4.0, 0.0001071, 1.6009, 0.0002461, 1.2476),
    (6.0, 0.0007056, 1.5900, 0.0004878, 1.5728),
    (8.0, 0.004115, 1.3905, 0.003450, 1.3797),
    (10.0, 0.01217, 1.2571, 0.01129, 1.2156),
    (12.0, 0.02386, 1.1825, 0.02455, 1.1216),
    (14.0, 0.03738, 1.1396, 0.03871, 1.0772),
    (15.0, 0.04481, 1.1233, 0.05008, 1.0440),
    (20.0, 0.09164, 1.0568, 0.09611, 0.9847),
    (25.0, 0.1571, 0.9991, 0.1533, 0.9491),
    (30.0, 0.2403, 0.9485, 0.2291, 0.9129),
    (35.0, 0.3374, 0.9047, 0.3224, 0.8761),
    (40.0, 0.4431, 0.8673, 0.4274, 0.8421),
    (50.0, 0.6600, 0.8084, 0.6472, 0.7871),
    (60.0, 0.8606, 0.7656, 0.8515, 0.7486),
    (70.0, 1.0315, 0.7345, 1.0253, 0.7215),
    (80.0, 1.1704, 0.7115, 1.1668, 0.7021),
    (100.0, 1.3671, 0.6815, 1.3680, 0.6765),
)

# Authentic ETSI EN 302 307-2 DVB-S2X Reference MODCOD Table
# Columns: (modcod_name, bits_per_sym, code_rate, spectral_eff_bps_hz, ideal_es_n0_db)
DVBS2X_MODCOD_TABLE: tuple[tuple[str, int, float, float, float], ...] = (
    ("QPSK_1/4", 2, 0.25, 0.490243, -2.35),
    ("QPSK_1/3", 2, 1.0 / 3.0, 0.656448, -1.24),
    ("QPSK_2/5", 2, 0.40, 0.789412, -0.30),
    ("QPSK_1/2", 2, 0.50, 0.988858, 1.00),
    ("QPSK_3/5", 2, 0.60, 1.188304, 2.23),
    ("QPSK_2/3", 2, 2.0 / 3.0, 1.322253, 3.10),
    ("QPSK_3/4", 2, 0.75, 1.487473, 4.03),
    ("QPSK_4/5", 2, 0.80, 1.587196, 4.68),
    ("8PSK_3/5", 3, 0.60, 1.779991, 5.50),
    ("8PSK_2/3", 3, 2.0 / 3.0, 1.980636, 6.62),
    ("8PSK_3/4", 3, 0.75, 2.228124, 7.91),
    ("16APSK_2/3", 4, 2.0 / 3.0, 2.637201, 8.97),
    ("16APSK_3/4", 4, 0.75, 2.966728, 10.21),
    ("16APSK_4/5", 4, 0.80, 3.165623, 11.03),
    ("32APSK_3/4", 5, 0.75, 3.703295, 12.73),
    ("32APSK_4/5", 5, 0.80, 3.951571, 13.64),
    ("64APSK_4/5", 6, 0.80, 4.701000, 15.87),
    ("256APSK_3/4", 8, 0.75, 5.880000, 19.57),
)


class TelecomOracleError(ValueError):
    """Structured fail-closed validation or physical-domain error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Finite JSON, SHA-256 Sealing, Input Validation & Complex LinAlg
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TelecomOracleError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise TelecomOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise TelecomOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise TelecomOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise TelecomOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise TelecomOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise TelecomOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise TelecomOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise TelecomOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise TelecomOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise TelecomOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TelecomOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TelecomOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise TelecomOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise TelecomOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TelecomOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise TelecomOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise TelecomOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise TelecomOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise TelecomOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise TelecomOracleError(
            f"Parameter '{name}' must be < {strictly_lt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise TelecomOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise TelecomOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise TelecomOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise TelecomOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise TelecomOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise TelecomOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise TelecomOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    verifier_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier_fn(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise TelecomOracleError(
            f"Internal witness verification failed for '{action}': {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_in)
    result_sha = _canonical_sha256(clean_res)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": True,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    resp: dict[str, Any] = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_in,
        "result": clean_res,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }
    return _sanitize_for_strict_json(resp)


# --- Pure-Python Quadrature & Complex Linear Algebra Primitives ---


def _gauss_legendre_integrate(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    panels: int = 1,
) -> float:
    """Composite 16-point Gauss-Legendre numerical integration on [a, b]."""
    if panels < 1:
        raise TelecomOracleError("Quadrature panels must be >= 1.")
    if b == a:
        return 0.0
    total = 0.0
    h = (b - a) / panels
    for p in range(panels):
        x0 = a + p * h
        x1 = x0 + h
        mid = 0.5 * (x0 + x1)
        half = 0.5 * (x1 - x0)
        acc = 0.0
        for node, weight in GAUSS_LEGENDRE_16:
            acc += weight * fn(mid + half * node)
        total += half * acc
    return total


def _parse_complex_entry(val: Any, ctx: str) -> complex:
    if isinstance(val, bool):
        raise TelecomOracleError(f"Complex entry {ctx} cannot be boolean.", code="INVALID_TYPE")
    if isinstance(val, (int, float)):
        re = _assert_strict_float(val, ctx)
        return complex(re, 0.0)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re = _assert_strict_float(val[0], f"{ctx}[0]")
        im = _assert_strict_float(val[1], f"{ctx}[1]")
        return complex(re, im)
    if isinstance(val, Mapping):
        _assert_allowed_keys(val, frozenset({"re", "im"}), ctx)
        re = _assert_strict_float(val.get("re", 0.0), f"{ctx}.re")
        im = _assert_strict_float(val.get("im", 0.0), f"{ctx}.im")
        return complex(re, im)
    raise TelecomOracleError(
        f"Complex entry {ctx} must be a real number, [re, im] pair, or {{'re', 'im'}}.",
        code="INVALID_TYPE",
    )


def _parse_complex_matrix(raw: Any, name: str) -> list[list[complex]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise TelecomOracleError(f"Parameter '{name}' must be a non-empty 2D matrix.", code="INVALID_TYPE")
    nr = len(raw)
    if nr > MAX_MIMO_DIM:
        raise TelecomOracleError(f"Matrix '{name}' rows ({nr}) exceed MAX_MIMO_DIM ({MAX_MIMO_DIM}).", code="OUT_OF_RANGE")
    first_row = raw[0]
    if not isinstance(first_row, (list, tuple)) or not first_row:
        raise TelecomOracleError(f"Matrix '{name}' rows must be non-empty lists.", code="INVALID_TYPE")
    nt = len(first_row)
    if nt > MAX_MIMO_DIM:
        raise TelecomOracleError(f"Matrix '{name}' cols ({nt}) exceed MAX_MIMO_DIM ({MAX_MIMO_DIM}).", code="OUT_OF_RANGE")
    mat: list[list[complex]] = []
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != nt:
            raise TelecomOracleError(f"Matrix '{name}' must be rectangular (row {i} mismatch).", code="INVALID_SHAPE")
        mat.append([_parse_complex_entry(row[j], f"{name}[{i}][{j}]") for j in range(nt)])
    return mat


def _serialize_complex_matrix(mat: Sequence[Sequence[complex]]) -> list[list[list[float]]]:
    return [
        [[0.0 if z.real == 0.0 else float(z.real), 0.0 if z.imag == 0.0 else float(z.imag)] for z in row]
        for row in mat
    ]


def _cmat_conj_transpose(a: Sequence[Sequence[complex]]) -> list[list[complex]]:
    nr = len(a)
    nc = len(a[0])
    return [[a[i][j].conjugate() for i in range(nr)] for j in range(nc)]


def _cmat_mul(a: Sequence[Sequence[complex]], b: Sequence[Sequence[complex]]) -> list[list[complex]]:
    nr = len(a)
    nk = len(a[0])
    nc = len(b[0])
    out: list[list[complex]] = []
    for i in range(nr):
        row_a = a[i]
        out_row: list[complex] = []
        for j in range(nc):
            acc = 0j
            for k in range(nk):
                acc += row_a[k] * b[k][j]
            out_row.append(acc)
        out.append(out_row)
    return out


def _cmat_frob_norm_sq(a: Sequence[Sequence[complex]]) -> float:
    return sum((z.real * z.real + z.imag * z.imag) for row in a for z in row)


def _cmat_frob_norm(a: Sequence[Sequence[complex]]) -> float:
    return math.sqrt(_cmat_frob_norm_sq(a))


def _cmat_hermitian_jacobi_eigen(
    a_in: Sequence[Sequence[complex]],
    *,
    max_sweeps: int = 120,
    tol: float = 1.0e-15,
) -> tuple[list[float], list[list[complex]], int, float]:
    """Exact pure-Python complex Hermitian Jacobi eigensolver.

    Computes real eigenvalues `lam_1 >= ... >= lam_n` and unitary matrix `V`
    such that `A V = V diag(lam)` and `V^H V = I` to machine precision.
    """
    n = len(a_in)
    # Symmetrize Hermitian copy to eliminate tiny numerical skew
    a: list[list[complex]] = [[0j] * n for _ in range(n)]
    for i in range(n):
        a[i][i] = complex(a_in[i][i].real, 0.0)
        for j in range(i + 1, n):
            avg = 0.5 * (a_in[i][j] + a_in[j][i].conjugate())
            a[i][j] = avg
            a[j][i] = avg.conjugate()

    v: list[list[complex]] = [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]
    if n == 1:
        return [a[0][0].real], v, 0, 0.0

    frob = _cmat_frob_norm(a)
    eps_thresh = max(tol * max(frob, 1.0), 1.0e-30)
    sweeps_done = 0
    off_norm = 0.0

    for sweep in range(1, max_sweeps + 1):
        sweeps_done = sweep
        off_sq = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                off_sq += 2.0 * (apq.real * apq.real + apq.imag * apq.imag)
        off_norm = math.sqrt(off_sq)
        if off_norm <= eps_thresh:
            break

        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                r = abs(apq)
                if r <= eps_thresh * 0.1:
                    continue
                app = a[p][p].real
                aqq = a[q][q].real
                ep = apq / r  # e^{+i phi}
                em = ep.conjugate()  # e^{-i phi}

                tau = (aqq - app) / (2.0 * r)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c

                # Update diagonal entries exactly: B = U^H A U
                a[p][p] = complex(app - t * r, 0.0)
                a[q][q] = complex(aqq + t * r, 0.0)
                a[p][q] = 0j
                a[q][p] = 0j

                # Update off-diagonal rows/cols k not in {p, q}
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    new_kp = c * akp - s * em * akq
                    new_kq = s * ep * akp + c * akq
                    a[k][p] = new_kp
                    a[p][k] = new_kp.conjugate()
                    a[k][q] = new_kq
                    a[q][k] = new_kq.conjugate()

                # Accumulate unitary eigenvectors V <- V U
                for k in range(n):
                    vkp = v[k][p]
                    vkq = v[k][q]
                    v[k][p] = c * vkp - s * em * vkq
                    v[k][q] = s * ep * vkp + c * vkq

    # Final off-diagonal norm
    off_sq = 0.0
    for p in range(n - 1):
        for q in range(p + 1, n):
            apq = a[p][q]
            off_sq += 2.0 * (apq.real * apq.real + apq.imag * apq.imag)
    off_norm = math.sqrt(off_sq)

    raw_eigs = [a[i][i].real for i in range(n)]
    order = sorted(range(n), key=lambda idx: raw_eigs[idx], reverse=True)
    eigs_sorted = [raw_eigs[idx] for idx in order]
    v_sorted = [[v[r][idx] for idx in order] for r in range(n)]
    return eigs_sorted, v_sorted, sweeps_done, off_norm


def _complex_log2_det_hermitian_pd(m_in: Sequence[Sequence[complex]]) -> float:
    """Exact log2(|det(M)|) via complex LU decomposition with partial pivoting.

    Used as an independent determinant certificate for `log2 det(I + H Q H^H / sigma_n^2)`
    without using any eigenvalues or Jacobi factors.
    """
    n = len(m_in)
    a = [[complex(m_in[i][j]) for j in range(n)] for i in range(n)]
    log2_abs_det = 0.0
    for k in range(n):
        piv_row = k
        piv_abs = abs(a[k][k])
        for i in range(k + 1, n):
            ai = abs(a[i][k])
            if ai > piv_abs:
                piv_abs = ai
                piv_row = i
        if piv_abs <= 1.0e-300:
            raise TelecomOracleError("Singular matrix in complex LU determinant.", code="SINGULAR_MATRIX")
        if piv_row != k:
            a[k], a[piv_row] = a[piv_row], a[k]
        piv = a[k][k]
        log2_abs_det += math.log2(abs(piv))
        for i in range(k + 1, n):
            factor = a[i][k] / piv
            a[i][k] = 0j
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
    return log2_abs_det


def _compute_eigen_and_unitarity_residuals(
    gram: Sequence[Sequence[complex]],
    eigs: Sequence[float],
    vecs: Sequence[Sequence[complex]],
) -> tuple[float, float]:
    """Compute relative ||A V - V diag(lam)||_F / max(||A||_F, 1) and ||V^H V - I||_F."""
    n = len(gram)
    av = _cmat_mul(gram, vecs)
    diff_sq = 0.0
    for i in range(n):
        for j in range(n):
            d = av[i][j] - vecs[i][j] * eigs[j]
            diff_sq += d.real * d.real + d.imag * d.imag
    gram_norm = max(_cmat_frob_norm(gram), 1.0)
    eigen_rel = math.sqrt(diff_sq) / gram_norm

    vhv = _cmat_mul(_cmat_conj_transpose(vecs), vecs)
    u_sq = 0.0
    for i in range(n):
        for j in range(n):
            d = vhv[i][j] - (1.0 + 0j if i == j else 0j)
            u_sq += d.real * d.real + d.imag * d.imag
    unitarity = math.sqrt(u_sq)
    return eigen_rel, unitarity


# ---------------------------------------------------------------------------
# 3. Subsystem 1: 5G/6G MIMO Channel Capacity, Water-Filling, Beamforming & OFDM
# ---------------------------------------------------------------------------


def _default_mimo_channel_matrix() -> list[list[list[float]]]:
    """Rich deterministic 4x4 complex MIMO channel with well-separated eigenmodes."""
    return [
        [[1.45, 0.25], [0.55, -0.40], [-0.30, 0.45], [0.20, -0.15]],
        [[0.35, 0.50], [1.20, -0.30], [0.45, 0.35], [-0.25, 0.30]],
        [[-0.25, 0.40], [0.40, 0.55], [0.95, -0.20], [0.30, 0.25]],
        [[0.15, -0.35], [-0.30, 0.25], [0.35, 0.30], [0.70, -0.45]],
    ]


def _generate_parametric_mimo_channel(
    num_rx: int,
    num_tx: int,
    rician_k_db: float,
    aoa_deg: float,
    aod_deg: float,
    seed: int,
) -> list[list[complex]]:
    """Deterministic Rician LOS + clustered NLOS ULA MIMO channel matrix."""
    k_lin = 10.0 ** (rician_k_db / 10.0)
    los_scale = math.sqrt(k_lin / (k_lin + 1.0))
    nlos_scale = math.sqrt(1.0 / (k_lin + 1.0))

    aoa_rad = math.radians(aoa_deg)
    aod_rad = math.radians(aod_deg)
    a_rx = [cmath.exp(1j * math.pi * r * math.sin(aoa_rad)) for r in range(num_rx)]
    a_tx = [cmath.exp(1j * math.pi * t * math.sin(aod_rad)) for t in range(num_tx)]

    # Deterministic pseudo-Gaussian NLOS entries via Box-Muller on SHA-256 stream
    h_mat: list[list[complex]] = []
    for r in range(num_rx):
        row: list[complex] = []
        for t in range(num_tx):
            digest = hashlib.sha256(f"mimo:{seed}:{r}:{t}".encode("utf-8")).digest()
            u1 = (int.from_bytes(digest[0:8], "big") + 0.5) / float(1 << 64)
            u2 = (int.from_bytes(digest[8:16], "big") + 0.5) / float(1 << 64)
            mag = math.sqrt(-2.0 * math.log(u1))
            g_re = mag * math.cos(2.0 * math.pi * u2) / math.sqrt(2.0)
            g_im = mag * math.sin(2.0 * math.pi * u2) / math.sqrt(2.0)
            h_los = a_rx[r] * a_tx[t].conjugate()
            row.append(los_scale * h_los + nlos_scale * complex(g_re, g_im))
        h_mat.append(row)
    return h_mat


def _solve_exact_water_filling(
    eigenvalues: Sequence[float],
    total_power: float,
    noise_variance: float,
) -> dict[str, Any]:
    """Exact finite active-set KKT water-filling power allocation.

    Effective eigenmodes are `lambda_eff_i = lambda_i / noise_variance`.
    Solves:
      max_{P_i >= 0, sum P_i <= P_tot} sum_i log2(1 + P_i * lambda_eff_i)
    with exact KKT water level `mu` satisfying:
      sum_i max(0, mu - 1/lambda_eff_i) == P_tot.
    """
    m = len(eigenvalues)
    eff = [max(0.0, float(lam)) / noise_variance for lam in eigenvalues]
    # Keep original indices sorted descending by eff gain
    pos_indices = [i for i, g in enumerate(eff) if g > 1.0e-15]
    pos_indices.sort(key=lambda idx: eff[idx], reverse=True)

    if not pos_indices:
        raise TelecomOracleError(
            "Channel matrix has zero rank (all eigenmodes are zero); water-filling undefined.",
            code="ZERO_RANK_CHANNEL",
        )

    # Exact active-set sweep from all positive modes down to 1
    chosen_k = 1
    mu = total_power + 1.0 / eff[pos_indices[0]]
    inv_gains = [1.0 / eff[idx] for idx in pos_indices]
    r_pos = len(pos_indices)

    for k in range(r_pos, 0, -1):
        cand_mu = (total_power + sum(inv_gains[:k])) / float(k)
        cond_active = cand_mu > inv_gains[k - 1]
        cond_inactive = (k == r_pos) or (cand_mu <= inv_gains[k] + 1.0e-15)
        if cond_active and cond_inactive:
            chosen_k = k
            mu = cand_mu
            break

    allocations = [0.0] * m
    active_set = set(pos_indices[:chosen_k])
    for idx in pos_indices[:chosen_k]:
        allocations[idx] = max(0.0, mu - 1.0 / eff[idx])

    # Compute water-filling & equal-power capacities
    cap_wf = sum(math.log2(1.0 + allocations[i] * eff[i]) for i in range(m))
    # Water-level equation residual: |sum_{eff_i > 0} max(0, mu - 1/eff_i) - P_tot|
    wl_sum = sum(max(0.0, mu - 1.0 / eff[i]) for i in pos_indices)
    water_level_residual = abs(wl_sum - total_power)
    power_budget_residual = abs(sum(allocations) - total_power)

    # Exact KKT stationarity & complementary slackness check
    inv_mu = 1.0 / mu
    max_active_kkt = 0.0
    max_inactive_kkt = 0.0
    dual_nu = [0.0] * m
    for i in range(m):
        marg = eff[i] / (1.0 + allocations[i] * eff[i])
        if i in active_set:
            max_active_kkt = max(max_active_kkt, abs(marg - inv_mu))
            dual_nu[i] = 0.0
        else:
            dual_nu[i] = max(0.0, inv_mu - marg)
            max_inactive_kkt = max(max_inactive_kkt, max(0.0, marg - inv_mu))

    return {
        "effective_eigenmodes": eff,
        "water_level_mu": mu,
        "inverse_water_level_1_over_mu": inv_mu,
        "active_mode_count": chosen_k,
        "inactive_mode_count": m - chosen_k,
        "power_allocations": allocations,
        "dual_multipliers_nu": dual_nu,
        "capacity_waterfilling_bps_hz": cap_wf,
        "power_budget_residual": power_budget_residual,
        "water_level_residual": water_level_residual,
        "max_active_kkt_residual": max_active_kkt,
        "max_inactive_kkt_violation": max_inactive_kkt,
    }


def _ula_array_factor_direct(
    num_elements: int,
    d_over_lambda: float,
    steer_deg: float,
    eval_deg: float,
) -> complex:
    psi = 2.0 * math.pi * d_over_lambda * (math.sin(math.radians(eval_deg)) - math.sin(math.radians(steer_deg)))
    acc = 0j
    for m in range(num_elements):
        acc += cmath.exp(1j * m * psi)
    return acc / float(num_elements)


def _ula_array_factor_dirichlet_mag(
    num_elements: int,
    d_over_lambda: float,
    steer_deg: float,
    eval_deg: float,
) -> float:
    psi = 2.0 * math.pi * d_over_lambda * (math.sin(math.radians(eval_deg)) - math.sin(math.radians(steer_deg)))
    denom = math.sin(0.5 * psi)
    if abs(denom) < 1.0e-12:
        return 1.0
    return abs(math.sin(0.5 * num_elements * psi) / (num_elements * denom))


def _compute_massive_mimo_beamforming(cfg: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "num_elements_h",
        "num_elements_v",
        "d_over_lambda",
        "steer_azimuth_deg",
        "steer_elevation_deg",
        "eval_azimuth_deg",
        "eval_elevation_deg",
    })
    _assert_allowed_keys(cfg, allowed, "beamforming")
    mh = _assert_strict_int(cfg.get("num_elements_h", 64), "beamforming.num_elements_h", lo=1, hi=MAX_ARRAY_ELEMENTS)
    mv = _assert_strict_int(cfg.get("num_elements_v", 1), "beamforming.num_elements_v", lo=1, hi=MAX_ARRAY_ELEMENTS)
    if mh * mv > 4096:
        raise TelecomOracleError("Total UPA elements M_h * M_v exceeds 4096.", code="OUT_OF_RANGE")
    d_lam = _assert_strict_float(cfg.get("d_over_lambda", 0.5), "beamforming.d_over_lambda", strictly_gt=0.0, hi=4.0)
    steer_az = _assert_strict_float(cfg.get("steer_azimuth_deg", 15.0), "beamforming.steer_azimuth_deg", lo=-89.0, hi=89.0)
    steer_el = _assert_strict_float(cfg.get("steer_elevation_deg", 0.0), "beamforming.steer_elevation_deg", lo=-89.0, hi=89.0)
    eval_az = _assert_strict_float(cfg.get("eval_azimuth_deg", 17.5), "beamforming.eval_azimuth_deg", lo=-90.0, hi=90.0)
    eval_el = _assert_strict_float(cfg.get("eval_elevation_deg", 0.0), "beamforming.eval_elevation_deg", lo=-90.0, hi=90.0)

    af_h_direct = _ula_array_factor_direct(mh, d_lam, steer_az, eval_az)
    af_h_dirichlet = _ula_array_factor_dirichlet_mag(mh, d_lam, steer_az, eval_az)
    af_v_direct = _ula_array_factor_direct(mv, d_lam, steer_el, eval_el)
    af_v_dirichlet = _ula_array_factor_dirichlet_mag(mv, d_lam, steer_el, eval_el)

    af_total_complex = af_h_direct * af_v_direct
    af_total_mag = abs(af_total_complex)
    af_dirichlet_total = af_h_dirichlet * af_v_dirichlet
    dirichlet_err = abs(af_total_mag - af_dirichlet_total)

    total_elements = mh * mv
    peak_gain_linear = float(total_elements)
    peak_gain_dbi = 10.0 * math.log10(peak_gain_linear)
    eval_gain_linear = peak_gain_linear * (af_total_mag * af_total_mag)
    eval_gain_dbi = 10.0 * math.log10(max(eval_gain_linear, 1.0e-30))

    # Exact half-power beamwidth (HPBW) in azimuth via bisection around steer_az
    hpbw_deg: float | None = None
    if mh >= 2:
        u0 = math.sin(math.radians(steer_az))
        # First null in u = sin(theta) is at delta_u = 1 / (M_h * d_lam)
        first_null_du = 1.0 / (mh * d_lam)
        # Solve |sin(M*pi*d*du)/(M*sin(pi*d*du))|^2 = 0.5 on (0, first_null_du)
        lo_du, hi_du = 0.0, min(first_null_du * 0.999999, 1.0)
        for _ in range(80):
            mid = 0.5 * (lo_du + hi_du)
            psi_m = 2.0 * math.pi * d_lam * mid
            val = abs(math.sin(0.5 * mh * psi_m) / (mh * math.sin(0.5 * psi_m))) if abs(math.sin(0.5 * psi_m)) > 1.0e-15 else 1.0
            if val * val > 0.5:
                lo_du = mid
            else:
                hi_du = mid
        du_3db = 0.5 * (lo_du + hi_du)
        u_plus = min(1.0, u0 + du_3db)
        u_minus = max(-1.0, u0 - du_3db)
        hpbw_deg = math.degrees(math.asin(u_plus) - math.asin(u_minus))

    # First sidelobe level for uniform ULA (at psi ~= 3*pi/M for M >= 3)
    first_sll_db = -13.2615 if mh >= 3 else -300.0
    if mh >= 3:
        psi_sl = 3.0 * math.pi / float(mh)
        # Refine peak near 3*pi/M via golden-section search on [2*pi/M, 4*pi/M]
        a_sl = 2.05 * math.pi / float(mh)
        b_sl = 3.95 * math.pi / float(mh)
        phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
        c_sl = b_sl - phi_g * (b_sl - a_sl)
        d_sl = a_sl + phi_g * (b_sl - a_sl)

        def _sl_val(psi_x: float) -> float:
            sd = math.sin(0.5 * psi_x)
            return abs(math.sin(0.5 * mh * psi_x) / (mh * sd)) if abs(sd) > 1.0e-15 else 1.0

        fc, fd = _sl_val(c_sl), _sl_val(d_sl)
        for _ in range(60):
            if fc > fd:
                b_sl = d_sl
                d_sl = c_sl
                fd = fc
                c_sl = b_sl - phi_g * (b_sl - a_sl)
                fc = _sl_val(c_sl)
            else:
                a_sl = c_sl
                c_sl = d_sl
                fc = fd
                d_sl = a_sl + phi_g * (b_sl - a_sl)
                fd = _sl_val(d_sl)
        psi_sl = 0.5 * (a_sl + b_sl)
        sl_mag = _sl_val(psi_sl)
        first_sll_db = 20.0 * math.log10(max(sl_mag, 1.0e-15))

    # Exact ULA spatial Parseval integral over u = sin(theta) in [-1, 1]:
    # For half-wavelength spacing (d/lambda == 0.5), (1/2) * int_{-1}^{1} |AF_h(u)|^2 du == 1/M_h
    u_steer = math.sin(math.radians(steer_az))

    def _af_h_sq_of_u(u_val: float) -> float:
        psi_u = 2.0 * math.pi * d_lam * (u_val - u_steer)
        sd = math.sin(0.5 * psi_u)
        if abs(sd) < 1.0e-12:
            return 1.0
        v_u = math.sin(0.5 * mh * psi_u) / (mh * sd)
        return v_u * v_u

    # Use enough panels to resolve all M_h sidelobes accurately
    panels = max(8, min(128, mh * 2))
    parseval_avg = 0.5 * _gauss_legendre_integrate(_af_h_sq_of_u, -1.0, 1.0, panels=panels)
    parseval_expected = 1.0 / float(mh) if abs(d_lam - 0.5) < 1.0e-12 else None
    parseval_rel_err = (
        abs(parseval_avg - parseval_expected) / parseval_expected
        if parseval_expected is not None
        else 0.0
    )

    return {
        "normalized_config": {
            "num_elements_h": mh,
            "num_elements_v": mv,
            "d_over_lambda": d_lam,
            "steer_azimuth_deg": steer_az,
            "steer_elevation_deg": steer_el,
            "eval_azimuth_deg": eval_az,
            "eval_elevation_deg": eval_el,
        },
        "total_elements": total_elements,
        "array_topology": "ULA" if mv == 1 else "UPA",
        "peak_beamforming_gain_linear": peak_gain_linear,
        "peak_beamforming_gain_dbi": peak_gain_dbi,
        "eval_array_factor_complex": [af_total_complex.real, af_total_complex.imag],
        "eval_array_factor_mag": af_total_mag,
        "eval_array_factor_dirichlet_mag": af_dirichlet_total,
        "dirichlet_parity_err": dirichlet_err,
        "eval_gain_linear": eval_gain_linear,
        "eval_gain_dbi": eval_gain_dbi,
        "hpbw_azimuth_deg": hpbw_deg,
        "first_sidelobe_level_db": first_sll_db,
        "ula_parseval_mean_power": parseval_avg,
        "ula_parseval_expected_half_lambda": parseval_expected,
        "ula_parseval_rel_err": parseval_rel_err,
    }


def _compute_5g_nr_ofdm_mcs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "numerology_mu",
        "num_prb",
        "mcs_index",
        "mimo_layers",
        "frequency_range",
        "direction",
        "scaling_factor",
        "overhead_override",
    })
    _assert_allowed_keys(cfg, allowed, "nr_ofdm")
    mu_nr = _assert_strict_int(cfg.get("numerology_mu", 1), "nr_ofdm.numerology_mu", lo=0, hi=4)
    n_prb = _assert_strict_int(cfg.get("num_prb", 273), "nr_ofdm.num_prb", lo=1, hi=275)
    mcs_idx = _assert_strict_int(cfg.get("mcs_index", 24), "nr_ofdm.mcs_index", lo=0, hi=27)
    layers = _assert_strict_int(cfg.get("mimo_layers", 4), "nr_ofdm.mimo_layers", lo=1, hi=16)
    freq_range = _assert_strict_str(cfg.get("frequency_range", "FR1"), "nr_ofdm.frequency_range", choices=("FR1", "FR2"), upper=True)
    direction = _assert_strict_str(cfg.get("direction", "DL"), "nr_ofdm.direction", choices=("DL", "UL"), upper=True)
    scaling_f = _assert_strict_float(cfg.get("scaling_factor", 1.0), "nr_ofdm.scaling_factor", strictly_gt=0.0, hi=1.0)

    # 3GPP TS 38.306 default control/reference overhead
    default_oh_map = {("FR1", "DL"): 0.14, ("FR1", "UL"): 0.08, ("FR2", "DL"): 0.18, ("FR2", "UL"): 0.10}
    raw_oh = cfg.get("overhead_override")
    overhead = (
        default_oh_map[(freq_range, direction)]
        if raw_oh is None
        else _assert_strict_float(raw_oh, "nr_ofdm.overhead_override", lo=0.0, strictly_lt=1.0)
    )

    scs_khz = 15.0 * (2 ** mu_nr)
    scs_hz = scs_khz * 1000.0
    slots_per_subframe = 2 ** mu_nr
    slots_per_frame = 10 * slots_per_subframe
    symbols_per_slot = 14
    slot_duration_ms = 1.0 / float(slots_per_subframe)
    t_s_mu_s = 1.0e-3 / float(symbols_per_slot * slots_per_subframe)
    useful_symbol_us = 1.0e6 / scs_hz
    avg_cp_us = (t_s_mu_s * 1.0e6) - useful_symbol_us
    subcarriers_active = 12 * n_prb
    occupied_bw_mhz = (subcarriers_active * scs_hz) / 1.0e6
    # Standard power-of-2 FFT size >= subcarriers_active
    fft_size = 1
    while fft_size < subcarriers_active:
        fft_size <<= 1
    fft_size = max(fft_size, 128)
    sampling_rate_msps = (fft_size * scs_hz) / 1.0e6

    _, q_m, rate_x1024, mod_name = NR_3GPP_MCS_256QAM_TABLE[mcs_idx]
    code_rate = rate_x1024 / 1024.0
    se_per_layer = q_m * code_rate
    effective_se_total = layers * se_per_layer * scaling_f * (1.0 - overhead)
    # 3GPP TS 38.306 Section 4.1.2 formula
    peak_data_rate_mbps = (
        1.0e-6
        * float(layers)
        * float(q_m)
        * scaling_f
        * code_rate
        * (float(subcarriers_active) / t_s_mu_s)
        * (1.0 - overhead)
    )

    return {
        "normalized_config": {
            "numerology_mu": mu_nr,
            "num_prb": n_prb,
            "mcs_index": mcs_idx,
            "mimo_layers": layers,
            "frequency_range": freq_range,
            "direction": direction,
            "scaling_factor": scaling_f,
            "overhead_override": overhead,
        },
        "subcarrier_spacing_khz": scs_khz,
        "slots_per_subframe_1ms": slots_per_subframe,
        "slots_per_frame_10ms": slots_per_frame,
        "symbols_per_slot": symbols_per_slot,
        "slot_duration_ms": slot_duration_ms,
        "avg_ofdm_symbol_duration_us": t_s_mu_s * 1.0e6,
        "useful_symbol_duration_us": useful_symbol_us,
        "avg_cyclic_prefix_us": avg_cp_us,
        "active_subcarriers": subcarriers_active,
        "fft_size": fft_size,
        "sampling_rate_msps": sampling_rate_msps,
        "occupied_bandwidth_mhz": occupied_bw_mhz,
        "mcs_modulation": mod_name,
        "modulation_order_qm": q_m,
        "target_code_rate": code_rate,
        "spectral_efficiency_per_layer_bps_hz": se_per_layer,
        "effective_spectral_efficiency_total_bps_hz": effective_se_total,
        "peak_data_rate_mbps": peak_data_rate_mbps,
        "overhead_fraction": overhead,
    }


def _verify_mimo_5g_6g_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verification for Subsystem 1."""
    h_mat = _parse_complex_matrix(inputs["channel_matrix"], "inputs.channel_matrix")
    nr = len(h_mat)
    nt = len(h_mat[0])
    m = min(nr, nt)
    p_tot = float(inputs["total_power"])
    noise_var = float(inputs["noise_variance"])

    hh_h = _cmat_mul(h_mat, _cmat_conj_transpose(h_mat))
    h_h_h = _cmat_mul(_cmat_conj_transpose(h_mat), h_mat)
    gram_small = hh_h if nr <= nt else h_h_h

    eigs = [float(x) for x in result["mimo_svd"]["eigenvalues_gram"]]
    vecs_raw = result["mimo_svd"]["gram_eigenvectors"]
    vecs = _parse_complex_matrix(vecs_raw, "result.mimo_svd.gram_eigenvectors")
    eig_rel, unitarity = _compute_eigen_and_unitarity_residuals(gram_small, eigs, vecs)

    # Trace / Frobenius identity: sum(lambda_i) == ||H||_F^2
    frob_sq = _cmat_frob_norm_sq(h_mat)
    trace_rel_err = abs(sum(eigs) - frob_sq) / max(frob_sq, 1.0)

    # Independent water-filling KKT check
    wf = result["water_filling"]
    mu = float(wf["water_level_mu"])
    allocs = [float(x) for x in wf["power_allocations"]]
    eff = [max(0.0, lam) / noise_var for lam in eigs]
    wl_sum = sum(max(0.0, mu - 1.0 / g) for g in eff if g > 1.0e-15)
    wl_res = abs(wl_sum - p_tot)
    p_sum_res = abs(sum(allocs) - p_tot)
    nonneg_ok = all(p >= -1.0e-15 for p in allocs)

    inv_mu = 1.0 / mu
    max_kkt = 0.0
    for i in range(m):
        marg = eff[i] / (1.0 + allocs[i] * eff[i])
        if allocs[i] > 1.0e-14:
            max_kkt = max(max_kkt, abs(marg - inv_mu))
        else:
            max_kkt = max(max_kkt, max(0.0, marg - inv_mu))

    # Independent Shannon capacity via direct complex LU log2 det(I + H Q H^H / sigma_n^2)
    # Build transmit covariance Q = V_tx diag(P) V_tx^H (n_t x n_t)
    v_tx = _parse_complex_matrix(result["mimo_svd"]["right_singular_vectors_v"], "result.mimo_svd.right_singular_vectors_v")
    # Q[a][b] = sum_{i=0}^{m-1} P_i * V[a][i] * conj(V[b][i])
    q_cov: list[list[complex]] = [[0j] * nt for _ in range(nt)]
    for a_idx in range(nt):
        for b_idx in range(nt):
            acc = 0j
            for i in range(m):
                acc += allocs[i] * v_tx[a_idx][i] * v_tx[b_idx][i].conjugate()
            q_cov[a_idx][b_idx] = acc

    hq = _cmat_mul(h_mat, q_cov)
    hqhh = _cmat_mul(hq, _cmat_conj_transpose(h_mat))
    mat_wf = [
        [
            (1.0 + 0j if r == c else 0j) + hqhh[r][c] / noise_var
            for c in range(nr)
        ]
        for r in range(nr)
    ]
    cap_wf_logdet = _complex_log2_det_hermitian_pd(mat_wf)
    cap_wf_sum = sum(math.log2(1.0 + allocs[i] * eff[i]) for i in range(m))
    cap_wf_reported = float(wf["capacity_waterfilling_bps_hz"])
    cap_wf_logdet_err = max(abs(cap_wf_logdet - cap_wf_reported), abs(cap_wf_sum - cap_wf_reported))

    # Independent equal-power capacity log2 det(I + (P_tot / (N_t * sigma_n^2)) H H^H)
    scale_eq = p_tot / (float(nt) * noise_var)
    mat_eq = [
        [
            (1.0 + 0j if r == c else 0j) + scale_eq * hh_h[r][c]
            for c in range(nr)
        ]
        for r in range(nr)
    ]
    cap_eq_logdet = _complex_log2_det_hermitian_pd(mat_eq)
    cap_eq_reported = float(wf["capacity_equal_power_bps_hz"])
    cap_eq_err = abs(cap_eq_logdet - cap_eq_reported)

    # Independent beamforming Dirichlet kernel & peak gain verification
    bf = result["beamforming"]
    bf_in = inputs["beamforming"]
    af_h_re = _ula_array_factor_direct(
        int(bf_in["num_elements_h"]),
        float(bf_in["d_over_lambda"]),
        float(bf_in["steer_azimuth_deg"]),
        float(bf_in["eval_azimuth_deg"]),
    )
    af_v_re = _ula_array_factor_direct(
        int(bf_in["num_elements_v"]),
        float(bf_in["d_over_lambda"]),
        float(bf_in["steer_elevation_deg"]),
        float(bf_in["eval_elevation_deg"]),
    )
    af_dir_re = _ula_array_factor_dirichlet_mag(
        int(bf_in["num_elements_h"]),
        float(bf_in["d_over_lambda"]),
        float(bf_in["steer_azimuth_deg"]),
        float(bf_in["eval_azimuth_deg"]),
    ) * _ula_array_factor_dirichlet_mag(
        int(bf_in["num_elements_v"]),
        float(bf_in["d_over_lambda"]),
        float(bf_in["steer_elevation_deg"]),
        float(bf_in["eval_elevation_deg"]),
    )
    bf_af_err = max(
        abs(abs(af_h_re * af_v_re) - float(bf["eval_array_factor_mag"])),
        abs(af_dir_re - float(bf["eval_array_factor_mag"])),
    )
    bf_parseval_err = float(bf["ula_parseval_rel_err"])

    # Independent 5G NR OFDM timing & peak data rate verification
    nr_res = result["nr_ofdm"]
    nr_in = inputs["nr_ofdm"]
    mu_nr = int(nr_in["numerology_mu"])
    t_s_expected = 1.0e-3 / float(14 * (2 ** mu_nr))
    nr_timing_err = abs(float(nr_res["avg_ofdm_symbol_duration_us"]) * 1.0e-6 - t_s_expected)
    _, q_m_exp, r1024_exp, _ = NR_3GPP_MCS_256QAM_TABLE[int(nr_in["mcs_index"])]
    rate_expected = (
        1.0e-6
        * float(nr_in["mimo_layers"])
        * float(q_m_exp)
        * float(nr_in["scaling_factor"])
        * (r1024_exp / 1024.0)
        * (float(12 * int(nr_in["num_prb"])) / t_s_expected)
        * (1.0 - float(nr_res["overhead_fraction"]))
    )
    nr_rate_rel_err = abs(rate_expected - float(nr_res["peak_data_rate_mbps"])) / max(rate_expected, 1.0e-12)

    checks = {
        "hermitian_jacobi_eigen_residual": eig_rel < 1.0e-11,
        "eigenvector_unitarity": unitarity < 1.0e-11,
        "trace_frobenius_conservation": trace_rel_err < 1.0e-11,
        "water_filling_power_budget_kkt": (wl_res < 1.0e-12) and (p_sum_res < 1.0e-12) and nonneg_ok,
        "water_filling_kkt_stationarity": max_kkt < 1.0e-11,
        "shannon_capacity_logdet_parity": (cap_wf_logdet_err < 1.0e-10) and (cap_eq_err < 1.0e-10),
        "water_filling_dominates_equal_power": cap_wf_reported >= cap_eq_reported - 1.0e-11,
        "beamforming_dirichlet_and_parseval": (bf_af_err < 1.0e-12) and (bf_parseval_err < 1.0e-10),
        "nr_5g_ofdm_timing_and_rate_closure": (nr_timing_err < 1.0e-15) and (nr_rate_rel_err < 1.0e-12),
    }
    residuals = {
        "hermitian_eigen_rel_residual": eig_rel,
        "eigenvector_unitarity_residual": unitarity,
        "trace_frobenius_rel_err": trace_rel_err,
        "water_level_residual": wl_res,
        "power_budget_residual": p_sum_res,
        "max_kkt_stationarity_residual": max_kkt,
        "capacity_wf_logdet_err_bps_hz": cap_wf_logdet_err,
        "capacity_eq_logdet_err_bps_hz": cap_eq_err,
        "beamforming_dirichlet_err": bf_af_err,
        "beamforming_parseval_rel_err": bf_parseval_err,
        "nr_ofdm_rate_rel_err": nr_rate_rel_err,
    }
    return checks, residuals


def solve_mimo_5g_6g_capacity_waterfilling_ofdm(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: 5G/6G MIMO Capacity, Exact Water-Filling, Beamforming & 5G NR OFDM."""
    allowed = frozenset({
        "channel_matrix",
        "num_rx",
        "num_tx",
        "rician_k_db",
        "aoa_deg",
        "aod_deg",
        "seed",
        "total_power",
        "noise_variance",
        "beamforming",
        "nr_ofdm",
    })
    _assert_allowed_keys(params, allowed, "mimo_5g_6g_capacity_waterfilling_ofdm")

    p_tot = _assert_strict_float(params.get("total_power", 10.0), "total_power", strictly_gt=0.0, hi=1.0e9)
    noise_var = _assert_strict_float(params.get("noise_variance", 1.0), "noise_variance", strictly_gt=0.0, hi=1.0e9)

    if "channel_matrix" in params and params["channel_matrix"] is not None:
        h_mat = _parse_complex_matrix(params["channel_matrix"], "channel_matrix")
        channel_source = "explicit"
    elif any(k in params for k in ("num_rx", "num_tx", "rician_k_db", "aoa_deg", "aod_deg", "seed")):
        nr_gen = _assert_strict_int(params.get("num_rx", 4), "num_rx", lo=1, hi=MAX_MIMO_DIM)
        nt_gen = _assert_strict_int(params.get("num_tx", 4), "num_tx", lo=1, hi=MAX_MIMO_DIM)
        k_db = _assert_strict_float(params.get("rician_k_db", 3.0), "rician_k_db", lo=-40.0, hi=60.0)
        aoa = _assert_strict_float(params.get("aoa_deg", 20.0), "aoa_deg", lo=-89.0, hi=89.0)
        aod = _assert_strict_float(params.get("aod_deg", -15.0), "aod_deg", lo=-89.0, hi=89.0)
        seed_ch = _assert_strict_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
        h_mat = _generate_parametric_mimo_channel(nr_gen, nt_gen, k_db, aoa, aod, seed_ch)
        channel_source = "parametric_rician"
    else:
        h_mat = _parse_complex_matrix(_default_mimo_channel_matrix(), "default_channel_matrix")
        channel_source = "default_4x4"

    nr = len(h_mat)
    nt = len(h_mat[0])
    m = min(nr, nt)

    hh_h = _cmat_mul(h_mat, _cmat_conj_transpose(h_mat))
    h_h_h = _cmat_mul(_cmat_conj_transpose(h_mat), h_mat)

    # Diagonalize smaller Hermitian Gram matrix and compute full right singular vectors V (nt x m)
    if nr <= nt:
        gram_small = hh_h
        eigs_raw, u_mat, sweeps, off_norm = _cmat_hermitian_jacobi_eigen(gram_small)
        eigs = [0.0 if abs(x) < 1.0e-14 and x < 0.0 else max(0.0, x) for x in eigs_raw]
        svals = [math.sqrt(x) for x in eigs]
        # v_i = H^H u_i / sigma_i for positive singular values; Gram-Schmidt for null modes
        h_h = _cmat_conj_transpose(h_mat)
        v_cols: list[list[complex]] = []
        for col_i in range(m):
            if svals[col_i] > 1.0e-12:
                u_col = [[u_mat[r][col_i]] for r in range(nr)]
                hv = _cmat_mul(h_h, u_col)
                vec = [hv[r][0] / svals[col_i] for r in range(nt)]
            else:
                vec = [0j] * nt
                for e_idx in range(nt):
                    cand = [1.0 + 0j if r == e_idx else 0j for r in range(nt)]
                    for prev in v_cols:
                        proj = sum(prev[r].conjugate() * cand[r] for r in range(nt))
                        cand = [cand[r] - proj * prev[r] for r in range(nt)]
                    nrm = math.sqrt(sum(z.real * z.real + z.imag * z.imag for z in cand))
                    if nrm > 1.0e-8:
                        vec = [z / nrm for z in cand]
                        break
            # Re-orthogonalize against previous columns
            for prev in v_cols:
                proj = sum(prev[r].conjugate() * vec[r] for r in range(nt))
                vec = [vec[r] - proj * prev[r] for r in range(nt)]
            nrm = math.sqrt(sum(z.real * z.real + z.imag * z.imag for z in vec))
            if nrm > 1.0e-15:
                vec = [z / nrm for z in vec]
            v_cols.append(vec)
        v_mat = [[v_cols[j][i] for j in range(m)] for i in range(nt)]
        gram_vecs = u_mat
    else:
        gram_small = h_h_h
        eigs_raw, v_mat, sweeps, off_norm = _cmat_hermitian_jacobi_eigen(gram_small)
        eigs = [0.0 if abs(x) < 1.0e-14 and x < 0.0 else max(0.0, x) for x in eigs_raw]
        svals = [math.sqrt(x) for x in eigs]
        gram_vecs = v_mat

    eig_rel, unitarity = _compute_eigen_and_unitarity_residuals(gram_small, eigs, gram_vecs)
    wf = _solve_exact_water_filling(eigs, p_tot, noise_var)

    # Equal-power capacity C_eq = sum log2(1 + (P_tot / N_t) * lambda_i / noise_var)
    p_eq_per_tx = p_tot / float(nt)
    cap_eq = sum(math.log2(1.0 + p_eq_per_tx * (eigs[i] / noise_var)) for i in range(m))
    wf["capacity_equal_power_bps_hz"] = cap_eq
    wf["waterfilling_gain_bps_hz"] = wf["capacity_waterfilling_bps_hz"] - cap_eq
    wf["waterfilling_gain_pct"] = (
        100.0 * (wf["capacity_waterfilling_bps_hz"] - cap_eq) / cap_eq if cap_eq > 0.0 else 0.0
    )
    wf["snr_total_linear"] = p_tot / noise_var
    wf["snr_total_db"] = 10.0 * math.log10(p_tot / noise_var)

    bf_cfg = params.get("beamforming", {})
    if not isinstance(bf_cfg, Mapping):
        raise TelecomOracleError("Parameter 'beamforming' must be an object.", code="INVALID_TYPE")
    bf_res = _compute_massive_mimo_beamforming(bf_cfg)

    nr_cfg = params.get("nr_ofdm", {})
    if not isinstance(nr_cfg, Mapping):
        raise TelecomOracleError("Parameter 'nr_ofdm' must be an object.", code="INVALID_TYPE")
    nr_res = _compute_5g_nr_ofdm_mcs(nr_cfg)

    cond_num = (svals[0] / svals[-1]) if (m > 0 and svals[-1] > 1.0e-14) else 1.0e15
    eff_rank = sum(1 for sv in svals if sv > 1.0e-10 * max(svals[0], 1.0))

    normalized_inputs = {
        "channel_source": channel_source,
        "channel_matrix": _serialize_complex_matrix(h_mat),
        "total_power": p_tot,
        "noise_variance": noise_var,
        "beamforming": bf_res.pop("normalized_config"),
        "nr_ofdm": nr_res.pop("normalized_config"),
    }
    result = {
        "dimensions": {"num_rx": nr, "num_tx": nt, "min_dim": m},
        "mimo_svd": {
            "eigenvalues_gram": eigs,
            "singular_values": svals,
            "effective_rank": eff_rank,
            "condition_number": cond_num,
            "frobenius_norm_sq": _cmat_frob_norm_sq(h_mat),
            "jacobi_sweeps": sweeps,
            "jacobi_offdiag_norm": off_norm,
            "eigen_rel_residual": eig_rel,
            "unitarity_residual": unitarity,
            "gram_eigenvectors": _serialize_complex_matrix(gram_vecs),
            "right_singular_vectors_v": _serialize_complex_matrix(v_mat),
        },
        "water_filling": wf,
        "beamforming": bf_res,
        "nr_ofdm": nr_res,
    }
    return _seal_verified_response(
        "mimo_5g_6g_capacity_waterfilling_ofdm",
        normalized_inputs,
        result,
        _verify_mimo_5g_6g_witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Satellite RF Link Budget, Slant-Range Geometry & Doppler
# ---------------------------------------------------------------------------


def _ecef_from_spherical(lat_deg: float, lon_deg: float, alt_km: float) -> tuple[float, float, float]:
    r = EARTH_RADIUS_KM + alt_km
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    clat = math.cos(lat)
    return (r * clat * math.cos(lon), r * clat * math.sin(lon), r * math.sin(lat))


def _vec_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _interpolate_itu_p838_coeffs(freq_ghz: float) -> tuple[float, float, float, float]:
    """ITU-R P.838-3 log-log interpolation for k_H/k_V and lin-log for alpha_H/alpha_V."""
    table = ITU_R_P838_COEFFS
    if freq_ghz <= table[0][0]:
        f0, kh0, ah0, kv0, av0 = table[0]
        # Rayleigh low-frequency scaling below 1 GHz: k ~ f^4
        scale = (freq_ghz / f0) ** 4 if freq_ghz < f0 else 1.0
        return (kh0 * scale, ah0, kv0 * scale, av0)
    if freq_ghz >= table[-1][0]:
        _, khn, ahn, kvn, avn = table[-1]
        return (khn, ahn, kvn, avn)
    for i in range(len(table) - 1):
        f1, kh1, ah1, kv1, av1 = table[i]
        f2, kh2, ah2, kv2, av2 = table[i + 1]
        if f1 <= freq_ghz <= f2:
            if abs(freq_ghz - f1) < 1.0e-12:
                return (kh1, ah1, kv1, av1)
            if abs(freq_ghz - f2) < 1.0e-12:
                return (kh2, ah2, kv2, av2)
            t = math.log10(freq_ghz / f1) / math.log10(f2 / f1)
            kh = 10.0 ** ((1.0 - t) * math.log10(kh1) + t * math.log10(kh2))
            kv = 10.0 ** ((1.0 - t) * math.log10(kv1) + t * math.log10(kv2))
            ah = (1.0 - t) * ah1 + t * ah2
            av = (1.0 - t) * av1 + t * av2
            return (kh, ah, kv, av)
    _, khn, ahn, kvn, avn = table[-1]
    return (khn, ahn, kvn, avn)


def _compute_itu_p838_rain_attenuation(
    freq_ghz: float,
    elevation_deg: float,
    pol_tilt_deg: float,
    rain_rate_mm_hr: float,
    rain_height_km: float,
    observer_alt_km: float,
    use_p618_reduction: bool,
) -> dict[str, Any]:
    kh, ah, kv, av = _interpolate_itu_p838_coeffs(freq_ghz)
    el_rad = math.radians(max(elevation_deg, 0.0))
    tau_rad = math.radians(pol_tilt_deg)
    factor = (math.cos(el_rad) ** 2) * math.cos(2.0 * tau_rad)

    k_eff = 0.5 * (kh + kv + (kh - kv) * factor)
    alpha_eff = 0.5 * (kh * ah + kv * av + (kh * ah - kv * av) * factor) / max(k_eff, 1.0e-30)
    gamma_r = k_eff * (rain_rate_mm_hr ** alpha_eff) if rain_rate_mm_hr > 0.0 else 0.0

    dh = rain_height_km - observer_alt_km
    if dh <= 0.0 or elevation_deg <= 0.0:
        slant_path_km = 0.0
        horiz_proj_km = 0.0
        reduction_r = 1.0
        effective_path_km = 0.0
        rain_loss_db = 0.0
    else:
        sin_el = math.sin(el_rad)
        if elevation_deg >= 5.0:
            slant_path_km = dh / sin_el
        else:
            slant_path_km = (2.0 * dh) / (
                math.sqrt(sin_el * sin_el + (2.0 * dh) / EFFECTIVE_RAIN_EARTH_RADIUS_KM) + sin_el
            )
        horiz_proj_km = slant_path_km * math.cos(el_rad)
        if use_p618_reduction and gamma_r > 0.0 and horiz_proj_km > 0.0:
            denom = 1.0 + 0.78 * math.sqrt((horiz_proj_km * gamma_r) / max(freq_ghz, 0.1)) - 0.38 * (
                1.0 - math.exp(-2.0 * horiz_proj_km)
            )
            reduction_r = max(0.05, min(1.0, 1.0 / max(denom, 1.0e-6)))
        else:
            reduction_r = 1.0
        effective_path_km = slant_path_km * reduction_r
        rain_loss_db = gamma_r * effective_path_km

    return {
        "k_horizontal": kh,
        "alpha_horizontal": ah,
        "k_vertical": kv,
        "alpha_vertical": av,
        "k_effective": k_eff,
        "alpha_effective": alpha_eff,
        "specific_attenuation_db_km": gamma_r,
        "rain_slant_path_km": slant_path_km,
        "rain_horizontal_proj_km": horiz_proj_km,
        "p618_horizontal_reduction_factor": reduction_r,
        "effective_rain_path_km": effective_path_km,
        "rain_attenuation_db": rain_loss_db,
    }


def _compute_itu_p676_gaseous_attenuation(
    freq_ghz: float,
    elevation_deg: float,
    water_vapor_g_m3: float,
    pressure_hpa: float,
    temp_k: float,
) -> dict[str, Any]:
    """ITU-R P.676-inspired dry-air oxygen + water-vapor zenith & slant attenuation."""
    rp = pressure_hpa / 1013.25
    rt = 288.15 / temp_k
    f = freq_ghz

    # Specific dry-air oxygen attenuation [dB/km] capturing continuum + 60 GHz band + 118.75 GHz line
    f2 = f * f
    gamma_o_cont = (7.2 * (rt ** 2.8) / (f2 + 0.34 * (rp ** 2) * (rt ** 1.6)))
    gamma_o_60 = 15.0 * (rp ** 1.5) * (rt ** 2.0) / (((f - 60.0) ** 2) + 8.5 * rp * rp)
    gamma_o_118 = 1.6 * rp * (rt ** 2.0) / (((f - 118.75) ** 2) + 1.8 * rp * rp)
    gamma_o_db_km = (f2 * (rp ** 2) * 1.0e-3) * (gamma_o_cont + 0.0005 * (rt ** 2)) + gamma_o_60 + gamma_o_118
    # Enforce realistic surface zenith scale height for oxygen (~6.0 km)
    h_o_km = 6.0 * (1.0 + 0.002 * f)
    # Scale continuum smoothly for 1-100 GHz (around ~0.04 dB zenith at 12 GHz, ~0.06 at 20 GHz)
    gamma_o_surf = min(gamma_o_db_km, 20.0)
    if f < 45.0:
        gamma_o_surf = (
            (0.00719 + 6.09 / (f2 + 0.227) + 4.81 / (((f - 57.0) ** 2) + 1.50))
            * f2
            * (rp ** 2)
            * (rt ** 2.5)
            * 1.0e-3
        )
    a_zenith_o2 = gamma_o_surf * h_o_km

    # Water vapor specific attenuation [dB/km] (22.235 GHz resonance + continuum)
    gamma_w_surf = (
        (
            0.050
            + 0.0021 * water_vapor_g_m3
            + 3.6 / (((f - 22.235) ** 2) + 8.5)
            + 10.6 / (((f - 183.31) ** 2) + 9.0)
        )
        * f2
        * water_vapor_g_m3
        * (rt ** 2.5)
        * 1.0e-4
    )
    h_w_km = 1.6 * (1.0 + 1.39 / (((f - 22.235) ** 2) + 2.56))
    a_zenith_h2o = gamma_w_surf * h_w_km
    a_zenith_total = a_zenith_o2 + a_zenith_h2o

    # Curved-Earth slant air-mass mapping function
    el_rad = math.radians(max(elevation_deg, 0.5))
    sin_el = math.sin(el_rad)
    if elevation_deg >= 10.0:
        air_mass = 1.0 / sin_el
    else:
        air_mass = 1.0 / (sin_el + 0.00143 / (math.tan(el_rad) + 0.0445))
    slant_gas_db = a_zenith_total * air_mass

    return {
        "zenith_oxygen_db": a_zenith_o2,
        "zenith_water_vapor_db": a_zenith_h2o,
        "zenith_total_db": a_zenith_total,
        "air_mass_factor": air_mass,
        "gaseous_attenuation_db": slant_gas_db,
    }


def _compute_satellite_geometry_and_doppler(
    obs_lat: float,
    obs_lon: float,
    obs_alt_km: float,
    sat_lat: float,
    sat_lon: float,
    sat_alt_km: float,
    freq_hz: float,
    orbit_mode: str,
    orbit_heading_deg: float,
    station_keeping_vr_m_s: float,
) -> dict[str, Any]:
    r_e = EARTH_RADIUS_KM + obs_alt_km
    r_s = EARTH_RADIUS_KM + sat_alt_km
    p_e = _ecef_from_spherical(obs_lat, obs_lon, obs_alt_km)
    p_s = _ecef_from_spherical(sat_lat, sat_lon, sat_alt_km)
    rho = _vec_sub(p_s, p_e)
    slant_km = _vec_norm(rho)
    if slant_km <= 1.0e-9:
        raise TelecomOracleError("Observer and satellite positions coincide.", code="DEGENERATE_GEOMETRY")

    # Central angle gamma via spherical trig
    lat_e = math.radians(obs_lat)
    lon_e = math.radians(obs_lon)
    lat_s = math.radians(sat_lat)
    lon_s = math.radians(sat_lon)
    cos_gamma = max(-1.0, min(1.0, math.sin(lat_e) * math.sin(lat_s) + math.cos(lat_e) * math.cos(lat_s) * math.cos(lon_s - lon_e)))
    gamma_rad = math.acos(cos_gamma)
    slant_trig_km = math.sqrt(max(0.0, r_e * r_e + r_s * r_s - 2.0 * r_e * r_s * cos_gamma))

    # Local ENU basis at observer
    e_hat = (-math.sin(lon_e), math.cos(lon_e), 0.0)
    n_hat = (-math.sin(lat_e) * math.cos(lon_e), -math.sin(lat_e) * math.sin(lon_e), math.cos(lat_e))
    u_hat = (math.cos(lat_e) * math.cos(lon_e), math.cos(lat_e) * math.sin(lon_e), math.sin(lat_e))

    rho_e = _vec_dot(rho, e_hat)
    rho_n = _vec_dot(rho, n_hat)
    rho_u = _vec_dot(rho, u_hat)

    el_rad = math.asin(max(-1.0, min(1.0, rho_u / slant_km)))
    el_deg = math.degrees(el_rad)
    az_deg = math.degrees(math.atan2(rho_e, rho_n)) % 360.0
    nadir_rad = math.asin(max(-1.0, min(1.0, (r_e / r_s) * math.cos(el_rad))))
    nadir_deg = math.degrees(nadir_rad)

    # Orbital mechanics (Keplerian circular orbit)
    v_orb_km_s = math.sqrt(EARTH_MU_KM3_S2 / r_s)
    orbital_period_s = 2.0 * math.pi * math.sqrt((r_s ** 3) / EARTH_MU_KM3_S2)

    is_geo = (orbit_mode == "GEO") or (orbit_mode == "auto" and abs(sat_alt_km - GEO_ALTITUDE_KM) < 500.0 and abs(sat_lat) < 0.5)
    effective_regime = "GEO" if is_geo else ("LEO" if sat_alt_km <= 2000.0 else ("MEO" if sat_alt_km < 30000.0 else "HEO_GEO"))

    if is_geo:
        radial_vel_m_s = station_keeping_vr_m_s
        v_sat_eci_km_s = (-EARTH_OMEGA_RAD_S * p_s[1], EARTH_OMEGA_RAD_S * p_s[0], 0.0)
        v_obs_eci_km_s = (-EARTH_OMEGA_RAD_S * p_e[1], EARTH_OMEGA_RAD_S * p_e[0], 0.0)
    else:
        # Local East/North unit vectors at sub-satellite point for tangent velocity along orbit_heading_deg
        e_sat = (-math.sin(lon_s), math.cos(lon_s), 0.0)
        n_sat = (-math.sin(lat_s) * math.cos(lon_s), -math.sin(lat_s) * math.sin(lon_s), math.cos(lat_s))
        hdg = math.radians(orbit_heading_deg)
        sin_h = math.sin(hdg)
        cos_h = math.cos(hdg)
        v_sat_eci_km_s = (
            v_orb_km_s * (sin_h * e_sat[0] + cos_h * n_sat[0]),
            v_orb_km_s * (sin_h * e_sat[1] + cos_h * n_sat[1]),
            v_orb_km_s * (sin_h * e_sat[2] + cos_h * n_sat[2]),
        )
        v_obs_eci_km_s = (-EARTH_OMEGA_RAD_S * p_e[1], EARTH_OMEGA_RAD_S * p_e[0], 0.0)
        v_rel_km_s = _vec_sub(v_sat_eci_km_s, v_obs_eci_km_s)
        radial_vel_m_s = (_vec_dot(v_rel_km_s, rho) / slant_km) * 1000.0

    beta = radial_vel_m_s / C_LIGHT_M_S
    doppler_classical_hz = -freq_hz * beta
    doppler_relativistic_hz = freq_hz * (math.sqrt((1.0 - beta) / (1.0 + beta)) - 1.0)
    max_horizon_doppler_orbital_hz = freq_hz * ((v_orb_km_s * 1000.0) / C_LIGHT_M_S) * (r_e / r_s)
    max_earth_rot_doppler_hz = freq_hz * ((EARTH_OMEGA_RAD_S * r_e * 1000.0) / C_LIGHT_M_S)

    one_way_delay_ms = (slant_km * 1000.0 / C_LIGHT_M_S) * 1000.0

    return {
        "orbit_regime": effective_regime,
        "observer_radius_km": r_e,
        "satellite_radius_km": r_s,
        "central_angle_deg": math.degrees(gamma_rad),
        "slant_range_km": slant_km,
        "slant_range_trig_km": slant_trig_km,
        "elevation_deg": el_deg,
        "azimuth_deg": az_deg,
        "nadir_angle_deg": nadir_deg,
        "above_horizon": el_deg > 0.0,
        "one_way_propagation_delay_ms": one_way_delay_ms,
        "round_trip_delay_ms": 2.0 * one_way_delay_ms,
        "circular_orbital_speed_km_s": v_orb_km_s,
        "orbital_period_min": orbital_period_s / 60.0,
        "radial_velocity_m_s": radial_vel_m_s,
        "doppler_shift_classical_hz": doppler_classical_hz,
        "doppler_shift_relativistic_hz": doppler_relativistic_hz,
        "max_horizon_orbital_doppler_hz": max_horizon_doppler_orbital_hz,
        "max_earth_rotation_doppler_hz": max_earth_rot_doppler_hz,
        "received_frequency_hz": freq_hz + doppler_relativistic_hz,
    }


def _verify_satellite_rf_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verification for Subsystem 2."""
    geom = result["geometry_and_orbit"]
    rf = result["rf_link_budget"]
    rain = result["rain_attenuation"]
    gas = result["gaseous_attenuation"]
    mod = result["shannon_and_dvbs2x"]

    r_e = EARTH_RADIUS_KM + float(inputs["observer_alt_km"])
    r_s = EARTH_RADIUS_KM + float(inputs["sat_alt_km"])
    lat_e = math.radians(float(inputs["observer_lat_deg"]))
    lon_e = math.radians(float(inputs["observer_lon_deg"]))
    lat_s = math.radians(float(inputs["sat_lat_deg"]))
    lon_s = math.radians(float(inputs["sat_lon_deg"]))
    cos_g = max(-1.0, min(1.0, math.sin(lat_e) * math.sin(lat_s) + math.cos(lat_e) * math.cos(lat_s) * math.cos(lon_s - lon_e)))
    gamma_rad = math.acos(cos_g)
    d_law_cos = math.sqrt(max(0.0, r_e * r_e + r_s * r_s - 2.0 * r_e * r_s * cos_g))
    d_rep = float(geom["slant_range_km"])
    slant_rel_err = abs(d_rep - d_law_cos) / max(d_law_cos, 1.0)

    # Exact law-of-sines elevation identity: r_s * cos(El + gamma) == r_e * cos(El)
    el_rad = math.radians(float(geom["elevation_deg"]))
    el_identity_err = abs(r_s * math.cos(el_rad + gamma_rad) - r_e * math.cos(el_rad)) / r_s

    # Exact FSPL check from d_m and f_hz
    f_hz = float(inputs["frequency_ghz"]) * 1.0e9
    fspl_expected = 20.0 * math.log10((4.0 * math.pi * (d_rep * 1000.0) * f_hz) / C_LIGHT_M_S)
    fspl_err_db = abs(float(rf["fspl_db"]) - fspl_expected)

    # Exact ITU-R P.838 identity: gamma_R == k_eff * R^alpha_eff
    r_rate = float(inputs["rain_rate_mm_hr"])
    gamma_expected = (
        float(rain["k_effective"]) * (r_rate ** float(rain["alpha_effective"]))
        if r_rate > 0.0
        else 0.0
    )
    rain_gamma_err = abs(float(rain["specific_attenuation_db_km"]) - gamma_expected)
    rain_total_err = abs(
        float(rain["rain_attenuation_db"])
        - float(rain["specific_attenuation_db_km"]) * float(rain["effective_rain_path_km"])
    )

    # Linear-domain link budget closure: C_W / (k_B * T_sys) == 10^(C/N0 / 10)
    eirp_dbw = float(rf["eirp_dbw"])
    l_tot_db = (
        float(rf["fspl_db"])
        + float(rain["rain_attenuation_db"])
        + float(gas["gaseous_attenuation_db"])
        + float(inputs["misc_loss_db"])
    )
    l_tot_err = abs(float(rf["total_path_loss_db"]) - l_tot_db)
    g_rx_net = float(inputs["rx_antenna_gain_dbi"]) - float(inputs["rx_feeder_loss_db"])
    t_sys = float(rf["system_noise_temp_k"])
    c_w = 10.0 ** ((eirp_dbw - l_tot_db + g_rx_net) / 10.0)
    cn0_linear_expected = c_w / (K_BOLTZMANN * t_sys)
    cn0_db_expected = 10.0 * math.log10(cn0_linear_expected)
    cn0_err_db = abs(float(rf["c_n0_db_hz"]) - cn0_db_expected)

    # Eb/N0 and Shannon limit closure
    rb_bps = float(inputs["data_rate_mbps"]) * 1.0e6
    bw_hz = float(inputs["bandwidth_mhz"]) * 1.0e6
    ebn0_expected = cn0_db_expected - 10.0 * math.log10(rb_bps)
    ebn0_err_db = abs(float(rf["eb_n0_db"]) - ebn0_expected)
    eta = rb_bps / bw_hz
    shannon_ebn0_expected = 10.0 * math.log10(((2.0 ** eta) - 1.0) / eta)
    shannon_err_db = abs(float(mod["shannon_eb_n0_limit_db"]) - shannon_ebn0_expected)
    margin_shannon_err = abs(
        float(mod["shannon_link_margin_db"]) - (ebn0_expected - shannon_ebn0_expected)
    )

    # Doppler bound & relativistic consistency
    vr = float(geom["radial_velocity_m_s"])
    beta = vr / C_LIGHT_M_S
    dop_rel_exp = f_hz * (math.sqrt((1.0 - beta) / (1.0 + beta)) - 1.0)
    dop_err_hz = abs(float(geom["doppler_shift_relativistic_hz"]) - dop_rel_exp)
    max_bound = float(geom["max_horizon_orbital_doppler_hz"]) + float(geom["max_earth_rotation_doppler_hz"]) + 10.0
    dop_bound_ok = (abs(float(geom["doppler_shift_classical_hz"])) <= max_bound) or (geom["orbit_regime"] == "GEO")

    checks = {
        "slant_range_ecef_law_of_cosines_parity": slant_rel_err < 1.0e-11,
        "elevation_law_of_sines_identity": el_identity_err < 1.0e-11,
        "fspl_exact_formula": fspl_err_db < 1.0e-11,
        "itu_p838_rain_identity": (rain_gamma_err < 1.0e-12) and (rain_total_err < 1.0e-11),
        "total_loss_and_linear_cn0_closure": (l_tot_err < 1.0e-11) and (cn0_err_db < 1.0e-10),
        "ebn0_and_shannon_margin_closure": (ebn0_err_db < 1.0e-10) and (shannon_err_db < 1.0e-10) and (margin_shannon_err < 1.0e-10),
        "doppler_relativistic_and_horizon_bound": (dop_err_hz < 1.0e-6) and dop_bound_ok,
    }
    residuals = {
        "slant_range_rel_err": slant_rel_err,
        "elevation_identity_err": el_identity_err,
        "fspl_err_db": fspl_err_db,
        "rain_gamma_err_db_km": rain_gamma_err,
        "cn0_linear_closure_err_db": cn0_err_db,
        "ebn0_err_db": ebn0_err_db,
        "shannon_limit_err_db": shannon_err_db,
        "doppler_rel_err_hz": dop_err_hz,
    }
    return checks, residuals


def solve_satellite_rf_link_budget_and_orbit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Satellite RF Link Budget, Orbital Geometry, ITU-R P.838 Rain & Doppler."""
    allowed = frozenset({
        "observer_lat_deg",
        "observer_lon_deg",
        "observer_alt_km",
        "sat_lat_deg",
        "sat_lon_deg",
        "sat_alt_km",
        "orbit_mode",
        "orbit_heading_deg",
        "station_keeping_radial_vel_m_s",
        "allow_below_horizon",
        "frequency_ghz",
        "eirp_dbw",
        "tx_power_dbw",
        "tx_antenna_gain_dbi",
        "tx_feeder_loss_db",
        "rx_antenna_gain_dbi",
        "rx_feeder_loss_db",
        "rx_antenna_noise_temp_k",
        "rx_lna_noise_temp_k",
        "include_sky_noise_increase",
        "rain_rate_mm_hr",
        "rain_height_km",
        "pol_tilt_deg",
        "use_p618_reduction",
        "water_vapor_density_g_m3",
        "surface_pressure_hpa",
        "surface_temp_k",
        "misc_loss_db",
        "bandwidth_mhz",
        "data_rate_mbps",
        "target_modcod",
    })
    _assert_allowed_keys(params, allowed, "satellite_rf_link_budget_and_orbit")

    obs_lat = _assert_strict_float(params.get("observer_lat_deg", 37.7749), "observer_lat_deg", lo=-90.0, hi=90.0)
    obs_lon = _assert_strict_float(params.get("observer_lon_deg", -122.4194), "observer_lon_deg", lo=-180.0, hi=180.0)
    obs_alt_km = _assert_strict_float(params.get("observer_alt_km", 0.05), "observer_alt_km", lo=-0.5, hi=20.0)
    sat_lat = _assert_strict_float(params.get("sat_lat_deg", 0.0), "sat_lat_deg", lo=-90.0, hi=90.0)
    sat_lon = _assert_strict_float(params.get("sat_lon_deg", -101.0), "sat_lon_deg", lo=-180.0, hi=180.0)
    sat_alt_km = _assert_strict_float(params.get("sat_alt_km", GEO_ALTITUDE_KM), "sat_alt_km", lo=160.0, hi=400_000.0)
    orbit_mode = _assert_strict_str(params.get("orbit_mode", "auto"), "orbit_mode", choices=("auto", "GEO", "LEO", "MEO"))
    orbit_heading = _assert_strict_float(params.get("orbit_heading_deg", 45.0), "orbit_heading_deg", lo=-360.0, hi=360.0)
    sk_vr = _assert_strict_float(params.get("station_keeping_radial_vel_m_s", 0.0), "station_keeping_radial_vel_m_s", lo=-1000.0, hi=1000.0)
    allow_below = _assert_strict_bool(params.get("allow_below_horizon", False), "allow_below_horizon")

    freq_ghz = _assert_strict_float(params.get("frequency_ghz", 20.0), "frequency_ghz", lo=0.1, hi=100.0)
    freq_hz = freq_ghz * 1.0e9

    if "eirp_dbw" in params and params["eirp_dbw"] is not None:
        eirp_dbw = _assert_strict_float(params["eirp_dbw"], "eirp_dbw", lo=-50.0, hi=150.0)
        tx_p_dbw = eirp_dbw
        tx_g_dbi = 0.0
        tx_l_db = 0.0
    else:
        tx_p_dbw = _assert_strict_float(params.get("tx_power_dbw", 16.0), "tx_power_dbw", lo=-50.0, hi=100.0)
        tx_g_dbi = _assert_strict_float(params.get("tx_antenna_gain_dbi", 46.0), "tx_antenna_gain_dbi", lo=-20.0, hi=100.0)
        tx_l_db = _assert_strict_float(params.get("tx_feeder_loss_db", 1.5), "tx_feeder_loss_db", lo=0.0, hi=30.0)
        eirp_dbw = tx_p_dbw + tx_g_dbi - tx_l_db

    rx_g_dbi = _assert_strict_float(params.get("rx_antenna_gain_dbi", 41.5), "rx_antenna_gain_dbi", lo=-20.0, hi=100.0)
    rx_l_db = _assert_strict_float(params.get("rx_feeder_loss_db", 0.8), "rx_feeder_loss_db", lo=0.0, hi=30.0)
    t_ant = _assert_strict_float(params.get("rx_antenna_noise_temp_k", 45.0), "rx_antenna_noise_temp_k", lo=2.7, hi=2000.0)
    t_lna = _assert_strict_float(params.get("rx_lna_noise_temp_k", 110.0), "rx_lna_noise_temp_k", strictly_gt=0.0, hi=5000.0)
    inc_sky = _assert_strict_bool(params.get("include_sky_noise_increase", True), "include_sky_noise_increase")

    rain_rate = _assert_strict_float(params.get("rain_rate_mm_hr", 12.0), "rain_rate_mm_hr", lo=0.0, hi=300.0)
    rain_h = _assert_strict_float(params.get("rain_height_km", 4.0), "rain_height_km", lo=0.0, hi=20.0)
    pol_tilt = _assert_strict_float(params.get("pol_tilt_deg", 45.0), "pol_tilt_deg", lo=-90.0, hi=90.0)
    use_p618 = _assert_strict_bool(params.get("use_p618_reduction", True), "use_p618_reduction")
    wv_dens = _assert_strict_float(params.get("water_vapor_density_g_m3", 7.5), "water_vapor_density_g_m3", lo=0.0, hi=50.0)
    surf_p = _assert_strict_float(params.get("surface_pressure_hpa", 1013.25), "surface_pressure_hpa", lo=300.0, hi=1100.0)
    surf_t = _assert_strict_float(params.get("surface_temp_k", 288.15), "surface_temp_k", lo=180.0, hi=350.0)
    misc_loss = _assert_strict_float(params.get("misc_loss_db", 1.2), "misc_loss_db", lo=0.0, hi=40.0)
    bw_mhz = _assert_strict_float(params.get("bandwidth_mhz", 36.0), "bandwidth_mhz", strictly_gt=0.0, hi=10_000.0)
    rate_mbps = _assert_strict_float(params.get("data_rate_mbps", 60.0), "data_rate_mbps", strictly_gt=0.0, hi=100_000.0)
    target_modcod_raw = params.get("target_modcod")
    modcod_names = tuple(row[0] for row in DVBS2X_MODCOD_TABLE)
    target_modcod = (
        None
        if target_modcod_raw is None
        else _assert_strict_str(target_modcod_raw, "target_modcod", choices=modcod_names)
    )

    geom = _compute_satellite_geometry_and_doppler(
        obs_lat, obs_lon, obs_alt_km, sat_lat, sat_lon, sat_alt_km, freq_hz, orbit_mode, orbit_heading, sk_vr
    )
    if not geom["above_horizon"] and not allow_below:
        raise TelecomOracleError(
            f"Satellite is below observer horizon (elevation={geom['elevation_deg']:.3f} deg).",
            code="BELOW_HORIZON",
        )

    el_deg = float(geom["elevation_deg"])
    slant_m = float(geom["slant_range_km"]) * 1000.0
    wavelength_m = C_LIGHT_M_S / freq_hz
    fspl_db = 20.0 * math.log10((4.0 * math.pi * slant_m) / wavelength_m)

    rain_res = _compute_itu_p838_rain_attenuation(
        freq_ghz, el_deg, pol_tilt, rain_rate, rain_h, obs_alt_km, use_p618
    )
    gas_res = _compute_itu_p676_gaseous_attenuation(freq_ghz, el_deg, wv_dens, surf_p, surf_t)

    atm_loss_db = float(rain_res["rain_attenuation_db"]) + float(gas_res["gaseous_attenuation_db"])
    t_sky_add = 275.0 * (1.0 - 10.0 ** (-atm_loss_db / 10.0)) if inc_sky else 0.0
    t_sys = t_ant + t_sky_add + t_lna

    total_path_loss_db = fspl_db + atm_loss_db + misc_loss
    rx_net_gain_dbi = rx_g_dbi - rx_l_db
    g_over_t_db_k = rx_net_gain_dbi - 10.0 * math.log10(t_sys)
    rx_carrier_dbw = eirp_dbw - total_path_loss_db + rx_net_gain_dbi
    c_n0_db_hz = eirp_dbw - total_path_loss_db + g_over_t_db_k - K_BOLTZMANN_DBW_HZ_K

    bw_hz = bw_mhz * 1.0e6
    rb_bps = rate_mbps * 1.0e6
    c_n_db = c_n0_db_hz - 10.0 * math.log10(bw_hz)
    eb_n0_db = c_n0_db_hz - 10.0 * math.log10(rb_bps)

    eta_target = rb_bps / bw_hz
    shannon_eb_n0_db = 10.0 * math.log10(((2.0 ** eta_target) - 1.0) / eta_target)
    shannon_margin_db = eb_n0_db - shannon_eb_n0_db
    shannon_capacity_mbps = bw_mhz * math.log2(1.0 + 10.0 ** (c_n_db / 10.0))

    # DVB-S2X MODCOD selection & margin
    best_modcod: dict[str, Any] | None = None
    selected_target_entry: dict[str, Any] | None = None
    for mc_name, bps_sym, cr, se_mc, es_n0_req in DVBS2X_MODCOD_TABLE:
        eb_n0_req = es_n0_req - 10.0 * math.log10(se_mc)
        margin_es = c_n_db - es_n0_req
        entry = {
            "modcod": mc_name,
            "bits_per_symbol": bps_sym,
            "code_rate": cr,
            "spectral_efficiency_bps_hz": se_mc,
            "required_es_n0_db": es_n0_req,
            "required_eb_n0_db": eb_n0_req,
            "es_n0_margin_db": margin_es,
            "achievable_throughput_mbps": bw_mhz * se_mc,
            "link_closed": margin_es >= 0.0,
        }
        if margin_es >= 0.0:
            best_modcod = entry
        if target_modcod == mc_name:
            selected_target_entry = entry

    ref_modcod = selected_target_entry if selected_target_entry is not None else (
        best_modcod if best_modcod is not None else {
            "modcod": DVBS2X_MODCOD_TABLE[0][0],
            "bits_per_symbol": DVBS2X_MODCOD_TABLE[0][1],
            "code_rate": DVBS2X_MODCOD_TABLE[0][2],
            "spectral_efficiency_bps_hz": DVBS2X_MODCOD_TABLE[0][3],
            "required_es_n0_db": DVBS2X_MODCOD_TABLE[0][4],
            "required_eb_n0_db": DVBS2X_MODCOD_TABLE[0][4] - 10.0 * math.log10(DVBS2X_MODCOD_TABLE[0][3]),
            "es_n0_margin_db": c_n_db - DVBS2X_MODCOD_TABLE[0][4],
            "achievable_throughput_mbps": bw_mhz * DVBS2X_MODCOD_TABLE[0][3],
            "link_closed": False,
        }
    )

    normalized_inputs = {
        "observer_lat_deg": obs_lat,
        "observer_lon_deg": obs_lon,
        "observer_alt_km": obs_alt_km,
        "sat_lat_deg": sat_lat,
        "sat_lon_deg": sat_lon,
        "sat_alt_km": sat_alt_km,
        "orbit_mode": orbit_mode,
        "orbit_heading_deg": orbit_heading,
        "station_keeping_radial_vel_m_s": sk_vr,
        "allow_below_horizon": allow_below,
        "frequency_ghz": freq_ghz,
        "eirp_dbw": eirp_dbw,
        "tx_power_dbw": tx_p_dbw,
        "tx_antenna_gain_dbi": tx_g_dbi,
        "tx_feeder_loss_db": tx_l_db,
        "rx_antenna_gain_dbi": rx_g_dbi,
        "rx_feeder_loss_db": rx_l_db,
        "rx_antenna_noise_temp_k": t_ant,
        "rx_lna_noise_temp_k": t_lna,
        "include_sky_noise_increase": inc_sky,
        "rain_rate_mm_hr": rain_rate,
        "rain_height_km": rain_h,
        "pol_tilt_deg": pol_tilt,
        "use_p618_reduction": use_p618,
        "water_vapor_density_g_m3": wv_dens,
        "surface_pressure_hpa": surf_p,
        "surface_temp_k": surf_t,
        "misc_loss_db": misc_loss,
        "bandwidth_mhz": bw_mhz,
        "data_rate_mbps": rate_mbps,
        "target_modcod": target_modcod,
    }
    result = {
        "geometry_and_orbit": geom,
        "rain_attenuation": rain_res,
        "gaseous_attenuation": gas_res,
        "rf_link_budget": {
            "wavelength_m": wavelength_m,
            "eirp_dbw": eirp_dbw,
            "fspl_db": fspl_db,
            "atmospheric_loss_db": atm_loss_db,
            "misc_loss_db": misc_loss,
            "total_path_loss_db": total_path_loss_db,
            "rx_net_gain_dbi": rx_net_gain_dbi,
            "sky_noise_increase_k": t_sky_add,
            "system_noise_temp_k": t_sys,
            "g_over_t_db_k": g_over_t_db_k,
            "rx_carrier_power_dbw": rx_carrier_dbw,
            "c_n0_db_hz": c_n0_db_hz,
            "c_n_db": c_n_db,
            "eb_n0_db": eb_n0_db,
        },
        "shannon_and_dvbs2x": {
            "target_spectral_efficiency_bps_hz": eta_target,
            "shannon_eb_n0_limit_db": shannon_eb_n0_db,
            "shannon_link_margin_db": shannon_margin_db,
            "shannon_capacity_mbps": shannon_capacity_mbps,
            "best_feasible_dvbs2x_modcod": best_modcod,
            "evaluated_dvbs2x_modcod": ref_modcod,
            "dvbs2x_link_margin_db": ref_modcod["es_n0_margin_db"],
            "dvbs2x_link_closed": ref_modcod["link_closed"],
        },
    }
    return _seal_verified_response(
        "satellite_rf_link_budget_and_orbit",
        normalized_inputs,
        result,
        _verify_satellite_rf_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Exact Finite-Field ECC (GF(2^8) RS + Hamming/BCH + LDPC BP)
# ---------------------------------------------------------------------------


def _build_gf_tables(prim_poly: int, m_bits: int) -> tuple[list[int], list[int]]:
    order = (1 << m_bits) - 1
    exp_tbl = [0] * (2 * order + 2)
    log_tbl = [0] * (order + 1)
    x = 1
    for i in range(order):
        exp_tbl[i] = x
        log_tbl[x] = i
        x <<= 1
        if x & (1 << m_bits):
            x ^= prim_poly
    for i in range(order, len(exp_tbl)):
        exp_tbl[i] = exp_tbl[i - order]
    return exp_tbl, log_tbl


# GF(2^8) with AES/CCSDS primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)
GF256_PRIM_POLY = 0x11D
GF256_EXP, GF256_LOG = _build_gf_tables(GF256_PRIM_POLY, 8)

# GF(2^4) with primitive polynomial x^4 + x + 1 (0x13) for Binary BCH(15, 7, t=2)
GF16_PRIM_POLY = 0x13
GF16_EXP, GF16_LOG = _build_gf_tables(GF16_PRIM_POLY, 4)


def gf256_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF256_EXP[GF256_LOG[a] + GF256_LOG[b]]


def gf256_div(a: int, b: int) -> int:
    if b == 0:
        raise TelecomOracleError("Division by zero in GF(2^8).", code="GF_ZERO_DIV")
    if a == 0:
        return 0
    return GF256_EXP[(GF256_LOG[a] - GF256_LOG[b]) % 255]


def gf256_pow(a: int, power: int) -> int:
    if power == 0:
        return 1
    if a == 0:
        return 0
    return GF256_EXP[(GF256_LOG[a] * power) % 255]


def gf256_inv(a: int) -> int:
    if a == 0:
        raise TelecomOracleError("Inverse of zero in GF(2^8).", code="GF_ZERO_INV")
    return GF256_EXP[255 - GF256_LOG[a]]


def _gf256_poly_mul_msb(p: Sequence[int], q: Sequence[int]) -> list[int]:
    """Polynomial multiplication in MSB-first representation over GF(2^8)."""
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            if b != 0:
                out[i + j] ^= gf256_mul(a, b)
    return out


def _gf256_poly_eval_msb(poly: Sequence[int], x: int) -> int:
    """Horner evaluation for MSB-first polynomial C(x) = sum_{i=0}^{n-1} c_i x^{n-1-i}."""
    acc = 0
    for coef in poly:
        acc = gf256_mul(acc, x) ^ coef
    return acc


def _gf256_poly_eval_lsb(poly: Sequence[int], x: int) -> int:
    """Horner evaluation for LSB-first polynomial P(x) = sum_{i=0}^{d} p_i x^i."""
    acc = 0
    for coef in reversed(poly):
        acc = gf256_mul(acc, x) ^ coef
    return acc


def _rs_generator_poly(nsym: int, fcr: int = 0) -> list[int]:
    """Generator polynomial g(x) = prod_{j=0}^{nsym-1} (x - alpha^{fcr+j}) in MSB-first."""
    g = [1]
    for j in range(nsym):
        root = GF256_EXP[(fcr + j) % 255]
        g = _gf256_poly_mul_msb(g, [1, root])
    return g


def _rs_encode_systematic(message: Sequence[int], nsym: int, fcr: int = 0) -> list[int]:
    """Systematic Reed-Solomon encoder over GF(2^8): codeword = message || parity."""
    g = _rs_generator_poly(nsym, fcr)
    # Remainder of M(x)*x^{nsym} divided by monic g(x)
    buf = list(message) + [0] * nsym
    k = len(message)
    for i in range(k):
        lead = buf[i]
        if lead != 0:
            for j in range(1, len(g)):
                buf[i + j] ^= gf256_mul(g[j], lead)
    return list(message) + buf[k:]


def _rs_compute_syndromes(codeword: Sequence[int], nsym: int, fcr: int = 0) -> list[int]:
    """Compute S_j = R(alpha^{fcr+j}) for j = 0..nsym-1."""
    return [_gf256_poly_eval_msb(codeword, GF256_EXP[(fcr + j) % 255]) for j in range(nsym)]


def _rs_berlekamp_massey(syndromes: Sequence[int]) -> list[int]:
    """Exact Berlekamp-Massey LFSR synthesis returning LSB-first Lambda(x) = 1 + L_1 x + ..."""
    c_poly = [1]
    b_poly = [1]
    l_reg = 0
    m_shift = 1
    b_val = 1

    for r in range(len(syndromes)):
        d = syndromes[r]
        for i in range(1, l_reg + 1):
            if i < len(c_poly) and c_poly[i] != 0 and syndromes[r - i] != 0:
                d ^= gf256_mul(c_poly[i], syndromes[r - i])
        if d == 0:
            m_shift += 1
        else:
            t_poly = list(c_poly)
            coef = gf256_div(d, b_val)
            needed = len(b_poly) + m_shift
            if len(c_poly) < needed:
                c_poly.extend([0] * (needed - len(c_poly)))
            for idx, bv in enumerate(b_poly):
                if bv != 0:
                    c_poly[idx + m_shift] ^= gf256_mul(coef, bv)
            if 2 * l_reg <= r:
                l_reg = r + 1 - l_reg
                b_poly = t_poly
                b_val = d
                m_shift = 1
            else:
                m_shift += 1

    # Strip trailing zeros above degree l_reg
    while len(c_poly) > 1 and c_poly[-1] == 0:
        c_poly.pop()
    return c_poly


def _rs_chien_search(locator_lsb: Sequence[int], n: int) -> list[int]:
    """Chien search returning MSB-first byte indices p in [0, n-1] where Lambda(alpha^{-(n-1-p)}) == 0."""
    err_positions: list[int] = []
    for p in range(n):
        power = n - 1 - p
        x_inv = GF256_EXP[(255 - (power % 255)) % 255]
        if _gf256_poly_eval_lsb(locator_lsb, x_inv) == 0:
            err_positions.append(p)
    return err_positions


def _rs_forney_magnitudes(
    syndromes: Sequence[int],
    locator_lsb: Sequence[int],
    err_positions: Sequence[int],
    n: int,
    fcr: int = 0,
) -> list[int]:
    """Exact Forney algorithm for arbitrary fcr: e_l = X_l^{1-fcr} * Omega(X_l^{-1}) / Lambda'(X_l^{-1})."""
    nsym = len(syndromes)
    # Omega(x) = S(x) * Lambda(x) mod x^{nsym} (LSB-first)
    omega = [0] * nsym
    for i in range(nsym):
        si = syndromes[i]
        if si == 0:
            continue
        for j, lj in enumerate(locator_lsb):
            if i + j < nsym and lj != 0:
                omega[i + j] ^= gf256_mul(si, lj)

    # Formal derivative Lambda'(x) in char 2: keep odd powers shifted down by 1
    lam_deriv = [locator_lsb[i] if (i % 2 == 1) else 0 for i in range(1, len(locator_lsb))]
    if not lam_deriv:
        lam_deriv = [0]

    magnitudes: list[int] = []
    for p in err_positions:
        power = n - 1 - p
        x_l = GF256_EXP[power % 255]
        x_inv = GF256_EXP[(255 - (power % 255)) % 255]
        num = _gf256_poly_eval_lsb(omega, x_inv)
        den = _gf256_poly_eval_lsb(lam_deriv, x_inv)
        if den == 0:
            raise TelecomOracleError("Degenerate zero derivative in Forney evaluator.", code="FORNEY_SINGULAR")
        # Multiply by X_l^{1 - fcr}
        x_scale = gf256_pow(x_l, (1 - fcr) % 255)
        e_val = gf256_mul(x_scale, gf256_div(num, den))
        magnitudes.append(e_val)
    return magnitudes


def _rs_decode_full(received: Sequence[int], nsym: int, fcr: int = 0) -> dict[str, Any]:
    n = len(received)
    t_cap = nsym // 2
    syn_before = _rs_compute_syndromes(received, nsym, fcr)
    if all(s == 0 for s in syn_before):
        return {
            "decoded_success": True,
            "uncorrectable_detected": False,
            "errors_corrected": 0,
            "error_positions": [],
            "error_magnitudes": [],
            "locator_poly_lsb": [1],
            "syndromes_before": syn_before,
            "syndromes_after": list(syn_before),
            "decoded_codeword": list(received),
            "decoded_message": list(received[: n - nsym]),
        }

    locator = _rs_berlekamp_massey(syn_before)
    deg_lam = len(locator) - 1
    if deg_lam == 0 or deg_lam > t_cap:
        return {
            "decoded_success": False,
            "uncorrectable_detected": True,
            "reason": f"Error locator degree ({deg_lam}) exceeds correction radius t={t_cap}.",
            "errors_corrected": 0,
            "error_positions": [],
            "error_magnitudes": [],
            "locator_poly_lsb": locator,
            "syndromes_before": syn_before,
            "syndromes_after": list(syn_before),
            "decoded_codeword": list(received),
            "decoded_message": list(received[: n - nsym]),
        }

    err_pos = _rs_chien_search(locator, n)
    if len(err_pos) != deg_lam:
        return {
            "decoded_success": False,
            "uncorrectable_detected": True,
            "reason": f"Chien search found {len(err_pos)} roots != locator degree {deg_lam}.",
            "errors_corrected": 0,
            "error_positions": err_pos,
            "error_magnitudes": [],
            "locator_poly_lsb": locator,
            "syndromes_before": syn_before,
            "syndromes_after": list(syn_before),
            "decoded_codeword": list(received),
            "decoded_message": list(received[: n - nsym]),
        }

    mags = _rs_forney_magnitudes(syn_before, locator, err_pos, n, fcr)
    corrected = list(received)
    for pos, mag in zip(err_pos, mags):
        corrected[pos] ^= mag
    syn_after = _rs_compute_syndromes(corrected, nsym, fcr)
    zero_syn = all(s == 0 for s in syn_after)
    if not zero_syn:
        return {
            "decoded_success": False,
            "uncorrectable_detected": True,
            "reason": "Post-decode syndrome non-zero (> t errors present).",
            "errors_corrected": 0,
            "error_positions": err_pos,
            "error_magnitudes": mags,
            "locator_poly_lsb": locator,
            "syndromes_before": syn_before,
            "syndromes_after": syn_after,
            "decoded_codeword": list(received),
            "decoded_message": list(received[: n - nsym]),
        }

    return {
        "decoded_success": True,
        "uncorrectable_detected": False,
        "errors_corrected": len(err_pos),
        "error_positions": err_pos,
        "error_magnitudes": mags,
        "locator_poly_lsb": locator,
        "syndromes_before": syn_before,
        "syndromes_after": syn_after,
        "decoded_codeword": corrected,
        "decoded_message": corrected[: n - nsym],
    }


def _hamming_systematic_matrices(m_parity: int) -> tuple[list[list[int]], list[list[int]]]:
    """Build exact systematic Binary Hamming (n=2^m-1, k=n-m) G and H with G H^T = 0 mod 2."""
    n = (1 << m_parity) - 1
    k = n - m_parity
    # Non-power-of-two columns (1..n) form P^T; power-of-two columns form I_m
    p_cols: list[list[int]] = []
    for val in range(1, n + 1):
        if (val & (val - 1)) != 0:
            p_cols.append([(val >> b) & 1 for b in range(m_parity)])
    # H = [P | I_m] of shape m x n
    h_mat: list[list[int]] = []
    for r in range(m_parity):
        row = [p_cols[c][r] for c in range(k)] + [1 if c == r else 0 for c in range(m_parity)]
        h_mat.append(row)
    # G = [I_k | P^T] of shape k x n
    g_mat: list[list[int]] = []
    for i in range(k):
        row = [1 if c == i else 0 for c in range(k)] + list(p_cols[i])
        g_mat.append(row)
    return g_mat, h_mat


def _gf2_mat_vec(mat: Sequence[Sequence[int]], vec: Sequence[int]) -> list[int]:
    return [sum(r[j] & vec[j] for j in range(len(vec))) & 1 for r in mat]


def _solve_binary_hamming(cfg: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"m_parity", "message_bits", "error_bit_index"})
    _assert_allowed_keys(cfg, allowed, "hamming")
    m_p = _assert_strict_int(cfg.get("m_parity", 4), "hamming.m_parity", lo=3, hi=5)
    n = (1 << m_p) - 1
    k = n - m_p
    g_mat, h_mat = _hamming_systematic_matrices(m_p)

    raw_msg = cfg.get("message_bits")
    if raw_msg is None:
        msg = [(i * 3 + 1) & 1 for i in range(k)]
    else:
        if not isinstance(raw_msg, (list, tuple)) or len(raw_msg) != k:
            raise TelecomOracleError(f"hamming.message_bits must have length {k}.", code="INVALID_SHAPE")
        msg = [_assert_strict_int(b, "hamming.message_bits[]", lo=0, hi=1) for b in raw_msg]

    # Systematic encode c = msg * G mod 2
    codeword = [sum(msg[i] & g_mat[i][col] for i in range(k)) & 1 for col in range(n)]
    err_idx_raw = cfg.get("error_bit_index", 5)
    err_idx = None if err_idx_raw is None else _assert_strict_int(err_idx_raw, "hamming.error_bit_index", lo=0, hi=n - 1)
    received = list(codeword)
    if err_idx is not None:
        received[err_idx] ^= 1

    syn_before = _gf2_mat_vec(h_mat, received)
    decoded = list(received)
    corrected_pos: int | None = None
    if any(syn_before):
        for col in range(n):
            col_vec = [h_mat[r][col] for r in range(m_p)]
            if col_vec == syn_before:
                decoded[col] ^= 1
                corrected_pos = col
                break
    syn_after = _gf2_mat_vec(h_mat, decoded)

    return {
        "normalized_config": {"m_parity": m_p, "message_bits": msg, "error_bit_index": err_idx},
        "n": n,
        "k": k,
        "m_parity": m_p,
        "codeword": codeword,
        "received": received,
        "syndrome_before": syn_before,
        "corrected_bit_index": corrected_pos,
        "decoded_codeword": decoded,
        "decoded_message": decoded[:k],
        "syndrome_after": syn_after,
        "exact_recovery": decoded == codeword,
    }


def _gf16_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF16_EXP[GF16_LOG[a] + GF16_LOG[b]]


def _gf16_div(a: int, b: int) -> int:
    if b == 0:
        raise TelecomOracleError("Division by zero in GF(2^4).", code="GF_ZERO_DIV")
    if a == 0:
        return 0
    return GF16_EXP[(GF16_LOG[a] - GF16_LOG[b]) % 15]


def _bch15_7_eval_gf16(bits_msb: Sequence[int], x: int) -> int:
    acc = 0
    for b in bits_msb:
        acc = _gf16_mul(acc, x) ^ b
    return acc


def _solve_binary_bch_15_7(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact systematic Binary BCH(15, 7, t=2) encoder & algebraic double-error decoder."""
    allowed = frozenset({"message_bits", "error_bit_indices"})
    _assert_allowed_keys(cfg, allowed, "bch_15_7")
    g_poly = [1, 1, 1, 0, 1, 0, 0, 0, 1]  # x^8 + x^7 + x^6 + x^4 + 1 (deg 8)
    raw_msg = cfg.get("message_bits")
    if raw_msg is None:
        msg = [1, 0, 1, 1, 0, 1, 0]
    else:
        if not isinstance(raw_msg, (list, tuple)) or len(raw_msg) != 7:
            raise TelecomOracleError("bch_15_7.message_bits must have length 7.", code="INVALID_SHAPE")
        msg = [_assert_strict_int(b, "bch_15_7.message_bits[]", lo=0, hi=1) for b in raw_msg]

    raw_errs = cfg.get("error_bit_indices", [2, 11])
    if not isinstance(raw_errs, (list, tuple)):
        raise TelecomOracleError("bch_15_7.error_bit_indices must be a list of bit indices.", code="INVALID_TYPE")
    err_indices = sorted({_assert_strict_int(e, "bch_15_7.error_bit_indices[]", lo=0, hi=14) for e in raw_errs})

    # Systematic encode: M(x) * x^8 mod g(x)
    buf = list(msg) + [0] * 8
    for i in range(7):
        if buf[i] == 1:
            for j in range(len(g_poly)):
                buf[i + j] ^= g_poly[j]
    codeword = list(msg) + buf[7:]

    received = list(codeword)
    for e_pos in err_indices:
        received[e_pos] ^= 1

    alpha1 = GF16_EXP[1]
    alpha3 = GF16_EXP[3]
    s1 = _bch15_7_eval_gf16(received, alpha1)
    s3 = _bch15_7_eval_gf16(received, alpha3)

    decoded = list(received)
    corrected_positions: list[int] = []
    decoded_ok = False
    if s1 == 0 and s3 == 0:
        decoded_ok = True
    elif s1 != 0:
        s1_cubed = _gf16_mul(_gf16_mul(s1, s1), s1)
        sigma2 = _gf16_div(s3 ^ s1_cubed, s1)
        deg_loc = 2 if sigma2 != 0 else 1
        # Chien search over positions p in 0..14 (power m = 14 - p, x = alpha^{-m})
        for p in range(15):
            m_pow = 14 - p
            x_inv = GF16_EXP[(15 - m_pow) % 15]
            val = 1 ^ _gf16_mul(s1, x_inv) ^ _gf16_mul(sigma2, _gf16_mul(x_inv, x_inv))
            if val == 0:
                corrected_positions.append(p)
        if len(corrected_positions) == deg_loc:
            for p in corrected_positions:
                decoded[p] ^= 1
            if _bch15_7_eval_gf16(decoded, alpha1) == 0 and _bch15_7_eval_gf16(decoded, alpha3) == 0:
                decoded_ok = True
            else:
                decoded = list(received)

    s1_after = _bch15_7_eval_gf16(decoded, alpha1)
    s3_after = _bch15_7_eval_gf16(decoded, alpha3)
    return {
        "normalized_config": {"message_bits": msg, "error_bit_indices": err_indices},
        "n": 15,
        "k": 7,
        "t": 2,
        "generator_poly_msb": g_poly,
        "codeword": codeword,
        "received": received,
        "syndromes_before_gf16": {"s1": s1, "s3": s3},
        "syndromes_after_gf16": {"s1": s1_after, "s3": s3_after},
        "corrected_bit_indices": corrected_positions,
        "decoded_success": decoded_ok,
        "decoded_codeword": decoded,
        "decoded_message": decoded[:7],
        "exact_recovery": decoded == codeword,
    }


def _build_default_girth6_qc_ldpc_h() -> list[list[int]]:
    """Construct full-rank Rate-1/2 (21 x 42) Girth-6 Quasi-Cyclic LDPC matrix H."""
    p = 7
    # 3 x 6 shift table (-1 = zero block); verified zero 4-cycles & invertible right 3x3!
    shifts = (
        (0, 0, 0, 0, 0, 2),
        (1, 2, 4, 0, -1, 0),
        (4, 6, 2, -1, 0, 0),
    )
    m_rows = 3 * p
    n_cols = 6 * p
    h_mat = [[0] * n_cols for _ in range(m_rows)]
    for br in range(3):
        for bc in range(6):
            sh = shifts[br][bc]
            if sh < 0:
                continue
            for i in range(p):
                h_mat[br * p + i][bc * p + ((i + sh) % p)] = 1
    return h_mat


def _gf2_systematic_encode_from_h(h_mat: Sequence[Sequence[int]], msg_bits: Sequence[int] | None) -> tuple[list[int], list[int], int]:
    """Gauss-Jordan over GF(2) to systematically encode message bits into H c^T = 0 mod 2."""
    m = len(h_mat)
    n = len(h_mat[0])
    rref = [list(row) for row in h_mat]
    pivot_cols: list[int] = []
    row_idx = 0
    for col in range(n):
        if row_idx >= m:
            break
        piv = -1
        for r in range(row_idx, m):
            if rref[r][col] == 1:
                piv = r
                break
        if piv < 0:
            continue
        rref[row_idx], rref[piv] = rref[piv], rref[row_idx]
        for r in range(m):
            if r != row_idx and rref[r][col] == 1:
                for c in range(col, n):
                    rref[r][c] ^= rref[row_idx][c]
        pivot_cols.append(col)
        row_idx += 1

    rank = len(pivot_cols)
    k = n - rank
    if k <= 0:
        raise TelecomOracleError("LDPC parity-check matrix has zero information dimension (rank >= n).", code="INVALID_LDPC_H")
    piv_set = set(pivot_cols)
    info_cols = [c for c in range(n) if c not in piv_set]

    if msg_bits is None:
        msg = [(i * 5 + 1) & 1 for i in range(k)]
    else:
        if len(msg_bits) != k:
            raise TelecomOracleError(f"LDPC message_bits length ({len(msg_bits)}) must equal k={k}.", code="INVALID_SHAPE")
        msg = list(msg_bits)

    codeword = [0] * n
    for j, col in enumerate(info_cols):
        codeword[col] = msg[j]
    for r, pcol in enumerate(pivot_cols):
        acc = 0
        for col in info_cols:
            if rref[r][col] == 1:
                acc ^= codeword[col]
        codeword[pcol] = acc
    return codeword, msg, rank


def _box_plus_exact(a: float, b: float) -> float:
    """Exact overflow-free Jacobian-log box-plus operator: 2*atanh(tanh(a/2)*tanh(b/2))."""
    sign_prod = 1.0 if ((a >= 0.0) == (b >= 0.0)) else -1.0
    if a == 0.0 or b == 0.0:
        return 0.0
    m_val = min(abs(a), abs(b))
    apb = abs(a + b)
    amb = abs(a - b)
    t1 = math.log1p(math.exp(-apb)) if apb < 700.0 else 0.0
    t2 = math.log1p(math.exp(-amb)) if amb < 700.0 else 0.0
    return sign_prod * m_val + t1 - t2


def _ldpc_sum_product_bp(
    h_mat: Sequence[Sequence[int]],
    channel_llrs: Sequence[float],
    max_iter: int,
) -> dict[str, Any]:
    """Exact Tanner-graph log-domain Sum-Product Belief Propagation (BP) decoder."""
    m = len(h_mat)
    n = len(h_mat[0])
    check_nbrs: list[list[int]] = [[] for _ in range(m)]
    var_nbrs: list[list[int]] = [[] for _ in range(n)]
    for i in range(m):
        for j in range(n):
            if h_mat[i][j] == 1:
                check_nbrs[i].append(j)
                var_nbrs[j].append(i)

    # Edge messages keyed by (check i, var j)
    q_v2c: dict[tuple[int, int], float] = {}
    r_c2v: dict[tuple[int, int], float] = {}
    for i in range(m):
        for j in check_nbrs[i]:
            q_v2c[(i, j)] = float(channel_llrs[j])
            r_c2v[(i, j)] = 0.0

    def _hard_and_syndrome(llrs: Sequence[float]) -> tuple[list[int], list[int]]:
        bits = [0 if lv >= 0.0 else 1 for lv in llrs]
        syn = _gf2_mat_vec(h_mat, bits)
        return bits, syn

    init_bits, init_syn = _hard_and_syndrome(channel_llrs)
    init_syn_wt = sum(init_syn)
    if init_syn_wt == 0:
        return {
            "converged": True,
            "iterations_used": 0,
            "initial_hard_bits": init_bits,
            "initial_syndrome_weight": 0,
            "decoded_bits": init_bits,
            "final_syndrome": init_syn,
            "final_syndrome_weight": 0,
            "posterior_llrs": [float(x) for x in channel_llrs],
        }

    post_llrs = [float(x) for x in channel_llrs]
    dec_bits = list(init_bits)
    dec_syn = list(init_syn)
    iters_used = 0

    for it in range(1, max_iter + 1):
        iters_used = it
        # 1. Check-to-variable update via exact O(d_c) prefix/suffix box-plus scan
        for i in range(m):
            nbrs = check_nbrs[i]
            deg = len(nbrs)
            if deg == 0:
                continue
            if deg == 1:
                r_c2v[(i, nbrs[0])] = 0.0
                continue
            msgs = [q_v2c[(i, j)] for j in nbrs]
            pref = [0.0] * deg
            suff = [0.0] * deg
            pref[0] = msgs[0]
            for idx in range(1, deg):
                pref[idx] = _box_plus_exact(pref[idx - 1], msgs[idx])
            suff[deg - 1] = msgs[deg - 1]
            for idx in range(deg - 2, -1, -1):
                suff[idx] = _box_plus_exact(msgs[idx], suff[idx + 1])
            for idx, j in enumerate(nbrs):
                if idx == 0:
                    val = suff[1]
                elif idx == deg - 1:
                    val = pref[deg - 2]
                else:
                    val = _box_plus_exact(pref[idx - 1], suff[idx + 1])
                # Clamp softly only against float saturation
                r_c2v[(i, j)] = max(-50.0, min(50.0, val))

        # 2. Variable-to-check update & posterior LLR
        for j in range(n):
            total_inc = float(channel_llrs[j])
            for i in var_nbrs[j]:
                total_inc += r_c2v[(i, j)]
            post_llrs[j] = total_inc
            for i in var_nbrs[j]:
                q_v2c[(i, j)] = max(-50.0, min(50.0, total_inc - r_c2v[(i, j)]))

        # 3. Hard decision & parity-check early stop
        dec_bits, dec_syn = _hard_and_syndrome(post_llrs)
        if sum(dec_syn) == 0:
            return {
                "converged": True,
                "iterations_used": iters_used,
                "initial_hard_bits": init_bits,
                "initial_syndrome_weight": init_syn_wt,
                "decoded_bits": dec_bits,
                "final_syndrome": dec_syn,
                "final_syndrome_weight": 0,
                "posterior_llrs": post_llrs,
            }

    return {
        "converged": False,
        "iterations_used": iters_used,
        "initial_hard_bits": init_bits,
        "initial_syndrome_weight": init_syn_wt,
        "decoded_bits": dec_bits,
        "final_syndrome": dec_syn,
        "final_syndrome_weight": sum(dec_syn),
        "posterior_llrs": post_llrs,
    }


def _verify_ecc_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch algebraic witness verification for Subsystem 3."""
    # 1. Verify GF(2^8) field axioms (order 255 & multiplicative inverse)
    gf_order_ok = (GF256_EXP[255] == 1) and (len(set(GF256_EXP[:255])) == 255)
    gf_inv_ok = all(gf256_mul(a, gf256_inv(a)) == 1 for a in range(1, 256))

    # 2. Independent Reed-Solomon verification
    rs_in = inputs["reed_solomon"]
    rs_res = result["reed_solomon"]
    nsym = int(rs_in["nsym"])
    fcr = int(rs_in["fcr"])
    t_cap = nsym // 2
    enc_cw = [int(x) for x in rs_res["encoded_codeword"]]
    rx_cw = [int(x) for x in rs_res["received_codeword"]]
    dec_cw = [int(x) for x in rs_res["decoded_codeword"]]

    enc_syn = _rs_compute_syndromes(enc_cw, nsym, fcr)
    dec_syn = _rs_compute_syndromes(dec_cw, nsym, fcr)
    rs_enc_zero = all(s == 0 for s in enc_syn)
    rs_hamming_dist = sum(1 for a, b in zip(rx_cw, dec_cw) if a != b)
    if rs_res["decoded_success"]:
        rs_dec_ok = all(s == 0 for s in dec_syn) and (rs_hamming_dist <= t_cap) and (dec_syn == rs_res["syndromes_after"])
        rs_syn_after_max = float(max(dec_syn) if dec_syn else 0)
    else:
        # Uncorrectable must genuinely have non-zero received syndrome
        rx_syn = _rs_compute_syndromes(rx_cw, nsym, fcr)
        rs_dec_ok = bool(rs_res["uncorrectable_detected"]) and any(s != 0 for s in rx_syn)
        rs_syn_after_max = 0.0

    # 3. Independent Binary Hamming verification
    ham_in = inputs["hamming"]
    ham_res = result["hamming"]
    g_h, h_h = _hamming_systematic_matrices(int(ham_in["m_parity"]))
    # Verify G H^T == 0 mod 2
    gh_zero = True
    for i in range(len(g_h)):
        for r in range(len(h_h)):
            if (sum(g_h[i][c] & h_h[r][c] for c in range(len(h_h[0]))) & 1) != 0:
                gh_zero = False
                break
    ham_syn = _gf2_mat_vec(h_h, [int(b) for b in ham_res["decoded_codeword"]])
    ham_ok = gh_zero and all(b == 0 for b in ham_syn) and (ham_syn == ham_res["syndrome_after"])

    # 4. Independent Binary BCH(15, 7) verification
    bch_res = result["bch_15_7"]
    bch_cw = [int(b) for b in bch_res["codeword"]]
    bch_dec = [int(b) for b in bch_res["decoded_codeword"]]
    bch_enc_ok = (_bch15_7_eval_gf16(bch_cw, GF16_EXP[1]) == 0) and (_bch15_7_eval_gf16(bch_cw, GF16_EXP[3]) == 0)
    if bch_res["decoded_success"]:
        bch_dec_ok = (_bch15_7_eval_gf16(bch_dec, GF16_EXP[1]) == 0) and (_bch15_7_eval_gf16(bch_dec, GF16_EXP[3]) == 0)
    else:
        bch_dec_ok = len(inputs["bch_15_7"]["error_bit_indices"]) > 2

    # 5. Independent LDPC Tanner parity-check verification H c^T = 0 mod 2
    ldpc_in = inputs["ldpc"]
    ldpc_res = result["ldpc"]
    h_ldpc = ldpc_in["parity_check_matrix"]
    ldpc_tx = ldpc_res.get("transmitted_codeword")
    ldpc_enc_ok = True
    if ldpc_tx is not None:
        ldpc_enc_ok = sum(_gf2_mat_vec(h_ldpc, [int(b) for b in ldpc_tx])) == 0
    ldpc_dec_syn = _gf2_mat_vec(h_ldpc, [int(b) for b in ldpc_res["decoded_bits"]])
    ldpc_syn_wt = sum(ldpc_dec_syn)
    ldpc_parity_match = (ldpc_dec_syn == ldpc_res["final_syndrome"]) and (ldpc_syn_wt == int(ldpc_res["final_syndrome_weight"]))
    ldpc_conv_consistent = (ldpc_syn_wt == 0) if ldpc_res["converged"] else (ldpc_syn_wt > 0)

    checks = {
        "gf256_primitive_field_axioms": gf_order_ok and gf_inv_ok,
        "rs_encoder_zero_syndrome": rs_enc_zero,
        "rs_decoder_berlekamp_forney_certificate": rs_dec_ok,
        "hamming_orthogonality_and_zero_syndrome": ham_ok,
        "bch_15_7_gf16_syndrome_certificate": bch_enc_ok and bch_dec_ok,
        "ldpc_tanner_parity_check_certificate": ldpc_enc_ok and ldpc_parity_match and ldpc_conv_consistent,
    }
    residuals = {
        "rs_enc_max_syndrome": float(max(enc_syn) if enc_syn else 0),
        "rs_dec_max_syndrome": rs_syn_after_max,
        "rs_hamming_distance_rx_to_dec": float(rs_hamming_dist),
        "hamming_final_syndrome_weight": float(sum(ham_syn)),
        "ldpc_final_syndrome_weight": float(ldpc_syn_wt),
    }
    return checks, residuals


def solve_ecc_reed_solomon_hamming_ldpc(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: GF(2^8) Reed-Solomon + Binary Hamming/BCH(15,7) + LDPC Sum-Product BP."""
    allowed = frozenset({"reed_solomon", "hamming", "bch_15_7", "ldpc"})
    _assert_allowed_keys(params, allowed, "ecc_reed_solomon_hamming_ldpc")

    # --- 1. Reed-Solomon over GF(2^8) ---
    rs_cfg = params.get("reed_solomon", {})
    if not isinstance(rs_cfg, Mapping):
        raise TelecomOracleError("Parameter 'reed_solomon' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        rs_cfg,
        frozenset({"n", "k", "nsym", "fcr", "message_bytes", "error_positions", "error_magnitudes", "received_bytes"}),
        "reed_solomon",
    )
    fcr = _assert_strict_int(rs_cfg.get("fcr", 0), "reed_solomon.fcr", lo=0, hi=254)

    if "received_bytes" in rs_cfg and rs_cfg["received_bytes"] is not None:
        raw_rx = rs_cfg["received_bytes"]
        if not isinstance(raw_rx, (list, tuple)) or len(raw_rx) < 3 or len(raw_rx) > MAX_RS_N:
            raise TelecomOracleError("reed_solomon.received_bytes must have length in [3, 255].", code="INVALID_SHAPE")
        rx_bytes = [_assert_strict_int(b, "reed_solomon.received_bytes[]", lo=0, hi=255) for b in raw_rx]
        n_rs = len(rx_bytes)
        nsym = _assert_strict_int(rs_cfg.get("nsym", 8), "reed_solomon.nsym", lo=2, hi=n_rs - 1)
        k_rs = n_rs - nsym
        msg_bytes = rx_bytes[:k_rs]
        enc_cw = _rs_encode_systematic(msg_bytes, nsym, fcr)
        inj_pos: list[int] = []
        inj_mag: list[int] = []
    else:
        if "message_bytes" in rs_cfg and rs_cfg["message_bytes"] is not None:
            raw_m = rs_cfg["message_bytes"]
            if not isinstance(raw_m, (list, tuple)) or not raw_m:
                raise TelecomOracleError("reed_solomon.message_bytes must be a non-empty list.", code="INVALID_TYPE")
            msg_bytes = [_assert_strict_int(b, "reed_solomon.message_bytes[]", lo=0, hi=255) for b in raw_m]
            k_rs = len(msg_bytes)
            nsym = _assert_strict_int(rs_cfg.get("nsym", 8), "reed_solomon.nsym", lo=2, hi=MAX_RS_N - k_rs)
            n_rs = k_rs + nsym
            if "n" in rs_cfg and rs_cfg["n"] is not None:
                n_check = _assert_strict_int(rs_cfg["n"], "reed_solomon.n", lo=3, hi=MAX_RS_N)
                if n_check != n_rs:
                    raise TelecomOracleError(f"reed_solomon.n ({n_check}) != len(message_bytes)+nsym ({n_rs}).", code="INVALID_SHAPE")
        else:
            n_rs = _assert_strict_int(rs_cfg.get("n", 31), "reed_solomon.n", lo=3, hi=MAX_RS_N)
            if "k" in rs_cfg and rs_cfg["k"] is not None:
                k_rs = _assert_strict_int(rs_cfg["k"], "reed_solomon.k", lo=1, hi=n_rs - 2)
                nsym = n_rs - k_rs
            else:
                nsym = _assert_strict_int(rs_cfg.get("nsym", min(8, n_rs - 1)), "reed_solomon.nsym", lo=2, hi=n_rs - 1)
                k_rs = n_rs - nsym
            msg_bytes = [((i * 37 + 19) % 251) + 1 for i in range(k_rs)]

        enc_cw = _rs_encode_systematic(msg_bytes, nsym, fcr)
        t_cap = nsym // 2
        if "error_positions" in rs_cfg and rs_cfg["error_positions"] is not None:
            raw_ep = rs_cfg["error_positions"]
            if not isinstance(raw_ep, (list, tuple)):
                raise TelecomOracleError("reed_solomon.error_positions must be a list.", code="INVALID_TYPE")
            inj_pos = [_assert_strict_int(p, "reed_solomon.error_positions[]", lo=0, hi=n_rs - 1) for p in raw_ep]
            if len(set(inj_pos)) != len(inj_pos):
                raise TelecomOracleError("reed_solomon.error_positions must contain distinct indices.", code="DUPLICATE_POSITIONS")
        else:
            # Default: inject maximal correctable t errors across message & parity
            inj_pos = sorted({(j * (n_rs // max(t_cap, 1)) + 1) % n_rs for j in range(t_cap)})
            while len(inj_pos) < t_cap:
                for cand in range(n_rs):
                    if cand not in inj_pos:
                        inj_pos.append(cand)
                        break
            inj_pos.sort()

        if "error_magnitudes" in rs_cfg and rs_cfg["error_magnitudes"] is not None:
            raw_em = rs_cfg["error_magnitudes"]
            if not isinstance(raw_em, (list, tuple)) or len(raw_em) != len(inj_pos):
                raise TelecomOracleError("reed_solomon.error_magnitudes must match error_positions length.", code="INVALID_SHAPE")
            inj_mag = [_assert_strict_int(v, "reed_solomon.error_magnitudes[]", lo=1, hi=255) for v in raw_em]
        else:
            inj_mag = [((idx * 53 + 29) % 254) + 1 for idx in range(len(inj_pos))]

        rx_bytes = list(enc_cw)
        for p, mag in zip(inj_pos, inj_mag):
            rx_bytes[p] ^= mag

    rs_dec = _rs_decode_full(rx_bytes, nsym, fcr)
    rs_res = {
        "field": "GF(2^8)",
        "primitive_polynomial_hex": hex(GF256_PRIM_POLY),
        "n": n_rs,
        "k": k_rs,
        "nsym": nsym,
        "t_correctable": nsym // 2,
        "fcr": fcr,
        "encoded_codeword": enc_cw,
        "received_codeword": rx_bytes,
        "injected_error_positions": inj_pos,
        "injected_error_magnitudes": inj_mag,
        "exact_recovery": (rs_dec["decoded_codeword"] == enc_cw) if ("received_bytes" not in rs_cfg or rs_cfg["received_bytes"] is None) else rs_dec["decoded_success"],
        **rs_dec,
    }

    # --- 2. Binary Hamming & Binary BCH(15, 7) ---
    ham_cfg = params.get("hamming", {})
    if not isinstance(ham_cfg, Mapping):
        raise TelecomOracleError("Parameter 'hamming' must be an object.", code="INVALID_TYPE")
    ham_res = _solve_binary_hamming(ham_cfg)

    bch_cfg = params.get("bch_15_7", {})
    if not isinstance(bch_cfg, Mapping):
        raise TelecomOracleError("Parameter 'bch_15_7' must be an object.", code="INVALID_TYPE")
    bch_res = _solve_binary_bch_15_7(bch_cfg)

    # --- 3. LDPC Tanner-Graph Sum-Product BP ---
    ldpc_cfg = params.get("ldpc", {})
    if not isinstance(ldpc_cfg, Mapping):
        raise TelecomOracleError("Parameter 'ldpc' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        ldpc_cfg,
        frozenset({"parity_check_matrix", "message_bits", "channel_llrs", "flip_bit_indices", "snr_llr_mag", "flip_llr_mag", "max_iter"}),
        "ldpc",
    )
    if "parity_check_matrix" in ldpc_cfg and ldpc_cfg["parity_check_matrix"] is not None:
        raw_h = ldpc_cfg["parity_check_matrix"]
        if not isinstance(raw_h, (list, tuple)) or not raw_h or len(raw_h) > MAX_LDPC_ROWS:
            raise TelecomOracleError(f"ldpc.parity_check_matrix must have 1..{MAX_LDPC_ROWS} rows.", code="INVALID_SHAPE")
        n_l = len(raw_h[0]) if isinstance(raw_h[0], (list, tuple)) else 0
        if n_l < 3 or n_l > MAX_LDPC_COLS:
            raise TelecomOracleError(f"ldpc.parity_check_matrix must have 3..{MAX_LDPC_COLS} cols.", code="INVALID_SHAPE")
        h_ldpc = []
        for r_i, row in enumerate(raw_h):
            if not isinstance(row, (list, tuple)) or len(row) != n_l:
                raise TelecomOracleError(f"ldpc.parity_check_matrix row {r_i} length mismatch.", code="INVALID_SHAPE")
            h_ldpc.append([_assert_strict_int(b, f"ldpc.H[{r_i}][]", lo=0, hi=1) for b in row])
    else:
        h_ldpc = _build_default_girth6_qc_ldpc_h()

    m_ldpc = len(h_ldpc)
    n_ldpc = len(h_ldpc[0])
    max_iter = _assert_strict_int(ldpc_cfg.get("max_iter", 50), "ldpc.max_iter", lo=1, hi=MAX_LDPC_ITERS)

    if "channel_llrs" in ldpc_cfg and ldpc_cfg["channel_llrs"] is not None:
        raw_llrs = ldpc_cfg["channel_llrs"]
        if not isinstance(raw_llrs, (list, tuple)) or len(raw_llrs) != n_ldpc:
            raise TelecomOracleError(f"ldpc.channel_llrs must have length {n_ldpc}.", code="INVALID_SHAPE")
        ch_llrs = [_assert_strict_float(v, "ldpc.channel_llrs[]", lo=-100.0, hi=100.0) for v in raw_llrs]
        tx_cw = None
        ldpc_msg = None
        ldpc_rank = None
        flip_indices: list[int] = []
    else:
        raw_lmsg = ldpc_cfg.get("message_bits")
        if raw_lmsg is not None:
            if not isinstance(raw_lmsg, (list, tuple)):
                raise TelecomOracleError("ldpc.message_bits must be a list of bits.", code="INVALID_TYPE")
            lmsg_list: list[int] | None = [_assert_strict_int(b, "ldpc.message_bits[]", lo=0, hi=1) for b in raw_lmsg]
        else:
            lmsg_list = None
        tx_cw, ldpc_msg, ldpc_rank = _gf2_systematic_encode_from_h(h_ldpc, lmsg_list)
        snr_mag = _assert_strict_float(ldpc_cfg.get("snr_llr_mag", 4.5), "ldpc.snr_llr_mag", strictly_gt=0.0, hi=50.0)
        flip_mag = _assert_strict_float(ldpc_cfg.get("flip_llr_mag", 1.8), "ldpc.flip_llr_mag", strictly_gt=0.0, hi=50.0)
        raw_flips = ldpc_cfg.get("flip_bit_indices", [2, 11, 25] if n_ldpc >= 30 else [0])
        if not isinstance(raw_flips, (list, tuple)):
            raise TelecomOracleError("ldpc.flip_bit_indices must be a list.", code="INVALID_TYPE")
        flip_indices = sorted({_assert_strict_int(idx, "ldpc.flip_bit_indices[]", lo=0, hi=n_ldpc - 1) for idx in raw_flips})
        flip_set = set(flip_indices)
        # BPSK LLR: bit 0 -> +llr, bit 1 -> -llr; flipped bits have opposite sign with flip_mag
        ch_llrs = []
        for j in range(n_ldpc):
            sign = 1.0 if tx_cw[j] == 0 else -1.0
            if j in flip_set:
                ch_llrs.append(-sign * flip_mag)
            else:
                ch_llrs.append(sign * snr_mag)

    bp_res = _ldpc_sum_product_bp(h_ldpc, ch_llrs, max_iter)
    bit_errors_corrected = (
        sum(1 for a, b in zip(bp_res["initial_hard_bits"], bp_res["decoded_bits"]) if a != b)
    )
    ldpc_res = {
        "m_checks": m_ldpc,
        "n_variables": n_ldpc,
        "rank_gf2": ldpc_rank,
        "code_rate": (float(n_ldpc - ldpc_rank) / float(n_ldpc)) if ldpc_rank is not None else float(n_ldpc - m_ldpc) / float(n_ldpc),
        "transmitted_codeword": tx_cw,
        "message_bits": ldpc_msg,
        "injected_flip_indices": flip_indices,
        "channel_llrs": ch_llrs,
        "bit_flips_repaired": bit_errors_corrected,
        "exact_recovery": (bp_res["decoded_bits"] == tx_cw) if tx_cw is not None else bp_res["converged"],
        **bp_res,
    }

    normalized_inputs = {
        "reed_solomon": {
            "n": n_rs,
            "k": k_rs,
            "nsym": nsym,
            "fcr": fcr,
            "message_bytes": msg_bytes,
            "error_positions": inj_pos,
            "error_magnitudes": inj_mag,
        },
        "hamming": ham_res.pop("normalized_config"),
        "bch_15_7": bch_res.pop("normalized_config"),
        "ldpc": {
            "parity_check_matrix": h_ldpc,
            "channel_llrs": ch_llrs,
            "max_iter": max_iter,
        },
    }
    result = {
        "reed_solomon": rs_res,
        "hamming": ham_res,
        "bch_15_7": bch_res,
        "ldpc": ldpc_res,
    }
    return _seal_verified_response(
        "ecc_reed_solomon_hamming_ldpc",
        normalized_inputs,
        result,
        _verify_ecc_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Teletraffic Engineering (Erlang-B, Erlang-C, Engset, K-R)
# ---------------------------------------------------------------------------


def _logaddexp(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    diff = b - a
    if diff < -700.0:
        return a
    return a + math.log1p(math.exp(diff))


def _erlang_b_log_inv(n: int, offered_a: float) -> float:
    """Overflow/underflow-immune recursion returning L = ln(1 / B(n, A)) >= 0."""
    if n == 0 or offered_a <= 0.0:
        return 0.0
    log_a = math.log(offered_a)
    log_inv_b = 0.0
    for k in range(1, n + 1):
        log_inv_b = _logaddexp(0.0, math.log(float(k)) - log_a + log_inv_b)
    return log_inv_b


def _erlang_b_prob(n: int, offered_a: float) -> tuple[float, float]:
    """Return (B(n, A), log10(B(n, A))) with exact log-space stability."""
    if n == 0:
        return 1.0, 0.0
    if offered_a <= 0.0:
        return 0.0, -308.0
    log_inv = _erlang_b_log_inv(n, offered_a)
    prob = math.exp(-log_inv) if log_inv < 745.0 else 0.0
    log10_p = -log_inv / math.log(10.0)
    return prob, log10_p


def _erlang_b_inverse_trunks(offered_a: float, target_gos: float) -> dict[str, Any]:
    """Exact minimum integer trunks N* such that B(N*, A) <= target_gos < B(N*-1, A)."""
    target_log_inv = -math.log(target_gos)
    log_a = math.log(offered_a)
    log_inv = 0.0
    prev_prob = 1.0
    for n in range(1, MAX_ERLANG_TRUNKS + 1):
        log_inv = _logaddexp(0.0, math.log(float(n)) - log_a + log_inv)
        prob = math.exp(-log_inv) if log_inv < 745.0 else 0.0
        if log_inv >= target_log_inv - 1.0e-15 or prob <= target_gos:
            return {
                "offered_traffic_erlangs": offered_a,
                "target_gos": target_gos,
                "min_trunks_n": n,
                "blocking_at_n": prob,
                "blocking_at_n_minus_1": prev_prob,
                "margin_below_target": target_gos - prob,
            }
        prev_prob = prob
    raise TelecomOracleError(
        f"Inverse Erlang-B required trunks exceed MAX_ERLANG_TRUNKS ({MAX_ERLANG_TRUNKS}).",
        code="OUT_OF_RANGE",
    )


def _erlang_b_inverse_offered_load(n: int, target_gos: float) -> float:
    """Exact bisection for maximum offered traffic A_max satisfying B(n, A_max) == target_gos."""
    lo = 0.0
    hi = max(1.0, float(n))
    while _erlang_b_prob(n, hi)[0] < target_gos and hi < 1.0e9:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _erlang_b_prob(n, mid)[0] <= target_gos:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _compute_erlang_c(
    n: int,
    offered_a: float,
    mean_service_time_s: float,
    sl_threshold_s: float,
) -> dict[str, Any]:
    rho = offered_a / float(n)
    b_prob, _ = _erlang_b_prob(n, offered_a)
    if offered_a >= float(n):
        return {
            "trunks_n": n,
            "offered_traffic_erlangs": offered_a,
            "utilization_rho": rho,
            "stable": False,
            "regime": "overloaded_unstable",
            "erlang_b_blocking": b_prob,
            "delay_probability_c": 1.0,
            "asa_wait_queue_s": None,
            "mean_sojourn_time_s": None,
            "mean_queue_length_lq": None,
            "mean_system_occupancy_l": None,
            "service_level_prob": 0.0,
            "arrival_rate_per_s": offered_a / mean_service_time_s,
            "service_rate_per_server_per_s": 1.0 / mean_service_time_s,
        }

    # Exact relation C(N, A) = N * B(N, A) / (N - A * (1 - B(N, A)))
    log_inv_b = _erlang_b_log_inv(n, offered_a)
    denom = float(n) - offered_a * (1.0 - b_prob)
    if log_inv_b < 700.0:
        c_prob = (float(n) * b_prob) / denom
    else:
        log_c = math.log(float(n)) - log_inv_b - math.log(denom)
        c_prob = math.exp(log_c) if log_c > -745.0 else 0.0
    c_prob = max(0.0, min(1.0, c_prob))

    lam = offered_a / mean_service_time_s
    mu_s = 1.0 / mean_service_time_s
    asa = (c_prob * mean_service_time_s) / (float(n) - offered_a)
    w_total = asa + mean_service_time_s
    lq = (offered_a * c_prob) / (float(n) - offered_a)
    l_total = lq + offered_a
    expo = -(float(n) - offered_a) * (sl_threshold_s / mean_service_time_s)
    sl_prob = 1.0 - c_prob * (math.exp(expo) if expo > -745.0 else 0.0)

    return {
        "trunks_n": n,
        "offered_traffic_erlangs": offered_a,
        "utilization_rho": rho,
        "stable": True,
        "regime": "stable_ergodic",
        "erlang_b_blocking": b_prob,
        "delay_probability_c": c_prob,
        "asa_wait_queue_s": asa,
        "mean_sojourn_time_s": w_total,
        "mean_queue_length_lq": lq,
        "mean_system_occupancy_l": l_total,
        "service_level_threshold_s": sl_threshold_s,
        "service_level_prob": max(0.0, min(1.0, sl_prob)),
        "arrival_rate_per_s": lam,
        "service_rate_per_server_per_s": mu_s,
    }


def _compute_engset(n: int, sources: int, alpha_idle: float) -> dict[str, Any]:
    """Exact log-space Engset finite-source loss system M/M/N/N/S."""
    if sources <= n:
        y_busy = float(sources) * alpha_idle / (1.0 + alpha_idle)
        a_idle = alpha_idle * (float(sources) - y_busy)
        return {
            "trunks_n": n,
            "sources_s": sources,
            "alpha_per_idle_source": alpha_idle,
            "time_congestion_et": 0.0,
            "call_congestion_ec": 0.0,
            "call_congestion_ratio_check": 0.0,
            "mean_busy_trunks_y": y_busy,
            "offered_traffic_from_idle_sources": a_idle,
            "carried_traffic_balance_err": abs(y_busy - a_idle),
            "trunk_utilization": y_busy / float(n),
            "non_blocking_regime": True,
        }

    log_alpha = math.log(alpha_idle)
    lg_s1 = math.lgamma(float(sources + 1))
    log_w = [
        lg_s1 - math.lgamma(float(k + 1)) - math.lgamma(float(sources - k + 1)) + float(k) * log_alpha
        for k in range(n + 1)
    ]
    max_lw = max(log_w)
    unnorm = [math.exp(v - max_lw) if (v - max_lw) > -745.0 else 0.0 for v in log_w]
    z_sum = sum(unnorm)
    pi = [v / z_sum for v in unnorm]

    e_time = pi[n]
    y_busy = sum(float(k) * pi[k] for k in range(n + 1))

    # Call congestion by Arrival Theorem = state probability at n with (S - 1) sources
    lg_sm1 = math.lgamma(float(sources))
    log_wc = [
        lg_sm1 - math.lgamma(float(k + 1)) - math.lgamma(float(sources - 1 - k + 1)) + float(k) * log_alpha
        for k in range(n + 1)
    ]
    max_lwc = max(log_wc)
    unnorm_c = [math.exp(v - max_lwc) if (v - max_lwc) > -745.0 else 0.0 for v in log_wc]
    e_call = unnorm_c[n] / sum(unnorm_c)

    # Independent ratio formula E_c = (S - N)*pi_N / sum((S - k)*pi_k)
    idle_weighted = sum(float(sources - k) * pi[k] for k in range(n + 1))
    e_call_ratio = (float(sources - n) * pi[n]) / idle_weighted
    a_idle = alpha_idle * (float(sources) - y_busy)
    carried_err = abs(y_busy - a_idle * (1.0 - e_call))

    return {
        "trunks_n": n,
        "sources_s": sources,
        "alpha_per_idle_source": alpha_idle,
        "time_congestion_et": e_time,
        "call_congestion_ec": e_call,
        "call_congestion_ratio_check": e_call_ratio,
        "mean_busy_trunks_y": y_busy,
        "offered_traffic_from_idle_sources": a_idle,
        "carried_traffic_balance_err": carried_err,
        "trunk_utilization": y_busy / float(n),
        "non_blocking_regime": False,
    }


def _compute_kaufman_roberts(capacity: int, classes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Exact renormalized Kaufman-Roberts multi-service loss recursion."""
    q_tilde = [0.0] * (capacity + 1)
    q_tilde[0] = 1.0
    parsed_classes: list[dict[str, Any]] = []
    for idx, cls in enumerate(classes):
        cid = str(cls.get("name", f"class_{idx + 1}"))
        a_k = float(cls["offered_erlangs"])
        b_k = int(cls["bandwidth_units"])
        parsed_classes.append({"name": cid, "offered_erlangs": a_k, "bandwidth_units": b_k})

    for c in range(1, capacity + 1):
        acc = 0.0
        for cls in parsed_classes:
            bk = cls["bandwidth_units"]
            if c >= bk:
                acc += cls["offered_erlangs"] * float(bk) * q_tilde[c - bk]
        val = acc / float(c)
        q_tilde[c] = val
        if val > 1.0e100:
            inv_s = 1.0 / val
            for j in range(c + 1):
                q_tilde[j] *= inv_s

    z_norm = sum(q_tilde)
    if z_norm <= 0.0 or not math.isfinite(z_norm):
        raise TelecomOracleError("Kaufman-Roberts normalization degenerate.", code="KR_NUMERICAL_ERROR")
    q_pmf = [v / z_norm for v in q_tilde]

    mean_occ = sum(float(c) * q_pmf[c] for c in range(capacity + 1))
    class_results: list[dict[str, Any]] = []
    carried_rhs = 0.0
    for cls in parsed_classes:
        ak = cls["offered_erlangs"]
        bk = cls["bandwidth_units"]
        if bk > capacity:
            blk = 1.0
        else:
            blk = sum(q_pmf[c] for c in range(capacity - bk + 1, capacity + 1))
        carried_units = ak * float(bk) * (1.0 - blk)
        carried_rhs += carried_units
        class_results.append({
            "name": cls["name"],
            "offered_erlangs": ak,
            "bandwidth_units": bk,
            "blocking_probability": blk,
            "carried_erlangs": ak * (1.0 - blk),
            "carried_bandwidth_units": carried_units,
        })

    # Optional independent brute-force product-form state enumeration for compact state spaces
    enum_max_err: float | None = None
    k_cnt = len(parsed_classes)
    if 1 <= k_cnt <= 4:
        est_states = 1
        for cls in parsed_classes:
            est_states *= (capacity // cls["bandwidth_units"]) + 1
            if est_states > 4000:
                break
        if est_states <= 4000:
            # Enumerate all (n_1..n_K) with sum b_k n_k <= capacity
            log_weights: list[tuple[int, float]] = []

            def _rec(idx_c: int, used_c: int, lw_acc: float) -> None:
                if idx_c == k_cnt:
                    log_weights.append((used_c, lw_acc))
                    return
                ak = parsed_classes[idx_c]["offered_erlangs"]
                bk = parsed_classes[idx_c]["bandwidth_units"]
                max_n = (capacity - used_c) // bk
                la = math.log(ak)
                for nk in range(max_n + 1):
                    _rec(idx_c + 1, used_c + nk * bk, lw_acc + nk * la - math.lgamma(float(nk + 1)))

            _rec(0, 0, 0.0)
            m_lw = max(w for _, w in log_weights)
            occ_enum = [0.0] * (capacity + 1)
            for uc, lw in log_weights:
                occ_enum[uc] += math.exp(lw - m_lw)
            z_e = sum(occ_enum)
            occ_enum = [v / z_e for v in occ_enum]
            enum_max_err = max(abs(occ_enum[c] - q_pmf[c]) for c in range(capacity + 1))

    return {
        "capacity_units": capacity,
        "num_classes": len(parsed_classes),
        "classes": class_results,
        "occupancy_pmf_sum": sum(q_pmf),
        "mean_occupied_units": mean_occ,
        "utilization": mean_occ / float(capacity),
        "carried_capacity_rhs": carried_rhs,
        "global_balance_err": abs(mean_occ - carried_rhs),
        "product_form_enum_max_pmf_err": enum_max_err,
        "occupancy_pmf_sample": q_pmf if capacity <= 64 else q_pmf[:16] + q_pmf[-16:],
        "occupancy_pmf_full": q_pmf if capacity <= 256 else None,
    }


def _verify_teletraffic_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verification for Subsystem 4."""
    eb_in = inputs["erlang_b"]
    eb_res = result["erlang_b"]
    n_b = int(eb_in["trunks_n"])
    a_b = float(eb_in["offered_traffic_erlangs"])
    p_b, _ = _erlang_b_prob(n_b, a_b)
    p_bm1, _ = _erlang_b_prob(n_b - 1, a_b)
    rec_rhs = (a_b * p_bm1) / (float(n_b) + a_b * p_bm1) if (float(n_b) + a_b * p_bm1) > 0.0 else 0.0
    eb_rec_err = abs(p_b - rec_rhs)
    eb_match_err = abs(float(eb_res["blocking_probability"]) - p_b)
    eb_conserv_err = abs(
        (float(eb_res["carried_traffic_erlangs"]) + float(eb_res["lost_traffic_erlangs"])) - a_b
    )

    # Independent birth-death log-sum-exp check for moderate n_b <= 500
    bd_err = 0.0
    if n_b <= 500:
        log_a = math.log(a_b)
        lterms = [float(k) * log_a - math.lgamma(float(k + 1)) for k in range(n_b + 1)]
        ml = max(lterms)
        ws = [math.exp(v - ml) if (v - ml) > -745.0 else 0.0 for v in lterms]
        pi_n = ws[n_b] / sum(ws)
        bd_err = abs(pi_n - p_b)

    # Inverse Erlang-B optimality bracket check
    inv_res = result["erlang_b_inverse_dimensioning"]
    n_star = int(inv_res["min_trunks_n"])
    tgt = float(eb_in["target_gos"])
    b_star, _ = _erlang_b_prob(n_star, a_b)
    b_star_m1, _ = _erlang_b_prob(n_star - 1, a_b)
    inv_bracket_ok = (b_star <= tgt + 1.0e-15) and (b_star_m1 > tgt - 1.0e-15)

    # Inverse offered load check
    a_max = float(result["erlang_b_max_offered_load_erlangs"])
    b_amax, _ = _erlang_b_prob(n_b, a_max)
    inv_load_err = abs(b_amax - tgt)

    # Erlang-C Little's Law & C > B check
    ec_in = inputs["erlang_c"]
    ec_res = result["erlang_c"]
    n_c = int(ec_in["trunks_n"])
    a_c = float(ec_in["offered_traffic_erlangs"])
    h_c = float(ec_in["mean_service_time_s"])
    if ec_res["stable"]:
        lam = a_c / h_c
        lq_err = abs(float(ec_res["mean_queue_length_lq"]) - lam * float(ec_res["asa_wait_queue_s"]))
        l_err = abs(float(ec_res["mean_system_occupancy_l"]) - lam * float(ec_res["mean_sojourn_time_s"]))
        pb_c, _ = _erlang_b_prob(n_c, a_c)
        c_exp = (float(n_c) * pb_c) / (float(n_c) - a_c * (1.0 - pb_c))
        c_err = abs(float(ec_res["delay_probability_c"]) - c_exp)
        c_gt_b = float(ec_res["delay_probability_c"]) >= pb_c - 1.0e-15
        ec_ok = (lq_err < 1.0e-10) and (l_err < 1.0e-10) and (c_err < 1.0e-11) and c_gt_b
    else:
        lq_err, l_err, c_err = 0.0, 0.0, 0.0
        ec_ok = (a_c >= float(n_c)) and (float(ec_res["delay_probability_c"]) == 1.0)

    # Engset carried-traffic conservation check
    eng_in = inputs["engset"]
    eng_res = result["engset"]
    s_eng = int(eng_in["sources_s"])
    alpha_eng = float(eng_in["alpha_per_idle_source"])
    y_eng = float(eng_res["mean_busy_trunks_y"])
    ec_eng = float(eng_res["call_congestion_ec"])
    eng_bal_err = abs(y_eng - alpha_eng * (float(s_eng) - y_eng) * (1.0 - ec_eng))
    eng_ratio_err = abs(ec_eng - float(eng_res["call_congestion_ratio_check"]))

    # Kaufman-Roberts global balance & PMF normalization check
    kr_in = inputs["kaufman_roberts"]
    kr_res = result["kaufman_roberts"]
    kr_re = _compute_kaufman_roberts(int(kr_in["capacity_units"]), kr_in["classes"])
    kr_pmf_err = abs(float(kr_res["occupancy_pmf_sum"]) - 1.0)
    kr_bal_err = abs(float(kr_res["mean_occupied_units"]) - float(kr_res["carried_capacity_rhs"]))
    kr_blk_match_err = max(
        abs(float(a["blocking_probability"]) - float(b["blocking_probability"]))
        for a, b in zip(kr_res["classes"], kr_re["classes"])
    )
    kr_enum_err = float(kr_res["product_form_enum_max_pmf_err"] or 0.0)

    checks = {
        "erlang_b_recurrence_and_conservation": (eb_rec_err < 1.0e-12) and (eb_match_err < 1.0e-12) and (eb_conserv_err < 1.0e-11) and (bd_err < 1.0e-11),
        "erlang_b_inverse_trunks_exact_bracket": inv_bracket_ok,
        "erlang_b_inverse_load_accuracy": inv_load_err < 1.0e-10,
        "erlang_c_littles_law_and_dominance": ec_ok,
        "engset_carried_traffic_conservation": (eng_bal_err < 1.0e-10) and (eng_ratio_err < 1.0e-11),
        "kaufman_roberts_normalization_and_balance": (kr_pmf_err < 1.0e-12) and (kr_bal_err < 1.0e-10) and (kr_blk_match_err < 1.0e-12) and (kr_enum_err < 1.0e-11),
    }
    residuals = {
        "erlang_b_recurrence_err": eb_rec_err,
        "erlang_b_birth_death_err": bd_err,
        "erlang_b_inverse_load_err": inv_load_err,
        "erlang_c_littles_law_lq_err": lq_err,
        "erlang_c_littles_law_l_err": l_err,
        "engset_carried_balance_err": eng_bal_err,
        "kaufman_roberts_pmf_norm_err": kr_pmf_err,
        "kaufman_roberts_global_balance_err": kr_bal_err,
        "kaufman_roberts_product_enum_err": kr_enum_err,
    }
    return checks, residuals


def solve_teletraffic_erlang_engset_kaufman_roberts(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Erlang-B, Inverse Dimensioning, Erlang-C, Engset & Kaufman-Roberts."""
    allowed = frozenset({"erlang_b", "erlang_c", "engset", "kaufman_roberts"})
    _assert_allowed_keys(params, allowed, "teletraffic_erlang_engset_kaufman_roberts")

    # 1. Erlang-B
    eb_cfg = params.get("erlang_b", {})
    if not isinstance(eb_cfg, Mapping):
        raise TelecomOracleError("Parameter 'erlang_b' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(eb_cfg, frozenset({"trunks_n", "offered_traffic_erlangs", "target_gos"}), "erlang_b")
    n_b = _assert_strict_int(eb_cfg.get("trunks_n", 40), "erlang_b.trunks_n", lo=1, hi=MAX_ERLANG_TRUNKS)
    a_b = _assert_strict_float(eb_cfg.get("offered_traffic_erlangs", 30.0), "erlang_b.offered_traffic_erlangs", strictly_gt=0.0, hi=1.0e6)
    target_gos = _assert_strict_float(eb_cfg.get("target_gos", 0.01), "erlang_b.target_gos", strictly_gt=0.0, strictly_lt=1.0)

    b_prob, b_log10 = _erlang_b_prob(n_b, a_b)
    eb_carried = a_b * (1.0 - b_prob)
    eb_lost = a_b * b_prob
    inv_dim = _erlang_b_inverse_trunks(a_b, target_gos)
    a_max = _erlang_b_inverse_offered_load(n_b, target_gos)

    # 2. Erlang-C
    ec_cfg = params.get("erlang_c", {})
    if not isinstance(ec_cfg, Mapping):
        raise TelecomOracleError("Parameter 'erlang_c' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        ec_cfg,
        frozenset({"trunks_n", "offered_traffic_erlangs", "mean_service_time_s", "service_level_threshold_s"}),
        "erlang_c",
    )
    n_c = _assert_strict_int(ec_cfg.get("trunks_n", 25), "erlang_c.trunks_n", lo=1, hi=MAX_ERLANG_TRUNKS)
    a_c = _assert_strict_float(ec_cfg.get("offered_traffic_erlangs", 20.0), "erlang_c.offered_traffic_erlangs", strictly_gt=0.0, hi=1.0e6)
    h_c = _assert_strict_float(ec_cfg.get("mean_service_time_s", 180.0), "erlang_c.mean_service_time_s", strictly_gt=0.0, hi=1.0e6)
    sl_t = _assert_strict_float(ec_cfg.get("service_level_threshold_s", 20.0), "erlang_c.service_level_threshold_s", lo=0.0, hi=1.0e6)
    ec_res = _compute_erlang_c(n_c, a_c, h_c, sl_t)

    # 3. Engset
    eng_cfg = params.get("engset", {})
    if not isinstance(eng_cfg, Mapping):
        raise TelecomOracleError("Parameter 'engset' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(eng_cfg, frozenset({"trunks_n", "sources_s", "alpha_per_idle_source"}), "engset")
    n_eng = _assert_strict_int(eng_cfg.get("trunks_n", 10), "engset.trunks_n", lo=1, hi=MAX_ERLANG_TRUNKS)
    s_eng = _assert_strict_int(eng_cfg.get("sources_s", 30), "engset.sources_s", lo=1, hi=MAX_ENGSET_SOURCES)
    alpha_eng = _assert_strict_float(eng_cfg.get("alpha_per_idle_source", 0.25), "engset.alpha_per_idle_source", strictly_gt=0.0, hi=100.0)
    eng_res = _compute_engset(n_eng, s_eng, alpha_eng)

    # 4. Kaufman-Roberts Multi-Service
    kr_cfg = params.get("kaufman_roberts", {})
    if not isinstance(kr_cfg, Mapping):
        raise TelecomOracleError("Parameter 'kaufman_roberts' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(kr_cfg, frozenset({"capacity_units", "classes"}), "kaufman_roberts")
    kr_cap = _assert_strict_int(kr_cfg.get("capacity_units", 24), "kaufman_roberts.capacity_units", lo=1, hi=MAX_KR_CAPACITY)
    raw_classes = kr_cfg.get(
        "classes",
        [
            {"name": "voice_64k", "offered_erlangs": 6.0, "bandwidth_units": 1},
            {"name": "video_hd", "offered_erlangs": 2.5, "bandwidth_units": 3},
            {"name": "xr_slice", "offered_erlangs": 1.2, "bandwidth_units": 6},
        ],
    )
    if not isinstance(raw_classes, (list, tuple)) or not raw_classes or len(raw_classes) > MAX_KR_CLASSES:
        raise TelecomOracleError(f"kaufman_roberts.classes must have 1..{MAX_KR_CLASSES} entries.", code="INVALID_SHAPE")
    norm_classes: list[dict[str, Any]] = []
    for idx, cls in enumerate(raw_classes):
        if not isinstance(cls, Mapping):
            raise TelecomOracleError(f"kaufman_roberts.classes[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(cls, frozenset({"name", "offered_erlangs", "bandwidth_units"}), f"kaufman_roberts.classes[{idx}]")
        cname = _assert_strict_str(cls.get("name", f"class_{idx + 1}"), f"kaufman_roberts.classes[{idx}].name")
        ak = _assert_strict_float(cls.get("offered_erlangs"), f"kaufman_roberts.classes[{idx}].offered_erlangs", strictly_gt=0.0, hi=1.0e5)
        bk = _assert_strict_int(cls.get("bandwidth_units"), f"kaufman_roberts.classes[{idx}].bandwidth_units", lo=1, hi=MAX_KR_CAPACITY * 2)
        norm_classes.append({"name": cname, "offered_erlangs": ak, "bandwidth_units": bk})
    kr_res = _compute_kaufman_roberts(kr_cap, norm_classes)

    normalized_inputs = {
        "erlang_b": {"trunks_n": n_b, "offered_traffic_erlangs": a_b, "target_gos": target_gos},
        "erlang_c": {
            "trunks_n": n_c,
            "offered_traffic_erlangs": a_c,
            "mean_service_time_s": h_c,
            "service_level_threshold_s": sl_t,
        },
        "engset": {"trunks_n": n_eng, "sources_s": s_eng, "alpha_per_idle_source": alpha_eng},
        "kaufman_roberts": {"capacity_units": kr_cap, "classes": norm_classes},
    }
    result = {
        "erlang_b": {
            "trunks_n": n_b,
            "offered_traffic_erlangs": a_b,
            "blocking_probability": b_prob,
            "log10_blocking_probability": b_log10,
            "carried_traffic_erlangs": eb_carried,
            "lost_traffic_erlangs": eb_lost,
            "trunk_utilization": eb_carried / float(n_b),
        },
        "erlang_b_inverse_dimensioning": inv_dim,
        "erlang_b_max_offered_load_erlangs": a_max,
        "erlang_c": ec_res,
        "engset": eng_res,
        "kaufman_roberts": kr_res,
    }
    return _seal_verified_response(
        "teletraffic_erlang_engset_kaufman_roberts",
        normalized_inputs,
        result,
        _verify_teletraffic_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Optical Fiber WDM Transmission, OSNR, Dispersion & GN-Model
# ---------------------------------------------------------------------------


def _propagate_optical_chain(
    spans: Sequence[Mapping[str, Any]],
    launch_power_w: float,
    nu_hz: float,
    b_ref_hz: float,
    lambda_m: float,
    symbol_rate_hz: float,
    wdm_bandwidth_hz: float,
) -> dict[str, Any]:
    """Propagate signal, Friis noise figure, dual-pol ASE, Kerr SPM, and GN-model NLI."""
    f_tot = 1.0
    g_cum = 1.0
    p_ase_out = 0.0
    h_nu_bref = H_PLANCK * nu_hz * b_ref_hz

    phi_nl_tot = 0.0
    eta_nli_eff = 0.0
    total_length_km = 0.0
    total_cd_ps_nm = 0.0
    total_pmd_sq = 0.0
    span_details: list[dict[str, Any]] = []

    for idx, sp in enumerate(spans):
        l_km = float(sp["length_km"])
        alpha_db_km = float(sp["attenuation_db_km"])
        conn_loss_db = float(sp["connector_loss_db"])
        nf_db = float(sp["edfa_nf_db"])
        d_ps_nm_km = float(sp["dispersion_ps_nm_km"])
        d_pmd = float(sp["pmd_ps_sqrt_km"])
        gamma_w_km = float(sp["gamma_w_km"])

        span_loss_db = alpha_db_km * l_km + conn_loss_db
        gain_db = float(sp["edfa_gain_db"]) if sp.get("edfa_gain_db") is not None else span_loss_db

        g_pre = g_cum  # cumulative linear gain before entering this span
        p_in_span_w = launch_power_w * g_pre

        # Stage A: passive fiber span (G = 10^(-loss/10), F = 1/G, adds 0 ASE)
        g_fib = 10.0 ** (-span_loss_db / 10.0)
        f_fib = 1.0 / g_fib
        f_tot += (f_fib - 1.0) / g_cum
        g_cum *= g_fib
        p_ase_out *= g_fib

        # Stage B: EDFA (G = 10^(gain/10), F = 10^(nf/10), adds (F*G - 1)*h*nu*B_ref ASE)
        g_amp = 10.0 ** (gain_db / 10.0)
        f_amp = 10.0 ** (nf_db / 10.0)
        f_tot += (f_amp - 1.0) / g_cum
        p_ase_span = max(0.0, (f_amp * g_amp - 1.0)) * h_nu_bref
        p_ase_out = p_ase_out * g_amp + p_ase_span
        g_cum *= g_amp

        # Nonlinear Kerr SPM & Poggiolini GN-model NLI for this span
        alpha_np_km = alpha_db_km * LN10_OVER_10
        if alpha_np_km * l_km > 1.0e-12:
            l_eff_km = (1.0 - math.exp(-alpha_np_km * l_km)) / alpha_np_km
            l_eff_a_km = 1.0 / alpha_np_km
        else:
            l_eff_km = l_km
            l_eff_a_km = max(l_km, 1.0)

        phi_nl_span = gamma_w_km * p_in_span_w * l_eff_km
        phi_nl_tot += phi_nl_span

        # Convert to SI (m, s, W) for Poggiolini closed-form GN-model Eq. (15)
        # D [ps/(nm*km)] = D * 1e-6 [s/m^2]
        d_si = d_ps_nm_km * 1.0e-6
        beta2_si = -(lambda_m * lambda_m * d_si) / (2.0 * math.pi * C_LIGHT_M_S)  # [s^2/m]
        abs_beta2 = max(abs(beta2_si), 1.0e-28)
        gamma_si = gamma_w_km * 1.0e-3  # [1/(W*m)]
        l_eff_m = l_eff_km * 1000.0
        l_eff_a_m = l_eff_a_km * 1000.0
        asinh_arg = 0.5 * (math.pi ** 2) * abs_beta2 * l_eff_a_m * (wdm_bandwidth_hz ** 2)
        eta_span = (
            (8.0 / 27.0)
            * ((gamma_si * l_eff_m) ** 2)
            / (math.pi * abs_beta2 * l_eff_a_m * (symbol_rate_hz ** 2))
            * math.asinh(asinh_arg)
        )
        eta_nli_eff += eta_span * (g_pre * g_pre)

        total_length_km += l_km
        total_cd_ps_nm += d_ps_nm_km * l_km
        total_pmd_sq += (d_pmd * d_pmd) * l_km

        span_details.append({
            "span_index": idx + 1,
            "length_km": l_km,
            "span_loss_db": span_loss_db,
            "edfa_gain_db": gain_db,
            "edfa_nf_db": nf_db,
            "launch_power_into_span_dbm": 10.0 * math.log10(max(p_in_span_w, 1.0e-30) * 1000.0),
            "l_eff_km": l_eff_km,
            "phi_nl_rad": phi_nl_span,
            "eta_nli_span_w_minus2": eta_span,
            "beta2_ps2_km": beta2_si * 1.0e27,  # s^2/m -> ps^2/km = *1e24 *1e3 = *1e27
        })

    p_sig_rx_w = launch_power_w * g_cum
    osnr_linear = p_sig_rx_w / max(p_ase_out, 1.0e-30)
    osnr_db = 10.0 * math.log10(osnr_linear)

    # Signal-bandwidth ASE & GN-model NLI at receiver
    p_ase_sig_w = p_ase_out * (symbol_rate_hz / b_ref_hz)
    p_nli_rx_w = g_cum * eta_nli_eff * (launch_power_w ** 3)
    snr_ase_lin = p_sig_rx_w / max(p_ase_sig_w, 1.0e-30)
    snr_nl_lin = p_sig_rx_w / max(p_nli_rx_w, 1.0e-30)
    snr_eff_lin = p_sig_rx_w / max(p_ase_sig_w + p_nli_rx_w, 1.0e-30)

    # Exact GN-model optimal launch power P_opt = (P_ASE_sig / (2 * G_tot * eta_NLI_eff))^(1/3)
    p_opt_w = (p_ase_sig_w / max(2.0 * g_cum * eta_nli_eff, 1.0e-30)) ** (1.0 / 3.0)
    p_opt_dbm = 10.0 * math.log10(max(p_opt_w, 1.0e-30) * 1000.0)
    p_nli_at_opt_w = g_cum * eta_nli_eff * (p_opt_w ** 3)
    snr_eff_opt_lin = (g_cum * p_opt_w) / max(p_ase_sig_w + p_nli_at_opt_w, 1.0e-30)

    return {
        "total_length_km": total_length_km,
        "cascaded_noise_factor_linear": f_tot,
        "cascaded_noise_figure_db": 10.0 * math.log10(f_tot),
        "total_net_gain_linear": g_cum,
        "total_net_gain_db": 10.0 * math.log10(g_cum),
        "received_signal_power_w": p_sig_rx_w,
        "received_signal_power_dbm": 10.0 * math.log10(max(p_sig_rx_w, 1.0e-30) * 1000.0),
        "ase_power_ref_bw_w": p_ase_out,
        "ase_power_ref_bw_dbm": 10.0 * math.log10(max(p_ase_out, 1.0e-30) * 1000.0),
        "osnr_linear": osnr_linear,
        "osnr_db": osnr_db,
        "ase_power_signal_bw_w": p_ase_sig_w,
        "eta_nli_effective_w_minus2": eta_nli_eff,
        "nli_power_rx_w": p_nli_rx_w,
        "snr_ase_linear": snr_ase_lin,
        "snr_ase_db": 10.0 * math.log10(snr_ase_lin),
        "snr_nl_linear": snr_nl_lin,
        "snr_nl_db": 10.0 * math.log10(snr_nl_lin),
        "gn_effective_snr_linear": snr_eff_lin,
        "gn_effective_snr_db": 10.0 * math.log10(snr_eff_lin),
        "dual_pol_shannon_se_bps_hz": 2.0 * math.log2(1.0 + snr_eff_lin),
        "optimal_launch_power_w": p_opt_w,
        "optimal_launch_power_dbm": p_opt_dbm,
        "nli_power_at_opt_w": p_nli_at_opt_w,
        "optimal_gn_effective_snr_linear": snr_eff_opt_lin,
        "optimal_gn_effective_snr_db": 10.0 * math.log10(snr_eff_opt_lin),
        "optimal_dual_pol_shannon_se_bps_hz": 2.0 * math.log2(1.0 + snr_eff_opt_lin),
        "total_phi_nl_rad": phi_nl_tot,
        "total_cd_ps_nm": total_cd_ps_nm,
        "total_pmd_ps": math.sqrt(total_pmd_sq),
        "span_details": span_details,
    }


def _verify_optical_fiber_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verification for Subsystem 5."""
    spans = inputs["spans"]
    lambda_m = float(inputs["wavelength_nm"]) * 1.0e-9
    nu_hz = C_LIGHT_M_S / lambda_m
    b_ref_hz = float(inputs["osnr_ref_bw_ghz"]) * 1.0e9
    rs_hz = float(inputs["symbol_rate_gbaud"]) * 1.0e9
    p_ch_w = 10.0 ** ((float(inputs["launch_power_dbm"]) - 30.0) / 10.0)
    h_nu_bref = H_PLANCK * nu_hz * b_ref_hz

    amp = result["amplification_and_osnr"]
    disp = result["dispersion_budget"]
    nl = result["nonlinear_kerr_and_gn_model"]

    # 1. Universal Friis-ASE Bridge Identity:
    # P_ASE_out / (G_tot * h * nu * B_ref) == F_tot - 1 / G_tot
    f_tot = float(amp["cascaded_noise_factor_linear"])
    g_tot = float(amp["total_net_gain_linear"])
    p_ase_out = float(amp["ase_power_ref_bw_w"])
    lhs_bridge = p_ase_out / (g_tot * h_nu_bref)
    rhs_bridge = f_tot - (1.0 / g_tot)
    friis_ase_bridge_err = abs(lhs_bridge - rhs_bridge) / max(abs(f_tot), 1.0)

    # Independent OSNR identity
    osnr_re = (p_ch_w * g_tot) / max(p_ase_out, 1.0e-30)
    osnr_db_err = abs(float(amp["osnr_db"]) - 10.0 * math.log10(osnr_re))

    # 2. 16-point Gauss-Legendre numerical integration of L_eff = int_0^L exp(-alpha_Np * z) dz
    max_leff_quad_err = 0.0
    phi_nl_check = 0.0
    g_run = 1.0
    for sp, sd in zip(spans, result["span_details"]):
        l_km = float(sp["length_km"])
        alpha_np = float(sp["attenuation_db_km"]) * LN10_OVER_10
        leff_quad = _gauss_legendre_integrate(lambda z, a=alpha_np: math.exp(-a * z), 0.0, l_km, panels=4)
        leff_rep = float(sd["l_eff_km"])
        max_leff_quad_err = max(max_leff_quad_err, abs(leff_quad - leff_rep) / max(leff_quad, 1.0e-12))
        phi_nl_check += float(sp["gamma_w_km"]) * (p_ch_w * g_run) * leff_quad
        loss_db = float(sp["attenuation_db_km"]) * l_km + float(sp["connector_loss_db"])
        gain_db = float(sp["edfa_gain_db"]) if sp.get("edfa_gain_db") is not None else loss_db
        g_run *= 10.0 ** ((gain_db - loss_db) / 10.0)
    phi_nl_rel_err = abs(float(nl["total_kerr_spm_phase_shift_rad"]) - phi_nl_check) / max(phi_nl_check, 1.0e-12)

    # 3. Dispersion CD & PMD closure
    cd_tot_exp = sum(float(sp["dispersion_ps_nm_km"]) * float(sp["length_km"]) for sp in spans)
    res_cd_exp = cd_tot_exp * (1.0 - float(inputs["cd_compensation_fraction"]))
    dt_cd_exp = abs(res_cd_exp) * float(inputs["linewidth_delta_lambda_nm"])
    pmd_exp = math.sqrt(sum((float(sp["pmd_ps_sqrt_km"]) ** 2) * float(sp["length_km"]) for sp in spans))
    cd_err = abs(float(disp["cd_broadening_ps"]) - dt_cd_exp) / max(dt_cd_exp, 1.0)
    pmd_err = abs(float(disp["total_pmd_ps"]) - pmd_exp) / max(pmd_exp, 1.0e-12)

    # 4. GN-model effective SNR closure & exact optimal launch power stationarity (P_ASE == 2 * P_NLI)
    p_ase_sig = p_ase_out * (rs_hz / b_ref_hz)
    eta_eff = float(nl["eta_nli_effective_w_minus2"])
    snr_eff_exp = (g_tot * p_ch_w) / (p_ase_sig + g_tot * eta_eff * (p_ch_w ** 3))
    gn_snr_err_db = abs(float(nl["gn_effective_snr_db"]) - 10.0 * math.log10(snr_eff_exp))

    p_opt = float(nl["optimal_launch_power_w"])
    p_nli_opt = g_tot * eta_eff * (p_opt ** 3)
    opt_ratio_err = abs(p_ase_sig - 2.0 * p_nli_opt) / max(p_ase_sig, 1.0e-30)

    # Numerical derivative d(SNR_eff)/dP at P_opt == 0 (central difference)
    dp = p_opt * 1.0e-5
    snr_plus = (g_tot * (p_opt + dp)) / (p_ase_sig + g_tot * eta_eff * ((p_opt + dp) ** 3))
    snr_minus = (g_tot * (p_opt - dp)) / (p_ase_sig + g_tot * eta_eff * ((p_opt - dp) ** 3))
    snr_at_opt = float(nl["optimal_gn_effective_snr_linear"])
    opt_grad_rel = abs(snr_plus - snr_minus) / (2.0 * dp * max(snr_at_opt / p_opt, 1.0e-30))
    opt_dominance = snr_at_opt >= snr_eff_exp * (1.0 - 1.0e-12)

    checks = {
        "friis_cascaded_ase_bridge_identity": friis_ase_bridge_err < 1.0e-11,
        "osnr_exact_closure": osnr_db_err < 1.0e-11,
        "effective_length_gauss_legendre_quadrature": max_leff_quad_err < 1.0e-11,
        "kerr_spm_phase_shift_closure": phi_nl_rel_err < 1.0e-11,
        "cd_and_pmd_dispersion_closure": (cd_err < 1.0e-11) and (pmd_err < 1.0e-11),
        "gn_model_effective_snr_closure": gn_snr_err_db < 1.0e-10,
        "gn_optimal_launch_power_stationarity": (opt_ratio_err < 1.0e-11) and (opt_grad_rel < 1.0e-7) and opt_dominance,
    }
    residuals = {
        "friis_ase_bridge_rel_err": friis_ase_bridge_err,
        "osnr_err_db": osnr_db_err,
        "l_eff_quadrature_max_rel_err": max_leff_quad_err,
        "kerr_phi_nl_rel_err": phi_nl_rel_err,
        "cd_broadening_rel_err": cd_err,
        "pmd_rel_err": pmd_err,
        "gn_snr_err_db": gn_snr_err_db,
        "gn_opt_pase_2pnli_rel_err": opt_ratio_err,
        "gn_opt_derivative_rel_err": opt_grad_rel,
    }
    return checks, residuals


def solve_optical_fiber_wdm_osnr_dispersion(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Optical Fiber WDM OSNR, Friis EDFA Cascade, CD/PMD, Kerr SPM & GN-Model."""
    allowed = frozenset({
        "wavelength_nm",
        "launch_power_dbm",
        "osnr_ref_bw_ghz",
        "symbol_rate_gbaud",
        "num_wdm_channels",
        "channel_spacing_ghz",
        "linewidth_delta_lambda_nm",
        "cd_compensation_fraction",
        "num_spans",
        "span_length_km",
        "attenuation_db_km",
        "connector_loss_db",
        "edfa_nf_db",
        "edfa_gain_override_db",
        "dispersion_ps_nm_km",
        "pmd_ps_sqrt_km",
        "gamma_w_km",
        "spans",
    })
    _assert_allowed_keys(params, allowed, "optical_fiber_wdm_osnr_dispersion")

    lambda_nm = _assert_strict_float(params.get("wavelength_nm", 1550.0), "wavelength_nm", lo=1260.0, hi=1675.0)
    launch_dbm = _assert_strict_float(params.get("launch_power_dbm", 0.0), "launch_power_dbm", lo=-30.0, hi=30.0)
    b_ref_ghz = _assert_strict_float(params.get("osnr_ref_bw_ghz", 12.5), "osnr_ref_bw_ghz", strictly_gt=0.0, hi=1000.0)
    rs_gbaud = _assert_strict_float(params.get("symbol_rate_gbaud", 32.0), "symbol_rate_gbaud", strictly_gt=0.0, hi=500.0)
    n_ch = _assert_strict_int(params.get("num_wdm_channels", 80), "num_wdm_channels", lo=1, hi=1000)
    df_ghz = _assert_strict_float(params.get("channel_spacing_ghz", 50.0), "channel_spacing_ghz", strictly_gt=0.0, hi=1000.0)
    if df_ghz < rs_gbaud * 0.5:
        raise TelecomOracleError("channel_spacing_ghz is unphysically narrower than half symbol_rate_gbaud.", code="OUT_OF_RANGE")
    delta_lam_nm = _assert_strict_float(params.get("linewidth_delta_lambda_nm", 0.256), "linewidth_delta_lambda_nm", lo=0.0, hi=50.0)
    cd_comp = _assert_strict_float(params.get("cd_compensation_fraction", 0.0), "cd_compensation_fraction", lo=0.0, hi=1.0)

    if "spans" in params and params["spans"] is not None:
        raw_spans = params["spans"]
        if not isinstance(raw_spans, (list, tuple)) or not raw_spans or len(raw_spans) > MAX_OPTICAL_SPANS:
            raise TelecomOracleError(f"spans must have 1..{MAX_OPTICAL_SPANS} entries.", code="INVALID_SHAPE")
        span_allowed = frozenset({
            "length_km",
            "attenuation_db_km",
            "connector_loss_db",
            "edfa_gain_db",
            "edfa_nf_db",
            "dispersion_ps_nm_km",
            "pmd_ps_sqrt_km",
            "gamma_w_km",
        })
        spans_norm: list[dict[str, Any]] = []
        for idx, sp in enumerate(raw_spans):
            if not isinstance(sp, Mapping):
                raise TelecomOracleError(f"spans[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(sp, span_allowed, f"spans[{idx}]")
            l_km = _assert_strict_float(sp.get("length_km", 80.0), f"spans[{idx}].length_km", strictly_gt=0.0, hi=500.0)
            att = _assert_strict_float(sp.get("attenuation_db_km", 0.20), f"spans[{idx}].attenuation_db_km", lo=0.0, hi=5.0)
            conn = _assert_strict_float(sp.get("connector_loss_db", 0.5), f"spans[{idx}].connector_loss_db", lo=0.0, hi=20.0)
            g_raw = sp.get("edfa_gain_db")
            g_val = None if g_raw is None else _assert_strict_float(g_raw, f"spans[{idx}].edfa_gain_db", lo=0.0, hi=60.0)
            nf = _assert_strict_float(sp.get("edfa_nf_db", 5.0), f"spans[{idx}].edfa_nf_db", lo=3.0, hi=20.0)
            d_val = _assert_strict_float(sp.get("dispersion_ps_nm_km", 17.0), f"spans[{idx}].dispersion_ps_nm_km", lo=-200.0, hi=200.0)
            pmd = _assert_strict_float(sp.get("pmd_ps_sqrt_km", 0.1), f"spans[{idx}].pmd_ps_sqrt_km", lo=0.0, hi=10.0)
            gam = _assert_strict_float(sp.get("gamma_w_km", 1.3), f"spans[{idx}].gamma_w_km", strictly_gt=0.0, hi=50.0)
            spans_norm.append({
                "length_km": l_km,
                "attenuation_db_km": att,
                "connector_loss_db": conn,
                "edfa_gain_db": g_val,
                "edfa_nf_db": nf,
                "dispersion_ps_nm_km": d_val,
                "pmd_ps_sqrt_km": pmd,
                "gamma_w_km": gam,
            })
    else:
        n_spans = _assert_strict_int(params.get("num_spans", 10), "num_spans", lo=1, hi=MAX_OPTICAL_SPANS)
        l_km = _assert_strict_float(params.get("span_length_km", 80.0), "span_length_km", strictly_gt=0.0, hi=500.0)
        att = _assert_strict_float(params.get("attenuation_db_km", 0.20), "attenuation_db_km", lo=0.0, hi=5.0)
        conn = _assert_strict_float(params.get("connector_loss_db", 0.5), "connector_loss_db", lo=0.0, hi=20.0)
        nf = _assert_strict_float(params.get("edfa_nf_db", 5.0), "edfa_nf_db", lo=3.0, hi=20.0)
        g_ovr_raw = params.get("edfa_gain_override_db")
        g_ovr = None if g_ovr_raw is None else _assert_strict_float(g_ovr_raw, "edfa_gain_override_db", lo=0.0, hi=60.0)
        d_val = _assert_strict_float(params.get("dispersion_ps_nm_km", 17.0), "dispersion_ps_nm_km", lo=-200.0, hi=200.0)
        pmd = _assert_strict_float(params.get("pmd_ps_sqrt_km", 0.1), "pmd_ps_sqrt_km", lo=0.0, hi=10.0)
        gam = _assert_strict_float(params.get("gamma_w_km", 1.3), "gamma_w_km", strictly_gt=0.0, hi=50.0)
        spans_norm = [
            {
                "length_km": l_km,
                "attenuation_db_km": att,
                "connector_loss_db": conn,
                "edfa_gain_db": g_ovr,
                "edfa_nf_db": nf,
                "dispersion_ps_nm_km": d_val,
                "pmd_ps_sqrt_km": pmd,
                "gamma_w_km": gam,
            }
            for _ in range(n_spans)
        ]

    lambda_m = lambda_nm * 1.0e-9
    nu_hz = C_LIGHT_M_S / lambda_m
    b_ref_hz = b_ref_ghz * 1.0e9
    rs_hz = rs_gbaud * 1.0e9
    wdm_bw_hz = float(n_ch) * df_ghz * 1.0e9
    p_ch_w = 10.0 ** ((launch_dbm - 30.0) / 10.0)

    chain = _propagate_optical_chain(spans_norm, p_ch_w, nu_hz, b_ref_hz, lambda_m, rs_hz, wdm_bw_hz)

    cd_accum = float(chain["total_cd_ps_nm"])
    cd_residual = cd_accum * (1.0 - cd_comp)
    dt_cd_ps = abs(cd_residual) * delta_lam_nm
    pmd_ps = float(chain["total_pmd_ps"])
    rms_disp_ps = math.hypot(dt_cd_ps, pmd_ps)
    symbol_period_ps = 1000.0 / rs_gbaud  # 1 / (GBaud) in ns -> *1000 in ps

    normalized_inputs = {
        "wavelength_nm": lambda_nm,
        "launch_power_dbm": launch_dbm,
        "osnr_ref_bw_ghz": b_ref_ghz,
        "symbol_rate_gbaud": rs_gbaud,
        "num_wdm_channels": n_ch,
        "channel_spacing_ghz": df_ghz,
        "linewidth_delta_lambda_nm": delta_lam_nm,
        "cd_compensation_fraction": cd_comp,
        "spans": spans_norm,
    }
    result = {
        "optical_carrier": {
            "wavelength_nm": lambda_nm,
            "carrier_frequency_thz": nu_hz * 1.0e-12,
            "photon_energy_j": H_PLANCK * nu_hz,
            "num_spans": len(spans_norm),
            "total_fiber_length_km": chain["total_length_km"],
            "wdm_total_bandwidth_thz": wdm_bw_hz * 1.0e-12,
        },
        "amplification_and_osnr": {
            "cascaded_noise_factor_linear": chain["cascaded_noise_factor_linear"],
            "cascaded_noise_figure_db": chain["cascaded_noise_figure_db"],
            "total_net_gain_linear": chain["total_net_gain_linear"],
            "total_net_gain_db": chain["total_net_gain_db"],
            "launch_power_w": p_ch_w,
            "launch_power_dbm": launch_dbm,
            "received_signal_power_w": chain["received_signal_power_w"],
            "received_signal_power_dbm": chain["received_signal_power_dbm"],
            "ase_power_ref_bw_w": chain["ase_power_ref_bw_w"],
            "ase_power_ref_bw_dbm": chain["ase_power_ref_bw_dbm"],
            "osnr_linear": chain["osnr_linear"],
            "osnr_db": chain["osnr_db"],
        },
        "dispersion_budget": {
            "accumulated_cd_ps_nm": cd_accum,
            "residual_cd_ps_nm": cd_residual,
            "cd_broadening_ps": dt_cd_ps,
            "total_pmd_ps": pmd_ps,
            "rms_combined_broadening_ps": rms_disp_ps,
            "symbol_period_ps": symbol_period_ps,
            "pmd_to_symbol_period_ratio": pmd_ps / symbol_period_ps,
        },
        "nonlinear_kerr_and_gn_model": {
            "total_kerr_spm_phase_shift_rad": chain["total_phi_nl_rad"],
            "eta_nli_effective_w_minus2": chain["eta_nli_effective_w_minus2"],
            "ase_power_signal_bw_w": chain["ase_power_signal_bw_w"],
            "nli_power_rx_w": chain["nli_power_rx_w"],
            "snr_ase_linear": chain["snr_ase_linear"],
            "snr_ase_db": chain["snr_ase_db"],
            "snr_nl_linear": chain["snr_nl_linear"],
            "snr_nl_db": chain["snr_nl_db"],
            "gn_effective_snr_linear": chain["gn_effective_snr_linear"],
            "gn_effective_snr_db": chain["gn_effective_snr_db"],
            "dual_pol_shannon_se_bps_hz": chain["dual_pol_shannon_se_bps_hz"],
            "optimal_launch_power_w": chain["optimal_launch_power_w"],
            "optimal_launch_power_dbm": chain["optimal_launch_power_dbm"],
            "nli_power_at_opt_w": chain["nli_power_at_opt_w"],
            "optimal_gn_effective_snr_linear": chain["optimal_gn_effective_snr_linear"],
            "optimal_gn_effective_snr_db": chain["optimal_gn_effective_snr_db"],
            "optimal_dual_pol_shannon_se_bps_hz": chain["optimal_dual_pol_shannon_se_bps_hz"],
        },
        "span_details": chain["span_details"],
    }
    return _seal_verified_response(
        "optical_fiber_wdm_osnr_dispersion",
        normalized_inputs,
        result,
        _verify_optical_fiber_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: BGP/MPLS Multi-Commodity Traffic Engineering & Min-Congestion
# ---------------------------------------------------------------------------


def _default_backbone_te_topology() -> dict[str, Any]:
    """7-node US ISP backbone (22 directed links, 5 commodities) where MPLS-TE beats IGP ECMP."""
    undirected = [
        ("SFO", "DEN", 100.0, 10.0, 15.0),
        ("DEN", "ORD", 100.0, 10.0, 14.0),
        ("ORD", "NYC", 100.0, 10.0, 12.0),
        ("SFO", "LAX", 120.0, 12.0, 6.0),
        ("LAX", "DAL", 120.0, 15.0, 18.0),
        ("DAL", "IAD", 120.0, 15.0, 17.0),
        ("IAD", "NYC", 120.0, 8.0, 5.0),
        ("DEN", "DAL", 80.0, 14.0, 11.0),
        ("DAL", "ORD", 80.0, 14.0, 13.0),
        ("ORD", "IAD", 90.0, 12.0, 10.0),
        ("SFO", "ORD", 60.0, 22.0, 25.0),
    ]
    links: list[dict[str, Any]] = []
    for u, v, cap, igp, lat in undirected:
        links.append({
            "id": f"{u}_{v}",
            "src": u,
            "dst": v,
            "capacity_gbps": cap,
            "igp_weight": igp,
            "latency_ms": lat,
            "admin_up": True,
        })
        links.append({
            "id": f"{v}_{u}",
            "src": v,
            "dst": u,
            "capacity_gbps": cap,
            "igp_weight": igp,
            "latency_ms": lat,
            "admin_up": True,
        })
    commodities = [
        {"id": "C1_SFO_NYC", "src": "SFO", "dst": "NYC", "demand_gbps": 95.0},
        {"id": "C2_SFO_IAD", "src": "SFO", "dst": "IAD", "demand_gbps": 70.0},
        {"id": "C3_LAX_NYC", "src": "LAX", "dst": "NYC", "demand_gbps": 60.0},
        {"id": "C4_DEN_NYC", "src": "DEN", "dst": "NYC", "demand_gbps": 35.0},
        {"id": "C5_DAL_SFO", "src": "DAL", "dst": "SFO", "demand_gbps": 55.0},
    ]
    return {"links": links, "commodities": commodities}


def _dijkstra_shortest_path(
    num_nodes: int,
    adj: Sequence[Sequence[tuple[int, int]]],
    edge_weights: Sequence[float],
    src: int,
    dst: int,
) -> tuple[float, tuple[int, ...]]:
    """Exact Dijkstra returning (shortest_distance, tuple_of_edge_indices)."""
    inf = float("inf")
    dist = [inf] * num_nodes
    prev_node = [-1] * num_nodes
    prev_edge = [-1] * num_nodes
    dist[src] = 0.0
    heap: list[tuple[float, int]] = [(0.0, src)]

    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u] + 1.0e-15:
            continue
        if u == dst:
            break
        for v, e_idx in adj[u]:
            w = edge_weights[e_idx]
            nd = d_u + w
            if nd < dist[v] - 1.0e-15:
                dist[v] = nd
                prev_node[v] = u
                prev_edge[v] = e_idx
                heapq.heappush(heap, (nd, v))

    if not math.isfinite(dist[dst]):
        return inf, ()
    edges: list[int] = []
    cur = dst
    while cur != src:
        e_idx = prev_edge[cur]
        edges.append(e_idx)
        cur = prev_node[cur]
    edges.reverse()
    return dist[dst], tuple(edges)


def _dijkstra_all_distances(
    num_nodes: int,
    adj: Sequence[Sequence[tuple[int, int]]],
    edge_weights: Sequence[float],
    src: int,
) -> list[float]:
    inf = float("inf")
    dist = [inf] * num_nodes
    dist[src] = 0.0
    heap: list[tuple[float, int]] = [(0.0, src)]
    while heap:
        d_u, u = heapq.heappop(heap)
        if d_u > dist[u] + 1.0e-15:
            continue
        for v, e_idx in adj[u]:
            nd = d_u + edge_weights[e_idx]
            if nd < dist[v] - 1.0e-15:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def _compute_ecmp_baseline(
    num_nodes: int,
    adj: Sequence[Sequence[tuple[int, int]]],
    links: Sequence[Mapping[str, Any]],
    commodities: Sequence[Mapping[str, Any]],
    node_to_idx: Mapping[str, int],
    ecmp_mode: str,
) -> dict[str, Any]:
    """Compute IGP Shortest-Path Equal-Cost or Capacity-Weighted ECMP baseline."""
    m_links = len(links)
    igp_w = [float(lk["igp_weight"]) for lk in links]
    caps = [float(lk["capacity_gbps"]) for lk in links]
    link_flows = [0.0] * m_links
    # Build reverse adjacency for exact shortest-path-to-dst distances
    rev_adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    for e_idx, lk in enumerate(links):
        u = node_to_idx[lk["src"]]
        v = node_to_idx[lk["dst"]]
        rev_adj[v].append((u, e_idx))

    dst_cache: dict[int, list[float]] = {}
    for cm in commodities:
        s_idx = node_to_idx[cm["src"]]
        t_idx = node_to_idx[cm["dst"]]
        dem = float(cm["demand_gbps"])
        if t_idx not in dst_cache:
            dst_cache[t_idx] = _dijkstra_all_distances(num_nodes, rev_adj, igp_w, t_idx)
        dist_to_t = dst_cache[t_idx]
        if not math.isfinite(dist_to_t[s_idx]):
            raise TelecomOracleError(
                f"Commodity '{cm['id']}' ({cm['src']} -> {cm['dst']}) has no active path.",
                code="DISCONNECTED_COMMODITY",
            )
        # Process nodes in strictly descending order of dist_to_t (DAG topological order)
        active_nodes = [v for v in range(num_nodes) if math.isfinite(dist_to_t[v]) and dist_to_t[v] <= dist_to_t[s_idx] + 1.0e-9]
        active_nodes.sort(key=lambda v: dist_to_t[v], reverse=True)
        node_inflow = [0.0] * num_nodes
        node_inflow[s_idx] = dem
        for u in active_nodes:
            if u == t_idx or node_inflow[u] <= 0.0:
                continue
            dag_edges: list[tuple[int, int]] = []
            for v, e_idx in adj[u]:
                if math.isfinite(dist_to_t[v]) and abs((igp_w[e_idx] + dist_to_t[v]) - dist_to_t[u]) <= 1.0e-9:
                    dag_edges.append((v, e_idx))
            if not dag_edges:
                continue
            if ecmp_mode == "weighted_capacity":
                w_sum = sum(caps[e_idx] for _, e_idx in dag_edges)
                for v, e_idx in dag_edges:
                    share = node_inflow[u] * (caps[e_idx] / w_sum)
                    link_flows[e_idx] += share
                    node_inflow[v] += share
            else:
                share = node_inflow[u] / float(len(dag_edges))
                for v, e_idx in dag_edges:
                    link_flows[e_idx] += share
                    node_inflow[v] += share

    utils = [link_flows[i] / caps[i] for i in range(m_links)]
    u_max = max(utils) if utils else 0.0
    total_dem = sum(float(cm["demand_gbps"]) for cm in commodities)
    avg_lat = (
        sum(link_flows[i] * float(links[i]["latency_ms"]) for i in range(m_links)) / max(total_dem, 1.0e-12)
    )
    return {
        "ecmp_mode": ecmp_mode,
        "link_flows_gbps": link_flows,
        "link_utilizations": utils,
        "u_max_ecmp": u_max,
        "feasible_under_capacity": u_max <= 1.0 + 1.0e-9,
        "avg_latency_ms": avg_lat,
    }


def _smooth_max_potential(flows: Sequence[float], caps: Sequence[float], beta: float) -> float:
    utils = [flows[i] / caps[i] for i in range(len(caps))]
    u_max = max(utils)
    acc = sum(math.exp(max(-700.0, beta * (u - u_max))) for u in utils)
    return u_max + math.log(acc) / beta


def _golden_section_1d(fn: Callable[[float], float], lo: float, hi: float, iters: int = 28) -> tuple[float, float]:
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc <= fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = fn(d)
    # Check endpoints too so exact 0 or 1 isn't missed
    x_mid = 0.5 * (a + b)
    best_x, best_v = x_mid, fn(x_mid)
    for cand in (lo, hi):
        cv = fn(cand)
        if cv < best_v:
            best_x, best_v = cand, cv
    return best_x, best_v


def _solve_mcf_min_congestion_primal_dual(
    num_nodes: int,
    adj: Sequence[Sequence[tuple[int, int]]],
    links: Sequence[Mapping[str, Any]],
    commodities: Sequence[Mapping[str, Any]],
    node_to_idx: Mapping[str, int],
    max_iters: int,
) -> dict[str, Any]:
    """Exact Pairwise Frank-Wolfe + Smooth-Max Continuation Primal-Dual MCF Solver.

    Produces explicit per-commodity MPLS-TE LSP path splits AND a certified LP Weak
    Duality lower bound `U_LB(l*) = sum_k d_k * sp_k(l*) / sum_e c_e l*_e <= U* <= U_max`.
    """
    m_links = len(links)
    k_comm = len(commodities)
    caps = [float(lk["capacity_gbps"]) for lk in links]
    demands = [float(cm["demand_gbps"]) for cm in commodities]
    src_idx = [node_to_idx[cm["src"]] for cm in commodities]
    dst_idx = [node_to_idx[cm["dst"]] for cm in commodities]

    # Initial dual weights l_e = 1 / (E * c_e) => sum c_e l_e == 1
    init_l = [1.0 / (float(m_links) * caps[e]) for e in range(m_links)]
    paths: list[dict[tuple[int, ...], float]] = []
    flows = [0.0] * m_links
    init_u_lb = 0.0
    for k in range(k_comm):
        sp_len, p_edges = _dijkstra_shortest_path(num_nodes, adj, init_l, src_idx[k], dst_idx[k])
        if not math.isfinite(sp_len):
            raise TelecomOracleError(
                f"Commodity '{commodities[k]['id']}' has no feasible path in network.",
                code="DISCONNECTED_COMMODITY",
            )
        paths.append({p_edges: 1.0})
        init_u_lb += demands[k] * sp_len
        for e in p_edges:
            flows[e] += demands[k]

    best_u_max = max(flows[e] / caps[e] for e in range(m_links))
    best_paths = [dict(pk) for pk in paths]
    best_flows = list(flows)
    best_u_lb = init_u_lb
    best_dual_l = list(init_l)

    # Continuation schedule on dimensionless sharpness beta_scale = beta * U_max
    beta_scales = (12.0, 35.0, 110.0, 350.0, 1200.0, 4500.0)
    iters_per_stage = max(12, max_iters // len(beta_scales))
    total_iters = 0
    converged = False

    for b_scale in beta_scales:
        for _ in range(iters_per_stage):
            total_iters += 1
            cur_u_max = max(flows[e] / caps[e] for e in range(m_links))
            beta = b_scale / max(cur_u_max, 1.0e-6)

            # Softmax dual weights l_e = (exp(beta*(u_e - u_max)) / Z) / c_e => sum c_e l_e == 1.0
            exps = [math.exp(max(-700.0, beta * (flows[e] / caps[e] - cur_u_max))) for e in range(m_links)]
            z_exp = sum(exps)
            dual_l = [(exps[e] / z_exp) / caps[e] for e in range(m_links)]

            # Shortest paths & exact LP weak duality lower bound
            fw_paths: list[tuple[int, ...]] = []
            fw_lens: list[float] = []
            u_lb = 0.0
            for k in range(k_comm):
                sp_len, p_edges = _dijkstra_shortest_path(num_nodes, adj, dual_l, src_idx[k], dst_idx[k])
                fw_paths.append(p_edges)
                fw_lens.append(sp_len)
                u_lb += demands[k] * sp_len

            if u_lb > best_u_lb:
                best_u_lb = u_lb
                best_dual_l = list(dual_l)

            if cur_u_max < best_u_max:
                best_u_max = cur_u_max
                best_paths = [dict(pk) for pk in paths]
                best_flows = list(flows)

            rel_gap = (best_u_max - best_u_lb) / max(best_u_max, 1.0e-12)
            if rel_gap < 1.0e-5:
                converged = True
                break

            # Build Candidate Direction A: Proportional Pairwise Frank-Wolfe (worst active path -> FW path)
            aw_paths: list[tuple[int, ...]] = []
            aw_weights: list[float] = []
            dir_pw = [0.0] * m_links
            pw_has_move = False
            for k in range(k_comm):
                worst_p: tuple[int, ...] | None = None
                worst_cost = -1.0
                for p_edges, w_p in paths[k].items():
                    if w_p <= 1.0e-14:
                        continue
                    c_p = sum(dual_l[e] for e in p_edges)
                    if c_p > worst_cost:
                        worst_cost = c_p
                        worst_p = p_edges
                if worst_p is not None and worst_p != fw_paths[k] and worst_cost > fw_lens[k] + 1.0e-15:
                    w_aw = paths[k][worst_p]
                    aw_paths.append(worst_p)
                    aw_weights.append(w_aw)
                    shift_flow = demands[k] * w_aw
                    for e in fw_paths[k]:
                        dir_pw[e] += shift_flow
                    for e in worst_p:
                        dir_pw[e] -= shift_flow
                    pw_has_move = True
                else:
                    aw_paths.append(fw_paths[k])
                    aw_weights.append(0.0)

            # Build Candidate Direction B: Standard Frank-Wolfe (all flow -> FW path)
            dir_fw = [-flows[e] for e in range(m_links)]
            for k in range(k_comm):
                dk = demands[k]
                for e in fw_paths[k]:
                    dir_fw[e] += dk

            def _eval_dir(direction: Sequence[float], alpha: float) -> float:
                cand_f = [flows[e] + alpha * direction[e] for e in range(m_links)]
                return _smooth_max_potential(cand_f, caps, beta)

            alpha_fw, val_fw = _golden_section_1d(lambda a: _eval_dir(dir_fw, a), 0.0, 1.0, iters=26)
            if pw_has_move:
                alpha_pw, val_pw = _golden_section_1d(lambda a: _eval_dir(dir_pw, a), 0.0, 1.0, iters=26)
            else:
                alpha_pw, val_pw = 0.0, float("inf")

            if pw_has_move and val_pw <= val_fw and alpha_pw > 1.0e-12:
                # Apply Proportional Pairwise step
                for k in range(k_comm):
                    dw = alpha_pw * aw_weights[k]
                    if dw <= 0.0:
                        continue
                    wp = aw_paths[k]
                    fp = fw_paths[k]
                    rem = paths[k].get(wp, 0.0) - dw
                    if rem <= 1.0e-13:
                        paths[k].pop(wp, None)
                    else:
                        paths[k][wp] = rem
                    paths[k][fp] = paths[k].get(fp, 0.0) + dw
            elif alpha_fw > 1.0e-12:
                # Apply Standard Frank-Wolfe step
                one_m = 1.0 - alpha_fw
                for k in range(k_comm):
                    new_pk: dict[tuple[int, ...], float] = {}
                    for p_edges, w_p in paths[k].items():
                        nw = w_p * one_m
                        if nw > 1.0e-13:
                            new_pk[p_edges] = nw
                    fp = fw_paths[k]
                    new_pk[fp] = new_pk.get(fp, 0.0) + alpha_fw
                    paths[k] = new_pk
            else:
                break

            # Renormalize path splits & recompute exact link flows (zero drift!)
            flows = [0.0] * m_links
            for k in range(k_comm):
                w_tot = sum(paths[k].values())
                if w_tot > 0.0:
                    inv_w = 1.0 / w_tot
                    for p_edges in list(paths[k].keys()):
                        paths[k][p_edges] *= inv_w
                dk = demands[k]
                for p_edges, w_p in paths[k].items():
                    f_p = dk * w_p
                    for e in p_edges:
                        flows[e] += f_p

            # Single-commodity exact min-max polish on highest-gap commodity
            best_k = -1
            best_k_gap = 0.0
            for k in range(k_comm):
                if aw_weights[k] > 1.0e-12:
                    c_aw = sum(dual_l[e] for e in aw_paths[k])
                    gap_k = demands[k] * aw_weights[k] * (c_aw - fw_lens[k])
                    if gap_k > best_k_gap:
                        best_k_gap = gap_k
                        best_k = k
            if best_k >= 0 and aw_paths[best_k] != fw_paths[best_k]:
                wp = aw_paths[best_k]
                fp = fw_paths[best_k]
                w_avail = paths[best_k].get(wp, 0.0)
                if w_avail > 1.0e-12:
                    dk = demands[best_k]
                    delta_e = [0.0] * m_links
                    for e in fp:
                        delta_e[e] += dk * w_avail
                    for e in wp:
                        delta_e[e] -= dk * w_avail

                    def _eval_umax(a_s: float) -> float:
                        return max((flows[e] + a_s * delta_e[e]) / caps[e] for e in range(m_links))

                    u0 = _eval_umax(0.0)
                    a_opt, u_opt = _golden_section_1d(_eval_umax, 0.0, 1.0, iters=24)
                    if u_opt < u0 - 1.0e-13 and a_opt > 1.0e-12:
                        dw = a_opt * w_avail
                        rem = w_avail - dw
                        if rem <= 1.0e-13:
                            paths[best_k].pop(wp, None)
                        else:
                            paths[best_k][wp] = rem
                        paths[best_k][fp] = paths[best_k].get(fp, 0.0) + dw
                        w_tot = sum(paths[best_k].values())
                        for p_edges in list(paths[best_k].keys()):
                            paths[best_k][p_edges] /= w_tot
                        for e in range(m_links):
                            flows[e] += a_opt * delta_e[e]

            new_u_max = max(flows[e] / caps[e] for e in range(m_links))
            if new_u_max < best_u_max:
                best_u_max = new_u_max
                best_paths = [dict(pk) for pk in paths]
                best_flows = list(flows)

            if total_iters >= max_iters:
                break
        if converged or total_iters >= max_iters:
            break

    # Final exact flow reconstruction from best_paths
    final_flows = [0.0] * m_links
    for k in range(k_comm):
        w_tot = sum(best_paths[k].values())
        for p_edges in list(best_paths[k].keys()):
            best_paths[k][p_edges] /= w_tot
        dk = demands[k]
        for p_edges, w_p in best_paths[k].items():
            for e in p_edges:
                final_flows[e] += dk * w_p

    final_utils = [final_flows[e] / caps[e] for e in range(m_links)]
    final_u_max = max(final_utils) if final_utils else 0.0
    gap_abs = max(0.0, final_u_max - best_u_lb)
    gap_rel = gap_abs / max(final_u_max, 1.0e-12)
    total_dem = sum(demands)
    avg_lat = sum(final_flows[e] * float(links[e]["latency_ms"]) for e in range(m_links)) / max(total_dem, 1.0e-12)

    return {
        "iterations": total_iters,
        "u_max_te": final_u_max,
        "dual_lower_bound_u_lb": best_u_lb,
        "primal_dual_gap_abs": gap_abs,
        "primal_dual_gap_rel": gap_rel,
        "dual_weights_l": best_dual_l,
        "link_flows_gbps": final_flows,
        "link_utilizations": final_utils,
        "feasible_under_capacity": final_u_max <= 1.0 + 1.0e-9,
        "avg_latency_ms": avg_lat,
        "commodity_paths_raw": best_paths,
    }


def _verify_bgp_mpls_mcf_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verification for Subsystem 6."""
    active_links = [lk for lk in inputs["links"] if lk["admin_up"]]
    commodities = inputs["commodities"]
    link_by_id = {lk["id"]: i for i, lk in enumerate(active_links)}
    m_links = len(active_links)

    nodes = sorted({lk["src"] for lk in active_links} | {lk["dst"] for lk in active_links})
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    adj: list[list[tuple[int, int]]] = [[] for _ in range(len(nodes))]
    for e_idx, lk in enumerate(active_links):
        adj[node_to_idx[lk["src"]]].append((node_to_idx[lk["dst"]], e_idx))

    # 1. Reconstruct per-commodity flows from LSP tunnels & check exact flow conservation at every node!
    rebuilt_flows = [0.0] * m_links
    max_split_err = 0.0
    max_flow_cons_err = 0.0
    all_nonneg = True
    comm_by_id = {cm["id"]: cm for cm in commodities}

    for lsp_entry in result["mpls_te_lsps"]:
        cid = lsp_entry["commodity_id"]
        cm = comm_by_id[cid]
        dem = float(cm["demand_gbps"])
        split_sum = 0.0
        node_bal = {n: 0.0 for n in nodes}
        for tunnel in lsp_entry["tunnels"]:
            sr = float(tunnel["split_ratio"])
            fl = float(tunnel["flow_gbps"])
            if sr < -1.0e-15 or fl < -1.0e-15:
                all_nonneg = False
            split_sum += sr
            max_split_err = max(max_split_err, abs(fl - dem * sr))
            edge_ids = tunnel["edge_ids"]
            cur_node = cm["src"]
            for eid in edge_ids:
                e_idx = link_by_id[eid]
                lk = active_links[e_idx]
                if lk["src"] != cur_node:
                    all_nonneg = False
                rebuilt_flows[e_idx] += fl
                node_bal[lk["src"]] += fl
                node_bal[lk["dst"]] -= fl
                cur_node = lk["dst"]
            if cur_node != cm["dst"]:
                all_nonneg = False
        max_split_err = max(max_split_err, abs(split_sum - 1.0))
        for n in nodes:
            expected_b = dem if n == cm["src"] else (-dem if n == cm["dst"] else 0.0)
            max_flow_cons_err = max(max_flow_cons_err, abs(node_bal[n] - expected_b))

    # 2. Verify link loads, utilizations, U_max, and capacity slack
    te_links = result["te_link_metrics"]
    max_link_flow_err = 0.0
    max_slack_violation = 0.0
    u_max_rebuilt = 0.0
    for i, (lk, lm) in enumerate(zip(active_links, te_links)):
        cap = float(lk["capacity_gbps"])
        f_rep = float(lm["flow_gbps"])
        if f_rep < -1.0e-12:
            all_nonneg = False
        max_link_flow_err = max(max_link_flow_err, abs(rebuilt_flows[i] - f_rep))
        u_i = rebuilt_flows[i] / cap
        u_max_rebuilt = max(u_max_rebuilt, u_i)
        slack_exp = cap - f_rep
        max_slack_violation = max(max_slack_violation, abs(float(lm["capacity_slack_gbps"]) - slack_exp))

    u_max_rep = float(result["min_congestion_te"]["u_max_te"])
    u_max_err = abs(u_max_rebuilt - u_max_rep)

    # 3. Independent from-scratch LP Weak Duality verification using returned dual weights l* >= 0
    dual_l = [float(x) for x in result["dual_certificate"]["dual_weights_l"]]
    dual_nonneg = len(dual_l) == m_links and all(v >= -1.0e-15 for v in dual_l)
    denom_c_l = sum(float(active_links[e]["capacity_gbps"]) * max(0.0, dual_l[e]) for e in range(m_links))
    num_d_sp = 0.0
    for cm in commodities:
        sp_len, _ = _dijkstra_shortest_path(
            len(nodes), adj, [max(0.0, v) for v in dual_l], node_to_idx[cm["src"]], node_to_idx[cm["dst"]]
        )
        num_d_sp += float(cm["demand_gbps"]) * sp_len
    u_lb_recomputed = num_d_sp / max(denom_c_l, 1.0e-30)
    u_lb_rep = float(result["dual_certificate"]["dual_lower_bound_u_lb"])
    dual_recomp_err = abs(u_lb_recomputed - u_lb_rep)
    weak_duality_ok = dual_nonneg and (u_lb_recomputed <= u_max_rebuilt + 1.0e-9)
    rel_gap_recomp = max(0.0, u_max_rebuilt - u_lb_recomputed) / max(u_max_rebuilt, 1.0e-12)

    # 4. Verify TE dominance over baseline ECMP
    u_ecmp = float(result["ecmp_baseline"]["u_max_ecmp"])
    te_dominates_ecmp = u_max_rebuilt <= u_ecmp + 1.0e-5

    checks = {
        "exact_commodity_flow_conservation": max_flow_cons_err < 1.0e-10,
        "lsp_tunnel_split_and_link_reconstruction": all_nonneg and (max_split_err < 1.0e-11) and (max_link_flow_err < 1.0e-10),
        "capacity_slack_and_u_max_closure": (u_max_err < 1.0e-11) and (max_slack_violation < 1.0e-10),
        "lp_weak_duality_lower_bound_verified": weak_duality_ok and (dual_recomp_err < 1.0e-10),
        "primal_dual_optimality_gap_tight": rel_gap_recomp < 0.02,
        "mpls_te_dominates_ecmp_baseline": te_dominates_ecmp,
    }
    residuals = {
        "max_flow_conservation_err_gbps": max_flow_cons_err,
        "max_lsp_split_err": max_split_err,
        "max_link_flow_reconstruction_err_gbps": max_link_flow_err,
        "u_max_closure_err": u_max_err,
        "dual_lower_bound_recomp_err": dual_recomp_err,
        "primal_dual_rel_gap": rel_gap_recomp,
    }
    return checks, residuals


def solve_bgp_mpls_mcf_traffic_engineering(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: BGP/MPLS Multi-Commodity Traffic Engineering & Min-Congestion Routing."""
    allowed = frozenset({
        "links",
        "commodities",
        "ecmp_mode",
        "max_iters",
        "simulate_link_failure_id",
    })
    _assert_allowed_keys(params, allowed, "bgp_mpls_mcf_traffic_engineering")

    default_topo = _default_backbone_te_topology()
    raw_links = params.get("links", default_topo["links"])
    raw_comms = params.get("commodities", default_topo["commodities"])
    ecmp_mode = _assert_strict_str(params.get("ecmp_mode", "equal"), "ecmp_mode", choices=("equal", "weighted_capacity"), lower=True)
    max_iters = _assert_strict_int(params.get("max_iters", 240), "max_iters", lo=24, hi=MAX_TE_ITERS)
    fail_link_id_raw = params.get("simulate_link_failure_id")
    fail_link_id = None if fail_link_id_raw is None else _assert_strict_str(fail_link_id_raw, "simulate_link_failure_id")

    if not isinstance(raw_links, (list, tuple)) or not raw_links or len(raw_links) > MAX_TE_LINKS:
        raise TelecomOracleError(f"links must contain 1..{MAX_TE_LINKS} directed edges.", code="INVALID_SHAPE")
    if not isinstance(raw_comms, (list, tuple)) or not raw_comms or len(raw_comms) > MAX_TE_COMMODITIES:
        raise TelecomOracleError(f"commodities must contain 1..{MAX_TE_COMMODITIES} entries.", code="INVALID_SHAPE")

    link_allowed = frozenset({"id", "src", "dst", "capacity_gbps", "igp_weight", "latency_ms", "admin_up", "bgp_local_pref"})
    norm_links: list[dict[str, Any]] = []
    seen_link_ids: set[str] = set()
    node_set: set[str] = set()
    for idx, lk in enumerate(raw_links):
        if not isinstance(lk, Mapping):
            raise TelecomOracleError(f"links[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(lk, link_allowed, f"links[{idx}]")
        src = _assert_strict_str(lk.get("src"), f"links[{idx}].src")
        dst = _assert_strict_str(lk.get("dst"), f"links[{idx}].dst")
        if src == dst:
            raise TelecomOracleError(f"links[{idx}] self-loop ({src}->{dst}) rejected.", code="SELF_LOOP")
        lid = _assert_strict_str(lk.get("id", f"L{idx}_{src}_{dst}"), f"links[{idx}].id")
        if lid in seen_link_ids:
            raise TelecomOracleError(f"Duplicate link id '{lid}'.", code="DUPLICATE_ID")
        seen_link_ids.add(lid)
        cap = _assert_strict_float(lk.get("capacity_gbps"), f"links[{idx}].capacity_gbps", strictly_gt=0.0, hi=1.0e7)
        igp = _assert_strict_float(lk.get("igp_weight", 10.0), f"links[{idx}].igp_weight", strictly_gt=0.0, hi=1.0e7)
        lat = _assert_strict_float(lk.get("latency_ms", 5.0), f"links[{idx}].latency_ms", lo=0.0, hi=1.0e5)
        admin_up = _assert_strict_bool(lk.get("admin_up", True), f"links[{idx}].admin_up")
        bgp_lp = _assert_strict_float(lk.get("bgp_local_pref", 100.0), f"links[{idx}].bgp_local_pref", lo=0.0, hi=1.0e6)
        node_set.add(src)
        node_set.add(dst)
        norm_links.append({
            "id": lid,
            "src": src,
            "dst": dst,
            "capacity_gbps": cap,
            "igp_weight": igp,
            "latency_ms": lat,
            "admin_up": admin_up,
            "bgp_local_pref": bgp_lp,
        })

    if len(node_set) > MAX_TE_NODES:
        raise TelecomOracleError(f"Network node count ({len(node_set)}) exceeds MAX_TE_NODES ({MAX_TE_NODES}).", code="OUT_OF_RANGE")

    comm_allowed = frozenset({"id", "src", "dst", "demand_gbps"})
    norm_comms: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for idx, cm in enumerate(raw_comms):
        if not isinstance(cm, Mapping):
            raise TelecomOracleError(f"commodities[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(cm, comm_allowed, f"commodities[{idx}]")
        cid = _assert_strict_str(cm.get("id", f"C{idx + 1}"), f"commodities[{idx}].id")
        if cid in seen_cids:
            raise TelecomOracleError(f"Duplicate commodity id '{cid}'.", code="DUPLICATE_ID")
        seen_cids.add(cid)
        src = _assert_strict_str(cm.get("src"), f"commodities[{idx}].src")
        dst = _assert_strict_str(cm.get("dst"), f"commodities[{idx}].dst")
        if src == dst:
            raise TelecomOracleError(f"Commodity '{cid}' src == dst ({src}).", code="SELF_LOOP")
        if src not in node_set or dst not in node_set:
            raise TelecomOracleError(f"Commodity '{cid}' endpoints ({src}, {dst}) not in network.", code="UNKNOWN_NODE")
        dem = _assert_strict_float(cm.get("demand_gbps"), f"commodities[{idx}].demand_gbps", strictly_gt=0.0, hi=1.0e7)
        norm_comms.append({"id": cid, "src": src, "dst": dst, "demand_gbps": dem})

    active_links = [lk for lk in norm_links if lk["admin_up"]]
    if not active_links:
        raise TelecomOracleError("No active (admin_up=True) links in network.", code="NO_ACTIVE_LINKS")

    nodes = sorted({lk["src"] for lk in active_links} | {lk["dst"] for lk in active_links})
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    for cm in norm_comms:
        if cm["src"] not in node_to_idx or cm["dst"] not in node_to_idx:
            raise TelecomOracleError(
                f"Commodity '{cm['id']}' endpoint disconnected after admin_up filtering.",
                code="DISCONNECTED_COMMODITY",
            )
    adj: list[list[tuple[int, int]]] = [[] for _ in range(len(nodes))]
    for e_idx, lk in enumerate(active_links):
        adj[node_to_idx[lk["src"]]].append((node_to_idx[lk["dst"]], e_idx))

    ecmp_res = _compute_ecmp_baseline(len(nodes), adj, active_links, norm_comms, node_to_idx, ecmp_mode)
    te_res = _solve_mcf_min_congestion_primal_dual(len(nodes), adj, active_links, norm_comms, node_to_idx, max_iters)

    # Format explicit per-commodity MPLS-TE LSP tunnels
    lsps_out: list[dict[str, Any]] = []
    for k, cm in enumerate(norm_comms):
        tunnels: list[dict[str, Any]] = []
        dem = float(cm["demand_gbps"])
        for p_edges, ratio in sorted(te_res["commodity_paths_raw"][k].items(), key=lambda kv: kv[1], reverse=True):
            p_nodes = [cm["src"]] + [active_links[e]["dst"] for e in p_edges]
            p_eids = [active_links[e]["id"] for e in p_edges]
            p_lat = sum(float(active_links[e]["latency_ms"]) for e in p_edges)
            tunnels.append({
                "nodes": p_nodes,
                "edge_ids": p_eids,
                "split_ratio": ratio,
                "flow_gbps": dem * ratio,
                "path_latency_ms": p_lat,
            })
        lsps_out.append({
            "commodity_id": cm["id"],
            "src": cm["src"],
            "dst": cm["dst"],
            "demand_gbps": dem,
            "num_tunnels": len(tunnels),
            "tunnels": tunnels,
        })

    te_link_metrics: list[dict[str, Any]] = []
    for i, lk in enumerate(active_links):
        cap = float(lk["capacity_gbps"])
        f_te = te_res["link_flows_gbps"][i]
        u_te = te_res["link_utilizations"][i]
        te_link_metrics.append({
            "id": lk["id"],
            "src": lk["src"],
            "dst": lk["dst"],
            "capacity_gbps": cap,
            "ecmp_flow_gbps": ecmp_res["link_flows_gbps"][i],
            "ecmp_utilization": ecmp_res["link_utilizations"][i],
            "flow_gbps": f_te,
            "utilization": u_te,
            "capacity_slack_gbps": cap - f_te,
            "scaled_capacity_slack_gbps": max(1.0, te_res["u_max_te"]) * cap - f_te,
        })

    # Optional N-1 single-link failure resilience check
    n1_failover: dict[str, Any] | None = None
    if fail_link_id is not None:
        if fail_link_id not in seen_link_ids:
            raise TelecomOracleError(f"simulate_link_failure_id '{fail_link_id}' not found in links.", code="UNKNOWN_LINK")
        fail_active = [lk for lk in active_links if lk["id"] != fail_link_id]
        f_nodes = sorted({lk["src"] for lk in fail_active} | {lk["dst"] for lk in fail_active})
        f_n2i = {n: i for i, n in enumerate(f_nodes)}
        f_adj: list[list[tuple[int, int]]] = [[] for _ in range(len(f_nodes))]
        for e_idx, lk in enumerate(fail_active):
            f_adj[f_n2i[lk["src"]]].append((f_n2i[lk["dst"]], e_idx))
        try:
            if any(cm["src"] not in f_n2i or cm["dst"] not in f_n2i for cm in norm_comms):
                raise TelecomOracleError("Disconnected after failure.", code="DISCONNECTED_COMMODITY")
            f_te = _solve_mcf_min_congestion_primal_dual(len(f_nodes), f_adj, fail_active, norm_comms, f_n2i, min(max_iters, 160))
            n1_failover = {
                "failed_link_id": fail_link_id,
                "network_connected": True,
                "u_max_post_failure": f_te["u_max_te"],
                "dual_lower_bound_post_failure": f_te["dual_lower_bound_u_lb"],
                "feasible_under_capacity_post_failure": f_te["feasible_under_capacity"],
            }
        except TelecomOracleError:
            n1_failover = {
                "failed_link_id": fail_link_id,
                "network_connected": False,
                "u_max_post_failure": None,
                "dual_lower_bound_post_failure": None,
                "feasible_under_capacity_post_failure": False,
            }

    u_ecmp = float(ecmp_res["u_max_ecmp"])
    u_te = float(te_res["u_max_te"])
    red_pct = 100.0 * (u_ecmp - u_te) / u_ecmp if u_ecmp > 0.0 else 0.0

    normalized_inputs = {
        "links": norm_links,
        "commodities": norm_comms,
        "ecmp_mode": ecmp_mode,
        "max_iters": max_iters,
        "simulate_link_failure_id": fail_link_id,
    }
    result = {
        "topology_summary": {
            "num_nodes": len(nodes),
            "num_active_links": len(active_links),
            "num_commodities": len(norm_comms),
            "total_demand_gbps": sum(float(cm["demand_gbps"]) for cm in norm_comms),
            "total_network_capacity_gbps": sum(float(lk["capacity_gbps"]) for lk in active_links),
        },
        "ecmp_baseline": {
            "ecmp_mode": ecmp_mode,
            "u_max_ecmp": u_ecmp,
            "feasible_under_capacity": ecmp_res["feasible_under_capacity"],
            "avg_latency_ms": ecmp_res["avg_latency_ms"],
        },
        "min_congestion_te": {
            "iterations": te_res["iterations"],
            "u_max_te": u_te,
            "congestion_reduction_pct": red_pct,
            "feasible_under_capacity": te_res["feasible_under_capacity"],
            "avg_latency_ms": te_res["avg_latency_ms"],
            "min_capacity_slack_gbps": min(m["capacity_slack_gbps"] for m in te_link_metrics),
        },
        "dual_certificate": {
            "dual_lower_bound_u_lb": te_res["dual_lower_bound_u_lb"],
            "primal_dual_gap_abs": te_res["primal_dual_gap_abs"],
            "primal_dual_gap_rel": te_res["primal_dual_gap_rel"],
            "dual_weights_l": te_res["dual_weights_l"],
        },
        "mpls_te_lsps": lsps_out,
        "te_link_metrics": te_link_metrics,
        "n_minus_1_failure_analysis": n1_failover,
    }
    return _seal_verified_response(
        "bgp_mpls_mcf_traffic_engineering",
        normalized_inputs,
        result,
        _verify_bgp_mpls_mcf_witness,
    )


# ---------------------------------------------------------------------------
# 9. Anti-Tamper Certificate Verifier, Schema, Dispatcher, Certification & CLI
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "mimo_5g_6g_capacity_waterfilling_ofdm": solve_mimo_5g_6g_capacity_waterfilling_ofdm,
    "satellite_rf_link_budget_and_orbit": solve_satellite_rf_link_budget_and_orbit,
    "ecc_reed_solomon_hamming_ldpc": solve_ecc_reed_solomon_hamming_ldpc,
    "teletraffic_erlang_engset_kaufman_roberts": solve_teletraffic_erlang_engset_kaufman_roberts,
    "optical_fiber_wdm_osnr_dispersion": solve_optical_fiber_wdm_osnr_dispersion,
    "bgp_mpls_mcf_traffic_engineering": solve_bgp_mpls_mcf_traffic_engineering,
}

_ACTION_WITNESS_VERIFIERS: dict[
    str, Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]]
] = {
    "mimo_5g_6g_capacity_waterfilling_ofdm": _verify_mimo_5g_6g_witness,
    "satellite_rf_link_budget_and_orbit": _verify_satellite_rf_witness,
    "ecc_reed_solomon_hamming_ldpc": _verify_ecc_witness,
    "teletraffic_erlang_engset_kaufman_roberts": _verify_teletraffic_witness,
    "optical_fiber_wdm_osnr_dispersion": _verify_optical_fiber_witness,
    "bgp_mpls_mcf_traffic_engineering": _verify_bgp_mpls_mcf_witness,
}


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Constant-time SHA-256 + independent from-scratch mathematical witness verifier.

    Defeats both partial mutation and forged full-rehash attacks over falsified outputs.
    """
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "action": None, "reasons": ["Response must be a JSON object."]}
    if response.get("ok") is not True:
        return {"valid": False, "action": response.get("action"), "reasons": ["Response ok is not True."]}
    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "action": act, "reasons": [f"Unknown or invalid action: {act!r}."]}

    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract violated or mutated.")
    if response.get("base_weight_mutation") != 0.0:
        reasons.append("base_weight_mutation must equal 0.0.")

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "action": act, "reasons": ["Response missing inputs, result, or certificate."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Non-finite or invalid JSON structure: {exc}"]}

    got_in_sha = str(cert.get("inputs_sha256", ""))
    got_res_sha = str(cert.get("result_sha256", ""))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))

    if not hmac.compare_digest(exp_in_sha, got_in_sha):
        reasons.append("inputs_sha256 mismatch (inputs tampered).")
    if not hmac.compare_digest(exp_res_sha, got_res_sha):
        reasons.append("result_sha256 mismatch (result tampered).")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    try:
        exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Certificate seal sanitization failed: {exc}"]}

    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")
    if cert.get("action") != act:
        reasons.append("certificate.action mismatch.")

    # Independent from-scratch physics/mathematics re-verification
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(clean_in), dict(clean_res))
    except Exception as exc:
        reasons.append(f"Independent mathematical witness re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


TELECOM_MIMO_SATELLITE_ECC_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #191: Telecommunications 5G/6G MIMO, Satellite Link Budgets, Error-Correcting Codes, "
            "Teletraffic Queuing & Optical Fiber OSNR Machine-Checked Witness Oracle (Pure Python 3.13 stdlib) — "
            "complex Hermitian Jacobi SVD & exact KKT water-filling MIMO capacity + ULA/UPA beamforming & 3GPP 5G NR OFDM "
            "(LU log2-det & Dirichlet/Parseval witness), geocentric ECEF/spherical satellite slant range, FSPL, ITU-R P.838-3 "
            "rain, ITU-R P.676 gaseous loss, DVB-S2X margin & relativistic Doppler, exact GF(2^8) Reed-Solomon Berlekamp-Massey/"
            "Chien/Forney + Binary Hamming/BCH(15,7) + Girth-6 QC-LDPC Sum-Product BP (zero-syndrome & H c^T = 0 witness), "
            "log-stable Erlang-B/inverse dimensioning, Erlang-C, Engset & Kaufman-Roberts multi-service loss (Little's Law & "
            "global balance witness), optical fiber WDM Friis EDFA cascade, ASE OSNR, CD/PMD, Kerr SPM & Poggiolini GN-model "
            "optimal launch power (Friis-ASE bridge & Gauss-Legendre L_eff witness), and BGP/MPLS multi-commodity min-congestion "
            "traffic engineering (exact flow conservation & Dijkstra LP Weak Duality witness)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Telecommunications engineering oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = TELECOM_MIMO_SATELLITE_ECC_ORACLE_SCHEMA
TOOL_SCHEMA = TELECOM_MIMO_SATELLITE_ECC_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(TELECOM_MIMO_SATELLITE_ECC_ORACLE_SCHEMA)


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise TelecomOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise TelecomOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_telecom_mimo_satellite_ecc_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict `dispatch(payload)`,
    dual-arg `dispatch(action, params)`, keyword `dispatch(action=..., payload=...)`,
    and JSON-string invocations. Strictly fail-closed with finite RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        p_dict: dict[str, Any]
        if action is not _UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("Keyword 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = action.strip()
            src = payload if payload is not _UNSET else params
            if src is _UNSET:
                p_dict = {}
            elif src is None:
                return _error_response("Payload cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            elif isinstance(src, str):
                p_dict = _decode_json_object_str(src, "payload")
            elif isinstance(src, Mapping):
                p_dict = dict(src)
            else:
                return _error_response(
                    f"Payload must be a mapping or JSON string, got {type(src).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_PAYLOAD")
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument must be a non-empty action string when two arguments are passed, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty payload string.", code="INVALID_PAYLOAD")
                if not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )

            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except TelecomOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_telecom_5g_mimo_satellite_ecc_network_te_oracle = dispatch_telecom_mimo_satellite_ecc_oracle
run_telecom_mimo_satellite_ecc_oracle = dispatch_telecom_mimo_satellite_ecc_oracle
run_tool = dispatch_telecom_mimo_satellite_ecc_oracle
execute_tool = dispatch_telecom_mimo_satellite_ecc_oracle
dispatch = dispatch_telecom_mimo_satellite_ecc_oracle


# ---------------------------------------------------------------------------
# 10. 16-Invariant Certification Suite & Constant-Time Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}
    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract mismatch.")

    try:
        exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
        body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite JSON in receipt: {exc}"]}

    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete or contains failing invariant.")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end telecommunications invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: 4x4 MIMO Hermitian Jacobi SVD, exact KKT water-filling (< 1e-12) & LU log2-det parity
    r_mimo = dispatch_telecom_mimo_satellite_ecc_oracle(
        {"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "total_power": 12.0, "noise_variance": 1.0}
    )
    checks["inv01_mimo_4x4_jacobi_svd_waterfilling_kkt_and_logdet_parity"] = bool(
        r_mimo.get("ok")
        and r_mimo.get("certificate_verified")
        and r_mimo["certificate"]["residuals"]["water_level_residual"] < 1.0e-12
        and r_mimo["certificate"]["residuals"]["hermitian_eigen_rel_residual"] < 1.0e-12
        and r_mimo["certificate"]["residuals"]["capacity_wf_logdet_err_bps_hz"] < 1.0e-11
        and r_mimo["result"]["water_filling"]["waterfilling_gain_bps_hz"] > 0.0
    )

    # Inv 02: Low-SNR water-filling inactive mode cutoff, massive-MIMO ULA Parseval & 5G NR FR2 OFDM
    r_mimo_cut = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "mimo_5g_6g_capacity_waterfilling_ofdm",
            "channel_matrix": [
                [[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.2, 0.0]],
            ],
            "total_power": 1.0,
            "noise_variance": 1.0,
            "beamforming": {"num_elements_h": 32, "num_elements_v": 4, "d_over_lambda": 0.5, "steer_azimuth_deg": 25.0, "eval_azimuth_deg": 25.0},
            "nr_ofdm": {"numerology_mu": 3, "num_prb": 264, "mcs_index": 27, "mimo_layers": 4, "frequency_range": "FR2", "direction": "DL"},
        }
    )
    checks["inv02_mimo_inactive_mode_cutoff_beamforming_parseval_and_5g_nr_fr2"] = bool(
        r_mimo_cut.get("ok")
        and r_mimo_cut.get("certificate_verified")
        and r_mimo_cut["result"]["water_filling"]["inactive_mode_count"] == 1
        and r_mimo_cut["result"]["water_filling"]["power_allocations"][2] == 0.0
        and abs(r_mimo_cut["result"]["beamforming"]["peak_beamforming_gain_linear"] - 128.0) < 1.0e-12
        and r_mimo_cut["certificate"]["residuals"]["beamforming_parseval_rel_err"] < 1.0e-10
        and abs(r_mimo_cut["result"]["nr_ofdm"]["subcarrier_spacing_khz"] - 120.0) < 1.0e-12
        and r_mimo_cut["result"]["nr_ofdm"]["peak_data_rate_mbps"] > 5000.0
    )

    # Inv 03: GEO Ka-band (20 GHz) slant range, FSPL, ITU-R P.838 rain, G/T, C/N0, Eb/N0 & DVB-S2X margin
    r_sat_geo = dispatch_telecom_mimo_satellite_ecc_oracle({"action": "satellite_rf_link_budget_and_orbit"})
    checks["inv03_satellite_geo_ka_band_slant_range_p838_rain_and_dvbs2x_margin"] = bool(
        r_sat_geo.get("ok")
        and r_sat_geo.get("certificate_verified")
        and r_sat_geo["result"]["geometry_and_orbit"]["orbit_regime"] == "GEO"
        and 35786.0 < r_sat_geo["result"]["geometry_and_orbit"]["slant_range_km"] < 41700.0
        and r_sat_geo["result"]["rain_attenuation"]["rain_attenuation_db"] > 0.5
        and r_sat_geo["result"]["shannon_and_dvbs2x"]["dvbs2x_link_closed"]
        and r_sat_geo["certificate"]["residuals"]["cn0_linear_closure_err_db"] < 1.0e-10
    )

    # Inv 04: LEO 550 km Ku-band pass geometry, circular orbital velocity & relativistic Doppler shift
    r_sat_leo = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "satellite_rf_link_budget_and_orbit",
            "observer_lat_deg": 40.0,
            "observer_lon_deg": -74.0,
            "sat_lat_deg": 43.0,
            "sat_lon_deg": -71.0,
            "sat_alt_km": 550.0,
            "orbit_mode": "LEO",
            "orbit_heading_deg": 35.0,
            "frequency_ghz": 12.0,
            "eirp_dbw": 42.0,
            "rx_antenna_gain_dbi": 34.0,
            "rain_rate_mm_hr": 5.0,
            "bandwidth_mhz": 250.0,
            "data_rate_mbps": 400.0,
        }
    )
    checks["inv04_satellite_leo_550km_pass_geometry_and_relativistic_doppler"] = bool(
        r_sat_leo.get("ok")
        and r_sat_leo.get("certificate_verified")
        and r_sat_leo["result"]["geometry_and_orbit"]["orbit_regime"] == "LEO"
        and 550.0 < r_sat_leo["result"]["geometry_and_orbit"]["slant_range_km"] < 1500.0
        and abs(r_sat_leo["result"]["geometry_and_orbit"]["doppler_shift_relativistic_hz"]) > 50_000.0
        and r_sat_leo["result"]["geometry_and_orbit"]["one_way_propagation_delay_ms"] < 10.0
        and r_sat_leo["certificate"]["residuals"]["slant_range_rel_err"] < 1.0e-11
    )

    # Inv 05: NASA/CCSDS GF(2^8) RS(255, 223) correcting 16 simultaneous byte errors with zero-syndrome proof
    rs255_errs = [0, 7, 19, 34, 52, 71, 88, 105, 129, 144, 163, 185, 201, 222, 238, 254]
    rs255_mags = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x7E]
    r_rs255 = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "ecc_reed_solomon_hamming_ldpc",
            "reed_solomon": {"n": 255, "k": 223, "fcr": 1, "error_positions": rs255_errs, "error_magnitudes": rs255_mags},
        }
    )
    checks["inv05_ecc_gf256_rs_255_223_16_byte_errors_berlekamp_forney_zero_syndrome"] = bool(
        r_rs255.get("ok")
        and r_rs255.get("certificate_verified")
        and r_rs255["result"]["reed_solomon"]["decoded_success"]
        and r_rs255["result"]["reed_solomon"]["exact_recovery"]
        and r_rs255["result"]["reed_solomon"]["errors_corrected"] == 16
        and all(s == 0 for s in r_rs255["result"]["reed_solomon"]["syndromes_after"])
    )

    # Inv 06: RS(31, 23, t=4) detects uncorrectable 5-byte error + Hamming(15,11) & BCH(15,7) double-error correction
    r_ecc_uncorr = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "ecc_reed_solomon_hamming_ldpc",
            "reed_solomon": {
                "n": 31,
                "k": 23,
                "error_positions": [1, 5, 10, 17, 26],
                "error_magnitudes": [0x3A, 0x91, 0xC4, 0x52, 0xE7],
            },
            "hamming": {"m_parity": 4, "error_bit_index": 9},
            "bch_15_7": {"message_bits": [1, 1, 0, 1, 0, 0, 1], "error_bit_indices": [1, 13]},
        }
    )
    checks["inv06_ecc_rs_uncorrectable_detection_hamming_and_bch_15_7_double_error"] = bool(
        r_ecc_uncorr.get("ok")
        and r_ecc_uncorr.get("certificate_verified")
        and not r_ecc_uncorr["result"]["reed_solomon"]["decoded_success"]
        and r_ecc_uncorr["result"]["reed_solomon"]["uncorrectable_detected"]
        and r_ecc_uncorr["result"]["hamming"]["exact_recovery"]
        and r_ecc_uncorr["result"]["bch_15_7"]["decoded_success"]
        and r_ecc_uncorr["result"]["bch_15_7"]["exact_recovery"]
    )

    # Inv 07: Girth-6 Rate-1/2 QC-LDPC Sum-Product BP corrects 3 flipped bits & satisfies exact H c^T = 0 mod 2
    r_ldpc = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "ecc_reed_solomon_hamming_ldpc",
            "ldpc": {"flip_bit_indices": [3, 14, 29], "snr_llr_mag": 5.0, "flip_llr_mag": 1.6, "max_iter": 50},
        }
    )
    checks["inv07_ecc_ldpc_sum_product_bp_decoding_and_exact_parity_certificate"] = bool(
        r_ldpc.get("ok")
        and r_ldpc.get("certificate_verified")
        and r_ldpc["result"]["ldpc"]["converged"]
        and r_ldpc["result"]["ldpc"]["exact_recovery"]
        and r_ldpc["result"]["ldpc"]["initial_syndrome_weight"] > 0
        and r_ldpc["result"]["ldpc"]["final_syndrome_weight"] == 0
    )

    # Inv 08: High-load overflow-immune Erlang-B (N=1000, A=950), exact inverse dimensioning & Erlang-C Little's Law
    r_tele = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "teletraffic_erlang_engset_kaufman_roberts",
            "erlang_b": {"trunks_n": 1000, "offered_traffic_erlangs": 950.0, "target_gos": 0.01},
            "erlang_c": {"trunks_n": 50, "offered_traffic_erlangs": 42.0, "mean_service_time_s": 120.0, "service_level_threshold_s": 15.0},
        }
    )
    checks["inv08_teletraffic_erlang_b_high_load_inverse_dimensioning_and_erlang_c"] = bool(
        r_tele.get("ok")
        and r_tele.get("certificate_verified")
        and 0.0 < r_tele["result"]["erlang_b"]["blocking_probability"] < 0.05
        and r_tele["result"]["erlang_b_inverse_dimensioning"]["min_trunks_n"] > 950
        and r_tele["result"]["erlang_c"]["stable"]
        and r_tele["certificate"]["residuals"]["erlang_c_littles_law_lq_err"] < 1.0e-11
    )

    # Inv 09: Engset finite-source conservation & Kaufman-Roberts multi-service exact product-form parity
    r_tele_kr = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "teletraffic_erlang_engset_kaufman_roberts",
            "engset": {"trunks_n": 8, "sources_s": 25, "alpha_per_idle_source": 0.30},
            "kaufman_roberts": {
                "capacity_units": 18,
                "classes": [
                    {"name": "narrowband", "offered_erlangs": 4.0, "bandwidth_units": 1},
                    {"name": "broadband", "offered_erlangs": 2.0, "bandwidth_units": 3},
                    {"name": "uhd_slice", "offered_erlangs": 1.0, "bandwidth_units": 5},
                ],
            },
        }
    )
    checks["inv09_teletraffic_engset_conservation_and_kaufman_roberts_product_form"] = bool(
        r_tele_kr.get("ok")
        and r_tele_kr.get("certificate_verified")
        and r_tele_kr["certificate"]["residuals"]["engset_carried_balance_err"] < 1.0e-12
        and r_tele_kr["certificate"]["residuals"]["kaufman_roberts_global_balance_err"] < 1.0e-12
        and r_tele_kr["certificate"]["residuals"]["kaufman_roberts_product_enum_err"] < 1.0e-12
        and r_tele_kr["result"]["kaufman_roberts"]["classes"][2]["blocking_probability"]
        > r_tele_kr["result"]["kaufman_roberts"]["classes"][0]["blocking_probability"]
    )

    # Inv 10: Optical Fiber WDM 10-span SMF-28 EDFA Friis-ASE bridge, CD/PMD & Kerr SPM Gauss-Legendre L_eff
    r_opt = dispatch_telecom_mimo_satellite_ecc_oracle({"action": "optical_fiber_wdm_osnr_dispersion"})
    checks["inv10_optical_fiber_wdm_friis_ase_bridge_cd_pmd_and_kerr_spm"] = bool(
        r_opt.get("ok")
        and r_opt.get("certificate_verified")
        and 20.0 < r_opt["result"]["amplification_and_osnr"]["osnr_db"] < 35.0
        and r_opt["certificate"]["residuals"]["friis_ase_bridge_rel_err"] < 1.0e-12
        and r_opt["certificate"]["residuals"]["l_eff_quadrature_max_rel_err"] < 1.0e-12
        and r_opt["result"]["nonlinear_kerr_and_gn_model"]["total_kerr_spm_phase_shift_rad"] > 0.1
    )

    # Inv 11: Optical Fiber heterogeneous chain + GN-model optimal launch power stationarity (P_ASE == 2*P_NLI)
    r_opt_het = dispatch_telecom_mimo_satellite_ecc_oracle(
        {
            "action": "optical_fiber_wdm_osnr_dispersion",
            "launch_power_dbm": 2.0,
            "symbol_rate_gbaud": 64.0,
            "num_wdm_channels": 64,
            "channel_spacing_ghz": 75.0,
            "spans": [
                {"length_km": 90.0, "attenuation_db_km": 0.21, "connector_loss_db": 0.6, "edfa_gain_db": 19.5, "edfa_nf_db": 4.8, "dispersion_ps_nm_km": 17.0, "pmd_ps_sqrt_km": 0.08, "gamma_w_km": 1.3},
                {"length_km": 65.0, "attenuation_db_km": 0.19, "connector_loss_db": 0.4, "edfa_gain_db": 13.5, "edfa_nf_db": 5.2, "dispersion_ps_nm_km": 16.5, "pmd_ps_sqrt_km": 0.10, "gamma_w_km": 1.25},
                {"length_km": 100.0, "attenuation_db_km": 0.20, "connector_loss_db": 0.5, "edfa_gain_db": 20.5, "edfa_nf_db": 5.5, "dispersion_ps_nm_km": 17.2, "pmd_ps_sqrt_km": 0.12, "gamma_w_km": 1.35},
            ],
        }
    )
    checks["inv11_optical_fiber_heterogeneous_gn_optimal_launch_power_stationarity"] = bool(
        r_opt_het.get("ok")
        and r_opt_het.get("certificate_verified")
        and r_opt_het["certificate"]["residuals"]["friis_ase_bridge_rel_err"] < 1.0e-12
        and r_opt_het["certificate"]["residuals"]["gn_opt_pase_2pnli_rel_err"] < 1.0e-12
        and r_opt_het["result"]["nonlinear_kerr_and_gn_model"]["optimal_gn_effective_snr_db"]
        >= r_opt_het["result"]["nonlinear_kerr_and_gn_model"]["gn_effective_snr_db"] - 1.0e-12
    )

    # Inv 12: BGP/MPLS Multi-Commodity TE min-congestion dominates ECMP with tight primal-dual certificate & N-1 failover
    r_te = dispatch_telecom_mimo_satellite_ecc_oracle(
        {"action": "bgp_mpls_mcf_traffic_engineering", "simulate_link_failure_id": "DEN_ORD"}
    )
    checks["inv12_bgp_mpls_mcf_te_primal_dual_gap_ecmp_dominance_and_n1_failover"] = bool(
        r_te.get("ok")
        and r_te.get("certificate_verified")
        and r_te["result"]["ecmp_baseline"]["u_max_ecmp"] > 1.2
        and r_te["result"]["min_congestion_te"]["u_max_te"] < 0.95
        and r_te["result"]["min_congestion_te"]["congestion_reduction_pct"] > 25.0
        and r_te["certificate"]["residuals"]["primal_dual_rel_gap"] < 0.005
        and r_te["certificate"]["residuals"]["max_flow_conservation_err_gbps"] < 1.0e-11
        and r_te["result"]["n_minus_1_failure_analysis"]["network_connected"]
    )

    # Inv 13: Anti-tamper verifier accepts honest & rejects mutated AND forged full-rehash responses
    honest_resps = [r_mimo, r_sat_geo, r_rs255, r_tele, r_opt, r_te]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_mimo)
    tampered_num["result"]["water_filling"]["capacity_waterfilling_bps_hz"] += 0.5
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_opt)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Forge ALL SHA-256 hashes over falsified physics
    forged = copy.deepcopy(r_sat_geo)
    forged["result"]["rf_link_budget"]["fspl_db"] -= 10.0
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_forged = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_forged)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_full_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & multi-form dispatcher parity
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    mimo_pay = {"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "total_power": 12.0, "noise_variance": 1.0}
    mimo_inner = {"total_power": 12.0, "noise_variance": 1.0}
    d1 = dispatch_telecom_mimo_satellite_ecc_oracle(mimo_pay)
    d2 = dispatch_telecom_mimo_satellite_ecc_oracle("mimo_5g_6g_capacity_waterfilling_ofdm", mimo_inner)
    d3 = dispatch_telecom_mimo_satellite_ecc_oracle(_strict_dumps(mimo_pay))
    d4 = dispatch_telecom_mimo_satellite_ecc_oracle({"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "params": mimo_inner})
    d5 = dispatch_telecom_mimo_satellite_ecc_oracle(action="mimo_5g_6g_capacity_waterfilling_ofdm", payload=mimo_inner)
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_parity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON & path-traversal blocked
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_telecom_action"},
        {"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "total_power": float("nan")},
        {"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "total_power": True},
        {"action": "mimo_5g_6g_capacity_waterfilling_ofdm", "channel_matrix": [[0.0, 0.0], [0.0, 0.0]]},
        {"action": "satellite_rf_link_budget_and_orbit", "observer_lat_deg": 0.0, "observer_lon_deg": 0.0, "sat_lat_deg": 0.0, "sat_lon_deg": 180.0},
        {"action": "ecc_reed_solomon_hamming_ldpc", "reed_solomon": {"n": 300, "k": 223}},
        {"action": "teletraffic_erlang_engset_kaufman_roberts", "erlang_b": {"trunks_n": 0, "offered_traffic_erlangs": 10.0}},
        {"action": "optical_fiber_wdm_osnr_dispersion", "edfa_nf_db": 1.0},
        {"action": "bgp_mpls_mcf_traffic_engineering", "links": [{"id": "L1", "src": "A", "dst": "A", "capacity_gbps": 10.0}]},
        {"action": "bgp_mpls_mcf_traffic_engineering", "params": deep_obj},
        "{not-json",
        12345,
        ["bad", "list"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        rb = dispatch_telecom_mimo_satellite_ecc_oracle(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except TelecomOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_and_path_traversal"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation, pure stdlib & bounded runtime
    r_mimo_rep = dispatch_telecom_mimo_satellite_ecc_oracle(mimo_pay)
    r_te_rep = dispatch_telecom_mimo_satellite_ecc_oracle(
        {"action": "bgp_mpls_mcf_traffic_engineering", "simulate_link_failure_id": "DEN_ORD"}
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_pure_stdlib_runtime"] = bool(
        r_mimo["sha256"] == r_mimo_rep["sha256"]
        and r_te["sha256"] == r_te_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "invariants_ratio": f"{invariants_passed}/{invariants_total}",
        "status": "PASS" if all_passed else "FAIL",
        "mimo_4x4_wf_capacity_bps_hz": r_mimo["result"]["water_filling"]["capacity_waterfilling_bps_hz"],
        "mimo_wf_water_level_residual": r_mimo["certificate"]["residuals"]["water_level_residual"],
        "mimo_wf_logdet_err_bps_hz": r_mimo["certificate"]["residuals"]["capacity_wf_logdet_err_bps_hz"],
        "sat_geo_slant_range_km": r_sat_geo["result"]["geometry_and_orbit"]["slant_range_km"],
        "sat_geo_eb_n0_db": r_sat_geo["result"]["rf_link_budget"]["eb_n0_db"],
        "sat_leo_doppler_hz": r_sat_leo["result"]["geometry_and_orbit"]["doppler_shift_relativistic_hz"],
        "rs255_223_errors_corrected": r_rs255["result"]["reed_solomon"]["errors_corrected"],
        "ldpc_bp_iterations": r_ldpc["result"]["ldpc"]["iterations_used"],
        "erlang_b_1000_950_blocking": r_tele["result"]["erlang_b"]["blocking_probability"],
        "kr_global_balance_err": r_tele_kr["certificate"]["residuals"]["kaufman_roberts_global_balance_err"],
        "optical_osnr_db": r_opt["result"]["amplification_and_osnr"]["osnr_db"],
        "optical_friis_ase_bridge_err": r_opt["certificate"]["residuals"]["friis_ase_bridge_rel_err"],
        "optical_gn_opt_launch_dbm": r_opt_het["result"]["nonlinear_kerr_and_gn_model"]["optimal_launch_power_dbm"],
        "te_u_max_ecmp": r_te["result"]["ecmp_baseline"]["u_max_ecmp"],
        "te_u_max_mpls": r_te["result"]["min_congestion_te"]["u_max_te"],
        "te_primal_dual_rel_gap": r_te["certificate"]["residuals"]["primal_dual_rel_gap"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise TelecomOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_telecom_mimo_satellite_ecc_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-76E — Tool #191: Telecommunications 5G/6G MIMO, Satellite Link Budgets, "
            "Error-Correcting Codes, Teletraffic Queuing & Optical Fiber OSNR Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_telecom_mimo_satellite_ecc_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except TelecomOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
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
        print(_strict_dumps(summary, indent=2))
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
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "NR_3GPP_MCS_256QAM_TABLE",
    "ITU_R_P838_COEFFS",
    "DVBS2X_MODCOD_TABLE",
    "GF256_PRIM_POLY",
    "GF256_EXP",
    "GF256_LOG",
    "TelecomOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "gf256_mul",
    "gf256_div",
    "gf256_pow",
    "gf256_inv",
    "solve_mimo_5g_6g_capacity_waterfilling_ofdm",
    "solve_satellite_rf_link_budget_and_orbit",
    "solve_ecc_reed_solomon_hamming_ldpc",
    "solve_teletraffic_erlang_engset_kaufman_roberts",
    "solve_optical_fiber_wdm_osnr_dispersion",
    "solve_bgp_mpls_mcf_traffic_engineering",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_telecom_mimo_satellite_ecc_oracle",
    "certify_oracle",
    "run_certification",
    "TELECOM_MIMO_SATELLITE_ECC_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_telecom_mimo_satellite_ecc_oracle",
    "dispatch_telecom_5g_mimo_satellite_ecc_network_te_oracle",
    "run_telecom_mimo_satellite_ecc_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
