#!/usr/bin/env python3
r"""Tool #29: Deterministic Network CIDR/Firewall ACL Auditor, Regex ReDoS/DFA Equivalence
& CFG LL(1)/Earley Parser Oracle.

100% deterministic, zero-fabrication networking/ACL and formal-language compiler verifier
built strictly on the Python standard library (ZERO third-party dependencies, ZERO
eval/exec/compile/__import__, strict state/rule/string/parse caps, guaranteed finite
JSON-serializable responses).

Modes:
  1. `cidr_routing_and_firewall_audit`:
     - Exact IPv4/IPv6 VLSM optimal non-overlapping subnet allocation (`allocate_vlsm`),
       strictly verifying containment, zero pairwise overlaps, usable host capacity, and
       exact remaining free blocks via `ipaddress.collapse_addresses`.
     - Exact CIDR overlap/containment check and supernet aggregation (`collapse_addresses`).
     - Exact Longest-Prefix-Match (LPM) route lookup for IPv4 & IPv6 routing tables.
     - Ordered Firewall ACL Policy Verifier (`rules`: `{id, action: ALLOW|DENY, proto,
       src_cidr, dst_cidr, dst_port_range[, src_port_range]}`): exact 5-dimensional
       hyper-rectangle subtraction proving single-rule AND multi-rule union shadowing,
       redundancy, partial overlaps (correlation/generalization), concrete witness packets,
       and exact first-match packet traces.

  2. `regex_redos_and_dfa_verifier`:
     - Pure-Python regex AST parser (`|`, concat, `*`, `+`, `?`, `{m,n}`, lazy quantifiers,
       `(...)`, `(?:...)`, character classes `[...]`, negated classes `[^...]`, shorthand
       escapes `\d\D\w\W\s\S`, `.`, anchors `^`/`$`) -> Thompson NFA -> exact minterm
       alphabet partitioning -> subset-construction complete DFA (with strict
       `max_dfa_states` cap) -> Hopcroft minimal DFA.
     - Exact Regex Equivalence & Containment Checker (`are_equivalent`, `is_subset`,
       `a_subset_of_b`, `b_subset_of_a`, `counterexample_string`) via product-DFA BFS
       over symmetric difference `L(A) \\ L(B)` and `L(B) \\ L(A)`.
     - Deterministic ReDoS Ambiguity / Backtracking Auditor analyzing exact simple-epsilon
       multiplicity & NFA product/triple graphs for EDA (Exponential Degree of Ambiguity)
       and IDA (Infinite/Polynomial Degree of Ambiguity), classifying `SAFE`,
       `POLYNOMIAL_RISK`, or `EXPONENTIAL_REDOS` with a DFA-verified concrete witness
       attack pattern (never executing catastrophic backtracking in Python's `re`).

  3. `cfg_ll1_and_earley_parser`:
     - Exact Context-Free Grammar analyzer computing `NULLABLE`, `FIRST`, and `FOLLOW`
       fixed-point sets, direct & indirect left-recursion detection (including through
       nullable prefixes via Tarjan SCC), and exact LL(1) parse table with `FIRST/FIRST`,
       `FIRST/FOLLOW`, and `FOLLOW/FOLLOW` conflict diagnostics.
     - Complete Earley Chart Parser (with Aycock-Horspool nullable handling & exact SPPF
       parse forest construction) accepting arbitrary CFGs (left-recursive, nullable,
       ambiguous, and cyclic), returning `accepted`, exact capped `parse_count`,
       `is_ambiguous`, `infinitely_ambiguous`, up to 2 sample parse trees, and exact
       syntax-error token index + expected lookahead terminals when rejected.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import math
from typing import Any


# ---------------------------------------------------------------------------
# Strict Safety & Resource Caps
# ---------------------------------------------------------------------------
_MAX_VLSM_SUBNETS = 1024
_MAX_CIDR_INPUTS = 2048
_MAX_ROUTES = 4096
_MAX_QUERY_IPS = 2048
_MAX_FIREWALL_RULES = 512
_MAX_PACKET_TRACES = 2048
_MAX_RESIDUAL_BOXES = 4096

_MAX_REGEX_LEN = 512
_MAX_REPEAT_BOUND = 64
_MAX_AST_NODES = 1024
_MAX_NFA_STATES = 2048
_DEFAULT_MAX_DFA_STATES = 1024
_HARD_MAX_DFA_STATES = 4096
_MAX_PRODUCT_VISITED = 200_000
_MAX_TRIPLE_VISITED = 100_000
_MAX_TEST_STRINGS = 256
_MAX_TEST_STRING_LEN = 2048

_MAX_GRAMMAR_PRODUCTIONS = 512
_MAX_GRAMMAR_SYMBOLS = 256
_MAX_TOKENS = 512
_DEFAULT_MAX_PARSE_COUNT = 10_000
_HARD_MAX_PARSE_COUNT = 1_000_000
_MAX_EARLEY_ITEMS = 150_000

_ASCII_DOMAIN_SIZE = 128
_EPSILON_SYMBOL = "ε"
_EPSILON_ALIASES = frozenset({"", "ε", "eps", "epsilon", "EPS", "EPSILON", "lambda", "λ"})


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
NETWORK_GRAMMAR_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "network_firewall_grammar_oracle",
        "description": (
            "100% deterministic, pure-stdlib Network CIDR/Firewall ACL Auditor, Regex ReDoS/DFA "
            "Equivalence Verifier & CFG LL(1)/Earley Parser Oracle. Modes: "
            "`cidr_routing_and_firewall_audit` (exact IPv4/IPv6 VLSM optimal non-overlapping "
            "subnet allocation, CIDR overlap/containment & supernet collapse_addresses, exact "
            "Longest-Prefix-Match LPM routing, and ordered Firewall ACL policy auditor detecting "
            "single-rule & multi-rule union shadowed rules, redundant rules, partial overlaps, "
            "and exact packet traces), "
            "`regex_redos_and_dfa_verifier` (pure-Python regex AST -> Thompson NFA -> minimal "
            "DFA with strict max_dfa_states cap; exact language equivalence, subset containment "
            "& shortest BFS counterexample string; and deterministic EDA/IDA ReDoS backtracking "
            "auditor classifying SAFE, POLYNOMIAL_RISK, or EXPONENTIAL_REDOS with DFA-verified "
            "witness attack pattern), "
            "`cfg_ll1_and_earley_parser` (exact CFG NULLABLE/FIRST/FOLLOW sets, direct & indirect "
            "left-recursion detection, LL(1) parse table & FIRST/FIRST or FIRST/FOLLOW conflict "
            "diagnostics, plus complete Earley chart parser with SPPF exact parse_count, ambiguity "
            "detection, sample parse trees, and exact syntax-error token index)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "cidr_routing_and_firewall_audit",
                        "regex_redos_and_dfa_verifier",
                        "cfg_ll1_and_earley_parser",
                    ],
                    "description": "Verification engine mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "cidr_routing_and_firewall_audit -> {op ('vlsm'|'cidr_audit'|'lpm'|'firewall_audit'|'combined'), "
                        "parent_cidr, host_counts, allow_rfc3021, cidrs, check_containment, routes, query_ips, "
                        "rules, packets, default_action}; "
                        "regex_redos_and_dfa_verifier -> {op ('equivalence'|'redos'|'both'|'match'), "
                        "regex, regex_a, regex_b, max_dfa_states, test_strings, attack_repeat}; "
                        "cfg_ll1_and_earley_parser -> {productions or grammar, start_symbol, "
                        "tokens or input_string, tokenize_mode, max_parse_count, include_parse_trees}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# JSON Sanitization & Determinism Helpers
# ---------------------------------------------------------------------------
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert values into strictly finite JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered: {obj!r}")
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_to_json_safe(v) for v in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    return str(obj)


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(_to_json_safe(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ===========================================================================
# MODE 1: CIDR Routing, VLSM & Ordered Firewall ACL Policy Verifier
# ===========================================================================
def _parse_network(cidr_str: Any, *, strict: bool = False) -> ipaddress.IPv4Network | ipaddress.IPv6Network:
    if not isinstance(cidr_str, str) or not cidr_str.strip():
        raise ValueError(f"Invalid CIDR string: {cidr_str!r}")
    s = cidr_str.strip()
    try:
        return ipaddress.ip_network(s, strict=strict)
    except ValueError as exc:
        raise ValueError(f"Invalid CIDR '{s}': {exc}") from exc


def _parse_ip_address(ip_str: Any) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if not isinstance(ip_str, str) or not ip_str.strip():
        raise ValueError(f"Invalid IP address: {ip_str!r}")
    s = ip_str.strip()
    try:
        return ipaddress.ip_address(s)
    except ValueError as exc:
        raise ValueError(f"Invalid IP address '{s}': {exc}") from exc


def _usable_hosts_for_prefix(version: int, prefixlen: int, *, allow_rfc3021: bool = False) -> int:
    max_bits = 32 if version == 4 else 128
    total = 1 << (max_bits - prefixlen)
    if version == 6:
        return total
    # IPv4
    if prefixlen == 32:
        return 1
    if prefixlen == 31:
        return 2 if allow_rfc3021 else 0
    return max(0, total - 2)


def _required_prefix_for_hosts(version: int, host_count: int, *, allow_rfc3021: bool = False) -> int:
    if isinstance(host_count, bool) or not isinstance(host_count, int):
        raise ValueError(f"Host count must be an integer, got {host_count!r}")
    if host_count <= 0:
        raise ValueError(f"Host count must be positive, got {host_count}")
    if version == 6:
        host_bits = (host_count - 1).bit_length()
        if host_bits > 128:
            raise ValueError(f"Host count {host_count} exceeds IPv6 address space")
        return 128 - host_bits
    # IPv4
    if allow_rfc3021:
        if host_count == 1:
            return 32
        if host_count == 2:
            return 31
    # Standard IPv4 subnetting: 2^k - 2 >= host_count, with k >= 2
    needed_total = host_count + 2
    host_bits = max(2, (needed_total - 1).bit_length())
    if host_bits > 32:
        raise ValueError(f"Host count {host_count} exceeds IPv4 address space")
    return 32 - host_bits


def _normalize_vlsm_requests(host_counts: Any) -> list[dict[str, Any]]:
    reqs: list[dict[str, Any]] = []
    if isinstance(host_counts, dict):
        for idx, (name, count) in enumerate(host_counts.items()):
            reqs.append({"name": str(name), "requested_hosts": count, "input_index": idx})
    elif isinstance(host_counts, list):
        for idx, item in enumerate(host_counts):
            if isinstance(item, dict):
                name = str(item.get("name", item.get("label", item.get("id", f"subnet_{idx}"))))
                cnt = None
                for key in ("hosts", "host_count", "requested_hosts", "size", "count"):
                    if key in item:
                        cnt = item[key]
                        break
                if cnt is None:
                    raise ValueError(f"VLSM request at index {idx} missing host count field")
                reqs.append({"name": name, "requested_hosts": cnt, "input_index": idx})
            else:
                reqs.append({"name": f"subnet_{idx}", "requested_hosts": item, "input_index": idx})
    else:
        raise ValueError("host_counts must be a list of ints/dicts or a mapping {name: host_count}")

    if not reqs:
        raise ValueError("host_counts must be non-empty")
    if len(reqs) > _MAX_VLSM_SUBNETS:
        raise ValueError(f"VLSM request count {len(reqs)} exceeds cap {_MAX_VLSM_SUBNETS}")
    return reqs


def allocate_vlsm(
    parent_cidr: str,
    host_counts: list[int] | list[dict[str, Any]] | dict[str, int],
    *,
    allow_rfc3021: bool = False,
) -> dict[str, Any]:
    """Exact IPv4/IPv6 VLSM optimal non-overlapping subnet allocation.

    Sorts requests largest-block-first (provably optimal zero-fragmentation binary buddy
    packing) and verifies containment, pairwise disjointness, usable capacity, and exact
    remaining unallocated supernets via `ipaddress.collapse_addresses`.
    """
    parent = _parse_network(parent_cidr, strict=False)
    reqs = _normalize_vlsm_requests(host_counts)
    version = parent.version
    max_bits = 32 if version == 4 else 128

    enriched: list[dict[str, Any]] = []
    total_required_addresses = 0
    for req in reqs:
        hc = req["requested_hosts"]
        prefixlen = _required_prefix_for_hosts(version, hc, allow_rfc3021=allow_rfc3021)
        block_size = 1 << (max_bits - prefixlen)
        total_required_addresses += block_size
        enriched.append({
            **req,
            "target_prefixlen": prefixlen,
            "block_size": block_size,
        })

    # Optimal VLSM ordering: largest block (smallest prefixlen) first, deterministic tie-break
    ordered = sorted(enriched, key=lambda r: (-r["block_size"], r["input_index"]))

    parent_start = int(parent.network_address)
    parent_end = int(parent.broadcast_address)
    parent_size = parent.num_addresses

    if total_required_addresses > parent_size or any(r["target_prefixlen"] < parent.prefixlen for r in ordered):
        return {
            "ok": True,
            "feasible": False,
            "parent_cidr": str(parent),
            "ip_version": version,
            "allow_rfc3021": allow_rfc3021,
            "parent_total_addresses": parent_size,
            "required_total_addresses": total_required_addresses,
            "overflow_addresses": max(0, total_required_addresses - parent_size),
            "allocations": [],
            "unallocated_cidrs": [str(parent)],
            "non_overlapping_verified": True,
            "reason": (
                f"Insufficient parent address space in {parent}: required "
                f"{total_required_addresses} addresses, available {parent_size}"
            ),
        }

    cursor = parent_start
    allocated_nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    allocations: list[dict[str, Any]] = []

    for alloc_order, item in enumerate(ordered):
        bsize = item["block_size"]
        plen = item["target_prefixlen"]
        # Align cursor up to multiple of bsize (always exact when sorted largest-first!)
        rem = cursor % bsize
        if rem != 0:
            cursor += bsize - rem
        if cursor + bsize - 1 > parent_end:
            return {
                "ok": True,
                "feasible": False,
                "parent_cidr": str(parent),
                "ip_version": version,
                "allow_rfc3021": allow_rfc3021,
                "parent_total_addresses": parent_size,
                "required_total_addresses": total_required_addresses,
                "overflow_addresses": (cursor + bsize - 1) - parent_end,
                "allocations": [],
                "unallocated_cidrs": [str(parent)],
                "non_overlapping_verified": True,
                "reason": f"Alignment overflow allocating '{item['name']}' (/{plen}) inside {parent}",
            }

        net_addr = ipaddress.ip_address(cursor)
        net = ipaddress.ip_network(f"{net_addr}/{plen}", strict=True)
        usable = _usable_hosts_for_prefix(version, plen, allow_rfc3021=allow_rfc3021)

        # Compute first/last usable host strings accurately
        if version == 4:
            if plen == 32:
                first_host = str(net.network_address)
                last_host = str(net.network_address)
            elif plen == 31:
                first_host = str(net.network_address)
                last_host = str(net.broadcast_address)
            else:
                first_host = str(ipaddress.IPv4Address(int(net.network_address) + 1))
                last_host = str(ipaddress.IPv4Address(int(net.broadcast_address) - 1))
        else:
            first_host = str(net.network_address)
            last_host = str(net.broadcast_address)

        allocated_nets.append(net)
        allocations.append({
            "name": item["name"],
            "input_index": item["input_index"],
            "allocation_order": alloc_order,
            "requested_hosts": item["requested_hosts"],
            "cidr": str(net),
            "network_address": str(net.network_address),
            "broadcast_address": str(net.broadcast_address),
            "netmask": str(net.netmask),
            "prefix_length": plen,
            "total_addresses": net.num_addresses,
            "usable_hosts": usable,
            "wasted_host_slots": usable - item["requested_hosts"],
            "first_usable_host": first_host,
            "last_usable_host": last_host,
        })
        cursor += bsize

    # Independent invariant verification: containment, capacity, pairwise disjointness
    for idx, net in enumerate(allocated_nets):
        if not net.subnet_of(parent):  # type: ignore[arg-type]
            raise RuntimeError(f"Internal invariant error: {net} not inside {parent}")
        if allocations[idx]["usable_hosts"] < allocations[idx]["requested_hosts"]:
            raise RuntimeError(f"Internal invariant error: insufficient hosts in {net}")
    sorted_nets = sorted(allocated_nets, key=lambda n: (int(n.network_address), n.prefixlen))
    for i in range(len(sorted_nets) - 1):
        if sorted_nets[i].overlaps(sorted_nets[i + 1]):  # type: ignore[arg-type]
            raise RuntimeError(f"Internal invariant error: overlap {sorted_nets[i]} & {sorted_nets[i + 1]}")

    # Exact unallocated residual supernets using address_exclude
    free_blocks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = [parent]
    for net in allocated_nets:
        next_free: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for fb in free_blocks:
            if net.subnet_of(fb):  # type: ignore[arg-type]
                if net != fb:
                    next_free.extend(fb.address_exclude(net))  # type: ignore[arg-type]
            else:
                next_free.append(fb)
        free_blocks = next_free

    collapsed_free = list(ipaddress.collapse_addresses(free_blocks)) if free_blocks else []  # type: ignore[arg-type]
    unallocated_addresses = sum(n.num_addresses for n in collapsed_free)
    if total_required_addresses + unallocated_addresses != parent_size:
        raise RuntimeError("Internal invariant error: allocated + unallocated != parent size")

    return {
        "ok": True,
        "feasible": True,
        "parent_cidr": str(parent),
        "ip_version": version,
        "allow_rfc3021": allow_rfc3021,
        "parent_total_addresses": parent_size,
        "total_allocated_addresses": total_required_addresses,
        "total_unallocated_addresses": unallocated_addresses,
        "utilization_ratio": round(total_required_addresses / parent_size, 8),
        "total_wasted_host_slots": sum(a["wasted_host_slots"] for a in allocations),
        "non_overlapping_verified": True,
        "containment_verified": True,
        "allocations": allocations,
        "unallocated_cidrs": [str(n) for n in collapsed_free],
    }


def _audit_cidrs(
    cidrs: list[str],
    check_containment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact CIDR overlap/containment check and supernet aggregation (`collapse_addresses`)."""
    if not isinstance(cidrs, list):
        raise ValueError("'cidrs' must be a list of CIDR strings")
    if len(cidrs) > _MAX_CIDR_INPUTS:
        raise ValueError(f"CIDR count {len(cidrs)} exceeds cap {_MAX_CIDR_INPUTS}")

    parsed: list[tuple[int, str, ipaddress.IPv4Network | ipaddress.IPv6Network]] = []
    v4_nets: list[ipaddress.IPv4Network] = []
    v6_nets: list[ipaddress.IPv6Network] = []
    for idx, raw in enumerate(cidrs):
        net = _parse_network(raw, strict=False)
        parsed.append((idx, str(raw), net))
        if isinstance(net, ipaddress.IPv4Network):
            v4_nets.append(net)
        else:
            v6_nets.append(net)

    duplicates: list[dict[str, Any]] = []
    containments: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []

    n = len(parsed)
    for i in range(n):
        idx_i, _, net_i = parsed[i]
        for j in range(i + 1, n):
            idx_j, _, net_j = parsed[j]
            if net_i.version != net_j.version:
                continue
            if net_i == net_j:
                duplicates.append({"index_a": idx_i, "index_b": idx_j, "cidr": str(net_i)})
                overlaps.append({
                    "index_a": idx_i,
                    "cidr_a": str(net_i),
                    "index_b": idx_j,
                    "cidr_b": str(net_j),
                    "relation": "equal",
                })
            elif net_j.subnet_of(net_i):  # type: ignore[arg-type]
                containments.append({
                    "parent_index": idx_i,
                    "parent_cidr": str(net_i),
                    "child_index": idx_j,
                    "child_cidr": str(net_j),
                })
                overlaps.append({
                    "index_a": idx_i,
                    "cidr_a": str(net_i),
                    "index_b": idx_j,
                    "cidr_b": str(net_j),
                    "relation": "a_contains_b",
                })
            elif net_i.subnet_of(net_j):  # type: ignore[arg-type]
                containments.append({
                    "parent_index": idx_j,
                    "parent_cidr": str(net_j),
                    "child_index": idx_i,
                    "child_cidr": str(net_i),
                })
                overlaps.append({
                    "index_a": idx_i,
                    "cidr_a": str(net_i),
                    "index_b": idx_j,
                    "cidr_b": str(net_j),
                    "relation": "b_contains_a",
                })

    collapsed_v4 = [str(net) for net in ipaddress.collapse_addresses(v4_nets)] if v4_nets else []
    collapsed_v6 = [str(net) for net in ipaddress.collapse_addresses(v6_nets)] if v6_nets else []
    collapsed_all = collapsed_v4 + collapsed_v6
    unique_v4_addrs = sum(ipaddress.IPv4Network(c).num_addresses for c in collapsed_v4)
    unique_v6_addrs = sum(ipaddress.IPv6Network(c).num_addresses for c in collapsed_v6)

    result: dict[str, Any] = {
        "ok": True,
        "input_count": n,
        "canonical_cidrs": [str(net) for _, _, net in parsed],
        "has_overlaps": len(overlaps) > 0,
        "all_disjoint": len(overlaps) == 0,
        "duplicates": duplicates,
        "containments": containments,
        "overlaps": overlaps,
        "collapsed_cidrs": collapsed_all,
        "collapsed_ipv4": collapsed_v4,
        "collapsed_ipv6": collapsed_v6,
        "total_unique_ipv4_addresses": unique_v4_addrs,
        "total_unique_ipv6_addresses": unique_v6_addrs,
    }

    if check_containment is not None:
        if not isinstance(check_containment, dict):
            raise ValueError("'check_containment' must be a dict with 'parent' and 'child' (or 'ip')")
        p_raw = check_containment.get("parent", check_containment.get("parent_cidr"))
        parent_net = _parse_network(p_raw, strict=False)
        if "ip" in check_containment:
            ip_obj = _parse_ip_address(check_containment["ip"])
            contained = (ip_obj.version == parent_net.version) and (ip_obj in parent_net)
            result["containment_check"] = {
                "parent": str(parent_net),
                "ip": str(ip_obj),
                "contains": contained,
                "same_version": ip_obj.version == parent_net.version,
            }
        else:
            c_raw = check_containment.get("child", check_containment.get("child_cidr"))
            child_net = _parse_network(c_raw, strict=False)
            same_ver = child_net.version == parent_net.version
            is_sub = same_ver and child_net.subnet_of(parent_net)  # type: ignore[arg-type]
            is_ov = same_ver and child_net.overlaps(parent_net)  # type: ignore[arg-type]
            result["containment_check"] = {
                "parent": str(parent_net),
                "child": str(child_net),
                "is_subnet_of": is_sub,
                "contains": is_sub,
                "overlaps": is_ov,
                "same_version": same_ver,
            }

    return result


def _lpm_route_lookup(routes: list[Any], query_ips: list[str]) -> dict[str, Any]:
    """Exact Longest-Prefix-Match (LPM) routing table evaluation for IPv4 & IPv6."""
    if not isinstance(routes, list):
        raise ValueError("'routes' must be a list")
    if len(routes) > _MAX_ROUTES:
        raise ValueError(f"Route count {len(routes)} exceeds cap {_MAX_ROUTES}")
    if not isinstance(query_ips, list):
        raise ValueError("'query_ips' must be a list of IP strings")
    if len(query_ips) > _MAX_QUERY_IPS:
        raise ValueError(f"Query IP count {len(query_ips)} exceeds cap {_MAX_QUERY_IPS}")

    parsed_routes: list[dict[str, Any]] = []
    for idx, raw in enumerate(routes):
        if isinstance(raw, str):
            net = _parse_network(raw, strict=False)
            parsed_routes.append({
                "id": f"route_{idx}",
                "index": idx,
                "network": net,
                "cidr": str(net),
                "prefix_length": net.prefixlen,
                "version": net.version,
                "next_hop": None,
                "interface": None,
                "metric": 0,
            })
        elif isinstance(raw, dict):
            cidr_raw = raw.get("prefix", raw.get("cidr", raw.get("destination", raw.get("network"))))
            net = _parse_network(cidr_raw, strict=False)
            metric_raw = raw.get("metric", 0)
            if isinstance(metric_raw, bool) or not isinstance(metric_raw, (int, float)):
                raise ValueError(f"Route metric must be numeric, got {metric_raw!r}")
            parsed_routes.append({
                "id": str(raw.get("id", raw.get("name", f"route_{idx}"))),
                "index": idx,
                "network": net,
                "cidr": str(net),
                "prefix_length": net.prefixlen,
                "version": net.version,
                "next_hop": raw.get("next_hop", raw.get("gateway")),
                "interface": raw.get("interface", raw.get("iface", raw.get("dev"))),
                "metric": metric_raw,
            })
        else:
            raise ValueError(f"Route entry at index {idx} must be a dict or CIDR string")

    lookups: list[dict[str, Any]] = []
    for raw_ip in query_ips:
        ip_obj = _parse_ip_address(raw_ip)
        matches = [
            r for r in parsed_routes
            if r["version"] == ip_obj.version and ip_obj in r["network"]
        ]
        # Longest prefix length wins; then lowest metric; then earliest table index
        matches.sort(key=lambda r: (-r["prefix_length"], r["metric"], r["index"]))
        if matches:
            best = matches[0]
            ecmp_ties = [
                r["id"] for r in matches
                if r["prefix_length"] == best["prefix_length"] and r["metric"] == best["metric"]
            ]
            lookups.append({
                "ip": str(ip_obj),
                "ip_version": ip_obj.version,
                "matched": True,
                "matched_route_id": best["id"],
                "matched_prefix": best["cidr"],
                "prefix_length": best["prefix_length"],
                "next_hop": best["next_hop"],
                "interface": best["interface"],
                "metric": best["metric"],
                "ecmp_tie_route_ids": ecmp_ties if len(ecmp_ties) > 1 else [],
                "all_matching_prefixes": [
                    {
                        "id": r["id"],
                        "prefix": r["cidr"],
                        "prefix_length": r["prefix_length"],
                        "next_hop": r["next_hop"],
                        "metric": r["metric"],
                    }
                    for r in matches
                ],
            })
        else:
            lookups.append({
                "ip": str(ip_obj),
                "ip_version": ip_obj.version,
                "matched": False,
                "matched_route_id": None,
                "matched_prefix": None,
                "prefix_length": None,
                "next_hop": None,
                "interface": None,
                "metric": None,
                "ecmp_tie_route_ids": [],
                "all_matching_prefixes": [],
            })

    return {
        "ok": True,
        "route_count": len(parsed_routes),
        "lookup_count": len(lookups),
        "lookups": lookups,
    }


# --- Firewall ACL 5-D Hyper-Rectangle Exact Verifier ---
@dataclass(frozen=True)
class _ACLBox:
    protos: frozenset[str]
    src_lo: int
    src_hi: int
    dst_lo: int
    dst_hi: int
    dport_lo: int
    dport_hi: int
    sport_lo: int
    sport_hi: int

    def intersects(self, other: _ACLBox) -> bool:
        return (
            bool(self.protos & other.protos)
            and self.src_lo <= other.src_hi and other.src_lo <= self.src_hi
            and self.dst_lo <= other.dst_hi and other.dst_lo <= self.dst_hi
            and self.dport_lo <= other.dport_hi and other.dport_lo <= self.dport_hi
            and self.sport_lo <= other.sport_hi and other.sport_lo <= self.sport_hi
        )

    def intersection(self, other: _ACLBox) -> _ACLBox | None:
        ps = self.protos & other.protos
        if not ps:
            return None
        s_lo = max(self.src_lo, other.src_lo)
        s_hi = min(self.src_hi, other.src_hi)
        if s_lo > s_hi:
            return None
        d_lo = max(self.dst_lo, other.dst_lo)
        d_hi = min(self.dst_hi, other.dst_hi)
        if d_lo > d_hi:
            return None
        dp_lo = max(self.dport_lo, other.dport_lo)
        dp_hi = min(self.dport_hi, other.dport_hi)
        if dp_lo > dp_hi:
            return None
        sp_lo = max(self.sport_lo, other.sport_lo)
        sp_hi = min(self.sport_hi, other.sport_hi)
        if sp_lo > sp_hi:
            return None
        return _ACLBox(ps, s_lo, s_hi, d_lo, d_hi, dp_lo, dp_hi, sp_lo, sp_hi)

    def subset_of(self, other: _ACLBox) -> bool:
        return (
            self.protos.issubset(other.protos)
            and other.src_lo <= self.src_lo and self.src_hi <= other.src_hi
            and other.dst_lo <= self.dst_lo and self.dst_hi <= other.dst_hi
            and other.dport_lo <= self.dport_lo and self.dport_hi <= other.dport_hi
            and other.sport_lo <= self.sport_lo and self.sport_hi <= other.sport_hi
        )


def _subtract_box(a: _ACLBox, b: _ACLBox) -> list[_ACLBox]:
    """Exact disjoint decomposition of hyper-rectangle A \\ B (at most 9 disjoint boxes)."""
    if not a.intersects(b):
        return [a]
    pieces: list[_ACLBox] = []
    # 1. Protocol dimension
    diff_protos = a.protos - b.protos
    if diff_protos:
        pieces.append(_ACLBox(
            diff_protos, a.src_lo, a.src_hi, a.dst_lo, a.dst_hi,
            a.dport_lo, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    rem_protos = a.protos & b.protos

    # 2. Source IP interval
    if a.src_lo < b.src_lo:
        pieces.append(_ACLBox(
            rem_protos, a.src_lo, b.src_lo - 1, a.dst_lo, a.dst_hi,
            a.dport_lo, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    if a.src_hi > b.src_hi:
        pieces.append(_ACLBox(
            rem_protos, b.src_hi + 1, a.src_hi, a.dst_lo, a.dst_hi,
            a.dport_lo, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    rem_src_lo = max(a.src_lo, b.src_lo)
    rem_src_hi = min(a.src_hi, b.src_hi)

    # 3. Destination IP interval
    if a.dst_lo < b.dst_lo:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, a.dst_lo, b.dst_lo - 1,
            a.dport_lo, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    if a.dst_hi > b.dst_hi:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, b.dst_hi + 1, a.dst_hi,
            a.dport_lo, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    rem_dst_lo = max(a.dst_lo, b.dst_lo)
    rem_dst_hi = min(a.dst_hi, b.dst_hi)

    # 4. Destination port interval
    if a.dport_lo < b.dport_lo:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, rem_dst_lo, rem_dst_hi,
            a.dport_lo, b.dport_lo - 1, a.sport_lo, a.sport_hi,
        ))
    if a.dport_hi > b.dport_hi:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, rem_dst_lo, rem_dst_hi,
            b.dport_hi + 1, a.dport_hi, a.sport_lo, a.sport_hi,
        ))
    rem_dp_lo = max(a.dport_lo, b.dport_lo)
    rem_dp_hi = min(a.dport_hi, b.dport_hi)

    # 5. Source port interval
    if a.sport_lo < b.sport_lo:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, rem_dst_lo, rem_dst_hi,
            rem_dp_lo, rem_dp_hi, a.sport_lo, b.sport_lo - 1,
        ))
    if a.sport_hi > b.sport_hi:
        pieces.append(_ACLBox(
            rem_protos, rem_src_lo, rem_src_hi, rem_dst_lo, rem_dst_hi,
            rem_dp_lo, rem_dp_hi, b.sport_hi + 1, a.sport_hi,
        ))
    return pieces


def _parse_acl_action(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s in ("ALLOW", "PERMIT", "ACCEPT", "PASS"):
        return "ALLOW"
    if s in ("DENY", "DROP", "REJECT", "BLOCK"):
        return "DENY"
    raise ValueError(f"Invalid firewall action {raw!r}; expected ALLOW or DENY")


def _parse_port_range(raw: Any, *, field_name: str = "dst_port_range") -> tuple[int, int]:
    if raw is None:
        return (0, 65535)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {field_name}: {raw!r}")
    if isinstance(raw, int):
        lo = hi = raw
    elif isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "any", "*", "all"):
            return (0, 65535)
        if "-" in s:
            parts = s.split("-", 1)
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
        elif ":" in s:
            parts = s.split(":", 1)
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
        else:
            lo = hi = int(s)
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 1:
            lo = hi = int(raw[0])
        elif len(raw) == 2:
            if isinstance(raw[0], bool) or isinstance(raw[1], bool):
                raise ValueError(f"Invalid {field_name}: {raw!r}")
            lo, hi = int(raw[0]), int(raw[1])
        else:
            raise ValueError(f"Invalid {field_name}: expected [lo, hi], got {raw!r}")
    elif isinstance(raw, dict):
        lo = int(raw.get("min", raw.get("start", raw.get("lo", 0))))
        hi = int(raw.get("max", raw.get("end", raw.get("hi", 65535))))
    else:
        raise ValueError(f"Invalid {field_name}: {raw!r}")

    if not (0 <= lo <= hi <= 65535):
        raise ValueError(f"{field_name} out of range [0, 65535]: ({lo}, {hi})")
    return (lo, hi)


def _parse_proto_spec(raw: Any) -> tuple[bool, frozenset[str]]:
    """Return (is_any, explicit_protocol_set)."""
    if raw is None:
        return (True, frozenset())
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "any", "*", "all", "ip"):
            return (True, frozenset())
        parts = [p.strip().lower() for p in s.split(",") if p.strip()]
        if any(p in ("any", "*", "all", "ip") for p in parts):
            return (True, frozenset())
        return (False, frozenset(parts))
    if isinstance(raw, (list, tuple, set, frozenset)):
        parts = [str(p).strip().lower() for p in raw if str(p).strip()]
        if not parts or any(p in ("any", "*", "all", "ip") for p in parts):
            return (True, frozenset())
        return (False, frozenset(parts))
    raise ValueError(f"Invalid protocol specification: {raw!r}")


def _witness_packet_from_box(box: _ACLBox, ip_version: int) -> dict[str, Any]:
    named_protos = sorted(p for p in box.protos if not p.startswith("__"))
    proto = named_protos[0] if named_protos else "tcp"
    src_ip = str(ipaddress.IPv4Address(box.src_lo) if ip_version == 4 else ipaddress.IPv6Address(box.src_lo))
    dst_ip = str(ipaddress.IPv4Address(box.dst_lo) if ip_version == 4 else ipaddress.IPv6Address(box.dst_lo))
    return {
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "proto": proto,
        "dst_port": box.dport_lo,
        "src_port": box.sport_lo,
    }


def _parse_acl_cidr_endpoint(raw: Any) -> tuple[bool, ipaddress.IPv4Network | ipaddress.IPv6Network | None]:
    if raw is None:
        return (True, None)
    s = str(raw).strip().lower()
    if s in ("", "any", "*", "all"):
        return (True, None)
    return (False, _parse_network(str(raw).strip(), strict=False))


def _audit_firewall_acl(
    rules: list[dict[str, Any]],
    packets: list[dict[str, Any]] | None = None,
    default_action: str = "DENY",
) -> dict[str, Any]:
    """Exact ordered Firewall ACL anomaly detector & packet trace evaluator."""
    if not isinstance(rules, list):
        raise ValueError("'rules' must be a list of rule dicts")
    if len(rules) > _MAX_FIREWALL_RULES:
        raise ValueError(f"Firewall rule count {len(rules)} exceeds cap {_MAX_FIREWALL_RULES}")
    def_action = _parse_acl_action(default_action)

    # First pass: parse rules, discover protocol universe & IP families present
    raw_parsed: list[dict[str, Any]] = []
    proto_universe: set[str] = {"tcp", "udp", "icmp"}
    any_proto_seen = False
    has_v4 = False
    has_v6 = False

    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f"Rule at index {idx} must be a dict")
        rid = str(rule.get("id", rule.get("name", f"rule_{idx}")))
        action = _parse_acl_action(rule.get("action"))
        proto_any, proto_set = _parse_proto_spec(rule.get("proto", rule.get("protocol", "any")))
        if proto_any:
            any_proto_seen = True
        else:
            proto_universe.update(proto_set)

        src_any, src_net = _parse_acl_cidr_endpoint(rule.get("src_cidr", rule.get("src", rule.get("source", "any"))))
        dst_any, dst_net = _parse_acl_cidr_endpoint(rule.get("dst_cidr", rule.get("dst", rule.get("destination", "any"))))

        if src_net is not None and dst_net is not None and src_net.version != dst_net.version:
            raise ValueError(f"Rule '{rid}' mixes IPv4 and IPv6 endpoints: {src_net} -> {dst_net}")

        family: int | None = None
        if src_net is not None:
            family = src_net.version
        elif dst_net is not None:
            family = dst_net.version

        if family == 4:
            has_v4 = True
        elif family == 6:
            has_v6 = True

        dport_raw = None
        for k in ("dst_port_range", "dst_ports", "dst_port", "port_range", "port"):
            if k in rule:
                dport_raw = rule[k]
                break
        dport_lo, dport_hi = _parse_port_range(dport_raw, field_name="dst_port_range")

        sport_raw = None
        for k in ("src_port_range", "src_ports", "src_port"):
            if k in rule:
                sport_raw = rule[k]
                break
        sport_lo, sport_hi = _parse_port_range(sport_raw, field_name="src_port_range")

        raw_parsed.append({
            "id": rid,
            "index": idx,
            "action": action,
            "proto_any": proto_any,
            "proto_set": proto_set,
            "src_any": src_any,
            "src_net": src_net,
            "dst_any": dst_any,
            "dst_net": dst_net,
            "family": family,
            "dport": (dport_lo, dport_hi),
            "sport": (sport_lo, sport_hi),
        })

    if packets:
        if not isinstance(packets, list):
            raise ValueError("'packets' must be a list of packet dicts")
        if len(packets) > _MAX_PACKET_TRACES:
            raise ValueError(f"Packet trace count {len(packets)} exceeds cap {_MAX_PACKET_TRACES}")
        for pkt in packets:
            if isinstance(pkt, dict) and "proto" in pkt and pkt["proto"]:
                p_low = str(pkt["proto"]).strip().lower()
                if p_low not in ("any", "*"):
                    proto_universe.add(p_low)

    if any_proto_seen:
        # Sentinel ensures a set of explicit protocols can never masquerade as covering "any"
        proto_universe.add("__other_proto__")
    full_protos = frozenset(proto_universe)

    if not has_v4 and not has_v6:
        has_v4 = True
    active_families: list[int] = []
    if has_v4:
        active_families.append(4)
    if has_v6:
        active_families.append(6)

    # Build per-family _ACLBox for each rule
    family_boxes: dict[int, list[tuple[dict[str, Any], _ACLBox]]] = {f: [] for f in active_families}
    v4_any = ipaddress.IPv4Network("0.0.0.0/0")
    v6_any = ipaddress.IPv6Network("::/0")

    for r in raw_parsed:
        protos = full_protos if r["proto_any"] else r["proto_set"]
        fams = [r["family"]] if r["family"] is not None else active_families
        for fam in fams:
            default_net = v4_any if fam == 4 else v6_any
            s_net = default_net if r["src_any"] else r["src_net"]
            d_net = default_net if r["dst_any"] else r["dst_net"]
            assert s_net is not None and d_net is not None
            box = _ACLBox(
                protos=protos,
                src_lo=int(s_net.network_address),
                src_hi=int(s_net.broadcast_address),
                dst_lo=int(d_net.network_address),
                dst_hi=int(d_net.broadcast_address),
                dport_lo=r["dport"][0],
                dport_hi=r["dport"][1],
                sport_lo=r["sport"][0],
                sport_hi=r["sport"][1],
            )
            family_boxes[fam].append((r, box))

    shadowed_rules: list[dict[str, Any]] = []
    redundant_rules: list[dict[str, Any]] = []
    partial_overlaps: list[dict[str, Any]] = []
    upward_redundant_rules: list[dict[str, Any]] = []
    exact_union_check_capped = False

    for fam in active_families:
        entries = family_boxes[fam]
        m = len(entries)

        # Track pairwise and exact multi-rule union coverage for every rule j
        for j in range(m):
            rj, bj = entries[j]
            residual: list[_ACLBox] = [bj]
            covering_rules: list[dict[str, Any]] = []
            single_coverers: list[dict[str, Any]] = []
            union_capped_for_j = False

            for i in range(j):
                ri, bi = entries[i]
                inter = bj.intersection(bi)
                if inter is None:
                    continue

                is_full_single_cover = bj.subset_of(bi)
                if is_full_single_cover:
                    single_coverers.append(ri)

                if not union_capped_for_j and residual:
                    next_residual: list[_ACLBox] = []
                    carved = False
                    for piece in residual:
                        if piece.intersects(bi):
                            carved = True
                            next_residual.extend(_subtract_box(piece, bi))
                        else:
                            next_residual.append(piece)
                    if carved:
                        covering_rules.append(ri)
                    if len(next_residual) > _MAX_RESIDUAL_BOXES:
                        union_capped_for_j = True
                        exact_union_check_capped = True
                    else:
                        residual = next_residual

                # Record partial overlaps when rule j is NOT completely covered by rule i alone
                if not is_full_single_cover:
                    if bi.subset_of(bj):
                        relation = "generalization" if ri["action"] != rj["action"] else "subsumed_by_later_same_action"
                    else:
                        relation = "correlation"
                    partial_overlaps.append({
                        "ip_version": fam,
                        "earlier_rule_id": ri["id"],
                        "earlier_rule_index": ri["index"],
                        "earlier_action": ri["action"],
                        "later_rule_id": rj["id"],
                        "later_rule_index": rj["index"],
                        "later_action": rj["action"],
                        "action_conflict": ri["action"] != rj["action"],
                        "relation": relation,
                        "witness_packet": _witness_packet_from_box(inter, fam),
                    })

            # Classify complete unreachability (single-rule or multi-rule union)
            completely_covered = (not union_capped_for_j and len(residual) == 0) or (len(single_coverers) > 0)
            if completely_covered:
                if single_coverers:
                    first_cov = single_coverers[0]
                    cov_ids = [first_cov["id"]]
                    cov_actions = [first_cov["action"]]
                    multi_rule = False
                else:
                    cov_ids = [r["id"] for r in covering_rules]
                    cov_actions = sorted({r["action"] for r in covering_rules})
                    multi_rule = len(cov_ids) > 1

                witness = _witness_packet_from_box(bj, fam)
                if all(act == rj["action"] for act in cov_actions):
                    redundant_rules.append({
                        "ip_version": fam,
                        "rule_id": rj["id"],
                        "rule_index": rj["index"],
                        "rule_action": rj["action"],
                        "redundant_by": cov_ids,
                        "covering_actions": cov_actions,
                        "multi_rule_union": multi_rule,
                        "redundancy_kind": "multi_rule_same_action" if multi_rule else "single_rule_same_action",
                        "witness_packet": witness,
                    })
                else:
                    has_same = any(act == rj["action"] for act in cov_actions)
                    if not multi_rule:
                        skind = "single_rule_opposite_action"
                    elif has_same:
                        skind = "multi_rule_mixed_action"
                    else:
                        skind = "multi_rule_opposite_action"
                    shadowed_rules.append({
                        "ip_version": fam,
                        "rule_id": rj["id"],
                        "rule_index": rj["index"],
                        "rule_action": rj["action"],
                        "shadowed_by": cov_ids,
                        "covering_actions": cov_actions,
                        "multi_rule_union": multi_rule,
                        "shadow_kind": skind,
                        "witness_packet": witness,
                    })

        # Also check upward redundancy: earlier rule i fully contained in later same-action rule j
        # with ZERO intervening opposite-action rules intersecting rule i.
        for i in range(m):
            ri, bi = entries[i]
            for j in range(i + 1, m):
                rj, bj = entries[j]
                if not bi.intersects(bj):
                    continue
                if rj["action"] != ri["action"]:
                    # An intervening opposite-action rule intersects ri; stop looking for upward redundancy
                    break
                if bi.subset_of(bj):
                    upward_redundant_rules.append({
                        "ip_version": fam,
                        "rule_id": ri["id"],
                        "rule_index": ri["index"],
                        "rule_action": ri["action"],
                        "subsumed_by_later_rule_id": rj["id"],
                        "subsumed_by_later_rule_index": rj["index"],
                        "witness_packet": _witness_packet_from_box(bi, fam),
                    })
                    break

    # Evaluate exact packet traces (first-match semantics)
    packet_traces: list[dict[str, Any]] = []
    if packets:
        for p_idx, pkt in enumerate(packets):
            if not isinstance(pkt, dict):
                raise ValueError(f"Packet at index {p_idx} must be a dict")
            src_ip = _parse_ip_address(pkt.get("src_ip", pkt.get("src")))
            dst_ip = _parse_ip_address(pkt.get("dst_ip", pkt.get("dst")))
            if src_ip.version != dst_ip.version:
                raise ValueError(f"Packet {p_idx} mixes IPv4 and IPv6 addresses: {src_ip} -> {dst_ip}")
            proto = str(pkt.get("proto", pkt.get("protocol", "tcp"))).strip().lower()
            dst_port = int(pkt.get("dst_port", pkt.get("port", 0)))
            src_port = int(pkt.get("src_port", 0))
            if not (0 <= dst_port <= 65535) or not (0 <= src_port <= 65535):
                raise ValueError(f"Packet {p_idx} port out of range [0, 65535]")

            s_int = int(src_ip)
            d_int = int(dst_ip)
            fam = src_ip.version
            matched_ids: list[str] = []
            first_match: dict[str, Any] | None = None

            for r, box in family_boxes.get(fam, []):
                if (
                    (r["proto_any"] or proto in box.protos)
                    and box.src_lo <= s_int <= box.src_hi
                    and box.dst_lo <= d_int <= box.dst_hi
                    and box.dport_lo <= dst_port <= box.dport_hi
                    and box.sport_lo <= src_port <= box.sport_hi
                ):
                    matched_ids.append(r["id"])
                    if first_match is None:
                        first_match = r

            packet_traces.append({
                "packet_index": p_idx,
                "packet_id": pkt.get("id", f"pkt_{p_idx}"),
                "src_ip": str(src_ip),
                "dst_ip": str(dst_ip),
                "ip_version": fam,
                "proto": proto,
                "dst_port": dst_port,
                "src_port": src_port,
                "matched_rule_id": first_match["id"] if first_match is not None else None,
                "matched_rule_index": first_match["index"] if first_match is not None else None,
                "matched_default": first_match is None,
                "action": first_match["action"] if first_match is not None else def_action,
                "all_matching_rule_ids": matched_ids,
                "shadowed_later_rule_ids": matched_ids[1:],
            })

    has_anomalies = bool(shadowed_rules or redundant_rules)
    return {
        "ok": True,
        "rule_count": len(raw_parsed),
        "default_action": def_action,
        "ip_families_audited": active_families,
        "policy_clean": not has_anomalies,
        "exact_union_check_capped": exact_union_check_capped,
        "shadowed_count": len(shadowed_rules),
        "redundant_count": len(redundant_rules),
        "partial_overlap_count": len(partial_overlaps),
        "upward_redundant_count": len(upward_redundant_rules),
        "shadowed_rules": shadowed_rules,
        "redundant_rules": redundant_rules,
        "partial_overlaps": partial_overlaps,
        "upward_redundant_rules": upward_redundant_rules,
        "packet_traces": packet_traces,
    }


def solve_cidr_routing_and_firewall_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1 dispatcher: VLSM allocation, CIDR overlap/supernet, LPM routing & Firewall ACL."""
    op = str(params.get("op", "")).strip().lower()

    if op in ("vlsm", "allocate_vlsm", "subnet_allocation"):
        res = allocate_vlsm(
            params["parent_cidr"],
            params["host_counts"],
            allow_rfc3021=bool(params.get("allow_rfc3021", False)),
        )
        res["mode"] = "cidr_routing_and_firewall_audit"
        res["op"] = "vlsm"
        return res

    if op in ("cidr_audit", "cidr_overlap", "supernet", "collapse"):
        res = _audit_cidrs(
            params.get("cidrs", []),
            check_containment=params.get("check_containment"),
        )
        res["mode"] = "cidr_routing_and_firewall_audit"
        res["op"] = "cidr_audit"
        return res

    if op in ("lpm", "route_lookup", "routing"):
        q_ips = params.get("query_ips")
        if q_ips is None and "ip" in params:
            q_ips = [params["ip"]]
        elif q_ips is None and "dst_ip" in params:
            q_ips = [params["dst_ip"]]
        res = _lpm_route_lookup(params["routes"], q_ips if q_ips is not None else [])
        res["mode"] = "cidr_routing_and_firewall_audit"
        res["op"] = "lpm"
        return res

    if op in ("firewall_audit", "acl_audit", "firewall", "acl"):
        res = _audit_firewall_acl(
            params["rules"],
            packets=params.get("packets"),
            default_action=str(params.get("default_action", "DENY")),
        )
        res["mode"] = "cidr_routing_and_firewall_audit"
        res["op"] = "firewall_audit"
        return res

    if op not in ("", "combined", "all", "auto"):
        return {
            "ok": False,
            "error": (
                f"Unknown cidr_routing_and_firewall_audit op '{op}'; expected one of: "
                "vlsm, cidr_audit, lpm, firewall_audit, combined"
            ),
        }

    # Auto-detect requested subsections (ergonomic single or combined call)
    sections: dict[str, dict[str, Any]] = {}
    if "parent_cidr" in params and "host_counts" in params:
        sections["vlsm"] = allocate_vlsm(
            params["parent_cidr"],
            params["host_counts"],
            allow_rfc3021=bool(params.get("allow_rfc3021", False)),
        )
    if "cidrs" in params or "check_containment" in params:
        sections["cidr_analysis"] = _audit_cidrs(
            params.get("cidrs", []),
            check_containment=params.get("check_containment"),
        )
    if "routes" in params:
        q_ips = params.get("query_ips")
        if q_ips is None and "ip" in params:
            q_ips = [params["ip"]]
        elif q_ips is None and "dst_ip" in params:
            q_ips = [params["dst_ip"]]
        sections["lpm_routing"] = _lpm_route_lookup(
            params["routes"], q_ips if q_ips is not None else []
        )
    if "rules" in params:
        sections["firewall_audit"] = _audit_firewall_acl(
            params["rules"],
            packets=params.get("packets"),
            default_action=str(params.get("default_action", "DENY")),
        )

    if not sections:
        return {
            "ok": False,
            "error": (
                "No cidr_routing_and_firewall_audit inputs provided; supply one or more of: "
                "(parent_cidr + host_counts), cidrs/check_containment, routes, or rules"
            ),
        }

    if len(sections) == 1 and op != "combined":
        sec_name, sec_res = next(iter(sections.items()))
        return {
            **sec_res,
            "mode": "cidr_routing_and_firewall_audit",
            "section": sec_name,
        }

    return {
        "ok": True,
        "mode": "cidr_routing_and_firewall_audit",
        "op": "combined",
        **sections,
    }


# ===========================================================================
# MODE 2: Pure-Python Regex AST -> Thompson NFA -> Minimal DFA & ReDoS Auditor
# ===========================================================================
class RegexSyntaxError(ValueError):
    """Raised on malformed regular expressions."""


class RegexLimitError(RuntimeError):
    """Raised when NFA/DFA/AST resource caps are exceeded."""


# --- Regex AST Nodes ---
@dataclass(frozen=True)
class _REEmptyLang:
    pass


@dataclass(frozen=True)
class _REEpsilon:
    pass


@dataclass(frozen=True)
class _RECharSet:
    mask: int  # Bitmask over alphabet domain


@dataclass(frozen=True)
class _REAnchor:
    kind: str  # "start" ('^') or "end" ('$')


@dataclass(frozen=True)
class _REConcat:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class _REAlt:
    branches: tuple[Any, ...]


@dataclass(frozen=True)
class _REStar:
    inner: Any
    lazy: bool = False


@dataclass(frozen=True)
class _REPlus:
    inner: Any
    lazy: bool = False


@dataclass(frozen=True)
class _REOpt:
    inner: Any
    lazy: bool = False


class _AlphabetDomain:
    """Maps 7-bit ASCII [0..127] plus any extra explicit Unicode codepoints to bit indices."""

    def __init__(self, patterns: list[str]) -> None:
        self.extra_chars: list[int] = sorted(
            {ord(ch) for pat in patterns for ch in pat if ord(ch) >= _ASCII_DOMAIN_SIZE}
        )
        self.code_to_bit: dict[int, int] = {c: c for c in range(_ASCII_DOMAIN_SIZE)}
        self.bit_to_code: list[int] = list(range(_ASCII_DOMAIN_SIZE))
        for cp in self.extra_chars:
            bit = len(self.bit_to_code)
            self.code_to_bit[cp] = bit
            self.bit_to_code.append(cp)
        self.size: int = len(self.bit_to_code)
        self.full_mask: int = (1 << self.size) - 1

        self.digit_mask = self._range_mask(ord("0"), ord("9"))
        self.word_mask = (
            self._range_mask(ord("a"), ord("z"))
            | self._range_mask(ord("A"), ord("Z"))
            | self._range_mask(ord("0"), ord("9"))
            | self.char_mask("_")
        )
        self.space_mask = 0
        for ch in " \t\n\r\f\v":
            self.space_mask |= self.char_mask(ch)
        self.dot_mask = self.full_mask & ~self.char_mask("\n")

    def char_mask(self, ch: str) -> int:
        cp = ord(ch)
        bit = self.code_to_bit.get(cp)
        if bit is None:
            raise RegexSyntaxError(f"Character U+{cp:04X} outside registered alphabet domain")
        return 1 << bit

    def _range_mask(self, lo: int, hi: int) -> int:
        if lo > hi:
            raise RegexSyntaxError(f"Invalid character range {chr(lo)!r}-{chr(hi)!r}")
        m = 0
        if hi < _ASCII_DOMAIN_SIZE:
            for c in range(lo, hi + 1):
                m |= 1 << c
        else:
            for bit, cp in enumerate(self.bit_to_code):
                if lo <= cp <= hi:
                    m |= 1 << bit
        return m

    def representative_char(self, mask: int) -> str:
        """Select a clean deterministic representative character from a non-empty bitmask."""
        if mask == 0:
            raise ValueError("Cannot select representative from empty mask")
        # Priority order: lowercase a-z, digits 0-9, uppercase A-Z, safe punctuation, printable, any
        for lo, hi in ((ord("a"), ord("z")), (ord("0"), ord("9")), (ord("A"), ord("Z"))):
            for c in range(lo, hi + 1):
                if mask & (1 << c):
                    return chr(c)
        for ch in "!@#%_+-=:;.,/?~*$^&|()[]{}<> ":
            b = self.code_to_bit[ord(ch)]
            if mask & (1 << b):
                return ch
        for c in range(32, 127):
            if mask & (1 << c):
                return chr(c)
        # Fallback to lowest set bit
        lsb = mask & -mask
        bit = lsb.bit_length() - 1
        return chr(self.bit_to_code[bit])


class _RegexParser:
    """Pure-Python recursive-descent regular expression parser."""

    def __init__(self, pattern: str, domain: _AlphabetDomain) -> None:
        if not isinstance(pattern, str):
            raise RegexSyntaxError("Regex pattern must be a string")
        if len(pattern) > _MAX_REGEX_LEN:
            raise RegexLimitError(f"Regex length {len(pattern)} exceeds cap {_MAX_REGEX_LEN}")
        self.s = pattern
        self.n = len(pattern)
        self.pos = 0
        self.domain = domain
        self.node_count = 0

    def _bump(self, count: int = 1) -> None:
        self.node_count += count
        if self.node_count > _MAX_AST_NODES:
            raise RegexLimitError(f"Expanded regex AST exceeds cap {_MAX_AST_NODES} nodes")

    def parse(self) -> Any:
        ast = self._parse_alt()
        if self.pos != self.n:
            raise RegexSyntaxError(
                f"Unexpected character {self.s[self.pos]!r} at position {self.pos}"
            )
        return ast

    def _parse_alt(self) -> Any:
        branches = [self._parse_concat()]
        while self.pos < self.n and self.s[self.pos] == "|":
            self.pos += 1
            branches.append(self._parse_concat())
        if len(branches) == 1:
            return branches[0]
        self._bump()
        return _REAlt(tuple(branches))

    def _parse_concat(self) -> Any:
        pieces: list[Any] = []
        while self.pos < self.n and self.s[self.pos] not in "|)":
            pieces.append(self._parse_piece())
        if not pieces:
            self._bump()
            return _REEpsilon()
        if len(pieces) == 1:
            return pieces[0]
        self._bump()
        return _REConcat(tuple(pieces))

    def _parse_piece(self) -> Any:
        atom = self._parse_atom()
        if self.pos < self.n and self.s[self.pos] in "*+?{":
            ch = self.s[self.pos]
            if isinstance(atom, _REAnchor):
                raise RegexSyntaxError(f"Cannot quantify anchor at position {self.pos}")
            if ch == "*":
                self.pos += 1
                lazy = self._consume_lazy()
                self._bump()
                node: Any = _REStar(atom, lazy=lazy)
            elif ch == "+":
                self.pos += 1
                lazy = self._consume_lazy()
                self._bump()
                node = _REPlus(atom, lazy=lazy)
            elif ch == "?":
                self.pos += 1
                lazy = self._consume_lazy()
                self._bump()
                node = _REOpt(atom, lazy=lazy)
            else:  # '{m}', '{m,}', '{m,n}'
                node = self._parse_brace_quantifier(atom)
            # Reject unparenthesized chained quantifiers (like `a++` or `a**`)
            if self.pos < self.n and self.s[self.pos] in "*+?{":
                raise RegexSyntaxError(
                    f"Unparenthesized multiple repeat {self.s[self.pos]!r} at position {self.pos}"
                )
            return node
        return atom

    def _consume_lazy(self) -> bool:
        if self.pos < self.n and self.s[self.pos] == "?":
            self.pos += 1
            return True
        return False

    def _parse_brace_quantifier(self, atom: Any) -> Any:
        start_pos = self.pos
        self.pos += 1  # consume '{'
        m_str = self._read_digits()
        if not m_str:
            raise RegexSyntaxError(f"Invalid quantifier '{{' at position {start_pos}")
        m = int(m_str)
        has_comma = False
        n_val: int | None = m
        if self.pos < self.n and self.s[self.pos] == ",":
            has_comma = True
            self.pos += 1
            n_str = self._read_digits()
            n_val = int(n_str) if n_str else None
        if self.pos >= self.n or self.s[self.pos] != "}":
            raise RegexSyntaxError(f"Unclosed '{{' quantifier starting at position {start_pos}")
        self.pos += 1  # consume '}'
        lazy = self._consume_lazy()

        if m > _MAX_REPEAT_BOUND or (n_val is not None and n_val > _MAX_REPEAT_BOUND):
            raise RegexLimitError(
                f"Quantifier bound exceeds cap {_MAX_REPEAT_BOUND} at position {start_pos}"
            )
        if n_val is not None and n_val < m:
            raise RegexSyntaxError(
                f"Quantifier max {n_val} < min {m} at position {start_pos}"
            )

        parts: list[Any] = []
        for _ in range(m):
            self._bump()
            parts.append(atom)
        if not has_comma:
            pass
        elif n_val is None:
            self._bump()
            parts.append(_REStar(atom, lazy=lazy))
        else:
            for _ in range(n_val - m):
                self._bump()
                parts.append(_REOpt(atom, lazy=lazy))

        if not parts:
            self._bump()
            return _REEpsilon()
        if len(parts) == 1:
            return parts[0]
        self._bump()
        return _REConcat(tuple(parts))

    def _read_digits(self) -> str:
        start = self.pos
        while self.pos < self.n and self.s[self.pos].isdigit():
            self.pos += 1
        return self.s[start:self.pos]

    def _parse_atom(self) -> Any:
        if self.pos >= self.n:
            raise RegexSyntaxError("Unexpected end of regex")
        ch = self.s[self.pos]
        if ch == "(":
            self.pos += 1
            if self.pos + 1 < self.n and self.s[self.pos:self.pos + 2] == "?:":
                self.pos += 2
            elif self.pos < self.n and self.s[self.pos] == "?":
                raise RegexSyntaxError(
                    f"Unsupported regex group extension '(?{self.s[self.pos + 1:self.pos + 2]}' "
                    f"(regular languages only; lookarounds/backreferences are non-regular)"
                )
            inner = self._parse_alt()
            if self.pos >= self.n or self.s[self.pos] != ")":
                raise RegexSyntaxError("Unclosed '(' group")
            self.pos += 1
            return inner
        if ch == "[":
            return self._parse_char_class()
        if ch == ".":
            self.pos += 1
            self._bump()
            return _RECharSet(self.domain.dot_mask)
        if ch == "^":
            self.pos += 1
            self._bump()
            return _REAnchor("start")
        if ch == "$":
            self.pos += 1
            self._bump()
            return _REAnchor("end")
        if ch == "\\":
            self.pos += 1
            mask = self._parse_escape(in_class=False)
            self._bump()
            return _RECharSet(mask)
        if ch in "*+?{":
            raise RegexSyntaxError(f"Nothing to repeat before {ch!r} at position {self.pos}")
        if ch in "|)":
            raise RegexSyntaxError(f"Unexpected {ch!r} at position {self.pos}")
        self.pos += 1
        self._bump()
        return _RECharSet(self.domain.char_mask(ch))

    def _parse_escape(self, *, in_class: bool) -> int:
        if self.pos >= self.n:
            raise RegexSyntaxError("Trailing backslash '\\' at end of regex")
        ch = self.s[self.pos]
        self.pos += 1
        if ch == "d":
            return self.domain.digit_mask
        if ch == "D":
            return self.domain.full_mask & ~self.domain.digit_mask
        if ch == "w":
            return self.domain.word_mask
        if ch == "W":
            return self.domain.full_mask & ~self.domain.word_mask
        if ch == "s":
            return self.domain.space_mask
        if ch == "S":
            return self.domain.full_mask & ~self.domain.space_mask
        special_map = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}
        if ch in special_map:
            return self.domain.char_mask(special_map[ch])
        if not in_class and ch in "123456789":
            raise RegexSyntaxError(
                f"Backreference '\\{ch}' is non-regular and unsupported by DFA verifier"
            )
        return self.domain.char_mask(ch)

    def _parse_class_atom(self) -> tuple[int, int | None]:
        """Returns (bitmask, single_codepoint_or_None_if_shorthand_class)."""
        ch = self.s[self.pos]
        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                raise RegexSyntaxError("Trailing backslash inside character class")
            nxt = self.s[self.pos]
            if nxt in "dDwWsS":
                return (self._parse_escape(in_class=True), None)
            mask = self._parse_escape(in_class=True)
            special_map = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}
            lit = special_map.get(nxt, nxt)
            return (mask, ord(lit))
        self.pos += 1
        return (self.domain.char_mask(ch), ord(ch))

    def _parse_char_class(self) -> _RECharSet:
        start_pos = self.pos
        self.pos += 1  # consume '['
        negated = False
        if self.pos < self.n and self.s[self.pos] == "^":
            negated = True
            self.pos += 1

        mask = 0
        first = True
        while self.pos < self.n:
            if self.s[self.pos] == "]" and not first:
                self.pos += 1
                if negated:
                    mask = self.domain.full_mask & ~mask
                self._bump()
                return _RECharSet(mask)
            first = False
            m1, cp1 = self._parse_class_atom()
            # Check for range `a-z`
            if (
                cp1 is not None
                and self.pos + 1 < self.n
                and self.s[self.pos] == "-"
                and self.s[self.pos + 1] != "]"
            ):
                self.pos += 1  # consume '-'
                m2, cp2 = self._parse_class_atom()
                if cp2 is None:
                    raise RegexSyntaxError(f"Invalid range endpoint inside [...] at position {self.pos}")
                mask |= self.domain._range_mask(cp1, cp2)
            else:
                mask |= m1
        raise RegexSyntaxError(f"Unclosed character class '[' starting at position {start_pos}")


# --- Thompson NFA Construction (with Exact Anchor Handling) ---
@dataclass
class _ThompsonNFA:
    start: int
    accept: int
    eps: list[list[int]]
    sym: list[list[tuple[int, int]]]  # state -> [(bitmask, target)]
    anchors: list[list[tuple[str, int]]]  # state -> [("start"|"end", target)]
    has_anchors: bool = False

    @property
    def num_states(self) -> int:
        return len(self.eps)


class _ThompsonBuilder:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.sym: list[list[tuple[int, int]]] = []
        self.anchors: list[list[tuple[str, int]]] = []
        self.has_anchors = False

    def _new_state(self) -> int:
        if len(self.eps) >= _MAX_NFA_STATES:
            raise RegexLimitError(f"NFA state count exceeds cap {_MAX_NFA_STATES}")
        sid = len(self.eps)
        self.eps.append([])
        self.sym.append([])
        self.anchors.append([])
        return sid

    def build(self, ast: Any) -> _ThompsonNFA:
        s, e = self._compile(ast)
        raw = _ThompsonNFA(
            start=s,
            accept=e,
            eps=self.eps,
            sym=self.sym,
            anchors=self.anchors,
            has_anchors=self.has_anchors,
        )
        if not raw.has_anchors:
            return raw
        return self._eliminate_anchors(raw)

    def _compile(self, node: Any) -> tuple[int, int]:
        if isinstance(node, _REEmptyLang):
            s = self._new_state()
            e = self._new_state()
            return (s, e)
        if isinstance(node, _REEpsilon):
            s = self._new_state()
            e = self._new_state()
            self.eps[s].append(e)
            return (s, e)
        if isinstance(node, _RECharSet):
            s = self._new_state()
            e = self._new_state()
            if node.mask != 0:
                self.sym[s].append((node.mask, e))
            return (s, e)
        if isinstance(node, _REAnchor):
            self.has_anchors = True
            s = self._new_state()
            e = self._new_state()
            self.anchors[s].append((node.kind, e))
            return (s, e)
        if isinstance(node, _REConcat):
            s, cur_e = self._compile(node.items[0])
            for item in node.items[1:]:
                ns, ne = self._compile(item)
                self.eps[cur_e].append(ns)
                cur_e = ne
            return (s, cur_e)
        if isinstance(node, _REAlt):
            s = self._new_state()
            e = self._new_state()
            for br in node.branches:
                bs, be = self._compile(br)
                self.eps[s].append(bs)
                self.eps[be].append(e)
            return (s, e)
        if isinstance(node, _REStar):
            s = self._new_state()
            e = self._new_state()
            bs, be = self._compile(node.inner)
            self.eps[s].append(bs)
            self.eps[s].append(e)
            self.eps[be].append(bs)
            self.eps[be].append(e)
            return (s, e)
        if isinstance(node, _REPlus):
            s = self._new_state()
            e = self._new_state()
            bs, be = self._compile(node.inner)
            self.eps[s].append(bs)
            self.eps[be].append(bs)
            self.eps[be].append(e)
            return (s, e)
        if isinstance(node, _REOpt):
            s = self._new_state()
            e = self._new_state()
            bs, be = self._compile(node.inner)
            self.eps[s].append(bs)
            self.eps[s].append(e)
            self.eps[be].append(e)
            return (s, e)
        raise RegexSyntaxError(f"Unsupported AST node: {type(node).__name__}")

    def _eliminate_anchors(self, raw: _ThompsonNFA) -> _ThompsonNFA:
        """Exact full-string anchor elimination via (state, consumed_any, saw_end) state lifting."""
        state_map: dict[tuple[int, bool, bool], int] = {}
        eps: list[list[int]] = []
        sym: list[list[tuple[int, int]]] = []
        anchors: list[list[tuple[str, int]]] = []

        def get_id(key: tuple[int, bool, bool]) -> int:
            sid = state_map.get(key)
            if sid is None:
                if len(eps) >= _MAX_NFA_STATES:
                    raise RegexLimitError(f"Anchor-expanded NFA exceeds cap {_MAX_NFA_STATES}")
                sid = len(eps)
                state_map[key] = sid
                eps.append([])
                sym.append([])
                anchors.append([])
            return sid

        start_key = (raw.start, False, False)
        start_id = get_id(start_key)
        accept_id = len(eps)
        eps.append([])
        sym.append([])
        anchors.append([])

        queue: deque[tuple[int, bool, bool]] = deque([start_key])
        visited: set[tuple[int, bool, bool]] = {start_key}

        while queue:
            q, consumed, saw_end = queue.popleft()
            uid = state_map[(q, consumed, saw_end)]
            if q == raw.accept:
                eps[uid].append(accept_id)

            for nxt in raw.eps[q]:
                nkey = (nxt, consumed, saw_end)
                nid = get_id(nkey)
                eps[uid].append(nid)
                if nkey not in visited:
                    visited.add(nkey)
                    queue.append(nkey)

            for akind, nxt in raw.anchors[q]:
                if akind == "start":
                    if not consumed:
                        nkey = (nxt, False, saw_end)
                        nid = get_id(nkey)
                        eps[uid].append(nid)
                        if nkey not in visited:
                            visited.add(nkey)
                            queue.append(nkey)
                elif akind == "end":
                    nkey = (nxt, consumed, True)
                    nid = get_id(nkey)
                    eps[uid].append(nid)
                    if nkey not in visited:
                        visited.add(nkey)
                        queue.append(nkey)

            if not saw_end:
                for mask, nxt in raw.sym[q]:
                    nkey = (nxt, True, False)
                    nid = get_id(nkey)
                    sym[uid].append((mask, nid))
                    if nkey not in visited:
                        visited.add(nkey)
                        queue.append(nkey)

        return _ThompsonNFA(
            start=start_id,
            accept=accept_id,
            eps=eps,
            sym=sym,
            anchors=anchors,
            has_anchors=False,
        )


def _compute_minterms(domain: _AlphabetDomain, nfas: list[_ThompsonNFA]) -> list[int]:
    """Compute exact disjoint alphabet minterm partition over all transitions of given NFAs."""
    masks: set[int] = set()
    for nfa in nfas:
        for edges in nfa.sym:
            for m, _ in edges:
                if m != 0 and m != domain.full_mask:
                    masks.add(m)
    partition = [domain.full_mask]
    for m in sorted(masks):
        next_part: list[int] = []
        for p in partition:
            inter = p & m
            diff = p & ~m
            if inter and diff:
                next_part.append(inter)
                next_part.append(diff)
            else:
                next_part.append(p)
        partition = next_part
    # Deterministic sort by lowest set bit
    partition.sort(key=lambda b: (b & -b))
    return partition


@dataclass
class _DFA:
    start: int
    accept: frozenset[int]
    trans: list[list[int]]  # trans[state][minterm_idx] -> next_state
    minterms: list[int]
    domain: _AlphabetDomain

    @property
    def num_states(self) -> int:
        return len(self.trans)

    def accepts(self, s: str) -> bool:
        cur = self.start
        for ch in s:
            cp = ord(ch)
            bit = self.domain.code_to_bit.get(cp)
            if bit is None:
                return False
            ch_mask = 1 << bit
            sym_idx = -1
            for idx, m in enumerate(self.minterms):
                if m & ch_mask:
                    sym_idx = idx
                    break
            if sym_idx < 0:
                return False
            cur = self.trans[cur][sym_idx]
        return cur in self.accept


def _nfa_to_complete_dfa(
    nfa: _ThompsonNFA,
    minterms: list[int],
    domain: _AlphabetDomain,
    *,
    max_dfa_states: int,
) -> _DFA:
    """Subset construction from Thompson NFA to complete DFA over minterms."""
    k = len(minterms)
    n = nfa.num_states

    # Precompute epsilon closures for all NFA states
    eps_close: list[frozenset[int]] = []
    for s in range(n):
        seen = {s}
        stack = [s]
        while stack:
            u = stack.pop()
            for v in nfa.eps[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        eps_close.append(frozenset(seen))

    # Precompute per-state, per-minterm move targets (already epsilon-closed)
    move_table: list[list[frozenset[int]]] = []
    for s in range(n):
        row: list[set[int]] = [set() for _ in range(k)]
        for mask, tgt in nfa.sym[s]:
            tgt_cl = eps_close[tgt]
            for mi, mt in enumerate(minterms):
                if mask & mt:
                    row[mi].update(tgt_cl)
        move_table.append([frozenset(r) for r in row])

    start_set = eps_close[nfa.start]
    state_to_id: dict[frozenset[int], int] = {start_set: 0}
    queue: deque[frozenset[int]] = deque([start_set])
    trans: list[list[int]] = []
    accept_ids: set[int] = set()

    while queue:
        cur_set = queue.popleft()
        cur_id = state_to_id[cur_set]
        if nfa.accept in cur_set:
            accept_ids.add(cur_id)
        row_ids: list[int] = []
        for mi in range(k):
            nxt_acc: set[int] = set()
            for q in cur_set:
                mt = move_table[q][mi]
                if mt:
                    nxt_acc.update(mt)
            nxt_set = frozenset(nxt_acc)
            nxt_id = state_to_id.get(nxt_set)
            if nxt_id is None:
                if len(state_to_id) >= max_dfa_states:
                    raise RegexLimitError(
                        f"DFA state limit exceeded (max_dfa_states={max_dfa_states})"
                    )
                nxt_id = len(state_to_id)
                state_to_id[nxt_set] = nxt_id
                queue.append(nxt_set)
            row_ids.append(nxt_id)
        trans.append(row_ids)

    return _DFA(
        start=0,
        accept=frozenset(accept_ids),
        trans=trans,
        minterms=minterms,
        domain=domain,
    )


def _minimize_dfa_hopcroft(dfa: _DFA) -> _DFA:
    """Exact Hopcroft DFA minimization with canonical BFS state relabeling."""
    n = dfa.num_states
    k = len(dfa.minterms)
    if n <= 1:
        return dfa

    accept_set = set(dfa.accept)
    non_accept_set = set(range(n)) - accept_set
    partitions: list[set[int]] = []
    if accept_set:
        partitions.append(accept_set)
    if non_accept_set:
        partitions.append(non_accept_set)

    # Inverse transitions inv[target][sym] -> set of source states
    inv: list[list[list[int]]] = [[[] for _ in range(k)] for _ in range(n)]
    for u in range(n):
        for mi in range(k):
            inv[dfa.trans[u][mi]][mi].append(u)

    worklist: deque[set[int]] = deque()
    if accept_set and non_accept_set:
        worklist.append(accept_set if len(accept_set) <= len(non_accept_set) else non_accept_set)
    elif partitions:
        worklist.append(partitions[0])

    while worklist:
        splitter = worklist.popleft()
        for mi in range(k):
            pred: set[int] = set()
            for t in splitter:
                pred.update(inv[t][mi])
            if not pred:
                continue
            new_partitions: list[set[int]] = []
            for block in partitions:
                inter = block & pred
                diff = block - pred
                if inter and diff:
                    new_partitions.append(inter)
                    new_partitions.append(diff)
                    if block in worklist:
                        worklist.remove(block)
                        worklist.append(inter)
                        worklist.append(diff)
                    else:
                        worklist.append(inter if len(inter) <= len(diff) else diff)
                else:
                    new_partitions.append(block)
            partitions = new_partitions

    # Map each old state to its block ID
    state_block: list[int] = [0] * n
    for b_idx, block in enumerate(partitions):
        for q in block:
            state_block[q] = b_idx

    # Canonical BFS relabeling from minimized start state
    start_block = state_block[dfa.start]
    block_rep = [next(iter(b)) for b in partitions]
    canon_map: dict[int, int] = {start_block: 0}
    bfs_q: deque[int] = deque([start_block])
    min_trans: list[list[int]] = []
    min_accept: set[int] = set()

    while bfs_q:
        b = bfs_q.popleft()
        cid = canon_map[b]
        rep_q = block_rep[b]
        if rep_q in dfa.accept:
            min_accept.add(cid)
        row: list[int] = []
        for mi in range(k):
            nb = state_block[dfa.trans[rep_q][mi]]
            ncid = canon_map.get(nb)
            if ncid is None:
                ncid = len(canon_map)
                canon_map[nb] = ncid
                bfs_q.append(nb)
            row.append(ncid)
        min_trans.append(row)

    return _DFA(
        start=0,
        accept=frozenset(min_accept),
        trans=min_trans,
        minterms=dfa.minterms,
        domain=dfa.domain,
    )


def _dfa_product_shortest_witness(
    dfa_a: _DFA,
    dfa_b: _DFA,
    predicate: Any,
    rep_chars: list[str],
) -> str | None:
    """BFS on product DFA (Q_A x Q_B) returning shortest string satisfying predicate(qa, qb)."""
    start = (dfa_a.start, dfa_b.start)
    if predicate(start[0], start[1]):
        return ""
    parent: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    visited: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])
    k = len(rep_chars)

    while queue:
        qa, qb = queue.popleft()
        if len(visited) > _MAX_PRODUCT_VISITED:
            raise RegexLimitError(f"Product DFA search exceeded cap {_MAX_PRODUCT_VISITED} states")
        for mi in range(k):
            nxt = (dfa_a.trans[qa][mi], dfa_b.trans[qb][mi])
            if nxt in visited:
                continue
            visited.add(nxt)
            parent[nxt] = ((qa, qb), mi)
            if predicate(nxt[0], nxt[1]):
                chars: list[str] = []
                cur = nxt
                while cur != start:
                    prev, sym_i = parent[cur]
                    chars.append(rep_chars[sym_i])
                    cur = prev
                chars.reverse()
                return "".join(chars)
            queue.append(nxt)
    return None


def _dfa_shortest_rejecting_suffix(dfa: _DFA, prefix_plus_pump: str, rep_chars: list[str]) -> str | None:
    """Find shortest suffix string such that `prefix_plus_pump + suffix` is REJECTED by DFA."""
    cur = dfa.start
    for ch in prefix_plus_pump:
        cp = ord(ch)
        bit = dfa.domain.code_to_bit.get(cp)
        if bit is None:
            return ""
        ch_mask = 1 << bit
        for mi, m in enumerate(dfa.minterms):
            if m & ch_mask:
                cur = dfa.trans[cur][mi]
                break
    # Prefer a non-empty 1-char mismatching suffix (like '!') so fullmatch fails at the tail
    k = len(rep_chars)
    # First check 1-character suffixes that lead directly to a non-accepting state
    for mi in range(k):
        nxt = dfa.trans[cur][mi]
        if nxt not in dfa.accept:
            return rep_chars[mi]
    # Otherwise BFS for shortest rejecting suffix
    visited = {cur}
    parent: dict[int, tuple[int, int]] = {}
    q: deque[int] = deque([cur])
    while q:
        u = q.popleft()
        for mi in range(k):
            v = dfa.trans[u][mi]
            if v in visited:
                continue
            visited.add(v)
            parent[v] = (u, mi)
            if v not in dfa.accept:
                chars: list[str] = []
                node = v
                while node != cur:
                    prev, sym_i = parent[node]
                    chars.append(rep_chars[sym_i])
                    node = prev
                chars.reverse()
                return "".join(chars)
            q.append(v)
    if cur not in dfa.accept:
        return ""
    return None


# --- Exact ReDoS EDA/IDA Ambiguity Analyzer ---
def _count_simple_eps_paths_capped_2(eps_adj: list[list[int]], src: int, dst: int) -> int:
    """Return 0, 1, or 2 (meaning >= 2) distinct simple epsilon-paths from src to dst.

    Theorem: A directed graph has >= 2 distinct simple paths from u to v iff for some edge
    e on a shortest path P from u to v, v remains reachable from u in G \\ {e}.
    Runs in strictly polynomial time O(|P| * (|V| + |E|)).
    """
    if src == dst:
        return 1
    parent: dict[int, int] = {}
    visited = {src}
    q: deque[int] = deque([src])
    found = False
    while q:
        u = q.popleft()
        for v in eps_adj[u]:
            if v not in visited:
                visited.add(v)
                parent[v] = u
                if v == dst:
                    found = True
                    break
                q.append(v)
        if found:
            break
    if not found:
        return 0

    # Reconstruct shortest path P edges
    path_edges: list[tuple[int, int]] = []
    cur = dst
    while cur != src:
        prev = parent[cur]
        path_edges.append((prev, cur))
        cur = prev

    # Test edge deletion along P
    for forbid_u, forbid_v in path_edges:
        seen = {src}
        bq: deque[int] = deque([src])
        while bq:
            u = bq.popleft()
            for v in eps_adj[u]:
                if u == forbid_u and v == forbid_v:
                    continue
                if v == dst:
                    return 2
                if v not in seen:
                    seen.add(v)
                    bq.append(v)
    return 1


def _tarjan_scc_graph(num_nodes: int, adj: list[list[int]]) -> list[list[int]]:
    """Iterative Tarjan's SCC algorithm (no Python recursion limit risk)."""
    index_counter = 0
    indices = [-1] * num_nodes
    lowlink = [0] * num_nodes
    on_stack = [False] * num_nodes
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(num_nodes):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = adj[v]
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def _analyze_redos_nfa(
    nfa: _ThompsonNFA,
    minterms: list[int],
    dfa: _DFA,
    rep_chars: list[str],
    *,
    attack_repeat: int = 25,
) -> dict[str, Any]:
    """Exact EDA (Exponential) & IDA (Polynomial) NFA ambiguity / ReDoS auditor.

    Contracts epsilon paths into a lossless symbol-consuming core NFA G = (V_core, E)
    with exact simple-epsilon-path multiplicities (capped at 2), then checks:
      1. EDA-1: Any multi-edge (mult >= 2) lying on a cycle in G.
      2. EDA-2: Any cycle in G x G passing through (q, q) and an off-diagonal (r1, r2), r1 != r2.
      3. IDA:   Any distinct looping states p != q with (p, p, q) ->+ (p, q, q) in G x G x G
                (Weber & Seidl / Weideman exact 3-path polynomial ambiguity criterion).
    """
    k = len(minterms)

    # Identify all symbol-consuming transitions (src --mask--> dst) in Thompson NFA
    sym_edges: list[tuple[int, int, int]] = []
    core_nfa_states_set: set[int] = {nfa.start}
    for u in range(nfa.num_states):
        for mask, v in nfa.sym[u]:
            sym_edges.append((u, mask, v))
            core_nfa_states_set.add(v)

    core_nfa_list = sorted(core_nfa_states_set)
    nfa_to_core = {s: idx for idx, s in enumerate(core_nfa_list)}
    c_start = nfa_to_core[nfa.start]
    c_num = len(core_nfa_list)

    # Build core NFA transitions: core_trans[u][mi] -> dict[v, multiplicity_capped_2]
    core_trans: list[list[dict[int, int]]] = [[{} for _ in range(k)] for _ in range(c_num)]
    for u_idx, u_nfa in enumerate(core_nfa_list):
        for s_src, s_mask, s_dst in sym_edges:
            mult = _count_simple_eps_paths_capped_2(nfa.eps, u_nfa, s_src)
            if mult == 0:
                continue
            v_idx = nfa_to_core[s_dst]
            for mi, mt in enumerate(minterms):
                if s_mask & mt:
                    prev_m = core_trans[u_idx][mi].get(v_idx, 0)
                    core_trans[u_idx][mi][v_idx] = min(2, prev_m + mult)

    # Reachable core states from c_start + shortest prefix strings
    prefix_to: dict[int, str] = {c_start: ""}
    bfs_q: deque[int] = deque([c_start])
    while bfs_q:
        u = bfs_q.popleft()
        for mi in range(k):
            for v in core_trans[u][mi]:
                if v not in prefix_to:
                    prefix_to[v] = prefix_to[u] + rep_chars[mi]
                    bfs_q.append(v)

    # Build directed adjacency over reachable core states for SCC & shortest-path queries
    reach_adj: list[list[int]] = [[] for _ in range(c_num)]
    for u in prefix_to:
        nbrs: set[int] = set()
        for mi in range(k):
            nbrs.update(core_trans[u][mi].keys())
        reach_adj[u] = sorted(nbrs)

    sccs = _tarjan_scc_graph(c_num, reach_adj)
    node_scc = [0] * c_num
    scc_has_cycle: list[bool] = [False] * len(sccs)
    for s_idx, comp in enumerate(sccs):
        for node in comp:
            node_scc[node] = s_idx
        if len(comp) > 1:
            scc_has_cycle[s_idx] = True
        elif len(comp) == 1:
            u = comp[0]
            if u in reach_adj[u]:
                scc_has_cycle[s_idx] = True

    loop_states = sorted(u for u in prefix_to if scc_has_cycle[node_scc[u]])

    def shortest_core_path(src: int, dst: int) -> str | None:
        if src == dst:
            return ""
        par: dict[int, tuple[int, int]] = {}
        seen = {src}
        dq: deque[int] = deque([src])
        while dq:
            u = dq.popleft()
            for mi in range(k):
                for v in core_trans[u][mi]:
                    if v not in seen:
                        seen.add(v)
                        par[v] = (u, mi)
                        if v == dst:
                            out: list[str] = []
                            cur = dst
                            while cur != src:
                                p, si = par[cur]
                                out.append(rep_chars[si])
                                cur = p
                            out.reverse()
                            return "".join(out)
                        dq.append(v)
        return None

    def make_witness(prefix: str, pump: str) -> dict[str, Any]:
        suffix = _dfa_shortest_rejecting_suffix(dfa, prefix + pump, rep_chars)
        rejecting_exists = suffix is not None
        eff_suffix = suffix if suffix is not None else ""
        sample = prefix + (pump * attack_repeat) + eff_suffix
        rejecting_verified = not dfa.accepts(sample)
        return {
            "prefix": prefix,
            "pump": pump,
            "suffix": eff_suffix,
            "attack_pattern": f"{prefix}({pump})*{attack_repeat}{eff_suffix}",
            "sample_attack_string": sample,
            "rejecting_suffix_exists": rejecting_exists,
            "rejecting_verified": rejecting_verified,
        }

    # --- CHECK 1: EDA-1 (Multi-edge with multiplicity >= 2 on a cycle in G) ---
    for u in loop_states:
        for mi in range(k):
            for v, mult in core_trans[u][mi].items():
                if mult >= 2 and node_scc[u] == node_scc[v]:
                    back = shortest_core_path(v, u)
                    if back is not None:
                        prefix = prefix_to[u]
                        pump = rep_chars[mi] + back
                        witness = make_witness(prefix, pump)
                        return {
                            "classification": "EXPONENTIAL_REDOS",
                            "is_vulnerable": True,
                            "complexity": "O(2^n)",
                            "mechanism": "EDA_MULTI_EDGE_CYCLE",
                            "core_nfa_states": c_num,
                            "looping_core_states": len(loop_states),
                            "witness": witness,
                        }

    # --- CHECK 2: EDA-2 (Cycle in G x G through (q, q) visiting off-diagonal (r1, r2)) ---
    # For each looping state q, BFS in G x G starting from off-diagonal 1-step (or multi-step)
    # successors of (q, q) to see if (q, q) is reachable again!
    # Even better: track state (a, b, diverged: bool) in G x G from (q, q, False)!
    # A path (q, q, False) ->+ (q, q, True) proves >= 2 distinct paths q -> q on the same w!
    for q in loop_states:
        start_st = (q, q, False)
        visited_p: set[tuple[int, int, bool]] = {start_st}
        par_p: dict[tuple[int, int, bool], tuple[tuple[int, int, bool], int]] = {}
        dq_p: deque[tuple[int, int, bool]] = deque([start_st])
        target_st = (q, q, True)
        found_eda2 = False

        while dq_p and len(visited_p) < _MAX_PRODUCT_VISITED:
            a, b, div = dq_p.popleft()
            for mi in range(k):
                t_a = core_trans[a][mi]
                t_b = core_trans[b][mi]
                if not t_a or not t_b:
                    continue
                for na in t_a:
                    for nb in t_b:
                        ndiv = div or (na != nb)
                        nxt = (na, nb, ndiv)
                        if nxt == target_st:
                            par_p[nxt] = ((a, b, div), mi)
                            found_eda2 = True
                            break
                        if nxt not in visited_p:
                            visited_p.add(nxt)
                            par_p[nxt] = ((a, b, div), mi)
                            dq_p.append(nxt)
                    if found_eda2:
                        break
                if found_eda2:
                    break
            if found_eda2:
                break

        if found_eda2:
            chars: list[str] = []
            cur_st = target_st
            while cur_st != start_st:
                prev_st, si = par_p[cur_st]
                chars.append(rep_chars[si])
                cur_st = prev_st
            chars.reverse()
            pump = "".join(chars)
            prefix = prefix_to[q]
            witness = make_witness(prefix, pump)
            return {
                "classification": "EXPONENTIAL_REDOS",
                "is_vulnerable": True,
                "complexity": "O(2^n)",
                "mechanism": "EDA_PRODUCT_CYCLE",
                "core_nfa_states": c_num,
                "looping_core_states": len(loop_states),
                "witness": witness,
            }

    # --- CHECK 3: IDA (Exact Weber-Seidl 3-path criterion: p != q, (p,p,q) ->+ (p,q,q)) ---
    # Candidate pairs (p, q) with p != q in loop_states where q is reachable from p in G.
    if len(loop_states) >= 2:
        # Compute reachability among loop_states
        can_reach: dict[int, set[int]] = {}
        for p in loop_states:
            seen_r = {p}
            rq: deque[int] = deque([p])
            while rq:
                u = rq.popleft()
                for v in reach_adj[u]:
                    if v not in seen_r:
                        seen_r.add(v)
                        rq.append(v)
            can_reach[p] = seen_r

        total_triple_visited = 0
        for p in loop_states:
            for q in loop_states:
                if p == q or q not in can_reach[p]:
                    continue
                if total_triple_visited >= _MAX_TRIPLE_VISITED:
                    break
                start_t = (p, p, q)
                target_t = (p, q, q)
                visited_t: set[tuple[int, int, int]] = {start_t}
                par_t: dict[tuple[int, int, int], tuple[tuple[int, int, int], int]] = {}
                dq_t: deque[tuple[int, int, int]] = deque([start_t])
                found_ida = False

                while dq_t and total_triple_visited < _MAX_TRIPLE_VISITED:
                    a, b, c = dq_t.popleft()
                    for mi in range(k):
                        ta = core_trans[a][mi]
                        tb = core_trans[b][mi]
                        tc = core_trans[c][mi]
                        if not ta or not tb or not tc:
                            continue
                        for na in ta:
                            for nb in tb:
                                for nc in tc:
                                    nxt = (na, nb, nc)
                                    if nxt == target_t:
                                        par_t[nxt] = ((a, b, c), mi)
                                        found_ida = True
                                        break
                                    if nxt not in visited_t:
                                        visited_t.add(nxt)
                                        total_triple_visited += 1
                                        par_t[nxt] = ((a, b, c), mi)
                                        dq_t.append(nxt)
                                if found_ida:
                                    break
                            if found_ida:
                                break
                        if found_ida:
                            break
                    if found_ida:
                        break

                if found_ida:
                    chars_t: list[str] = []
                    cur_t = target_t
                    while True:
                        prev_t, si = par_t[cur_t]
                        chars_t.append(rep_chars[si])
                        cur_t = prev_t
                        if cur_t == start_t:
                            break
                    chars_t.reverse()
                    pump = "".join(chars_t)
                    prefix = prefix_to[p]
                    witness = make_witness(prefix, pump)
                    return {
                        "classification": "POLYNOMIAL_RISK",
                        "is_vulnerable": True,
                        "complexity": "O(n^2)",
                        "mechanism": "IDA_AMBIGUOUS_PUMP",
                        "core_nfa_states": c_num,
                        "looping_core_states": len(loop_states),
                        "witness": witness,
                    }

    return {
        "classification": "SAFE",
        "is_vulnerable": False,
        "complexity": "O(n)",
        "mechanism": "NONE",
        "core_nfa_states": c_num,
        "looping_core_states": len(loop_states),
        "witness": None,
    }


def _compile_regex_to_nfa(pattern: str, domain: _AlphabetDomain) -> _ThompsonNFA:
    parser = _RegexParser(pattern, domain)
    ast = parser.parse()
    builder = _ThompsonBuilder()
    return builder.build(ast)


def solve_regex_redos_and_dfa_verifier(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: Exact Regex DFA Equivalence/Containment & ReDoS Ambiguity Auditor."""
    op = str(params.get("op", "")).strip().lower()
    max_dfa_states = int(params.get("max_dfa_states", _DEFAULT_MAX_DFA_STATES))
    if max_dfa_states < 1 or max_dfa_states > _HARD_MAX_DFA_STATES:
        return {
            "ok": False,
            "error": f"max_dfa_states must be between 1 and {_HARD_MAX_DFA_STATES}, got {max_dfa_states}",
        }
    attack_repeat = int(params.get("attack_repeat", 25))
    if attack_repeat < 1 or attack_repeat > 200:
        return {"ok": False, "error": f"attack_repeat must be between 1 and 200, got {attack_repeat}"}

    regex_a = params.get("regex_a", params.get("pattern_a"))
    regex_b = params.get("regex_b", params.get("pattern_b"))
    single_regex = params.get("regex", params.get("pattern"))

    if regex_a is None and regex_b is None and single_regex is not None:
        regex_a = single_regex

    if regex_a is None:
        return {
            "ok": False,
            "error": "Provide 'regex' (single pattern ReDoS/DFA audit) or 'regex_a' & 'regex_b' (equivalence)",
        }

    is_pair = regex_b is not None
    if op in ("equivalence", "equiv", "containment", "subset") and not is_pair:
        return {"ok": False, "error": "Equivalence/containment check requires both 'regex_a' and 'regex_b'"}

    test_strings = params.get("test_strings")
    if test_strings is not None:
        if not isinstance(test_strings, list) or len(test_strings) > _MAX_TEST_STRINGS:
            return {"ok": False, "error": f"test_strings must be a list of at most {_MAX_TEST_STRINGS} strings"}
        for ts in test_strings:
            if not isinstance(ts, str) or len(ts) > _MAX_TEST_STRING_LEN:
                return {"ok": False, "error": f"Each test string must be str with len <= {_MAX_TEST_STRING_LEN}"}

    try:
        all_pats = [str(regex_a)] + ([str(regex_b)] if is_pair else [])
        if test_strings:
            all_pats.extend(test_strings)
        domain = _AlphabetDomain(all_pats)

        nfa_a = _compile_regex_to_nfa(str(regex_a), domain)
        nfas = [nfa_a]
        nfa_b: _ThompsonNFA | None = None
        if is_pair:
            nfa_b = _compile_regex_to_nfa(str(regex_b), domain)
            nfas.append(nfa_b)

        minterms = _compute_minterms(domain, nfas)
        rep_chars = [domain.representative_char(m) for m in minterms]

        raw_dfa_a = _nfa_to_complete_dfa(nfa_a, minterms, domain, max_dfa_states=max_dfa_states)
        min_dfa_a = _minimize_dfa_hopcroft(raw_dfa_a)

        if not is_pair:
            redos_res = _analyze_redos_nfa(
                nfa_a, minterms, min_dfa_a, rep_chars, attack_repeat=attack_repeat
            )
            out: dict[str, Any] = {
                "ok": True,
                "mode": "regex_redos_and_dfa_verifier",
                "op": op or "redos",
                "regex": str(regex_a),
                "nfa_states": nfa_a.num_states,
                "dfa_states_before_minimization": raw_dfa_a.num_states,
                "min_dfa_states": min_dfa_a.num_states,
                "alphabet_minterms": len(minterms),
                "accepts_empty_string": min_dfa_a.start in min_dfa_a.accept,
                "language_is_empty": len(min_dfa_a.accept) == 0,
                **redos_res,
            }
            if test_strings is not None:
                out["membership"] = {ts: min_dfa_a.accepts(ts) for ts in test_strings}
            return out

        assert nfa_b is not None
        raw_dfa_b = _nfa_to_complete_dfa(nfa_b, minterms, domain, max_dfa_states=max_dfa_states)
        min_dfa_b = _minimize_dfa_hopcroft(raw_dfa_b)

        only_in_a = _dfa_product_shortest_witness(
            min_dfa_a,
            min_dfa_b,
            lambda qa, qb: (qa in min_dfa_a.accept) and (qb not in min_dfa_b.accept),
            rep_chars,
        )
        only_in_b = _dfa_product_shortest_witness(
            min_dfa_a,
            min_dfa_b,
            lambda qa, qb: (qb in min_dfa_b.accept) and (qa not in min_dfa_a.accept),
            rep_chars,
        )
        in_both = _dfa_product_shortest_witness(
            min_dfa_a,
            min_dfa_b,
            lambda qa, qb: (qa in min_dfa_a.accept) and (qb in min_dfa_b.accept),
            rep_chars,
        )

        a_subset_b = only_in_a is None
        b_subset_a = only_in_b is None
        are_equiv = a_subset_b and b_subset_a

        counterexample: str | None = None
        ce_in_a: bool | None = None
        ce_in_b: bool | None = None
        if not are_equiv:
            candidates: list[tuple[int, int, str, bool, bool]] = []
            if only_in_a is not None:
                candidates.append((len(only_in_a), 0, only_in_a, True, False))
            if only_in_b is not None:
                candidates.append((len(only_in_b), 1, only_in_b, False, True))
            candidates.sort()
            _, _, counterexample, ce_in_a, ce_in_b = candidates[0]
            # Independent self-check on both DFAs
            assert min_dfa_a.accepts(counterexample) is ce_in_a
            assert min_dfa_b.accepts(counterexample) is ce_in_b

        redos_a = _analyze_redos_nfa(
            nfa_a, minterms, min_dfa_a, rep_chars, attack_repeat=attack_repeat
        )
        redos_b = _analyze_redos_nfa(
            nfa_b, minterms, min_dfa_b, rep_chars, attack_repeat=attack_repeat
        )

        out_pair: dict[str, Any] = {
            "ok": True,
            "mode": "regex_redos_and_dfa_verifier",
            "op": op or "equivalence",
            "regex_a": str(regex_a),
            "regex_b": str(regex_b),
            "are_equivalent": are_equiv,
            "is_subset": a_subset_b,
            "a_subset_of_b": a_subset_b,
            "b_subset_of_a": b_subset_a,
            "counterexample_string": counterexample,
            "counterexample_in_a": ce_in_a,
            "counterexample_in_b": ce_in_b,
            "only_in_a_example": only_in_a,
            "only_in_b_example": only_in_b,
            "intersection_non_empty": in_both is not None,
            "intersection_example": in_both,
            "alphabet_minterms": len(minterms),
            "dfa_a": {
                "nfa_states": nfa_a.num_states,
                "dfa_states_before_minimization": raw_dfa_a.num_states,
                "min_dfa_states": min_dfa_a.num_states,
            },
            "dfa_b": {
                "nfa_states": nfa_b.num_states,
                "dfa_states_before_minimization": raw_dfa_b.num_states,
                "min_dfa_states": min_dfa_b.num_states,
            },
            "redos_a": redos_a,
            "redos_b": redos_b,
        }
        if test_strings is not None:
            out_pair["membership"] = {
                ts: {"a": min_dfa_a.accepts(ts), "b": min_dfa_b.accepts(ts)}
                for ts in test_strings
            }
        return out_pair
    except RegexLimitError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "limit_exceeded": True,
            "max_dfa_states": max_dfa_states,
        }
    except RegexSyntaxError as exc:
        return {"ok": False, "error": f"RegexSyntaxError: {exc}"}


# ===========================================================================
# MODE 3: Context-Free Grammar LL(1) Analyzer & Complete Earley Chart Parser
# ===========================================================================
@dataclass(frozen=True)
class _Production:
    idx: int
    lhs: str
    rhs: tuple[str, ...]

    def format_rule(self) -> str:
        rhs_str = " ".join(self.rhs) if self.rhs else _EPSILON_SYMBOL
        return f"{self.lhs} -> {rhs_str}"


@dataclass
class _CFG:
    start_symbol: str
    non_terminals: list[str]
    terminals: list[str]
    productions: list[_Production]
    prods_by_lhs: dict[str, list[_Production]]
    eof_symbol: str
    duplicate_productions_removed: int = 0


def _normalize_rhs_alternative(alt: Any) -> tuple[str, ...]:
    if alt is None:
        return ()
    if isinstance(alt, str):
        stripped = alt.strip()
        if stripped in _EPSILON_ALIASES:
            return ()
        parts = stripped.split()
        if len(parts) == 1 and parts[0] in _EPSILON_ALIASES:
            return ()
        return tuple(parts)
    if isinstance(alt, (list, tuple)):
        if len(alt) == 0:
            return ()
        if len(alt) == 1 and str(alt[0]).strip() in _EPSILON_ALIASES:
            return ()
        out: list[str] = []
        for tok in alt:
            s = str(tok).strip()
            if s in _EPSILON_ALIASES:
                continue
            out.append(s)
        return tuple(out)
    raise ValueError(f"Invalid production RHS alternative: {alt!r}")


def _parse_cfg_spec(params: dict[str, Any]) -> _CFG:
    """Parse CFG from structured `productions` dict or BNF text `grammar`."""
    raw_rules: list[tuple[str, tuple[str, ...]]] = []
    nt_order: list[str] = []

    if "productions" in params and params["productions"] is not None:
        prods_in = params["productions"]
        if isinstance(prods_in, dict):
            for lhs_raw, alts in prods_in.items():
                lhs = str(lhs_raw).strip()
                if not lhs:
                    raise ValueError("Non-terminal LHS cannot be empty")
                if lhs not in nt_order:
                    nt_order.append(lhs)
                if not isinstance(alts, (list, tuple)) or len(alts) == 0:
                    raise ValueError(f"Productions for '{lhs}' must be a non-empty list of alternatives")
                for alt in alts:
                    raw_rules.append((lhs, _normalize_rhs_alternative(alt)))
        elif isinstance(prods_in, list):
            for entry in prods_in:
                if isinstance(entry, dict):
                    lhs = str(entry.get("lhs", "")).strip()
                    if not lhs:
                        raise ValueError("Production dict missing 'lhs'")
                    if lhs not in nt_order:
                        nt_order.append(lhs)
                    raw_rules.append((lhs, _normalize_rhs_alternative(entry.get("rhs", []))))
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    lhs = str(entry[0]).strip()
                    if lhs not in nt_order:
                        nt_order.append(lhs)
                    raw_rules.append((lhs, _normalize_rhs_alternative(entry[1])))
                else:
                    raise ValueError(f"Invalid production entry: {entry!r}")
        else:
            raise ValueError("'productions' must be a dict or list of productions")
    elif "grammar" in params and params["grammar"] is not None:
        text = str(params["grammar"])
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                continue
            if "->" in stripped:
                lhs_part, rhs_part = stripped.split("->", 1)
            elif "::=" in stripped:
                lhs_part, rhs_part = stripped.split("::=", 1)
            else:
                raise ValueError(f"Grammar line {line_no} missing '->' or '::=': {line!r}")
            lhs = lhs_part.strip()
            if not lhs:
                raise ValueError(f"Grammar line {line_no} has empty LHS")
            if lhs not in nt_order:
                nt_order.append(lhs)
            for alt_str in rhs_part.split("|"):
                raw_rules.append((lhs, _normalize_rhs_alternative(alt_str)))
    else:
        raise ValueError("Provide either 'productions' (dict/list) or 'grammar' (BNF text)")

    if not raw_rules:
        raise ValueError("Grammar contains no productions")

    # Deduplicate identical (lhs, rhs) productions while preserving deterministic order
    seen_pairs: set[tuple[str, tuple[str, ...]]] = set()
    productions: list[_Production] = []
    prods_by_lhs: dict[str, list[_Production]] = {nt: [] for nt in nt_order}
    dup_removed = 0

    for lhs, rhs in raw_rules:
        pair = (lhs, rhs)
        if pair in seen_pairs:
            dup_removed += 1
            continue
        seen_pairs.add(pair)
        if len(productions) >= _MAX_GRAMMAR_PRODUCTIONS:
            raise ValueError(f"Grammar production count exceeds cap {_MAX_GRAMMAR_PRODUCTIONS}")
        prod = _Production(idx=len(productions), lhs=lhs, rhs=rhs)
        productions.append(prod)
        prods_by_lhs[lhs].append(prod)

    nt_set = set(nt_order)
    start_symbol = str(params.get("start_symbol", nt_order[0])).strip()
    if start_symbol not in nt_set:
        raise ValueError(f"start_symbol '{start_symbol}' is not a defined non-terminal")

    term_order: list[str] = []
    term_set: set[str] = set()
    for p in productions:
        for sym in p.rhs:
            if sym not in nt_set and sym not in term_set:
                term_set.add(sym)
                term_order.append(sym)

    if len(nt_order) + len(term_order) > _MAX_GRAMMAR_SYMBOLS:
        raise ValueError(
            f"Total grammar symbol count {len(nt_order) + len(term_order)} exceeds cap {_MAX_GRAMMAR_SYMBOLS}"
        )

    eof_symbol = "$"
    if eof_symbol in term_set or eof_symbol in nt_set:
        eof_symbol = "<EOF>"
        while eof_symbol in term_set or eof_symbol in nt_set:
            eof_symbol = f"<{eof_symbol}>"

    return _CFG(
        start_symbol=start_symbol,
        non_terminals=nt_order,
        terminals=term_order,
        productions=productions,
        prods_by_lhs=prods_by_lhs,
        eof_symbol=eof_symbol,
        duplicate_productions_removed=dup_removed,
    )


def _analyze_cfg_ll1(cfg: _CFG) -> dict[str, Any]:
    """Compute exact NULLABLE, FIRST, FOLLOW, direct/indirect left recursion & LL(1) table."""
    nt_set = set(cfg.non_terminals)

    # 1. Exact NULLABLE fixed point
    nullable: set[str] = set()
    changed = True
    while changed:
        changed = False
        for p in cfg.productions:
            if p.lhs not in nullable and all(sym in nullable for sym in p.rhs):
                nullable.add(p.lhs)
                changed = True

    # 2. Exact FIRST sets (terminals only in `first_terms`; canonical `FIRST` includes ε if nullable)
    first_terms: dict[str, set[str]] = {nt: set() for nt in cfg.non_terminals}
    changed = True
    while changed:
        changed = False
        for p in cfg.productions:
            target = first_terms[p.lhs]
            for sym in p.rhs:
                if sym in nt_set:
                    before = len(target)
                    target.update(first_terms[sym])
                    if len(target) > before:
                        changed = True
                    if sym not in nullable:
                        break
                else:
                    if sym not in target:
                        target.add(sym)
                        changed = True
                    break

    def first_of_sequence(seq: tuple[str, ...]) -> tuple[set[str], bool]:
        out_t: set[str] = set()
        for sym in seq:
            if sym in nt_set:
                out_t.update(first_terms[sym])
                if sym not in nullable:
                    return (out_t, False)
            else:
                out_t.add(sym)
                return (out_t, False)
        return (out_t, True)

    # 3. Exact FOLLOW sets fixed point
    follow: dict[str, set[str]] = {nt: set() for nt in cfg.non_terminals}
    follow[cfg.start_symbol].add(cfg.eof_symbol)
    changed = True
    while changed:
        changed = False
        for p in cfg.productions:
            rhs = p.rhs
            rlen = len(rhs)
            for i, sym in enumerate(rhs):
                if sym not in nt_set:
                    continue
                beta_first, beta_null = first_of_sequence(rhs[i + 1:])
                target = follow[sym]
                before = len(target)
                target.update(beta_first)
                if beta_null:
                    target.update(follow[p.lhs])
                if len(target) > before:
                    changed = True

    # 4. Direct & Indirect Left-Recursion detection (accounting for nullable prefixes!)
    nt_to_idx = {nt: i for i, nt in enumerate(cfg.non_terminals)}
    left_corner_adj: list[set[int]] = [set() for _ in cfg.non_terminals]
    direct_lr: list[str] = []

    for p in cfg.productions:
        u = nt_to_idx[p.lhs]
        for sym in p.rhs:
            if sym in nt_set:
                v = nt_to_idx[sym]
                left_corner_adj[u].add(v)
                if sym not in nullable:
                    break
            else:
                break

    for u, nt in enumerate(cfg.non_terminals):
        if u in left_corner_adj[u]:
            direct_lr.append(nt)

    lc_adj_list = [sorted(s) for s in left_corner_adj]
    lc_sccs = _tarjan_scc_graph(len(cfg.non_terminals), lc_adj_list)
    indirect_lr_cycles: list[list[str]] = []
    for comp in lc_sccs:
        if len(comp) >= 2:
            # Extract a concrete minimal cycle inside this SCC
            comp_set = set(comp)
            start_node = min(comp)
            par: dict[int, int] = {}
            q: deque[int] = deque()
            for nxt in lc_adj_list[start_node]:
                if nxt in comp_set:
                    par[nxt] = start_node
                    q.append(nxt)
            cycle_nodes: list[int] | None = None
            seen_c = set(par.keys())
            while q:
                cur = q.popleft()
                if cur == start_node:
                    rev = [start_node]
                    x = par[start_node]
                    while x != start_node:
                        rev.append(x)
                        x = par[x]
                    rev.append(start_node)
                    rev.reverse()
                    cycle_nodes = rev
                    break
                for nxt in lc_adj_list[cur]:
                    if nxt in comp_set and (nxt not in seen_c or nxt == start_node):
                        if nxt == start_node:
                            par[start_node] = cur
                            rev = [start_node]
                            x = cur
                            while x != start_node:
                                rev.append(x)
                                x = par[x]
                            rev.append(start_node)
                            rev.reverse()
                            cycle_nodes = rev
                            q.clear()
                            break
                        seen_c.add(nxt)
                        par[nxt] = cur
                        q.append(nxt)
            if cycle_nodes is not None:
                indirect_lr_cycles.append([cfg.non_terminals[i] for i in cycle_nodes])

    has_left_recursion = bool(direct_lr or indirect_lr_cycles)

    # 5. Exact LL(1) Parse Table & Conflict Diagnostics
    # cell_entries[nt][la] -> dict[prod_idx, set[source_kind ("FIRST"|"FOLLOW")]]
    cell_entries: dict[str, dict[str, dict[int, set[str]]]] = {nt: {} for nt in cfg.non_terminals}
    for p in cfg.productions:
        alpha_first, alpha_null = first_of_sequence(p.rhs)
        for t in alpha_first:
            cell_entries[p.lhs].setdefault(t, {}).setdefault(p.idx, set()).add("FIRST")
        if alpha_null:
            for t in follow[p.lhs]:
                cell_entries[p.lhs].setdefault(t, {}).setdefault(p.idx, set()).add("FOLLOW")

    ll1_table: dict[str, dict[str, Any]] = {}
    ll1_conflicts: list[dict[str, Any]] = []
    for nt in cfg.non_terminals:
        row: dict[str, Any] = {}
        for la in sorted(cell_entries[nt].keys()):
            entries_map = cell_entries[nt][la]
            prod_ids = sorted(entries_map.keys())
            if len(prod_ids) == 1:
                p = cfg.productions[prod_ids[0]]
                row[la] = p.format_rule()
            else:
                all_sources = set()
                for pid in prod_ids:
                    all_sources.update(entries_map[pid])
                if all_sources == {"FIRST"}:
                    ctype = "FIRST/FIRST"
                elif "FIRST" in all_sources and "FOLLOW" in all_sources:
                    ctype = "FIRST/FOLLOW"
                else:
                    ctype = "FOLLOW/FOLLOW"
                formatted = [cfg.productions[pid].format_rule() for pid in prod_ids]
                row[la] = formatted
                ll1_conflicts.append({
                    "non_terminal": nt,
                    "lookahead": la,
                    "conflict_type": ctype,
                    "productions": formatted,
                })
        ll1_table[nt] = row

    is_ll1 = (len(ll1_conflicts) == 0) and (not has_left_recursion)

    first_canonical: dict[str, list[str]] = {}
    for nt in cfg.non_terminals:
        syms = sorted(first_terms[nt])
        if nt in nullable:
            syms.append(_EPSILON_SYMBOL)
        first_canonical[nt] = syms

    return {
        "start_symbol": cfg.start_symbol,
        "eof_symbol": cfg.eof_symbol,
        "epsilon_symbol": _EPSILON_SYMBOL,
        "non_terminals": cfg.non_terminals,
        "terminals": cfg.terminals,
        "production_count": len(cfg.productions),
        "duplicate_productions_removed": cfg.duplicate_productions_removed,
        "nullable": sorted(nullable),
        "first": first_canonical,
        "first_terminals_only": {nt: sorted(first_terms[nt]) for nt in cfg.non_terminals},
        "follow": {nt: sorted(follow[nt]) for nt in cfg.non_terminals},
        "has_left_recursion": has_left_recursion,
        "direct_left_recursion": direct_lr,
        "indirect_left_recursion": indirect_lr_cycles,
        "is_ll1": is_ll1,
        "ll1_conflict_count": len(ll1_conflicts),
        "ll1_conflicts": ll1_conflicts,
        "ll1_table": ll1_table,
        "_nullable_set": nullable,  # internal use; stripped before returning
    }


def _tokenize_cfg_input(
    params: dict[str, Any],
    cfg: _CFG,
) -> list[str] | None:
    """Resolve explicit token list or string input into exact token list."""
    if "tokens" in params and params["tokens"] is not None:
        raw_toks = params["tokens"]
        if not isinstance(raw_toks, list):
            raise ValueError("'tokens' must be a list of token strings")
        toks = [str(t) for t in raw_toks]
    elif "input_string" in params or "text" in params:
        raw_s = params.get("input_string", params.get("text"))
        if raw_s is None:
            return None
        if not isinstance(raw_s, str):
            raise ValueError("'input_string' must be a string")
        mode = str(params.get("tokenize_mode", "auto")).strip().lower()
        stripped = raw_s.strip()
        if not stripped:
            toks = []
        elif mode == "chars":
            toks = list(raw_s)
        elif mode == "whitespace":
            toks = stripped.split()
        else:  # auto
            term_set = set(cfg.terminals)
            if any(ch.isspace() for ch in stripped):
                toks = stripped.split()
            elif stripped in term_set:
                toks = [stripped]
            elif all(ch in term_set for ch in stripped):
                toks = list(stripped)
            else:
                toks = stripped.split()
    else:
        return None

    if len(toks) > _MAX_TOKENS:
        raise ValueError(f"Input token count {len(toks)} exceeds cap {_MAX_TOKENS}")
    return toks


def _earley_parse(
    cfg: _CFG,
    nullable: set[str],
    tokens: list[str],
    *,
    max_parse_count: int = _DEFAULT_MAX_PARSE_COUNT,
    include_parse_trees: bool = True,
) -> dict[str, Any]:
    """Complete Earley chart parser (Aycock-Horspool nullable handling + exact SPPF counter).

    Handles arbitrary CFGs including direct/indirect left recursion, epsilon rules,
    ambiguity, and cyclic derivations.
    """
    n = len(tokens)
    nt_set = set(cfg.non_terminals)
    prods = cfg.productions

    # Earley item: (prod_idx, dot, origin)
    charts: list[list[tuple[int, int, int]]] = [[] for _ in range(n + 1)]
    chart_sets: list[set[tuple[int, int, int]]] = [set() for _ in range(n + 1)]

    # SPPF records:
    # completed_prods[(lhs, origin, end)] -> set of prod_idx completed over [origin, end]
    completed_prods: dict[tuple[str, int, int], set[int]] = {}
    # item_splits[(prod_idx, dot, origin, end)] -> set of mid indices for non-terminal rhs[dot-1]
    item_splits: dict[tuple[int, int, int, int], set[int]] = {}

    total_items = 0

    def add_item(pos: int, item: tuple[int, int, int]) -> bool:
        nonlocal total_items
        if item in chart_sets[pos]:
            return False
        total_items += 1
        if total_items > _MAX_EARLEY_ITEMS:
            raise RuntimeError(f"Earley chart item limit exceeded ({_MAX_EARLEY_ITEMS})")
        chart_sets[pos].add(item)
        charts[pos].append(item)
        return True

    # Seed chart[0] with all start productions
    for p in cfg.prods_by_lhs[cfg.start_symbol]:
        add_item(0, (p.idx, 0, 0))

    # Track waiting items per chart index: waiting[origin][next_nt] -> list of (prod_idx, dot, item_origin)
    waiting: list[dict[str, list[tuple[int, int, int]]]] = [{} for _ in range(n + 1)]

    for i in range(n + 1):
        predicted_at_i: set[str] = set()
        # Completed non-terminals at (origin, i) already processed for completer
        completed_at_i: set[tuple[str, int]] = set()
        agenda_idx = 0

        while agenda_idx < len(charts[i]):
            prod_idx, dot, origin = charts[i][agenda_idx]
            agenda_idx += 1
            prod = prods[prod_idx]
            rhs = prod.rhs

            if dot < len(rhs):
                nxt_sym = rhs[dot]
                if nxt_sym in nt_set:
                    # Register this item as waiting on nxt_sym starting at i
                    waiting[i].setdefault(nxt_sym, []).append((prod_idx, dot, origin))

                    # Predictor: predict productions of nxt_sym at chart[i]
                    if nxt_sym not in predicted_at_i:
                        predicted_at_i.add(nxt_sym)
                        for sub_p in cfg.prods_by_lhs[nxt_sym]:
                            add_item(i, (sub_p.idx, 0, i))

                    # Aycock-Horspool nullable advancement + already-completed zero-length spans
                    if nxt_sym in nullable:
                        adv = (prod_idx, dot + 1, origin)
                        add_item(i, adv)
                        item_splits.setdefault((prod_idx, dot + 1, origin, i), set()).add(i)
                else:
                    # Scanner: advance into chart[i + 1] if token matches
                    if i < n and tokens[i] == nxt_sym:
                        add_item(i + 1, (prod_idx, dot + 1, origin))
            else:
                # Completer: prod.lhs completed over span [origin, i]
                lhs = prod.lhs
                completed_prods.setdefault((lhs, origin, i), set()).add(prod_idx)

                if (lhs, origin) not in completed_at_i:
                    completed_at_i.add((lhs, origin))
                    for w_pidx, w_dot, w_orig in list(waiting[origin].get(lhs, [])):
                        adv = (w_pidx, w_dot + 1, w_orig)
                        add_item(i, adv)
                        item_splits.setdefault((w_pidx, w_dot + 1, w_orig, i), set()).add(origin)

    root_span = (cfg.start_symbol, 0, n)
    accepted = root_span in completed_prods

    if not accepted:
        # Exact syntax error token index: furthest chart with at least one Earley item
        max_pos = 0
        for pos in range(n, -1, -1):
            if charts[pos]:
                max_pos = pos
                break
        expected: set[str] = set()
        for prod_idx, dot, _ in charts[max_pos]:
            rhs = prods[prod_idx].rhs
            if dot < len(rhs) and rhs[dot] not in nt_set:
                expected.add(rhs[dot])
        unexpected_tok = tokens[max_pos] if max_pos < n else cfg.eof_symbol
        return {
            "accepted": False,
            "token_count": n,
            "tokens": tokens,
            "parse_count": 0,
            "parse_count_capped": False,
            "is_ambiguous": False,
            "infinitely_ambiguous": False,
            "error_token_index": max_pos,
            "unexpected_token": unexpected_tok,
            "expected_terminals": sorted(expected),
            "earley_items_generated": total_items,
            "sample_parse_trees": [],
        }

    # --- Exact SPPF Reachable Subgraph + Tarjan Cycle Check + Memoized Parse Count ---
    # Nodes in SPPF:
    #   ("NT", lhs, i, j) -> children are ("IT", prod_idx, len(rhs), i, j)
    #   ("IT", prod_idx, dot, i, j):
    #       dot == 0 -> leaf (count = 1)
    #       rhs[dot-1] in T -> single child ("IT", prod_idx, dot-1, i, j-1)
    #       rhs[dot-1] == B in NT -> for each mid in item_splits[(prod_idx, dot, i, j)]
    #           where (B, mid, j) in completed_prods:
    #           pair of children (("IT", prod_idx, dot-1, i, mid), ("NT", B, mid, j))
    root_node = ("NT", cfg.start_symbol, 0, n)
    sppf_children: dict[tuple[Any, ...], list[Any]] = {}
    node_to_id: dict[tuple[Any, ...], int] = {root_node: 0}
    id_to_node: list[tuple[Any, ...]] = [root_node]
    adj_ids: list[list[int]] = [[]]

    def ensure_sppf_node(node: tuple[Any, ...]) -> int:
        nid = node_to_id.get(node)
        if nid is None:
            nid = len(id_to_node)
            node_to_id[node] = nid
            id_to_node.append(node)
            adj_ids.append([])
        return nid

    q_sppf: deque[tuple[Any, ...]] = deque([root_node])
    expanded: set[tuple[Any, ...]] = {root_node}

    while q_sppf:
        node = q_sppf.popleft()
        uid = node_to_id[node]
        if node[0] == "NT":
            _, lhs, i_s, j_s = node
            alt_nodes: list[tuple[Any, ...]] = []
            for pidx in sorted(completed_prods.get((lhs, i_s, j_s), ())):
                child = ("IT", pidx, len(prods[pidx].rhs), i_s, j_s)
                alt_nodes.append(child)
                cid = ensure_sppf_node(child)
                adj_ids[uid].append(cid)
                if child not in expanded:
                    expanded.add(child)
                    q_sppf.append(child)
            sppf_children[node] = alt_nodes
        else:
            _, pidx, dot, i_s, j_s = node
            if dot == 0:
                sppf_children[node] = []
                continue
            sym = prods[pidx].rhs[dot - 1]
            if sym not in nt_set:
                child = ("IT", pidx, dot - 1, i_s, j_s - 1)
                sppf_children[node] = [("TERM", sym, child)]
                cid = ensure_sppf_node(child)
                adj_ids[uid].append(cid)
                if child not in expanded:
                    expanded.add(child)
                    q_sppf.append(child)
            else:
                pairs: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]] = []
                for mid in sorted(item_splits.get((pidx, dot, i_s, j_s), ())):
                    if (sym, mid, j_s) not in completed_prods:
                        continue
                    left_node = ("IT", pidx, dot - 1, i_s, mid)
                    right_node = ("NT", sym, mid, j_s)
                    pairs.append(("PAIR", left_node, right_node))
                    for ch in (left_node, right_node):
                        cid = ensure_sppf_node(ch)
                        adj_ids[uid].append(cid)
                        if ch not in expanded:
                            expanded.add(ch)
                            q_sppf.append(ch)
                sppf_children[node] = pairs

    # Check if reachable SPPF contains ANY cycle (exact infinite ambiguity criterion!)
    sppf_sccs = _tarjan_scc_graph(len(id_to_node), adj_ids)
    infinitely_ambiguous = False
    for comp in sppf_sccs:
        if len(comp) > 1:
            infinitely_ambiguous = True
            break
        u = comp[0]
        if u in adj_ids[u]:
            infinitely_ambiguous = True
            break

    parse_count_capped = False
    if infinitely_ambiguous:
        parse_count = max_parse_count
        parse_count_capped = True
    else:
        # Exact DAG DP in reverse topological order (Tarjan returns topological order of SCCs!)
        cap_sentinel = max_parse_count + 1
        memo_cnt: dict[tuple[Any, ...], int] = {}
        for comp in sppf_sccs:
            node = id_to_node[comp[0]]
            if node[0] == "NT":
                total = 0
                for child in sppf_children[node]:
                    total += memo_cnt[child]
                    if total >= cap_sentinel:
                        total = cap_sentinel
                        break
                memo_cnt[node] = total
            else:
                _, pidx, dot, i_s, j_s = node
                if dot == 0:
                    memo_cnt[node] = 1
                else:
                    entries = sppf_children[node]
                    if entries and entries[0][0] == "TERM":
                        memo_cnt[node] = memo_cnt[entries[0][2]]
                    else:
                        total = 0
                        for _, left_n, right_n in entries:
                            prod_c = memo_cnt[left_n] * memo_cnt[right_n]
                            total += prod_c
                            if total >= cap_sentinel:
                                total = cap_sentinel
                                break
                        memo_cnt[node] = total

        raw_count = memo_cnt[root_node]
        if raw_count > max_parse_count:
            parse_count = max_parse_count
            parse_count_capped = True
        else:
            parse_count = raw_count

    sample_trees: list[Any] = []
    if include_parse_trees:
        sample_trees = _extract_sample_trees(root_node, sppf_children, limit=2)

    return {
        "accepted": True,
        "token_count": n,
        "tokens": tokens,
        "parse_count": parse_count,
        "parse_count_capped": parse_count_capped,
        "is_ambiguous": infinitely_ambiguous or parse_count > 1,
        "infinitely_ambiguous": infinitely_ambiguous,
        "error_token_index": None,
        "unexpected_token": None,
        "expected_terminals": [],
        "earley_items_generated": total_items,
        "sample_parse_trees": sample_trees,
    }


def _extract_sample_trees(
    root_node: tuple[Any, ...],
    sppf_children: dict[tuple[Any, ...], list[Any]],
    *,
    limit: int = 2,
) -> list[Any]:
    """Extract up to `limit` distinct concrete parse trees from the SPPF (cycle-safe)."""

    def build_nt(node: tuple[Any, ...], visiting: frozenset[tuple[Any, ...]], max_n: int) -> list[dict[str, Any]]:
        if node in visiting:
            return []
        nxt_vis = visiting | {node}
        lhs = node[1]
        out: list[dict[str, Any]] = []
        for it_node in sppf_children.get(node, []):
            for child_seq in build_it(it_node, nxt_vis, max_n - len(out)):
                out.append({"symbol": lhs, "children": child_seq})
                if len(out) >= max_n:
                    return out
        return out

    def build_it(node: tuple[Any, ...], visiting: frozenset[tuple[Any, ...]], max_n: int) -> list[list[Any]]:
        if node in visiting:
            return []
        _, _, dot, _, _ = node
        if dot == 0:
            return [[]]
        nxt_vis = visiting | {node}
        entries = sppf_children.get(node, [])
        out: list[list[Any]] = []
        if entries and entries[0][0] == "TERM":
            _, tok, prev_it = entries[0]
            for prefix_seq in build_it(prev_it, nxt_vis, max_n):
                out.append(prefix_seq + [tok])
                if len(out) >= max_n:
                    return out
            return out

        for _, left_it, right_nt in entries:
            left_seqs = build_it(left_it, nxt_vis, max_n)
            if not left_seqs:
                continue
            right_trees = build_nt(right_nt, nxt_vis, max_n)
            if not right_trees:
                continue
            for lseq in left_seqs:
                for rtree in right_trees:
                    out.append(lseq + [rtree])
                    if len(out) >= max_n:
                        return out
        return out

    return build_nt(root_node, frozenset(), limit)


def solve_cfg_ll1_and_earley_parser(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: CFG NULLABLE/FIRST/FOLLOW, Left-Recursion, LL(1) & Earley Parser."""
    cfg = _parse_cfg_spec(params)
    analysis = _analyze_cfg_ll1(cfg)
    nullable_set: set[str] = analysis.pop("_nullable_set")

    max_parse_count = int(params.get("max_parse_count", _DEFAULT_MAX_PARSE_COUNT))
    if max_parse_count < 1 or max_parse_count > _HARD_MAX_PARSE_COUNT:
        return {
            "ok": False,
            "error": f"max_parse_count must be between 1 and {_HARD_MAX_PARSE_COUNT}, got {max_parse_count}",
        }
    include_parse_trees = bool(params.get("include_parse_trees", True))

    result: dict[str, Any] = {
        "ok": True,
        "mode": "cfg_ll1_and_earley_parser",
        **analysis,
    }

    tokens = _tokenize_cfg_input(params, cfg)
    if tokens is not None:
        earley_res = _earley_parse(
            cfg,
            nullable_set,
            tokens,
            max_parse_count=max_parse_count,
            include_parse_trees=include_parse_trees,
        )
        result["earley"] = earley_res
        # Surface primary Earley fields at top level for ergonomic access
        result["accepted"] = earley_res["accepted"]
        result["parse_count"] = earley_res["parse_count"]
        result["is_ambiguous"] = earley_res["is_ambiguous"]
        result["infinitely_ambiguous"] = earley_res["infinitely_ambiguous"]
        result["error_token_index"] = earley_res["error_token_index"]
        result["expected_terminals"] = earley_res["expected_terminals"]

    # Optional batch parsing of multiple test inputs in one call
    if "inputs" in params and params["inputs"] is not None:
        inputs_list = params["inputs"]
        if not isinstance(inputs_list, list) or len(inputs_list) > 128:
            return {"ok": False, "error": "'inputs' must be a list of at most 128 items"}
        batch_results: list[dict[str, Any]] = []
        for item in inputs_list:
            sub_params = {"tokens": item} if isinstance(item, list) else {"input_string": str(item)}
            if "tokenize_mode" in params:
                sub_params["tokenize_mode"] = params["tokenize_mode"]
            toks = _tokenize_cfg_input(sub_params, cfg)
            assert toks is not None
            batch_results.append(
                _earley_parse(
                    cfg,
                    nullable_set,
                    toks,
                    max_parse_count=max_parse_count,
                    include_parse_trees=include_parse_trees,
                )
            )
        result["batch_earley"] = batch_results

    return result


# ===========================================================================
# Unified Dispatchers (matching Tools #15-#28 OpenAI Tool-Call Contracts)
# ===========================================================================
def tool_network_firewall_grammar_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "cidr_routing_and_firewall_audit":
            out = _to_json_safe(solve_cidr_routing_and_firewall_audit(params))
        elif m == "regex_redos_and_dfa_verifier":
            out = _to_json_safe(solve_regex_redos_and_dfa_verifier(params))
        elif m == "cfg_ll1_and_earley_parser":
            out = _to_json_safe(solve_cfg_ll1_and_earley_parser(params))
        else:
            return {
                "ok": False,
                "error": (
                    f"Unknown network_firewall_grammar_oracle mode '{mode}'; expected one of: "
                    "cidr_routing_and_firewall_audit, regex_redos_and_dfa_verifier, "
                    "cfg_ll1_and_earley_parser"
                ),
            }
        if isinstance(out, dict) and out.get("ok") is True:
            out["verification_digest"] = _canonical_digest(out)
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_network_firewall_grammar_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_network_firewall_grammar_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        print(json.dumps(run_network_firewall_grammar_oracle(sys.argv[1]), indent=2))
    else:
        print(json.dumps(NETWORK_GRAMMAR_TOOL_SCHEMA, indent=2))
