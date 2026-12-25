#!/usr/bin/env python3
"""Authorized Home-Lab Defensive Security & SecOps Auditor.

STRICT DEFENSIVE & AUTHORIZED HOME-LAB SCOPE ONLY:
  - Designed exclusively for auditing the owner's own local AI services, local websites,
    systemd services, TLS endpoints, and Python/web codebases inside localhost, RFC1918 LAN,
    and Tailscale CGNAT (`100.64.0.0/10`).
  - Hard network-scope allowlist (`scope_guard`) refuses ANY public/external IP, external
    domain, IPv6-mapped public IPv4 (`::ffff:8.8.8.8`), cloud metadata IP (`169.254.169.254`),
    or DNS-rebinding mixed resolution BEFORE any socket is opened, and pins validated IPs
    at socket connect time.
  - Zero exploitation payloads, zero credential stuffing/brute force, zero offensive tooling.

Exports:
  - `HOMELAB_SECOPS_TOOL_SCHEMA`: OpenAI function-calling schema for native/Hermes tool use.
  - `run_homelab_security_auditor(args)`: Safe JSON-returning dispatcher for all audit modes.
  - `scope_guard(host_or_url)` / `ScopeViolationError`
  - `audit_http_posture(url, headers=...)`
  - `audit_systemd_unit(unit_text)`
  - `audit_code_sast(directory_or_text)`
  - `audit_tls_cert(host, port)`
  - `verify_report_receipt(report)`
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import re
import socket
import ssl
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

# ---------------------------------------------------------------------------
# Constants, Severity Ranking & Hard Network-Scope Allowlist
# ---------------------------------------------------------------------------
TOOL_NAME = "homelab_security_auditor"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "homelab-secops-sarif-lite/1.0"
SARIF_VERSION = "2.1.0"

SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3,
    "INFO": 4,
}
SEVERITY_DEDUCTION: dict[str, int] = {
    "CRITICAL": 25,
    "HIGH": 15,
    "MEDIUM": 8,
    "LOW": 3,
    "INFO": 0,
}
SEVERITY_TO_SARIF_LEVEL: dict[str, str] = {
    "CRITICAL": "error",
    "HIGH": "error",
    "MEDIUM": "warning",
    "LOW": "note",
    "INFO": "note",
}

ALLOWED_IPV4_NETWORKS: tuple[tuple[str, ipaddress.IPv4Network], ...] = (
    ("loopback", ipaddress.ip_network("127.0.0.0/8")),
    ("rfc1918_10", ipaddress.ip_network("10.0.0.0/8")),
    ("rfc1918_172", ipaddress.ip_network("172.16.0.0/12")),
    ("rfc1918_192", ipaddress.ip_network("192.168.0.0/16")),
    ("tailscale_cgnat", ipaddress.ip_network("100.64.0.0/10")),
)
ALLOWED_IPV6_NETWORKS: tuple[tuple[str, ipaddress.IPv6Network], ...] = (
    ("loopback", ipaddress.ip_network("::1/128")),
)
ALLOWED_LOCAL_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".ts.net",
    ".lan",
    ".internal",
    ".home.arpa",
)

# Regexes to catch obfuscated numeric/octal/hex IP representations before DNS lookup
_PURE_INT_RE = re.compile(r"^\d+$")
_HEX_IP_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_DOTTED_NUMERIC_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|\d+)(?:\.(?:0x[0-9a-fA-F]+|\d+)){1,3}$")
_VALID_HOSTNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")

DEFAULT_SENSITIVE_PATHS: tuple[str, ...] = (
    "/v1/models",
    "/admin",
    "/metrics",
    "/api/config",
    "/.env",
)


class ScopeViolationError(ValueError):
    """Raised whenever a host or URL falls outside the authorized home-lab network allowlist."""


# ---------------------------------------------------------------------------
# SARIF-Like Report Builder & SHA-256 Integrity Receipt
# ---------------------------------------------------------------------------
def _make_finding(
    *,
    rule_id: str,
    rule_name: str,
    severity: str,
    cwe: str,
    artifact: str,
    message: str,
    remediation: str,
    remediation_patch: str,
    line: int | None = None,
    snippet: str | None = None,
) -> dict[str, Any]:
    sev = severity.upper()
    if sev not in SEVERITY_ORDER:
        sev = "INFO"
    return {
        "rule_id": rule_id,
        "rule_name": rule_name,
        "severity": sev,
        "sarif_level": SEVERITY_TO_SARIF_LEVEL[sev],
        "cwe": cwe,
        "location": {
            "artifact": artifact,
            "line": line,
            "snippet": snippet,
        },
        "message": message,
        "remediation": remediation,
        "remediation_patch": remediation_patch,
    }


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _compute_grade(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def build_sarif_like_report(
    *,
    audit_type: str,
    target: str,
    findings: list[dict[str, Any]],
    scope_verified: bool = True,
    scope_details: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    ok: bool = True,
    error: str | None = None,
) -> dict[str, Any]:
    """Assemble a severity-ranked SARIF 2.1.0-compatible report with a verifiable SHA-256 receipt."""
    ranked = sorted(
        findings,
        key=lambda f: (
            SEVERITY_ORDER.get(f.get("severity", "INFO"), 99),
            str(f.get("rule_id", "")),
            str((f.get("location") or {}).get("artifact", "")),
            int((f.get("location") or {}).get("line") or 0),
        ),
    )

    by_severity: dict[str, int] = {k: 0 for k in SEVERITY_ORDER}
    deduction = 0
    for f in ranked:
        sev = f.get("severity", "INFO")
        if sev in by_severity:
            by_severity[sev] += 1
            deduction += SEVERITY_DEDUCTION[sev]

    score = max(0, min(100, 100 - deduction))
    if by_severity["CRITICAL"] > 0 or by_severity["HIGH"] > 0:
        pass_status = "FAIL"
    elif by_severity["MEDIUM"] > 0 or by_severity["LOW"] > 0:
        pass_status = "WARN"
    else:
        pass_status = "PASS"

    summary = {
        "total_findings": len(ranked),
        "by_severity": by_severity,
        "score": score,
        "grade": _compute_grade(score),
        "pass_status": pass_status,
    }

    # Unique SARIF rules catalog
    seen_rules: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []
    for f in ranked:
        rid = f["rule_id"]
        if rid not in seen_rules:
            seen_rules[rid] = {
                "id": rid,
                "name": f["rule_name"],
                "shortDescription": {"text": f["rule_name"].replace("_", " ").title()},
                "defaultConfiguration": {"level": f["sarif_level"]},
                "properties": {"cwe": f["cwe"], "severity": f["severity"]},
            }
        loc = f["location"]
        physical_loc: dict[str, Any] = {"artifactLocation": {"uri": str(loc.get("artifact", target))}}
        if loc.get("line") is not None:
            physical_loc["region"] = {"startLine": int(loc["line"])}
            if loc.get("snippet"):
                physical_loc["region"]["snippet"] = {"text": str(loc["snippet"])}
        sarif_results.append(
            {
                "ruleId": rid,
                "level": f["sarif_level"],
                "message": {"text": f["message"]},
                "locations": [{"physicalLocation": physical_loc}],
                "properties": {
                    "severity": f["severity"],
                    "cwe": f["cwe"],
                    "remediation": f["remediation"],
                    "remediation_patch": f["remediation_patch"],
                },
            }
        )

    report_body: dict[str, Any] = {
        "ok": ok,
        "schema_version": SCHEMA_VERSION,
        "sarif_version": SARIF_VERSION,
        "tool": {
            "driver": {
                "name": TOOL_NAME,
                "version": TOOL_VERSION,
                "mode": "DEFENSIVE_AUTHORIZED_HOMELAB_ONLY",
            }
        },
        "audit_type": audit_type,
        "target": target,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope_verified": scope_verified,
        "summary": summary,
        "findings": ranked,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "rules": list(seen_rules.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    if scope_details is not None:
        report_body["scope_details"] = scope_details
    if metadata is not None:
        report_body["metadata"] = metadata
    if error is not None:
        report_body["error"] = error

    full_sha256 = hashlib.sha256(_canonical_json_bytes(report_body)).hexdigest()
    findings_sha256 = hashlib.sha256(
        _canonical_json_bytes(
            {
                "audit_type": audit_type,
                "target": target,
                "summary": summary,
                "findings": ranked,
            }
        )
    ).hexdigest()

    report_body["receipt"] = {
        "algorithm": "sha256",
        "sha256": full_sha256,
        "findings_sha256": findings_sha256,
    }
    return report_body


def verify_report_receipt(report: dict[str, Any]) -> bool:
    """Verify the SHA-256 tamper-evidence receipt on any report produced by this auditor."""
    if not isinstance(report, dict) or not isinstance(report.get("receipt"), dict):
        return False
    receipt = report["receipt"]
    body = {k: v for k, v in report.items() if k != "receipt"}
    expected_full = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    expected_findings = hashlib.sha256(
        _canonical_json_bytes(
            {
                "audit_type": report.get("audit_type"),
                "target": report.get("target"),
                "summary": report.get("summary"),
                "findings": report.get("findings"),
            }
        )
    ).hexdigest()
    return (
        receipt.get("algorithm") == "sha256"
        and isinstance(receipt.get("sha256"), str)
        and isinstance(receipt.get("findings_sha256"), str)
        and hmac.compare_digest(receipt["sha256"], expected_full)
        and hmac.compare_digest(receipt["findings_sha256"], expected_findings)
    )


# ---------------------------------------------------------------------------
# 1. Hard Network-Scope Guard (Zero Public / External Targets)
# ---------------------------------------------------------------------------
def _classify_allowed_ip(
    raw_ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> tuple[bool, str, str, str]:
    """Check an IP object against the strict home-lab allowlist.

    Returns `(allowed, normalized_ip_str, network_class, matched_cidr_or_reason)`.
    Handles IPv6-mapped IPv4 (`::ffff:x.x.x.x`), 6to4 (`2002::/16`), Teredo (`2001::/32`),
    unspecified (`0.0.0.0`, `::`), multicast, and cloud link-local (`169.254.0.0/16`).
    """
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address = raw_ip
    mapped_note = ""

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
            mapped_note = "ipv6_mapped_"
        elif ip.sixtofour is not None:
            return False, str(raw_ip), "rejected", "6to4 encapsulated IPv6 address is prohibited"
        elif ip.teredo is not None:
            return False, str(raw_ip), "rejected", "Teredo encapsulated IPv6 address is prohibited"

    if ip.is_unspecified:
        return False, str(ip), "rejected", "Unspecified wildcard address (0.0.0.0 / ::) is prohibited as an audit target"
    if ip.is_multicast:
        return False, str(ip), "rejected", "Multicast address is prohibited"
    if ip.is_link_local:
        return False, str(ip), "rejected", "Link-local / cloud metadata address (169.254.0.0/16 or fe80::/10) is prohibited"

    if isinstance(ip, ipaddress.IPv4Address):
        for net_class, net in ALLOWED_IPV4_NETWORKS:
            if ip in net:
                return True, str(ip), f"{mapped_note}{net_class}", str(net)
        return False, str(ip), "public_or_disallowed", f"IPv4 {ip} is outside authorized home-lab allowlist"

    for net_class, net in ALLOWED_IPV6_NETWORKS:
        if ip in net:
            return True, str(ip), net_class, str(net)
    return False, str(ip), "public_or_disallowed", f"IPv6 {ip} is outside authorized home-lab allowlist"


def _extract_host_port_scheme(host_or_url: str) -> tuple[str, int | None, str | None, str]:
    """Parse bare IP/hostname, host:port, [ipv6]:port, or http(s) URL safely."""
    if not isinstance(host_or_url, str):
        raise ScopeViolationError("Target must be a non-empty string")
    raw = host_or_url.strip()
    if not raw:
        raise ScopeViolationError("Empty target host/URL")
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise ScopeViolationError("Control characters or whitespace are not allowed in host/URL")

    scheme: str | None = None
    port: int | None = None
    path_and_query = "/"

    if "://" in raw:
        authority_preview = raw.split("://", 1)[1].split("/", 1)[0]
        if "\\" in authority_preview:
            raise ScopeViolationError("Backslash ambiguity in URL authority is prohibited")
        parsed = urlsplit(raw)
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise ScopeViolationError(f"Unsupported or disallowed URL scheme '{scheme}'; only http/https allowed")
        if not parsed.hostname:
            raise ScopeViolationError("URL is missing a valid hostname")
        host = parsed.hostname
        try:
            port = parsed.port
        except ValueError as exc:
            raise ScopeViolationError(f"Invalid port in URL: {exc}") from exc
        path_and_query = parsed.path or "/"
        if parsed.query:
            path_and_query = f"{path_and_query}?{parsed.query}"
    else:
        if "\\" in raw or "/" in raw or "@" in raw:
            raise ScopeViolationError("Malformed bare host; include scheme (http:// or https://) for full URLs")
        if raw.startswith("["):
            if "]" not in raw:
                raise ScopeViolationError("Unclosed IPv6 bracket in host")
            end_idx = raw.index("]")
            host = raw[1:end_idx]
            rest = raw[end_idx + 1 :]
            if rest:
                if not rest.startswith(":") or not rest[1:].isdigit():
                    raise ScopeViolationError(f"Invalid port suffix '{rest}' on IPv6 host")
                port = int(rest[1:])
        else:
            # Distinguish raw IPv6 literal (multiple colons) from host:port (single colon)
            if raw.count(":") == 1:
                host_part, port_part = raw.rsplit(":", 1)
                if not port_part.isdigit():
                    raise ScopeViolationError(f"Invalid port '{port_part}' in host")
                host = host_part
                port = int(port_part)
            else:
                host = raw

    if port is not None and not (1 <= port <= 65535):
        raise ScopeViolationError(f"Port {port} out of valid range 1..65535")
    return host, port, scheme, path_and_query


def _try_parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    clean = host.split("%", 1)[0] if "%" in host else host
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        return None


def scope_guard(
    host_or_url: str,
    *,
    resolve_dns: bool = True,
    resolver: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Strict home-lab network allowlist validator with IPv6-mapped IPv4 & DNS-rebinding defense.

    Allowlist:
      - Loopback: `127.0.0.0/8`, `::1`, `localhost`
      - RFC1918 LAN: `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`
      - Tailscale CGNAT: `100.64.0.0/10`

    Raises `ScopeViolationError` on any disallowed IP, external domain, obfuscated numeric IP,
    IPv6-mapped public IPv4, unresolved hostname, or mixed/public DNS resolution.
    Returns a validated decision dict containing `pinned_ip` for direct socket pinning.
    """
    host, port, scheme, path_and_query = _extract_host_port_scheme(host_or_url)
    host_norm = host.strip().lower().rstrip(".")
    if not host_norm:
        raise ScopeViolationError("Empty normalized host")

    # 1. Direct IP literal check (zero DNS / zero network traffic!)
    ip_obj = _try_parse_ip_literal(host_norm)
    if ip_obj is not None:
        allowed, norm_ip, net_class, detail = _classify_allowed_ip(ip_obj)
        if not allowed:
            raise ScopeViolationError(f"Blocked out-of-scope IP target '{host}': {detail}")
        return {
            "allowed": True,
            "host": host_norm,
            "port": port,
            "scheme": scheme,
            "path": path_and_query,
            "pinned_ip": norm_ip,
            "resolved_ips": [norm_ip],
            "network_class": net_class,
            "matched_network": detail,
        }

    # 2. Reject obfuscated integer / hex / octal / short IPv4 representations before DNS
    if _PURE_INT_RE.match(host_norm) or _HEX_IP_RE.match(host_norm) or _DOTTED_NUMERIC_RE.match(host_norm):
        raise ScopeViolationError(
            f"Blocked obfuscated numeric/octal/hex IP representation '{host}'"
        )

    if not _VALID_HOSTNAME_RE.match(host_norm):
        raise ScopeViolationError(f"Invalid hostname syntax '{host}'")

    # 3. Domain allowlist gate: refuse dotted public domains immediately (zero external DNS!)
    is_single_label = "." not in host_norm
    has_local_suffix = host_norm == "localhost" or host_norm.endswith(ALLOWED_LOCAL_SUFFIXES)
    if not (has_local_suffix or is_single_label):
        raise ScopeViolationError(
            f"Blocked non-local external domain '{host_norm}'; only localhost, local LAN/Tailscale "
            f"suffixes {ALLOWED_LOCAL_SUFFIXES}, or allowlisted private/Tailscale IPs are permitted"
        )

    # 4. Resolve hostname and verify EVERY returned IP (anti-DNS-rebinding check!)
    if not resolve_dns:
        if host_norm == "localhost" or host_norm.endswith(".localhost"):
            return {
                "allowed": True,
                "host": host_norm,
                "port": port,
                "scheme": scheme,
                "path": path_and_query,
                "pinned_ip": "127.0.0.1",
                "resolved_ips": ["127.0.0.1"],
                "network_class": "loopback",
                "matched_network": "127.0.0.0/8",
            }
        raise ScopeViolationError(f"DNS resolution disabled; cannot verify local hostname '{host_norm}'")

    resolved_raw: list[str] = []
    if resolver is not None:
        resolved_raw = list(resolver(host_norm))
    else:
        try:
            infos = socket.getaddrinfo(host_norm, port or 80, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ScopeViolationError(f"Cannot resolve local hostname '{host_norm}': {exc}") from exc
        seen: set[str] = set()
        for _fam, _stype, _proto, _canon, sockaddr in infos:
            addr = str(sockaddr[0])
            if addr not in seen:
                seen.add(addr)
                resolved_raw.append(addr)

    if not resolved_raw:
        raise ScopeViolationError(f"Hostname '{host_norm}' resolved to zero IP addresses")

    validated_ips: list[str] = []
    matched_classes: list[str] = []
    matched_nets: list[str] = []
    for raw_addr in resolved_raw:
        rip = _try_parse_ip_literal(raw_addr)
        if rip is None:
            raise ScopeViolationError(f"Invalid resolved address '{raw_addr}' for '{host_norm}'")
        allowed, norm_ip, net_class, detail = _classify_allowed_ip(rip)
        if not allowed:
            raise ScopeViolationError(
                f"DNS rebinding / out-of-scope resolution blocked for '{host_norm}': "
                f"resolved IP {raw_addr} rejected ({detail})"
            )
        if norm_ip not in validated_ips:
            validated_ips.append(norm_ip)
            matched_classes.append(net_class)
            matched_nets.append(detail)

    return {
        "allowed": True,
        "host": host_norm,
        "port": port,
        "scheme": scheme,
        "path": path_and_query,
        "pinned_ip": validated_ips[0],
        "resolved_ips": validated_ips,
        "network_class": matched_classes[0],
        "matched_network": matched_nets[0],
    }


def _redact_url_credentials(url: str) -> str:
    try:
        parsed = urlsplit(url)
        if parsed.username or parsed.password:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port_part = f":{parsed.port}" if parsed.port else ""
            q = f"?{parsed.query}" if parsed.query else ""
            return f"{parsed.scheme}://<redacted>@{host}{port_part}{parsed.path}{q}"
    except Exception:
        pass
    return url


# ---------------------------------------------------------------------------
# 2. Passive Defensive HTTP Posture Auditor
# ---------------------------------------------------------------------------
class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that dials a pre-validated pinned IP while preserving TLS SNI."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float = 5.0,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._sni_hostname = server_hostname

    def connect(self) -> None:
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self._sni_hostname)


def _pinned_http_request(
    decision: dict[str, Any],
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
    cafile: str | None = None,
    verify_tls: bool = True,
) -> tuple[int, str, list[tuple[str, str]], bytes]:
    """Perform a single passive GET request directly against `decision['pinned_ip']` (zero redirects)."""
    scheme = decision["scheme"] or "http"
    port = decision["port"] or (443 if scheme == "https" else 80)
    host = decision["host"]
    pinned_ip = decision["pinned_ip"]
    # Defense-in-depth: re-verify pinned IP immediately before opening any socket
    scope_guard(pinned_ip, resolve_dns=False)
    host_header = f"[{host}]" if ":" in host and not host.startswith("[") else host
    if (scheme == "http" and port != 80) or (scheme == "https" and port != 443):
        host_header = f"{host_header}:{port}"

    req_headers: dict[str, str] = {
        "Host": host_header,
        "User-Agent": f"HomelabSecOpsAuditor/{TOOL_VERSION} (Defensive)",
        "Accept": "*/*",
        "Connection": "close",
    }
    if headers:
        for k, v in headers.items():
            req_headers[str(k)] = str(v)

    if scheme == "https":
        if verify_tls:
            ctx = ssl.create_default_context(cafile=cafile)
        else:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        conn: http.client.HTTPConnection = _PinnedHTTPSConnection(
            pinned_ip, port, server_hostname=host, timeout=timeout, context=ctx
        )
    else:
        conn = http.client.HTTPConnection(pinned_ip, port, timeout=timeout)

    try:
        conn.request("GET", path, headers=req_headers)
        resp = conn.getresponse()
        body = resp.read(65536)
        raw_headers = list(resp.getheaders())
        return resp.status, resp.reason, raw_headers, body
    finally:
        conn.close()


_HSTS_MAX_AGE_RE = re.compile(r"max-age\s*=\s*(\d+)", re.IGNORECASE)
_VERSION_BANNER_RE = re.compile(
    r"(?:/\d|\b\d+\.\d+|python|basehttp|werkzeug|gunicorn|uvicorn|nginx|apache|iis|express|flask|php|jetty|tomcat)",
    re.IGNORECASE,
)
_AUTH_HEADER_KEYS = frozenset({"authorization", "cookie", "x-api-key", "api-key", "x-auth-token"})


def _parse_set_cookie_attrs(raw_cookie: str) -> tuple[str, dict[str, str | bool]]:
    parts = [p.strip() for p in raw_cookie.split(";") if p.strip()]
    if not parts:
        return "<unnamed>", {}
    name = parts[0].split("=", 1)[0].strip() or "<unnamed>"
    attrs: dict[str, str | bool] = {}
    for attr in parts[1:]:
        if "=" in attr:
            ak, av = attr.split("=", 1)
            attrs[ak.strip().lower()] = av.strip()
        else:
            attrs[attr.lower()] = True
    return name, attrs


def audit_http_posture(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    sensitive_paths: list[str] | tuple[str, ...] | None = DEFAULT_SENSITIVE_PATHS,
    timeout: float = 5.0,
    probe_cors_origin: str = "https://untrusted.example.invalid",
    cafile: str | None = None,
    verify_tls: bool = True,
) -> dict[str, Any]:
    """Passive defensive HTTP security posture audit strictly inside the home-lab allowlist.

    Checks:
      - Missing/weak security headers: CSP, X-Content-Type-Options, X-Frame-Options,
        Referrer-Policy, Strict-Transport-Security.
      - Overly permissive CORS (`ACAO: *` + `ACAC: true`, arbitrary Origin reflection, wildcard `*`).
      - Server / technology banner disclosure (`Server`, `X-Powered-By`, `X-AspNet-Version`).
      - Cookie security flags (`HttpOnly`, `Secure`, `SameSite`) without leaking cookie values.
      - Unauthenticated sensitive route exposure vs `401`/`403` enforcement.
    """
    decision = scope_guard(url)
    if decision["scheme"] not in ("http", "https"):
        raise ScopeViolationError("`audit_http_posture` requires an explicit http:// or https:// URL")

    safe_target = _redact_url_credentials(url)
    req_headers = dict(headers or {})
    if not any(k.lower() == "origin" for k in req_headers):
        req_headers["Origin"] = probe_cors_origin

    try:
        status, reason, raw_headers, _body = _pinned_http_request(
            decision,
            decision["path"],
            headers=req_headers,
            timeout=timeout,
            cafile=cafile,
            verify_tls=verify_tls,
        )
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        return build_sarif_like_report(
            audit_type="http_posture",
            target=safe_target,
            findings=[],
            scope_verified=True,
            scope_details=decision,
            ok=False,
            error=f"HTTP connection failed to allowlisted target {safe_target}: {exc}",
        )

    header_map: dict[str, list[str]] = {}
    for k, v in raw_headers:
        header_map.setdefault(k.lower(), []).append(v.strip())

    def first_hdr(name: str) -> str:
        vals = header_map.get(name.lower(), [])
        return vals[0] if vals else ""

    findings: list[dict[str, Any]] = []

    # 1. Security Headers
    csp = first_hdr("content-security-policy")
    if not csp:
        findings.append(
            _make_finding(
                rule_id="HTTP-001",
                rule_name="MISSING_CONTENT_SECURITY_POLICY",
                severity="MEDIUM",
                cwe="CWE-693",
                artifact=safe_target,
                message="Response is missing the `Content-Security-Policy` header.",
                remediation="Add a restrictive Content-Security-Policy header on responses.",
                remediation_patch="Content-Security-Policy: default-src 'self'; frame-ancestors 'none'; object-src 'none'",
            )
        )

    xcto = first_hdr("x-content-type-options")
    if xcto.lower() != "nosniff":
        findings.append(
            _make_finding(
                rule_id="HTTP-002",
                rule_name="MISSING_OR_WEAK_X_CONTENT_TYPE_OPTIONS",
                severity="MEDIUM",
                cwe="CWE-16",
                artifact=safe_target,
                message=f"`X-Content-Type-Options` is {'missing' if not xcto else repr(xcto)} (expected `nosniff`).",
                remediation="Prevent MIME-type sniffing by setting `X-Content-Type-Options: nosniff`.",
                remediation_patch="X-Content-Type-Options: nosniff",
            )
        )

    xfo = first_hdr("x-frame-options")
    has_csp_frame_ancestors = "frame-ancestors" in csp.lower()
    if xfo:
        if xfo.upper() not in ("DENY", "SAMEORIGIN"):
            findings.append(
                _make_finding(
                    rule_id="HTTP-003",
                    rule_name="WEAK_X_FRAME_OPTIONS",
                    severity="MEDIUM",
                    cwe="CWE-1021",
                    artifact=safe_target,
                    message=f"`X-Frame-Options` value {xfo!r} is non-standard; expected `DENY` or `SAMEORIGIN`.",
                    remediation="Set `X-Frame-Options: DENY` (and CSP `frame-ancestors 'none'`).",
                    remediation_patch="X-Frame-Options: DENY",
                )
            )
    elif not has_csp_frame_ancestors:
        findings.append(
            _make_finding(
                rule_id="HTTP-003",
                rule_name="MISSING_X_FRAME_OPTIONS",
                severity="MEDIUM",
                cwe="CWE-1021",
                artifact=safe_target,
                message="Response is missing `X-Frame-Options` (and CSP `frame-ancestors`), allowing clickjacking framing.",
                remediation="Set `X-Frame-Options: DENY` or `SAMEORIGIN`.",
                remediation_patch="X-Frame-Options: DENY",
            )
        )

    ref_pol = first_hdr("referrer-policy")
    if not ref_pol or ref_pol.lower() == "unsafe-url":
        findings.append(
            _make_finding(
                rule_id="HTTP-004",
                rule_name="MISSING_OR_WEAK_REFERRER_POLICY",
                severity="LOW",
                cwe="CWE-200",
                artifact=safe_target,
                message=(
                    "Response is missing `Referrer-Policy`."
                    if not ref_pol
                    else "Response uses leaky `Referrer-Policy: unsafe-url`."
                ),
                remediation="Set `Referrer-Policy: no-referrer` or `strict-origin-when-cross-origin`.",
                remediation_patch="Referrer-Policy: no-referrer",
            )
        )

    hsts = first_hdr("strict-transport-security")
    if not hsts:
        findings.append(
            _make_finding(
                rule_id="HTTP-005",
                rule_name="MISSING_STRICT_TRANSPORT_SECURITY",
                severity="MEDIUM",
                cwe="CWE-319",
                artifact=safe_target,
                message="Response is missing `Strict-Transport-Security` (HSTS).",
                remediation="Terminate TLS (e.g., Tailscale Serve / Caddy / Nginx) and emit HSTS with >= 1 year max-age.",
                remediation_patch="Strict-Transport-Security: max-age=31536000; includeSubDomains",
            )
        )
    else:
        m = _HSTS_MAX_AGE_RE.search(hsts)
        max_age = int(m.group(1)) if m else 0
        if max_age < 31536000:
            findings.append(
                _make_finding(
                    rule_id="HTTP-005",
                    rule_name="WEAK_STRICT_TRANSPORT_SECURITY",
                    severity="LOW",
                    cwe="CWE-319",
                    artifact=safe_target,
                    message=f"`Strict-Transport-Security` max-age={max_age} is below recommended 31536000 seconds.",
                    remediation="Increase HSTS `max-age` to at least 31536000 (1 year).",
                    remediation_patch="Strict-Transport-Security: max-age=31536000; includeSubDomains",
                )
            )

    # 2. CORS Misconfiguration
    acao = first_hdr("access-control-allow-origin")
    acac = first_hdr("access-control-allow-credentials").lower() == "true"
    if acao == "*" and acac:
        findings.append(
            _make_finding(
                rule_id="HTTP-006",
                rule_name="CORS_WILDCARD_WITH_CREDENTIALS",
                severity="CRITICAL",
                cwe="CWE-942",
                artifact=safe_target,
                message="Overly permissive CORS: `Access-Control-Allow-Origin: *` combined with `Access-Control-Allow-Credentials: true`.",
                remediation="Replace wildcard `*` with an explicit local/Tailscale origin allowlist and avoid credentials unless strictly required.",
                remediation_patch="Access-Control-Allow-Origin: https://local-llm.tailnet.ts.net\nVary: Origin",
            )
        )
    elif acao == probe_cors_origin and acac:
        findings.append(
            _make_finding(
                rule_id="HTTP-007",
                rule_name="CORS_ARBITRARY_ORIGIN_REFLECTION",
                severity="CRITICAL",
                cwe="CWE-942",
                artifact=safe_target,
                message="Server reflects untrusted `Origin` header with `Access-Control-Allow-Credentials: true`.",
                remediation="Validate `Origin` against an exact allowlist instead of reflecting arbitrary origins.",
                remediation_patch="if origin in ALLOWED_ORIGINS: send_header('Access-Control-Allow-Origin', origin)",
            )
        )
    elif acao == "*":
        findings.append(
            _make_finding(
                rule_id="HTTP-008",
                rule_name="CORS_WILDCARD_ORIGIN",
                severity="MEDIUM",
                cwe="CWE-942",
                artifact=safe_target,
                message="Endpoint sets `Access-Control-Allow-Origin: *`, allowing any visited webpage to read local responses.",
                remediation="Restrict CORS strictly to trusted local/Tailscale UI origins or omit CORS headers entirely.",
                remediation_patch="Access-Control-Allow-Origin: http://127.0.0.1:3000\nVary: Origin",
            )
        )

    # 3. Server Banner / Technology Disclosure
    server_hdr = first_hdr("server")
    powered_by = first_hdr("x-powered-by")
    aspnet = first_hdr("x-aspnet-version")
    disclosed: list[str] = []
    if server_hdr and _VERSION_BANNER_RE.search(server_hdr):
        disclosed.append(f"Server: {server_hdr}")
    if powered_by:
        disclosed.append(f"X-Powered-By: {powered_by}")
    if aspnet:
        disclosed.append(f"X-AspNet-Version: {aspnet}")
    if disclosed:
        findings.append(
            _make_finding(
                rule_id="HTTP-009",
                rule_name="SERVER_BANNER_DISCLOSURE",
                severity="LOW",
                cwe="CWE-200",
                artifact=safe_target,
                message=f"Server discloses runtime/version banners: {'; '.join(disclosed)}.",
                remediation="Suppress versioned `Server` and `X-Powered-By` headers in app/proxy config.",
                remediation_patch="server_tokens off;  # Nginx  |  override BaseHTTPRequestHandler.version_string() -> ''",
                snippet="; ".join(disclosed),
            )
        )

    # 4. Cookie Security Flags (never log raw cookie values!)
    for raw_cookie in header_map.get("set-cookie", []):
        cname, attrs = _parse_set_cookie_attrs(raw_cookie)
        if "httponly" not in attrs:
            findings.append(
                _make_finding(
                    rule_id="HTTP-010",
                    rule_name="COOKIE_MISSING_HTTPONLY",
                    severity="HIGH",
                    cwe="CWE-1004",
                    artifact=safe_target,
                    message=f"Cookie `{cname}` is missing the `HttpOnly` attribute (accessible via `document.cookie`).",
                    remediation="Add `HttpOnly` to session/auth cookies.",
                    remediation_patch=f"Set-Cookie: {cname}=<value>; Path=/; HttpOnly; Secure; SameSite=Strict",
                )
            )
        if "secure" not in attrs:
            findings.append(
                _make_finding(
                    rule_id="HTTP-011",
                    rule_name="COOKIE_MISSING_SECURE",
                    severity="MEDIUM",
                    cwe="CWE-614",
                    artifact=safe_target,
                    message=f"Cookie `{cname}` is missing the `Secure` attribute.",
                    remediation="Add `Secure` to ensure the cookie is transmitted only over HTTPS.",
                    remediation_patch=f"Set-Cookie: {cname}=<value>; Path=/; HttpOnly; Secure; SameSite=Strict",
                )
            )
        samesite = str(attrs.get("samesite", "")).lower() if isinstance(attrs.get("samesite"), str) else ""
        if samesite not in ("strict", "lax"):
            findings.append(
                _make_finding(
                    rule_id="HTTP-012",
                    rule_name="COOKIE_MISSING_OR_WEAK_SAMESITE",
                    severity="MEDIUM",
                    cwe="CWE-1275",
                    artifact=safe_target,
                    message=(
                        f"Cookie `{cname}` is missing `SameSite`."
                        if not samesite
                        else f"Cookie `{cname}` uses permissive `SameSite={samesite}`."
                    ),
                    remediation="Set `SameSite=Strict` (or `SameSite=Lax` for cross-site top-level navigation).",
                    remediation_patch=f"Set-Cookie: {cname}=<value>; Path=/; HttpOnly; Secure; SameSite=Strict",
                )
            )

    # 5. Unauthenticated Sensitive Route Checks (strictly WITHOUT auth headers!)
    unauth_headers = {k: v for k, v in (headers or {}).items() if k.lower() not in _AUTH_HEADER_KEYS}
    probe_paths: list[str] = []
    caller_sent_auth = any(k.lower() in _AUTH_HEADER_KEYS for k in (headers or {}))
    if caller_sent_auth and decision["path"] not in probe_paths:
        probe_paths.append(decision["path"])
    if sensitive_paths:
        for sp in sensitive_paths:
            sp_norm = sp if sp.startswith("/") else f"/{sp}"
            if sp_norm not in probe_paths:
                probe_paths.append(sp_norm)

    sensitive_route_results: list[dict[str, Any]] = []
    for sp in probe_paths:
        try:
            sp_status, _sp_reason, _sp_hdrs, sp_body = _pinned_http_request(
                decision,
                sp,
                headers=unauth_headers,
                timeout=timeout,
                cafile=cafile,
                verify_tls=verify_tls,
            )
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            sensitive_route_results.append({"path": sp, "status": None, "verdict": f"ERROR: {exc}"})
            continue

        if sp_status in (401, 403):
            verdict = "AUTH_ENFORCED"
        elif 200 <= sp_status < 300 and len(sp_body) > 0:
            verdict = "UNAUTHENTICATED_EXPOSED"
            findings.append(
                _make_finding(
                    rule_id="HTTP-013",
                    rule_name="UNAUTHENTICATED_SENSITIVE_ROUTE",
                    severity="HIGH",
                    cwe="CWE-306",
                    artifact=f"{safe_target.rstrip('/')}{sp}",
                    message=(
                        f"Sensitive route `{sp}` returned HTTP {sp_status} ({len(sp_body)} bytes) "
                        "without authentication credentials (expected 401/403)."
                    ),
                    remediation="Require Bearer token or session authentication verified with `hmac.compare_digest` and return `401 Unauthorized` when missing/invalid.",
                    remediation_patch=(
                        "if not hmac.compare_digest(provided_bearer, expected_bearer):\n"
                        "    self.send_error(401, 'Unauthorized'); return"
                    ),
                )
            )
        elif sp_status == 404:
            verdict = "NOT_FOUND"
        else:
            verdict = f"HTTP_{sp_status}"
        sensitive_route_results.append({"path": sp, "status": sp_status, "verdict": verdict})

    # Informational note if non-loopback plaintext HTTP is used
    if decision["scheme"] == "http" and "loopback" not in decision["network_class"]:
        findings.append(
            _make_finding(
                rule_id="HTTP-014",
                rule_name="PLAINTEXT_HTTP_NON_LOOPBACK",
                severity="INFO",
                cwe="CWE-319",
                artifact=safe_target,
                message=f"Endpoint uses plaintext HTTP on non-loopback network ({decision['network_class']}).",
                remediation="Prefer TLS termination (e.g., `tailscale serve --https=443`) for LAN/Tailscale endpoints.",
                remediation_patch="tailscale serve --bg --https=443 http://127.0.0.1:<local_port>",
            )
        )

    return build_sarif_like_report(
        audit_type="http_posture",
        target=safe_target,
        findings=findings,
        scope_verified=True,
        scope_details=decision,
        metadata={
            "http_status": status,
            "http_reason": reason,
            "sensitive_route_results": sensitive_route_results,
        },
    )


# ---------------------------------------------------------------------------
# 3. Systemd `.service` Hardening Auditor
# ---------------------------------------------------------------------------
_UNIT_SECRET_KEY_RE = re.compile(
    r"^(?:.*(?:API_?KEY|SECRET|PASSWORD|PASSWD|ACCESS_?TOKEN|AUTH_?TOKEN|BEARER|PRIVATE_?KEY|CLIENT_?SECRET|DATABASE_?URL|SIGNING_?KEY).*)$",
    re.IGNORECASE,
)
_UNIT_SAFE_KEY_SUFFIX_RE = re.compile(r"(?:_FILE|_PATH|_DIR|_ENV|_HEADER|_NAME|_URL_BASE)$", re.IGNORECASE)
_WILDCARD_BIND_RE = re.compile(
    r"(?:(?:--(?:serve-)?host|--listen|--bind|BindAddress|ListenStream|(?:PUBLIC_|BIND_|LISTEN_)?HOST)\s*[=\s]\s*(?:['\"]?)(?:0\.0\.0\.0|\[::\]|::|\*)(?:[:\s'\"]|$))|(?:0\.0\.0\.0:\d+)",
    re.IGNORECASE,
)
_INLINE_CLI_KEY_RE = re.compile(r"--(?:api-key|token|password|secret)(?:\s+|=)([^\s'\"/][^\s'\"]{5,})", re.IGNORECASE)
_DANGEROUS_CAPS = frozenset(
    {
        "CAP_SYS_ADMIN",
        "CAP_NET_ADMIN",
        "CAP_SYS_PTRACE",
        "CAP_SYS_MODULE",
        "CAP_DAC_OVERRIDE",
        "CAP_SETUID",
        "CAP_SETGID",
        "CAP_SYS_RAWIO",
    }
)
_OVERBROAD_RW_PATHS = frozenset({"/", "/etc", "/usr", "/bin", "/sbin", "/lib", "/root", "/boot", "/sys", "/proc"})


def _parse_systemd_unit(unit_text: str) -> dict[str, list[tuple[int, str, str]]]:
    """Parse systemd unit INI syntax preserving section, line numbers, and multi-value keys."""
    sections: dict[str, list[tuple[int, str, str]]] = {}
    current_section = ""
    raw_lines = unit_text.splitlines()
    i = 0
    while i < len(raw_lines):
        lineno = i + 1
        line = raw_lines[i].strip()
        # Handle trailing backslash line continuations
        while line.endswith("\\") and i + 1 < len(raw_lines):
            i += 1
            line = line[:-1].rstrip() + " " + raw_lines[i].strip()
        i += 1
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1].strip()
            sections.setdefault(current_section, [])
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            sections.setdefault(current_section, []).append((lineno, k.strip(), v.strip()))
    return sections


def _parse_env_assignments(env_val: str) -> list[tuple[str, str]]:
    """Split systemd `Environment=` value (supporting quoted/space-separated K=V pairs)."""
    out: list[tuple[str, str]] = []
    # Match quoted "KEY=VALUE" or unquoted KEY=VALUE
    for m in re.finditer(r'"([^"=]+)=([^"]*)"|\'([^\'=]+)=([^\']*)\'|([^\s=]+)=([^\s"\']+)', env_val):
        if m.group(1) is not None:
            out.append((m.group(1), m.group(2)))
        elif m.group(3) is not None:
            out.append((m.group(3), m.group(4)))
        elif m.group(5) is not None:
            out.append((m.group(5), m.group(6)))
    return out


def audit_systemd_unit(
    unit_text: str,
    *,
    unit_name: str = "service.unit",
    is_user_unit: bool | None = None,
) -> dict[str, Any]:
    """Parse and defensively score a systemd `.service` unit file with concrete drop-in patches."""
    if not isinstance(unit_text, str) or not unit_text.strip():
        return build_sarif_like_report(
            audit_type="systemd_unit",
            target=unit_name,
            findings=[],
            scope_verified=True,
            ok=False,
            error="Empty systemd unit text",
        )

    sections = _parse_systemd_unit(unit_text)
    service_entries = sections.get("Service", [])
    socket_entries = sections.get("Socket", [])
    install_entries = sections.get("Install", [])

    def get_values(entries: list[tuple[int, str, str]], key: str) -> list[tuple[int, str]]:
        return [(ln, v) for ln, k, v in entries if k == key]

    def last_value(entries: list[tuple[int, str, str]], key: str) -> tuple[int | None, str | None]:
        vals = get_values(entries, key)
        return vals[-1] if vals else (None, None)

    if is_user_unit is None:
        wanted_by = " ".join(v for _, v in get_values(install_entries, "WantedBy"))
        user_vals = get_values(service_entries, "User")
        is_user_unit = ("default.target" in wanted_by) and (len(user_vals) == 0)

    findings: list[dict[str, Any]] = []
    drop_in_lines: list[str] = ["[Service]"]

    # 1. Wildcard bind check (0.0.0.0 / :: vs 127.0.0.1 / Tailscale)
    bind_entries = (
        get_values(service_entries, "ExecStart")
        + get_values(service_entries, "ExecStartPre")
        + get_values(service_entries, "Environment")
        + get_values(service_entries, "BindAddress")
        + get_values(socket_entries, "ListenStream")
    )
    wildcard_hit = False
    for ln, val in bind_entries:
        if _WILDCARD_BIND_RE.search(val):
            wildcard_hit = True
            findings.append(
                _make_finding(
                    rule_id="SYS-001",
                    rule_name="WILDCARD_NETWORK_BIND",
                    severity="HIGH",
                    cwe="CWE-668",
                    artifact=unit_name,
                    line=ln,
                    message="Service binds to a wildcard interface (`0.0.0.0` / `::`), exposing the port on all interfaces.",
                    remediation="Bind explicitly to loopback (`127.0.0.1`) or your dedicated Tailscale IP (`100.x.y.z`).",
                    remediation_patch="Environment=\"PUBLIC_HOST=127.0.0.1\"\n# Or in ExecStart: --host 127.0.0.1",
                )
            )
            drop_in_lines.append('Environment="PUBLIC_HOST=127.0.0.1"')
            break

    # 2. User=root or missing non-root user
    user_ln, user_val = last_value(service_entries, "User")
    _, dyn_user = last_value(service_entries, "DynamicUser")
    has_dyn_user = (dyn_user or "").lower() in ("yes", "true", "1")
    if user_val is not None and user_val.lower() in ("root", "0"):
        findings.append(
            _make_finding(
                rule_id="SYS-002",
                rule_name="RUNS_AS_ROOT",
                severity="CRITICAL",
                cwe="CWE-250",
                artifact=unit_name,
                line=user_ln,
                message="Service explicitly runs as `User=root`.",
                remediation="Run under a dedicated unprivileged service user or `DynamicUser=yes`.",
                remediation_patch="User=homelab-svc\nGroup=homelab-svc",
                snippet=f"User={user_val}",
            )
        )
        drop_in_lines.extend(["User=homelab-svc", "Group=homelab-svc"])
    elif user_val is None and not has_dyn_user and not is_user_unit:
        findings.append(
            _make_finding(
                rule_id="SYS-002",
                rule_name="MISSING_NONROOT_USER",
                severity="HIGH",
                cwe="CWE-250",
                artifact=unit_name,
                message="System unit omits `User=` (defaults to `root` in system scope) and does not set `DynamicUser=yes`.",
                remediation="Explicitly set an unprivileged `User=` or `DynamicUser=yes`.",
                remediation_patch="User=homelab-svc\nGroup=homelab-svc",
            )
        )
        drop_in_lines.extend(["User=homelab-svc", "Group=homelab-svc"])

    # 3. NoNewPrivileges=yes
    nnp_ln, nnp_val = last_value(service_entries, "NoNewPrivileges")
    if (nnp_val or "").lower() not in ("yes", "true", "1"):
        findings.append(
            _make_finding(
                rule_id="SYS-003",
                rule_name="MISSING_NO_NEW_PRIVILEGES",
                severity="HIGH",
                cwe="CWE-269",
                artifact=unit_name,
                line=nnp_ln,
                message="Unit does not enforce `NoNewPrivileges=yes`, allowing setuid/file-capability privilege escalation.",
                remediation="Add `NoNewPrivileges=yes` under `[Service]`.",
                remediation_patch="NoNewPrivileges=yes",
            )
        )
        drop_in_lines.append("NoNewPrivileges=yes")

    # 4. ProtectSystem=strict (or full)
    ps_ln, ps_val = last_value(service_entries, "ProtectSystem")
    ps_norm = (ps_val or "").lower()
    if ps_norm not in ("strict", "full"):
        sev = "LOW" if ps_norm in ("yes", "true", "1") else "HIGH"
        findings.append(
            _make_finding(
                rule_id="SYS-004",
                rule_name="WEAK_OR_MISSING_PROTECT_SYSTEM",
                severity=sev,
                cwe="CWE-732",
                artifact=unit_name,
                line=ps_ln,
                message=f"`ProtectSystem` is {ps_val!r}; mount the filesystem read-only with `ProtectSystem=strict`.",
                remediation="Set `ProtectSystem=strict` and explicitly whitelist mutable directories with `ReadWritePaths=`.",
                remediation_patch="ProtectSystem=strict\nReadWritePaths=/var/lib/homelab-svc",
            )
        )
        drop_in_lines.append("ProtectSystem=strict")

    # 5. PrivateTmp=yes
    pt_ln, pt_val = last_value(service_entries, "PrivateTmp")
    if (pt_val or "").lower() not in ("yes", "true", "1"):
        findings.append(
            _make_finding(
                rule_id="SYS-005",
                rule_name="MISSING_PRIVATE_TMP",
                severity="MEDIUM",
                cwe="CWE-377",
                artifact=unit_name,
                line=pt_ln,
                message="Unit does not isolate `/tmp` and `/var/tmp` via `PrivateTmp=yes`.",
                remediation="Add `PrivateTmp=yes` under `[Service]`.",
                remediation_patch="PrivateTmp=yes",
            )
        )
        drop_in_lines.append("PrivateTmp=yes")

    # 6. ProtectHome=yes / read-only / tmpfs
    ph_ln, ph_val = last_value(service_entries, "ProtectHome")
    if (ph_val or "").lower() not in ("yes", "true", "1", "read-only", "tmpfs"):
        findings.append(
            _make_finding(
                rule_id="SYS-006",
                rule_name="MISSING_PROTECT_HOME",
                severity="MEDIUM",
                cwe="CWE-732",
                artifact=unit_name,
                line=ph_ln,
                message="Unit does not restrict access to `/home` and `/root` (`ProtectHome` missing or disabled).",
                remediation="Set `ProtectHome=yes` (or `ProtectHome=read-only` if models/scripts live under `/home`).",
                remediation_patch="ProtectHome=yes",
            )
        )
        drop_in_lines.append("ProtectHome=yes")

    # 7. CapabilityBoundingSet=
    cap_entries = get_values(service_entries, "CapabilityBoundingSet")
    if not cap_entries:
        findings.append(
            _make_finding(
                rule_id="SYS-007",
                rule_name="MISSING_CAPABILITY_BOUNDING_SET",
                severity="MEDIUM",
                cwe="CWE-250",
                artifact=unit_name,
                message="Unit omits `CapabilityBoundingSet=`, retaining default Linux capabilities.",
                remediation="Drop all unneeded capabilities by setting an empty `CapabilityBoundingSet=`.",
                remediation_patch="CapabilityBoundingSet=\nAmbientCapabilities=",
            )
        )
        drop_in_lines.extend(["CapabilityBoundingSet=", "AmbientCapabilities="])
    else:
        # Check the final effective CapabilityBoundingSet entry
        cap_ln, cap_val = cap_entries[-1]
        tokens = [t.strip().upper() for t in cap_val.split() if t.strip()]
        bad_caps = [t for t in tokens if not t.startswith("~") and t in _DANGEROUS_CAPS]
        if bad_caps:
            findings.append(
                _make_finding(
                    rule_id="SYS-007",
                    rule_name="DANGEROUS_CAPABILITY_BOUNDING_SET",
                    severity="HIGH",
                    cwe="CWE-250",
                    artifact=unit_name,
                    line=cap_ln,
                    message=f"Unit grants high-privilege Linux capabilities: {', '.join(bad_caps)}.",
                    remediation="Drop unneeded capabilities with `CapabilityBoundingSet=`.",
                    remediation_patch="CapabilityBoundingSet=\nAmbientCapabilities=",
                    snippet=f"CapabilityBoundingSet={cap_val}",
                )
            )
            drop_in_lines.append("CapabilityBoundingSet=")

    # 8. ReadWritePaths= scoping audit
    rw_entries = get_values(service_entries, "ReadWritePaths")
    rw_paths: list[str] = []
    for ln, val in rw_entries:
        for p in val.split():
            p_clean = p.lstrip("-+").rstrip("/") or "/"
            rw_paths.append(p_clean)
            if p_clean in _OVERBROAD_RW_PATHS:
                findings.append(
                    _make_finding(
                        rule_id="SYS-008",
                        rule_name="OVERBROAD_READ_WRITE_PATHS",
                        severity="HIGH",
                        cwe="CWE-732",
                        artifact=unit_name,
                        line=ln,
                        message=f"`ReadWritePaths` grants write access to sensitive system directory `{p_clean}`.",
                        remediation="Restrict `ReadWritePaths=` strictly to the service's own state/log directory.",
                        remediation_patch="ReadWritePaths=/var/lib/homelab-svc /var/log/homelab-svc",
                        snippet=f"ReadWritePaths={val}",
                    )
                )
                drop_in_lines.append("ReadWritePaths=/var/lib/homelab-svc")

    # 9. Plaintext secrets in Environment= or ExecStart=
    for ln, env_val in get_values(service_entries, "Environment"):
        for k, v in _parse_env_assignments(env_val):
            if _UNIT_SAFE_KEY_SUFFIX_RE.search(k):
                continue
            if _UNIT_SECRET_KEY_RE.match(k) and len(v) >= 6 and not v.startswith(("/", "./", "${", "%")):
                findings.append(
                    _make_finding(
                        rule_id="SYS-009",
                        rule_name="PLAINTEXT_SECRET_IN_UNIT",
                        severity="CRITICAL",
                        cwe="CWE-798",
                        artifact=unit_name,
                        line=ln,
                        message=f"Plaintext secret assigned inline in systemd `Environment=` for `{k}` (unit files are often world-readable).",
                        remediation="Move secrets into `LoadCredential=` or a `chmod 0600` `EnvironmentFile=` outside git/unit files.",
                        remediation_patch=f"LoadCredential={k.lower()}:/etc/credstore/{unit_name}.{k.lower()}\n# Or: EnvironmentFile=/run/secrets/{unit_name}.env",
                        snippet=f"Environment={k}=<REDACTED>",
                    )
                )
                drop_in_lines.append(f"LoadCredential={k.lower()}:/etc/credstore/{unit_name}.key")

    for ln, exec_val in get_values(service_entries, "ExecStart"):
        if _INLINE_CLI_KEY_RE.search(exec_val):
            findings.append(
                _make_finding(
                    rule_id="SYS-009",
                    rule_name="PLAINTEXT_SECRET_IN_EXECSTART",
                    severity="CRITICAL",
                    cwe="CWE-798",
                    artifact=unit_name,
                    line=ln,
                    message="Inline secret/token passed directly on `ExecStart=` command line (visible in `ps aux` / `/proc/<pid>/cmdline`).",
                    remediation="Pass secrets via `--api-key-file` pointing to a `0600` file or systemd `LoadCredential=`.",
                    remediation_patch="ExecStart=/path/to/server --api-key-file %d/api_key\nLoadCredential=api_key:/etc/credstore/exocore_token",
                )
            )

    drop_in_override = "\n".join(dict.fromkeys(drop_in_lines)) if len(drop_in_lines) > 1 else ""

    return build_sarif_like_report(
        audit_type="systemd_unit",
        target=unit_name,
        findings=findings,
        scope_verified=True,
        metadata={
            "is_user_unit": is_user_unit,
            "hardening_controls": {
                "wildcard_bind_detected": wildcard_hit,
                "user": user_val or ("<user-unit>" if is_user_unit else ("<DynamicUser>" if has_dyn_user else "<default-root>")),
                "no_new_privileges": nnp_val,
                "protect_system": ps_val,
                "private_tmp": pt_val,
                "protect_home": ph_val,
                "capability_bounding_set": cap_entries[-1][1] if cap_entries else None,
                "read_write_paths": rw_paths,
            },
            "drop_in_override": drop_in_override,
        },
    )


# ---------------------------------------------------------------------------
# 4. Python AST + Web Config Static Security Analyzer (SAST)
# ---------------------------------------------------------------------------
_PROVIDER_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/Anthropic-style key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub personal access token", re.compile(r"\b(?:[g]hp_[A-Za-z0-9]{30,}|[g]ithub_pat_[A-Za-z0-9_]{30,})\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Tailscale auth key", re.compile(r"\btskey-(?:auth|api|client)-[A-Za-z0-9-]{12,}\b")),
    ("PEM private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
)
_GENERIC_SECRET_ASSIGN_RE = re.compile(
    r"""(?P<key>[A-Za-z_][A-Za-z0-9_.-]*(?:api[_-]?key|secret(?:[_-]?key)?|password|passwd|access[_-]?token|auth[_-]?token|bearer[_-]?token|private[_-]?key|client[_-]?secret|signing[_-]?key))\s*[:=]\s*['"](?P<val>[^'"]{10,})['"]""",
    re.IGNORECASE,
)
_SAFE_PLACEHOLDER_RE = re.compile(
    r"(?:\b(?:example|placeholder|dummy|changeme|sample|redacted|fake|mock|not-a-secret|replace[-_]?me)\b|^your[_-]|^<[^>]+>$|\$\{)",
    re.IGNORECASE,
)
_SQL_KW_RE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|REPLACE|UNION|CREATE)\b", re.IGNORECASE)
_SECRET_VAR_RE = re.compile(
    r"(?:^|_)(?:token|api_?key|secret|password|passwd|pwd|signature|sig|digest|hmac|mac|bearer|auth_?header|expected_?key|provided_?key|session_?key|csrf)(?:$|_)",
    re.IGNORECASE,
)
_AUTH_CONTEXT_RE = re.compile(
    r"(?:auth|pass|pwd|token|secret|key|session|sig|hmac|login|cred|csrf|bearer|verify)",
    re.IGNORECASE,
)
_HOST_VAR_RE = re.compile(r"(?:^|_)(?:host|serve_host|bind_host|listen_host|bind_address|public_host|listen_addr)$", re.IGNORECASE)
_WILDCARD_HOST_LITERALS = frozenset({"0.0.0.0", "::", "[::]"})
_FILE_IO_CALL_NAMES = frozenset(
    {"open", "read_text", "read_bytes", "write_text", "write_bytes", "send_file", "FileResponse", "unlink", "rmtree", "remove"}
)
_OUTBOUND_HTTP_FUNCS = frozenset(
    {
        "urllib.request.urlopen",
        "urllib.request.Request",
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.delete",
        "requests.patch",
        "requests.head",
        "requests.request",
        "httpx.get",
        "httpx.post",
        "httpx.put",
        "httpx.delete",
        "httpx.patch",
        "httpx.request",
        "http.client.HTTPConnection",
        "http.client.HTTPSConnection",
    }
)
_SCOPE_GUARD_NAMES = frozenset(
    {"scope_guard", "check_scope", "validate_url", "is_allowed_host", "is_allowed_url", "ip_address", "ip_network"}
)


def _collect_import_map(tree: ast.AST) -> dict[str, str]:
    """Map local imported aliases to their canonical dotted module/symbol names."""
    imap: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imap[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imap[local] = f"{mod}.{alias.name}" if mod else alias.name
    return imap


def _resolve_call_name(fn: ast.AST, imap: dict[str, str]) -> str:
    """Resolve `ast.Call.func` into a canonical dotted name using the import map."""
    parts: list[str] = []
    cur: ast.AST = fn
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        base = imap.get(cur.id, cur.id)
        parts.append(base)
        parts.reverse()
        return ".".join(parts)
    if parts:
        parts.reverse()
        return ".".join(parts)
    return ""


def _is_dynamic_string_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return True
    return False


def _extract_string_constants(node: ast.AST) -> str:
    return " ".join(c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str))


def _expr_contains_secret_identifier(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and _SECRET_VAR_RE.search(sub.id):
            return True
        if isinstance(sub, ast.Attribute) and _SECRET_VAR_RE.search(sub.attr):
            return True
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
            if _SECRET_VAR_RE.search(sub.slice.value):
                return True
    return False


def _is_trivial_emptiness_operand(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        if node.value in (None, "", b"", True, False, 0):
            return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "type", "bool"):
        return True
    return False


def _scan_hardcoded_secrets_text(text: str, filename: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    seen_lines: set[int] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _SAFE_PLACEHOLDER_RE.search(line):
            continue
        matched_provider = False
        for label, rx in _PROVIDER_SECRET_PATTERNS:
            if rx.search(line):
                seen_lines.add(lineno)
                matched_provider = True
                findings.append(
                    _make_finding(
                        rule_id="SAST-006",
                        rule_name="HARDCODED_SECRET_LITERAL",
                        severity="HIGH",
                        cwe="CWE-798",
                        artifact=filename,
                        line=lineno,
                        message=f"Detected hardcoded {label} in source/config.",
                        remediation="Remove secret from source, rotate the credential, and load via environment variable or `0600` credential file.",
                        remediation_patch='api_key = os.environ["API_KEY"]  # or Path(os.environ["API_KEY_FILE"]).read_text().strip()',
                        snippet=f"Line {lineno}: <REDACTED_SECRET>",
                    )
                )
                break
        if matched_provider:
            continue
        m = _GENERIC_SECRET_ASSIGN_RE.search(line)
        if m:
            key = m.group("key")
            val = m.group("val")
            if _UNIT_SAFE_KEY_SUFFIX_RE.search(key):
                continue
            # Ignore filesystem paths or URLs without embedded creds or regex patterns
            if val.startswith(("/", "./", "../", "http://", "https://", "^", "(?:")):
                continue
            if _SAFE_PLACEHOLDER_RE.search(val):
                continue
            if lineno not in seen_lines:
                seen_lines.add(lineno)
                findings.append(
                    _make_finding(
                        rule_id="SAST-006",
                        rule_name="HARDCODED_SECRET_LITERAL",
                        severity="HIGH",
                        cwe="CWE-798",
                        artifact=filename,
                        line=lineno,
                        message=f"Hardcoded credential literal assigned to `{key}`.",
                        remediation="Load credentials from environment variables or a `0600` secret file.",
                        remediation_patch=f'{key} = os.environ["{key.upper()}"]',
                        snippet=f"{key} = '<REDACTED>'",
                    )
                )
    return findings


def _audit_python_ast(source: str, filename: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    findings.extend(_scan_hardcoded_secrets_text(source, filename))

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        findings.append(
            _make_finding(
                rule_id="SAST-000",
                rule_name="PYTHON_SYNTAX_ERROR",
                severity="MEDIUM",
                cwe="CWE-703",
                artifact=filename,
                line=exc.lineno or 1,
                message=f"Could not parse Python AST: {exc.msg}",
                remediation="Fix the syntax error so static security analysis can complete.",
                remediation_patch="# Fix Python syntax error",
            )
        )
        return findings

    imap = _collect_import_map(tree)

    # Build parent/scope map so we can inspect enclosing function context cleanly
    scopes: list[tuple[str, ast.AST]] = [("<module>", tree)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append((node.name, node))

    # Helper to inspect a single scope (function or module top-level excluding nested defs)
    def direct_nodes(scope_node: ast.AST) -> list[ast.AST]:
        out: list[ast.AST] = []
        stack: list[ast.AST] = list(ast.iter_child_nodes(scope_node))
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            out.append(cur)
            stack.extend(ast.iter_child_nodes(cur))
        return out

    for scope_name, scope_node in scopes:
        nodes = direct_nodes(scope_node)

        # Precompute scope-level protective checks & tainted SQL vars
        scope_call_names: set[str] = set()
        scope_attr_names: set[str] = set()
        tainted_sql_vars: set[str] = set()
        has_file_io = False

        for n in nodes:
            if isinstance(n, ast.Call):
                cname = _resolve_call_name(n.func, imap)
                short = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
                scope_call_names.add(cname)
                scope_call_names.add(short)
                if short in _FILE_IO_CALL_NAMES:
                    has_file_io = True
            elif isinstance(n, ast.Attribute):
                scope_attr_names.add(n.attr)
            elif isinstance(n, ast.Assign) and _is_dynamic_string_expr(n.value):
                if _SQL_KW_RE.search(_extract_string_constants(n.value)):
                    for tgt in n.targets:
                        if isinstance(tgt, ast.Name):
                            tainted_sql_vars.add(tgt.id)
            elif isinstance(n, ast.AnnAssign) and n.value is not None and _is_dynamic_string_expr(n.value):
                if _SQL_KW_RE.search(_extract_string_constants(n.value)) and isinstance(n.target, ast.Name):
                    tainted_sql_vars.add(n.target.id)

        has_scope_guard = bool(scope_call_names & _SCOPE_GUARD_NAMES)
        has_path_containment = (
            ("resolve" in scope_call_names or "realpath" in scope_call_names or "abspath" in scope_call_names)
            and (
                "is_relative_to" in scope_call_names
                or "relative_to" in scope_call_names
                or "commonpath" in scope_call_names
            )
        )

        # Inspect nodes inside this scope
        for n in nodes:
            # --- Assignments to host variables with 0.0.0.0 / :: ---
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                val_node = n.value
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str) and val_node.value in _WILDCARD_HOST_LITERALS:
                    for tgt in targets:
                        tname = tgt.id if isinstance(tgt, ast.Name) else (tgt.attr if isinstance(tgt, ast.Attribute) else "")
                        if _HOST_VAR_RE.search(tname):
                            findings.append(
                                _make_finding(
                                    rule_id="SAST-007",
                                    rule_name="ACCIDENTAL_PUBLIC_WILDCARD_BIND",
                                    severity="MEDIUM",
                                    cwe="CWE-668",
                                    artifact=filename,
                                    line=n.lineno,
                                    message=f"Host variable `{tname}` is bound to wildcard `{val_node.value}`.",
                                    remediation="Bind to loopback (`127.0.0.1`) or explicit Tailscale IP (`100.x.y.z`).",
                                    remediation_patch=f'{tname} = "127.0.0.1"',
                                )
                            )

            # --- Path traversal via Path(base) / dynamic_var ---
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                is_dynamic_rhs = not isinstance(n.right, ast.Constant)
                lhs_looks_path = (
                    (isinstance(n.left, ast.Call) and _resolve_call_name(n.left.func, imap) in ("pathlib.Path", "Path"))
                    or (isinstance(n.left, ast.Name) and any(tok in n.left.id.lower() for tok in ("dir", "root", "base", "path", "folder")))
                )
                if is_dynamic_rhs and lhs_looks_path and has_file_io and not has_path_containment:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-009",
                            rule_name="PATH_TRAVERSAL_UNVALIDATED_JOIN",
                            severity="HIGH",
                            cwe="CWE-22",
                            artifact=filename,
                            line=n.lineno,
                            message="Dynamic path join with `/` without `.resolve().is_relative_to(base_dir)` containment check.",
                            remediation="Resolve both base and target paths and assert `target.is_relative_to(base)` before file access.",
                            remediation_patch=(
                                "base = Path(base_dir).resolve()\n"
                                "target = (base / filename).resolve()\n"
                                "if not target.is_relative_to(base):\n"
                                "    raise ValueError('Path traversal blocked')"
                            ),
                        )
                    )

            # --- Non-constant-time secret comparisons (`==` / `!=`) ---
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Eq, ast.NotEq)):
                left = n.left
                right = n.comparators[0]
                if not (_is_trivial_emptiness_operand(left) or _is_trivial_emptiness_operand(right)):
                    if _expr_contains_secret_identifier(left) or _expr_contains_secret_identifier(right):
                        findings.append(
                            _make_finding(
                                rule_id="SAST-005",
                                rule_name="NON_CONSTANT_TIME_SECRET_COMPARE",
                                severity="HIGH",
                                cwe="CWE-208",
                                artifact=filename,
                                line=n.lineno,
                                message="Secret/token/signature compared using `==`/`!=`, vulnerable to timing side-channel leaks.",
                                remediation="Use `hmac.compare_digest(a, b)` for constant-time secret comparison.",
                                remediation_patch="if not hmac.compare_digest(provided_token, expected_token):",
                            )
                        )

            if not isinstance(n, ast.Call):
                continue

            cname = _resolve_call_name(n.func, imap)
            short = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")

            # 1. Unsafe Deserialization (pickle, marshal, dill, yaml.load without SafeLoader)
            if cname in (
                "pickle.loads",
                "pickle.load",
                "_pickle.loads",
                "_pickle.load",
                "cPickle.loads",
                "cPickle.load",
                "marshal.loads",
                "marshal.load",
                "dill.loads",
                "dill.load",
                "cloudpickle.loads",
                "shelve.open",
            ):
                findings.append(
                    _make_finding(
                        rule_id="SAST-001",
                        rule_name="UNSAFE_DESERIALIZATION",
                        severity="HIGH",
                        cwe="CWE-502",
                        artifact=filename,
                        line=n.lineno,
                        message=f"Unsafe deserialization via `{cname}()` allows arbitrary code execution on untrusted input.",
                        remediation="Use `json.loads()` or a strict schema-validated format instead of pickle/marshal.",
                        remediation_patch="data = json.loads(raw_payload)",
                    )
                )

            if cname in ("yaml.load", "yaml.unsafe_load", "yaml.full_load"):
                has_safe_loader = False
                if cname == "yaml.load":
                    for kw in n.keywords:
                        if kw.arg == "Loader":
                            loader_name = _resolve_call_name(kw.value, imap)
                            if any(tok in loader_name for tok in ("SafeLoader", "CSafeLoader", "BaseLoader")):
                                has_safe_loader = True
                    if len(n.args) >= 2:
                        loader_name = _resolve_call_name(n.args[1], imap)
                        if any(tok in loader_name for tok in ("SafeLoader", "CSafeLoader", "BaseLoader")):
                            has_safe_loader = True
                if not has_safe_loader:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-001",
                            rule_name="UNSAFE_YAML_LOAD",
                            severity="HIGH",
                            cwe="CWE-502",
                            artifact=filename,
                            line=n.lineno,
                            message=f"`{cname}()` without `SafeLoader` allows arbitrary Python object instantiation.",
                            remediation="Replace with `yaml.safe_load(...)` or pass `Loader=yaml.SafeLoader`.",
                            remediation_patch="cfg = yaml.safe_load(raw_yaml)",
                        )
                    )

            # 2. Subprocess shell=True with non-literal commands
            if cname in (
                "subprocess.run",
                "subprocess.Popen",
                "subprocess.call",
                "subprocess.check_output",
                "subprocess.check_call",
                "os.system",
                "os.popen",
                "asyncio.create_subprocess_shell",
            ):
                shell_true = cname in ("os.system", "os.popen", "asyncio.create_subprocess_shell") or any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in n.keywords
                )
                cmd_node = n.args[0] if n.args else next((kw.value for kw in n.keywords if kw.arg == "args"), None)
                is_literal_cmd = isinstance(cmd_node, ast.Constant) and isinstance(cmd_node.value, (str, bytes))
                if shell_true and cmd_node is not None and not is_literal_cmd:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-002",
                            rule_name="COMMAND_INJECTION_SHELL_TRUE",
                            severity="CRITICAL",
                            cwe="CWE-78",
                            artifact=filename,
                            line=n.lineno,
                            message=f"`{cname}()` executes a dynamic command via shell (`shell=True`), risking command injection.",
                            remediation="Pass an argument list with `shell=False` and validate inputs against an allowlist.",
                            remediation_patch='subprocess.run(["cmd", arg], shell=False, check=True)',
                        )
                    )

            # 3. SQL injection in .execute() / .executemany() / .executescript()
            if short in ("execute", "executemany", "executescript") and n.args:
                arg0 = n.args[0]
                sql_dynamic = (
                    _is_dynamic_string_expr(arg0) and _SQL_KW_RE.search(_extract_string_constants(arg0))
                ) or (isinstance(arg0, ast.Name) and arg0.id in tainted_sql_vars)
                if sql_dynamic:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-003",
                            rule_name="SQL_INJECTION_DYNAMIC_EXECUTE",
                            severity="CRITICAL",
                            cwe="CWE-89",
                            artifact=filename,
                            line=n.lineno,
                            message=f"Dynamic SQL string passed to `.{short}()`; vulnerable to SQL injection.",
                            remediation="Use parameterized SQL queries with bind placeholders (`?` or `%s`).",
                            remediation_patch='cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))',
                        )
                    )

            # 4. Weak hashes (md5 / sha1) for auth/tokens/passwords
            is_weak_hash = False
            weak_algo = ""
            if cname in ("hashlib.md5", "hashlib.sha1"):
                is_weak_hash = True
                weak_algo = cname.split(".")[-1]
            elif cname == "hashlib.new" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                if n.args[0].value.lower() in ("md5", "sha1", "sha-1"):
                    is_weak_hash = True
                    weak_algo = n.args[0].value.lower()
            elif cname == "hmac.new":
                dm = next((kw.value for kw in n.keywords if kw.arg == "digestmod"), n.args[2] if len(n.args) >= 3 else None)
                if dm is not None:
                    dm_txt = _resolve_call_name(dm, imap) if not isinstance(dm, ast.Constant) else str(dm.value)
                    if dm_txt.lower().endswith(("md5", "sha1")):
                        is_weak_hash = True
                        weak_algo = f"hmac-{dm_txt.lower()}"

            if is_weak_hash:
                used_for_sec_false = any(
                    kw.arg == "usedforsecurity" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                    for kw in n.keywords
                )
                if not used_for_sec_false:
                    arg_dump = ast.dump(n)
                    in_auth_ctx = bool(_AUTH_CONTEXT_RE.search(scope_name) or _AUTH_CONTEXT_RE.search(arg_dump))
                    findings.append(
                        _make_finding(
                            rule_id="SAST-004",
                            rule_name="WEAK_HASH_ALGORITHM",
                            severity="HIGH" if in_auth_ctx else "MEDIUM",
                            cwe="CWE-328",
                            artifact=filename,
                            line=n.lineno,
                            message=f"Weak hash algorithm `{weak_algo}` used without `usedforsecurity=False`.",
                            remediation="Use `hashlib.sha256` for integrity/tokens, or `hashlib.scrypt`/`pbkdf2_hmac('sha256', ...)` for passwords.",
                            remediation_patch='hashlib.sha256(token.encode("utf-8")).hexdigest()',
                        )
                    )

            # 5. Accidental 0.0.0.0 / :: public bind in server calls
            for kw in n.keywords:
                if kw.arg and _HOST_VAR_RE.search(kw.arg):
                    if isinstance(kw.value, ast.Constant) and kw.value.value in _WILDCARD_HOST_LITERALS:
                        findings.append(
                            _make_finding(
                                rule_id="SAST-007",
                                rule_name="ACCIDENTAL_PUBLIC_WILDCARD_BIND",
                                severity="MEDIUM",
                                cwe="CWE-668",
                                artifact=filename,
                                line=n.lineno,
                                message=f"`{cname or short}(..., {kw.arg}={kw.value.value!r})` exposes service on all interfaces.",
                                remediation="Bind explicitly to `127.0.0.1` or your Tailscale IP.",
                                remediation_patch=f'{cname or short}(..., {kw.arg}="127.0.0.1")',
                            )
                        )
            if short in ("bind", "HTTPServer", "ThreadingHTTPServer", "TCPServer") and n.args:
                arg0 = n.args[0]
                if (
                    isinstance(arg0, ast.Tuple)
                    and len(arg0.elts) >= 1
                    and isinstance(arg0.elts[0], ast.Constant)
                    and arg0.elts[0].value in _WILDCARD_HOST_LITERALS
                ):
                    findings.append(
                        _make_finding(
                            rule_id="SAST-007",
                            rule_name="ACCIDENTAL_PUBLIC_WILDCARD_BIND",
                            severity="MEDIUM",
                            cwe="CWE-668",
                            artifact=filename,
                            line=n.lineno,
                            message=f"Socket/server `{short}(({arg0.elts[0].value!r}, ...))` binds on all network interfaces.",
                            remediation="Bind strictly to `('127.0.0.1', port)` or a specific Tailscale interface IP.",
                            remediation_patch=f'{short}(("127.0.0.1", port), ...)',
                        )
                    )

            # 6. SSRF risk patterns (dynamic outbound HTTP request without scope guard)
            if cname in _OUTBOUND_HTTP_FUNCS:
                target_arg = n.args[0] if n.args else next((kw.value for kw in n.keywords if kw.arg in ("url", "host")), None)
                is_const_url = isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str)
                if target_arg is not None and not is_const_url and not has_scope_guard:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-008",
                            rule_name="SSRF_UNVALIDATED_OUTBOUND_REQUEST",
                            severity="HIGH",
                            cwe="CWE-918",
                            artifact=filename,
                            line=n.lineno,
                            message=f"Outbound request via `{cname}()` uses a dynamic URL/host with no allowlist `scope_guard()` in `{scope_name}`.",
                            remediation="Validate target URLs through `scope_guard(url)` (or an explicit host/IP allowlist) before issuing outbound requests.",
                            remediation_patch="decision = scope_guard(url)\n# Connect strictly to decision['pinned_ip']",
                        )
                    )
                # TLS verification disabled (`verify=False`)
                for kw in n.keywords:
                    if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        findings.append(
                            _make_finding(
                                rule_id="SAST-010",
                                rule_name="TLS_VERIFICATION_DISABLED",
                                severity="HIGH",
                                cwe="CWE-295",
                                artifact=filename,
                                line=n.lineno,
                                message=f"`{cname}(..., verify=False)` disables TLS certificate validation.",
                                remediation="Enable TLS verification (`verify=True`) or pass your homelab CA bundle path.",
                                remediation_patch="verify='/etc/ssl/certs/homelab-ca.pem'",
                            )
                        )

            # 7. Path traversal (`os.path.join` with dynamic segment and no `.resolve().is_relative_to()`)
            if cname in ("os.path.join", "posixpath.join", "ntpath.join") and len(n.args) >= 2:
                has_dynamic_segment = any(not isinstance(a, ast.Constant) for a in n.args[1:])
                if has_dynamic_segment and not has_path_containment:
                    findings.append(
                        _make_finding(
                            rule_id="SAST-009",
                            rule_name="PATH_TRAVERSAL_UNVALIDATED_JOIN",
                            severity="HIGH",
                            cwe="CWE-22",
                            artifact=filename,
                            line=n.lineno,
                            message="`os.path.join()` combines a dynamic path segment without `.resolve().is_relative_to()` containment verification.",
                            remediation="Resolve the joined path with `Path(...).resolve()` and verify `target.is_relative_to(base.resolve())`.",
                            remediation_patch=(
                                "base = Path(base_dir).resolve()\n"
                                "target = (base / filename).resolve()\n"
                                "if not target.is_relative_to(base):\n"
                                "    raise ValueError('Path traversal blocked')"
                            ),
                        )
                    )

    return findings


_WEB_CONFIG_EXTS = frozenset({".json", ".yaml", ".yml", ".toml", ".conf", ".nginx", ".env", ".js", ".ts", ".mjs"})
_WEB_WILDCARD_BIND_RE = re.compile(
    r"""(?:["']?(?:host|bind|listen|address|hostname)["']?\s*[:=]\s*["']?(?:0\.0\.0\.0|\[::\])["']?|\blisten\s+0\.0\.0\.0:\d+)""",
    re.IGNORECASE,
)
_WEB_TLS_OFF_RE = re.compile(
    r"""(?:["']?rejectUnauthorized["']?\s*:\s*false|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]?0['"]?|proxy_ssl_verify\s+off)""",
    re.IGNORECASE,
)


def _audit_web_config_text(text: str, filename: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    findings.extend(_scan_hardcoded_secrets_text(text, filename))

    has_acao_star = False
    has_acac_true = False
    acao_line = 1

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        if _WEB_WILDCARD_BIND_RE.search(line):
            findings.append(
                _make_finding(
                    rule_id="SAST-007",
                    rule_name="ACCIDENTAL_PUBLIC_WILDCARD_BIND",
                    severity="MEDIUM",
                    cwe="CWE-668",
                    artifact=filename,
                    line=lineno,
                    message="Web/server config binds to wildcard `0.0.0.0` / `[::]`.",
                    remediation="Bind strictly to `127.0.0.1` or your Tailscale IP.",
                    remediation_patch='host: "127.0.0.1"',
                )
            )
        if _WEB_TLS_OFF_RE.search(line):
            findings.append(
                _make_finding(
                    rule_id="SAST-010",
                    rule_name="TLS_VERIFICATION_DISABLED",
                    severity="HIGH",
                    cwe="CWE-295",
                    artifact=filename,
                    line=lineno,
                    message="TLS certificate verification is explicitly disabled in config/JS.",
                    remediation="Enable TLS verification and configure your trusted local CA if using private certs.",
                    remediation_patch="rejectUnauthorized: true",
                )
            )
        if re.search(r"Access-Control-Allow-Origin['\"]?\s*[:=\s]+['\"]?\*['\"]?", line, re.IGNORECASE):
            has_acao_star = True
            acao_line = lineno
        if re.search(r"Access-Control-Allow-Credentials['\"]?\s*[:=\s]+['\"]?true['\"]?", line, re.IGNORECASE):
            has_acac_true = True

    if has_acao_star and has_acac_true:
        findings.append(
            _make_finding(
                rule_id="SAST-011",
                rule_name="CONFIG_CORS_WILDCARD_WITH_CREDENTIALS",
                severity="CRITICAL",
                cwe="CWE-942",
                artifact=filename,
                line=acao_line,
                message="Web config pairs `Access-Control-Allow-Origin: *` with `Access-Control-Allow-Credentials: true`.",
                remediation="Restrict `Access-Control-Allow-Origin` to explicit trusted origins.",
                remediation_patch='Access-Control-Allow-Origin: "http://127.0.0.1:3000"',
            )
        )
    return findings


_SENSITIVE_SAST_SYSTEM_PATHS: tuple[Path, ...] = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/proc"),
    Path("/sys"),
    Path("/dev"),
    Path("/root"),
    Path("/var/run"),
    Path("/private/var/run"),
    Path("/run"),
    Path("/var/db"),
    Path("/private/var/db"),
    Path("/System"),
    Path("/Library/Keychains"),
)


def _is_sensitive_system_path(candidate: Path) -> bool:
    """Return True if candidate is `/` or resides inside a sensitive system/credential directory."""
    home = Path.home()
    blocked_roots = list(_SENSITIVE_SAST_SYSTEM_PATHS) + [
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".kube",
        home / ".netrc",
    ]
    resolved = candidate.resolve()
    checks = [resolved]
    if candidate.is_absolute():
        checks.append(candidate)
    for target in checks:
        if target == Path("/"):
            return True
        for blk in blocked_roots:
            for bv in (blk, blk.resolve()):
                if target == bv or target.is_relative_to(bv):
                    return True
    return False


def _looks_like_filesystem_path(value: str | Path) -> bool:
    """Distinguish a filesystem path string/Path from an inline source-code snippet."""
    if isinstance(value, Path):
        return True
    if not isinstance(value, str):
        return False
    if "\n" in value or "\r" in value or len(value) > 512:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    if "\x00" in stripped:
        return True
    try:
        if Path(stripped).exists() or Path(stripped).expanduser().exists():
            return True
    except OSError:
        return False
    norm = stripped.replace("\\", "/")
    has_code_syntax = any(ch in stripped for ch in ("=", "(", ")", ";", "{", "}"))
    if not has_code_syntax:
        if ".." in norm.split("/"):
            return True
        if norm.startswith(("/", "~/", "./", "../")):
            return True
    return False


def _check_sast_path_security(value: str | Path) -> str | None:
    """Block path traversal ('..') and sensitive system directories in `audit_code_sast`."""
    if not _looks_like_filesystem_path(value):
        return None
    raw_str = str(value).strip()
    if "\x00" in raw_str:
        return "SecurityError: path traversal or disallowed system path blocked"
    norm = raw_str.replace("\\", "/")
    if ".." in Path(raw_str).parts or ".." in norm.split("/"):
        return "SecurityError: path traversal or disallowed system path blocked"
    expanded = Path(raw_str).expanduser()
    if _is_sensitive_system_path(expanded):
        return "SecurityError: path traversal or disallowed system path blocked"
    return None


def _looks_like_existing_path(value: str | Path) -> Path | None:
    if isinstance(value, Path):
        return value
    if not isinstance(value, str):
        return None
    if not value.strip() or "\n" in value or "\r" in value or len(value) > 512 or "\x00" in value:
        return None
    try:
        p = Path(value).expanduser()
        return p if p.exists() else None
    except OSError:
        return None


def audit_code_sast(
    directory_or_text: str | Path,
    *,
    filename: str = "<memory>.py",
    exclude_dirs: tuple[str, ...] = (".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", "repos"),
) -> dict[str, Any]:
    """Static defensive security analyzer for Python AST and web configuration files/text."""
    findings: list[dict[str, Any]] = []
    files_scanned = 0

    block_reason = _check_sast_path_security(directory_or_text)
    if block_reason is not None:
        return build_sarif_like_report(
            audit_type="code_sast",
            target=str(directory_or_text),
            findings=[],
            scope_verified=False,
            ok=False,
            error=block_reason,
        )

    path_obj = _looks_like_existing_path(directory_or_text)
    if path_obj is not None:
        if not path_obj.exists():
            return build_sarif_like_report(
                audit_type="code_sast",
                target=str(path_obj),
                findings=[],
                scope_verified=True,
                ok=False,
                error=f"Path does not exist: {path_obj}",
            )
        root_resolved = path_obj.resolve()
        if path_obj.is_file():
            files = [root_resolved]
            target_label = str(path_obj)
        else:
            files = []
            for p in sorted(path_obj.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                resolved_p = p.resolve()
                if not resolved_p.is_relative_to(root_resolved) or _is_sensitive_system_path(resolved_p):
                    continue
                rel_parts = resolved_p.relative_to(root_resolved).parts
                if any(ex in rel_parts for ex in exclude_dirs):
                    continue
                if resolved_p.suffix.lower() == ".py" or resolved_p.suffix.lower() in _WEB_CONFIG_EXTS or resolved_p.name.startswith("Dockerfile"):
                    files.append(resolved_p)
            target_label = str(path_obj)

        for fpath in files:
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            files_scanned += 1
            if fpath.suffix.lower() == ".py":
                findings.extend(_audit_python_ast(content, str(fpath)))
            else:
                findings.extend(_audit_web_config_text(content, str(fpath)))
    else:
        if not isinstance(directory_or_text, str):
            return build_sarif_like_report(
                audit_type="code_sast",
                target=filename,
                findings=[],
                scope_verified=True,
                ok=False,
                error="`directory_or_text` must be a file/directory path or source text string",
            )
        target_label = filename
        files_scanned = 1
        ext = Path(filename).suffix.lower()
        if ext in _WEB_CONFIG_EXTS:
            findings.extend(_audit_web_config_text(directory_or_text, filename))
        else:
            findings.extend(_audit_python_ast(directory_or_text, filename))

    return build_sarif_like_report(
        audit_type="code_sast",
        target=target_label,
        findings=findings,
        scope_verified=True,
        metadata={"files_scanned": files_scanned},
    )


# ---------------------------------------------------------------------------
# 5. Passive Local/Tailscale TLS Certificate Inspector
# ---------------------------------------------------------------------------
_WEAK_CIPHER_RE = re.compile(r"(?:RC4|DES|3DES|NULL|EXPORT|ANON|MD5)", re.IGNORECASE)
_OPENSSL_DATE_FMTS = (
    "%b %d %H:%M:%S %Y %Z",
    "%b  %d %H:%M:%S %Y %Z",
    "%Y-%m-%dT%H:%M:%SZ",
)


def _parse_cert_datetime(raw: str) -> datetime | None:
    s = " ".join(raw.strip().split())
    for fmt in _OPENSSL_DATE_FMTS:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_der_cert(der_bytes: bytes) -> dict[str, Any]:
    """Parse DER X.509 certificate in memory (cryptography if available, else openssl stdin pipe)."""
    try:
        from cryptography import x509  # type: ignore[import-not-found]

        cert = x509.load_der_x509_certificate(der_bytes)
        sans: list[tuple[str, str]] = []
        try:
            ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            for dns in ext.get_values_for_type(x509.DNSName):
                sans.append(("DNS", str(dns)))
            for ip_val in ext.get_values_for_type(x509.IPAddress):
                sans.append(("IP Address", str(ip_val)))
        except x509.ExtensionNotFound:
            pass
        nb = cert.not_valid_before_utc if hasattr(cert, "not_valid_before_utc") else cert.not_valid_before.replace(tzinfo=timezone.utc)
        na = cert.not_valid_after_utc if hasattr(cert, "not_valid_after_utc") else cert.not_valid_after.replace(tzinfo=timezone.utc)
        return {
            "subject": cert.subject.rfc4514_string(),
            "issuer": cert.issuer.rfc4514_string(),
            "not_before": nb.isoformat(),
            "not_after": na.isoformat(),
            "sans": sans,
        }
    except ImportError:
        pass

    # Zero-file fallback via openssl stdin pipe (compatible with both OpenSSL 3.x and macOS LibreSSL 3.x)
    proc = subprocess.run(
        ["openssl", "x509", "-inform", "DER", "-noout", "-text"],
        input=der_bytes,
        capture_output=True,
        shell=False,
        check=False,
        timeout=5,
    )
    if proc.returncode != 0:
        return {"subject": "", "issuer": "", "not_before": None, "not_after": None, "sans": []}
    txt = proc.stdout.decode("utf-8", errors="replace")
    subject_m = re.search(r"^\s*Subject:\s*(.+)$", txt, re.MULTILINE)
    issuer_m = re.search(r"^\s*Issuer:\s*(.+)$", txt, re.MULTILINE)
    nb_m = re.search(r"^\s*Not Before\s*:\s*(.+)$", txt, re.MULTILINE)
    na_m = re.search(r"^\s*Not After\s*:\s*(.+)$", txt, re.MULTILINE)

    sans: list[tuple[str, str]] = []
    san_block = re.search(r"X509v3 Subject Alternative Name:\s*\n\s*([^\n]+)", txt)
    if san_block:
        for entry in san_block.group(1).split(","):
            entry = entry.strip()
            if entry.startswith("DNS:"):
                sans.append(("DNS", entry[4:].strip()))
            elif entry.startswith("IP Address:"):
                sans.append(("IP Address", entry[11:].strip()))
            elif entry.startswith("IP:"):
                sans.append(("IP Address", entry[3:].strip()))

    nb_dt = _parse_cert_datetime(nb_m.group(1)) if nb_m else None
    na_dt = _parse_cert_datetime(na_m.group(1)) if na_m else None
    return {
        "subject": subject_m.group(1).strip() if subject_m else "",
        "issuer": issuer_m.group(1).strip() if issuer_m else "",
        "not_before": nb_dt.isoformat() if nb_dt else None,
        "not_after": na_dt.isoformat() if na_dt else None,
        "sans": sans,
    }


def _san_matches_host(target_host: str, sans: list[tuple[str, str]]) -> bool:
    target_norm = target_host.strip().lower().rstrip(".")
    target_ip = _try_parse_ip_literal(target_norm)
    for kind, val in sans:
        val_norm = val.strip().lower().rstrip(".")
        if target_ip is not None:
            if kind.lower().startswith("ip"):
                san_ip = _try_parse_ip_literal(val_norm)
                if san_ip is not None and san_ip == target_ip:
                    return True
        else:
            if kind.upper() == "DNS":
                if val_norm == target_norm:
                    return True
                if val_norm.startswith("*.") and target_norm.count(".") == val_norm.count("."):
                    if target_norm.endswith(val_norm[1:]):
                        return True
    return False


def analyze_tls_metadata(
    *,
    host: str,
    port: int,
    tls_version: str,
    cipher_name: str,
    cert_info: dict[str, Any],
    chain_verified: bool = True,
    min_days_remaining: int = 14,
    now: datetime | None = None,
    scope_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate TLS protocol version, cipher suite, expiry, SAN match, and chain trust."""
    target = f"{host}:{port}"
    ref_now = now or datetime.now(timezone.utc)
    findings: list[dict[str, Any]] = []

    # 1. Protocol version
    proto_norm = (tls_version or "").strip()
    if proto_norm in ("SSLv2", "SSLv3", "TLSv1", "TLSv1.0", "TLSv1.1"):
        findings.append(
            _make_finding(
                rule_id="TLS-001",
                rule_name="DEPRECATED_TLS_PROTOCOL",
                severity="CRITICAL",
                cwe="CWE-327",
                artifact=target,
                message=f"Server negotiated deprecated TLS protocol `{proto_norm}`.",
                remediation="Disable TLS 1.0/1.1 and enforce TLS 1.2+ (prefer TLS 1.3).",
                remediation_patch="ssl_protocols TLSv1.2 TLSv1.3;  # ctx.minimum_version = ssl.TLSVersion.TLSv1_2",
            )
        )

    # 2. Weak cipher suite
    if cipher_name and _WEAK_CIPHER_RE.search(cipher_name):
        findings.append(
            _make_finding(
                rule_id="TLS-002",
                rule_name="WEAK_TLS_CIPHER",
                severity="HIGH",
                cwe="CWE-326",
                artifact=target,
                message=f"Negotiated weak TLS cipher suite `{cipher_name}`.",
                remediation="Restrict ciphers to modern AEAD suites (AES-GCM / ChaCha20-Poly1305).",
                remediation_patch="ssl_ciphers 'ECDHE+AESGCM:ECDHE+CHACHA20';",
            )
        )

    # 3. Certificate validity dates & expiry
    days_remaining: float | None = None
    nb_raw = cert_info.get("not_before")
    na_raw = cert_info.get("not_after")
    nb_dt = _parse_cert_datetime(str(nb_raw)) if nb_raw else None
    na_dt = _parse_cert_datetime(str(na_raw)) if na_raw else None

    if nb_dt is not None and ref_now < nb_dt:
        findings.append(
            _make_finding(
                rule_id="TLS-003",
                rule_name="TLS_CERT_NOT_YET_VALID",
                severity="HIGH",
                cwe="CWE-295",
                artifact=target,
                message=f"Certificate is not valid until {nb_dt.isoformat()}.",
                remediation="Verify host clock synchronization (NTP) and reissue certificate.",
                remediation_patch="tailscale cert <hostname>.ts.net",
            )
        )
    if na_dt is not None:
        days_remaining = round((na_dt - ref_now).total_seconds() / 86400.0, 2)
        if days_remaining < 0:
            findings.append(
                _make_finding(
                    rule_id="TLS-003",
                    rule_name="TLS_CERT_EXPIRED",
                    severity="CRITICAL",
                    cwe="CWE-298",
                    artifact=target,
                    message=f"TLS certificate expired {abs(days_remaining):.1f} days ago ({na_dt.isoformat()}).",
                    remediation="Renew the TLS certificate immediately and reload the service.",
                    remediation_patch="tailscale cert <hostname>.ts.net && systemctl reload nginx",
                )
            )
        elif days_remaining < min_days_remaining:
            findings.append(
                _make_finding(
                    rule_id="TLS-003",
                    rule_name="TLS_CERT_EXPIRING_SOON",
                    severity="HIGH",
                    cwe="CWE-298",
                    artifact=target,
                    message=f"TLS certificate expires in {days_remaining:.1f} days (threshold: {min_days_remaining} days).",
                    remediation="Renew certificate before expiration and automate renewal timer.",
                    remediation_patch="tailscale cert <hostname>.ts.net",
                )
            )

    # 4. Subject Alternative Name (SAN) inspection
    sans: list[tuple[str, str]] = list(cert_info.get("sans") or [])
    if not sans:
        findings.append(
            _make_finding(
                rule_id="TLS-004",
                rule_name="TLS_MISSING_SAN",
                severity="HIGH",
                cwe="CWE-295",
                artifact=target,
                message="Certificate lacks Subject Alternative Name (SAN) entries (required by modern TLS clients).",
                remediation="Reissue certificate with explicit DNS/IP Subject Alternative Names.",
                remediation_patch='openssl req ... -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"',
            )
        )
    elif not _san_matches_host(host, sans):
        findings.append(
            _make_finding(
                rule_id="TLS-004",
                rule_name="TLS_SAN_MISMATCH",
                severity="HIGH",
                cwe="CWE-295",
                artifact=target,
                message=f"Target `{host}` does not match certificate SANs ({[v for _, v in sans]}).",
                remediation="Reissue certificate including the exact target DNS name or IP address in SAN.",
                remediation_patch=f'openssl req ... -addext "subjectAltName=IP:{host}"' if _try_parse_ip_literal(host) else f'openssl req ... -addext "subjectAltName=DNS:{host}"',
            )
        )

    # 5. Chain verification status
    if not chain_verified:
        findings.append(
            _make_finding(
                rule_id="TLS-005",
                rule_name="TLS_UNTRUSTED_CERT_CHAIN",
                severity="MEDIUM",
                cwe="CWE-295",
                artifact=target,
                message="Certificate chain is self-signed or untrusted by the configured CA store.",
                remediation="Provision a Tailscale HTTPS cert (`tailscale cert`) or trust your private homelab CA.",
                remediation_patch="tailscale serve --bg --https=443 http://127.0.0.1:<local_port>",
            )
        )

    return build_sarif_like_report(
        audit_type="tls_cert",
        target=target,
        findings=findings,
        scope_verified=True,
        scope_details=scope_details,
        metadata={
            "tls_version": proto_norm,
            "cipher": cipher_name,
            "chain_verified": chain_verified,
            "days_remaining": days_remaining,
            "subject": cert_info.get("subject", ""),
            "issuer": cert_info.get("issuer", ""),
            "not_before": cert_info.get("not_before"),
            "not_after": cert_info.get("not_after"),
            "sans": [{"type": k, "value": v} for k, v in sans],
        },
    )


def audit_tls_cert(
    host: str,
    port: int = 443,
    *,
    server_name: str | None = None,
    timeout: float = 5.0,
    min_days_remaining: int = 14,
    cafile: str | None = None,
) -> dict[str, Any]:
    """Passive TLS certificate expiry, protocol, cipher, and SAN inspection inside the home-lab allowlist."""
    decision = scope_guard(host)
    target_port = int(port if port is not None else (decision["port"] or 443))
    sni_host = server_name or decision["host"]
    pinned_ip = decision["pinned_ip"]

    chain_verified = True
    tls_version = ""
    cipher_name = ""
    cert_info: dict[str, Any] = {}

    def _handshake(verify: bool) -> tuple[str, str, dict[str, Any], bytes | None]:
        if verify:
            ctx = ssl.create_default_context(cafile=cafile)
        else:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        with socket.create_connection((pinned_ip, target_port), timeout=timeout) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=sni_host) as ssock:
                ver = ssock.version() or ""
                ciph = (ssock.cipher() or ("",))[0]
                parsed = ssock.getpeercert() or {}
                der = ssock.getpeercert(binary_form=True)
                return ver, ciph, parsed, der

    try:
        tls_version, cipher_name, parsed_dict, der_bytes = _handshake(verify=True)
        if parsed_dict:
            nb_dt = _parse_cert_datetime(str(parsed_dict.get("notBefore", "")))
            na_dt = _parse_cert_datetime(str(parsed_dict.get("notAfter", "")))
            subj_parts = [f"{k}={v}" for rdn in parsed_dict.get("subject", ()) for k, v in rdn]
            iss_parts = [f"{k}={v}" for rdn in parsed_dict.get("issuer", ()) for k, v in rdn]
            cert_info = {
                "subject": ", ".join(subj_parts),
                "issuer": ", ".join(iss_parts),
                "not_before": nb_dt.isoformat() if nb_dt else None,
                "not_after": na_dt.isoformat() if na_dt else None,
                "sans": [(str(k), str(v)) for k, v in parsed_dict.get("subjectAltName", ())],
            }
        elif der_bytes:
            cert_info = _parse_der_cert(der_bytes)
    except ssl.SSLCertVerificationError:
        chain_verified = False
        try:
            tls_version, cipher_name, _empty, der_bytes = _handshake(verify=False)
            cert_info = _parse_der_cert(der_bytes) if der_bytes else {}
        except (OSError, ssl.SSLError) as exc:
            return build_sarif_like_report(
                audit_type="tls_cert",
                target=f"{sni_host}:{target_port}",
                findings=[],
                scope_verified=True,
                scope_details=decision,
                ok=False,
                error=f"TLS inspection failed on allowlisted target {sni_host}:{target_port}: {exc}",
            )
    except (OSError, ssl.SSLError) as exc:
        return build_sarif_like_report(
            audit_type="tls_cert",
            target=f"{sni_host}:{target_port}",
            findings=[],
            scope_verified=True,
            scope_details=decision,
            ok=False,
            error=f"TLS connection failed on allowlisted target {sni_host}:{target_port}: {exc}",
        )

    return analyze_tls_metadata(
        host=sni_host,
        port=target_port,
        tls_version=tls_version,
        cipher_name=cipher_name,
        cert_info=cert_info,
        chain_verified=chain_verified,
        min_days_remaining=min_days_remaining,
        scope_details=decision,
    )


# ---------------------------------------------------------------------------
# 6. OpenAI Function-Calling Tool Schema & Safe Dispatcher
# ---------------------------------------------------------------------------
HOMELAB_SECOPS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "homelab_security_auditor",
        "description": (
            "Authorized Home-Lab Defensive Security & SecOps Auditor. Strictly enforces a hard "
            "localhost/RFC1918/Tailscale (`100.64.0.0/10`) network allowlist and refuses all public "
            "IPs or external domains. Supports passive HTTP security header/CORS/cookie/auth posture "
            "checks (`http_posture`), systemd `.service` hardening analysis (`systemd_unit`), Python AST "
            "& web config SAST (`code_sast`), passive local TLS cert inspection (`tls_cert`), network "
            "scope validation (`scope_check`), and combined SARIF-lite reports with SHA-256 receipts (`full_report`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["scope_check", "http_posture", "systemd_unit", "code_sast", "tls_cert", "full_report"],
                    "description": "Defensive audit action to execute.",
                },
                "host_or_url": {
                    "type": "string",
                    "description": "Local/LAN/Tailscale IP, hostname, or URL (used by `scope_check` and `http_posture`).",
                },
                "url": {
                    "type": "string",
                    "description": "Alias for `host_or_url` when running `http_posture`.",
                },
                "headers": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Optional HTTP headers for `http_posture`.",
                },
                "sensitive_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of sensitive HTTP routes to verify return 401/403 when unauthenticated.",
                },
                "unit_text": {
                    "type": "string",
                    "description": "Raw systemd `.service` file text for `systemd_unit`.",
                },
                "unit_name": {
                    "type": "string",
                    "description": "Logical unit filename (e.g., `exocore-local-llm.service`).",
                },
                "directory_or_text": {
                    "type": "string",
                    "description": "Local file/directory path OR inline Python/web-config source text for `code_sast`.",
                },
                "filename": {
                    "type": "string",
                    "description": "Filename hint when passing inline text to `code_sast` (default `<memory>.py`).",
                },
                "host": {
                    "type": "string",
                    "description": "Allowlisted local/Tailscale host for `tls_cert`.",
                },
                "port": {
                    "type": "integer",
                    "description": "TCP port for `tls_cert` (default 443).",
                },
                "timeout": {
                    "type": "number",
                    "description": "Socket timeout in seconds (default 5.0).",
                },
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of allowlisted URLs for `full_report`.",
                },
                "systemd_units": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of `{unit_name: unit_text}` for `full_report`.",
                },
                "code_targets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of local paths or source strings for `full_report`.",
                },
                "tls_targets": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "host": {"type": "string"},
                            "port": {"type": "integer"},
                        },
                        "required": ["host"],
                    },
                    "description": "List of `{host, port}` objects for `full_report`.",
                },
            },
            "required": ["action"],
        },
    },
}


def _parse_validated_timeout(args: dict[str, Any], default: float = 5.0) -> float:
    """Strictly validate positive finite float timeout (rejects bool, None, NaN, Inf, <=0, non-numeric)."""
    if "timeout" not in args:
        return default
    raw = args["timeout"]
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Invalid 'timeout': must be a finite positive number, got {raw!r}")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        val = float(raw.strip())
    else:
        raise ValueError(f"Invalid 'timeout' type: {type(raw).__name__}")
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid 'timeout': must be finite and > 0, got {raw!r}")
    return min(val, 60.0)


def _parse_validated_port(raw: Any, default: int = 443) -> int:
    """Strictly validate TCP port integer in 1..65535 (rejects bool and non-integers)."""
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Invalid 'port': must be an integer in 1..65535, got {raw!r}")
    if not (1 <= raw <= 65535):
        raise ValueError(f"Invalid 'port': {raw} out of valid range 1..65535")
    return raw


def run_homelab_security_auditor(args: dict[str, Any] | str) -> dict[str, Any]:
    """Safe OpenAI tool-call dispatcher for `HOMELAB_SECOPS_TOOL_SCHEMA`."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid JSON tool arguments: {exc}"}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Tool arguments must be a JSON object"}

    try:
        raw_action = args.get("action") if "action" in args else args.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return {"ok": False, "error": "Missing or non-string required argument 'action'"}
        action = raw_action.strip().lower()
        timeout = _parse_validated_timeout(args, default=5.0)

        if action == "scope_check":
            target = args.get("host_or_url") or args.get("url") or args.get("host") or ""
            if not isinstance(target, str):
                return {"ok": False, "error": "Target host/URL must be a string"}
            decision = scope_guard(target)
            return {"ok": True, "scope_blocked": False, **decision}

        if action == "http_posture":
            target_url = args.get("url") or args.get("host_or_url") or ""
            if not isinstance(target_url, str):
                return {"ok": False, "error": "Target URL must be a string"}
            headers = args.get("headers")
            if headers is not None and not isinstance(headers, dict):
                return {"ok": False, "error": "'headers' must be a JSON object"}
            sp = args.get("sensitive_paths", DEFAULT_SENSITIVE_PATHS)
            if sp is not None and not isinstance(sp, (list, tuple)):
                return {"ok": False, "error": "'sensitive_paths' must be a list of route strings"}
            return audit_http_posture(
                target_url,
                headers=headers,
                sensitive_paths=sp,
                timeout=timeout,
                cafile=args.get("cafile"),
            )

        if action == "systemd_unit":
            unit_text = args.get("unit_text", "")
            if not isinstance(unit_text, str):
                return {"ok": False, "error": "'unit_text' must be a string"}
            unit_name = str(args.get("unit_name", "service.unit"))
            return audit_systemd_unit(unit_text, unit_name=unit_name)

        if action == "code_sast":
            src = args.get("directory_or_text", "")
            fname = str(args.get("filename", "<memory>.py"))
            return audit_code_sast(src, filename=fname)

        if action == "tls_cert":
            host = args.get("host") or args.get("host_or_url") or ""
            if not isinstance(host, str):
                return {"ok": False, "error": "'host' must be a string"}
            port = _parse_validated_port(args.get("port", 443), default=443)
            return audit_tls_cert(
                host,
                port,
                server_name=args.get("server_name"),
                timeout=timeout,
                cafile=args.get("cafile"),
            )

        if action == "full_report":
            all_findings: list[dict[str, Any]] = []
            sub_reports: list[dict[str, Any]] = []
            urls = args.get("urls") or []
            if not isinstance(urls, list):
                return {"ok": False, "error": "'urls' must be a list"}
            for u in urls:
                rep = audit_http_posture(str(u), headers=args.get("headers"), timeout=timeout)
                sub_reports.append({"audit_type": "http_posture", "target": rep["target"], "summary": rep["summary"]})
                all_findings.extend(rep["findings"])
            systemd_units = args.get("systemd_units") or {}
            if not isinstance(systemd_units, dict):
                return {"ok": False, "error": "'systemd_units' must be a dict"}
            for uname, utext in systemd_units.items():
                rep = audit_systemd_unit(str(utext), unit_name=str(uname))
                sub_reports.append({"audit_type": "systemd_unit", "target": rep["target"], "summary": rep["summary"]})
                all_findings.extend(rep["findings"])
            code_targets = args.get("code_targets") or []
            if not isinstance(code_targets, list):
                return {"ok": False, "error": "'code_targets' must be a list"}
            for ct in code_targets:
                rep = audit_code_sast(ct if isinstance(ct, (str, Path)) else str(ct))
                if not rep.get("ok") and rep.get("scope_verified") is False:
                    return rep
                sub_reports.append({"audit_type": "code_sast", "target": rep["target"], "summary": rep["summary"]})
                all_findings.extend(rep["findings"])
            tls_targets = args.get("tls_targets") or []
            if not isinstance(tls_targets, list):
                return {"ok": False, "error": "'tls_targets' must be a list"}
            for tt in tls_targets:
                if isinstance(tt, dict) and tt.get("host"):
                    tport = _parse_validated_port(tt.get("port", 443), default=443)
                    rep = audit_tls_cert(str(tt["host"]), tport, timeout=timeout)
                    sub_reports.append({"audit_type": "tls_cert", "target": rep["target"], "summary": rep["summary"]})
                    all_findings.extend(rep["findings"])
            return build_sarif_like_report(
                audit_type="full_report",
                target="homelab_aggregate",
                findings=all_findings,
                scope_verified=True,
                metadata={"sub_reports": sub_reports},
            )

        return {
            "ok": False,
            "error": (
                f"Unknown action '{action}'. Use one of: "
                "scope_check, http_posture, systemd_unit, code_sast, tls_cert, full_report."
            ),
        }
    except ScopeViolationError as exc:
        return {
            "ok": False,
            "scope_blocked": True,
            "error": str(exc),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Authorized Home-Lab Defensive Security Auditor (Localhost / RFC1918 / Tailscale Only)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scope = sub.add_parser("scope", help="Validate whether a host/URL is inside the authorized home-lab allowlist")
    p_scope.add_argument("target")

    p_http = sub.add_parser("http", help="Passive HTTP security header, CORS, cookie, and auth posture audit")
    p_http.add_argument("url")
    p_http.add_argument("--header", action="append", default=[], help="Optional HTTP header 'Key: Value'")
    p_http.add_argument("--timeout", type=float, default=5.0)

    p_sys = sub.add_parser("systemd", help="Audit a systemd .service file for hardening gaps")
    p_sys.add_argument("unit_file", help="Path to .service file (or '-' for stdin)")

    p_sast = sub.add_parser("sast", help="Run Python AST + web config static security analysis")
    p_sast.add_argument("path", help="Local file or directory path to scan")

    p_tls = sub.add_parser("tls", help="Inspect TLS certificate expiry, protocol, cipher, and SAN on allowlisted host")
    p_tls.add_argument("host")
    p_tls.add_argument("--port", type=int, default=443)
    p_tls.add_argument("--timeout", type=float, default=5.0)

    ns = parser.parse_args(argv)
    if ns.cmd == "scope":
        out = run_homelab_security_auditor({"action": "scope_check", "host_or_url": ns.target})
    elif ns.cmd == "http":
        hdrs: dict[str, str] = {}
        for h in ns.header:
            if ":" in h:
                k, v = h.split(":", 1)
                hdrs[k.strip()] = v.strip()
        out = run_homelab_security_auditor({"action": "http_posture", "url": ns.url, "headers": hdrs, "timeout": ns.timeout})
    elif ns.cmd == "systemd":
        if ns.unit_file == "-":
            text = sys.stdin.read()
            uname = "stdin.service"
        else:
            p = Path(ns.unit_file)
            text = p.read_text(encoding="utf-8")
            uname = p.name
        out = run_homelab_security_auditor({"action": "systemd_unit", "unit_text": text, "unit_name": uname})
    elif ns.cmd == "sast":
        out = run_homelab_security_auditor({"action": "code_sast", "directory_or_text": ns.path})
    elif ns.cmd == "tls":
        out = run_homelab_security_auditor({"action": "tls_cert", "host": ns.host, "port": ns.port, "timeout": ns.timeout})
    else:
        out = {"ok": False, "error": "Unsupported subcommand"}

    print(json.dumps(out, indent=2))
    if not out.get("ok"):
        return 2
    if (out.get("summary") or {}).get("pass_status") == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
