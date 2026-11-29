"""Live Threat Intelligence module for real-time URL & infrastructure verification.

Performs URL normalization/extraction, WHOIS domain age checks, SSL/TLS certificate
validation, HTTP redirect chain tracing, and homoglyph/typosquatting analysis with
strict <= 5 second timeouts and comprehensive error handling.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
import ipaddress
import re
import socket
import ssl
from typing import Any
from urllib.parse import urlsplit

import requests
import tldextract
import whois

try:
    from cryptography import x509
    from cryptography.x509.oid import NameOID
except ImportError:  # pragma: no cover - optional fallback if cryptography is absent
    x509 = None  # type: ignore[assignment]
    NameOID = None  # type: ignore[assignment]

NETWORK_TIMEOUT_SECONDS: float = 5.0
MAX_REDIRECT_HOPS: int = 5
USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) VeriPhish-ThreatIntel/1.0"
)

# Top 25 commonly spoofed brands in phishing campaigns
TOP_SPOOFED_BRANDS: tuple[str, ...] = (
    "google",
    "paypal",
    "microsoft",
    "amazon",
    "apple",
    "netflix",
    "facebook",
    "instagram",
    "chase",
    "bankofamerica",
    "wellsfargo",
    "citibank",
    "linkedin",
    "twitter",
    "dropbox",
    "adobe",
    "yahoo",
    "outlook",
    "office365",
    "dhl",
    "fedex",
    "usps",
    "ebay",
    "coinbase",
    "binance",
)

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_WEB_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_TLD_EXTRACTOR = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())

_SEVERITY_WEIGHTS: dict[str, int] = {
    "high": 30,
    "medium": 18,
    "low": 8,
}

_CONFUSABLE_CHAR_MAP: dict[str, str] = {
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "$": "s",
    "@": "a",
    # Common Cyrillic homoglyphs
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0456": "i",  # і
    "\u04cf": "l",  # ӏ
    # Common Greek homoglyphs
    "\u03b1": "a",  # α
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
}


def _make_flag(factor: str, severity: str, detail: str) -> dict[str, str]:
    """Create a standardized explainable flag dictionary."""
    norm_sev = severity.lower() if severity.lower() in {"low", "medium", "high"} else "low"
    return {
        "factor": factor,
        "severity": norm_sev,
        "detail": detail,
    }


def _is_ip_address(hostname: str) -> bool:
    """Return True if hostname is a valid IPv4 or IPv6 address."""
    if not hostname:
        return False
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _levenshtein_distance(source: str, target: str) -> int:
    """Compute iterative Levenshtein edit distance between two strings."""
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    if len(source) < len(target):
        source, target = target, source

    previous_row = list(range(len(target) + 1))
    for i, sc in enumerate(source, start=1):
        current_row = [i]
        for j, tc in enumerate(target, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if sc == tc else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        previous_row = current_row

    return previous_row[-1]


def _normalize_confusables(text: str) -> str:
    """Normalize common leet-speak and Unicode confusable characters for brand checks."""
    mapped = "".join(_CONFUSABLE_CHAR_MAP.get(ch, ch) for ch in text.lower())
    return mapped.replace("rn", "m").replace("vv", "w")


def normalize_and_extract_url(raw_url: str | None) -> dict[str, Any]:
    """Normalize a raw URL string and extract scheme, subdomain, domain, and TLD.

    Never raises on malformed inputs; returns structured diagnostics instead.
    """
    if raw_url is None or not str(raw_url).strip():
        return {
            "valid": False,
            "error": "Empty URL provided.",
            "original_url": raw_url or "",
            "normalized_url": "",
            "scheme": "",
            "hostname": "",
            "ascii_hostname": "",
            "port": None,
            "subdomain": "",
            "domain": "",
            "tld": "",
            "registered_domain": "",
            "is_ip": False,
        }

    cleaned = str(raw_url).strip()

    # Reject dangerous or non-web URI schemes before attempting normalization
    scheme_match = _SCHEME_PREFIX_RE.match(cleaned)
    if scheme_match and not _WEB_SCHEME_RE.match(cleaned):
        raw_scheme = scheme_match.group(0).rstrip(":").lower()
        return {
            "valid": False,
            "error": f"Unsupported or non-web URI scheme '{raw_scheme}:'.",
            "original_url": cleaned,
            "normalized_url": cleaned,
            "scheme": raw_scheme,
            "hostname": "",
            "ascii_hostname": "",
            "port": None,
            "subdomain": "",
            "domain": "",
            "tld": "",
            "registered_domain": "",
            "is_ip": False,
        }

    normalized = cleaned if _WEB_SCHEME_RE.match(cleaned) else f"http://{cleaned}"

    try:
        parsed = urlsplit(normalized)
        scheme = (parsed.scheme or "http").lower()
        raw_hostname = (parsed.hostname or "").strip().lower()
        try:
            port = parsed.port
        except ValueError:
            port = None
    except ValueError as exc:
        return {
            "valid": False,
            "error": f"Malformed URL syntax: {exc}",
            "original_url": cleaned,
            "normalized_url": normalized,
            "scheme": "",
            "hostname": "",
            "ascii_hostname": "",
            "port": None,
            "subdomain": "",
            "domain": "",
            "tld": "",
            "registered_domain": "",
            "is_ip": False,
        }

    if not raw_hostname:
        return {
            "valid": False,
            "error": "No valid hostname found in URL.",
            "original_url": cleaned,
            "normalized_url": normalized,
            "scheme": scheme,
            "hostname": "",
            "ascii_hostname": "",
            "port": port,
            "subdomain": "",
            "domain": "",
            "tld": "",
            "registered_domain": "",
            "is_ip": False,
        }

    try:
        ascii_hostname = raw_hostname.encode("idna").decode("ascii").lower()
    except UnicodeError:
        ascii_hostname = raw_hostname

    is_ip = _is_ip_address(raw_hostname)
    if is_ip:
        subdomain, domain, suffix, registered_domain = "", raw_hostname, "", raw_hostname
    else:
        ext = _TLD_EXTRACTOR(ascii_hostname)
        subdomain = (ext.subdomain or "").lower()
        domain = (ext.domain or "").lower()
        suffix = (ext.suffix or "").lower()
        registered_domain = f"{domain}.{suffix}" if domain and suffix else (domain or ascii_hostname)

    return {
        "valid": True,
        "error": None,
        "original_url": cleaned,
        "normalized_url": normalized,
        "scheme": scheme,
        "hostname": raw_hostname,
        "ascii_hostname": ascii_hostname,
        "port": port,
        "subdomain": subdomain,
        "domain": domain,
        "tld": suffix,
        "registered_domain": registered_domain,
        "is_ip": is_ip,
    }


def _parse_whois_datetime(raw_value: Any) -> datetime | None:
    """Convert python-whois creation_date (datetime, list, or str) into UTC datetime."""
    if raw_value is None:
        return None

    candidates = raw_value if isinstance(raw_value, (list, tuple)) else [raw_value]
    parsed_dates: list[datetime] = []

    for item in candidates:
        dt: datetime | None = None
        if isinstance(item, datetime):
            dt = item
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            for fmt in (
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d",
                "%d-%b-%Y",
            ):
                try:
                    dt = datetime.strptime(text[:19], fmt)
                    break
                except ValueError:
                    continue
            if dt is None:
                try:
                    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                except ValueError:
                    dt = None
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            parsed_dates.append(dt)

    return min(parsed_dates) if parsed_dates else None


def check_whois_age(
    registered_domain: str,
    is_ip: bool = False,
    timeout: float = NETWORK_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Query WHOIS domain age with a strict timeout and graceful failure handling."""
    flags: list[dict[str, str]] = []
    base_meta: dict[str, Any] = {
        "domain_age_days": None,
        "creation_date": None,
        "registrar": None,
        "status": "unavailable",
    }

    if is_ip or not registered_domain or "." not in registered_domain:
        base_meta["status"] = "skipped"
        return base_meta, flags

    lowered_dom = registered_domain.lower()
    if lowered_dom.endswith((".local", ".localhost", ".internal")):
        base_meta["status"] = "skipped"
        return base_meta, flags

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(whois.whois, registered_domain)
    try:
        record = future.result(timeout=timeout)
    except FuturesTimeoutError:
        base_meta["status"] = "timeout"
        flags.append(
            _make_flag(
                "WHOIS Lookup Timed Out",
                "low",
                f"WHOIS query for '{registered_domain}' exceeded {timeout:.0f}s timeout.",
            )
        )
        return base_meta, flags
    except Exception as exc:
        base_meta["status"] = "error"
        flags.append(
            _make_flag(
                "WHOIS Data Unavailable",
                "low",
                f"WHOIS record for '{registered_domain}' could not be retrieved ({type(exc).__name__}).",
            )
        )
        return base_meta, flags
    finally:
        # Do not block on hung WHOIS sockets beyond the strict timeout.
        executor.shutdown(wait=False, cancel_futures=True)

    if not record:
        base_meta["status"] = "redacted"
        flags.append(
            _make_flag(
                "WHOIS Data Redacted / Missing",
                "low",
                f"No WHOIS registration data returned for '{registered_domain}'.",
            )
        )
        return base_meta, flags

    registrar_raw = record.get("registrar") if hasattr(record, "get") else getattr(record, "registrar", None)
    if isinstance(registrar_raw, (list, tuple)):
        registrar_raw = registrar_raw[0] if registrar_raw else None
    base_meta["registrar"] = str(registrar_raw).strip() if registrar_raw else None

    creation_raw = (
        record.get("creation_date") if hasattr(record, "get") else getattr(record, "creation_date", None)
    )
    created_dt = _parse_whois_datetime(creation_raw)

    if created_dt is None:
        base_meta["status"] = "redacted"
        flags.append(
            _make_flag(
                "WHOIS Creation Date Missing",
                "low",
                f"Domain age for '{registered_domain}' is redacted or unavailable in WHOIS.",
            )
        )
        return base_meta, flags

    age_days = max(0, (datetime.now(timezone.utc) - created_dt).days)
    base_meta["domain_age_days"] = age_days
    base_meta["creation_date"] = created_dt.strftime("%Y-%m-%d")
    base_meta["status"] = "ok"

    if age_days < 30:
        flags.append(
            _make_flag(
                "Newly Registered Domain (< 30 Days)",
                "high",
                f"Domain '{registered_domain}' was registered only {age_days} day(s) ago ({base_meta['creation_date']}).",
            )
        )
    elif age_days < 180:
        flags.append(
            _make_flag(
                "Young Domain (< 180 Days)",
                "medium",
                f"Domain '{registered_domain}' is {age_days} days old (created {base_meta['creation_date']}).",
            )
        )

    return base_meta, flags


def _format_x509_name(name_entries: tuple[Any, ...]) -> str | None:
    """Format an ssl.getpeercert() issuer/subject tuple into a readable string."""
    parts: list[str] = []
    for rdn in name_entries:
        for key, value in rdn:
            if key in {"organizationName", "commonName"} and value:
                parts.append(str(value))
    return ", ".join(dict.fromkeys(parts)) if parts else None


def _inspect_unverified_cert_details(
    connect_host: str,
    port: int,
    server_hostname: str | None,
    timeout: float,
) -> dict[str, Any]:
    """Fetch raw DER certificate metadata without trusting chain (for diagnostics only)."""
    details: dict[str, Any] = {
        "issuer": None,
        "subject": None,
        "expires_at": None,
        "days_until_expiry": None,
        "expired": False,
        "self_signed": False,
    }
    if x509 is None:
        return details

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        with socket.create_connection((connect_host, port), timeout=timeout) as raw_sock:
            raw_sock.settimeout(timeout)
            with ctx.wrap_socket(raw_sock, server_hostname=server_hostname) as tls_sock:
                der_bytes = tls_sock.getpeercert(binary_form=True)
                if not der_bytes:
                    return details
                cert = x509.load_der_x509_certificate(der_bytes)
                issuer_attrs = cert.issuer.get_attributes_for_oid(NameOID.ORGANIZATION_NAME) or (
                    cert.issuer.get_attributes_for_oid(NameOID.COMMON_NAME)
                )
                subject_attrs = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
                details["issuer"] = issuer_attrs[0].value if issuer_attrs else cert.issuer.rfc4514_string()
                details["subject"] = subject_attrs[0].value if subject_attrs else cert.subject.rfc4514_string()
                not_after = getattr(cert, "not_valid_after_utc", None)
                if not_after is None:
                    not_after = cert.not_valid_after.replace(tzinfo=timezone.utc)
                details["expires_at"] = not_after.strftime("%Y-%m-%d")
                days_left = (not_after - datetime.now(timezone.utc)).days
                details["days_until_expiry"] = days_left
                details["expired"] = days_left < 0
                details["self_signed"] = cert.issuer == cert.subject
    except Exception:
        pass
    return details


def check_ssl_certificate(
    hostname: str,
    ascii_hostname: str,
    scheme: str,
    port: int | None = None,
    is_ip: bool = False,
    timeout: float = NETWORK_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Verify HTTPS/TLS support, certificate trust, expiration, issuer, and hostname match."""
    flags: list[dict[str, str]] = []
    ssl_meta: dict[str, Any] = {
        "https_supported": False,
        "valid": False,
        "issuer": None,
        "subject": None,
        "expires_at": None,
        "days_until_expiry": None,
        "hostname_match": None,
        "self_signed": False,
        "expired": False,
        "error": None,
    }

    if not hostname:
        ssl_meta["error"] = "No hostname available for SSL check."
        return ssl_meta, flags

    target_port = port if (scheme == "https" and port and 1 <= port <= 65535) else 443
    connect_host = ascii_hostname or hostname
    sni_host = None if is_ip else connect_host

    context = ssl.create_default_context()
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED

    try:
        with socket.create_connection((connect_host, target_port), timeout=timeout) as raw_sock:
            raw_sock.settimeout(timeout)
            with context.wrap_socket(raw_sock, server_hostname=sni_host) as tls_sock:
                cert = tls_sock.getpeercert()
                ssl_meta["https_supported"] = True
                ssl_meta["valid"] = True
                ssl_meta["hostname_match"] = True
                ssl_meta["issuer"] = _format_x509_name(cert.get("issuer", ()))
                ssl_meta["subject"] = _format_x509_name(cert.get("subject", ()))

                not_after_raw = cert.get("notAfter")
                if not_after_raw:
                    exp_ts = ssl.cert_time_to_seconds(not_after_raw)
                    exp_dt = datetime.fromtimestamp(exp_ts, tz=timezone.utc)
                    days_left = (exp_dt - datetime.now(timezone.utc)).days
                    ssl_meta["expires_at"] = exp_dt.strftime("%Y-%m-%d")
                    ssl_meta["days_until_expiry"] = days_left
                    if days_left < 0:
                        ssl_meta["expired"] = True
                        ssl_meta["valid"] = False
                        flags.append(
                            _make_flag(
                                "Expired SSL Certificate",
                                "high",
                                f"TLS certificate expired on {ssl_meta['expires_at']}.",
                            )
                        )
                    elif days_left < 14:
                        flags.append(
                            _make_flag(
                                "SSL Certificate Expiring Soon",
                                "low",
                                f"TLS certificate expires in {days_left} day(s) ({ssl_meta['expires_at']}).",
                            )
                        )

        if scheme == "http":
            flags.append(
                _make_flag(
                    "Unencrypted HTTP URL",
                    "low",
                    "Link uses 'http://' even though HTTPS is available on port 443.",
                )
            )
        return ssl_meta, flags

    except ssl.SSLCertVerificationError as exc:
        ssl_meta["https_supported"] = True
        ssl_meta["valid"] = False
        err_text = str(exc)
        err_lower = err_text.lower()
        ssl_meta["error"] = err_text

        unverified = _inspect_unverified_cert_details(connect_host, target_port, sni_host, timeout)
        ssl_meta["issuer"] = unverified["issuer"]
        ssl_meta["subject"] = unverified["subject"]
        ssl_meta["expires_at"] = unverified["expires_at"]
        ssl_meta["days_until_expiry"] = unverified["days_until_expiry"]
        ssl_meta["expired"] = unverified["expired"] or ("expired" in err_lower)
        ssl_meta["self_signed"] = unverified["self_signed"] or ("self-signed" in err_lower or "self signed" in err_lower)

        if "mismatch" in err_lower or "doesn't match" in err_lower or "does not match" in err_lower:
            ssl_meta["hostname_match"] = False
            flags.append(
                _make_flag(
                    "SSL Hostname Mismatch",
                    "high",
                    f"TLS certificate does not match hostname '{hostname}': {err_text}",
                )
            )
        elif ssl_meta["self_signed"]:
            ssl_meta["hostname_match"] = False
            flags.append(
                _make_flag(
                    "Self-Signed SSL Certificate",
                    "high",
                    f"Server presented a self-signed TLS certificate ({ssl_meta['issuer'] or 'unknown issuer'}).",
                )
            )
        elif ssl_meta["expired"]:
            flags.append(
                _make_flag(
                    "Expired SSL Certificate",
                    "high",
                    f"Server TLS certificate has expired ({ssl_meta['expires_at'] or err_text}).",
                )
            )
        else:
            ssl_meta["hostname_match"] = False
            flags.append(
                _make_flag(
                    "Invalid / Untrusted SSL Certificate",
                    "high",
                    f"TLS certificate verification failed: {err_text}",
                )
            )
        return ssl_meta, flags

    except (ssl.SSLError, socket.timeout, TimeoutError, ConnectionRefusedError, socket.gaierror, OSError) as exc:
        ssl_meta["https_supported"] = False
        ssl_meta["valid"] = False
        ssl_meta["error"] = f"{type(exc).__name__}: {exc}"
        flags.append(
            _make_flag(
                "Missing or Unreachable SSL/TLS",
                "high",
                f"Could not establish HTTPS/TLS on '{hostname}:{target_port}' ({type(exc).__name__}).",
            )
        )
        return ssl_meta, flags


def _extract_registered_domain(url_str: str) -> str:
    """Return registered domain (domain.suffix) for redirect comparison."""
    try:
        parsed = urlsplit(url_str)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return ""
    if not host:
        return ""
    if _is_ip_address(host):
        return host
    ext = _TLD_EXTRACTOR(host)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return ext.domain.lower() or host


def check_http_redirects(
    normalized_url: str,
    initial_registered_domain: str,
    timeout: float = NETWORK_TIMEOUT_SECONDS,
    max_hops: int = MAX_REDIRECT_HOPS,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Trace HTTP redirect chain (up to max_hops) and detect excessive or cross-domain jumps."""
    flags: list[dict[str, str]] = []
    redirect_meta: dict[str, Any] = {
        "hop_count": 0,
        "cross_domain": False,
        "final_url": None,
        "chain": [],
        "error": None,
    }

    if not normalized_url:
        redirect_meta["error"] = "No URL provided."
        return redirect_meta, flags

    session = requests.Session()
    session.max_redirects = max_hops
    session.headers.update({"User-Agent": USER_AGENT})

    def _record_chain(responses: list[requests.Response]) -> list[dict[str, Any]]:
        recorded: list[dict[str, Any]] = []
        for idx, resp in enumerate(responses):
            recorded.append(
                {
                    "step": idx,
                    "url": resp.url,
                    "status_code": resp.status_code,
                    "registered_domain": _extract_registered_domain(resp.url),
                }
            )
        return recorded

    try:
        with session.get(
            normalized_url,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        ) as response:
            full_responses = list(response.history) + [response]
            chain = _record_chain(full_responses)
            redirect_meta["chain"] = chain
            redirect_meta["hop_count"] = max(0, len(chain) - 1)
            redirect_meta["final_url"] = response.url

    except requests.TooManyRedirects as exc:
        partial_history = list(exc.response.history) if exc.response is not None else []
        if exc.response is not None:
            partial_history.append(exc.response)
        chain = _record_chain(partial_history)
        redirect_meta["chain"] = chain
        redirect_meta["hop_count"] = max(len(chain), max_hops + 1)
        redirect_meta["final_url"] = chain[-1]["url"] if chain else None
        redirect_meta["error"] = f"Exceeded maximum redirect limit ({max_hops} hops)."
        flags.append(
            _make_flag(
                f"Excessive Redirect Loop (>{max_hops} Hops)",
                "high",
                f"URL exceeded {max_hops} HTTP redirects, a strong indicator of cloaking or redirect chains.",
            )
        )

    except requests.exceptions.SSLError as exc:
        redirect_meta["error"] = f"SSL error during HTTP trace: {exc}"
    except requests.exceptions.Timeout:
        redirect_meta["error"] = f"HTTP request timed out after {timeout:.0f}s."
        flags.append(
            _make_flag(
                "HTTP Endpoint Timed Out",
                "low",
                f"Destination server did not respond within {timeout:.0f} seconds.",
            )
        )
    except requests.exceptions.RequestException as exc:
        redirect_meta["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        session.close()

    # Evaluate hop count & cross-domain transitions across recorded chain
    chain_domains = [item["registered_domain"] for item in redirect_meta["chain"] if item.get("registered_domain")]
    base_domain = initial_registered_domain or (chain_domains[0] if chain_domains else "")
    distinct_domains = list(dict.fromkeys(d for d in chain_domains if d))
    cross_domain = bool(base_domain and any(d != base_domain for d in distinct_domains))
    redirect_meta["cross_domain"] = cross_domain

    if redirect_meta["hop_count"] > 2 and redirect_meta["hop_count"] <= max_hops:
        flags.append(
            _make_flag(
                "Excessive HTTP Redirects (> 2 Hops)",
                "medium",
                f"URL redirected {redirect_meta['hop_count']} times before reaching '{redirect_meta['final_url']}'.",
            )
        )

    if cross_domain:
        final_dom = distinct_domains[-1] if distinct_domains else "unknown"
        flags.append(
            _make_flag(
                "Cross-Domain Redirect Detected",
                "medium",
                f"Redirect chain jumped across domains from '{base_domain}' to '{final_dom}'.",
            )
        )

    return redirect_meta, flags


def check_homoglyph_and_typosquatting(
    hostname: str,
    domain_label: str,
    subdomain: str,
    is_ip: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Detect Punycode (xn--), non-ASCII homoglyphs, and brand typosquatting."""
    flags: list[dict[str, str]] = []
    has_punycode = any(label.startswith("xn--") for label in hostname.lower().split(".") if label)
    has_non_ascii = any(ord(ch) > 127 for ch in hostname)

    homo_meta: dict[str, Any] = {
        "has_punycode": has_punycode,
        "has_non_ascii": has_non_ascii,
        "typosquat_match": None,
        "similarity": None,
    }

    if has_punycode or has_non_ascii:
        flags.append(
            _make_flag(
                "Punycode / Non-ASCII Homoglyph Domain",
                "high",
                f"Hostname '{hostname}' contains Punycode ('xn--') or non-ASCII characters often used in IDN homograph spoofing.",
            )
        )

    if is_ip or not domain_label:
        return homo_meta, flags

    raw_label = domain_label.lower()
    # Strip punycode prefix if possible via unicode decode for confusable comparison
    decoded_label = raw_label
    if raw_label.startswith("xn--"):
        try:
            decoded_label = raw_label.encode("ascii").decode("idna").lower()
        except UnicodeError:
            decoded_label = raw_label

    normalized_label = _normalize_confusables(decoded_label)
    lower_sub = subdomain.lower()

    best_brand: str | None = None
    best_similarity: float = 0.0
    best_reason: str | None = None

    for brand in TOP_SPOOFED_BRANDS:
        # Exact match on primary domain label without punycode/non-ASCII is legitimate brand domain
        if raw_label == brand and not has_punycode and not has_non_ascii:
            continue

        # Case 1: Leet-speak / confusable exact match (e.g. paypa1 -> paypal, rnicrosoft -> microsoft)
        if normalized_label == brand and raw_label != brand:
            best_brand = brand
            best_similarity = 0.99
            best_reason = (
                f"Domain label '{raw_label}' visually mimics '{brand}' using character substitutions."
            )
            break

        # Case 2: Levenshtein edit distance check against top spoofed brands
        dist = _levenshtein_distance(normalized_label, brand)
        max_len = max(len(normalized_label), len(brand))
        similarity = round(1.0 - (dist / max_len), 3) if max_len > 0 else 0.0
        threshold_dist = 1 if len(brand) <= 5 else 2

        if 0 < dist <= threshold_dist and similarity >= 0.72 and similarity > best_similarity:
            best_brand = brand
            best_similarity = similarity
            best_reason = (
                f"Domain '{raw_label}' closely resembles '{brand}' "
                f"(edit distance={dist}, similarity={similarity * 100:.0f}%)."
            )

        # Case 3: Brand impersonation inside compound domain or subdomain (e.g., paypal-verify.com or paypal.evil.com)
        if best_brand is None:
            if (brand in raw_label and raw_label != brand) or (brand in lower_sub):
                best_brand = brand
                best_similarity = 0.85
                best_reason = (
                    f"Hostname embeds protected brand name '{brand}' inside a non-official domain or subdomain."
                )

    if best_brand is not None and best_reason is not None:
        homo_meta["typosquat_match"] = best_brand
        homo_meta["similarity"] = best_similarity
        flags.append(
            _make_flag(
                "Brand Typosquatting / Impersonation",
                "high",
                best_reason,
            )
        )

    return homo_meta, flags


def analyze_live_intel(url: str | None) -> dict[str, Any]:
    """Run all Live Threat Intelligence checks for a URL and return score, flags, and metadata."""
    parsed = normalize_and_extract_url(url)

    empty_metadata: dict[str, Any] = {
        "normalized_url": parsed["normalized_url"],
        "parsed_url": {
            "scheme": parsed["scheme"],
            "subdomain": parsed["subdomain"],
            "domain": parsed["domain"],
            "tld": parsed["tld"],
            "registered_domain": parsed["registered_domain"],
            "hostname": parsed["hostname"],
            "is_ip": parsed["is_ip"],
        },
        "whois": {
            "domain_age_days": None,
            "creation_date": None,
            "registrar": None,
            "status": "skipped",
        },
        "ssl": {
            "https_supported": False,
            "valid": False,
            "issuer": None,
            "subject": None,
            "expires_at": None,
            "days_until_expiry": None,
            "hostname_match": None,
            "self_signed": False,
            "expired": False,
            "error": parsed["error"],
        },
        "redirects": {
            "hop_count": 0,
            "cross_domain": False,
            "final_url": None,
            "chain": [],
            "error": parsed["error"],
        },
        "homoglyph": {
            "has_punycode": False,
            "has_non_ascii": False,
            "typosquat_match": None,
            "similarity": None,
        },
    }

    if not parsed["valid"]:
        if parsed["original_url"]:
            flags = [
                _make_flag(
                    "Invalid or Dangerous URL",
                    "high",
                    parsed["error"] or "URL could not be parsed safely.",
                )
            ]
            return {
                "live_risk_score": 70,
                "flags": flags,
                "metadata": empty_metadata,
            }
        return {
            "live_risk_score": 0,
            "flags": [],
            "metadata": empty_metadata,
        }

    # Run synchronous homoglyph check + 3 concurrent network checks (max 5s each)
    homo_meta, homo_flags = check_homoglyph_and_typosquatting(
        hostname=parsed["hostname"],
        domain_label=parsed["domain"],
        subdomain=parsed["subdomain"],
        is_ip=parsed["is_ip"],
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        whois_future = pool.submit(
            check_whois_age,
            parsed["registered_domain"],
            parsed["is_ip"],
            NETWORK_TIMEOUT_SECONDS,
        )
        ssl_future = pool.submit(
            check_ssl_certificate,
            parsed["hostname"],
            parsed["ascii_hostname"],
            parsed["scheme"],
            parsed["port"],
            parsed["is_ip"],
            NETWORK_TIMEOUT_SECONDS,
        )
        redirect_future = pool.submit(
            check_http_redirects,
            parsed["normalized_url"],
            parsed["registered_domain"],
            NETWORK_TIMEOUT_SECONDS,
            MAX_REDIRECT_HOPS,
        )

        whois_meta, whois_flags = whois_future.result()
        ssl_meta, ssl_flags = ssl_future.result()
        redirect_meta, redirect_flags = redirect_future.result()

    all_flags = homo_flags + whois_flags + ssl_flags + redirect_flags
    raw_score = sum(_SEVERITY_WEIGHTS.get(flag["severity"], 5) for flag in all_flags)
    live_risk_score = max(0, min(100, int(raw_score)))

    metadata = {
        "normalized_url": parsed["normalized_url"],
        "parsed_url": empty_metadata["parsed_url"],
        "whois": whois_meta,
        "ssl": ssl_meta,
        "redirects": redirect_meta,
        "homoglyph": homo_meta,
    }

    return {
        "live_risk_score": live_risk_score,
        "flags": all_flags,
        "metadata": metadata,
    }
