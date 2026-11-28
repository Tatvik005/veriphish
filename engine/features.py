"""URL lexical and structural feature extraction for phishing detection."""

from __future__ import annotations

from collections import Counter
import math
import re
from urllib.parse import urlsplit

import tldextract

SUSPICIOUS_WORDS: tuple[str, ...] = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "signin",
    "paypal",
    "wallet",
    "suspend",
    "free",
)

FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "url_entropy",
    "dot_count",
    "hyphen_count",
    "at_symbol",
    "double_slash_in_path",
    "subdomain_depth",
    "has_ip_address",
    "digit_ratio",
    "special_char_count",
    "suspicious_word_count",
    "uses_https",
)

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_IPV4_RE = re.compile(
    r"(?:^|[^\d.])"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}"
    r"(?:$|[^\d.])"
)
_SPECIAL_CHARS = "?=&_%"

# Disable network suffix-list fetching and disk caching so extraction works offline.
_TLD_EXTRACTOR = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())


def _normalize_url(raw_url: object) -> str:
    """Strip whitespace and prepend http:// when no scheme is present."""
    if raw_url is None:
        return ""
    cleaned = str(raw_url).strip()
    if not cleaned:
        return ""
    if not _SCHEME_RE.match(cleaned):
        return f"http://{cleaned}"
    return cleaned


def _safe_split_url(url: str) -> tuple[str, str, str, str]:
    """Safely extract (scheme, hostname, path, query) without raising on malformed URLs."""
    if not url:
        return "", "", "", ""

    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        path = parsed.path or ""
        query = parsed.query or ""
        try:
            hostname = (parsed.hostname or "").lower()
        except ValueError:
            hostname = _extract_fallback_hostname(parsed.netloc)
        return scheme, hostname, path, query
    except ValueError:
        # Fallback for severely malformed brackets/ports
        scheme = ""
        rest = url
        if "://" in url:
            scheme_part, rest = url.split("://", 1)
            scheme = scheme_part.lower()
        base_part, has_q, query = rest.partition("?")
        if not has_q:
            query = ""
        authority, _, path_rest = base_part.partition("/")
        path = f"/{path_rest}" if path_rest or "/" in base_part else ""
        hostname = _extract_fallback_hostname(authority)
        return scheme, hostname, path, query


def _extract_fallback_hostname(netloc: str) -> str:
    """Extract a best-effort lowercase hostname from a raw netloc string."""
    if not netloc:
        return ""
    host_port = netloc.rsplit("@", 1)[-1]
    if host_port.startswith("["):
        end_bracket = host_port.find("]")
        if end_bracket != -1:
            return host_port[1:end_bracket].lower()
    return host_port.split(":", 1)[0].strip("[]").lower()


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character, rounded to 4 decimals."""
    length = len(text)
    if length == 0:
        return 0.0
    counts = Counter(text)
    entropy = -sum((count / length) * math.log2(count / length) for count in counts.values())
    return round(entropy, 4)


def _strip_leading_www(hostname: str) -> str:
    """Strip a single leading 'www.' prefix (case-insensitive) from hostname."""
    if hostname.lower().startswith("www."):
        return hostname[4:]
    return hostname


def _compute_subdomain_depth(hostname: str) -> int:
    """Count subdomain labels using offline tldextract, ignoring leading 'www'."""
    normalized_host = _strip_leading_www(hostname.lower()) if hostname else ""
    if not normalized_host:
        return 0
    try:
        extracted = _TLD_EXTRACTOR(normalized_host)
        if not extracted.subdomain:
            return 0
        parts = [part for part in extracted.subdomain.split(".") if part]
        if parts and parts[0].lower() == "www":
            parts = parts[1:]
        return len(parts)
    except Exception:
        if _IPV4_RE.search(normalized_host):
            return 0
        parts = [part for part in normalized_host.split(".") if part]
        if parts and parts[0].lower() == "www":
            parts = parts[1:]
        return max(0, len(parts) - 2)


def extract_url_features(raw_url: str) -> tuple[dict[str, int | float], list[str]]:
    """Extract lexical/structural URL features and human-readable risk flags.

    Returns:
        A tuple of (features_dict, risk_flags_list).
    """
    normalized_url = _normalize_url(raw_url)
    if not normalized_url:
        empty_features: dict[str, int | float] = {
            "url_length": 0,
            "hostname_length": 0,
            "path_length": 0,
            "url_entropy": 0.0,
            "dot_count": 0,
            "hyphen_count": 0,
            "at_symbol": 0,
            "double_slash_in_path": 0,
            "subdomain_depth": 0,
            "has_ip_address": 0,
            "digit_ratio": 0.0,
            "special_char_count": 0,
            "suspicious_word_count": 0,
            "uses_https": 0,
        }
        return empty_features, []

    scheme, raw_hostname, path, query = _safe_split_url(normalized_url)
    uses_https = 1 if scheme == "https" else 0
    hostname = _strip_leading_www(raw_hostname)

    query_suffix = f"?{query}" if query else ""
    normalized_target = f"{hostname}{path}{query_suffix}"
    lower_target = normalized_target.lower()
    lower_url = normalized_url.lower()

    url_length = len(normalized_target)
    hostname_length = len(hostname)
    path_length = len(path)
    url_entropy = _shannon_entropy(normalized_target)
    dot_count = normalized_target.count(".")
    hyphen_count = hostname.count("-")
    at_symbol = 1 if "@" in normalized_url else 0
    double_slash_in_path = 1 if "//" in path else 0
    subdomain_depth = _compute_subdomain_depth(hostname)
    has_ip_address = 1 if _IPV4_RE.search(hostname or normalized_target) else 0
    digit_count = sum(1 for ch in normalized_target if ch.isdigit())
    digit_ratio = round(digit_count / url_length, 4) if url_length > 0 else 0.0
    special_char_count = sum(normalized_target.count(ch) for ch in _SPECIAL_CHARS)
    matched_words = [
        word for word in SUSPICIOUS_WORDS if word in (lower_target or lower_url)
    ]
    suspicious_word_count = len(matched_words)

    features: dict[str, int | float] = {
        "url_length": url_length,
        "hostname_length": hostname_length,
        "path_length": path_length,
        "url_entropy": url_entropy,
        "dot_count": dot_count,
        "hyphen_count": hyphen_count,
        "at_symbol": at_symbol,
        "double_slash_in_path": double_slash_in_path,
        "subdomain_depth": subdomain_depth,
        "has_ip_address": has_ip_address,
        "digit_ratio": digit_ratio,
        "special_char_count": special_char_count,
        "suspicious_word_count": suspicious_word_count,
        "uses_https": uses_https,
    }

    flags: list[str] = []
    if has_ip_address:
        flags.append("URL uses a raw IPv4 address instead of a domain name.")
    if at_symbol:
        flags.append("URL contains an '@' symbol, which can obscure the destination host.")
    if subdomain_depth >= 3:
        flags.append(f"Excessive subdomain depth ({subdomain_depth} levels).")
    if url_entropy > 4.3:
        flags.append(f"High URL character entropy ({url_entropy:.4f}).")
    if hyphen_count >= 3:
        flags.append(f"Hostname contains excessive hyphens ({hyphen_count}).")
    if double_slash_in_path:
        flags.append("URL path contains a '//' redirect pattern.")
    if matched_words:
        flags.append(f"Contains suspicious keyword(s): {', '.join(matched_words)}.")

    return features, flags
