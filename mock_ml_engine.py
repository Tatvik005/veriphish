"""Standalone mock ML URL classifier and email heuristic scanner (Person A interface).

Person A can replace this module directly with their production ML + email scanner
as long as `analyze_ml_and_email(url, email_text)` preserves the shared contract.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import tldextract

_TLD_EXTRACTOR = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)

_SUSPICIOUS_URL_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "password",
    "wallet",
    "suspend",
    "billing",
    "recover",
    "auth",
    "webscr",
)

_HIGH_RISK_TLDS: frozenset[str] = frozenset(
    {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "zip", "work", "loan", "buzz"}
)

_URL_SHORTENERS: frozenset[str] = frozenset(
    {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "rb.gy", "cutt.ly", "shorturl.at"}
)

_URGENCY_PHRASES: tuple[str, ...] = (
    "account suspended",
    "within 24 hours",
    "immediate action",
    "unauthorized login",
    "verify immediately",
    "password expires",
    "action required",
    "account locked",
    "unusual activity",
    "final warning",
    "urgent",
)

_HARVESTING_PHRASES: tuple[str, ...] = (
    "confirm your password",
    "reset your password",
    "verify your account",
    "click here to verify",
    "social security",
    "credit card",
    "wire transfer",
    "bank details",
    "enter your pin",
    "one-time password",
)


def _make_flag(factor: str, severity: str, detail: str) -> dict[str, str]:
    """Build a normalized explainable flag matching the shared integration contract."""
    norm_severity = severity.lower() if severity.lower() in {"low", "medium", "high"} else "low"
    return {
        "factor": factor,
        "severity": norm_severity,
        "detail": detail,
    }


def _is_ip_host(hostname: str) -> bool:
    """Return True if hostname is an IPv4 or IPv6 literal."""
    if not hostname:
        return False
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _score_mock_url(url: str) -> tuple[int, list[dict[str, str]]]:
    """Heuristically simulate Person A's ML URL classifier score and explainable flags."""
    cleaned = url.strip()
    if not cleaned:
        return 0, []

    normalized = cleaned if _SCHEME_RE.match(cleaned) else f"http://{cleaned}"
    try:
        parsed = urlsplit(normalized)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()
        path_and_query = f"{parsed.path or ''}?{parsed.query}" if parsed.query else (parsed.path or "")
    except ValueError:
        return 75, [
            _make_flag(
                "Malformed URL Syntax",
                "high",
                "URL failed standard RFC parsing, a common obfuscation trait in phishing links.",
            )
        ]

    extracted = _TLD_EXTRACTOR(hostname)
    registered_domain = (
        f"{extracted.domain}.{extracted.suffix}".lower()
        if extracted.domain and extracted.suffix
        else hostname
    )
    subdomain_parts = [p for p in extracted.subdomain.split(".") if p and p != "www"]

    score = 0
    flags: list[dict[str, str]] = []

    if _is_ip_host(hostname):
        score += 35
        flags.append(
            _make_flag(
                "Raw IP Address Host",
                "high",
                f"URL uses an IP address ({hostname}) instead of a domain name.",
            )
        )

    if "@" in normalized:
        score += 30
        flags.append(
            _make_flag(
                "URL Credential Obfuscation (@)",
                "high",
                "Contains '@' symbol, which browsers interpret as userinfo before the real host.",
            )
        )

    if registered_domain in _URL_SHORTENERS:
        score += 25
        flags.append(
            _make_flag(
                "URL Shortener Service",
                "medium",
                f"Uses link shortener '{registered_domain}', masking the final destination.",
            )
        )

    if extracted.suffix.lower() in _HIGH_RISK_TLDS:
        score += 20
        flags.append(
            _make_flag(
                "High-Abuse Top-Level Domain",
                "medium",
                f"Domain uses '.{extracted.suffix}' TLD, frequently observed in disposable phishing campaigns.",
            )
        )

    lower_target = f"{hostname}{path_and_query}".lower()
    matched_kw = [kw for kw in _SUSPICIOUS_URL_KEYWORDS if kw in lower_target]
    if matched_kw:
        kw_points = min(30, 10 * len(matched_kw))
        score += kw_points
        severity = "high" if len(matched_kw) >= 3 else "medium"
        flags.append(
            _make_flag(
                "Suspicious Lexical Keywords",
                severity,
                f"URL contains credential/action keywords: {', '.join(matched_kw)}.",
            )
        )

    if len(subdomain_parts) >= 3:
        score += 20
        flags.append(
            _make_flag(
                "Excessive Subdomain Depth",
                "medium",
                f"Hostname uses {len(subdomain_parts)} nested subdomain levels to mimic trusted structure.",
            )
        )

    hyphen_count = hostname.count("-")
    if hyphen_count >= 3:
        score += 15
        flags.append(
            _make_flag(
                "Excessive Hostname Hyphens",
                "medium",
                f"Hostname contains {hyphen_count} hyphens, common in impersonation domains.",
            )
        )

    if "//" in (parsed.path or ""):
        score += 15
        flags.append(
            _make_flag(
                "Double-Slash Path Redirect Pattern",
                "medium",
                "Path contains '//' sequence often used in open-redirect phishing payloads.",
            )
        )

    if len(cleaned) > 120:
        score += 18
        flags.append(
            _make_flag(
                "Abnormally Long URL",
                "medium",
                f"URL length is {len(cleaned)} characters, often used to hide the real host on mobile screens.",
            )
        )
    elif len(cleaned) > 75:
        score += 10
        flags.append(
            _make_flag(
                "Elevated URL Length",
                "low",
                f"URL length ({len(cleaned)} chars) exceeds typical clean link length.",
            )
        )

    if scheme == "http":
        score += 10
        flags.append(
            _make_flag(
                "Cleartext HTTP Scheme",
                "low",
                "URL explicitly requests unencrypted HTTP instead of HTTPS.",
            )
        )

    if hostname:
        digit_ratio = sum(ch.isdigit() for ch in hostname) / len(hostname)
        if digit_ratio > 0.30 and not _is_ip_host(hostname):
            score += 12
            flags.append(
                _make_flag(
                    "High Digit Density in Hostname",
                    "low",
                    f"Hostname consists of {digit_ratio * 100:.0f}% digits, typical of algorithmically generated domains.",
                )
            )

    return max(0, min(100, int(score))), flags


def _score_mock_email(email_text: str) -> tuple[int, list[dict[str, str]]]:
    """Heuristically simulate Person A's email text & HTML link scanner."""
    cleaned = email_text.strip()
    if not cleaned:
        return 0, []

    soup = BeautifulSoup(cleaned, "html.parser")
    plain_text = soup.get_text(" ", strip=True) or cleaned
    lowered = plain_text.lower()

    score = 0
    flags: list[dict[str, str]] = []

    # 1. HTML <a href> visible text vs destination mismatch
    for tag in soup.find_all("a", href=True):
        href = str(tag["href"]).strip()
        visible = tag.get_text(" ", strip=True)
        if "." in visible and href.lower().startswith(("http://", "https://")):
            vis_ext = _TLD_EXTRACTOR(visible)
            href_ext = _TLD_EXTRACTOR(href)
            vis_dom = f"{vis_ext.domain}.{vis_ext.suffix}".lower() if vis_ext.suffix else ""
            href_dom = f"{href_ext.domain}.{href_ext.suffix}".lower() if href_ext.suffix else ""
            if vis_dom and href_dom and vis_dom != href_dom:
                score += 40
                flags.append(
                    _make_flag(
                        "Spoofed Email Hyperlink",
                        "high",
                        f"Visible link text '{vis_dom}' points to a different destination domain '{href_dom}'.",
                    )
                )

    # 2. Urgency & coercion cues
    matched_urgency = [phrase for phrase in _URGENCY_PHRASES if phrase in lowered]
    if matched_urgency:
        pts = min(40, 15 * len(matched_urgency))
        score += pts
        flags.append(
            _make_flag(
                "Email Urgency / Coercion Language",
                "high" if len(matched_urgency) >= 2 else "medium",
                f"Detected pressure/urgency phrases: {', '.join(matched_urgency)}.",
            )
        )

    # 3. Credential / financial harvesting cues
    matched_harvest = [phrase for phrase in _HARVESTING_PHRASES if phrase in lowered]
    if matched_harvest:
        pts = min(40, 20 * len(matched_harvest))
        score += pts
        flags.append(
            _make_flag(
                "Credential / Financial Harvesting Cues",
                "high",
                f"Requests sensitive actions/data: {', '.join(matched_harvest)}.",
            )
        )

    # 4. Embedded URLs inside email body
    embedded_urls = _URL_IN_TEXT_RE.findall(plain_text)
    if len(embedded_urls) >= 3:
        score += 10
        flags.append(
            _make_flag(
                "Multiple Embedded Links in Email",
                "low",
                f"Email body contains {len(embedded_urls)} external HTTP/HTTPS links.",
            )
        )

    # 5. Excessive emphasis (ALL CAPS words or multiple exclamation marks)
    caps_words = [w for w in re.findall(r"[A-Za-z]{4,}", plain_text) if w.isupper()]
    if len(caps_words) >= 3 or plain_text.count("!") >= 3:
        score += 10
        flags.append(
            _make_flag(
                "Aggressive Formatting / Punctuation",
                "low",
                "Email uses excessive ALL-CAPS terms or exclamation marks common in social engineering.",
            )
        )

    return max(0, min(100, int(score))), flags


def analyze_ml_and_email(url: str | None, email_text: str | None) -> dict[str, Any]:
    """Mock Person A ML URL classifier and email heuristic scanner.

    Args:
        url: Target URL to evaluate, or None.
        email_text: Optional raw email body/subject text, or None.

    Returns:
        Dictionary adhering to the shared integration contract:
        {
            "ml_risk_score": int (0..100),
            "email_risk_score": int (0..100, 0 if no email provided),
            "flags": [{"factor": str, "severity": "low"|"medium"|"high", "detail": str}]
        }
    """
    ml_risk_score = 0
    email_risk_score = 0
    flags: list[dict[str, str]] = []

    if url is not None and str(url).strip():
        ml_risk_score, url_flags = _score_mock_url(str(url))
        flags.extend(url_flags)

    if email_text is not None and str(email_text).strip():
        email_risk_score, email_flags = _score_mock_email(str(email_text))
        flags.extend(email_flags)

    return {
        "ml_risk_score": int(ml_risk_score),
        "email_risk_score": int(email_risk_score),
        "flags": flags,
    }
