"""Email text and HTML link scanner for phishing indicators."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup
import tldextract

URGENCY_PHRASES: tuple[str, ...] = (
    "account suspended",
    "within 24 hours",
    "immediate action",
    "unauthorized login",
    "verify immediately",
    "password expires",
)

HARVESTING_PHRASES: tuple[str, ...] = (
    "confirm your password",
    "social security",
    "credit card",
    "wire transfer",
    "click here to verify",
)

_URL_REGEX = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)
_ANGLE_URL_REGEX = re.compile(r"<(https?://[^>\s]+)>", re.IGNORECASE)
_DOMAIN_OR_URL_TEXT_RE = re.compile(
    r"^(?:https?://)?[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(?:[:/?#]\S*)?$"
)
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

# Offline PSL extraction without network requests or disk cache.
_TLD_EXTRACTOR = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())


def _extract_registered_domain(text: str) -> str:
    """Return the registered domain (domain.suffix) or IP host for a URL/domain."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    extracted = _TLD_EXTRACTOR(cleaned)
    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}".lower()
    if extracted.domain:
        return extracted.domain.lower()
    return ""


def _looks_like_url_or_domain(text: str) -> bool:
    """Return True if visible anchor text resembles a URL or domain name."""
    candidate = text.strip().rstrip(".,;:!?")
    if not candidate or any(ch.isspace() for ch in candidate) or "@" in candidate:
        return False
    if not _DOMAIN_OR_URL_TEXT_RE.match(candidate):
        return False
    extracted = _TLD_EXTRACTOR(candidate)
    return bool(extracted.domain and extracted.suffix)


def _is_web_href(href: str) -> bool:
    """Return True if an anchor href points to a web URL rather than mailto/fragment/js."""
    stripped = href.strip()
    if not stripped or stripped.startswith("#"):
        return False
    lowered = stripped.lower()
    if lowered.startswith(("http://", "https://")):
        return True
    if _SCHEME_RE.match(lowered):
        return False
    return "." in stripped


def _has_excessive_subject_emphasis(subject: str) -> bool:
    """Detect excessive ALL-CAPS or exclamation marks in an email subject."""
    if not subject:
        return False
    if subject.count("!") >= 2:
        return True

    alpha_chars = [ch for ch in subject if ch.isalpha()]
    if len(alpha_chars) >= 6:
        upper_ratio = sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
        if upper_ratio >= 0.6:
            return True

    long_caps_words = [
        word for word in re.findall(r"[A-Za-z]{3,}", subject) if word.isupper()
    ]
    return len(long_caps_words) >= 2


def analyze_email_text(subject: str, body: str) -> dict[str, object]:
    """Analyze an email subject and plain/HTML body for phishing risk signals.

    Returns:
        Dictionary with 'email_risk_score' (0.0-100.0), 'extracted_urls', and 'flags'.
    """
    safe_subject = "" if subject is None else str(subject).strip()
    safe_body = "" if body is None else str(body)

    if not safe_subject and not safe_body.strip():
        return {
            "email_risk_score": 0.0,
            "extracted_urls": [],
            "flags": [],
        }

    soup = BeautifulSoup(safe_body, "html.parser")

    urls_seen: dict[str, None] = {}
    flags: list[str] = []
    risk_score = 0.0

    # 1. Inspect HTML <a href="..."> tags for URLs and domain spoofing mismatches.
    for tag in soup.find_all("a", href=True):
        raw_href = str(tag["href"]).strip()
        if _is_web_href(raw_href):
            urls_seen.setdefault(raw_href, None)

        visible_text = tag.get_text(" ", strip=True)
        if _looks_like_url_or_domain(visible_text) and _is_web_href(raw_href):
            visible_domain = _extract_registered_domain(visible_text)
            href_domain = _extract_registered_domain(raw_href)
            if visible_domain and href_domain and visible_domain != href_domain:
                risk_score += 40.0
                flags.append(
                    f"Spoofed link text: visible domain '{visible_domain}' "
                    f"does not match href domain '{href_domain}' ({raw_href})."
                )

    # 2. Extract URLs via regex from visible text and plain-text angle-bracketed links.
    plain_text = soup.get_text(" ", strip=True)
    for match in _URL_REGEX.findall(plain_text):
        cleaned_url = match.rstrip(".,;:!?")
        if cleaned_url:
            urls_seen.setdefault(cleaned_url, None)
    for match in _ANGLE_URL_REGEX.findall(safe_body):
        cleaned_url = match.rstrip(".,;:!?")
        if cleaned_url:
            urls_seen.setdefault(cleaned_url, None)

    # 3. Heuristic checks on combined subject + visible body text.
    combined_lower = f"{safe_subject}\n{plain_text or safe_body}".lower()

    matched_urgency = [phrase for phrase in URGENCY_PHRASES if phrase in combined_lower]
    if matched_urgency:
        urgency_points = min(45.0, 15.0 * len(matched_urgency))
        risk_score += urgency_points
        flags.append(
            f"Urgency/threat language detected ({', '.join(matched_urgency)}) "
            f"[+{int(urgency_points)}]."
        )

    matched_harvesting = [
        phrase for phrase in HARVESTING_PHRASES if phrase in combined_lower
    ]
    if matched_harvesting:
        harvesting_points = min(30.0, 15.0 * len(matched_harvesting))
        risk_score += harvesting_points
        flags.append(
            f"Credential/financial harvesting keywords detected "
            f"({', '.join(matched_harvesting)}) [+{int(harvesting_points)}]."
        )

    if _has_excessive_subject_emphasis(safe_subject):
        risk_score += 10.0
        flags.append("Excessive ALL-CAPS or exclamation marks in subject line [+10].")

    capped_score = min(100.0, max(0.0, float(risk_score)))
    return {
        "email_risk_score": capped_score,
        "extracted_urls": list(urls_seen.keys()),
        "flags": flags,
    }
