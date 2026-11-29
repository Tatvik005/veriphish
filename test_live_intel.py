"""Unit tests for live_intel.py with mocked network calls."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import socket
import ssl
from unittest.mock import MagicMock, patch

import requests

from live_intel import (
    analyze_live_intel,
    check_homoglyph_and_typosquatting,
    check_http_redirects,
    check_ssl_certificate,
    check_whois_age,
    normalize_and_extract_url,
)


def test_normalize_and_extract_url_handles_valid_and_malformed() -> None:
    valid = normalize_and_extract_url("sub.portal.example.co.uk/login?a=1")
    assert valid["valid"] is True
    assert valid["scheme"] == "http"
    assert valid["subdomain"] == "sub.portal"
    assert valid["domain"] == "example"
    assert valid["tld"] == "co.uk"
    assert valid["registered_domain"] == "example.co.uk"

    bad_scheme = normalize_and_extract_url("javascript:alert(1)")
    assert bad_scheme["valid"] is False

    empty = normalize_and_extract_url("   ")
    assert empty["valid"] is False


def test_whois_age_flags_new_and_young_domains_and_redacted() -> None:
    now = datetime.now(timezone.utc)

    with patch("live_intel.whois.whois", return_value={"creation_date": now - timedelta(days=10), "registrar": "TestReg"}):
        meta, flags = check_whois_age("brandnew-phish.com")
    assert meta["domain_age_days"] in {9, 10}
    assert any(f["severity"] == "high" and "30" in f["factor"] for f in flags)

    with patch("live_intel.whois.whois", return_value={"creation_date": [now - timedelta(days=90)]}):
        meta_med, flags_med = check_whois_age("young-domain.com")
    assert meta_med["domain_age_days"] in {89, 90}
    assert any(f["severity"] == "medium" and "180" in f["factor"] for f in flags_med)

    with patch("live_intel.whois.whois", return_value={"creation_date": None}):
        meta_red, flags_red = check_whois_age("redacted-domain.com")
    assert meta_red["status"] == "redacted"
    assert any(f["severity"] == "low" for f in flags_red)


def test_ssl_certificate_self_signed_and_missing() -> None:
    with patch(
        "live_intel.socket.create_connection",
        side_effect=ssl.SSLCertVerificationError(18, "self-signed certificate"),
    ):
        meta, flags = check_ssl_certificate("bad-cert.example", "bad-cert.example", "https")
    assert meta["valid"] is False
    assert meta["self_signed"] is True
    assert any(f["severity"] == "high" and "Self-Signed" in f["factor"] for f in flags)

    with patch("live_intel.socket.create_connection", side_effect=socket.timeout("timed out")):
        meta_down, flags_down = check_ssl_certificate("dead.example", "dead.example", "https")
    assert meta_down["https_supported"] is False
    assert any(f["severity"] == "high" and "Missing" in f["factor"] for f in flags_down)


def test_http_redirect_chain_flags_excessive_and_cross_domain() -> None:
    hop1 = MagicMock(url="http://short.ly/abc", status_code=301)
    hop2 = MagicMock(url="https://tracker.net/step1", status_code=302)
    hop3 = MagicMock(url="https://bounce.org/step2", status_code=302)
    final_resp = MagicMock(url="https://evil-dest.xyz/login", status_code=200, history=[hop1, hop2, hop3])
    final_resp.__enter__ = MagicMock(return_value=final_resp)
    final_resp.__exit__ = MagicMock(return_value=False)

    with patch("live_intel.requests.Session.get", return_value=final_resp):
        meta, flags = check_http_redirects("http://short.ly/abc", "short.ly")

    assert meta["hop_count"] == 3
    assert meta["cross_domain"] is True
    assert len(meta["chain"]) == 4
    assert any("Redirect" in f["factor"] for f in flags)
    assert any("Cross-Domain" in f["factor"] for f in flags)


def test_http_redirect_too_many_redirects_handled_gracefully() -> None:
    partial_resp = MagicMock(url="https://loop.example/5", status_code=302, history=[])
    exc = requests.TooManyRedirects("Exceeded 5 redirects", response=partial_resp)
    with patch("live_intel.requests.Session.get", side_effect=exc):
        meta, flags = check_http_redirects("https://loop.example/0", "loop.example")
    assert meta["hop_count"] >= 1
    assert any(f["severity"] == "high" for f in flags)


def test_homoglyph_and_typosquatting_detection() -> None:
    homo, flags_puny = check_homoglyph_and_typosquatting("xn--pypal-9qa.com", "xn--pypal-9qa", "", False)
    assert homo["has_punycode"] is True
    assert any(f["severity"] == "high" for f in flags_puny)

    typo, flags_typo = check_homoglyph_and_typosquatting("paypa1.com", "paypa1", "", False)
    assert typo["typosquat_match"] == "paypal"
    assert any(f["severity"] == "high" for f in flags_typo)

    legit, flags_legit = check_homoglyph_and_typosquatting("accounts.google.com", "google", "accounts", False)
    assert legit["typosquat_match"] is None
    assert flags_legit == []


def test_analyze_live_intel_end_to_end_mocked() -> None:
    with (
        patch("live_intel.check_whois_age", return_value=({"domain_age_days": 5, "creation_date": "2026-11-24", "registrar": "Reg", "status": "ok"}, [{"factor": "Newly Registered Domain (< 30 Days)", "severity": "high", "detail": "5 days old"}])),
        patch("live_intel.check_ssl_certificate", return_value=({"https_supported": False, "valid": False, "issuer": None, "subject": None, "expires_at": None, "days_until_expiry": None, "hostname_match": None, "self_signed": False, "expired": False, "error": "timeout"}, [{"factor": "Missing or Unreachable SSL/TLS", "severity": "high", "detail": "No SSL"}])),
        patch("live_intel.check_http_redirects", return_value=({"hop_count": 0, "cross_domain": False, "final_url": "http://paypa1.com", "chain": [], "error": None}, [])),
    ):
        res = analyze_live_intel("http://paypa1.com")

    assert 60 <= res["live_risk_score"] <= 100
    assert len(res["flags"]) >= 3
    assert res["metadata"]["whois"]["domain_age_days"] == 5
