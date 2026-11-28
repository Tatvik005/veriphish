"""Unit tests for engine.features."""

from __future__ import annotations

import pytest

from engine.features import FEATURE_NAMES, extract_url_features


def test_normal_https_url() -> None:
    url = "https://www.google.com/search?q=python"
    features, flags = extract_url_features(url)

    normalized_target = "google.com/search?q=python"
    assert tuple(features.keys()) == FEATURE_NAMES
    assert features["url_length"] == len(normalized_target)
    assert features["hostname_length"] == len("google.com")
    assert features["path_length"] == len("/search")
    assert features["dot_count"] == 1
    assert features["hyphen_count"] == 0
    assert features["at_symbol"] == 0
    assert features["double_slash_in_path"] == 0
    assert features["subdomain_depth"] == 0
    assert features["has_ip_address"] == 0
    assert features["special_char_count"] == 2  # '?' and '='
    assert features["suspicious_word_count"] == 0
    assert features["uses_https"] == 1
    assert 0.0 <= features["digit_ratio"] <= 1.0
    assert features["url_entropy"] > 0.0
    assert flags == []


def test_www_normalization_produces_identical_features() -> None:
    assert extract_url_features("https://github.com")[0] == extract_url_features(
        "https://www.github.com"
    )[0]
    assert extract_url_features("https://github.com/user/repo?tab=stars")[0] == (
        extract_url_features("https://WWW.github.com/user/repo?tab=stars")[0]
    )


def test_obvious_phishing_url_triggers_features_and_flags() -> None:
    url = (
        "http://secure-login-verify-paypal.accounts.sub1.sub2.example.com"
        "//confirm/signin?user=a@b&id=12345_99%20"
    )
    features, flags = extract_url_features(url)

    assert features["uses_https"] == 0
    assert features["at_symbol"] == 1
    assert features["double_slash_in_path"] == 1
    assert features["hyphen_count"] == 3
    assert features["subdomain_depth"] == 4  # secure-login-verify-paypal.accounts.sub1.sub2
    assert features["suspicious_word_count"] >= 5  # secure, login, verify, paypal, account, confirm, signin
    assert features["special_char_count"] == 6  # ?, =, &, =, _, %
    assert features["url_entropy"] > 4.3
    assert any("@" in flag for flag in flags)
    assert any("subdomain" in flag.lower() for flag in flags)
    assert any("hyphen" in flag.lower() for flag in flags)
    assert any("entropy" in flag.lower() for flag in flags)
    assert any("suspicious keyword" in flag.lower() for flag in flags)
    assert any("//" in flag for flag in flags)


def test_url_missing_scheme_prepends_http() -> None:
    features, flags = extract_url_features("  google.com  ")

    assert features["url_length"] == len("google.com")
    assert features["hostname_length"] == len("google.com")
    assert features["path_length"] == 0
    assert features["uses_https"] == 0
    assert features["subdomain_depth"] == 0
    assert features["has_ip_address"] == 0
    assert flags == []


def test_raw_ip_url() -> None:
    url = "http://192.168.1.45:8080/login/verify.php"
    features, flags = extract_url_features(url)

    assert features["has_ip_address"] == 1
    assert features["hostname_length"] == len("192.168.1.45")
    assert features["subdomain_depth"] == 0
    assert features["suspicious_word_count"] == 2  # login, verify
    assert features["uses_https"] == 0
    assert any("ip" in flag.lower() for flag in flags)
    assert any("suspicious keyword" in flag.lower() for flag in flags)


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   \t\n  ",
        "://",
        "http://[invalid-ipv6",
        "http://example.com:99999/weird path?a=1&b=§",
        "not a valid url at all /// ???",
        "🚀🔥💀://weird.example/测试",
    ],
)
def test_empty_and_malformed_inputs_do_not_raise(bad_input: str) -> None:
    features, flags = extract_url_features(bad_input)

    assert tuple(features.keys()) == FEATURE_NAMES
    assert isinstance(flags, list)
    for key, value in features.items():
        assert isinstance(value, (int, float)), f"{key} should be int or float"
