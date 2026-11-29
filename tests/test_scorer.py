"""Unit tests for scorer.py (Unified Risk Scoring Engine)."""

from __future__ import annotations

from scorer import analyze_threat, calculate_final_score, get_verdict, merge_and_sort_flags


def test_weighted_score_url_only_and_url_plus_email() -> None:
    assert calculate_final_score(80, 40, email_risk_score=100, has_email=False, has_url=True) == 60
    # 0.40*80 + 0.35*40 + 0.25*100 = 32 + 14 + 25 = 71
    assert calculate_final_score(80, 40, email_risk_score=100, has_email=True, has_url=True) == 71
    assert calculate_final_score(0, 0, email_risk_score=55, has_email=True, has_url=False) == 55


def test_verdict_mapping_boundaries() -> None:
    assert get_verdict(0)[0] == "Safe"
    assert get_verdict(30)[0] == "Safe"
    assert get_verdict(31)[0] == "Suspicious"
    assert get_verdict(65)[0] == "Suspicious"
    assert get_verdict(66)[0] == "Phishing"
    assert get_verdict(100)[0] == "Phishing"


def test_merge_and_sort_flags_orders_high_medium_low() -> None:
    ml_flags = [
        {"factor": "Low ML", "severity": "low", "detail": "low"},
        {"factor": "High ML", "severity": "high", "detail": "high"},
    ]
    live_flags = [
        {"factor": "Medium Live", "severity": "medium", "detail": "med"},
        {"factor": "High Live", "severity": "high", "detail": "high2"},
    ]
    sorted_flags = merge_and_sort_flags(ml_flags, live_flags)
    assert [f["severity"] for f in sorted_flags] == ["high", "high", "medium", "low"]


def test_analyze_threat_orchestration_with_custom_analyzers() -> None:
    def fake_ml(url, email):
        return {
            "ml_risk_score": 80,
            "email_risk_score": 60 if email else 0,
            "flags": [{"factor": "ML Phish", "severity": "high", "detail": "ml"}],
        }

    def fake_live(url):
        return {
            "live_risk_score": 40,
            "flags": [{"factor": "Young Domain", "severity": "medium", "detail": "live"}],
            "metadata": {"whois": {"domain_age_days": 45}},
        }

    res = analyze_threat(
        url="https://suspicious.example",
        email_text="Urgent action required",
        ml_analyzer=fake_ml,
        live_analyzer=fake_live,
    )
    # 0.40*80 + 0.35*40 + 0.25*60 = 32 + 14 + 15 = 61 -> Suspicious
    assert res["final_score"] == 61
    assert res["verdict"] == "Suspicious"
    assert res["mode"] == "URL + Email"
    assert [f["severity"] for f in res["flags"]] == ["high", "medium"]
