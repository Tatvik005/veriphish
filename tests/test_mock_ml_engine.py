"""Unit tests for mock_ml_engine.py (Person A shared integration contract)."""

from __future__ import annotations

from mock_ml_engine import analyze_ml_and_email


def test_contract_structure_and_empty_inputs() -> None:
    res = analyze_ml_and_email(None, None)
    assert set(res.keys()) == {"ml_risk_score", "email_risk_score", "flags"}
    assert res["ml_risk_score"] == 0
    assert res["email_risk_score"] == 0
    assert res["flags"] == []


def test_url_only_sets_email_score_to_zero() -> None:
    res = analyze_ml_and_email("http://192.168.1.10/login/verify", None)
    assert isinstance(res["ml_risk_score"], int)
    assert 0 < res["ml_risk_score"] <= 100
    assert res["email_risk_score"] == 0
    assert len(res["flags"]) >= 2
    for flag in res["flags"]:
        assert set(flag.keys()) == {"factor", "severity", "detail"}
        assert flag["severity"] in {"low", "medium", "high"}


def test_email_and_url_flags_triggered() -> None:
    email = (
        "URGENT! Your account suspended within 24 hours. "
        "Confirm your password and credit card at "
        '<a href="http://evil-steal.tk/auth">https://paypal.com</a>.'
    )
    res = analyze_ml_and_email("http://paypa1-login.tk/confirm", email)
    assert res["ml_risk_score"] > 30
    assert res["email_risk_score"] > 50
    assert any(flag["severity"] == "high" for flag in res["flags"])
