"""Unit tests for engine.email_scanner."""

from __future__ import annotations

from engine.email_scanner import analyze_email_text


def test_benign_newsletter() -> None:
    subject = "Weekly Engineering Digest - Issue 42"
    body = """
    <html>
      <body>
        <p>Hello team, here are this week's articles.</p>
        <p>Read the <a href="https://engineering.example.com/posts/42">full newsletter</a>
        or visit https://engineering.example.com/archive for past issues.</p>
      </body>
    </html>
    """
    result = analyze_email_text(subject, body)

    assert result["email_risk_score"] == 0.0
    assert result["flags"] == []
    assert result["extracted_urls"] == [
        "https://engineering.example.com/posts/42",
        "https://engineering.example.com/archive",
    ]


def test_html_spoofed_link_email() -> None:
    subject = "Security notice"
    body = """
    <html>
      <body>
        <p>Please sign in via
        <a href="http://evil-phish.example.org/login">https://paypal.com/signin</a>
        to review your recent activity.</p>
      </body>
    </html>
    """
    result = analyze_email_text(subject, body)

    assert result["email_risk_score"] == 40.0
    assert "http://evil-phish.example.org/login" in result["extracted_urls"]
    assert any("paypal.com" in flag and "example.org" in flag for flag in result["flags"])


def test_plain_text_urgency_phishing_email_and_score_cap() -> None:
    subject = "URGENT ACTION REQUIRED!! ACCOUNT SUSPENDED"
    body = (
        "Unauthorized login detected. Your account suspended unless you act within 24 hours. "
        "Verify immediately and confirm your password and credit card or send a wire transfer "
        "at https://verify-login.bad-domain.com/reset and https://verify-login.bad-domain.com/reset."
    )
    result = analyze_email_text(subject, body)

    # Urgency cap (+45) + harvesting cap (+30) + subject emphasis (+10) = 85.0
    assert result["email_risk_score"] == 85.0
    assert result["extracted_urls"] == ["https://verify-login.bad-domain.com/reset"]
    assert any("urgency/threat" in flag.lower() for flag in result["flags"])
    assert any("harvesting" in flag.lower() for flag in result["flags"])
    assert any("subject" in flag.lower() for flag in result["flags"])


def test_score_capped_at_100() -> None:
    subject = "IMMEDIATE ACTION REQUIRED!!!"
    body = """
    <html><body>
      <p>Account suspended! Unauthorized login within 24 hours. Verify immediately!</p>
      <p>Confirm your password and credit card at
      <a href="http://steal.example.net/auth">bank.com</a>.</p>
    </body></html>
    """
    result = analyze_email_text(subject, body)

    # 40 (spoofed link) + 45 (urgency cap) + 30 (harvesting cap) + 10 (subject) -> capped at 100.0
    assert result["email_risk_score"] == 100.0
    assert isinstance(result["email_risk_score"], float)


def test_empty_and_none_inputs() -> None:
    for subj, bdy in [("", ""), ("   ", "   "), (None, None)]:
        result = analyze_email_text(subj, bdy)  # type: ignore[arg-type]
        assert result == {
            "email_risk_score": 0.0,
            "extracted_urls": [],
            "flags": [],
        }
