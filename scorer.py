"""Unified Risk Scoring Engine combining Person A (ML/Email) and Person B (Live Intel)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from live_intel import analyze_live_intel
from mock_ml_engine import analyze_ml_and_email

_SEVERITY_ORDER: dict[str, int] = {
    "high": 0,
    "medium": 1,
    "low": 2,
}

VERDICT_COLORS: dict[str, str] = {
    "Safe": "#22c55e",
    "Suspicious": "#f59e0b",
    "Phishing": "#ef4444",
}


def calculate_final_score(
    ml_risk_score: int | float,
    live_risk_score: int | float,
    email_risk_score: int | float = 0,
    has_email: bool = False,
    has_url: bool = True,
) -> int:
    """Compute weighted Final Risk Score (0-100).

    Weights:
    - URL only: 50% ML score + 50% Live Intel score
    - URL + Email: 40% ML score + 35% Live Intel score + 25% Email score
    - Email only (no URL provided): 100% Email score
    """
    ml = max(0.0, min(100.0, float(ml_risk_score)))
    live = max(0.0, min(100.0, float(live_risk_score)))
    email = max(0.0, min(100.0, float(email_risk_score)))

    if has_url and has_email:
        weighted = (0.40 * ml) + (0.35 * live) + (0.25 * email)
    elif has_url:
        weighted = (0.50 * ml) + (0.50 * live)
    elif has_email:
        weighted = email
    else:
        weighted = 0.0

    return max(0, min(100, int(round(weighted))))


def get_verdict(score: int | float) -> tuple[str, str]:
    """Map a 0-100 risk score to (Verdict, Hex Color).

    0-30 = Safe (Green)
    31-65 = Suspicious (Orange)
    66-100 = Phishing (Red)
    """
    bounded = max(0.0, min(100.0, float(score)))
    if bounded <= 30.0:
        return "Safe", VERDICT_COLORS["Safe"]
    if bounded <= 65.0:
        return "Suspicious", VERDICT_COLORS["Suspicious"]
    return "Phishing", VERDICT_COLORS["Phishing"]


def merge_and_sort_flags(
    ml_flags: list[dict[str, Any]] | None = None,
    live_flags: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Merge explainable flags from Person A and Person B, sorted high -> medium -> low."""
    merged: list[dict[str, str]] = []

    for source_name, flag_list in (("ML / Email", ml_flags or []), ("Live Intel", live_flags or [])):
        for item in flag_list:
            if not isinstance(item, dict):
                continue
            severity = str(item.get("severity", "low")).lower()
            if severity not in _SEVERITY_ORDER:
                severity = "low"
            merged.append(
                {
                    "factor": str(item.get("factor", "Risk Indicator")),
                    "severity": severity,
                    "detail": str(item.get("detail", "")),
                    "source": str(item.get("source", source_name)),
                }
            )

    merged.sort(key=lambda flag: _SEVERITY_ORDER.get(flag["severity"], 3))
    return merged


def analyze_threat(
    url: str | None,
    email_text: str | None = None,
    ml_analyzer: Callable[[str | None, str | None], dict[str, Any]] | None = None,
    live_analyzer: Callable[[str | None], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run end-to-end threat analysis combining Person A and Person B engines."""
    resolved_ml = ml_analyzer if ml_analyzer is not None else analyze_ml_and_email
    resolved_live = live_analyzer if live_analyzer is not None else analyze_live_intel

    clean_url = url.strip() if url and str(url).strip() else None
    clean_email = email_text.strip() if email_text and str(email_text).strip() else None

    has_url = clean_url is not None
    has_email = clean_email is not None

    ml_result = resolved_ml(clean_url, clean_email)
    ml_score = int(max(0, min(100, int(ml_result.get("ml_risk_score", 0)))))
    email_score = int(max(0, min(100, int(ml_result.get("email_risk_score", 0))))) if has_email else 0
    ml_flags = list(ml_result.get("flags", []))

    if has_url:
        live_result = resolved_live(clean_url)
        live_score = int(max(0, min(100, int(live_result.get("live_risk_score", 0)))))
        live_flags = list(live_result.get("flags", []))
        metadata = live_result.get("metadata", {})
    else:
        live_score = 0
        live_flags = []
        metadata = {}

    final_score = calculate_final_score(
        ml_risk_score=ml_score,
        live_risk_score=live_score,
        email_risk_score=email_score,
        has_email=has_email,
        has_url=has_url,
    )
    verdict, verdict_color = get_verdict(final_score)
    sorted_flags = merge_and_sort_flags(ml_flags, live_flags)

    mode = "URL + Email" if (has_url and has_email) else ("URL Only" if has_url else ("Email Only" if has_email else "Empty"))

    return {
        "url": clean_url or "",
        "has_url": has_url,
        "has_email": has_email,
        "mode": mode,
        "final_score": final_score,
        "verdict": verdict,
        "verdict_color": verdict_color,
        "ml_risk_score": ml_score,
        "live_risk_score": live_score,
        "email_risk_score": email_score,
        "flags": sorted_flags,
        "metadata": metadata,
        "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
