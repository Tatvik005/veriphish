"""VeriPhish SOC Dashboard — Explainable Phishing URL & Email Threat Analyzer."""

from __future__ import annotations

import html
import io
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from scorer import analyze_threat

st.set_page_config(
    page_title="VeriPhish SOC | Threat Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

_SOC_CSS = """
<style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    .soc-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .soc-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: 0.02em;
    }
    .soc-subtitle {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .verdict-box {
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        text-align: center;
        margin-top: 0.5rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .metric-card {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.2rem;
    }
    .flag-card {
        background-color: #111827;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        border: 1px solid #1f2937;
    }
    .flag-high { border-left: 4px solid #ef4444; }
    .flag-medium { border-left: 4px solid #f59e0b; }
    .flag-low { border-left: 4px solid #38bdf8; }
    .sev-badge {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 0.5rem;
    }
    .sev-high { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid #ef4444; }
    .sev-medium { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid #f59e0b; }
    .sev-low { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid #38bdf8; }
    .src-badge {
        display: inline-block;
        padding: 0.12rem 0.48rem;
        border-radius: 6px;
        font-size: 0.72rem;
        background: #1e293b;
        color: #cbd5e1;
        border: 1px solid #334155;
        float: right;
    }
    .flag-factor {
        font-weight: 600;
        color: #f8fafc;
        font-size: 0.96rem;
    }
    .flag-detail {
        color: #cbd5e1;
        font-size: 0.88rem;
        margin-top: 0.35rem;
        line-height: 1.4;
    }
</style>
"""
st.markdown(_SOC_CSS, unsafe_allow_html=True)


def _build_risk_gauge(score: int, verdict: str, verdict_color: str) -> go.Figure:
    """Create a SOC-themed Plotly 0-100 risk gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": f"Threat Score ({verdict})", "font": {"size": 16, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": verdict_color, "thickness": 0.28},
                "bgcolor": "#0f172a",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 30], "color": "rgba(34, 197, 94, 0.22)"},
                    {"range": [30, 65], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.78,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=270,
        margin=dict(l=20, r=20, t=45, b=15),
        font={"color": "#e2e8f0"},
    )
    return fig


def _render_flag_card(flag: dict[str, str]) -> str:
    """Return HTML markup for a color-coded risk factor card."""
    severity = flag.get("severity", "low").lower()
    if severity not in {"high", "medium", "low"}:
        severity = "low"
    factor = html.escape(flag.get("factor", "Indicator"))
    detail = html.escape(flag.get("detail", ""))
    source = html.escape(flag.get("source", "Engine"))

    return (
        f'<div class="flag-card flag-{severity}">'
        f'<span class="src-badge">{source}</span>'
        f'<span class="sev-badge sev-{severity}">{severity}</span>'
        f'<span class="flag-factor">{factor}</span>'
        f'<div class="flag-detail">{detail}</div>'
        f"</div>"
    )


def _generate_csv_report(result: dict[str, Any]) -> str:
    """Build a downloadable CSV summary + flags report for a single scan."""
    meta = result.get("metadata", {})
    whois_meta = meta.get("whois", {})
    ssl_meta = meta.get("ssl", {})
    redir_meta = meta.get("redirects", {})
    flags_summary = "; ".join(
        f"[{f['severity'].upper()}] {f['factor']}: {f['detail']}" for f in result.get("flags", [])
    ) or "None"

    row = {
        "scanned_at": result.get("scanned_at", ""),
        "mode": result.get("mode", ""),
        "url": result.get("url", ""),
        "final_score": result.get("final_score", 0),
        "verdict": result.get("verdict", ""),
        "ml_risk_score": result.get("ml_risk_score", 0),
        "live_risk_score": result.get("live_risk_score", 0),
        "email_risk_score": result.get("email_risk_score", 0),
        "domain_age_days": whois_meta.get("domain_age_days"),
        "whois_status": whois_meta.get("status"),
        "ssl_valid": ssl_meta.get("valid"),
        "ssl_issuer": ssl_meta.get("issuer"),
        "ssl_expires_at": ssl_meta.get("expires_at"),
        "redirect_hops": redir_meta.get("hop_count"),
        "cross_domain_redirect": redir_meta.get("cross_domain"),
        "final_destination_url": redir_meta.get("final_url"),
        "flags": flags_summary,
    }
    return pd.DataFrame([row]).to_csv(index=False)


def _generate_text_report(result: dict[str, Any]) -> str:
    """Build a clean, structured plain-text SOC threat report."""
    meta = result.get("metadata", {})
    parsed = meta.get("parsed_url", {})
    whois_meta = meta.get("whois", {})
    ssl_meta = meta.get("ssl", {})
    redir_meta = meta.get("redirects", {})
    homo_meta = meta.get("homoglyph", {})

    lines = [
        "====================================================================",
        "VERIPHISH SOC - THREAT INTELLIGENCE SCAN REPORT",
        "====================================================================",
        f"Scanned At     : {result.get('scanned_at', 'N/A')}",
        f"Scan Mode      : {result.get('mode', 'N/A')}",
        f"Target URL     : {result.get('url') or 'N/A (Email Only)'}",
        f"Final Score    : {result.get('final_score', 0)} / 100",
        f"Verdict        : {result.get('verdict', 'N/A').upper()}",
        "",
        "--- Component Risk Scores ---",
        f"  ML Classifier Score : {result.get('ml_risk_score', 0)} / 100",
        f"  Live Intel Score    : {result.get('live_risk_score', 0)} / 100",
        f"  Email Scanner Score : {result.get('email_risk_score', 0)} / 100",
        "",
        "--- Explainable Risk Factors ---",
    ]

    flags = result.get("flags", [])
    if not flags:
        lines.append("  No threat indicators triggered.")
    else:
        for idx, flag in enumerate(flags, start=1):
            lines.append(
                f"  {idx}. [{flag['severity'].upper()}] {flag['factor']} ({flag.get('source', 'Engine')})"
            )
            lines.append(f"     {flag['detail']}")

    if result.get("has_url"):
        lines.extend(
            [
                "",
                "--- Technical Details ---",
                f"  Registered Domain : {parsed.get('registered_domain') or 'N/A'}",
                f"  WHOIS Age (days)  : {whois_meta.get('domain_age_days') if whois_meta.get('domain_age_days') is not None else 'Unavailable'} ({whois_meta.get('status', 'unknown')})",
                f"  WHOIS Registrar   : {whois_meta.get('registrar') or 'N/A'}",
                f"  SSL Valid         : {ssl_meta.get('valid')} (HTTPS Supported: {ssl_meta.get('https_supported')})",
                f"  SSL Issuer        : {ssl_meta.get('issuer') or 'N/A'}",
                f"  SSL Expires       : {ssl_meta.get('expires_at') or 'N/A'}",
                f"  Punycode / Homoglyph : punycode={homo_meta.get('has_punycode')}, typosquat={homo_meta.get('typosquat_match') or 'None'}",
                f"  Redirect Hops     : {redir_meta.get('hop_count', 0)} (Cross-Domain: {redir_meta.get('cross_domain', False)})",
                f"  Final URL         : {redir_meta.get('final_url') or 'N/A'}",
            ]
        )
        chain = redir_meta.get("chain", [])
        if chain:
            lines.append("  Redirect Chain:")
            for hop in chain:
                lines.append(
                    f"    Step {hop['step']}: [{hop['status_code']}] {hop['url']}"
                )

    lines.append("====================================================================")
    return "\n".join(lines)


def _generate_html_report(result: dict[str, Any]) -> str:
    """Build a standalone, dark-themed HTML SOC scan report."""
    verdict = html.escape(str(result.get("verdict", "Safe")))
    verdict_color = result.get("verdict_color", "#22c55e")
    target_url = html.escape(result.get("url") or "N/A (Email Only)")
    scanned_at = html.escape(str(result.get("scanned_at", "")))
    mode = html.escape(str(result.get("mode", "")))

    flags_html = ""
    for flag in result.get("flags", []):
        sev = html.escape(flag.get("severity", "low").upper())
        factor = html.escape(flag.get("factor", ""))
        detail = html.escape(flag.get("detail", ""))
        source = html.escape(flag.get("source", ""))
        flags_html += (
            f"<li><strong>[{sev}] {factor}</strong> <em>({source})</em>: {detail}</li>"
        )
    if not flags_html:
        flags_html = "<li>No threat indicators detected.</li>"

    meta = result.get("metadata", {})
    whois_meta = meta.get("whois", {})
    ssl_meta = meta.get("ssl", {})
    redir_meta = meta.get("redirects", {})
    chain_rows = "".join(
        f"<tr><td>{hop['step']}</td><td>{hop['status_code']}</td>"
        f"<td>{html.escape(str(hop.get('registered_domain', '')))}</td>"
        f"<td><code>{html.escape(str(hop.get('url', '')))}</code></td></tr>"
        for hop in redir_meta.get("chain", [])
    ) or "<tr><td colspan='4'>No redirect hops recorded.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VeriPhish SOC Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0b1120; color: #e2e8f0; padding: 2rem; line-height: 1.5; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 1.25rem; margin-bottom: 1.25rem; }}
  .badge {{ display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-weight: 700; color: #0b1120; background: {verdict_color}; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
  th, td {{ border: 1px solid #1f2937; padding: 0.5rem 0.75rem; text-align: left; font-size: 0.9rem; }}
  th {{ background: #1e293b; }}
  code {{ color: #7dd3fc; word-break: break-all; }}
</style>
</head>
<body>
  <h1>VeriPhish SOC Threat Report</h1>
  <div class="card">
    <p><strong>Scanned At:</strong> {scanned_at} | <strong>Mode:</strong> {mode}</p>
    <p><strong>Target URL:</strong> <code>{target_url}</code></p>
    <p><strong>Final Risk Score:</strong> {result.get('final_score', 0)} / 100 &nbsp; <span class="badge">{verdict}</span></p>
    <p><strong>Component Scores:</strong> ML: {result.get('ml_risk_score', 0)} | Live Intel: {result.get('live_risk_score', 0)} | Email: {result.get('email_risk_score', 0)}</p>
  </div>
  <div class="card">
    <h2>Explainable Risk Factors</h2>
    <ul>{flags_html}</ul>
  </div>
  <div class="card">
    <h2>Technical Infrastructure Details</h2>
    <p><strong>WHOIS Age (days):</strong> {whois_meta.get('domain_age_days', 'N/A')} (Status: {html.escape(str(whois_meta.get('status', 'N/A')))}) | <strong>Registrar:</strong> {html.escape(str(whois_meta.get('registrar') or 'N/A'))}</p>
    <p><strong>SSL Valid:</strong> {ssl_meta.get('valid')} | <strong>Issuer:</strong> {html.escape(str(ssl_meta.get('issuer') or 'N/A'))} | <strong>Expires:</strong> {html.escape(str(ssl_meta.get('expires_at') or 'N/A'))}</p>
    <p><strong>Redirect Hops:</strong> {redir_meta.get('hop_count', 0)} | <strong>Cross-Domain:</strong> {redir_meta.get('cross_domain', False)}</p>
    <table>
      <thead><tr><th>Step</th><th>Status</th><th>Domain</th><th>URL</th></tr></thead>
      <tbody>{chain_rows}</tbody>
    </table>
  </div>
</body>
</html>"""


def _render_sidebar() -> None:
    """Render SOC sidebar with scoring weights, legend, and quick test presets."""
    with st.sidebar:
        st.markdown("### 🛡️ VeriPhish SOC")
        st.caption("Explainable Phishing URL & Email Threat Analyzer")
        st.divider()

        st.markdown("**Weighted Scoring Model**")
        st.markdown(
            "- **URL Only:** `50%` ML + `50%` Live Intel\n"
            "- **URL + Email:** `40%` ML + `35%` Live + `25%` Email\n"
            "- **Email Only:** `100%` Email Scanner"
        )

        st.markdown("**Verdict Thresholds**")
        st.markdown(
            "🟢 `0 – 30` : **Safe**\n\n"
            "🟠 `31 – 65` : **Suspicious**\n\n"
            "🔴 `66 – 100` : **Phishing**"
        )
        st.divider()

        st.markdown("**Quick Demo Presets**")
        if st.button("Load Safe URL Example", use_container_width=True):
            st.session_state["input_url"] = "https://www.google.com"
            st.session_state["input_email"] = ""
        if st.button("Load Phishing URL Example", use_container_width=True):
            st.session_state["input_url"] = "http://paypa1-verify-account.tk/login//confirm?user=test@mail"
            st.session_state["input_email"] = ""
        if st.button("Load Phishing URL + Email", use_container_width=True):
            st.session_state["input_url"] = "http://secure-micros0ft-login.xyz/auth/verify"
            st.session_state["input_email"] = (
                "URGENT ACTION REQUIRED!! Your account suspended within 24 hours due to unauthorized login. "
                "Verify immediately and confirm your password and credit card details."
            )


def _render_single_scan_tab() -> None:
    """Render Tab 1: Single URL & Email Threat Scan."""
    if "input_url" not in st.session_state:
        st.session_state["input_url"] = ""
    if "input_email" not in st.session_state:
        st.session_state["input_email"] = ""

    col_in1, col_in2 = st.columns([3, 2])
    with col_in1:
        url_input = st.text_input(
            "Target URL",
            key="input_url",
            placeholder="https://example.com/login or suspicious-domain.tk",
        )
    with col_in2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("🔍 Analyze Threat", type="primary", use_container_width=True)

    email_input = st.text_area(
        "Optional Email Body / Subject Text",
        key="input_email",
        height=120,
        placeholder="Paste suspicious email content or HTML body here for social-engineering & link-spoofing analysis...",
    )

    if analyze_clicked:
        if not url_input.strip() and not email_input.strip():
            st.warning("Please enter a target URL, email text, or both before running analysis.")
        else:
            with st.spinner("Running ML classification and live threat intelligence checks (WHOIS, SSL, redirects)..."):
                st.session_state["single_result"] = analyze_threat(
                    url=url_input.strip() or None,
                    email_text=email_input.strip() or None,
                )

    result = st.session_state.get("single_result")
    if not result:
        st.info("Enter a URL (and optional email body) above and click **Analyze Threat** to inspect live infrastructure and explainable risk indicators.")
        return

    st.divider()
    gauge_col, stats_col = st.columns([1.15, 1.35])

    with gauge_col:
        fig = _build_risk_gauge(
            score=result["final_score"],
            verdict=result["verdict"],
            verdict_color=result["verdict_color"],
        )
        st.plotly_chart(fig, use_container_width=True)

        bg_alpha = {
            "Safe": "rgba(34, 197, 94, 0.16)",
            "Suspicious": "rgba(245, 158, 11, 0.16)",
            "Phishing": "rgba(239, 68, 68, 0.16)",
        }.get(result["verdict"], "rgba(148, 163, 184, 0.16)")

        st.markdown(
            f'<div class="verdict-box" style="background:{bg_alpha}; '
            f'border: 1px solid {result["verdict_color"]}; color:{result["verdict_color"]};">'
            f'VERDICT: {html.escape(result["verdict"])} ({result["final_score"]}/100)</div>',
            unsafe_allow_html=True,
        )

    with stats_col:
        st.markdown(f"**Scan Mode:** `{result['mode']}` &nbsp;|&nbsp; **Timestamp:** `{result['scanned_at']}`")
        if result["url"]:
            st.markdown(f"**Analyzed URL:** `{result['url']}`")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">ML URL Score</div>'
                f'<div class="metric-value">{result["ml_risk_score"]}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Live Intel Score</div>'
                f'<div class="metric-value">{result["live_risk_score"]}</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            email_disp = str(result["email_risk_score"]) if result["has_email"] else "N/A"
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Email Risk Score</div>'
                f'<div class="metric-value">{email_disp}</div></div>',
                unsafe_allow_html=True,
            )

        flags = result.get("flags", [])
        high_cnt = sum(1 for f in flags if f["severity"] == "high")
        med_cnt = sum(1 for f in flags if f["severity"] == "medium")
        low_cnt = sum(1 for f in flags if f["severity"] == "low")

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("High Severity Flags", high_cnt)
        c2.metric("Medium Severity Flags", med_cnt)
        c3.metric("Low Severity Flags", low_cnt)

    # Top Risk Factors Section
    st.markdown("### Top Risk Factors")
    flags = result.get("flags", [])
    if not flags:
        st.success("No suspicious lexical, email, or live infrastructure risk factors were triggered.")
    else:
        for flag in flags:
            st.markdown(_render_flag_card(flag), unsafe_allow_html=True)

    # Expandable Technical Details Panel
    if result.get("has_url"):
        meta = result.get("metadata", {})
        parsed = meta.get("parsed_url", {})
        whois_meta = meta.get("whois", {})
        ssl_meta = meta.get("ssl", {})
        redir_meta = meta.get("redirects", {})
        homo_meta = meta.get("homoglyph", {})

        with st.expander("Technical Details — WHOIS, SSL/TLS, Homoglyph & Redirect Chain", expanded=False):
            t1, t2, t3 = st.tabs(["WHOIS & Domain", "SSL/TLS Certificate", "HTTP Redirect Chain"])

            with t1:
                w_col1, w_col2 = st.columns(2)
                with w_col1:
                    st.write("**Parsed Domain Info**")
                    st.json(
                        {
                            "normalized_url": meta.get("normalized_url"),
                            "scheme": parsed.get("scheme"),
                            "subdomain": parsed.get("subdomain") or "(none)",
                            "domain": parsed.get("domain"),
                            "tld": parsed.get("tld") or "(none)",
                            "registered_domain": parsed.get("registered_domain"),
                            "is_ip": parsed.get("is_ip"),
                        }
                    )
                with w_col2:
                    st.write("**WHOIS & Homoglyph Telemetry**")
                    age_val = whois_meta.get("domain_age_days")
                    st.json(
                        {
                            "whois_status": whois_meta.get("status"),
                            "domain_age_days": age_val if age_val is not None else "Unavailable",
                            "creation_date": whois_meta.get("creation_date") or "Unavailable",
                            "registrar": whois_meta.get("registrar") or "Unavailable",
                            "has_punycode": homo_meta.get("has_punycode"),
                            "has_non_ascii": homo_meta.get("has_non_ascii"),
                            "typosquat_match": homo_meta.get("typosquat_match") or "None",
                        }
                    )

            with t2:
                st.json(
                    {
                        "https_supported": ssl_meta.get("https_supported"),
                        "certificate_valid": ssl_meta.get("valid"),
                        "issuer": ssl_meta.get("issuer") or "N/A",
                        "subject": ssl_meta.get("subject") or "N/A",
                        "expires_at": ssl_meta.get("expires_at") or "N/A",
                        "days_until_expiry": ssl_meta.get("days_until_expiry"),
                        "hostname_match": ssl_meta.get("hostname_match"),
                        "self_signed": ssl_meta.get("self_signed"),
                        "expired": ssl_meta.get("expired"),
                        "error": ssl_meta.get("error"),
                    }
                )

            with t3:
                st.markdown(
                    f"**Redirect Hops:** `{redir_meta.get('hop_count', 0)}` &nbsp;|&nbsp; "
                    f"**Cross-Domain:** `{redir_meta.get('cross_domain', False)}` &nbsp;|&nbsp; "
                    f"**Final URL:** `{redir_meta.get('final_url') or 'N/A'}`"
                )
                if redir_meta.get("error"):
                    st.warning(f"Redirect trace note: {redir_meta['error']}")
                chain = redir_meta.get("chain", [])
                if chain:
                    st.dataframe(pd.DataFrame(chain), use_container_width=True, hide_index=True)
                else:
                    st.caption("No HTTP redirect hops captured.")

    # Export Report Buttons
    st.markdown("### Export Scan Report")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="📥 Download CSV Report",
            data=_generate_csv_report(result),
            file_name="veriphish_scan_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="📄 Download Text Report (.txt)",
            data=_generate_text_report(result),
            file_name="veriphish_scan_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            label="🌐 Download HTML Report (.html)",
            data=_generate_html_report(result),
            file_name="veriphish_scan_report.html",
            mime="text/html",
            use_container_width=True,
        )


def _render_batch_scan_tab() -> None:
    """Render Tab 2: Batch CSV URL Scanner."""
    st.markdown("Upload a `.csv` file containing a `url` column to scan multiple URLs sequentially with live progress tracking.")

    sample_csv = "url\nhttps://www.google.com\nhttps://github.com\nhttp://paypa1-verify-account.tk/login\nhttp://192.168.1.50/secure/update\n"
    st.download_button(
        label="📋 Download Sample Input CSV",
        data=sample_csv,
        file_name="sample_urls.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload CSV file with a `url` column", type=["csv"])
    if uploaded_file is not None:
        try:
            df_in = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
            return

        url_col = next((col for col in df_in.columns if str(col).strip().lower() == "url"), None)
        if url_col is None:
            st.error(f"CSV must contain a 'url' column. Found columns: {list(df_in.columns)}")
            return

        urls = [str(val).strip() for val in df_in[url_col].dropna().tolist() if str(val).strip()]
        if not urls:
            st.warning("No non-empty URLs found in the uploaded CSV.")
            return

        st.info(f"Loaded **{len(urls)}** URL(s) from `{uploaded_file.name}`.")
        if st.button("🚀 Start Batch Scan", type="primary"):
            progress_bar = st.progress(0, text="Initializing batch scan...")
            status_box = st.empty()
            rows: list[dict[str, Any]] = []

            total = len(urls)
            for idx, target_url in enumerate(urls, start=1):
                status_box.caption(f"Scanning ({idx}/{total}): `{target_url}`")
                res = analyze_threat(url=target_url, email_text=None)
                top_flag = (
                    f"[{res['flags'][0]['severity'].upper()}] {res['flags'][0]['factor']}"
                    if res["flags"]
                    else "None"
                )
                rows.append(
                    {
                        "URL": res["url"],
                        "Final Score": res["final_score"],
                        "Verdict": res["verdict"],
                        "ML Score": res["ml_risk_score"],
                        "Live Score": res["live_risk_score"],
                        "Top Flag": top_flag,
                    }
                )
                progress_bar.progress(idx / total, text=f"Completed {idx}/{total} URLs")

            status_box.empty()
            st.session_state["batch_results"] = pd.DataFrame(rows)

    batch_df: pd.DataFrame | None = st.session_state.get("batch_results")
    if batch_df is not None and not batch_df.empty:
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Scanned", len(batch_df))
        k2.metric("Phishing", int((batch_df["Verdict"] == "Phishing").sum()))
        k3.metric("Suspicious", int((batch_df["Verdict"] == "Suspicious").sum()))
        k4.metric("Safe", int((batch_df["Verdict"] == "Safe").sum()))

        st.dataframe(batch_df, use_container_width=True, hide_index=True)

        csv_bytes = io.StringIO()
        batch_df.to_csv(csv_bytes, index=False)
        st.download_button(
            label="📥 Download Batch Results CSV",
            data=csv_bytes.getvalue(),
            file_name="veriphish_batch_results.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    """Render the VeriPhish SOC Streamlit application."""
    _render_sidebar()

    st.markdown(
        '<div class="soc-header">'
        '<p class="soc-title">🛡️ VeriPhish SOC — Explainable Phishing & Threat Intel Analyzer</p>'
        '<p class="soc-subtitle">Combines lexical ML + email heuristics with real-time WHOIS domain age, '
        'SSL/TLS inspection, HTTP redirect tracing, and brand typosquatting detection.</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    tab_single, tab_batch = st.tabs(["🔎 Single Scan", "📂 Batch URL Scanner"])
    with tab_single:
        _render_single_scan_tab()
    with tab_batch:
        _render_batch_scan_tab()


if __name__ == "__main__":
    main()
