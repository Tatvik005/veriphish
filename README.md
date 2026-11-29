# veriphish

Explainable phishing URL and email threat analyzer combining bias-mitigated lexical ML, HTML link-spoofing detection, and live WHOIS/SSL/redirect threat intelligence.

---

## Features

- **Live Threat Intelligence (`live_intel.py`)**
  - **URL Normalization & Domain Extraction:** Uses `tldextract` and `urllib.parse` to safely parse scheme, subdomain, domain, TLD, and IP hosts.
  - **WHOIS Domain Age Check:** Flags domains registered `< 30` days ago (**High**) and `< 180` days ago (**Medium**), handling redacted/missing records gracefully.
  - **SSL/TLS Certificate Inspection:** Verifies HTTPS support, certificate validity, expiration, issuer, and hostname match; flags self-signed, expired, mismatched, or missing SSL.
  - **HTTP Redirect Chain Tracker:** Traces up to 5 redirect hops with a custom User-Agent; flags excessive (`> 2`) or cross-domain redirects.
  - **Homoglyph & Typosquatting Detection:** Detects Punycode (`xn--`), non-ASCII lookalikes, and Levenshtein/brand impersonation against 25 commonly spoofed brands.
  - **Strict Timeouts:** Enforces a `<= 5s` timeout per network check so dead, parked, or malformed URLs never crash the app.

- **Unified Risk Scoring Engine (`scorer.py`)**
  - **URL Only:** `50% ML Risk Score + 50% Live Intel Score`
  - **URL + Email:** `40% ML Risk Score + 35% Live Intel Score + 25% Email Risk Score`
  - **Email Only:** `100% Email Risk Score`
  - **Verdicts:** `0–30` **Safe** (Green) · `31–65` **Suspicious** (Orange) · `66–100` **Phishing** (Red)
  - Merges and sorts all explainable flags by severity (`high` → `medium` → `low`).

- **SOC-Style Streamlit Dashboard (`app.py`)**
  - **Tab 1 — Single Scan:** URL + optional email body input, Plotly 0–100 risk gauge, color-coded verdict badge, explainable risk factor cards, expandable technical details (WHOIS, SSL, redirect chain), and downloadable **CSV**, **TXT**, and **HTML** scan reports.
  - **Tab 2 — Batch URL Scanner:** Upload a `.csv` file with a `url` column, monitor live scan progress, view summary KPIs and results table, and download the scored results as CSV.

---

## Project Structure

```text
veriphish-main/
├── .streamlit/
│   └── config.toml             # Dark SOC Streamlit theme
├── app.py                      # Streamlit dashboard (Single Scan & Batch Scanner)
├── live_intel.py               # Real-time WHOIS, SSL/TLS, redirect & typosquatting checks
├── mock_ml_engine.py           # Standalone Person A contract mock (ML + email scanner)
├── scorer.py                   # Weighted risk scoring & severity flag sorter
├── requirements.txt            # Python dependencies
├── engine/                     # ML URL classifier & HTML/text email scanner
├── models/                     # Trained Random Forest model artifact
├── data/                       # Raw and processed datasets
└── tests/                      # Automated pytest suites
```

---

## Quick Start (Run Locally)

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
cd veriphish
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(If you already have `.venv` set up in `veriphish-main`, you can skip creating it and run the commands below directly.)*

### 3. Run the Streamlit Dashboard

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux (with `.venv` activated):**

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (default: `http://localhost:8501`).

### 4. Run the Test Suite

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**macOS / Linux (with `.venv` activated):**

```bash
pytest -v
```

---

## Testing Inside the Dashboard

1. **Single Scan:** Use the **Quick Demo Presets** in the sidebar (Safe URL, Phishing URL, or Phishing URL + Email) or enter your own URL/email body and click **Analyze Threat**.
2. **Batch URL Scanner:** Switch to **Batch URL Scanner**, click **Download Sample Input CSV**, upload the file (or any `.csv` with a `url` column), click **Start Batch Scan**, and export the results CSV.

---

## Integration Contract (`mock_ml_engine.py`)

`scorer.py` invokes `analyze_ml_and_email(url: str | None, email_text: str | None) -> dict` with the following return schema:

```python
{
    "ml_risk_score": int,        # 0 to 100
    "email_risk_score": int,     # 0 to 100 (0 if no email provided)
    "flags": [
        {"factor": str, "severity": "low" | "medium" | "high", "detail": str}
    ]
}
```

To wire in a production ML/email module, replace or adapt `mock_ml_engine.analyze_ml_and_email` without changing `app.py`.
