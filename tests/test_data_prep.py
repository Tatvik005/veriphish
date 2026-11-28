"""Tests for engine.data_prep."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

from engine.data_prep import (
    OPENPHISH_TIMEOUT_SECONDS,
    OPENPHISH_URL,
    balance_classes,
    clean_and_normalize,
    compute_summary_stats,
    detect_columns,
    fetch_openphish_urls,
    format_summary_report,
    main,
    normalize_label,
    prepare_dataset,
)


def test_detect_columns_variants() -> None:
    assert detect_columns(["URL", "status"]) == ("URL", "status")
    assert detect_columns([" id ", " url ", " type "]) == ("url", "type")
    assert detect_columns(["Link", "Label"]) == ("Link", "Label")

    with pytest.raises(ValueError, match="Auto-detect|auto-detect"):
        detect_columns(["foo", "bar"])


def test_normalize_label_variants() -> None:
    for safe_val in (0, 0.0, "0", "safe", " Benign ", "LEGITIMATE", "good", False):
        assert normalize_label(safe_val) == 0

    for phish_val in (1, 1.0, "1", "phishing", " Phish ", "BAD", "malicious", True):
        assert normalize_label(phish_val) == 1

    for invalid_val in (None, float("nan"), "unknown", "", 2):
        assert normalize_label(invalid_val) is None


def test_clean_and_normalize_strips_drops_nulls_and_dedups() -> None:
    raw = pd.DataFrame(
        {
            "url": [
                "  https://example.com  ",
                "https://example.com",
                "http://bad.example.org/login",
                None,
                "   ",
                "https://unknown-label.example",
            ],
            "label": ["good", "safe", "bad", "safe", "bad", "maybe"],
        }
    )

    with pytest.warns(UserWarning, match="unrecognized label"):
        cleaned = clean_and_normalize(raw)

    assert list(cleaned.columns) == ["url", "label"]
    assert len(cleaned) == 2
    assert cleaned["url"].tolist() == [
        "https://example.com",
        "http://bad.example.org/login",
    ]
    assert cleaned["label"].tolist() == [0, 1]
    assert pd.api.types.is_integer_dtype(cleaned["label"])


def test_balance_classes_respects_cap_and_seed() -> None:
    rows = [{"url": f"https://safe{i}.example.com", "label": 0} for i in range(10)]
    rows += [{"url": f"http://phish{i}.example.com", "label": 1} for i in range(6)]
    df = pd.DataFrame(rows)

    balanced_cap = balance_classes(df, max_per_class=4, random_state=42)
    assert len(balanced_cap) == 8
    assert balanced_cap["label"].value_counts().to_dict() == {0: 4, 1: 4}

    balanced_cap_2 = balance_classes(df, max_per_class=4, random_state=42)
    pd.testing.assert_frame_equal(balanced_cap, balanced_cap_2)

    balanced_all = balance_classes(df, max_per_class=20_000, random_state=42)
    assert len(balanced_all) == 12
    assert balanced_all["label"].value_counts().to_dict() == {0: 6, 1: 6}


def test_fetch_openphish_urls_success_and_offline_fallback() -> None:
    mock_resp = Mock()
    mock_resp.text = "# comment\nhttp://evil1.example\n\nhttps://evil2.example  \n"
    mock_resp.raise_for_status = Mock()

    with patch("engine.data_prep.requests.get", return_value=mock_resp) as mock_get:
        df = fetch_openphish_urls()
        mock_get.assert_called_once_with(
            OPENPHISH_URL, timeout=OPENPHISH_TIMEOUT_SECONDS
        )

    assert list(df.columns) == ["url", "label"]
    assert df["url"].tolist() == ["http://evil1.example", "https://evil2.example"]
    assert df["label"].tolist() == [1, 1]

    with patch(
        "engine.data_prep.requests.get",
        side_effect=requests.Timeout("timed out"),
    ):
        fallback_df = fetch_openphish_urls()
    assert fallback_df.empty
    assert list(fallback_df.columns) == ["url", "label"]


def test_prepare_dataset_and_cli_summary_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = tmp_path / "kaggle_raw.csv"
    output_path = tmp_path / "processed" / "dataset.csv"

    raw_df = pd.DataFrame(
        {
            "URL": [
                " https://safe1.com ",
                "https://safe2.com",
                "http://safe3.com",
                "https://safe1.com",
                "http://phish1.com",
                "http://phish2.com",
                "https://phish3.com",
                None,
            ],
            "status": [
                "legitimate",
                "legitimate",
                "legitimate",
                "legitimate",
                "phishing",
                "phishing",
                "phishing",
                "phishing",
            ],
        }
    )
    raw_df.to_csv(csv_path, index=False)

    mock_resp = Mock()
    mock_resp.text = "http://openphish1.example\nhttp://phish1.com\n"
    mock_resp.raise_for_status = Mock()

    with patch("engine.data_prep.requests.get", return_value=mock_resp):
        exit_code = main(
            [
                "--csv",
                str(csv_path),
                "--fetch-openphish",
                "--output",
                str(output_path),
                "--max-per-class",
                "3",
                "--random-state",
                "42",
            ]
        )

    assert exit_code == 0
    assert output_path.is_file()

    saved = pd.read_csv(output_path)
    assert list(saved.columns) == ["url", "label"]
    assert len(saved) == 6
    assert saved["label"].value_counts().to_dict() == {0: 3, 1: 3}
    assert set(saved["label"].unique()) == {0, 1}

    captured = capsys.readouterr().out
    assert "Total rows: 6" in captured
    assert "Safe (0): 3 rows" in captured
    assert "Phishing (1): 3 rows" in captured
    assert "HTTP:" in captured
    assert "HTTPS:" in captured


def test_summary_report_protocol_percentages() -> None:
    df = pd.DataFrame(
        {
            "url": [
                "https://a.com",
                "https://b.com",
                "http://c.com",
                "http://d.com",
                "http://e.com",
                "https://f.com",
            ],
            "label": [0, 0, 0, 1, 1, 1],
        }
    )
    stats = compute_summary_stats(df)
    report = format_summary_report(stats)
    assert "Total rows: 6" in report
    assert "HTTP: 33.33% (1) | HTTPS: 66.67% (2)" in report
    assert "HTTP: 66.67% (2) | HTTPS: 33.33% (1)" in report


def test_phiusiil_label_inversion_with_openphish(tmp_path: Path) -> None:
    csv_path = tmp_path / "PhiUSIIL_Phishing_URL_Dataset.csv"
    output_path = tmp_path / "processed" / "dataset.csv"

    raw_df = pd.DataFrame(
        {
            "URL": [
                "https://legit1.example.com",
                "https://legit2.example.com",
                "http://phish1.example.com",
            ],
            "label": [1, 1, 0],
        }
    )
    raw_df.to_csv(csv_path, index=False)

    mock_resp = Mock()
    mock_resp.text = "http://openphish-fresh.example.com\n"
    mock_resp.raise_for_status = Mock()

    with patch("engine.data_prep.requests.get", return_value=mock_resp):
        result = prepare_dataset(
            csv_path=csv_path,
            fetch_openphish=True,
            output_path=output_path,
            max_per_class=10,
            random_state=42,
        )

    label_by_url = dict(zip(result["url"], result["label"]))
    assert label_by_url == {
        "https://legit1.example.com": 0,
        "https://legit2.example.com": 0,
        "http://phish1.example.com": 1,
        "http://openphish-fresh.example.com": 1,
    }
    assert result["label"].value_counts().to_dict() == {0: 2, 1: 2}

    saved = pd.read_csv(output_path)
    assert dict(zip(saved["url"], saved["label"])) == label_by_url
