"""Contract tests for engine.predictor (Person B integration interface)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
import pytest

import engine.predictor as predictor
from engine.features import FEATURE_NAMES
from engine.predictor import analyze_email_text, analyze_url_ml, combine_risk_scores


def test_analyze_url_ml_contract_and_types() -> None:
    predictor.clear_model_cache()
    result = analyze_url_ml("https://www.google.com/search?q=cybersecurity")

    assert set(result.keys()) == {"ml_score", "prediction", "flags", "features"}
    assert isinstance(result["ml_score"], float)
    assert 0.0 <= result["ml_score"] <= 100.0
    assert result["ml_score"] == round(result["ml_score"], 2)
    assert result["prediction"] in {"safe", "suspicious", "phishing"}
    assert isinstance(result["flags"], list)
    assert all(isinstance(flag, str) for flag in result["flags"])
    assert isinstance(result["features"], dict)
    assert tuple(result["features"].keys()) == FEATURE_NAMES


class _DummyModel:
    classes_ = [0, 1]

    def __init__(self) -> None:
        self.seen_columns: list[str] | None = None

    def predict_proba(self, df):  # type: ignore[no-untyped-def]
        self.seen_columns = list(df.columns)
        return [[0.2, 0.8]]


def test_analyze_url_ml_caches_model_and_respects_saved_column_order(
    tmp_path: Path,
) -> None:
    dummy_model = _DummyModel()
    custom_columns = ["path_length", "url_length", "dot_count"]
    model_path = tmp_path / "custom_model.joblib"
    joblib.dump(
        {"model": dummy_model, "columns": custom_columns, "metrics": {}, "drop_https": True},
        model_path,
    )

    predictor.clear_model_cache()
    with patch.object(predictor, "MODEL_PATH", model_path), patch(
        "engine.predictor.joblib.load", wraps=joblib.load
    ) as mock_load:
        first = analyze_url_ml("http://192.168.1.1/login")
        second = analyze_url_ml("https://example.com")

    assert mock_load.call_count == 1
    assert first["ml_score"] == 80.0
    assert first["prediction"] == "phishing"
    assert second["ml_score"] == 80.0
    assert predictor._MODEL_BUNDLE["model"].seen_columns == custom_columns  # type: ignore[index]
    predictor.clear_model_cache()


def test_missing_model_raises_clear_file_not_found(tmp_path: Path) -> None:
    predictor.clear_model_cache()
    missing_path = tmp_path / "does_not_exist.joblib"
    with patch.object(predictor, "MODEL_PATH", missing_path):
        with pytest.raises(FileNotFoundError, match="engine.train"):
            analyze_url_ml("https://example.com")
    predictor.clear_model_cache()


def test_email_scanner_reexported_and_contract() -> None:
    result = analyze_email_text("Hello", "Visit https://example.com")
    assert set(result.keys()) == {"email_risk_score", "extracted_urls", "flags"}
    assert isinstance(result["email_risk_score"], float)
    assert 0.0 <= result["email_risk_score"] <= 100.0
    assert isinstance(result["extracted_urls"], list)
    assert isinstance(result["flags"], list)


def test_combine_risk_scores_weighted_and_none_fallback() -> None:
    fallback = combine_risk_scores(ml_score=42.37, live_score=None)
    assert set(fallback.keys()) == {"final_score", "verdict"}
    assert isinstance(fallback["final_score"], float)
    assert fallback["final_score"] == 42.37
    assert fallback["verdict"] == "suspicious"

    safe_res = combine_risk_scores(ml_score=10.0, live_score=20.0)
    assert safe_res["final_score"] == round(0.55 * 10.0 + 0.45 * 20.0, 2)
    assert safe_res["verdict"] == "safe"
    assert 0.0 <= safe_res["final_score"] <= 100.0

    phishing_res = combine_risk_scores(ml_score=80.0, live_score=90.0)
    assert phishing_res["final_score"] == round(0.55 * 80.0 + 0.45 * 90.0, 2)
    assert phishing_res["verdict"] == "phishing"
    assert 0.0 <= phishing_res["final_score"] <= 100.0

    clamped = combine_risk_scores(ml_score=120.0, live_score=-10.0)
    assert 0.0 <= clamped["final_score"] <= 100.0
