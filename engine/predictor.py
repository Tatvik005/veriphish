"""Unified prediction entry point for phishing URL and email analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd

from engine.email_scanner import analyze_email_text
from engine.features import extract_url_features

__all__ = [
    "MODEL_PATH",
    "analyze_url_ml",
    "analyze_email_text",
    "combine_risk_scores",
    "clear_model_cache",
]

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "url_rf_model.joblib"

_MODEL_BUNDLE: Optional[dict[str, Any]] = None


def clear_model_cache() -> None:
    """Clear the cached model bundle from module memory."""
    global _MODEL_BUNDLE
    _MODEL_BUNDLE = None


def _get_model_bundle(model_path: Optional[Path] = None) -> dict[str, Any]:
    """Lazy-load and cache the serialized Random Forest model bundle."""
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE

    target_path = Path(model_path) if model_path is not None else MODEL_PATH
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{target_path}'. "
            "Run 'python -m engine.train' to train and save the model first."
        )

    bundle = joblib.load(target_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "columns" not in bundle:
        raise ValueError(
            f"Invalid model artifact at '{target_path}'; expected keys 'model' and 'columns'."
        )

    _MODEL_BUNDLE = bundle
    return _MODEL_BUNDLE


def _classify_score(score: float) -> str:
    """Map a 0-100 risk score to 'safe', 'suspicious', or 'phishing'."""
    if score < 35.0:
        return "safe"
    if score < 70.0:
        return "suspicious"
    return "phishing"


def analyze_url_ml(url: str) -> dict[str, Any]:
    """Run ML phishing prediction and feature extraction for a URL.

    Returns:
        {
            "ml_score": float (0.0 to 100.0, rounded to 2 decimals),
            "prediction": str ("safe" | "suspicious" | "phishing"),
            "flags": list[str],
            "features": dict[str, int | float],
        }
    """
    bundle = _get_model_bundle()
    model = bundle["model"]
    saved_columns: list[str] = list(bundle["columns"])

    raw_features, flags = extract_url_features(url)
    ordered_row = {col: raw_features[col] for col in saved_columns}
    feature_df = pd.DataFrame([ordered_row], columns=saved_columns)

    classes = list(model.classes_)
    if 1 in classes:
        pos_idx = classes.index(1)
        prob_phishing = float(model.predict_proba(feature_df)[0][pos_idx])
    else:
        prob_phishing = 0.0

    ml_score = round(max(0.0, min(100.0, prob_phishing * 100.0)), 2)

    return {
        "ml_score": ml_score,
        "prediction": _classify_score(ml_score),
        "flags": list(flags),
        "features": dict(raw_features),
    }


def combine_risk_scores(
    ml_score: float,
    live_score: float | None,
) -> dict[str, Any]:
    """Combine ML risk score with an optional live check score.

    Falls back to 100% of ml_score when live_score is None.
    """
    bounded_ml = max(0.0, min(100.0, float(ml_score)))
    if live_score is None:
        final_score = round(bounded_ml, 2)
    else:
        bounded_live = max(0.0, min(100.0, float(live_score)))
        final_score = round(0.55 * bounded_ml + 0.45 * bounded_live, 2)

    return {
        "final_score": final_score,
        "verdict": _classify_score(final_score),
    }
