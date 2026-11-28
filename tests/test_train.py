"""Tests for engine.train."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from engine.features import FEATURE_NAMES
from engine.train import format_evaluation_report, main, train_and_save


def _write_synthetic_dataset(path: Path, n_per_class: int = 30) -> None:
    rows = []
    for i in range(n_per_class):
        rows.append(
            {
                "url": f"https://www.trusted{i}.example.com/docs/page{i}",
                "label": 0,
            }
        )
        rows.append(
            {
                "url": f"http://192.168.1.{i % 250 + 1}/login-verify-paypal/free?id={i}",
                "label": 1,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_train_and_save_default_and_drop_https(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_path = tmp_path / "dataset.csv"
    _write_synthetic_dataset(dataset_path)

    model_with_https = tmp_path / "models" / "with_https.joblib"
    exit_code = main(
        [
            "--dataset",
            str(dataset_path),
            "--output",
            str(model_with_https),
        ]
    )
    assert exit_code == 0
    assert model_with_https.is_file()

    bundle = joblib.load(model_with_https)
    assert set(bundle.keys()) == {"model", "columns", "metrics", "drop_https"}
    assert bundle["drop_https"] is False
    assert bundle["columns"] == list(FEATURE_NAMES)
    assert "uses_https" in bundle["columns"]
    assert set(bundle["metrics"].keys()) == {"precision", "recall", "f1", "roc_auc"}
    assert bundle["metrics"]["roc_auc"] >= 0.9

    out_with_https = capsys.readouterr().out
    assert "Precision" in out_with_https
    assert "Recall" in out_with_https
    assert "F1-Score" in out_with_https
    assert "ROC-AUC" in out_with_https
    assert "Confusion Matrix" in out_with_https
    assert "Top 10 Feature Importances" in out_with_https

    model_no_https = tmp_path / "models" / "no_https.joblib"
    bundle_no_https = train_and_save(
        dataset_path=dataset_path,
        output_path=model_no_https,
        drop_https=True,
    )
    assert model_no_https.is_file()
    loaded_no_https = joblib.load(model_no_https)
    assert loaded_no_https["drop_https"] is True
    assert "uses_https" not in loaded_no_https["columns"]
    assert len(loaded_no_https["columns"]) == len(FEATURE_NAMES) - 1
    assert bundle_no_https["columns"] == loaded_no_https["columns"]


def test_https_bias_warning_triggered_above_30_percent() -> None:
    report = format_evaluation_report(
        metrics={"precision": 0.95, "recall": 0.94, "f1": 0.945, "roc_auc": 0.98},
        cm=[[10, 1], [1, 10]],
        importances=[("uses_https", 0.35), ("url_length", 0.25), ("dot_count", 0.40)],
        drop_https=False,
    )
    assert "WARNING:" in report
    assert "uses_https" in report
    assert "35.00%" in report

    clean_report = format_evaluation_report(
        metrics={"precision": 0.95, "recall": 0.94, "f1": 0.945, "roc_auc": 0.98},
        cm=[[10, 1], [1, 10]],
        importances=[("uses_https", 0.25), ("url_length", 0.35), ("dot_count", 0.40)],
        drop_https=False,
    )
    assert "WARNING:" not in clean_report
