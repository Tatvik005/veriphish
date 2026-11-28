"""Train, evaluate, and serialize the Random Forest URL phishing classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from engine.features import extract_url_features

DEFAULT_DATASET_PATH = Path("data/processed/dataset.csv")
DEFAULT_MODEL_PATH = Path("models/url_rf_model.joblib")
DEFAULT_RANDOM_STATE = 42
HTTPS_IMPORTANCE_WARN_THRESHOLD = 0.30


def extract_feature_matrix(urls: pd.Series) -> pd.DataFrame:
    """Extract lexical/structural URL features into a numeric DataFrame."""
    records = [extract_url_features(url)[0] for url in urls]
    return pd.DataFrame(records)


def evaluate_model(
    clf: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], list[list[int]], list[tuple[str, float]]]:
    """Compute test metrics, confusion matrix, and descending feature importances."""
    y_pred = clf.predict(X_test)
    classes = list(clf.classes_)
    if 1 in classes:
        pos_idx = classes.index(1)
        y_prob = clf.predict_proba(X_test)[:, pos_idx]
    else:
        y_prob = clf.predict_proba(X_test)[:, 0] * 0.0

    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = (
        float(roc_auc_score(y_test, y_prob)) if len(set(y_test)) > 1 else 0.0
    )

    metrics_dict: dict[str, float] = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    importances = sorted(
        zip(X_test.columns, [float(val) for val in clf.feature_importances_]),
        key=lambda item: item[1],
        reverse=True,
    )
    return metrics_dict, cm, importances


def format_evaluation_report(
    metrics: dict[str, float],
    cm: list[list[int]],
    importances: list[tuple[str, float]],
    drop_https: bool,
) -> str:
    """Format evaluation metrics, confusion matrix, feature importances, and bias warning."""
    lines = [
        "=== URL Phishing Classifier Evaluation ===",
        f"Drop 'uses_https': {drop_https}",
        f"Precision : {metrics['precision']:.4f}",
        f"Recall    : {metrics['recall']:.4f}",
        f"F1-Score  : {metrics['f1']:.4f}",
        f"ROC-AUC   : {metrics['roc_auc']:.4f}",
        "",
        "Confusion Matrix (rows=actual [0, 1], cols=pred [0, 1]):",
        f"  Actual Safe (0)     : {cm[0]}",
        f"  Actual Phishing (1) : {cm[1]}",
        "",
        "Top 10 Feature Importances:",
    ]

    for rank, (name, imp) in enumerate(importances[:10], start=1):
        lines.append(f"  {rank:2d}. {name:<22s} {imp:.4f} ({imp * 100:.2f}%)")

    total_imp = sum(imp for _, imp in importances)
    https_imp = next((imp for name, imp in importances if name == "uses_https"), 0.0)
    https_share = (https_imp / total_imp) if total_imp > 0 else 0.0

    if https_share > HTTPS_IMPORTANCE_WARN_THRESHOLD:
        lines.extend(
            [
                "",
                "!" * 68,
                f"WARNING: PROTOCOL BIAS DETECTED! 'uses_https' accounts for "
                f"{https_share * 100:.2f}% (> 30.00%) of total feature importance.",
                "Re-run with --drop-https if you want the model to rely on URL "
                "structure rather than HTTP vs HTTPS.",
                "!" * 68,
            ]
        )

    return "\n".join(lines)


def train_and_save(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_MODEL_PATH,
    drop_https: bool = False,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, object]:
    """Load dataset, extract features, train RandomForest, evaluate, and save artifact."""
    csv_path = Path(dataset_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"url", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns {sorted(required_cols)}; found {list(df.columns)}"
        )

    df = df.dropna(subset=["url", "label"]).copy()
    X = extract_feature_matrix(df["url"])
    y = df["label"].astype(int)

    if drop_https and "uses_https" in X.columns:
        X = X.drop(columns=["uses_https"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    metrics_dict, cm, importances = evaluate_model(clf, X_test, y_test)
    print(format_evaluation_report(metrics_dict, cm, importances, drop_https=drop_https))

    artifact: dict[str, object] = {
        "model": clf,
        "columns": list(X_train.columns),
        "metrics": metrics_dict,
        "drop_https": drop_https,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    print(f"\nSaved trained model bundle to {out_path}")

    return artifact


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Random Forest URL phishing classifier."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to processed dataset CSV (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Output joblib model bundle path (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--drop-https",
        action="store_true",
        help="Drop the 'uses_https' feature before training.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed for split and model (default: {DEFAULT_RANDOM_STATE}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    train_and_save(
        dataset_path=args.dataset,
        output_path=args.output,
        drop_https=args.drop_https,
        random_state=args.random_state,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
