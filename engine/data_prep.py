"""Data preparation CLI for phishing URL detection.

Loads a local phishing URL CSV dataset, optionally enriches it with fresh
phishing URLs from OpenPhish, normalizes labels (0 = safe, 1 = phishing),
cleans/deduplicates URLs, balances classes up to a configurable cap, saves the
processed CSV, and prints a protocol-bias summary report.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, Sequence
import warnings

import pandas as pd
import requests

OPENPHISH_URL = "https://openphish.com/feed.txt"
OPENPHISH_TIMEOUT_SECONDS = 10
DEFAULT_OUTPUT_PATH = Path("data/processed/dataset.csv")
DEFAULT_MAX_PER_CLASS = 20_000
DEFAULT_RANDOM_STATE = 42

URL_COLUMN_CANDIDATES = (
    "url",
    "urls",
    "uri",
    "link",
    "website",
    "domain",
)
LABEL_COLUMN_CANDIDATES = (
    "label",
    "status",
    "type",
    "class",
    "target",
    "category",
    "result",
    "is_phishing",
    "phishing",
)

SAFE_LABELS = {
    "0",
    "0.0",
    "safe",
    "benign",
    "legitimate",
    "good",
    "clean",
    "normal",
    "ham",
    "false",
}
PHISHING_LABELS = {
    "1",
    "1.0",
    "phishing",
    "phish",
    "bad",
    "malicious",
    "malware",
    "defacement",
    "spam",
    "fraud",
    "suspicious",
    "true",
}


def detect_columns(columns: Iterable[str]) -> tuple[str, str]:
    """Auto-detect the URL and label column names from a CSV header.

    Matching is case-insensitive and ignores leading/trailing whitespace.
    """
    col_map: dict[str, str] = {}
    for col in columns:
        stripped = str(col).strip()
        lowered = stripped.lower()
        if lowered and lowered not in col_map:
            col_map[lowered] = stripped

    url_col = next((col_map[c] for c in URL_COLUMN_CANDIDATES if c in col_map), None)
    label_col = next((col_map[c] for c in LABEL_COLUMN_CANDIDATES if c in col_map), None)

    if url_col is None or label_col is None:
        available = list(col_map.values())
        missing = []
        if url_col is None:
            missing.append("URL")
        if label_col is None:
            missing.append("label")
        raise ValueError(
            f"Could not auto-detect {' and '.join(missing)} column(s). "
            f"Available columns: {available}"
        )

    return url_col, label_col


def normalize_label(value: object) -> Optional[int]:
    """Normalize raw label values strictly to 0 (safe) or 1 (phishing)."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        if value == 0:
            return 0
        if value == 1:
            return 1

    token = str(value).strip().lower()
    if token in SAFE_LABELS:
        return 0
    if token in PHISHING_LABELS:
        return 1
    return None


def load_kaggle_csv(csv_path: Path) -> pd.DataFrame:
    """Load a local phishing CSV and select normalized ['url', 'label'] columns."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    df.columns = [str(col).strip() for col in df.columns]
    url_col, label_col = detect_columns(df.columns)

    result = df[[url_col, label_col]].rename(columns={url_col: "url", label_col: "label"})
    if "phiusiil" in path.name.lower():
        result["label"] = [
            (1 - norm) if (norm := normalize_label(orig)) is not None else orig
            for orig in result["label"]
        ]
        print(
            f"[INFO] Detected PhiUSIIL dataset ({path.name}); "
            "inverted labels (0 = safe, 1 = phishing)."
        )

    return result


def fetch_openphish_urls(
    feed_url: str = OPENPHISH_URL,
    timeout: int = OPENPHISH_TIMEOUT_SECONDS,
) -> pd.DataFrame:
    """Fetch fresh phishing URLs from OpenPhish with graceful offline fallback."""
    try:
        response = requests.get(feed_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"[WARN] OpenPhish fetch failed ({exc}); continuing without OpenPhish data.")
        return pd.DataFrame(columns=["url", "label"])

    urls = [
        line.strip()
        for line in response.text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    print(f"[INFO] Fetched {len(urls)} URLs from OpenPhish.")
    return pd.DataFrame({"url": urls, "label": [1] * len(urls)})


def clean_and_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, drop nulls/invalid labels/duplicates, and enforce schema."""
    if df.empty:
        return pd.DataFrame({"url": pd.Series(dtype=str), "label": pd.Series(dtype="int64")})

    cleaned = df[["url", "label"]].copy()
    cleaned = cleaned.dropna(subset=["url", "label"])

    cleaned["url"] = cleaned["url"].astype(str).str.strip()
    cleaned = cleaned[cleaned["url"] != ""]

    cleaned["label"] = cleaned["label"].map(normalize_label)
    invalid_count = int(cleaned["label"].isna().sum())
    if invalid_count > 0:
        warnings.warn(
            f"Dropped {invalid_count} row(s) with unrecognized label values.",
            stacklevel=2,
        )
    cleaned = cleaned.dropna(subset=["label"])
    cleaned["label"] = cleaned["label"].astype("int64")

    cleaned = cleaned.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    return cleaned[["url", "label"]]


def balance_classes(
    df: pd.DataFrame,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Balance safe (0) and phishing (1) classes up to max_per_class each."""
    if max_per_class <= 0:
        raise ValueError("max_per_class must be a positive integer.")

    if df.empty:
        return df.copy()

    safe_df = df[df["label"] == 0]
    phish_df = df[df["label"] == 1]

    if not safe_df.empty and not phish_df.empty:
        target_count = min(len(safe_df), len(phish_df), max_per_class)
        sampled_parts = [
            safe_df.sample(n=target_count, random_state=random_state),
            phish_df.sample(n=target_count, random_state=random_state),
        ]
    else:
        present = safe_df if not safe_df.empty else phish_df
        missing_label = "phishing (1)" if phish_df.empty else "safe (0)"
        warnings.warn(
            f"Only one class present; missing {missing_label} rows.",
            stacklevel=2,
        )
        target_count = min(len(present), max_per_class)
        sampled_parts = [present.sample(n=target_count, random_state=random_state)]

    balanced = pd.concat(sampled_parts, ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    balanced["label"] = balanced["label"].astype("int64")
    return balanced[["url", "label"]]


def compute_summary_stats(df: pd.DataFrame) -> dict[str, object]:
    """Compute dataset row counts, class counts, and HTTP/HTTPS protocol percentages."""
    total_rows = len(df)
    lower_urls = df["url"].astype(str).str.lower() if total_rows > 0 else pd.Series(dtype=str)

    per_class: dict[int, dict[str, float | int]] = {}
    for label_val in (0, 1):
        mask = df["label"] == label_val if total_rows > 0 else pd.Series(dtype=bool)
        count = int(mask.sum())
        if count > 0:
            class_urls = lower_urls[mask]
            http_count = int(class_urls.str.startswith("http://").sum())
            https_count = int(class_urls.str.startswith("https://").sum())
            other_count = count - http_count - https_count
            http_pct = (http_count / count) * 100.0
            https_pct = (https_count / count) * 100.0
            other_pct = (other_count / count) * 100.0
        else:
            http_count = https_count = other_count = 0
            http_pct = https_pct = other_pct = 0.0

        per_class[label_val] = {
            "count": count,
            "http_count": http_count,
            "https_count": https_count,
            "other_count": other_count,
            "http_pct": http_pct,
            "https_pct": https_pct,
            "other_pct": other_pct,
        }

    return {"total_rows": total_rows, "classes": per_class}


def format_summary_report(stats: dict[str, object]) -> str:
    """Format summary statistics into a readable multi-line report."""
    total_rows = stats["total_rows"]
    classes: dict[int, dict[str, float | int]] = stats["classes"]  # type: ignore[assignment]
    label_names = {0: "Safe (0)", 1: "Phishing (1)"}

    lines = [
        "=== Dataset Summary Report ===",
        f"Total rows: {total_rows}",
    ]
    for label_val in (0, 1):
        info = classes[label_val]
        line = (
            f"  {label_names[label_val]}: {info['count']} rows | "
            f"HTTP: {info['http_pct']:.2f}% ({info['http_count']}) | "
            f"HTTPS: {info['https_pct']:.2f}% ({info['https_count']})"
        )
        if info["other_count"] > 0:
            line += f" | Other/No-Scheme: {info['other_pct']:.2f}% ({info['other_count']})"
        lines.append(line)

    return "\n".join(lines)


def prepare_dataset(
    csv_path: Optional[Path] = None,
    fetch_openphish: bool = False,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
    random_state: int = DEFAULT_RANDOM_STATE,
    openphish_url: str = OPENPHISH_URL,
    openphish_timeout: int = OPENPHISH_TIMEOUT_SECONDS,
) -> pd.DataFrame:
    """Run the full data preparation pipeline and persist the output CSV."""
    frames: list[pd.DataFrame] = []

    if csv_path is not None:
        frames.append(load_kaggle_csv(Path(csv_path)))

    if fetch_openphish:
        openphish_df = fetch_openphish_urls(
            feed_url=openphish_url,
            timeout=openphish_timeout,
        )
        if not openphish_df.empty:
            frames.append(openphish_df)

    if not frames:
        raise ValueError("No input data available. Provide --csv and/or --fetch-openphish.")

    combined = pd.concat(frames, ignore_index=True)
    cleaned = clean_and_normalize(combined)
    balanced = balance_classes(
        cleaned,
        max_per_class=max_per_class,
        random_state=random_state,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    balanced.to_csv(out_path, index=False)

    stats = compute_summary_stats(balanced)
    print(format_summary_report(stats))
    print(f"Saved processed dataset to {out_path}")

    return balanced


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the data preparation CLI."""
    parser = argparse.ArgumentParser(
        description="Prepare and balance phishing URL dataset for model training."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to local Kaggle phishing CSV file.",
    )
    parser.add_argument(
        "--fetch-openphish",
        action="store_true",
        help="Fetch fresh phishing URLs from OpenPhish (with 10s timeout and offline fallback).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help=f"Maximum rows per class after balancing (default: {DEFAULT_MAX_PER_CLASS}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed for sampling and shuffling (default: {DEFAULT_RANDOM_STATE}).",
    )
    args = parser.parse_args(argv)
    if args.csv is None and not args.fetch_openphish:
        parser.error("Provide at least --csv or --fetch-openphish.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    prepare_dataset(
        csv_path=args.csv,
        fetch_openphish=args.fetch_openphish,
        output_path=args.output,
        max_per_class=args.max_per_class,
        random_state=args.random_state,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
