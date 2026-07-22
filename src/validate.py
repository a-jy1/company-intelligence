"""Validate predictions against known revenue bands (correct vs wrong)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src import config
from src.predictor import RevenueBandPredictor
from src.preprocess import clean_dataframe, company_display_name
from src.utils import (
    AppLogger,
    load_and_merge_csvs,
    progress_bar,
    revenue_to_band,
    setup_logger,
    utc_now_iso,
)


logger: AppLogger = setup_logger("validate", config.LOGS_DIR / "validate.log")


def _true_band_from_input(input_data: dict[str, Any]) -> str | None:
    for key in (config.TARGET_COLUMN, config.RAW_REVENUE_COLUMN, "estimated_revenue_band"):
        band = revenue_to_band(input_data.get(key))
        if band:
            return band
    return None


def build_validation_rows(
    results: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a per-company correct/wrong table from prediction records."""
    rows: list[dict[str, Any]] = []
    y_true: list[str] = []
    y_pred: list[str] = []

    for record in results:
        input_data = record.get("input") or {}
        output_data = record.get("output") or {}
        true_band = _true_band_from_input(input_data)
        pred_band = output_data.get("predicted_revenue_band")
        if true_band is None or pred_band is None:
            continue

        correct = str(true_band) == str(pred_band)
        y_true.append(str(true_band))
        y_pred.append(str(pred_band))
        rows.append(
            {
                "company": company_display_name(input_data),
                "linkedInProfile": record.get("linkedInProfile"),
                "true_revenue_band": true_band,
                "predicted_revenue_band": pred_band,
                "result": "CORRECT" if correct else "WRONG",
                "confidence": output_data.get("confidence"),
                "employee_count": input_data.get("employee_count"),
                "revenue": input_data.get("revenue"),
                "industry": input_data.get("industry"),
                "website": input_data.get("website"),
            }
        )

    return pd.DataFrame(rows), y_true, y_pred


def score_predictions(
    y_true: list[str],
    y_pred: list[str],
) -> dict[str, Any]:
    """Compute accuracy metrics for labeled predictions."""
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "n_total": len(y_true),
        "n_correct": int(sum(t == p for t, p in zip(y_true, y_pred))),
        "n_wrong": int(sum(t != p for t, p in zip(y_true, y_pred))),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_labels": labels,
        "validated_at": utc_now_iso(),
    }


def run_validation(
    input_dir: Path,
    model_path: Path | None = None,
    output_dir: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """
    Load labeled CSVs, predict, mark each row CORRECT/WRONG, write reports.

    Returns summary metrics dict.
    """
    out_root = output_dir or config.OUTPUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    report_csv = out_root / "csv" / "validation-results.csv"
    report_json = config.LOGS_DIR / "validation-report.json"
    report_csv.parent.mkdir(parents=True, exist_ok=True)

    logger.progress(f"Validate {progress_bar(0)}  Load labeled data")
    df = load_and_merge_csvs(input_dir)
    if limit is not None and limit > 0:
        df = df.head(limit).copy()
        logger.data(f"Limited to first {len(df)} rows (--limit)")

    # Ensure labels exist before predict (clean with for_training drops unlabeled)
    labeled = clean_dataframe(df, for_training=True)
    if labeled.empty:
        raise ValueError(
            "No rows with a valid revenue_band. Need 'revenue' or 'revenue_band' in CSV."
        )

    logger.data(f"Labeled rows to score: {len(labeled)}")
    logger.progress(f"Validate {progress_bar(30)}  Predict")

    predictor = RevenueBandPredictor(model_path=model_path)
    predictor.load()
    results = predictor.predict_dataframe(labeled)

    logger.progress(f"Validate {progress_bar(70)}  Score correct / wrong")
    table, y_true, y_pred = build_validation_rows(results)
    if table.empty:
        raise ValueError("Could not pair predictions with true revenue bands")

    metrics = score_predictions(y_true, y_pred)
    metrics["input_dir"] = str(input_dir)
    metrics["model_path"] = str(model_path or config.MODEL_PATH)
    metrics["report_csv"] = str(report_csv)
    metrics["report_json"] = str(report_json)

    table.to_csv(report_csv, index=False)
    report_json.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    logger.metric(
        f"Accuracy={metrics['accuracy']:.3f} | "
        f"CORRECT={metrics['n_correct']} | WRONG={metrics['n_wrong']} | "
        f"Total={metrics['n_total']}"
    )
    logger.success(f"Per-row results → {report_csv}")
    logger.success(f"Summary metrics → {report_json.name}")

    # Print a short sample of wrongs for terminal reading
    wrongs = table[table["result"] == "WRONG"].head(10)
    if not wrongs.empty:
        logger.warning("Sample WRONG predictions (first 10):")
        for _, row in wrongs.iterrows():
            logger.warning(
                f"  {row['company']}: true={row['true_revenue_band']} "
                f"pred={row['predicted_revenue_band']} conf={row['confidence']}"
            )

    corrects = table[table["result"] == "CORRECT"].head(5)
    if not corrects.empty:
        logger.success("Sample CORRECT predictions (first 5):")
        for _, row in corrects.iterrows():
            logger.success(
                f"  {row['company']}: {row['predicted_revenue_band']} "
                f"conf={row['confidence']}"
            )

    logger.progress(f"Validate {progress_bar(100)}  Done")
    return metrics
