"""Batch export: JSON array + CSV from prediction results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.utils import AppLogger, readable_date_slug, safe_filename, setup_logger


logger: AppLogger = setup_logger("export", config.LOGS_DIR / "predict.log")

CSV_INPUT_COLUMNS = [
    "social_name",
    "social_url",
    "website",
    "industry",
    "country",
    "state",
    "city",
    "employee_count",
    "followers_count",
    "revenue",
    "revenue_band",
]


def extract_linkedin_profile(record: dict[str, Any]) -> str | None:
    """Resolve the LinkedIn company profile URL from a company record."""
    for key in ("linkedInProfile", "linkedin_profile", "social_url", "linkedin_url"):
        value = record.get(key)
        if value and str(value).strip():
            return str(value).strip()
    handle = record.get("social_handle")
    if handle and str(handle).strip():
        handle = str(handle).strip().strip("/")
        return f"https://www.linkedin.com/company/{handle}"
    return None


def build_prediction_record(
    input_data: dict[str, Any],
    output_data: dict[str, Any],
) -> dict[str, Any]:
    """Standard batch/API record shape."""
    return {
        "linkedInProfile": extract_linkedin_profile(input_data),
        "input": input_data,
        "output": output_data,
    }


def batch_output_paths(
    input_filename: str | Path,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """
    Paths for one input CSV batch.

    Example: 10krecords.csv →
      output/json/10krecords-2026-07-22.json
      output/csv/10krecords-2026-07-22.csv
    """
    stem = safe_filename(Path(input_filename).stem)
    batch_name = f"{stem}-{readable_date_slug()}"
    root = output_dir or config.OUTPUT_DIR
    return (
        root / "json" / f"{batch_name}.json",
        root / "csv" / f"{batch_name}.csv",
    )


def _flatten_record_for_csv(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten one prediction record into a CSV row."""
    input_data = record.get("input") or {}
    output_data = record.get("output") or {}
    row: dict[str, Any] = {"linkedInProfile": record.get("linkedInProfile")}

    for col in CSV_INPUT_COLUMNS:
        row[col] = input_data.get(col)

    row["predicted_revenue_band"] = output_data.get("predicted_revenue_band")
    row["confidence"] = output_data.get("confidence")
    row["model_version"] = output_data.get("model_version")
    row["prediction_time"] = output_data.get("prediction_time")

    reasoning = output_data.get("reasoning") or []
    row["reasoning"] = " | ".join(reasoning) if isinstance(reasoning, list) else reasoning

    features = output_data.get("important_features") or []
    row["important_features"] = json.dumps(features, default=str)

    return row


def write_csv_from_records(records: list[dict[str, Any]], csv_path: Path) -> Path:
    """Convert prediction records to a flat CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_flatten_record_for_csv(r) for r in records]
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def write_json_batch(records: list[dict[str, Any]], json_path: Path) -> Path:
    """Write prediction records as a JSON array."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, default=str, ensure_ascii=False)
    return json_path


def export_batch_results(
    records: list[dict[str, Any]],
    input_filename: str | Path,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write JSON array + CSV for one input file batch."""
    json_path, csv_path = batch_output_paths(input_filename, output_dir)
    write_json_batch(records, json_path)
    write_csv_from_records(records, csv_path)
    logger.success(f"JSON → {json_path.name} ({len(records)} records)")
    logger.success(f"CSV  → {csv_path.name}")
    return json_path, csv_path
