"""Data cleaning and preparation pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src import config
from src.utils import (
    AppLogger,
    parse_json_value,
    parse_numeric,
    revenue_to_band,
    setup_logger,
)


logger: AppLogger = setup_logger("preprocess", config.LOGS_DIR / "train.log")


def _trim_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from all object/string columns."""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    return df


def _parse_json_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Parse known JSON string columns into Python objects."""
    for col in config.JSON_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(parse_json_value)
            logger.data(f"Parsed JSON column: {col}")
    return df


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert messy numeric columns to floats."""
    for col in config.NUMERIC_COLUMNS + [config.RAW_REVENUE_COLUMN]:
        if col in df.columns:
            df[col] = df[col].map(parse_numeric)
    return df


def _remove_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Clamp or null-out impossible numeric values."""
    if "employee_count" in df.columns:
        df.loc[df["employee_count"] < 0, "employee_count"] = None
        df.loc[df["employee_count"] > 5_000_000, "employee_count"] = None
    if "followers_count" in df.columns:
        df.loc[df["followers_count"] < 0, "followers_count"] = None
    if "job_openings" in df.columns:
        df.loc[df["job_openings"] < 0, "job_openings"] = None
    if config.RAW_REVENUE_COLUMN in df.columns:
        df.loc[df[config.RAW_REVENUE_COLUMN] < 0, config.RAW_REVENUE_COLUMN] = None
    return df


def _normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize categorical text (title-case / upper for country)."""
    if "country" in df.columns:
        df["country"] = df["country"].map(
            lambda x: x.strip().title() if isinstance(x, str) else x
        )
    if "state" in df.columns:
        df["state"] = df["state"].map(
            lambda x: x.strip().title() if isinstance(x, str) else x
        )
    if "industry" in df.columns:
        df["industry"] = df["industry"].map(
            lambda x: x.strip().title() if isinstance(x, str) else x
        )
    if "city" in df.columns:
        df["city"] = df["city"].map(
            lambda x: x.strip().title() if isinstance(x, str) else x
        )
    return df


def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate company rows using the best available key."""
    before = len(df)
    key_candidates = [
        ["social_id"],
        ["website"],
        ["social_name", "country"],
        ["social_url"],
    ]
    for keys in key_candidates:
        if all(k in df.columns for k in keys):
            subset = df.dropna(subset=keys, how="any")
            if not subset.empty:
                df = df.drop_duplicates(subset=keys, keep="first")
                logger.data(f"Deduped on {keys}: {before} → {len(df)} rows")
                return df.reset_index(drop=True)
    df = df.drop_duplicates(keep="first")
    logger.data(f"Deduped (full row): {before} → {len(df)} rows")
    return df.reset_index(drop=True)


def ensure_revenue_band(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the target revenue_band column exists, derived from revenue if needed."""
    if config.TARGET_COLUMN in df.columns:
        # Normalize existing labels
        df[config.TARGET_COLUMN] = df[config.TARGET_COLUMN].map(
            lambda x: x.strip() if isinstance(x, str) else revenue_to_band(x)
        )
    elif config.RAW_REVENUE_COLUMN in df.columns:
        df[config.TARGET_COLUMN] = df[config.RAW_REVENUE_COLUMN].map(revenue_to_band)
        logger.data(f"Derived '{config.TARGET_COLUMN}' from '{config.RAW_REVENUE_COLUMN}'")
    else:
        logger.warning(
            f"Neither '{config.TARGET_COLUMN}' nor '{config.RAW_REVENUE_COLUMN}' found"
        )
        df[config.TARGET_COLUMN] = None
    return df


def clean_dataframe(df: pd.DataFrame, for_training: bool = True) -> pd.DataFrame:
    """
    Full cleaning pipeline.

    Args:
        df: Raw merged dataframe.
        for_training: If True, drop rows missing the target label.

    Returns:
        Cleaned dataframe ready for feature engineering.
    """
    logger.data(f"Cleaning started — {len(df)} rows, {len(df.columns)} columns")
    df = df.copy()
    df = _trim_strings(df)
    df = _parse_json_columns(df)
    df = _coerce_numeric_columns(df)
    df = _remove_impossible_values(df)
    df = _normalize_categories(df)
    df = _deduplicate(df)
    df = ensure_revenue_band(df)

    if for_training and config.TARGET_COLUMN in df.columns:
        before = len(df)
        df = df[df[config.TARGET_COLUMN].notna()].copy()
        df = df[df[config.TARGET_COLUMN].isin(config.REVENUE_BANDS)].copy()
        logger.data(f"Rows with valid target: {len(df)} (dropped {before - len(df)})")

    logger.success(f"Cleaning complete — {len(df)} rows ready")
    return df.reset_index(drop=True)


def company_display_name(record: dict[str, Any]) -> str:
    """Pick the best human-readable company name from a record."""
    for key in ("social_name", "company_name", "name", "website", "social_handle"):
        value = record.get(key)
        if value and isinstance(value, str) and value.strip():
            return value.strip()
    return "unknown-company"
