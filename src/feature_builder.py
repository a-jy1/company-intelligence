"""Modular feature engineering for company intelligence models."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.utils import AppLogger, parse_numeric, setup_logger


logger: AppLogger = setup_logger("feature_builder", config.LOGS_DIR / "train.log")


def _text_length(value: Any) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    return len(str(value))


def _word_count(value: Any) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    return len(re.findall(r"\b\w+\b", str(value)))


def _has_value(value: Any) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    if isinstance(value, str) and not value.strip():
        return 0
    if isinstance(value, (list, dict)) and len(value) == 0:
        return 0
    return 1


def _json_list_len(value: Any) -> int:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, str) and value.strip():
        return max(1, value.count(",") + 1)
    return 0


def _funding_total(value: Any) -> float:
    """Extract total funding amount from a funding JSON/object/string."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if not np.isnan(value) else 0.0
    if isinstance(value, dict):
        for key in ("total", "total_funding", "amount", "raised", "value"):
            if key in value:
                parsed = parse_numeric(value[key])
                return parsed if parsed is not None else 0.0
        rounds = value.get("rounds") or value.get("funding_rounds")
        if isinstance(rounds, list):
            total = 0.0
            for r in rounds:
                if isinstance(r, dict):
                    amt = parse_numeric(r.get("amount") or r.get("raised"))
                    if amt:
                        total += amt
            return total
    if isinstance(value, list):
        total = 0.0
        for item in value:
            if isinstance(item, dict):
                amt = parse_numeric(item.get("amount") or item.get("raised"))
                if amt:
                    total += amt
            else:
                amt = parse_numeric(item)
                if amt:
                    total += amt
        return total
    parsed = parse_numeric(value)
    return parsed if parsed is not None else 0.0


def _funding_rounds(value: Any) -> int:
    if isinstance(value, dict):
        rounds = value.get("rounds") or value.get("funding_rounds")
        if isinstance(rounds, list):
            return len(rounds)
        return 1 if value else 0
    if isinstance(value, list):
        return len(value)
    return 1 if _has_value(value) else 0


def _tech_stack_count(value: Any) -> int:
    return _json_list_len(value)


def _insights_signal_count(value: Any) -> int:
    return _json_list_len(value)


def _website_tld(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return "unknown"
    text = value.lower().strip()
    text = re.sub(r"^https?://", "", text)
    text = text.split("/")[0].split("?")[0]
    parts = text.split(".")
    if len(parts) >= 2:
        return parts[-1][:10]
    return "unknown"


def _has_phone(value: Any) -> int:
    return _has_value(value)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Build model features from a cleaned company dataframe.

    Returns:
        feature_df: DataFrame of engineered features (aligned to df index).
        numeric_features: list of numeric feature names.
        categorical_features: list of categorical feature names.
    """
    logger.data(f"Feature engineering — {len(df)} rows")
    out = pd.DataFrame(index=df.index)

    # --- Numeric base ---
    for col in config.NUMERIC_COLUMNS:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[col] = np.nan

    out["employee_count_log"] = np.log1p(out["employee_count"].fillna(0).clip(lower=0))
    out["followers_count_log"] = np.log1p(out["followers_count"].fillna(0).clip(lower=0))
    out["job_openings_filled"] = out["job_openings"].fillna(0).clip(lower=0)
    out["followers_per_employee"] = (
        out["followers_count"].fillna(0) / out["employee_count"].fillna(0).clip(lower=1)
    )

    # --- Funding ---
    if "funding" in df.columns:
        out["funding_total"] = df["funding"].map(_funding_total)
        out["funding_rounds"] = df["funding"].map(_funding_rounds)
        out["has_funding"] = (out["funding_total"] > 0).astype(int)
        out["funding_total_log"] = np.log1p(out["funding_total"].clip(lower=0))
    else:
        out["funding_total"] = 0.0
        out["funding_rounds"] = 0
        out["has_funding"] = 0
        out["funding_total_log"] = 0.0

    # --- Tech stack / insights ---
    if "tech_stack" in df.columns:
        out["tech_stack_count"] = df["tech_stack"].map(_tech_stack_count)
        out["has_tech_stack"] = (out["tech_stack_count"] > 0).astype(int)
    else:
        out["tech_stack_count"] = 0
        out["has_tech_stack"] = 0

    if "company_insights" in df.columns:
        out["insights_count"] = df["company_insights"].map(_insights_signal_count)
    else:
        out["insights_count"] = 0

    if "platform_specific_info" in df.columns:
        out["platform_info_keys"] = df["platform_specific_info"].map(_json_list_len)
    else:
        out["platform_info_keys"] = 0

    # --- Text richness ---
    for col in config.TEXT_COLUMNS:
        if col in df.columns:
            out[f"{col}_len"] = df[col].map(_text_length)
            out[f"{col}_words"] = df[col].map(_word_count)
            out[f"has_{col}"] = df[col].map(_has_value)
        else:
            out[f"{col}_len"] = 0
            out[f"{col}_words"] = 0
            out[f"has_{col}"] = 0

    out["profile_completeness"] = (
        out.filter(regex=r"^has_").sum(axis=1)
        + out["has_funding"]
        + out["has_tech_stack"]
    )

    # --- Website / phone ---
    if "website" in df.columns:
        out["has_website"] = df["website"].map(_has_value)
        out["website_tld"] = df["website"].map(_website_tld)
    else:
        out["has_website"] = 0
        out["website_tld"] = "unknown"

    if "phone" in df.columns:
        out["has_phone"] = df["phone"].map(_has_phone)
    else:
        out["has_phone"] = 0

    # --- Categoricals ---
    for col in config.CATEGORICAL_COLUMNS:
        if col in df.columns:
            out[col] = df[col].fillna("unknown").astype(str)
        else:
            out[col] = "unknown"

    # Ensure website_tld is categorical
    out["website_tld"] = out["website_tld"].fillna("unknown").astype(str)

    categorical_features = [
        c for c in config.CATEGORICAL_COLUMNS + ["website_tld"] if c in out.columns
    ]
    numeric_features = [c for c in out.columns if c not in categorical_features]

    # Fill numeric NaNs with median-friendly zeros for tree models
    for col in numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    logger.success(
        f"Built {len(numeric_features)} numeric + {len(categorical_features)} categorical features"
    )
    return out, numeric_features, categorical_features


def get_feature_matrix(
    feature_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Return ordered feature matrix and categorical column names for CatBoost."""
    ordered = numeric_features + categorical_features
    matrix = feature_df[ordered].copy()
    for col in categorical_features:
        matrix[col] = matrix[col].astype(str).fillna("unknown")
    return matrix, categorical_features
