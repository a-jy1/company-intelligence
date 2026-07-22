#!/usr/bin/env python3
"""Train the revenue-band CatBoost model end-to-end."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed as a script
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.feature_builder import build_features, get_feature_matrix
from src.preprocess import clean_dataframe
from src.trainer import save_training_artifacts, train_model
from src.utils import (
    AppLogger,
    load_and_merge_csvs,
    progress_bar,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train company revenue-band model")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.INPUT_DIR,
        help="Directory containing company CSV files",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip cross-validation for faster training",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=config.MODEL_BACKEND,
        help="Model backend: catboost | lightgbm | xgboost",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger: AppLogger = setup_logger("train", config.LOGS_DIR / "train.log")

    logger.train("══════════════════════════════════════")
    logger.train("  Company Intelligence — Training")
    logger.train("══════════════════════════════════════")
    logger.progress(f"Pipeline {progress_bar(0)}  Load data")

    if args.backend:
        config.MODEL_BACKEND = args.backend

    df = load_and_merge_csvs(args.input_dir)
    logger.data(f"Merged {len(df)} rows from {args.input_dir}")
    logger.progress(f"Pipeline {progress_bar(15)}  Clean data")

    cleaned = clean_dataframe(df, for_training=True)
    if cleaned.empty or config.TARGET_COLUMN not in cleaned.columns:
        logger.error("No training rows with a valid revenue_band target")
        return 1

    label_counts = cleaned[config.TARGET_COLUMN].value_counts().to_dict()
    logger.data(f"Label distribution: {label_counts}")
    logger.progress(f"Pipeline {progress_bar(30)}  Feature engineering")

    features, numeric_feats, cat_feats = build_features(cleaned)
    matrix, cat_features = get_feature_matrix(features, numeric_feats, cat_feats)
    labels = cleaned[config.TARGET_COLUMN].astype(str)

    # Drop classes with fewer than 2 samples (breaks stratify / CV)
    counts = labels.value_counts()
    keep = counts[counts >= 2].index
    mask = labels.isin(keep)
    if mask.sum() < len(labels):
        dropped = int((~mask).sum())
        logger.warning(f"Dropping {dropped} rows from rare classes (<2 samples)")
        matrix = matrix.loc[mask].reset_index(drop=True)
        labels = labels.loc[mask].reset_index(drop=True)

    if labels.nunique() < 2:
        logger.error("Need at least 2 revenue-band classes to train a classifier")
        return 1

    logger.progress(f"Pipeline {progress_bar(45)}  Train / CV")
    package = train_model(
        matrix,
        labels,
        cat_features,
        run_cv=not args.no_cv,
    )

    logger.progress(f"Pipeline {progress_bar(90)}  Save artifacts")
    save_training_artifacts(package)

    metrics = package["metrics"]
    logger.metric(
        f"Final Accuracy={metrics.get('accuracy', 0):.3f} | "
        f"F1={metrics.get('f1_weighted', 0):.3f}"
    )
    logger.progress(f"Pipeline {progress_bar(100)}  Done")
    logger.success(f"Training complete — model at {config.MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
