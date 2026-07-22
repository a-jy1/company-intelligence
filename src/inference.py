"""Inference orchestration — load CSVs, predict, export JSON + CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.export import export_batch_results
from src.predictor import RevenueBandPredictor
from src.utils import AppLogger, discover_csv_files, progress_bar, setup_logger


logger: AppLogger = setup_logger("inference", config.LOGS_DIR / "predict.log")


def run_batch_inference(
    input_dir: Path | None = None,
    output_dir: Path | None = None,
    model_path: Path | None = None,
) -> list[Path]:
    """
    Run inference for every CSV in input_dir.

    Each input file produces:
      output/json/<filename>-<date>.json
      output/csv/<filename>-<date>.csv
    """
    root = input_dir or config.INPUT_DIR
    files = discover_csv_files(root)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {root}")

    logger.predict("Batch inference started")
    predictor = RevenueBandPredictor(model_path=model_path)
    predictor.load()

    written: list[Path] = []
    for idx, csv_path in enumerate(files, start=1):
        logger.predict(f"[{idx}/{len(files)}] {csv_path.name}")

        df = pd.read_csv(csv_path, low_memory=False)
        logger.data(f"Loaded {len(df)} rows")

        results = predictor.predict_dataframe(df)
        total = len(results)
        for i in range(1, total + 1):
            if i == total or i % max(1, total // 10) == 0:
                logger.progress(
                    f"{csv_path.stem} {progress_bar(i / total * 100)}  {i}/{total}"
                )

        json_path, csv_path_out = export_batch_results(
            results, csv_path.name, output_dir=output_dir
        )
        written.extend([json_path, csv_path_out])

    logger.success(f"Done — {len(files)} batch(es), {len(written)} file(s)")
    return written


def predict_single_company(company: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper used by the API layer."""
    predictor = RevenueBandPredictor()
    predictor.load()
    return predictor.predict_record(company)
