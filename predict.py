#!/usr/bin/env python3
"""Batch prediction — write one JSON file per company."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.inference import run_batch_inference
from src.utils import AppLogger, progress_bar, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict revenue bands for companies")
    parser.add_argument("--input-dir", type=Path, default=config.INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--model", type=Path, default=config.MODEL_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger: AppLogger = setup_logger("predict", config.LOGS_DIR / "predict.log")

    logger.predict("══════════════════════════════════════")
    logger.predict("  Company Intelligence — Prediction")
    logger.predict("══════════════════════════════════════")
    logger.progress(f"Pipeline {progress_bar(0)}  Start")

    try:
        paths = run_batch_inference(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            model_path=args.model,
        )
    except FileNotFoundError as exc:
        logger.error(str(exc))
        return 1

    logger.progress(f"Pipeline {progress_bar(100)}  Done")
    logger.success(f"Exported {len(paths)} file(s) (JSON + CSV per input)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
