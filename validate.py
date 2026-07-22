#!/usr/bin/env python3
"""Validate model predictions against known revenue bands (CORRECT vs WRONG)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.utils import AppLogger, progress_bar, setup_logger
from src.validate import run_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check predictions against known revenue bands. "
            "Writes a CSV with CORRECT/WRONG per company."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.INPUT_DIR,
        help="Folder of labeled CSVs (must include revenue or revenue_band)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.OUTPUT_DIR,
        help="Where to write validation-results.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.MODEL_PATH,
        help="Path to trained .cbm model",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional: only score the first N rows (faster smoke test)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger: AppLogger = setup_logger("validate_cli", config.LOGS_DIR / "validate.log")

    logger.train("══════════════════════════════════════")
    logger.train("  Company Intelligence — Validate")
    logger.train("══════════════════════════════════════")
    logger.progress(f"Pipeline {progress_bar(0)}  Start")

    if not args.model.exists():
        logger.error(f"Model not found: {args.model}. Run train.py first.")
        return 1

    try:
        metrics = run_validation(
            input_dir=args.input_dir,
            model_path=args.model,
            output_dir=args.output_dir,
            limit=args.limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error(str(exc))
        return 1

    logger.progress(f"Pipeline {progress_bar(100)}  Done")
    logger.success(
        f"Open {metrics['report_csv']} — column 'result' is CORRECT or WRONG"
    )
    if str(args.input_dir.resolve()) == str((ROOT / "train").resolve()):
        logger.warning(
            "You validated on ./train (same data used for training). "
            "Accuracy will look better than real-world. Prefer a held-out sample."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
