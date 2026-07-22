"""Central configuration for the Company Intelligence ML platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
INPUT_DIR: Path = Path(os.getenv("INPUT_DIR", PROJECT_ROOT / "input"))
OUTPUT_DIR: Path = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "output"))
MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR: Path = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
LOGS_DIR: Path = Path(os.getenv("LOGS_DIR", PROJECT_ROOT / "logs"))

OUTPUT_JSON_DIR: Path = OUTPUT_DIR / "json"
OUTPUT_CSV_DIR: Path = OUTPUT_DIR / "csv"

for _dir in (INPUT_DIR, OUTPUT_DIR, OUTPUT_JSON_DIR, OUTPUT_CSV_DIR, MODELS_DIR, DATA_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Model identity
# ---------------------------------------------------------------------------
MODEL_NAME: str = os.getenv("MODEL_NAME", "revenue-band")
MODEL_VERSION: str = os.getenv("MODEL_VERSION", "v2")
MODEL_BACKEND: str = os.getenv("MODEL_BACKEND", "catboost")  # catboost | lightgbm | xgboost
MODEL_FILENAME: str = f"{MODEL_NAME}-{MODEL_VERSION}.cbm"
MODEL_PATH: Path = MODELS_DIR / MODEL_FILENAME
METADATA_PATH: Path = MODELS_DIR / f"{MODEL_NAME}-{MODEL_VERSION}.meta.json"
LABEL_ENCODER_PATH: Path = MODELS_DIR / f"{MODEL_NAME}-{MODEL_VERSION}.labels.joblib"

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET_COLUMN: str = "revenue_band"
RAW_REVENUE_COLUMN: str = "revenue"

# Labels match train/companyRecord.csv revenue / estimated_revenue_band
REVENUE_BANDS: list[str] = [
    "$0 - 1M",
    "$1 - 10M",
    "$10 - 50M",
    "$50 - 100M",
    "$100 - 250M",
    "$250 - 500M",
    "$500M - 1B",
    "> $1B",
]

REVENUE_BAND_THRESHOLDS: list[tuple[float, float | None, str]] = [
    (0, 1_000_000, "$0 - 1M"),
    (1_000_000, 10_000_000, "$1 - 10M"),
    (10_000_000, 50_000_000, "$10 - 50M"),
    (50_000_000, 100_000_000, "$50 - 100M"),
    (100_000_000, 250_000_000, "$100 - 250M"),
    (250_000_000, 500_000_000, "$250 - 500M"),
    (500_000_000, 1_000_000_000, "$500M - 1B"),
    (1_000_000_000, None, "> $1B"),
]

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
JSON_COLUMNS: list[str] = [
    "platform_specific_info",
    "funding",
    "tech_stack",
    "company_insights",
]

TEXT_COLUMNS: list[str] = [
    "about",
    "description",
    "overview",
    "specialities",
    "industry",
    "address",
    "full_address",
]

CATEGORICAL_COLUMNS: list[str] = [
    "city",
    "state",
    "country",
    "platform_name",
    "industry",
]

NUMERIC_COLUMNS: list[str] = [
    "employee_count",
    "job_openings",
]

# Excluded from revenue prediction (kept in CSV for display only)
EXCLUDED_FEATURE_COLUMNS: list[str] = [
    "followers_count",
]

ID_COLUMNS: list[str] = [
    "social_id",
    "social_urn",
    "social_handle",
    "social_url",
    "website",
    "phone",
]

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
# Holdout fractions of the full labeled set (must sum with train to 1.0)
TEST_SIZE: float = float(os.getenv("TEST_SIZE", "0.2"))  # 20% — early stopping / tune
EVAL_SIZE: float = float(os.getenv("EVAL_SIZE", "0.1"))  # 10% — final holdout
# Train = 1 - TEST_SIZE - EVAL_SIZE → 70%
CV_FOLDS: int = int(os.getenv("CV_FOLDS", "3"))

CATBOOST_PARAMS: dict[str, Any] = {
    "iterations": int(os.getenv("CB_ITERATIONS", "300")),
    "learning_rate": float(os.getenv("CB_LEARNING_RATE", "0.08")),
    "depth": int(os.getenv("CB_DEPTH", "6")),
    "l2_leaf_reg": float(os.getenv("CB_L2_LEAF_REG", "3.0")),
    "loss_function": "MultiClass",
    "eval_metric": "TotalF1",
    "random_seed": RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
    "auto_class_weights": "Balanced",
}

LIGHTGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.08,
    "max_depth": 6,
    "num_leaves": 31,
    "random_state": RANDOM_SEED,
    "class_weight": "balanced",
}

XGBOOST_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.08,
    "max_depth": 6,
    "random_state": RANDOM_SEED,
    "objective": "multi: softprob",
    "eval_metric": "mlogloss",
}

# ---------------------------------------------------------------------------
# Logging / API
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
TOP_N_FEATURES: int = int(os.getenv("TOP_N_FEATURES", "8"))
PROGRESS_LOG_EVERY_PCT: int = int(os.getenv("PROGRESS_LOG_EVERY_PCT", "10"))
