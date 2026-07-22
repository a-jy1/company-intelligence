"""Shared utilities: colored emoji logging, I/O helpers, JSON parsing."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src import config


# ANSI color codes — unique palette per log level
class _C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    # Unique hues
    CYAN = "\033[38;5;51m"       # INFO
    GREEN = "\033[38;5;46m"      # SUCCESS
    YELLOW = "\033[38;5;226m"    # WARNING
    RED = "\033[38;5;196m"       # ERROR
    MAGENTA = "\033[38;5;201m"   # TRAIN / progress
    ORANGE = "\033[38;5;208m"    # DATA
    BLUE = "\033[38;5;39m"       # API / predict
    WHITE = "\033[38;5;255m"


# Level → (emoji, color)
_LEVEL_STYLE: dict[str, tuple[str, str]] = {
    "DEBUG": ("🔬", _C.DIM),
    "INFO": ("ℹ️ ", _C.CYAN),
    "SUCCESS": ("✅", _C.GREEN),
    "WARNING": ("⚠️ ", _C.YELLOW),
    "ERROR": ("❌", _C.RED),
    "CRITICAL": ("💥", _C.RED),
    "TRAIN": ("🚀", _C.MAGENTA),
    "DATA": ("📦", _C.ORANGE),
    "PREDICT": ("🔮", _C.BLUE),
    "METRIC": ("📊", _C.GREEN),
    "PROGRESS": ("⏳", _C.MAGENTA),
}

SUCCESS_LEVEL = 25
TRAIN_LEVEL = 26
DATA_LEVEL = 27
PREDICT_LEVEL = 28
METRIC_LEVEL = 29
PROGRESS_LEVEL = 24

logging.addLevelName(SUCCESS_LEVEL, "SUCCESS")
logging.addLevelName(TRAIN_LEVEL, "TRAIN")
logging.addLevelName(DATA_LEVEL, "DATA")
logging.addLevelName(PREDICT_LEVEL, "PREDICT")
logging.addLevelName(METRIC_LEVEL, "METRIC")
logging.addLevelName(PROGRESS_LEVEL, "PROGRESS")


class ColoredEmojiFormatter(logging.Formatter):
    """Minimal colored logs with unique emoji per level."""

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        emoji, color = _LEVEL_STYLE.get(level, ("•", _C.WHITE))
        ts = datetime.now().strftime("%H:%M:%S")
        msg = record.getMessage()
        return f"{_C.DIM}{ts}{_C.RESET} {color}{emoji} [{level}]{_C.RESET} {msg}"


class PlainFormatter(logging.Formatter):
    """File-safe formatter without ANSI codes."""

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        emoji, _ = _LEVEL_STYLE.get(level, ("•", ""))
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"{ts} {emoji} [{level}] {record.getMessage()}"


class AppLogger(logging.Logger):
    """Logger with domain-specific convenience methods."""

    def success(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(SUCCESS_LEVEL):
            self._log(SUCCESS_LEVEL, msg, args, **kwargs)

    def train(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(TRAIN_LEVEL):
            self._log(TRAIN_LEVEL, msg, args, **kwargs)

    def data(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(DATA_LEVEL):
            self._log(DATA_LEVEL, msg, args, **kwargs)

    def predict(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(PREDICT_LEVEL):
            self._log(PREDICT_LEVEL, msg, args, **kwargs)

    def metric(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(METRIC_LEVEL):
            self._log(METRIC_LEVEL, msg, args, **kwargs)

    def progress(self, msg: str, *args: Any, **kwargs: Any) -> None:
        if self.isEnabledFor(PROGRESS_LEVEL):
            self._log(PROGRESS_LEVEL, msg, args, **kwargs)


logging.setLoggerClass(AppLogger)


def setup_logger(name: str, log_file: Path | None = None) -> AppLogger:
    """Create a console + optional file logger with colored emoji output."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # type: ignore[return-value]

    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(ColoredEmojiFormatter())
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(PlainFormatter())
        logger.addHandler(fh)

    return logger  # type: ignore[return-value]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp_slug() -> str:
    """Filesystem-safe timestamp slug."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def readable_date_slug() -> str:
    """Human-readable date for output filenames (YYYY-MM-DD)."""
    return datetime.now().strftime("%Y-%m-%d")


def safe_filename(name: str, max_len: int = 60) -> str:
    """Sanitize a string for use as a filename."""
    cleaned = re.sub(r"[^\w\-]+", "-", str(name).strip())
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    return (cleaned or "company")[:max_len]


def parse_json_value(value: Any) -> Any:
    """Parse a JSON string if possible; otherwise return the original value."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Tolerate single quotes
        try:
            return json.loads(text.replace("'", '"'))
        except (json.JSONDecodeError, TypeError):
            return value


def parse_numeric(value: Any) -> float | None:
    """Extract a numeric value from messy strings like '$1.2M', '500K'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().upper().replace(",", "").replace("$", "")
    if not text or text in {"NAN", "NONE", "NULL", "N/A", "-"}:
        return None
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    # "> 1B", "~500M", "1.2M"
    match = re.match(r"^([<>~]?)\s*(-?\d+(?:\.\d+)?)\s*([KMB])?$", text)
    if match:
        num = float(match.group(2))
        suffix = match.group(3)
        if suffix:
            num *= multipliers[suffix]
        return num
    # Range like "1 - 10M", "500M - 1B", "10-50M" → midpoint
    range_match = re.match(
        r"^(\d+(?:\.\d+)?)\s*([KMB])?\s*[-–]\s*(\d+(?:\.\d+)?)\s*([KMB])?$",
        text,
    )
    if range_match:
        lo = float(range_match.group(1))
        hi = float(range_match.group(3))
        lo_s, hi_s = range_match.group(2), range_match.group(4)
        if lo_s:
            lo *= multipliers[lo_s]
        if hi_s:
            hi *= multipliers[hi_s]
        elif lo_s:
            lo *= multipliers[lo_s]
            hi *= multipliers[lo_s]
        return (lo + hi) / 2.0
    try:
        return float(text)
    except ValueError:
        return None


def normalize_revenue_band_label(value: Any) -> str | None:
    """Normalize known slab strings to canonical REVENUE_BANDS labels."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text in config.REVENUE_BANDS:
        return text
    # Tolerate minor spacing / missing $
    compact = re.sub(r"\s+", " ", text.replace("$", "").strip())
    aliases = {
        "0 - 1M": "$0 - 1M",
        "0-1M": "$0 - 1M",
        "1 - 10M": "$1 - 10M",
        "1-10M": "$1 - 10M",
        "10 - 50M": "$10 - 50M",
        "10-50M": "$10 - 50M",
        "50 - 100M": "$50 - 100M",
        "50-100M": "$50 - 100M",
        "100 - 250M": "$100 - 250M",
        "100-250M": "$100 - 250M",
        "250 - 500M": "$250 - 500M",
        "250-500M": "$250 - 500M",
        "500M - 1B": "$500M - 1B",
        "500M-1B": "$500M - 1B",
        "> 1B": "> $1B",
        ">1B": "> $1B",
    }
    return aliases.get(compact)


def revenue_to_band(value: Any) -> str | None:
    """Map a raw revenue value / slab string to a discrete revenue band label."""
    direct = normalize_revenue_band_label(value)
    if direct:
        return direct
    amount = parse_numeric(value)
    if amount is None or amount < 0:
        return None
    for low, high, label in config.REVENUE_BAND_THRESHOLDS:
        if high is None:
            if amount >= low:
                return label
        elif low <= amount < high:
            return label
    return None


def discover_csv_files(directory: Path | None = None) -> list[Path]:
    """Discover all CSV files under the input directory (non-recursive)."""
    root = directory or config.INPUT_DIR
    files = sorted(root.glob("*.csv"))
    return files


def load_and_merge_csvs(directory: Path | None = None) -> pd.DataFrame:
    """Load every CSV in the input folder and concatenate them."""
    files = discover_csv_files(directory)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {directory or config.INPUT_DIR}")
    frames: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path, low_memory=False)
        df["_source_file"] = path.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write a JSON file with pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def row_to_dict(row: pd.Series) -> dict[str, Any]:
    """Convert a DataFrame row to a JSON-serializable dict."""
    result: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, float) and pd.isna(value):
            result[str(key)] = None
        elif isinstance(value, (pd.Timestamp,)):
            result[str(key)] = value.isoformat()
        else:
            result[str(key)] = value
    return result


def progress_bar(pct: float, width: int = 20) -> str:
    """Return a compact text progress bar for a percentage 0–100."""
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {pct:5.1f}%"
