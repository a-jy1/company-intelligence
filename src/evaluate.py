"""Model evaluation metrics and artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import os
import tempfile

# Keep matplotlib cache writable in constrained environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config
from src.utils import AppLogger, setup_logger, utc_now_iso


logger: AppLogger = setup_logger("evaluate", config.LOGS_DIR / "train.log")


def evaluate_model(
    backend: Any,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    feature_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, confusion matrix, feature importance."""
    preds = backend.predict(x_test)
    proba = backend.predict_proba(x_test)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision_weighted": float(
            precision_score(y_test, preds, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_test, preds, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(f1_score(y_test, preds, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_test, preds, target_names=class_names, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "evaluated_at": utc_now_iso(),
        "test_size": int(len(y_test)),
    }

    # Multiclass ROC-AUC (OvR) when possible
    try:
        if proba.shape[1] >= 2 and len(np.unique(y_test)) >= 2:
            metrics["roc_auc_ovr_weighted"] = float(
                roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
            )
    except ValueError as exc:
        logger.warning(f"ROC-AUC skipped: {exc}")

    importance = backend.get_feature_importance(feature_names)
    metrics["feature_importance"] = importance
    metrics["top_features"] = list(importance.items())[: config.TOP_N_FEATURES]

    logger.metric(f"Accuracy={metrics['accuracy']:.3f}")
    logger.metric(f"Precision={metrics['precision_weighted']:.3f}")
    logger.metric(f"Recall={metrics['recall_weighted']:.3f}")
    logger.metric(f"F1={metrics['f1_weighted']:.3f}")
    if "roc_auc_ovr_weighted" in metrics:
        logger.metric(f"ROC-AUC={metrics['roc_auc_ovr_weighted']:.3f}")

    _save_evaluation_artifacts(metrics, class_names, importance)
    return metrics


def _save_evaluation_artifacts(
    metrics: dict[str, Any],
    class_names: list[str],
    importance: dict[str, float],
) -> None:
    """Persist metrics JSON, confusion matrix plot, and feature importance plot."""
    metrics_path = config.LOGS_DIR / f"metrics-{config.MODEL_NAME}-{config.MODEL_VERSION}.json"
    # Drop huge nested blobs for a clean summary file copy
    summary = {
        k: v
        for k, v in metrics.items()
        if k not in {"classification_report", "feature_importance"}
    }
    summary["top_features"] = metrics.get("top_features", [])
    metrics_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.success(f"Metrics saved → {metrics_path.name}")

    # Full report
    full_path = config.LOGS_DIR / f"eval-full-{config.MODEL_NAME}-{config.MODEL_VERSION}.json"
    full_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    _plot_confusion_matrix(metrics["confusion_matrix"], class_names)
    _plot_feature_importance(importance)


def _plot_confusion_matrix(matrix: list[list[int]], class_names: list[str]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = np.array(matrix)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True",
        xlabel="Predicted",
        title="Confusion Matrix — Revenue Band",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    path = config.LOGS_DIR / f"confusion-matrix-{config.MODEL_VERSION}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.success(f"Confusion matrix → {path.name}")
    return path


def _plot_feature_importance(importance: dict[str, float], top_n: int = 15) -> Path:
    items = list(importance.items())[:top_n]
    if not items:
        return config.LOGS_DIR / "feature-importance-empty.png"
    names, scores = zip(*reversed(items))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names, scores, color="#2E86AB")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(items)} Feature Importances")
    fig.tight_layout()
    path = config.LOGS_DIR / f"feature-importance-{config.MODEL_VERSION}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.success(f"Feature importance → {path.name}")
    return path
