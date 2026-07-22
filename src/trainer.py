"""Model training with CatBoost (LightGBM / XGBoost swappable)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from src import config
from src.utils import AppLogger, progress_bar, setup_logger, utc_now_iso


logger: AppLogger = setup_logger("trainer", config.LOGS_DIR / "train.log")


class ProgressCallback:
    """CatBoost callback that logs training completion percentage with emoji."""

    def __init__(self, total_iterations: int, every_pct: int = 10) -> None:
        self.total = max(total_iterations, 1)
        self.every_pct = max(every_pct, 1)
        self._last_logged_bucket = -1

    def after_iteration(self, info: Any) -> bool:
        iteration = info.iteration + 1  # 1-based
        pct = (iteration / self.total) * 100.0
        bucket = int(pct // self.every_pct) * self.every_pct
        if bucket > self._last_logged_bucket or iteration == self.total:
            self._last_logged_bucket = bucket
            metrics = ""
            if hasattr(info, "metrics") and info.metrics:
                for key in ("TotalF1", "MultiClass", "Accuracy"):
                    for dataset_metrics in info.metrics.values():
                        if key not in dataset_metrics:
                            continue
                        raw = dataset_metrics[key]
                        # CatBoost may return a list of per-iteration values
                        value = raw[-1] if isinstance(raw, (list, tuple)) else raw
                        try:
                            metrics = f" | {key}={float(value):.4f}"
                        except (TypeError, ValueError):
                            metrics = f" | {key}={value}"
                        break
                    if metrics:
                        break
            logger.progress(
                f"Training {progress_bar(pct)}  iter {iteration}/{self.total}{metrics}"
            )
        return True  # continue training


class ModelBackend(Protocol):
    """Protocol for interchangeable boosting backends."""

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_val: pd.DataFrame,
        y_val: np.ndarray,
        cat_features: list[str],
    ) -> Any: ...

    def predict(self, x: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray: ...

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]: ...

    def save(self, path: Path) -> None: ...


class CatBoostBackend:
    """CatBoost classifier backend with progress logging."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = {**config.CATBOOST_PARAMS, **(params or {})}
        self.model: CatBoostClassifier | None = None

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: np.ndarray,
        x_val: pd.DataFrame,
        y_val: np.ndarray,
        cat_features: list[str],
    ) -> CatBoostClassifier:
        cat_idx = [x_train.columns.get_loc(c) for c in cat_features if c in x_train.columns]
        train_pool = Pool(x_train, y_train, cat_features=cat_idx)
        val_pool = Pool(x_val, y_val, cat_features=cat_idx)

        iterations = int(self.params.get("iterations", 300))
        self.model = CatBoostClassifier(**self.params)
        logger.train(f"CatBoost training started — {iterations} iterations")
        logger.progress(f"Training {progress_bar(0.0)}  iter 0/{iterations}")

        self.model.fit(
            train_pool,
            eval_set=val_pool,
            callbacks=[ProgressCallback(iterations, config.PROGRESS_LOG_EVERY_PCT)],
        )
        logger.success(f"CatBoost training finished — {progress_bar(100.0)}")
        return self.model

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict(x).reshape(-1)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(x)

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float]:
        assert self.model is not None
        importances = self.model.get_feature_importance()
        return {
            name: float(score)
            for name, score in sorted(
                zip(feature_names, importances), key=lambda t: t[1], reverse=True
            )
        }

    def save(self, path: Path) -> None:
        assert self.model is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))


def create_backend(name: str | None = None) -> CatBoostBackend:
    """
    Factory for model backends.

    Currently returns CatBoost. LightGBM / XGBoost hooks are documented so
    future models can plug in without changing the training orchestration.
    """
    backend = (name or config.MODEL_BACKEND).lower()
    if backend == "catboost":
        return CatBoostBackend()
    if backend in {"lightgbm", "xgboost"}:
        logger.warning(
            f"Backend '{backend}' selected — falling back to CatBoost. "
            "Add a dedicated backend class to enable it."
        )
        return CatBoostBackend()
    raise ValueError(f"Unsupported MODEL_BACKEND: {backend}")


def cross_validate(
    x: pd.DataFrame,
    y: np.ndarray,
    cat_features: list[str],
    n_folds: int | None = None,
) -> dict[str, float]:
    """Run stratified K-fold CV and return mean accuracy / F1."""
    from sklearn.metrics import accuracy_score, f1_score

    folds = n_folds or config.CV_FOLDS
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_SEED)
    acc_scores: list[float] = []
    f1_scores: list[float] = []

    logger.train(f"Cross-validation — {folds} folds")
    for fold_i, (train_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        fold_pct = (fold_i / folds) * 100.0
        logger.progress(f"CV fold {fold_i}/{folds} {progress_bar(fold_pct)}")
        backend = create_backend()
        backend.fit(
            x.iloc[train_idx],
            y[train_idx],
            x.iloc[val_idx],
            y[val_idx],
            cat_features,
        )
        preds = backend.predict(x.iloc[val_idx])
        acc_scores.append(float(accuracy_score(y[val_idx], preds)))
        f1_scores.append(
            float(f1_score(y[val_idx], preds, average="weighted", zero_division=0))
        )

    result = {
        "cv_accuracy_mean": float(np.mean(acc_scores)),
        "cv_accuracy_std": float(np.std(acc_scores)),
        "cv_f1_mean": float(np.mean(f1_scores)),
        "cv_f1_std": float(np.std(f1_scores)),
    }
    logger.metric(
        f"CV Accuracy={result['cv_accuracy_mean']:.3f}±{result['cv_accuracy_std']:.3f} "
        f"| F1={result['cv_f1_mean']:.3f}±{result['cv_f1_std']:.3f}"
    )
    return result


def train_model(
    feature_matrix: pd.DataFrame,
    labels: pd.Series,
    cat_features: list[str],
    run_cv: bool = True,
) -> dict[str, Any]:
    """
    Full training orchestration with 70% train / 20% test / 10% eval.

    - Train: fit model
    - Test: early-stopping / validation during fit
    - Eval: final holdout metrics (touched once)

    Returns a package dict with model backend, label encoder, metrics, metadata.
    """
    train_frac = 1.0 - config.TEST_SIZE - config.EVAL_SIZE
    if train_frac <= 0:
        raise ValueError("TEST_SIZE + EVAL_SIZE must be < 1.0")

    logger.train(
        f"Preparing 70/20/10 split "
        f"(train={train_frac:.0%} test={config.TEST_SIZE:.0%} eval={config.EVAL_SIZE:.0%})"
    )
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels.astype(str))

    # First peel off the 10% evaluation holdout
    x_rest, x_eval, y_rest, y_eval = train_test_split(
        feature_matrix,
        y,
        test_size=config.EVAL_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    # From remaining 90%, take 20% of full ≈ 22.2% of rest as test → 70% train
    relative_test = config.TEST_SIZE / (1.0 - config.EVAL_SIZE)
    x_train, x_test, y_train, y_test = train_test_split(
        x_rest,
        y_rest,
        test_size=relative_test,
        random_state=config.RANDOM_SEED,
        stratify=y_rest,
    )
    logger.data(
        f"Train={len(x_train)} | Test={len(x_test)} | Eval={len(x_eval)} | "
        f"Classes={list(encoder.classes_)}"
    )

    cv_metrics: dict[str, float] = {}
    if run_cv and len(np.unique(y_train)) >= 2 and len(x_train) >= config.CV_FOLDS * 2:
        try:
            cv_metrics = cross_validate(x_train, y_train, cat_features)
        except ValueError as exc:
            logger.warning(f"CV skipped: {exc}")

    backend = create_backend()
    backend.fit(x_train, y_train, x_test, y_test, cat_features)

    from src.evaluate import evaluate_model

    # Primary metrics on untouched eval holdout
    eval_metrics = evaluate_model(
        backend,
        x_eval,
        y_eval,
        class_names=list(encoder.classes_),
        feature_names=list(feature_matrix.columns),
    )
    eval_metrics["split"] = {
        "train": int(len(x_train)),
        "test": int(len(x_test)),
        "eval": int(len(x_eval)),
        "train_frac": train_frac,
        "test_frac": config.TEST_SIZE,
        "eval_frac": config.EVAL_SIZE,
    }
    eval_metrics.update(cv_metrics)

    package = {
        "backend": backend,
        "label_encoder": encoder,
        "feature_names": list(feature_matrix.columns),
        "categorical_features": cat_features,
        "metrics": eval_metrics,
        "classes": list(encoder.classes_),
    }
    return package


def save_training_artifacts(package: dict[str, Any]) -> Path:
    """Persist model, label encoder, and metadata to the models directory."""
    backend: CatBoostBackend = package["backend"]
    backend.save(config.MODEL_PATH)
    joblib.dump(package["label_encoder"], config.LABEL_ENCODER_PATH)

    metadata = {
        "model_name": config.MODEL_NAME,
        "model_version": config.MODEL_VERSION,
        "model_backend": config.MODEL_BACKEND,
        "model_path": str(config.MODEL_PATH),
        "trained_at": utc_now_iso(),
        "feature_names": package["feature_names"],
        "categorical_features": package["categorical_features"],
        "classes": package["classes"],
        "metrics": package["metrics"],
        "hyperparameters": config.CATBOOST_PARAMS,
        "target_column": config.TARGET_COLUMN,
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    logger.success(f"Model saved → {config.MODEL_PATH.name}")
    logger.success(f"Metadata saved → {config.METADATA_PATH.name}")
    return config.MODEL_PATH
