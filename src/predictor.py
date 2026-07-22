"""Prediction and reasoning helpers for trained models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src import config
from src.export import build_prediction_record
from src.feature_builder import build_features, get_feature_matrix
from src.preprocess import clean_dataframe
from src.utils import AppLogger, row_to_dict, setup_logger, utc_now_iso


logger: AppLogger = setup_logger("predictor", config.LOGS_DIR / "predict.log")


class RevenueBandPredictor:
    """Load a trained model and produce revenue-band predictions with reasoning."""

    def __init__(
        self,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
        label_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or config.MODEL_PATH
        self.metadata_path = metadata_path or config.METADATA_PATH
        self.label_path = label_path or config.LABEL_ENCODER_PATH
        self.model: CatBoostClassifier | None = None
        self.label_encoder: Any = None
        self.metadata: dict[str, Any] = {}
        self.feature_names: list[str] = []
        self.categorical_features: list[str] = []
        self._loaded = False

    def load(self) -> None:
        """Load model weights, label encoder, and training metadata."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Run train.py first."
            )
        self.model = CatBoostClassifier()
        self.model.load_model(str(self.model_path))

        if self.label_path.exists():
            self.label_encoder = joblib.load(self.label_path)
        else:
            raise FileNotFoundError(f"Label encoder missing: {self.label_path}")

        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.feature_names = list(self.metadata.get("feature_names", []))
            self.categorical_features = list(
                self.metadata.get("categorical_features", [])
            )
        else:
            logger.warning("Metadata file missing — feature alignment may be limited")

        self._loaded = True
        version = self.metadata.get("model_version", config.MODEL_VERSION)
        logger.success(f"Model loaded — {config.MODEL_NAME}-{version}")

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _align_features(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """Align inference features to the training schema."""
        if not self.feature_names:
            return matrix
        aligned = pd.DataFrame(index=matrix.index)
        for col in self.feature_names:
            if col in matrix.columns:
                aligned[col] = matrix[col]
            elif col in self.categorical_features:
                aligned[col] = "unknown"
            else:
                aligned[col] = 0
        for col in self.categorical_features:
            if col in aligned.columns:
                aligned[col] = aligned[col].astype(str).fillna("unknown")
        return aligned

    def _important_features_for_row(
        self, row_features: pd.Series, top_n: int | None = None
    ) -> list[dict[str, Any]]:
        """Return top contributing features using global importance × value presence."""
        assert self.model is not None
        top_n = top_n or config.TOP_N_FEATURES
        global_imp = self.model.get_feature_importance()
        names = self.feature_names or list(row_features.index)
        scored: list[tuple[str, float, Any]] = []
        for name, imp in zip(names, global_imp):
            value = row_features.get(name)
            # Boost score when feature has a non-default value
            presence = 1.0
            if value in (0, 0.0, "unknown", None, ""):
                presence = 0.35
            scored.append((name, float(imp) * presence, value))
        scored.sort(key=lambda t: t[1], reverse=True)
        return [
            {"feature": n, "importance": round(s, 4), "value": v}
            for n, s, v in scored[:top_n]
        ]

    def _build_reasoning(
        self,
        predicted_band: str,
        confidence: float,
        important: list[dict[str, Any]],
    ) -> list[str]:
        """Human-readable reasoning bullets derived from top features."""
        reasons: list[str] = [
            f"Predicted revenue band '{predicted_band}' with {confidence:.0%} confidence."
        ]
        for item in important[:5]:
            feat = item["feature"]
            val = item["value"]
            if feat == "employee_count" or feat == "employee_count_log":
                reasons.append(f"Employee scale signal: {val}.")
            elif feat == "followers_count" or feat == "followers_count_log":
                reasons.append(f"Social reach (followers) signal: {val}.")
            elif feat.startswith("funding"):
                reasons.append(f"Funding signal ({feat}): {val}.")
            elif feat == "tech_stack_count":
                reasons.append(f"Technology footprint size: {val} technologies.")
            elif feat in {"industry", "country", "state", "city"}:
                reasons.append(f"Category context — {feat}: {val}.")
            elif feat == "profile_completeness":
                reasons.append(f"Profile completeness score: {val}.")
            elif feat.endswith("_words") or feat.endswith("_len"):
                reasons.append(f"Text richness ({feat}): {val}.")
            else:
                reasons.append(f"Contributing feature {feat}={val}.")
        return reasons

    def predict_dataframe(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Run predictions for every row in a raw company dataframe."""
        self._ensure_loaded()
        assert self.model is not None and self.label_encoder is not None

        cleaned = clean_dataframe(df, for_training=False)
        features, numeric_feats, cat_feats = build_features(cleaned)
        matrix, _ = get_feature_matrix(features, numeric_feats, cat_feats)
        matrix = self._align_features(matrix)

        logger.predict(f"Running inference on {len(matrix)} companies")
        proba = self.model.predict_proba(matrix)
        pred_idx = np.argmax(proba, axis=1)
        labels = self.label_encoder.inverse_transform(pred_idx)
        confidences = proba[np.arange(len(pred_idx)), pred_idx]

        version = (
            f"{self.metadata.get('model_name', config.MODEL_NAME)}-"
            f"{self.metadata.get('model_version', config.MODEL_VERSION)}"
        )
        results: list[dict[str, Any]] = []
        for i, (_, raw_row) in enumerate(cleaned.iterrows()):
            important = self._important_features_for_row(matrix.iloc[i])
            band = str(labels[i])
            conf = float(confidences[i])
            input_data = row_to_dict(
                raw_row.drop(labels=["_source_file"], errors="ignore")
            )
            output_data = {
                "predicted_revenue_band": band,
                "confidence": round(conf, 4),
                "model_version": version,
                "prediction_time": utc_now_iso(),
                "important_features": important,
                "reasoning": self._build_reasoning(band, conf, important),
            }
            results.append(build_prediction_record(input_data, output_data))

        logger.success(f"Predictions complete — {len(results)} companies")
        return results

    def predict_record(self, company: dict[str, Any]) -> dict[str, Any]:
        """Predict a single company dict (API path)."""
        df = pd.DataFrame([company])
        results = self.predict_dataframe(df)
        return results[0]
