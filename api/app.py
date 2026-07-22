"""FastAPI service for company revenue-band prediction."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.predictor import RevenueBandPredictor
from src.utils import AppLogger, setup_logger


logger: AppLogger = setup_logger("api", config.LOGS_DIR / "predict.log")

_predictor: RevenueBandPredictor | None = None


def get_predictor() -> RevenueBandPredictor:
    global _predictor
    if _predictor is None:
        _predictor = RevenueBandPredictor()
        _predictor.load()
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the model once at startup."""
    try:
        get_predictor()
        logger.success("API ready — model loaded")
    except FileNotFoundError as exc:
        logger.warning(f"API started without model: {exc}")
    yield


app = FastAPI(
    title="Company Intelligence ML API",
    description="Predict company revenue bands from structured company data.",
    version=config.MODEL_VERSION,
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Request body wrapping a single company record."""

    company: dict[str, Any] = Field(
        ...,
        description="Company attributes (same fields as training CSV columns).",
        examples=[
            {
                "social_name": "Acme Corp",
                "industry": "Software",
                "country": "United States",
                "employee_count": 120,
                "followers_count": 8500,
                "job_openings": 4,
                "website": "https://acme.example",
                "description": "B2B SaaS platform for analytics.",
                "funding": '{"total": "12M", "rounds": [{"amount": "5M"}, {"amount": "7M"}]}',
                "tech_stack": '["Python", "AWS", "React"]',
            }
        ],
    )


class PredictResponse(BaseModel):
    linkedInProfile: str | None = None
    predicted_revenue_band: str
    confidence: float
    model_version: str
    prediction_time: str
    important_features: list[dict[str, Any]]
    reasoning: list[str]
    input: dict[str, Any] | None = None


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    status = "ok" if config.MODEL_PATH.exists() else "model_missing"
    return {"status": status, "model": config.MODEL_FILENAME}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predict revenue band for a single company."""
    if not payload.company:
        raise HTTPException(status_code=400, detail="company payload is required")
    try:
        predictor = get_predictor()
        result = predictor.predict_record(payload.company)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Prediction failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    output = result["output"]
    logger.predict(
        f"{payload.company.get('social_name', 'company')} → "
        f"{output['predicted_revenue_band']} ({output['confidence']:.0%})"
    )
    return PredictResponse(
        linkedInProfile=result.get("linkedInProfile"),
        predicted_revenue_band=output["predicted_revenue_band"],
        confidence=output["confidence"],
        model_version=output["model_version"],
        prediction_time=output["prediction_time"],
        important_features=output["important_features"],
        reasoning=output["reasoning"],
        input=result.get("input"),
    )


def run() -> None:
    """Entrypoint for `python -m api.app` / uvicorn."""
    import uvicorn

    uvicorn.run(
        "api.app:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
    )


if __name__ == "__main__":
    run()
