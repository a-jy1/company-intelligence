# Company Intelligence ML Platform

Production-ready CatBoost pipeline that predicts **company revenue bands** from structured company data.

Supports multi-CSV ingest, cleaning, feature engineering, training, evaluation, batch JSON inference, and a FastAPI service. Architecture is model-agnostic so you can add ICP, Buying Power, Industry Classification, etc. later without restructuring.

> This is **not** an LLM fine-tuning project. CatBoost is used for tabular prediction. LLMs may be added later only for text feature extraction.

---

## Project Overview

| Piece | Role |
|-------|------|
| `train.py` | End-to-end training |
| `predict.py` | Batch inference → one JSON per company |
| `api/app.py` | `POST /predict` HTTP API |
| `src/` | Cleaning, features, training, evaluation, inference |
| `input/*.csv` | Auto-discovered training / inference data |
| `models/` | Versioned CatBoost artifacts (`revenue-band-v1.cbm`) |
| `output/json/` | Batch JSON array per input file |
| `output/csv/` | Flat CSV auto-generated from JSON |
| `logs/` | Colored emoji run logs + metrics plots |

### Revenue bands

```
$0 - 1M | $1 - 10M | $10 - 50M | $50 - 100M | $100 - 250M | $250 - 500M | $500M - 1B | > $1B
```

These match `revenue` / `estimated_revenue_band` in `train/companyRecord.csv`.
---

## How It Works (Graph View)

**Full walkthrough with diagrams:** [HOW_IT_WORKS.md](HOW_IT_WORKS.md)

Covers training flow, prediction flow, feature engineering, CatBoost internals, output JSON fields, and module map — all with Mermaid graphs.

```mermaid
flowchart TD
    CSV[input/*.csv] --> LOAD[Load & merge all CSVs]
    LOAD --> CLEAN[preprocess.py — clean, parse JSON, dedupe]
    CLEAN --> FEAT[feature_builder.py — 45 features]
    FEAT --> TRAIN{Mode?}
    TRAIN -->|train.py| CB[CatBoost train + evaluate]
    TRAIN -->|predict.py / API| INF[Load .cbm model]
    CB --> MODEL[(models/revenue-band-v1.cbm)]
    MODEL --> INF
    INF --> JSON[output/json/file-date.json]
    JSON --> CSV[output/csv/file-date.csv]
    CB --> LOGS[logs/metrics + plots]
```

**In one sentence:** structured company CSV rows → cleaned features → CatBoost multiclass classifier → revenue band + confidence + reasoning JSON per company.

Backend factory in `src/trainer.py` defaults to CatBoost and can later host LightGBM / XGBoost without changing callers.

---

## Folder Structure

```
company-intelligence-ml/
├── input/                 # Drop any number of CSVs here
├── output/
│   ├── json/              # [{ linkedInProfile, input, output }, ...]
│   └── csv/               # Flat CSV from JSON
├── models/                # revenue-band-v1.cbm + metadata
├── data/                  # Intermediate datasets (optional)
├── logs/                  # train.log, predict.log, metrics, plots
├── notebooks/
├── src/
│   ├── config.py
│   ├── feature_builder.py
│   ├── preprocess.py
│   ├── trainer.py
│   ├── predictor.py
│   ├── evaluate.py
│   ├── export.py          # JSON array + CSV export
│   ├── inference.py
│   └── utils.py           # Colored emoji logger + helpers
├── api/
│   └── app.py
├── train.py
├── predict.py
├── HOW_IT_WORKS.md        # Graph / diagram walkthrough of the model
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── README.md
└── .gitignore
```

---

## Installation

### Python version

**Python 3.12+** required.

### Virtual environment

```bash
cd company-intelligence-ml
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sample CSVs are already under `input/` so you can train immediately.

---

## Training

```bash
python train.py
```

Options:

```bash
python train.py --input-dir ./input
python train.py --no-cv                 # faster, skip cross-validation
python train.py --backend catboost
```

### What training does

1. Discovers every `input/*.csv` (no hardcoded filenames)
2. Merges + deduplicates
3. Cleans + parses JSON columns
4. Builds features
5. Stratified train/test split + optional CV
6. Trains CatBoost with **% progress logs**
7. Evaluates (Accuracy, Precision, Recall, F1, Confusion Matrix, Feature Importance, ROC-AUC)
8. Saves `models/revenue-band-v1.cbm` + metadata + label encoder

### Colored emoji logs (training progress)

Logs use unique emoji + colors per level:

| Level | Emoji | Color | Meaning |
|-------|-------|-------|---------|
| INFO | ℹ️ | Cyan | General info |
| SUCCESS | ✅ | Green | Step completed |
| WARNING | ⚠️ | Yellow | Non-fatal issue |
| ERROR | ❌ | Red | Failure |
| TRAIN | 🚀 | Magenta | Training lifecycle |
| DATA | 📦 | Orange | Data ops |
| PREDICT | 🔮 | Blue | Inference |
| METRIC | 📊 | Green | Scores |
| PROGRESS | ⏳ | Magenta | % complete |

Example training output:

```
07:15:01 🚀 [TRAIN] Company Intelligence — Training
07:15:01 ⏳ [PROGRESS] Pipeline [███░░░░░░░░░░░░░░░░░]  15.0%  Clean data
07:15:02 ⏳ [PROGRESS] Training [██████████░░░░░░░░░░]  50.0%  iter 150/300 | TotalF1=0.71
07:15:03 ✅ [SUCCESS] CatBoost training finished — [████████████████████] 100.0%
07:15:03 📊 [METRIC] Accuracy=0.820 | F1=0.805
```

Artifacts:

- `models/revenue-band-v1.cbm`
- `models/revenue-band-v1.meta.json`
- `models/revenue-band-v1.labels.joblib`
- `logs/train.log`
- `logs/metrics-revenue-band-v1.json`
- `logs/confusion-matrix-v1.png`
- `logs/feature-importance-v1.png`

---

## Prediction

```bash
python predict.py
```

Options:

```bash
python predict.py --input-dir ./input --output-dir ./output --model ./models/revenue-band-v1.cbm
```

Each input CSV produces one JSON array + one CSV:

```
output/json/10krecords-2026-07-22.json
output/csv/10krecords-2026-07-22.csv
```

JSON shape:

```json
[
  {
    "linkedInProfile": "https://linkedin.com/company/acme",
    "input": { "...original company fields..." },
    "output": {
      "predicted_revenue_band": "10-25M",
      "confidence": 0.84,
      "model_version": "revenue-band-v1",
      "prediction_time": "2026-07-22T09:15:00Z",
      "important_features": [],
      "reasoning": []
    }
  }
]
```

Delete a run: remove both files with the same date stem.

### Example JSON

```json
{
  "input": {
    "social_name": "Company12",
    "industry": "Software",
    "employee_count": 280,
    "followers_count": 25000,
    "revenue": 15000000
  },
  "output": {
    "predicted_revenue_band": "10-25M",
    "confidence": 0.84,
    "model_version": "revenue-band-v1",
    "prediction_time": "2026-07-20T15:30:20Z",
    "important_features": [
      {"feature": "employee_count_log", "importance": 12.4, "value": 5.63},
      {"feature": "funding_total_log", "importance": 9.1, "value": 15.89}
    ],
    "reasoning": [
      "Predicted revenue band '10-25M' with 84% confidence.",
      "Employee scale signal: 5.63.",
      "Funding signal (funding_total_log): 15.89."
    ]
  }
}
```

---

## API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### Health

```bash
curl http://localhost:8000/health
```

### Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "company": {
      "social_name": "Acme Corp",
      "industry": "Software",
      "country": "United States",
      "employee_count": 120,
      "followers_count": 8500,
      "job_openings": 4,
      "website": "https://acme.example",
      "description": "B2B SaaS platform for analytics.",
      "funding": "{\"total\": \"12M\", \"rounds\": [{\"amount\": \"5M\"}, {\"amount\": \"7M\"}]}",
      "tech_stack": "[\"Python\", \"AWS\", \"React\"]"
    }
  }'
```

Response includes `predicted_revenue_band`, `confidence`, `important_features`, and `reasoning`.

Interactive docs: http://localhost:8000/docs

---

## Docker

One command trains the model then serves the API:

```bash
docker compose up --build
```

Batch prediction only:

```bash
docker compose run --rm predict
```

Volumes mount `input/`, `output/`, `models/`, and `logs/` so artifacts persist on the host.

---

## Feature Engineering

`src/feature_builder.py` builds modular features from:

| Source | Features |
|--------|----------|
| Employee / followers / jobs | raw, log, ratios |
| Funding JSON | total, rounds, has_funding, log |
| Tech stack JSON | count, presence |
| Company insights / platform JSON | key counts |
| Text fields | length, word count, presence flags |
| Website / phone | presence, TLD |
| Categoricals | industry, country, state, city, platform, TLD |
| Profile | completeness score |

JSON columns (`funding`, `tech_stack`, `company_insights`, `platform_specific_info`) are auto-parsed in preprocessing.

---

## Configuration

All paths and hyperparameters live in `src/config.py` (override via env vars):

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL_NAME` | `revenue-band` | Model family |
| `MODEL_VERSION` | `v1` | Version suffix |
| `MODEL_BACKEND` | `catboost` | Backend switch |
| `CB_ITERATIONS` | `300` | Boosting rounds |
| `CB_LEARNING_RATE` | `0.08` | Learning rate |
| `CB_DEPTH` | `6` | Tree depth |
| `RANDOM_SEED` | `42` | Reproducibility |
| `PROGRESS_LOG_EVERY_PCT` | `10` | Train % log cadence |

Bump version for new releases:

```bash
MODEL_VERSION=v2 python train.py
# → models/revenue-band-v2.cbm
```

---

## How to add a new prediction model

1. Add target + bands/labels in `src/config.py` (or a new config section).
2. Reuse `preprocess.py` + `feature_builder.py` (extend features if needed).
3. Add a thin trainer wrapper or pass a new `MODEL_NAME` / target column.
4. Save as `models/<name>-v1.cbm`.
5. Expose via a new route in `api/app.py` (e.g. `POST /predict/icp`) or a `model` query param.

No folder restructuring required — keep one `src/` package and versioned artifacts under `models/`.

---

## How to retrain

```bash
# Drop new CSVs into input/
python train.py

# Or bump version to keep the old model
MODEL_VERSION=v2 python train.py
```

---

## How to evaluate

Evaluation runs automatically at the end of `train.py`. Inspect:

```bash
cat logs/metrics-revenue-band-v1.json
open logs/confusion-matrix-v1.png
open logs/feature-importance-v1.png
```

Metrics: Accuracy, Precision, Recall, F1 (weighted), Confusion Matrix, Feature Importance, ROC-AUC (OvR when applicable).

---

## Logging

| File | Source |
|------|--------|
| `logs/train.log` | `train.py` + training modules |
| `logs/predict.log` | `predict.py` + API + inference |

Console output is colorized; file logs keep emoji but strip ANSI codes.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `No CSV files found` | Place at least one `.csv` in `input/` |
| `No training rows with a valid revenue_band` | Provide `revenue` or `revenue_band` column |
| `Model not found` | Run `python train.py` first |
| Stratify / CV errors | Need ≥2 samples per class; sample data already satisfies this |
| API `503` | Model file missing — train first or mount `models/` |
| CatBoost install issues on Apple Silicon | `pip install catboost` with Python 3.12; ensure Xcode CLT installed |

---

## Future Improvements

- LightGBM / XGBoost backend classes (hooks already in `create_backend`)
- Additional heads: ICP Score, Buyer Persona, Growth Score, Buying Power
- LLM-based text embeddings as optional features (not as the predictor)
- MLflow experiment tracking wiring (dependency included)
- Online feature store / scheduled retrain jobs
- Calibration plots and per-class threshold tuning

---

## Example Commands (cheat sheet)

```bash
# Setup
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train + predict locally
python train.py
python predict.py

# API
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Docker (train then API)
docker compose up --build
```

---

## Expected Outputs

After `python train.py`:

- Trained model in `models/`
- Metrics + plots in `logs/`
- Colored progress logs showing training % complete

After `python predict.py`:

- One JSON + one CSV per input file in `output/json/` and `output/csv/`
- `logs/predict.log` with inference progress
