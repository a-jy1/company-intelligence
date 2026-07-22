# How This Model Works

This document explains what happens inside the **Company Intelligence ML** platform — from raw CSV rows to revenue-band predictions and JSON output.

The model is **not** an LLM. It is a **CatBoost gradient-boosted tree classifier** trained on structured company fields (employee count, funding, industry, text length, etc.).

---

## 1. Big Picture

You drop company CSV files into `input/`. The system:

1. Merges and cleans them
2. Builds numeric + categorical features
3. Trains (or loads) a CatBoost model
4. Predicts one of **7 revenue bands** per company
5. Writes one JSON file per company under `output/`

```mermaid
flowchart LR
    subgraph Input
        CSV1[10krecords.csv]
        CSV2[10records.csv]
        CSVN[any *.csv]
    end

    subgraph Pipeline
        LOAD[Load & Merge]
        CLEAN[Clean & Parse JSON]
        FEAT[Feature Engineering]
        MODEL[CatBoost Model]
    end

    subgraph Output
        JSON[output/*.json]
        LOGS[logs/*.log + metrics]
        CBMODEL[models/revenue-band-v1.cbm]
    end

    CSV1 --> LOAD
    CSV2 --> LOAD
    CSVN --> LOAD
    LOAD --> CLEAN --> FEAT --> MODEL
    MODEL --> JSON
    MODEL --> LOGS
    MODEL --> CBMODEL
```

---

## 2. Training Flow (`python train.py`)

When you run training, every module runs in order. Progress logs show **% complete** at each stage.

```mermaid
flowchart TD
    START([python train.py]) --> DISCOVER

    DISCOVER[input/*.csv auto-discovered<br/>No hardcoded filenames]
    DISCOVER --> MERGE[Merge all CSVs into one DataFrame]
    MERGE --> DEDUPE[Remove duplicates<br/>by social_id / website / name]

    DEDUPE --> CLEAN

    subgraph CLEAN["preprocess.py"]
        C1[Trim strings]
        C2[Parse JSON columns<br/>funding, tech_stack, company_insights]
        C3[Convert numerics<br/>employee_count, revenue, followers]
        C4[Normalize categories<br/>industry, country, state]
        C5[Derive revenue_band from revenue<br/>or use existing revenue_band column]
    end

    CLEAN --> FEAT

    subgraph FEAT["feature_builder.py"]
        F1[39 numeric features<br/>logs, ratios, funding totals]
        F2[6 categorical features<br/>industry, country, city, TLD]
        F3[Profile completeness score]
    end

    FEAT --> SPLIT[80/20 stratified train/test split]
    SPLIT --> CV{Cross-validation?}
    CV -->|yes| CVFOLD[3-fold CV<br/>reports mean Accuracy & F1]
    CV -->|no| TRAIN
    CVFOLD --> TRAIN

    subgraph TRAIN["trainer.py — CatBoost"]
        T1[Train gradient-boosted trees]
        T2[Log progress every 10%<br/>iter 30/300 → 30%]
        T3[Early stopping on validation F1]
    end

    TRAIN --> EVAL

    subgraph EVAL["evaluate.py"]
        E1[Accuracy, Precision, Recall, F1]
        E2[Confusion matrix PNG]
        E3[Feature importance PNG]
        E4[ROC-AUC OvR]
    end

    EVAL --> SAVE

    subgraph SAVE["models/ + logs/"]
        S1[revenue-band-v1.cbm]
        S2[revenue-band-v1.labels.joblib]
        S3[revenue-band-v1.meta.json]
        S4[train.log + metrics JSON]
    end

    SAVE --> DONE([Training complete ✅])
```

### What the model learns

During training, CatBoost sees thousands of company rows where the **target** is `revenue_band` (e.g. `<1M`, `10-25M`, `100M+`). It learns rules like:

- Small `employee_count` + low `followers_count` → likely `<1M`
- High `funding_total` + large `employee_count_log` → likely `25-50M` or higher

These are **decision trees** — not text generation. Text fields (`description`, `overview`) are converted to **length / word-count features**, not embeddings (LLM features can be added later).

---

## 3. Prediction Flow (`python predict.py` or API)

```mermaid
flowchart TD
    START([predict.py or POST /predict]) --> LOADMODEL

    LOADMODEL[Load revenue-band-v1.cbm<br/>+ label encoder + metadata]
    LOADMODEL --> READCSV[Read input/*.csv<br/>merge all files]

    READCSV --> CLEAN2[Same cleaning pipeline<br/>for_training=False]
    CLEAN2 --> FEAT2[Same feature engineering]
    FEAT2 --> ALIGN[Align features to training schema<br/>fill missing cols with defaults]

    ALIGN --> INFER[CatBoost predict_proba]

    INFER --> PICK[Pick highest-probability class<br/>= predicted_revenue_band]
    PICK --> CONF[confidence = max probability]

    CONF --> REASON[Build reasoning from<br/>top 8 important features]
    REASON --> WRITE[Write output/json/input-stem-date.json]
    WRITE --> CSV[Convert to output/csv/input-stem-date.csv]
    CSV --> DONE([One batch per input CSV ✅])
```

### Single-company sequence (API)

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI /predict
    participant Pred as RevenueBandPredictor
    participant CB as CatBoost .cbm

    User->>API: POST { "company": { ...fields... } }
    API->>Pred: predict_record(company)
    Pred->>Pred: clean_dataframe (1 row)
    Pred->>Pred: build_features (45 features)
    Pred->>CB: predict_proba(feature_vector)
    CB-->>Pred: [0.02, 0.05, 0.81, 0.04, ...]
    Pred->>Pred: argmax → "<1M", confidence=0.81
    Pred->>Pred: important_features + reasoning
    Pred-->>API: { input, output }
    API-->>User: JSON response
```

---

## 4. Feature Engineering — What Gets Built

Raw CSV columns are transformed into **45 model features** (39 numeric + 6 categorical).

```mermaid
flowchart LR
    subgraph Raw["Raw CSV columns"]
        R1[employee_count]
        R2[followers_count]
        R3[funding JSON]
        R4[tech_stack JSON]
        R5[description / overview]
        R6[industry / country / city]
        R7[website / phone]
    end

    subgraph Numeric["Numeric features"]
        N1[employee_count_log]
        N2[followers_per_employee]
        N3[funding_total / funding_rounds]
        N4[tech_stack_count]
        N5[description_len / description_words]
        N6[profile_completeness]
    end

    subgraph Categorical["Categorical features"]
        C1[industry]
        C2[country / state / city]
        C3[website_tld]
    end

    R1 --> N1
    R1 --> N2
    R2 --> N2
    R3 --> N3
    R4 --> N4
    R5 --> N5
    R6 --> C1
    R6 --> C2
    R7 --> C3
    R5 --> N6
    R3 --> N6

    Numeric --> MATRIX[Feature matrix<br/>1 row × 45 cols]
    Categorical --> MATRIX
    MATRIX --> CATBOOST[CatBoost trees]
```

| Source field | Example engineered features |
|--------------|----------------------------|
| `employee_count` | raw value, `log1p`, ratio with followers |
| `funding` (JSON) | `funding_total`, `funding_rounds`, `has_funding` |
| `tech_stack` (JSON) | `tech_stack_count`, `has_tech_stack` |
| `description` | char length, word count, `has_description` |
| `industry`, `country` | passed as categorical to CatBoost |
| All text + funding + tech | summed into `profile_completeness` |

---

## 5. Inside CatBoost — How a Prediction Is Made

CatBoost is a **multiclass classifier**. For each company it outputs a probability for every revenue band:

```mermaid
flowchart TD
    ROW[Company feature row<br/>45 values] --> TREES[Ensemble of decision trees<br/>300 iterations]

    TREES --> PROBA["Probability vector (7 classes)"]

    PROBA --> B1["&lt;1M → 0.81"]
    PROBA --> B2["1-5M → 0.09"]
    PROBA --> B3["5-10M → 0.04"]
    PROBA --> B4["... other bands ..."]

    B1 --> WIN[Highest probability wins]
    WIN --> OUT["predicted_revenue_band = '&lt;1M'<br/>confidence = 0.81"]
```

**Revenue band classes:**

| Class | Meaning |
|-------|---------|
| `<1M` | Under $1M annual revenue |
| `1-5M` | $1M – $5M |
| `5-10M` | $5M – $10M |
| `10-25M` | $10M – $25M |
| `25-50M` | $25M – $50M |
| `50-100M` | $50M – $100M |
| `100M+` | Over $100M |

During **training**, if your CSV has a numeric `revenue` column (not just `revenue_band`), the pipeline auto-maps it:

```
revenue = 15,000,000  →  revenue_band = "10-25M"
```

---

## 6. Output JSON — Field by Field

Each input CSV produces one JSON array and one flat CSV:

```
output/json/10krecords-2026-07-22.json
output/csv/10krecords-2026-07-22.csv
```

```json
[
  {
    "linkedInProfile": "https://linkedin.com/company/atssocal",
    "input": { "...all company fields..." },
    "output": {
      "predicted_revenue_band": "<1M",
      "confidence": 0.8134,
      "important_features": [],
      "reasoning": []
    }
  }
]
```

Delete a run: remove both files with the same name stem.

```mermaid
flowchart TB
    JSON[Prediction JSON file]

    JSON --> INPUT[input block]
    JSON --> OUTPUT[output block]

    INPUT --> I1[Original company record<br/>all CSV columns preserved]
    INPUT --> I2[JSON columns already parsed<br/>e.g. platform_specific_info as object]

    OUTPUT --> O1[predicted_revenue_band<br/>e.g. '&lt;1M']
    OUTPUT --> O2[confidence<br/>0.0 – 1.0 from model softmax]
    OUTPUT --> O3[model_version<br/>revenue-band-v1]
    OUTPUT --> O4[prediction_time<br/>UTC ISO timestamp]
    OUTPUT --> O5[important_features<br/>top 8 by global importance × value]
    OUTPUT --> O6[reasoning<br/>human-readable bullets]
```

### Real example (abbreviated)

**Input signals:** 11 employees, 42 followers, no funding data, IT consulting industry.

**Output:**

```json
{
  "output": {
    "predicted_revenue_band": "<1M",
    "confidence": 0.8134,
    "important_features": [
      { "feature": "followers_count", "importance": 12.86, "value": 42.0 },
      { "feature": "employee_count", "importance": 11.06, "value": 11.0 }
    ],
    "reasoning": [
      "Predicted revenue band '<1M' with 81% confidence.",
      "Social reach (followers) signal: 42.0.",
      "Employee scale signal: 11.0."
    ]
  }
}
```

The model ranked **followers** and **employee count** as the strongest signals for this company — both are small, pointing to the `<1M` band.

---

## 7. Module Map — Which File Does What

```mermaid
flowchart TB
    subgraph Entrypoints
        TRAIN[train.py]
        PRED[predict.py]
        API[api/app.py]
    end

    subgraph Core["src/"]
        CFG[config.py<br/>paths, bands, hyperparams]
        UTIL[utils.py<br/>logging, CSV load, JSON parse]
        PRE[preprocess.py<br/>clean, dedupe, revenue_band]
        FB[feature_builder.py<br/>45 features]
        TRN[trainer.py<br/>CatBoost + CV + progress %]
        EV[evaluate.py<br/>metrics + plots]
        PRD[predictor.py<br/>load model, reason]
        INF[inference.py<br/>batch orchestration]
    end

    TRAIN --> PRE --> FB --> TRN --> EV
    PRED --> INF --> PRD
    API --> PRD
    TRAIN & PRED & API --> CFG & UTIL
    PRD --> PRE & FB
```

---

## 8. Logs — What You See While It Runs

Colored emoji logs show pipeline and training progress:

```mermaid
flowchart LR
    subgraph Stages
        S0["0% Load CSV"]
        S1["15% Clean"]
        S2["30% Features"]
        S3["45% Train"]
        S4["90% Save"]
        S5["100% Done"]
    end

    S0 --> S1 --> S2 --> S3 --> S4 --> S5

    subgraph DuringTraining
        T10["10% iter 30/300"]
        T50["50% iter 150/300"]
        T100["100% iter 300/300"]
    end

    S3 --> T10 --> T50 --> T100
```

| Emoji | Level | When |
|-------|-------|------|
| 🚀 | TRAIN | Training started / CV |
| ⏳ | PROGRESS | % bar updates |
| 📦 | DATA | Load, clean, merge |
| 🔮 | PREDICT | Inference running |
| 📊 | METRIC | Accuracy, F1 scores |
| ✅ | SUCCESS | Step finished |
| ❌ | ERROR | Failure |

Full logs: `logs/train.log`, `logs/predict.log`

---

## 9. Adding Future Models (Same Architecture)

The layout supports new prediction targets without restructuring:

```mermaid
flowchart TD
    SHARED[Shared pipeline<br/>preprocess + feature_builder]
    SHARED --> RB[revenue-band-v1.cbm]
    SHARED --> ICP[icp-score-v1.cbm<br/>future]
    SHARED --> BP[buying-power-v1.cbm<br/>future]
    SHARED --> IND[industry-v1.cbm<br/>future]

    RB --> API1[POST /predict]
    ICP --> API2[POST /predict/icp<br/>future]
```

Change `MODEL_NAME`, `TARGET_COLUMN`, and labels in `config.py` — reuse everything else.

---

## Quick Reference

| Command | What happens |
|---------|--------------|
| `python train.py` | Full training pipeline → saves model |
| `python predict.py` | Loads model → writes `output/*.json` |
| `uvicorn api.app:app` | Serves `POST /predict` for single companies |
| `docker compose up --build` | Train in container → start API |

See [README.md](README.md) for install, Docker, and troubleshooting.
