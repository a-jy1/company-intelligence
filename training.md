# Training Guide — Revenue Band Model

CatBoost multiclass classifier that predicts company **revenue bands** from structured company CSV data.

**Data:** `train/companyRecord.csv`  
**Entrypoint:** `python train.py --input-dir ./train`  
**Target:** `revenue_band` (derived from revenue / estimated revenue — never used as an input feature)

---

## Split: 70 / 20 / 10

| Split | Share | Role |
|-------|-------|------|
| **Train** | 70% | Fit CatBoost |
| **Test** | 20% | Early stopping / validation during fit |
| **Eval** | 10% | Final holdout — scored once after training |

All splits are **stratified** by `revenue_band` with `RANDOM_SEED=42`.

```mermaid
flowchart LR
    RAW["Labeled CSV<br/>train/companyRecord.csv"] --> CLEAN[Clean + derive revenue_band]
    CLEAN --> FEAT[Feature engineering]
    FEAT --> SPLIT{Stratified split}

    SPLIT -->|70%| TRAIN[Train set]
    SPLIT -->|20%| TEST[Test set]
    SPLIT -->|10%| EVAL[Eval holdout]

    TRAIN --> CV[Optional stratified CV]
    TRAIN --> FIT[CatBoost fit]
    TEST --> FIT
    FIT --> MODEL[(models/revenue-band-v1.cbm)]
    MODEL --> SCORE[Score on Eval]
    EVAL --> SCORE
    SCORE --> METRICS[logs/metrics + plots]
```

---

## End-to-end training flow

```mermaid
flowchart TB
    subgraph ingest["1. Ingest"]
        A1[Discover CSVs in --input-dir]
        A2[Merge rows]
        A1 --> A2
    end

    subgraph prep["2. Preprocess"]
        B1[Parse JSON columns]
        B2[Coerce numerics]
        B3[Map revenue → revenue_band]
        B4[Drop rows without valid band]
        B1 --> B2 --> B3 --> B4
    end

    subgraph features["3. Features — no followers"]
        C1[employee_count + log]
        C2[job_openings]
        C3[funding total / rounds]
        C4[tech_stack_count]
        C5[industry + location cats]
        C6[text richness / completeness]
        C7[has_website / has_phone]
    end

    subgraph train["4. Train"]
        D1[LabelEncoder on revenue_band]
        D2[70/20/10 split]
        D3[Optional CV on train only]
        D4[CatBoost MultiClass + TotalF1]
        D1 --> D2 --> D3 --> D4
    end

    subgraph eval["5. Evaluate"]
        E1[Accuracy / Precision / Recall / F1]
        E2[Confusion matrix]
        E3[ROC-AUC OvR]
        E4[Feature importance]
    end

    ingest --> prep --> features --> train --> eval
    eval --> SAVE[Save .cbm + labels + metadata]
```

---

## Features used vs excluded

```mermaid
flowchart LR
    subgraph used["Used for prediction"]
        U1[employee_count]
        U2[job_openings]
        U3[funding_*]
        U4[tech_stack_count]
        U5[city / state / country]
        U6[industry]
        U7[description / overview / about signals]
        U8[website / phone flags]
    end

    subgraph excluded["Never used as model input"]
        X1[followers_count]
        X2[raw revenue]
        X3[estimated_revenue_*]
        X4[IDs / URLs / handles]
    end

    used --> MODEL[CatBoost]
    excluded -.->|leakage / policy| BLOCK[Excluded]
```

`followers_count` may still appear in the CSV and export JSON for display, but it is **not** in `NUMERIC_COLUMNS` and is **not** engineered into the feature matrix.

---

## Revenue band target

```mermaid
flowchart LR
    REV[revenue or estimated band] --> MAP[revenue_to_band]
    MAP --> B1["$0 - 1M"]
    MAP --> B2["$1 - 10M"]
    MAP --> B3["$10 - 50M"]
    MAP --> B4["$50 - 100M"]
    MAP --> B5["$100 - 250M"]
    MAP --> B6["$250 - 500M"]
    MAP --> B7["$500M - 1B"]
    MAP --> B8["> $1B"]
```

Canonical labels (same as CSV):

`$0 - 1M` · `$1 - 10M` · `$10 - 50M` · `$50 - 100M` · `$100 - 250M` · `$250 - 500M` · `$500M - 1B` · `> $1B`
---

## How to train

```bash
# From repo root
python train.py --input-dir ./train

# Faster (skip CV)
python train.py --input-dir ./train --no-cv
```

Artifacts written to:

| Path | Contents |
|------|----------|
| `models/revenue-band-v1.cbm` | Trained CatBoost model |
| `models/revenue-band-v1.labels.joblib` | Label encoder |
| `models/revenue-band-v1.meta.json` | Features, classes, metrics |
| `logs/metrics-revenue-band-v1.json` | Eval metrics summary |
| `logs/` | Confusion matrix + importance plots |

---

## How to evaluate

Primary score is on the **10% eval holdout** (never used for fitting or early stopping).

| Metric | Why |
|--------|-----|
| **Accuracy** | Overall correct band rate |
| **Weighted F1** | Balances precision/recall across uneven bands |
| **Precision / Recall** | Per-band quality in classification report |
| **Confusion matrix** | Which bands get confused (e.g. `1-5M` ↔ `5-10M`) |
| **ROC-AUC OvR** | Ranking quality across classes |
| **Feature importance** | Confirm employees/funding dominate; followers absent |
| **CV mean ± std** (optional) | Stability on train folds only |

### Checklist

1. Run `python train.py --input-dir ./train`
2. Open `logs/metrics-revenue-band-v1.json` — check `accuracy`, `f1_weighted`, `split`
3. Inspect confusion matrix plot — rare bands (`100M+`, `<1M`) should not all collapse
4. Confirm `followers_count` is **not** in `feature_importance` / `meta.json` feature list
5. Spot-check with `validate.py` (below)

---

## Validate accuracy (CORRECT vs WRONG)

Use this when you want to see, company by company, whether the prediction matches the known revenue band.

```bash
source .venv/bin/activate

# Fast smoke test (first 50 labeled rows)
python validate.py --input-dir ./train --limit 50

# Full labeled folder
python validate.py --input-dir ./train
```

```mermaid
flowchart LR
    CSV[Labeled CSV] --> Pred[Model predicts band]
    Pred --> Cmp{predicted == true?}
    Cmp -->|yes| OK[CORRECT]
    Cmp -->|no| Bad[WRONG]
    OK --> Report[validation-results.csv]
    Bad --> Report
```

**Outputs**

| File | What to open |
|------|----------------|
| `output/csv/validation-results.csv` | Per company: `true_revenue_band`, `predicted_revenue_band`, `result` (`CORRECT` / `WRONG`), `confidence` |
| `logs/validation-report.json` | Accuracy, F1, correct/wrong counts |

**How to read the CSV**

1. Open `output/csv/validation-results.csv` in Excel / Sheets
2. Filter `result` = `WRONG` to review misses
3. Sort by `confidence` ascending — low confidence wrongs are expected; high confidence wrongs matter more

**Note:** Scoring `./train` reuses data the model may have seen, so accuracy looks optimistic. For a fair number, trust train-time eval metrics in `logs/metrics-revenue-band-v1.json`, or validate on a held-out CSV the model never trained on.

---

## Module map

```mermaid
flowchart TB
    TP[train.py] --> PP[preprocess.py]
    TP --> FB[feature_builder.py]
    TP --> TR[trainer.py]
    TR --> EV[evaluate.py]
    TR --> CFG[config.py]

    VAL[validate.py] --> PD[predictor.py]
    PR[predict.py / api] --> INF[inference.py]
    INF --> PD
    PD --> FB
    PD --> PP
```

| Module | Role |
|--------|------|
| `src/config.py` | Paths, bands, feature lists, 70/20/10 sizes |
| `src/preprocess.py` | Cleaning + target derivation |
| `src/feature_builder.py` | Feature matrix (no followers) |
| `src/trainer.py` | Split, CV, CatBoost fit, save |
| `src/evaluate.py` | Metrics + plots on eval set |
| `src/predictor.py` | Runtime inference + reasoning |
| `src/validate.py` | Score CORRECT / WRONG vs known bands |
| `validate.py` | CLI for accuracy check |