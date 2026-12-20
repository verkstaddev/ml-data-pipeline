# ML Data Pipeline — Income Prediction on UCI Adult

[![CI](https://github.com/verkstaddev/ml-data-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/verkstaddev/ml-data-pipeline/actions/workflows/ci.yml)

End-to-end tabular ML pipeline: download and verify UCI Adult, clean and featurize it, compare two models on a validation split, evaluate the winner once on the official test set, and serve predictions with FastAPI.

![Held-out test metrics and validation comparison](docs/results.svg)

## Results

Run on 2026-12-17 with Python 3.12.3, pandas 3.1.2, NumPy 2.5.5 and scikit-learn 1.10.0. All numbers come from `reports/metrics.json`, written by `python -m src.train`; the chart is generated from that file by `scripts/build_report.py`.

- **Dataset:** [UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult), Becker & Kohavi (1996). Official train/test rows: 32,561 / 16,281. Positive class (`>50K`): 24.08% train, 23.62% test.
- **Features:** 12 (5 numeric: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`; 7 categorical: `workclass`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `native_country`). Dropped `fnlwgt` and `education` (duplicate of `education_num`).
- **Split:** official train split 80/20 into inner train (26,048) and validation (6,513), stratified, seed 42. Models fit on inner train only; the winner is refit on all 32,561 training rows and evaluated once on the official test set.
- **Selection metric:** validation ROC AUC. Threshold: 0.5.

| Validation metric | Logistic regression | Histogram gradient boosting |
| --- | ---: | ---: |
| Accuracy | 0.8551 | **0.8766** |
| Precision | 0.7382 | **0.7801** |
| Recall | 0.6167 | **0.6786** |
| F1 | 0.6720 | **0.7258** |
| ROC AUC | 0.9076 | **0.9304** |
| Average precision | 0.7731 | **0.8354** |

**Final held-out test results (histogram gradient boosting):** accuracy **0.8710**, precision **0.7686**, recall **0.6495**, F1 **0.7041**, ROC AUC **0.9268**, average precision **0.8243**. Confusion matrix: 11,683 true negatives, 752 false positives, 1,348 false negatives, 2,498 true positives. Model artifact: 690,438 bytes; total measured run time: 3.007 s.

### API smoke test

```text
GET /health
{"status":"ok","model_loaded":true,"model_name":"hist_gradient_boosting","threshold":0.5}

POST /predict (age 45, education_num 13, married, exec-managerial, 50 h/week, capital_gain 15000)
{"prediction":">50K","probability_over_50k":0.9987,"threshold":0.5,"model_name":"hist_gradient_boosting"}

POST /predict (age 23, education_num 9, never-married, adm-clerical, 25 h/week, capital_gain 0)
{"prediction":"<=50K","probability_over_50k":0.0019,"threshold":0.5,"model_name":"hist_gradient_boosting"}

POST /predict (age 5) -> HTTP 422
```

These two profiles are hand-written API examples, not dataset rows.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python scripts/download_data.py   # download + SHA-256 verify into data/raw/ (not committed)
.venv/bin/python -m src.train               # writes artifacts/model.joblib + reports/metrics.json
.venv/bin/pytest
.venv/bin/uvicorn src.api:app --host 0.0.0.0 --port 8010
```

Example request:

```bash
curl -X POST http://localhost:8010/predict \
  -H "Content-Type: application/json" \
  -d '{"age":45,"workclass":"Private","education_num":13,"marital_status":"Married-civ-spouse","occupation":"Exec-managerial","relationship":"Husband","race":"White","sex":"Male","capital_gain":15000,"capital_loss":0,"hours_per_week":50,"native_country":"United-States"}'
```

Interactive docs: <http://localhost:8010/docs>. API endpoints: `GET /health`, `GET /model-info`, `POST /predict`. If the model file is missing, endpoints return 503 with a message to run training.

## Tests

Result from this build: **17 passed in 0.96 s** (one Starlette/httpx deprecation warning). Coverage: cleaning (whitespace, `?` markers, test-label periods, unknown labels, missing columns), test-file header skipping, preprocessing (finite output, missing values, unseen categories), candidate model construction, metric ranges, selection by ROC AUC, an end-to-end training run on synthetic CSVs including artifact and report writing, API health/model-info/predict/validation/503 behavior, and download checksum plus cached-file behavior using a local file URL. CI runs the suite on Python 3.12.

## How it works

- **Download (`scripts/download_data.py`).** Downloads `adult.data` and `adult.test` from UCI into `data/raw/`, verifies fixed SHA-256 checksums, and reuses verified cached files. Data is not committed.
- **Clean and featurize (`src/features.py`).** Strips whitespace, treats `?` and empty strings as missing, removes the trailing period from test labels, maps `<=50K` → 0 and `>50K` → 1, and rejects unknown labels. Preprocessing is a `ColumnTransformer` fitted inside each model pipeline (median imputation + scaling for numeric; most-frequent imputation + one-hot with unknown handling for categorical), so validation/test rows do not leak into fitting.
- **Compare and evaluate (`src/modeling.py`, `src/train.py`).** Trains logistic regression and histogram gradient boosting (`max_iter=300`, `learning_rate=0.06`, early stopping) on the inner split, selects by validation ROC AUC, refits the winner on all official train rows, and evaluates once on the official test set. No hyperparameter search was run.
- **Serve (`src/api.py`).** Loads the joblib bundle at startup and validates requests with Pydantic (`age` 17–100, `education_num` 1–16, `hours_per_week` 1–99, non-negative capital values).

## Limits and responsible-use notes

- **Historical data.** Adult is a 1994 US Census extract. Do not use this model to make decisions about people today.
- **Sensitive attributes included.** `sex`, `race` and `native_country` are features. No fairness audit or mitigation was run; a real system would need group-level error measurement and careful handling of these fields.
- **Not for real decisions.** This is a demonstration of an end-to-end ML workflow, not a hiring, lending or benefits tool.
- **Limited tuning and calibration.** Two fixed configurations were compared; threshold 0.5 was not tuned and probabilities are not calibrated.
- **No monitoring or deployment.** No drift detection, retraining schedule or registry; the API runs locally. No Docker image is included because Docker was not available to test one here.

## Project structure

```text
ml-data-pipeline/
├── scripts/
│   ├── download_data.py     # Download + SHA-256 verification
│   └── build_report.py      # Render docs/results.svg from reports/metrics.json
├── src/
│   ├── api.py               # FastAPI prediction service
│   ├── features.py          # Cleaning, schema, preprocessing
│   ├── modeling.py          # Candidate models, metrics, selection
│   └── train.py             # End-to-end training and evaluation
├── tests/                   # pytest suite (17 tests)
├── docs/results.svg         # Chart from the real metrics run
├── reports/metrics.json     # Real metrics from the training run
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .github/workflows/ci.yml
```

## License

MIT © 2026 Auzzy. See [LICENSE](LICENSE).
