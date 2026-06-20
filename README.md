# Disease Prediction from Medical Data

A production-quality machine learning system that predicts **Heart Disease**, **Diabetes**,
and **Breast Cancer** risk from structured patient data. It trains and compares four
algorithms (Logistic Regression, SVM, Random Forest, XGBoost) per disease via
cross-validated grid search, automatically selects the best model by F1 score, and serves
predictions through a Flask web application.

---

## 1. Project Structure

```
DiseasePredictionProject/
│
├── data/                       # Place raw CSVs here
│   ├── heart.csv
│   ├── diabetes.csv
│   └── breast_cancer.csv
│
├── notebooks/                  # Optional space for exploratory notebooks
│
├── src/
│   ├── config.py                # Central config: paths, hyperparameter grids, dataset metadata
│   ├── utils.py                  # Logging, joblib/json persistence helpers
│   ├── preprocessing.py          # Cleaning, imputation, outlier clipping, encoding, EDA, scaling
│   ├── train.py                  # GridSearchCV training + model selection + persistence
│   ├── evaluate.py               # Metrics, confusion matrix, ROC curve, comparison plots
│   └── predict.py                # Loads saved artifacts and runs inference
│
├── models/
│   ├── heart/                    # best_model.pkl, scaler.pkl, feature_names.pkl, metadata.json
│   ├── diabetes/
│   └── breast_cancer/
│
├── reports/
│   ├── plots/<disease>/          # correlation matrix, histograms, boxplots, ROC, confusion matrices
│   ├── <disease>_model_comparison.json
│   └── <disease>_classification_reports.txt
│
├── app/
│   ├── app.py                    # Flask application
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html            # Home page + dynamic patient-data form
│   │   └── result.html           # Prediction result / risk readout
│   └── static/
│       └── style.css
│
├── requirements.txt
├── README.md
├── .gitignore
└── main.py                       # Single entry point: trains all (or one) disease end-to-end
```

No path is hardcoded. Every directory is resolved from `src/config.py` and can be
overridden with the environment variables `DPP_PROJECT_ROOT`, `DPP_DATA_DIR`,
`DPP_MODELS_DIR`, `DPP_REPORTS_DIR`, `DPP_LOGS_DIR`.

---

## 2. Installation

Requires **Python 3.10+** (developed and tested on 3.12).

```bash
# 1. Clone / unzip the project, then enter it
cd DiseasePredictionProject

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 3. Dataset Setup

Datasets are already included in `data/`. If you need to re-source them, they correspond
to these well-known UCI / Kaggle datasets — each must keep the exact column names below:

| File | Source | Target column |
|---|---|---|
| `data/heart.csv` | UCI Heart Disease (Cleveland) | `target` (0/1) |
| `data/diabetes.csv` | Pima Indians Diabetes | `Outcome` (0/1) |
| `data/breast_cancer.csv` | Breast Cancer Wisconsin (Diagnostic) | `diagnosis` (`M`/`B`) |

**Data quality notes handled automatically by the pipeline:**
- The bundled `heart.csv` mirror contains many exact duplicate rows (1025 rows → 302
  unique patients). Duplicates are dropped before splitting to prevent the same patient
  leaking into both the train and test sets, which otherwise inflates accuracy to ~100%.
- In `diabetes.csv`, a physiological value of `0` in `Glucose`, `BloodPressure`,
  `SkinThickness`, `Insulin`, or `BMI` is not biologically valid — it is treated as a
  missing-value sentinel, converted to `NaN`, and median-imputed.
- `breast_cancer.csv` carries a stray empty `Unnamed: 32` column (from a trailing comma)
  and a non-predictive `id` column — both are dropped automatically.

---

## 4. Training

Train all three diseases end-to-end (EDA → cleaning → GridSearchCV × 4 models →
evaluation → best-model persistence):

```bash
python main.py
```

Train a single disease:

```bash
python main.py --disease heart
python main.py --disease diabetes
python main.py --disease breast_cancer
```

Equivalent module-level entry point:

```bash
python -m src.train --disease all
```

**What gets produced per disease:**
- `models/<disease>/best_model.pkl` — highest-F1 model (Joblib)
- `models/<disease>/scaler.pkl` — fitted `StandardScaler`
- `models/<disease>/feature_names.pkl` — ordered feature list used at inference time
- `models/<disease>/metadata.json` — best model name, hyperparameters, test metrics
- `reports/plots/<disease>/` — correlation matrix, histograms, boxplots, class
  distribution, per-model confusion matrices, per-model ROC curves, F1 comparison chart
- `reports/<disease>_model_comparison.json` — metrics for all 4 candidate models
- `reports/<disease>_classification_reports.txt` — full sklearn classification reports

Training takes roughly 1–4 minutes per disease on a laptop CPU (Random Forest's grid
search is the slowest step).

---

## 5. Running the Flask App

```bash
python app/app.py
```

Then open **http://127.0.0.1:5000** in a browser.

- **Home** — choose one of the three diagnostic panels (each shows whether a model has
  been trained yet).
- **Patient Data Entry** — a form scoped to that disease's required fields (the Breast
  Cancer panel groups its 30 fields into Mean / SE / Worst measurement sets).
- **Result** — predicted class, probability readout with a risk gauge, risk band
  (Low / Moderate / High), and which model produced the prediction.

A lightweight health check is available at `GET /api/health`, returning which models are
currently trained.

> The Flask dev server (`debug=True`) is for local use only. For production, run behind
> a WSGI server, e.g. `gunicorn -w 2 -b 0.0.0.0:8000 app.app:app` (install `gunicorn`
> separately).

---

## 6. Command-Line Prediction

You can also run inference directly without the web UI:

```bash
python -m src.predict --disease heart --input '{"age": 52, "sex": 1, "cp": 0, "trestbps": 125, "chol": 212, "fbs": 0, "restecg": 1, "thalach": 168, "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 2, "thal": 3}'
```

Returns:

```json
{
  "disease": "heart",
  "disease_label": "Heart Disease",
  "predicted_class": 0,
  "predicted_label": "No Heart Disease",
  "probability": 0.4742,
  "probability_percent": 47.42,
  "model_used": "Logistic Regression"
}
```

---

## 7. Results

Best model selected automatically by **F1 score** on a stratified 80/20 held-out test
set (5-fold `GridSearchCV`, `scoring='f1'`, `random_state=42` everywhere):

| Disease | Best Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Heart Disease | Logistic Regression | 0.820 | 0.806 | 0.879 | 0.841 | 0.885 |
| Diabetes | XGBoost | 0.766 | 0.680 | 0.630 | 0.654 | 0.823 |
| Breast Cancer | SVM (RBF) | 0.974 | 0.976 | 0.952 | 0.964 | 0.988 |

These are realistic, leakage-free numbers after deduplicating the heart dataset — full
per-model comparisons (all 4 algorithms, every metric) are in
`reports/<disease>_model_comparison.json`, and full classification reports are in
`reports/<disease>_classification_reports.txt`.

### Screenshots

After running the app, capture and drop screenshots here for your own documentation:

```
docs/screenshots/home.png
docs/screenshots/form.png
docs/screenshots/result.png
```

---

## 8. GitHub Deployment Guide

```bash
# 1. Initialize git (skip if already a repo)
git init
git add .
git commit -m "Initial commit: Disease Prediction from Medical Data"

# 2. Create a new repo on GitHub (via web UI or gh CLI)
gh repo create disease-prediction-medical-data --public --source=. --remote=origin

# 3. Push
git branch -M main
git push -u origin main
```

**Before pushing, decide what to commit:**
- The `.gitignore` excludes `logs/` by default. Trained model binaries
  (`models/**/*.pkl`) and report plots are committed by default since this is a
  portfolio/demo project — uncomment the relevant lines in `.gitignore` if you'd rather
  regenerate them via `python main.py` after cloning (recommended for large XGBoost/RF
  artifacts on free GitHub plans, where repo size matters).
- Never commit a virtual environment (`venv/` is already ignored).

**Deploying the Flask app (e.g. Render, Railway, Heroku-style platforms):**
1. Add a `Procfile`: `web: gunicorn -w 2 -b 0.0.0.0:$PORT app.app:app`
2. Add `gunicorn` to `requirements.txt`.
3. Ensure `models/` contains trained `.pkl` files (either commit them, or run
   `python main.py` as a build/release step).
4. Set the platform's start command to the `Procfile` web process.

---

## 9. Code Quality Notes

- **Modular**: each pipeline stage (`preprocessing`, `train`, `evaluate`, `predict`) is
  an independently importable module / class.
- **Type hints** on all function signatures; **docstrings** on every public
  class/function.
- **Logging** via `src/utils.get_logger` writes to both console and `logs/*.log`.
- **Exception handling**: missing datasets, missing trained artifacts, and malformed
  form input all raise/are caught with actionable error messages (surfaced in the Flask
  UI via `result.html`'s error state).
- **Reproducibility**: `RANDOM_STATE = 42` is threaded through every `train_test_split`,
  estimator, and `GridSearchCV` call via `src/config.py`.
- **No hardcoded paths**: everything resolves through `src/config.py`, overridable via
  environment variables.

---

## 10. Disclaimer

This project is built for educational and portfolio purposes. Predictions are based on
statistical pattern-matching against historical, de-identified datasets and are **not**
a medical diagnosis. Always consult a licensed healthcare professional for medical
decisions.
