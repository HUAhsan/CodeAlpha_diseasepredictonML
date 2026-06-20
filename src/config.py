"""
config.py
=========
Central configuration for the Disease Prediction project.

This module defines every path, hyperparameter grid, and dataset-specific
setting used across the pipeline. Nothing in the rest of the codebase
should hardcode a path or a "magic number" -- everything is sourced from
here so the project can be relocated or reconfigured by editing a single
file (or by setting the `DPP_DATA_DIR` / `DPP_PROJECT_ROOT` environment
variables).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Any

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42

# --------------------------------------------------------------------------- #
# Project paths (all configurable via environment variables)
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(os.environ.get("DPP_PROJECT_ROOT", Path(__file__).resolve().parent.parent))

DATA_DIR: Path = Path(os.environ.get("DPP_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR: Path = Path(os.environ.get("DPP_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR: Path = Path(os.environ.get("DPP_REPORTS_DIR", PROJECT_ROOT / "reports"))
PLOTS_DIR: Path = REPORTS_DIR / "plots"
LOGS_DIR: Path = Path(os.environ.get("DPP_LOGS_DIR", PROJECT_ROOT / "logs"))

for _dir in (DATA_DIR, MODELS_DIR, REPORTS_DIR, PLOTS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Train / test split & cross validation
# --------------------------------------------------------------------------- #
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
SCORING: str = "f1"

# --------------------------------------------------------------------------- #
# Hyperparameter search grids
# --------------------------------------------------------------------------- #
PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "logistic_regression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__solver": ["lbfgs"],
        "model__max_iter": [2000],
    },
    "svm": {
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": ["scale", "auto", 0.01, 0.001],
        "model__kernel": ["rbf", "linear"],
    },
    "random_forest": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    },
    "xgboost": {
        "model__n_estimators": [100, 200, 400],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
    },
}

# Models that REQUIRE feature scaling (distance / gradient based)
MODELS_REQUIRING_SCALING = {"logistic_regression", "svm"}

# --------------------------------------------------------------------------- #
# Dataset-specific configuration
# --------------------------------------------------------------------------- #
# Each entry describes everything the pipeline needs to know about a
# dataset: where the CSV lives, which column is the target, which columns
# should be dropped, which numeric columns use 0 as a sentinel for a
# missing value (a known data-quality quirk of the Pima diabetes dataset),
# and metadata used to render the Flask prediction form.

DATASETS: Dict[str, Dict[str, Any]] = {
    "heart": {
        "label": "Heart Disease",
        "csv_path": DATA_DIR / "heart.csv",
        "target_column": "target",
        "positive_label": "Heart Disease Present",
        "negative_label": "No Heart Disease",
        "drop_columns": [],
        "zero_as_missing_columns": [],
        "categorical_columns": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "id_column": None,
        "target_map": None,  # already numeric 0/1
        "form_fields": [
            {"name": "age", "label": "Age (years)", "type": "number", "min": 1, "max": 120, "step": 1, "default": 50},
            {"name": "sex", "label": "Sex", "type": "select", "choices": [("1", "Male"), ("0", "Female")]},
            {"name": "cp", "label": "Chest Pain Type", "type": "select",
             "choices": [("0", "Typical Angina"), ("1", "Atypical Angina"), ("2", "Non-anginal Pain"), ("3", "Asymptomatic")]},
            {"name": "trestbps", "label": "Resting Blood Pressure (mm Hg)", "type": "number", "min": 60, "max": 250, "step": 1, "default": 120},
            {"name": "chol", "label": "Serum Cholesterol (mg/dl)", "type": "number", "min": 100, "max": 600, "step": 1, "default": 200},
            {"name": "fbs", "label": "Fasting Blood Sugar > 120 mg/dl", "type": "select", "choices": [("1", "Yes"), ("0", "No")]},
            {"name": "restecg", "label": "Resting ECG Result", "type": "select",
             "choices": [("0", "Normal"), ("1", "ST-T Abnormality"), ("2", "Left Ventricular Hypertrophy")]},
            {"name": "thalach", "label": "Max Heart Rate Achieved", "type": "number", "min": 60, "max": 250, "step": 1, "default": 150},
            {"name": "exang", "label": "Exercise Induced Angina", "type": "select", "choices": [("1", "Yes"), ("0", "No")]},
            {"name": "oldpeak", "label": "ST Depression (oldpeak)", "type": "number", "min": 0, "max": 10, "step": 0.1, "default": 1.0},
            {"name": "slope", "label": "Slope of Peak Exercise ST Segment", "type": "select",
             "choices": [("0", "Upsloping"), ("1", "Flat"), ("2", "Downsloping")]},
            {"name": "ca", "label": "Number of Major Vessels (0-4)", "type": "select",
             "choices": [("0", "0"), ("1", "1"), ("2", "2"), ("3", "3"), ("4", "4")]},
            {"name": "thal", "label": "Thalassemia", "type": "select",
             "choices": [("0", "Unknown"), ("1", "Normal"), ("2", "Fixed Defect"), ("3", "Reversible Defect")]},
        ],
    },
    "diabetes": {
        "label": "Diabetes",
        "csv_path": DATA_DIR / "diabetes.csv",
        "target_column": "Outcome",
        "positive_label": "Diabetic",
        "negative_label": "Non-Diabetic",
        "drop_columns": [],
        # In the Pima dataset a physiological 0 is biologically impossible
        # for these columns and is actually a missing-value sentinel.
        "zero_as_missing_columns": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
        "categorical_columns": [],
        "id_column": None,
        "target_map": None,
        "form_fields": [
            {"name": "Pregnancies", "label": "Number of Pregnancies", "type": "number", "min": 0, "max": 20, "step": 1, "default": 1},
            {"name": "Glucose", "label": "Plasma Glucose Concentration", "type": "number", "min": 0, "max": 300, "step": 1, "default": 120},
            {"name": "BloodPressure", "label": "Diastolic Blood Pressure (mm Hg)", "type": "number", "min": 0, "max": 200, "step": 1, "default": 70},
            {"name": "SkinThickness", "label": "Triceps Skin Fold Thickness (mm)", "type": "number", "min": 0, "max": 100, "step": 1, "default": 20},
            {"name": "Insulin", "label": "2-Hour Serum Insulin (mu U/ml)", "type": "number", "min": 0, "max": 900, "step": 1, "default": 80},
            {"name": "BMI", "label": "Body Mass Index", "type": "number", "min": 0, "max": 70, "step": 0.1, "default": 25.0},
            {"name": "DiabetesPedigreeFunction", "label": "Diabetes Pedigree Function", "type": "number", "min": 0, "max": 3, "step": 0.001, "default": 0.5},
            {"name": "Age", "label": "Age (years)", "type": "number", "min": 1, "max": 120, "step": 1, "default": 33},
        ],
    },
    "breast_cancer": {
        "label": "Breast Cancer",
        "csv_path": DATA_DIR / "breast_cancer.csv",
        "target_column": "diagnosis",
        "positive_label": "Malignant",
        "negative_label": "Benign",
        "drop_columns": ["id", "Unnamed: 32"],
        "zero_as_missing_columns": [],
        "categorical_columns": [],
        "id_column": "id",
        "target_map": {"M": 1, "B": 0},
        # 30 numeric features -- grouped on the form into mean / se / worst
        "form_fields": [
            {"name": f"{stat}_{suffix}", "label": f"{stat.replace('_', ' ').title()} ({suffix})",
             "type": "number", "step": 0.0001, "default": 0.1, "group": suffix}
            for suffix in ("mean", "se", "worst")
            for stat in (
                "radius", "texture", "perimeter", "area", "smoothness", "compactness",
                "concavity", "concave points", "symmetry", "fractal_dimension",
            )
        ],
    },
}

# Human readable model names used in reports / UI
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "svm": "Support Vector Machine",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

ALL_DISEASES: List[str] = list(DATASETS.keys())
