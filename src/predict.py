"""
predict.py
==========
Loads the persisted best model (+ scaler + metadata) for a given disease
and runs inference on new patient data. Used by both the Flask app and
for standalone command-line predictions.

Run directly (example):
    python -m src.predict --disease heart --input '{"age": 52, "sex": 1, ...}'
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import DATASETS, MODELS_DIR
from src.utils import get_logger, load_joblib, load_json

logger = get_logger(__name__)


class DiseasePredictor:
    """Loads all artifacts for one disease once, then predicts repeatedly."""

    def __init__(self, disease: str):
        if disease not in DATASETS:
            raise ValueError(f"Unknown disease '{disease}'. Valid options: {list(DATASETS.keys())}")
        self.disease = disease
        self.config = DATASETS[disease]
        self.model_dir = MODELS_DIR / disease

        required = ["best_model.pkl", "scaler.pkl", "feature_names.pkl", "metadata.json"]
        missing = [f for f in required if not (self.model_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing trained artifacts for '{disease}': {missing}. "
                f"Run `python -m src.train --disease {disease}` first."
            )

        self.model = load_joblib(self.model_dir / "best_model.pkl")
        self.scaler = load_joblib(self.model_dir / "scaler.pkl")
        self.feature_names = load_joblib(self.model_dir / "feature_names.pkl")
        self.uses_scaled_input = load_joblib(self.model_dir / "uses_scaled_input.pkl")
        self.metadata = load_json(self.model_dir / "metadata.json")

        encoder_path = self.model_dir / "encoder.pkl"
        self.label_encoder = load_joblib(encoder_path) if encoder_path.exists() else None

        logger.info(
            "[%s] Loaded predictor (model=%s)", disease, self.metadata.get("best_model_name")
        )

    def _to_dataframe(self, patient_data: Dict) -> pd.DataFrame:
        """Validate and order incoming feature dict into a single-row DataFrame."""
        missing = [f for f in self.feature_names if f not in patient_data]
        if missing:
            raise ValueError(f"Missing required features for '{self.disease}': {missing}")
        row = {f: float(patient_data[f]) for f in self.feature_names}
        return pd.DataFrame([row], columns=self.feature_names)

    def predict(self, patient_data: Dict) -> Tuple[int, float, str]:
        """
        Predict disease risk for a single patient.

        Args:
            patient_data: dict mapping each required feature name to a value.

        Returns:
            Tuple of (predicted_class, probability_of_positive_class, model_name)
        """
        df = self._to_dataframe(patient_data)
        X = self.scaler.transform(df.values) if self.uses_scaled_input else df.values

        pred_class = int(self.model.predict(X)[0])
        proba = float(self.model.predict_proba(X)[0][1])

        return pred_class, proba, self.metadata.get("best_model_name", "Unknown")

    def predict_label(self, patient_data: Dict) -> Dict:
        """Predict and return a human-friendly result dictionary."""
        pred_class, proba, model_name = self.predict(patient_data)
        label = self.config["positive_label"] if pred_class == 1 else self.config["negative_label"]
        return {
            "disease": self.disease,
            "disease_label": self.config["label"],
            "predicted_class": pred_class,
            "predicted_label": label,
            "probability": round(proba, 4),
            "probability_percent": round(proba * 100, 2),
            "model_used": model_name,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single disease prediction from the CLI.")
    parser.add_argument("--disease", type=str, required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--input", type=str, required=True, help="JSON dict of feature values.")
    args = parser.parse_args()

    patient_data = json.loads(args.input)
    predictor = DiseasePredictor(args.disease)
    result = predictor.predict_label(patient_data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
