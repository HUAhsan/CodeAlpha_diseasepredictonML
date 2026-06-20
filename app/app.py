"""
app.py
======
Flask web application for the Disease Prediction system.

Routes:
    GET  /                       Home page - choose a disease
    GET  /predict/<disease>      Show the patient-data input form
    POST /predict/<disease>      Run inference and show the result page
    GET  /api/health             Simple health-check endpoint

Run:
    python app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable so `from src...` works regardless of
# the working directory the app is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, render_template, request, abort, jsonify

from src.config import ALL_DISEASES, DATASETS, MODELS_DIR
from src.predict import DiseasePredictor
from src.utils import get_logger

logger = get_logger(__name__, log_filename="app.log")

app = Flask(__name__)

# Lazily-loaded predictor cache so models are read from disk only once.
_predictor_cache: dict = {}


def get_predictor(disease: str) -> DiseasePredictor:
    if disease not in _predictor_cache:
        _predictor_cache[disease] = DiseasePredictor(disease)
    return _predictor_cache[disease]


def model_is_trained(disease: str) -> bool:
    return (MODELS_DIR / disease / "best_model.pkl").exists()


@app.context_processor
def inject_globals():
    return {"all_diseases": [(d, DATASETS[d]["label"]) for d in ALL_DISEASES]}


@app.route("/")
def home():
    diseases = [
        {
            "key": d,
            "label": DATASETS[d]["label"],
            "trained": model_is_trained(d),
            "n_features": len(DATASETS[d]["form_fields"]),
        }
        for d in ALL_DISEASES
    ]
    return render_template("index.html", diseases=diseases)


@app.route("/predict/<disease>", methods=["GET", "POST"])
def predict(disease: str):
    if disease not in DATASETS:
        abort(404, description=f"Unknown disease '{disease}'")

    config = DATASETS[disease]

    if not model_is_trained(disease):
        return render_template(
            "result.html",
            error=(
                f"No trained model found for {config['label']}. "
                f"Run `python -m src.train --disease {disease}` first, then reload this page."
            ),
            disease_label=config["label"],
        )

    # Group breast-cancer fields (mean / se / worst) for a friendlier form
    grouped_fields = {}
    for field in config["form_fields"]:
        group = field.get("group", "main")
        grouped_fields.setdefault(group, []).append(field)

    if request.method == "GET":
        return render_template(
            "index.html",
            show_form=True,
            disease_key=disease,
            disease_label=config["label"],
            grouped_fields=grouped_fields,
            diseases=[
                {"key": d, "label": DATASETS[d]["label"], "trained": model_is_trained(d),
                 "n_features": len(DATASETS[d]["form_fields"])}
                for d in ALL_DISEASES
            ],
        )

    # POST -- run prediction
    try:
        patient_data = {}
        for field in config["form_fields"]:
            raw_value = request.form.get(field["name"])
            if raw_value is None or raw_value == "":
                raise ValueError(f"Missing value for required field '{field['label']}'")
            patient_data[field["name"]] = float(raw_value)

        predictor = get_predictor(disease)
        result = predictor.predict_label(patient_data)
        logger.info("[%s] Prediction served: %s (%.2f%%)", disease, result["predicted_label"], result["probability_percent"])

        return render_template("result.html", result=result, disease_label=config["label"])

    except ValueError as exc:
        logger.warning("[%s] Bad input: %s", disease, exc)
        return render_template("result.html", error=str(exc), disease_label=config["label"])
    except FileNotFoundError as exc:
        logger.error("[%s] Model artifacts missing: %s", disease, exc)
        return render_template("result.html", error=str(exc), disease_label=config["label"])
    except Exception as exc:  # pragma: no cover - defensive catch-all
        logger.exception("[%s] Unexpected error during prediction", disease)
        return render_template("result.html", error="An unexpected error occurred. Please try again.", disease_label=config["label"])


@app.route("/api/health")
def health():
    status = {d: model_is_trained(d) for d in ALL_DISEASES}
    return jsonify({"status": "ok", "models_trained": status})


@app.errorhandler(404)
def not_found(_):
    return render_template("result.html", error="Page not found.", disease_label="Disease Prediction"), 404


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
