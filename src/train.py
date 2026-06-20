"""
train.py
========
Trains and compares Logistic Regression, SVM, Random Forest, and XGBoost
for a given disease dataset using GridSearchCV, evaluates each on a held
-out test set, and persists the best-performing model (by F1 score)
together with its scaler and feature metadata.

Run directly:
    python -m src.train --disease heart
    python -m src.train --disease all
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    ALL_DISEASES,
    CV_FOLDS,
    DATASETS,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    MODELS_REQUIRING_SCALING,
    PARAM_GRIDS,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SCORING,
)
from src.evaluate import (
    compute_metrics,
    get_classification_report,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curve,
)
from src.preprocessing import DataPreprocessor, PreparedData
from src.utils import get_logger, save_joblib, save_json

logger = get_logger(__name__)


def _build_estimator(model_key: str):
    """Instantiate a fresh, un-tuned estimator for the given model key."""
    if model_key == "logistic_regression":
        return LogisticRegression(random_state=RANDOM_STATE)
    if model_key == "svm":
        return SVC(probability=True, random_state=RANDOM_STATE)
    if model_key == "random_forest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    if model_key == "xgboost":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model key: {model_key}")


class DiseaseTrainer:
    """Orchestrates preprocessing, training, evaluation, and persistence for one disease."""

    def __init__(self, disease: str):
        if disease not in DATASETS:
            raise ValueError(f"Unknown disease '{disease}'. Valid options: {ALL_DISEASES}")
        self.disease = disease
        self.config = DATASETS[disease]
        self.model_dir = MODELS_DIR / disease
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir = PLOTS_DIR / disease
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def train_all_models(self, prepared: PreparedData) -> Dict[str, Dict]:
        """Run GridSearchCV for every model in PARAM_GRIDS, return results dict."""
        results: Dict[str, Dict] = {}

        for model_key, param_grid in PARAM_GRIDS.items():
            t0 = time.time()
            use_scaled = model_key in MODELS_REQUIRING_SCALING
            X_train = prepared.X_train_scaled if use_scaled else prepared.X_train.values
            X_test = prepared.X_test_scaled if use_scaled else prepared.X_test.values

            # Wrap in a 1-step "pipeline-like" dict so param names (model__*)
            # map cleanly onto the underlying estimator via a thin wrapper.
            from sklearn.pipeline import Pipeline
            pipeline = Pipeline([("model", _build_estimator(model_key))])

            logger.info("[%s] Starting GridSearchCV for %s ...", self.disease, model_key)
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=CV_FOLDS,
                scoring=SCORING,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, prepared.y_train)
            best_estimator = search.best_estimator_

            y_pred = best_estimator.predict(X_test)
            y_proba = best_estimator.predict_proba(X_test)[:, 1]

            metrics = compute_metrics(prepared.y_test.values, y_pred, y_proba)
            report_text = get_classification_report(prepared.y_test.values, y_pred)

            display_name = MODEL_DISPLAY_NAMES[model_key]
            plot_confusion_matrix(
                prepared.y_test.values, y_pred, f"{self.config['label']} - {display_name}",
                self.plots_dir / f"confusion_matrix_{model_key}.png",
            )
            plot_roc_curve(
                prepared.y_test.values, y_proba, f"{self.config['label']} - {display_name}",
                self.plots_dir / f"roc_curve_{model_key}.png",
            )

            elapsed = time.time() - t0
            logger.info(
                "[%s] %s done in %.1fs | best_params=%s | F1=%.4f | ROC-AUC=%.4f",
                self.disease, model_key, elapsed, search.best_params_, metrics["f1_score"], metrics["roc_auc"],
            )

            results[model_key] = {
                "estimator": best_estimator,
                "best_params": search.best_params_,
                "metrics": metrics,
                "classification_report": report_text,
                "uses_scaled_input": use_scaled,
                "train_seconds": round(elapsed, 2),
            }

        return results

    def select_and_save_best(self, results: Dict[str, Dict], prepared: PreparedData) -> str:
        """Pick the model with the highest F1 score and persist all artifacts."""
        best_key = max(results, key=lambda k: results[k]["metrics"]["f1_score"])
        best = results[best_key]

        save_joblib(best["estimator"], self.model_dir / "best_model.pkl")
        save_joblib(prepared.scaler, self.model_dir / "scaler.pkl")
        if prepared.label_encoder is not None:
            save_joblib(prepared.label_encoder, self.model_dir / "encoder.pkl")
        save_joblib(prepared.feature_names, self.model_dir / "feature_names.pkl")
        save_joblib(best["uses_scaled_input"], self.model_dir / "uses_scaled_input.pkl")

        metadata = {
            "disease": self.disease,
            "label": self.config["label"],
            "best_model_key": best_key,
            "best_model_name": MODEL_DISPLAY_NAMES[best_key],
            "best_params": best["best_params"],
            "metrics": best["metrics"],
            "feature_names": prepared.feature_names,
            "uses_scaled_input": best["uses_scaled_input"],
            "positive_label": self.config["positive_label"],
            "negative_label": self.config["negative_label"],
            "random_state": RANDOM_STATE,
        }
        save_json(metadata, self.model_dir / "metadata.json")

        # Also save EVERY trained model for transparency / comparison
        comparison = {
            model_key: {
                "model_name": MODEL_DISPLAY_NAMES[model_key],
                "best_params": r["best_params"],
                "metrics": r["metrics"],
                "train_seconds": r["train_seconds"],
            }
            for model_key, r in results.items()
        }
        save_json(comparison, REPORTS_DIR / f"{self.disease}_model_comparison.json")

        # Save full classification reports as text
        report_lines = [f"DISEASE: {self.config['label']}", "=" * 60, ""]
        for model_key, r in results.items():
            report_lines.append(f"--- {MODEL_DISPLAY_NAMES[model_key]} ---")
            report_lines.append(f"Best Params: {r['best_params']}")
            report_lines.append(r["classification_report"])
            report_lines.append("")
        report_lines.append(f"BEST MODEL (by F1): {MODEL_DISPLAY_NAMES[best_key]}")
        (REPORTS_DIR / f"{self.disease}_classification_reports.txt").write_text(
            "\n".join(report_lines), encoding="utf-8"
        )

        plot_model_comparison(
            {k: r["metrics"] for k, r in results.items()},
            self.config["label"],
            self.plots_dir / "model_comparison_f1.png",
        )

        logger.info(
            "[%s] BEST MODEL: %s (F1=%.4f, ROC-AUC=%.4f) saved to %s",
            self.disease, MODEL_DISPLAY_NAMES[best_key], best["metrics"]["f1_score"],
            best["metrics"]["roc_auc"], self.model_dir,
        )
        return best_key

    def run(self) -> Dict:
        """Full pipeline for a single disease: preprocess -> train -> evaluate -> save."""
        logger.info("=" * 70)
        logger.info("Training pipeline started for: %s", self.config["label"])
        logger.info("=" * 70)

        preprocessor = DataPreprocessor(self.disease)
        clean_df, prepared, overview = preprocessor.run()

        results = self.train_all_models(prepared)
        best_key = self.select_and_save_best(results, prepared)

        return {
            "disease": self.disease,
            "best_model": best_key,
            "metrics": results[best_key]["metrics"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train disease prediction models.")
    parser.add_argument(
        "--disease", type=str, default="all", choices=ALL_DISEASES + ["all"],
        help="Which disease to train a model for ('all' trains every dataset).",
    )
    args = parser.parse_args()

    diseases = ALL_DISEASES if args.disease == "all" else [args.disease]
    summary = []
    for disease in diseases:
        trainer = DiseaseTrainer(disease)
        result = trainer.run()
        summary.append(result)

    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    for s in summary:
        m = s["metrics"]
        print(
            f"{s['disease']:>15} | best={s['best_model']:<20} | "
            f"Acc={m['accuracy']:.3f} Prec={m['precision']:.3f} Rec={m['recall']:.3f} "
            f"F1={m['f1_score']:.3f} AUC={m['roc_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
