"""
main.py
=======
Single entry point that runs the full pipeline (EDA + preprocessing +
training + evaluation + model persistence) for all three diseases:
Heart Disease, Diabetes, and Breast Cancer.

Usage:
    python main.py                  # train all diseases
    python main.py --disease heart  # train a single disease
"""

from __future__ import annotations

import argparse

from src.config import ALL_DISEASES
from src.train import DiseaseTrainer
from src.utils import get_logger

logger = get_logger(__name__, log_filename="main.log")


def run_pipeline(diseases) -> None:
    summary = []
    for disease in diseases:
        trainer = DiseaseTrainer(disease)
        result = trainer.run()
        summary.append(result)

    print("\n" + "=" * 72)
    print(" DISEASE PREDICTION PIPELINE - FINAL SUMMARY")
    print("=" * 72)
    for s in summary:
        m = s["metrics"]
        print(
            f" {s['disease']:<15} best_model={s['best_model']:<20} "
            f"F1={m['f1_score']:.4f}  ROC-AUC={m['roc_auc']:.4f}  Accuracy={m['accuracy']:.4f}"
        )
    print("=" * 72)
    print(" Trained models saved under: models/<disease>/best_model.pkl")
    print(" Reports & plots saved under: reports/")
    print(" Start the web app with:  python app/app.py")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Disease Prediction from Medical Data - full pipeline runner.")
    parser.add_argument(
        "--disease", type=str, default="all", choices=ALL_DISEASES + ["all"],
        help="Train a single disease model, or 'all' (default) for every dataset.",
    )
    args = parser.parse_args()
    diseases = ALL_DISEASES if args.disease == "all" else [args.disease]
    run_pipeline(diseases)


if __name__ == "__main__":
    main()
