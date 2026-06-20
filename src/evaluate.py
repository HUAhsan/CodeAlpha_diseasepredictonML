"""
evaluate.py
===========
Model evaluation utilities: classification metrics, confusion matrix
plots, and ROC curve plots. Shared by the training pipeline and usable
standalone for post-hoc model auditing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, and ROC-AUC."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def get_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Return the sklearn text classification report."""
    return classification_report(y_true, y_pred, zero_division=0)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, save_path: Path) -> None:
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
    plt.title(f"Confusion Matrix - {title}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, title: str, save_path: Path) -> float:
    """Plot and save an ROC curve; returns the AUC value."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(5.5, 4.5))
    plt.plot(fpr, tpr, color="#2563eb", linewidth=2, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {title}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()
    return float(auc)


def plot_model_comparison(results: Dict[str, Dict[str, float]], title: str, save_path: Path) -> None:
    """Bar chart comparing F1 score of every candidate model."""
    names = list(results.keys())
    f1s = [results[n]["f1_score"] for n in names]

    plt.figure(figsize=(7, 4.5))
    sns.barplot(x=names, y=f1s, hue=names, palette="viridis", legend=False)
    plt.ylim(0, 1)
    plt.ylabel("F1 Score")
    plt.title(f"Model Comparison (F1 Score) - {title}")
    for i, v in enumerate(f1s):
        plt.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()
