"""
preprocessing.py
=================
Data loading, cleaning, encoding, scaling, and exploratory data analysis
(EDA) for the Disease Prediction project.

The :class:`DataPreprocessor` class is dataset-agnostic: it reads its
behaviour entirely from the dictionaries defined in ``src.config.DATASETS``,
so the same code path is used for the heart, diabetes, and breast-cancer
datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend -- safe for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import DATASETS, PLOTS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.utils import get_logger, save_joblib

logger = get_logger(__name__)

sns.set_theme(style="whitegrid")


@dataclass
class PreparedData:
    """Container for everything produced by the preprocessing pipeline."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    feature_names: list
    scaler: StandardScaler
    label_encoder: Optional[LabelEncoder]


class DataPreprocessor:
    """
    Loads a raw CSV for a given disease, cleans it, performs EDA, and
    produces train/test splits (both raw and scaled) ready for modelling.
    """

    def __init__(self, disease: str):
        if disease not in DATASETS:
            raise ValueError(f"Unknown disease '{disease}'. Valid options: {list(DATASETS.keys())}")
        self.disease = disease
        self.config = DATASETS[disease]
        self.plots_dir: Path = PLOTS_DIR / disease
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.label_encoder: Optional[LabelEncoder] = None

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load_raw(self) -> pd.DataFrame:
        """Load the raw CSV from the configured path."""
        csv_path = self.config["csv_path"]
        if not Path(csv_path).exists():
            raise FileNotFoundError(
                f"Dataset for '{self.disease}' not found at {csv_path}. "
                f"Place the CSV there or update src/config.py."
            )
        df = pd.read_csv(csv_path)
        logger.info("[%s] Loaded raw dataset with shape %s", self.disease, df.shape)
        return df

    # ------------------------------------------------------------------ #
    # Cleaning
    # ------------------------------------------------------------------ #
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply dataset-specific cleaning: drop irrelevant columns, encode the
        target, treat sentinel-zero missing values, impute missing values
        (median for numeric, mode for categorical), and clip outliers using
        the IQR method.
        """
        df = df.copy()

        # Drop fully-empty / irrelevant columns (e.g. an index column, or a
        # trailing "Unnamed" column produced by a stray comma in the CSV).
        drop_cols = [c for c in self.config["drop_columns"] if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
            logger.info("[%s] Dropped columns: %s", self.disease, drop_cols)

        # Drop any remaining fully-null columns defensively.
        fully_null = [c for c in df.columns if df[c].isnull().all()]
        if fully_null:
            df = df.drop(columns=fully_null)
            logger.info("[%s] Dropped fully-null columns: %s", self.disease, fully_null)

        # Drop exact duplicate rows. Several public CSV mirrors of these
        # datasets (notably this Kaggle heart-disease file) ship with many
        # duplicated records; leaving them in causes the same patient
        # record to leak across the train/test split and inflates metrics
        # to an unrealistic ~100%.
        n_before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped:
            logger.info("[%s] Dropped %d duplicate rows (%d -> %d)", self.disease, n_dropped, n_before, len(df))

        target_col = self.config["target_column"]

        # Encode target if it's categorical text (e.g. breast cancer M/B)
        target_map = self.config.get("target_map")
        if target_map is not None:
            df[target_col] = df[target_col].map(target_map)
        elif df[target_col].dtype == object:
            self.label_encoder = LabelEncoder()
            df[target_col] = self.label_encoder.fit_transform(df[target_col])

        # Sentinel-zero -> NaN for columns where 0 is not physiologically valid
        zero_missing_cols = self.config.get("zero_as_missing_columns", [])
        for col in zero_missing_cols:
            if col in df.columns:
                n_zero = int((df[col] == 0).sum())
                if n_zero:
                    df.loc[df[col] == 0, col] = np.nan
                    logger.info("[%s] Treated %d zero values in '%s' as missing", self.disease, n_zero, col)

        # Missing value report (logged for transparency / reports)
        missing_report = df.isnull().sum()
        missing_report = missing_report[missing_report > 0]
        if not missing_report.empty:
            logger.info("[%s] Missing values before imputation:\n%s", self.disease, missing_report.to_string())

        # Impute: numeric -> median, categorical/object -> mode
        for col in df.columns:
            if col == target_col:
                continue
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    fill_value = df[col].median()
                else:
                    fill_value = df[col].mode().iloc[0]
                df[col] = df[col].fillna(fill_value)

        # Outlier handling via IQR clipping (continuous features only,
        # excluding binary/categorical-coded columns and the target)
        categorical_cols = set(self.config.get("categorical_columns", []))
        numeric_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c != target_col and c not in categorical_cols
        ]
        for col in numeric_cols:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
            if n_outliers:
                df[col] = df[col].clip(lower=lower, upper=upper)
                logger.info("[%s] Clipped %d outliers in '%s' via IQR", self.disease, n_outliers, col)

        logger.info("[%s] Cleaned dataset shape: %s", self.disease, df.shape)
        return df

    # ------------------------------------------------------------------ #
    # EDA
    # ------------------------------------------------------------------ #
    def run_eda(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Generate and save standard EDA artifacts: dataset overview, dtype
        report, missing value report, correlation heatmap, histograms,
        boxplots, and class distribution. Returns a dict of report text
        useful for the README / reports directory.
        """
        target_col = self.config["target_column"]
        overview = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "class_distribution": df[target_col].value_counts().to_dict(),
        }

        # 1. Correlation matrix heatmap
        plt.figure(figsize=(min(1 + 0.4 * len(df.columns), 22), min(1 + 0.4 * len(df.columns), 18)))
        corr = df.corr(numeric_only=True)
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(df.columns) <= 16, fmt=".2f", square=True)
        plt.title(f"{self.config['label']} - Correlation Matrix")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "correlation_matrix.png", dpi=120)
        plt.close()

        # 2. Histograms of all numeric features
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        n_cols = 4
        n_rows = int(np.ceil(len(numeric_cols) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(numeric_cols):
            df[col].hist(bins=30, ax=axes[i], color="#3b82f6", edgecolor="white")
            axes[i].set_title(col, fontsize=9)
        for j in range(len(numeric_cols), len(axes)):
            axes[j].axis("off")
        plt.suptitle(f"{self.config['label']} - Feature Histograms")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "histograms.png", dpi=120)
        plt.close()

        # 3. Boxplots (outlier visualisation)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(numeric_cols):
            sns.boxplot(y=df[col], ax=axes[i], color="#60a5fa")
            axes[i].set_title(col, fontsize=9)
        for j in range(len(numeric_cols), len(axes)):
            axes[j].axis("off")
        plt.suptitle(f"{self.config['label']} - Boxplots")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "boxplots.png", dpi=120)
        plt.close()

        # 4. Class distribution
        plt.figure(figsize=(5, 4))
        counts = df[target_col].value_counts().sort_index()
        sns.barplot(x=counts.index.astype(str), y=counts.values, hue=counts.index.astype(str),
                    palette="Blues_d", legend=False)
        plt.title(f"{self.config['label']} - Class Distribution")
        plt.xlabel(target_col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "class_distribution.png", dpi=120)
        plt.close()

        logger.info("[%s] EDA plots saved to %s", self.disease, self.plots_dir)
        return overview

    # ------------------------------------------------------------------ #
    # Split + Scale
    # ------------------------------------------------------------------ #
    def split_and_scale(self, df: pd.DataFrame) -> PreparedData:
        """Stratified 80/20 train-test split plus a fitted StandardScaler."""
        target_col = self.config["target_column"]
        X = df.drop(columns=[target_col])
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        logger.info(
            "[%s] Train/test split -> train=%s test=%s", self.disease, X_train.shape, X_test.shape
        )

        return PreparedData(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            X_train_scaled=X_train_scaled,
            X_test_scaled=X_test_scaled,
            feature_names=list(X.columns),
            scaler=scaler,
            label_encoder=self.label_encoder,
        )

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def run(self) -> Tuple[pd.DataFrame, PreparedData, Dict]:
        """Full pipeline: load -> clean -> EDA -> split/scale."""
        raw_df = self.load_raw()
        clean_df = self.clean(raw_df)
        overview = self.run_eda(clean_df)
        prepared = self.split_and_scale(clean_df)
        return clean_df, prepared, overview
