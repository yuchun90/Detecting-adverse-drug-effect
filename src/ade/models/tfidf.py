"""Baseline: TF-IDF features + Logistic Regression."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ade.config import TfidfConfig


class TfidfLR:
    """Every model offers the same three methods: fit, predict_proba, save."""

    def __init__(self, cfg: TfidfConfig, seed: int):
        self.pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, cfg.ngram_max),
                        min_df=cfg.min_df,
                        max_features=cfg.max_features,
                        sublinear_tf=cfg.sublinear_tf,
                    ),
                ),
                (
                    "lr",
                    LogisticRegression(
                        C=cfg.C,
                        class_weight=cfg.class_weight,
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        """val is unused here, but every model shares the same interface."""
        self.pipe.fit(train.text, train.label)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability (0 to 1) that each sentence describes an ADR."""
        return self.pipe.predict_proba(df.text)[:, 1]

    def save(self, run_dir: Path) -> None:
        joblib.dump(self.pipe, run_dir / "model.joblib")
