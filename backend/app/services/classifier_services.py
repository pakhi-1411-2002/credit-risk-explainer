from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.risk_scoring import CreditRiskScore
from app.tip_engine import TipGenerator


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "combined_classifier.joblib"


class ClassifierService:
    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
        self.risk_scorer = CreditRiskScore()
        self.tip_generator = TipGenerator()

    def classify_transactions(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Combined classifier model file not found. Train and save the model first.")

        results = []
        for _, row in df.iterrows():
            classification = self.model.classify(row.to_dict())
            merged = row.to_dict().copy()
            merged.update(
                {
                    "label": classification["label"],
                    "classification_confidence": classification["confidence"],
                    "classification_source": classification["source"],
                    "rule_name": classification["rule_name"],
                    "classification_reason": classification["reason"],
                    "threshold": classification["threshold"],
                    "ml_probability_essential": classification["ml_probability_essential"],
                    "top_contributing_features": classification["top_contributing_features"],
                }
            )
            results.append(merged)

        return pd.DataFrame(results)

    def score_user(self, classified_df: pd.DataFrame, user_id: str) -> dict[str, Any]:
        return self.risk_scorer.score_user(classified_df, user_id=user_id)

    def generate_tips(self, classified_df: pd.DataFrame, score_result: dict[str, Any]) -> list[dict[str, Any]]:
        return self.tip_generator.generate_tips(classified_df, score_result)