from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
import numpy as np

from app.rule_engine import ESSENTIAL, NON_ESSENTIAL, RuleEngine
from app.explainability import ExplainabilityArtifacts, extract_top_shap_contributions


class CombinedClassifier:
    """
    First applies high-confidence rules.
    If unresolved, falls back to the trained ML pipeline + threshold.
    Also returns SHAP top-3 contributions for ML predictions.
    """

    def __init__(
        self,
        rule_engine: RuleEngine,
        ml_pipeline: Pipeline,
        threshold: float,
        feature_columns: list[str],
        explainability: ExplainabilityArtifacts | None = None,
    ) -> None:
        self.rule_engine = rule_engine
        self.ml_pipeline = ml_pipeline
        self.threshold = threshold
        self.feature_columns = feature_columns
        self.explainability = explainability

    def classify(self, transaction: dict[str, Any]) -> dict[str, Any]:
        rule_result = self.rule_engine.classify(transaction)

        if rule_result.resolved_by_rule:
            return {
                "label": rule_result.label,
                "confidence": rule_result.confidence,
                "source": "rule_engine",
                "rule_name": rule_result.rule_name,
                "reason": rule_result.reason,
                "threshold": None,
                "ml_probability_essential": None,
                "top_contributing_features": [],
            }

        row = pd.DataFrame([self._build_feature_row(transaction)])
        probs = np.asarray(self.ml_pipeline.predict_proba(row))
        prob_essential = float(probs[0, 1])

        label = ESSENTIAL if prob_essential >= self.threshold else NON_ESSENTIAL
        confidence = prob_essential if label == ESSENTIAL else 1.0 - prob_essential

        top_features = []
        explainability = getattr(self, "explainability", None)

        if explainability is not None:
            top_features = extract_top_shap_contributions(
                pipeline=self.ml_pipeline,
                explainability=explainability,
                input_row=row,
                top_k=3,
            )

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "source": "ml_model",
            "rule_name": None,
            "reason": "Classified by ML fallback because no high-confidence rule matched.",
            "threshold": round(self.threshold, 4),
            "ml_probability_essential": round(prob_essential, 4),
            "top_contributing_features": top_features,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        outputs = []
        for _, row in df.iterrows():
            result = self.classify(row.to_dict())
            outputs.append(result)
        return pd.DataFrame(outputs)

    def _build_feature_row(self, transaction: dict[str, Any]) -> dict[str, Any]:
        return {
            "amount": float(transaction.get("amount", 0.0) or 0.0),
            "monthly_spend_ratio": float(transaction.get("monthly_spend_ratio", 0.0) or 0.0),
            "credit_utilization": float(transaction.get("credit_utilization", 0.0) or 0.0),
            "missed_payment_flag": int(transaction.get("missed_payment_flag", 0) or 0),
            "emi_to_income_ratio": float(transaction.get("emi_to_income_ratio", 0.0) or 0.0),
            "rolling_30d_spend": float(transaction.get("rolling_30d_spend", 0.0) or 0.0),
            "category": str(transaction.get("category", "") or ""),
            "merchant": str(transaction.get("merchant", "") or ""),
            "archetype": str(transaction.get("archetype", "") or ""),
            "is_weekend": int(transaction.get("is_weekend", 0) or 0),
            "day_of_month": int(transaction.get("day_of_month", 0) or 0),
            "month": int(transaction.get("month", 0) or 0),
        }