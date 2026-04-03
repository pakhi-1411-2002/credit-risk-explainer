import numpy as np

from app.rule_engine import RuleEngine
from app.combined_classifier import CombinedClassifier


class DummyPipeline:
    def predict_proba(self, X):
        return np.array([[0.1, 0.9] for _ in range(len(X))])


class DummyExplainability:
    pass


def dummy_extract(*args, **kwargs):
    return [
        {
            "feature": "numeric__credit_utilization",
            "display_feature": "credit_utilization",
            "feature_value": 0.72,
            "shap_value": -0.25,
            "abs_shap_value": 0.25,
            "direction": "pushes_toward_non_essential",
        },
        {
            "feature": "categorical__merchant_Amazon",
            "display_feature": "merchant = Amazon",
            "feature_value": 1.0,
            "shap_value": -0.18,
            "abs_shap_value": 0.18,
            "direction": "pushes_toward_non_essential",
        },
        {
            "feature": "numeric__amount",
            "display_feature": "amount",
            "feature_value": 29.99,
            "shap_value": 0.05,
            "abs_shap_value": 0.05,
            "direction": "pushes_toward_essential",
        },
    ]


def test_rule_based_predictions_have_no_shap():
    clf = CombinedClassifier(
        rule_engine=RuleEngine(),
        ml_pipeline=DummyPipeline(),
        threshold=0.7,
        feature_columns=[],
        explainability=DummyExplainability(),
    )

    result = clf.classify({"merchant": "Loan EMI", "category": "emi", "amount": 200})
    assert result["source"] == "rule_engine"
    assert result["top_contributing_features"] == []


def test_ml_predictions_return_top_3_shap(monkeypatch):
    monkeypatch.setattr(
        "app.combined_classifier.extract_top_shap_contributions",
        dummy_extract,
    )

    clf = CombinedClassifier(
        rule_engine=RuleEngine(),
        ml_pipeline=DummyPipeline(),
        threshold=0.7,
        feature_columns=[],
        explainability=DummyExplainability(),
    )

    result = clf.classify(
        {
            "merchant": "Amazon",
            "category": "shopping",
            "amount": 12,
            "monthly_spend_ratio": 0.03,
            "credit_utilization": 0.72,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.05,
            "rolling_30d_spend": 250,
            "archetype": "impulse_buyer",
            "is_weekend": 1,
            "day_of_month": 4,
            "month": 12,
        }
    )

    assert result["source"] == "ml_model"
    assert len(result["top_contributing_features"]) == 3