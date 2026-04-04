import pandas as pd

from app.risk_scoring import CreditRiskScore
from app.tip_engine import TipGenerator


def make_sample_df():
    return pd.DataFrame([
        {
            "user_id": "U0001",
            "date": "2025-01-05",
            "amount": 100,
            "category": "dining",
            "label": "non_essential",
            "credit_utilization": 0.25,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.35,
            "monthly_income": 2500,
            "credit_limit": 3000,
        },
        {
            "user_id": "U0001",
            "date": "2025-02-05",
            "amount": 180,
            "category": "dining",
            "label": "non_essential",
            "credit_utilization": 0.42,
            "missed_payment_flag": 1,
            "emi_to_income_ratio": 0.45,
            "monthly_income": 2500,
            "credit_limit": 3000,
        },
        {
            "user_id": "U0001",
            "date": "2025-02-15",
            "amount": 120,
            "category": "shopping",
            "label": "non_essential",
            "credit_utilization": 0.42,
            "missed_payment_flag": 1,
            "emi_to_income_ratio": 0.45,
            "monthly_income": 2500,
            "credit_limit": 3000,
        },
    ])


def test_generate_tips_returns_list():
    df = make_sample_df()
    scorer = CreditRiskScore()
    score_result = scorer.score_user(df)

    generator = TipGenerator()
    tips = generator.generate_tips(df, score_result)

    assert isinstance(tips, list)
    assert len(tips) > 0


def test_tip_contains_dynamic_amount():
    df = make_sample_df()
    scorer = CreditRiskScore()
    score_result = scorer.score_user(df)

    generator = TipGenerator()
    tips = generator.generate_tips(df, score_result)

    assert any("£" in tip["message"] for tip in tips)


def test_tip_contains_severity():
    df = make_sample_df()
    scorer = CreditRiskScore()
    score_result = scorer.score_user(df)

    generator = TipGenerator()
    tips = generator.generate_tips(df, score_result)

    severities = {tip["severity"] for tip in tips}
    assert len(severities) >= 1