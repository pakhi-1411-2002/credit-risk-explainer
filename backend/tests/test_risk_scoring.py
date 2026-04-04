import pandas as pd

from app.risk_scoring import CreditRiskScore


def test_empty_transactions_returns_safe_score():
    scorer = CreditRiskScore()
    result = scorer.score_user(pd.DataFrame(), user_id="U0001")

    assert result["score"] == 100
    assert result["risk_level"] == "low"
    assert result["flags"] == []


def test_exactly_30_percent_utilization_is_not_warning():
    df = pd.DataFrame([
        {
            "user_id": "U0001",
            "date": "2025-01-10",
            "amount": 100,
            "credit_utilization": 0.30,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.20,
            "label": "essential",
        }
    ])

    scorer = CreditRiskScore()
    result = scorer.score_user(df)

    codes = {flag["code"] for flag in result["flags"]}
    assert "credit_utilization_elevated" not in codes


def test_exactly_two_missed_payments_triggers_warning():
    df = pd.DataFrame([
        {
            "user_id": "U0001",
            "date": "2025-02-01",
            "amount": 100,
            "credit_utilization": 0.20,
            "missed_payment_flag": 1,
            "emi_to_income_ratio": 0.20,
            "label": "essential",
        },
        {
            "user_id": "U0001",
            "date": "2025-02-15",
            "amount": 100,
            "credit_utilization": 0.20,
            "missed_payment_flag": 1,
            "emi_to_income_ratio": 0.20,
            "label": "essential",
        },
    ])

    scorer = CreditRiskScore()
    result = scorer.score_user(df)

    codes = {flag["code"] for flag in result["flags"]}
    assert "missed_payments_warning" in codes


def test_emi_to_income_above_40_triggers_warning():
    df = pd.DataFrame([
        {
            "user_id": "U0001",
            "date": "2025-02-15",
            "amount": 100,
            "credit_utilization": 0.20,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.45,
            "label": "essential",
        },
    ])

    scorer = CreditRiskScore()
    result = scorer.score_user(df)

    codes = {flag["code"] for flag in result["flags"]}
    assert "emi_to_income_warning" in codes


def test_non_essential_spike_above_20_percent_triggers_warning():
    df = pd.DataFrame([
        {
            "user_id": "U0001",
            "date": "2025-01-05",
            "amount": 100,
            "credit_utilization": 0.10,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.10,
            "label": "non_essential",
        },
        {
            "user_id": "U0001",
            "date": "2025-02-05",
            "amount": 150,
            "credit_utilization": 0.10,
            "missed_payment_flag": 0,
            "emi_to_income_ratio": 0.10,
            "label": "non_essential",
        },
    ])

    scorer = CreditRiskScore()
    result = scorer.score_user(df)

    codes = {flag["code"] for flag in result["flags"]}
    assert "non_essential_spike_warning" in codes