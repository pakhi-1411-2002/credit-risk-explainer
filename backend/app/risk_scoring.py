from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import pandas as pd


SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


@dataclass
class RiskFlag:
    code: str
    title: str
    severity: str
    triggered: bool
    value: float | int
    threshold: float | int
    message: str
    penalty: int


class CreditRiskScore:
    """
    Ingests classified transactions for a user and returns:
    - risk score (0-100)
    - triggered red flags
    - risk level
    """

    def __init__(self) -> None:
        self.base_score = 100

    def score_user(self, transactions: pd.DataFrame, user_id: str | None = None) -> dict[str, Any]:
        df = transactions.copy()

        if df.empty:
            return {
                "user_id": user_id,
                "score": 100,
                "risk_level": "low",
                "flags": [],
                "summary": {
                    "credit_utilization": 0.0,
                    "missed_payments_90d": 0,
                    "emi_to_income_ratio": 0.0,
                    "non_essential_spend_mom_change": 0.0,
                },
            }

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        if user_id is None and "user_id" in df.columns and not df["user_id"].empty:
            user_id = str(df["user_id"].iloc[0])

        summary = self._build_summary(df)

        flags = [
            self._flag_credit_utilization(summary["credit_utilization"]),
            self._flag_missed_payments(summary["missed_payments_90d"]),
            self._flag_emi_to_income(summary["emi_to_income_ratio"]),
            self._flag_non_essential_spike(summary["non_essential_spend_mom_change"]),
        ]

        triggered_flags = [flag for flag in flags if flag.triggered]

        score = self.base_score - sum(flag.penalty for flag in triggered_flags)
        score = max(0, min(100, score))

        return {
            "user_id": user_id,
            "score": int(score),
            "risk_level": self._risk_level(score),
            "flags": [asdict(flag) for flag in triggered_flags],
            "summary": {
                "credit_utilization": round(float(summary["credit_utilization"]), 4),
                "missed_payments_90d": int(summary["missed_payments_90d"]),
                "emi_to_income_ratio": round(float(summary["emi_to_income_ratio"]), 4),
                "non_essential_spend_mom_change": round(float(summary["non_essential_spend_mom_change"]), 4),
            },
        }

    def _build_summary(self, df: pd.DataFrame) -> dict[str, Any]:
        latest_credit_utilization = self._latest_credit_utilization(df)
        missed_payments_90d = self._missed_payments_last_90_days(df)
        latest_emi_to_income_ratio = self._latest_emi_to_income_ratio(df)
        non_essential_spend_mom_change = self._non_essential_spend_mom_change(df)

        return {
            "credit_utilization": latest_credit_utilization,
            "missed_payments_90d": missed_payments_90d,
            "emi_to_income_ratio": latest_emi_to_income_ratio,
            "non_essential_spend_mom_change": non_essential_spend_mom_change,
        }

    def _latest_credit_utilization(self, df: pd.DataFrame) -> float:
        if "credit_utilization" not in df.columns:
            return 0.0

        valid = df["credit_utilization"].dropna()
        if valid.empty:
            return 0.0

        return float(valid.iloc[-1])

    def _missed_payments_last_90_days(self, df: pd.DataFrame) -> int:
        if "missed_payment_flag" not in df.columns:
            return 0

        max_date = df["date"].max()
        cutoff = max_date - pd.Timedelta(days=90)

        recent = df[df["date"] >= cutoff].copy()
        return int(recent["missed_payment_flag"].fillna(0).sum())

    def _latest_emi_to_income_ratio(self, df: pd.DataFrame) -> float:
        if "emi_to_income_ratio" not in df.columns:
            return 0.0

        valid = df["emi_to_income_ratio"].dropna()
        if valid.empty:
            return 0.0

        return float(valid.iloc[-1])

    def _non_essential_spend_mom_change(self, df: pd.DataFrame) -> float:
        working = df.copy()

        if "date" not in working.columns or "amount" not in working.columns:
            return 0.0

        label_col = None
        for candidate in ["label", "rule_label", "predicted_label"]:
            if candidate in working.columns:
                label_col = candidate
                break

        if label_col is None:
            if "is_essential" in working.columns:
                non_essential = working[working["is_essential"] == 0].copy()
            else:
                return 0.0
        else:
            non_essential = working[working[label_col] == "non_essential"].copy()

        if non_essential.empty:
            return 0.0

        non_essential["year_month"] = non_essential["date"].dt.to_period("M").astype(str)

        monthly = (
            non_essential.groupby("year_month", as_index=False)["amount"]
            .sum()
            .sort_values("year_month")
            .reset_index(drop=True)
        )

        if len(monthly) < 2:
            return 0.0

        prev_month_spend = float(monthly.iloc[-2]["amount"])
        current_month_spend = float(monthly.iloc[-1]["amount"])

        if prev_month_spend <= 0:
            if current_month_spend > 0:
                return 1.0
            return 0.0

        return (current_month_spend - prev_month_spend) / prev_month_spend

    def _flag_credit_utilization(self, utilization: float) -> RiskFlag:
        if utilization > 0.60:
            return RiskFlag(
                code="credit_utilization_high",
                title="High credit utilization",
                severity=SEVERITY_CRITICAL,
                triggered=True,
                value=utilization,
                threshold=0.30,
                message="Credit utilization is well above 30%, which signals elevated revolving credit risk.",
                penalty=25,
            )

        if utilization > 0.30:
            return RiskFlag(
                code="credit_utilization_elevated",
                title="Elevated credit utilization",
                severity=SEVERITY_WARNING,
                triggered=True,
                value=utilization,
                threshold=0.30,
                message="Credit utilization is above 30%, which may start hurting financial stability.",
                penalty=15,
            )

        if utilization > 0.20:
            return RiskFlag(
                code="credit_utilization_watch",
                title="Credit utilization creeping up",
                severity=SEVERITY_INFO,
                triggered=True,
                value=utilization,
                threshold=0.30,
                message="Credit utilization is rising and should be watched before it crosses the 30% risk threshold.",
                penalty=5,
            )

        return RiskFlag(
            code="credit_utilization_ok",
            title="Credit utilization healthy",
            severity=SEVERITY_INFO,
            triggered=False,
            value=utilization,
            threshold=0.30,
            message="Credit utilization is within a healthy range.",
            penalty=0,
        )

    def _flag_missed_payments(self, missed_payments_90d: int) -> RiskFlag:
        if missed_payments_90d >= 3:
            return RiskFlag(
                code="missed_payments_critical",
                title="Repeated missed payments",
                severity=SEVERITY_CRITICAL,
                triggered=True,
                value=missed_payments_90d,
                threshold=2,
                message="Three or more missed payments in the last 90 days indicate severe repayment stress.",
                penalty=30,
            )

        if missed_payments_90d >= 2:
            return RiskFlag(
                code="missed_payments_warning",
                title="Multiple missed payments",
                severity=SEVERITY_WARNING,
                triggered=True,
                value=missed_payments_90d,
                threshold=2,
                message="Two or more missed payments in the last 90 days indicate elevated credit risk.",
                penalty=20,
            )

        if missed_payments_90d == 1:
            return RiskFlag(
                code="missed_payments_info",
                title="Recent missed payment",
                severity=SEVERITY_INFO,
                triggered=True,
                value=missed_payments_90d,
                threshold=2,
                message="A recent missed payment may be an early warning sign.",
                penalty=8,
            )

        return RiskFlag(
            code="missed_payments_ok",
            title="No recent missed payments",
            severity=SEVERITY_INFO,
            triggered=False,
            value=missed_payments_90d,
            threshold=2,
            message="No missed payments detected in the last 90 days.",
            penalty=0,
        )

    def _flag_emi_to_income(self, emi_to_income_ratio: float) -> RiskFlag:
        if emi_to_income_ratio > 0.60:
            return RiskFlag(
                code="emi_to_income_critical",
                title="Very high EMI burden",
                severity=SEVERITY_CRITICAL,
                triggered=True,
                value=emi_to_income_ratio,
                threshold=0.40,
                message="EMI-to-income ratio is extremely high and may not be sustainable.",
                penalty=25,
            )

        if emi_to_income_ratio > 0.40:
            return RiskFlag(
                code="emi_to_income_warning",
                title="High EMI burden",
                severity=SEVERITY_WARNING,
                triggered=True,
                value=emi_to_income_ratio,
                threshold=0.40,
                message="EMI-to-income ratio is above 40%, which is a significant repayment burden.",
                penalty=18,
            )

        if emi_to_income_ratio > 0.30:
            return RiskFlag(
                code="emi_to_income_info",
                title="EMI burden rising",
                severity=SEVERITY_INFO,
                triggered=True,
                value=emi_to_income_ratio,
                threshold=0.40,
                message="EMI-to-income ratio is approaching the 40% danger threshold.",
                penalty=6,
            )

        return RiskFlag(
            code="emi_to_income_ok",
            title="EMI burden manageable",
            severity=SEVERITY_INFO,
            triggered=False,
            value=emi_to_income_ratio,
            threshold=0.40,
            message="EMI-to-income ratio is within a manageable range.",
            penalty=0,
        )

    def _flag_non_essential_spike(self, mom_change: float) -> RiskFlag:
        if mom_change > 0.50:
            return RiskFlag(
                code="non_essential_spike_critical",
                title="Sharp discretionary spend spike",
                severity=SEVERITY_CRITICAL,
                triggered=True,
                value=mom_change,
                threshold=0.20,
                message="Non-essential spending has surged sharply month over month.",
                penalty=20,
            )

        if mom_change > 0.20:
            return RiskFlag(
                code="non_essential_spike_warning",
                title="Non-essential spend spike",
                severity=SEVERITY_WARNING,
                triggered=True,
                value=mom_change,
                threshold=0.20,
                message="Non-essential spending increased by more than 20% month over month.",
                penalty=12,
            )

        if mom_change > 0.10:
            return RiskFlag(
                code="non_essential_spike_info",
                title="Discretionary spend rising",
                severity=SEVERITY_INFO,
                triggered=True,
                value=mom_change,
                threshold=0.20,
                message="Non-essential spending is rising and should be monitored.",
                penalty=4,
            )

        return RiskFlag(
            code="non_essential_spike_ok",
            title="Non-essential spend stable",
            severity=SEVERITY_INFO,
            triggered=False,
            value=mom_change,
            threshold=0.20,
            message="Non-essential spending is stable month over month.",
            penalty=0,
        )

    def _risk_level(self, score: int) -> str:
        if score < 40:
            return "high"
        if score < 70:
            return "medium"
        return "low"