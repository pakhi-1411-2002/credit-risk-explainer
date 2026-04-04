from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


LabelType = Literal["essential", "non_essential", "unresolved"]
SeverityType = Literal["info", "warning", "critical"]
RiskLevelType = Literal["low", "medium", "high"]


class TransactionInput(BaseModel):
    user_id: str | None = None
    date: str
    amount: float = Field(..., ge=0)
    merchant: str
    category: str

    monthly_spend_ratio: float | None = 0.0
    credit_utilization: float | None = 0.0
    missed_payment_flag: int | None = 0
    emi_to_income_ratio: float | None = 0.0
    rolling_30d_spend: float | None = 0.0
    archetype: str | None = ""
    is_weekend: int | None = 0
    day_of_month: int | None = 0
    month: int | None = 0
    is_essential: int | None = None


class BatchClassifyRequest(BaseModel):
    transactions: list[TransactionInput]


class ExplanationFeature(BaseModel):
    feature: str
    display_feature: str | None = None
    feature_value: Any
    shap_value: float
    abs_shap_value: float
    direction: str


class ClassificationResult(BaseModel):
    label: str
    confidence: float
    source: str
    rule_name: str | None = None
    reason: str
    threshold: float | None = None
    ml_probability_essential: float | None = None
    top_contributing_features: list[ExplanationFeature] = []


class ClassifiedTransactionResponse(BaseModel):
    transaction: TransactionInput
    classification: ClassificationResult


class BatchClassifyResponse(BaseModel):
    results: list[ClassifiedTransactionResponse]


class RiskFlagResponse(BaseModel):
    code: str
    title: str
    severity: SeverityType
    triggered: bool
    value: float | int
    threshold: float | int
    message: str
    penalty: int


class ScoreSummaryResponse(BaseModel):
    credit_utilization: float
    missed_payments_90d: int
    emi_to_income_ratio: float
    non_essential_spend_mom_change: float


class UserScoreResponse(BaseModel):
    user_id: str | None
    score: int
    risk_level: RiskLevelType
    flags: list[RiskFlagResponse]
    summary: ScoreSummaryResponse


class CoachingTipResponse(BaseModel):
    tip_id: str
    flag_code: str
    severity: SeverityType
    title: str
    message: str
    potential_savings_gbp: float
    action_category: str


class UserTipsResponse(BaseModel):
    user_id: str
    tips: list[CoachingTipResponse]


class UserTransactionsResponse(BaseModel):
    user_id: str
    count: int
    transactions: list[dict[str, Any]]


class AnalyticsSummaryResponse(BaseModel):
    total_users: int
    total_transactions: int
    avg_risk_score: float
    low_risk_users: int
    medium_risk_users: int
    high_risk_users: int
    avg_credit_utilization: float
    avg_emi_to_income_ratio: float


class UploadCSVResponse(BaseModel):
    message: str
    user_id: str
    rows_loaded: int