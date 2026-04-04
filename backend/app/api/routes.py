from __future__ import annotations

import io
from typing import Any
import numpy as np

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.schemas import (
    AnalyticsSummaryResponse,
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifiedTransactionResponse,
    ClassificationResult,
    UploadCSVResponse,
    UserScoreResponse,
    UserTipsResponse,
    UserTransactionsResponse,
)
from app.services.classifier_services import ClassifierService
from app.services.data_store import InMemoryDataStore


router = APIRouter()
limiter = Limiter(key_func=get_remote_address)

classifier_service = ClassifierService()
data_store = InMemoryDataStore()


REQUIRED_UPLOAD_COLUMNS = {
    "user_id",
    "date",
    "amount",
    "merchant",
    "category",
    "is_essential",
    "archetype",
    "monthly_income",
    "credit_limit",
    "monthly_spend_ratio",
    "credit_utilization",
    "missed_payment_flag",
    "emi_to_income_ratio",
    "rolling_30d_spend",
    "year_month",
}


@router.post("/classify", response_model=BatchClassifyResponse)
@limiter.limit("10/minute")
async def classify_batch(request: Request, payload: BatchClassifyRequest):
    try:
        df = pd.DataFrame([t.model_dump() for t in payload.transactions])
        classified_df = classifier_service.classify_transactions(df)

        results = []
        for original, classified in zip(payload.transactions, classified_df.to_dict(orient="records")):
            results.append(
                ClassifiedTransactionResponse(
                    transaction=original,
                    classification=ClassificationResult(
                        label=classified["label"],
                        confidence=classified["classification_confidence"],
                        source=classified["classification_source"],
                        rule_name=classified["rule_name"],
                        reason=classified["classification_reason"],
                        threshold=classified["threshold"],
                        ml_probability_essential=classified["ml_probability_essential"],
                        top_contributing_features=classified["top_contributing_features"] or [],
                    ),
                )
            )

        return BatchClassifyResponse(results=results)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@router.get("/user/{user_id}/transactions", response_model=UserTransactionsResponse)
@limiter.limit("20/minute")
async def get_user_transactions(request: Request, user_id: str):
    df = data_store.get_user_transactions(user_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No transactions found for user_id={user_id}")

    return UserTransactionsResponse(
        user_id=user_id,
        count=len(df),
        transactions=df.to_dict(orient="records"),
    )


@router.get("/user/{user_id}/score", response_model=UserScoreResponse)
@limiter.limit("20/minute")
async def get_user_score(request: Request, user_id: str):
    df = data_store.get_user_transactions(user_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No transactions found for user_id={user_id}")

    try:
        classified_df = classifier_service.classify_transactions(df)
        score_result = classifier_service.score_user(classified_df, user_id)
        return UserScoreResponse(**score_result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Score generation failed: {str(e)}")


@router.get("/user/{user_id}/tips", response_model=UserTipsResponse)
@limiter.limit("20/minute")
async def get_user_tips(request: Request, user_id: str):
    df = data_store.get_user_transactions(user_id)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No transactions found for user_id={user_id}")

    try:
        classified_df = classifier_service.classify_transactions(df)
        score_result = classifier_service.score_user(classified_df, user_id)
        tips = classifier_service.generate_tips(classified_df, score_result)

        return UserTipsResponse(
            user_id=user_id,
            tips=tips,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tip generation failed: {str(e)}")


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse)
@limiter.limit("10/minute")
async def get_analytics_summary(request: Request):
    all_df = data_store.get_all_transactions()
    if all_df.empty:
        raise HTTPException(status_code=404, detail="No uploaded transactions available.")

    try:
        rows = []
        avg_credit_utilization = float(all_df["credit_utilization"].dropna().mean()) if "credit_utilization" in all_df.columns else 0.0
        avg_emi_to_income_ratio = float(all_df["emi_to_income_ratio"].dropna().mean()) if "emi_to_income_ratio" in all_df.columns else 0.0

        for user_id, group in all_df.groupby("user_id"):
            classified_df = classifier_service.classify_transactions(group)
            score_result = classifier_service.score_user(classified_df, user_id)
            rows.append(score_result)

        score_df = pd.DataFrame(
            [
                {
                    "user_id": r["user_id"],
                    "score": r["score"],
                    "risk_level": r["risk_level"],
                }
                for r in rows
            ]
        )

        return AnalyticsSummaryResponse(
            total_users=int(score_df["user_id"].nunique()),
            total_transactions=int(len(all_df)),
            avg_risk_score=round(float(score_df["score"].mean()), 2),
            low_risk_users=int((score_df["risk_level"] == "low").sum()),
            medium_risk_users=int((score_df["risk_level"] == "medium").sum()),
            high_risk_users=int((score_df["risk_level"] == "high").sum()),
            avg_credit_utilization=round(avg_credit_utilization, 4),
            avg_emi_to_income_ratio=round(avg_emi_to_income_ratio, 4),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analytics summary failed: {str(e)}")


@router.post("/upload-transactions-csv", response_model=UploadCSVResponse)
@limiter.limit("5/minute")
async def upload_transactions_csv(request: Request, file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        missing = REQUIRED_UPLOAD_COLUMNS - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Uploaded CSV is missing required columns: {sorted(missing)}"
            )

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

        if "user_id" not in df.columns or df["user_id"].isna().all():
            raise HTTPException(status_code=400, detail="CSV must include a valid user_id column.")

        user_ids = df["user_id"].dropna().astype(str).unique().tolist()
        if len(user_ids) != 1:
            raise HTTPException(
                status_code=400,
                detail="For demo simplicity, upload exactly one user's transactions per CSV."
            )

        user_id = user_ids[0]
        df["user_id"] = df["user_id"].astype(str)

        # derive model-serving calendar features from date
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_month"] = df["date"].dt.day
        df["is_weekend"] = (df["date"].dt.weekday >= 5).astype(int)
        df["month"] = df["date"].dt.month

        if "hour_of_day" not in df.columns:
            rng = np.random.default_rng(42)
            df["hour_of_day"] = rng.integers(7, 23, size=len(df))

        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        data_store.save_user_transactions(user_id, df)

        return UploadCSVResponse(
            message="CSV uploaded successfully.",
            user_id=user_id,
            rows_loaded=len(df),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV upload failed: {str(e)}")