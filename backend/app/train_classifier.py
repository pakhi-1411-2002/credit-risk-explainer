from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from app.combined_classifier import CombinedClassifier
from app.explainability import ExplainabilityArtifacts, build_shap_explainer, extract_top_shap_contributions
from app.rule_engine import RuleEngine

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = PROJECT_ROOT / "backend" / "data" / "processed" / "transactions.parquet"
MODEL_DIR = PROJECT_ROOT / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

COMBINED_MODEL_PATH = MODEL_DIR / "combined_classifier.joblib"
TRAINING_EXPORT_PATH = MODEL_DIR / "training_bundle.joblib"

MLFLOW_DIR = PROJECT_ROOT / "backend" / "mlruns"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = MLFLOW_DIR.resolve().as_uri()
TARGET_PRECISION = 0.92
RANDOM_STATE = 42


LABEL_MAP = {
    "essential": 1,
    "non_essential": 0,
}


@dataclass
class ModelArtifacts:
    model_name: str
    pipeline: Pipeline
    threshold: float
    precision: float
    recall: float
    train_rows: int
    test_rows: int
    feature_columns: list[str]

def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    # calendar features for ML
    df["is_weekend"] = (df["date"].dt.weekday >= 5).astype(int)
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month

    # build supervised label directly from the current dataset field
    df["target_label"] = df["is_essential"].map({1: "essential", 0: "non_essential"})
    return df


def apply_rule_engine(df: pd.DataFrame, rule_engine: RuleEngine) -> pd.DataFrame:
    results = df.apply(
        lambda row: rule_engine.classify(
            {
                "merchant": row["merchant"],
                "category": row["category"],
                "amount": row["amount"],
            }
        ),
        axis=1,
    )

    out = df.copy()
    out["rule_label"] = results.apply(lambda r: r.label)
    out["rule_confidence"] = results.apply(lambda r: r.confidence)
    out["rule_name"] = results.apply(lambda r: r.rule_name)
    out["resolved_by_rule"] = results.apply(lambda r: r.resolved_by_rule)
    return out


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    unresolved = df[df["resolved_by_rule"] == False].copy()

    feature_columns = [
        "amount",
        "monthly_spend_ratio",
        "credit_utilization",
        "missed_payment_flag",
        "emi_to_income_ratio",
        "rolling_30d_spend",
        "category",
        "merchant",
        "archetype",
        "is_weekend",
        "day_of_month",
        "month",
    ]

    X = unresolved[feature_columns].copy()
    y = unresolved["target_label"].map(LABEL_MAP).astype(int)

    return X, y, feature_columns


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols,
            ),
            ("numeric", "passthrough", numeric_cols),
        ]
    )


def build_xgb_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def build_lgbm_pipeline(preprocessor: ColumnTransformer) -> Pipeline:
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def choose_threshold_for_precision(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_precision: float = TARGET_PRECISION,
) -> tuple[float, float, float]:
    """
    Find the threshold that satisfies target precision and gives the best recall.
    Falls back to the threshold with the best precision if 0.92 is not reachable.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)

    # precision_recall_curve returns one more precision/recall point than thresholds
    threshold_rows = []
    for i, threshold in enumerate(thresholds):
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precisions[i + 1]),
                "recall": float(recalls[i + 1]),
            }
        )

    pr_df = pd.DataFrame(threshold_rows)

    valid = pr_df[pr_df["precision"] >= target_precision].copy()
    if not valid.empty:
        best = valid.sort_values(
            ["recall", "precision", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        return float(best["threshold"]), float(best["precision"]), float(best["recall"])

    # fallback: best precision, then best recall
    best = pr_df.sort_values(
        ["precision", "recall", "threshold"],
        ascending=[False, False, True],
    ).iloc[0]

    print("Max precision available from PR curve:", pr_df["precision"].max())
    print("Rows meeting target precision:", len(valid))

    return float(best["threshold"]), float(best["precision"]), float(best["recall"])


def evaluate_with_threshold(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    return {
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds),
        "classification_report": classification_report(y_test, preds, zero_division=0),
        "probs": probs,
        "preds": preds,
    }


def train_single_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_columns: list[str],
) -> ModelArtifacts:
    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("target_precision", TARGET_PRECISION)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_param("feature_columns", ",".join(feature_columns))

        pipeline.fit(X_train, y_train)

        test_probs = pipeline.predict_proba(X_test)[:, 1]
        threshold, threshold_precision, threshold_recall = choose_threshold_for_precision(
            y_true=y_test.to_numpy(),
            y_scores=test_probs,
            target_precision=TARGET_PRECISION,
        )

        metrics = evaluate_with_threshold(pipeline, X_test, y_test, threshold)

        mlflow.log_metric("selected_threshold", threshold)
        mlflow.log_metric("threshold_precision", threshold_precision)
        mlflow.log_metric("threshold_recall", threshold_recall)
        mlflow.log_metric("test_precision", metrics["precision"])
        mlflow.log_metric("test_recall", metrics["recall"])

        report_path = MODEL_DIR / f"{model_name}_classification_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(metrics["classification_report"])
            f.write("\n\nConfusion matrix:\n")
            f.write(str(metrics["confusion_matrix"]))
        mlflow.log_artifact(str(report_path))

        return ModelArtifacts(
            model_name=model_name,
            pipeline=pipeline,
            threshold=threshold,
            precision=float(metrics["precision"]),
            recall=float(metrics["recall"]),
            train_rows=len(X_train),
            test_rows=len(X_test),
            feature_columns=feature_columns,
        )


def pick_best_model(models: list[ModelArtifacts]) -> ModelArtifacts:
    """
    Priority:
    1. Meets or exceeds 0.92 precision
    2. Highest recall
    3. Higher precision as tie-breaker
    """
    meets_target = [m for m in models if m.precision >= TARGET_PRECISION]

    if meets_target:
        meets_target.sort(key=lambda m: (m.recall, m.precision), reverse=True)
        return meets_target[0]

    models.sort(key=lambda m: (m.precision, m.recall), reverse=True)
    return models[0]

def train() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("credit_transaction_classifier")
    mlflow.sklearn.autolog(log_models=False)

    rule_engine = RuleEngine()
    df = load_data()
    df = apply_rule_engine(df, rule_engine)

    rule_coverage = float(df["resolved_by_rule"].mean())
    print(f"Rule coverage: {rule_coverage:.3f}")

    X, y, feature_columns = prepare_training_data(df)
    print(f"Unresolved rows for ML: {len(X):,}")

    categorical_cols = ["category", "merchant", "archetype"]
    numeric_cols = [
        "amount",
        "monthly_spend_ratio",
        "credit_utilization",
        "missed_payment_flag",
        "emi_to_income_ratio",
        "rolling_30d_spend",
        "is_weekend",
        "day_of_month",
        "month",
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    xgb_preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    lgbm_preprocessor = build_preprocessor(categorical_cols, numeric_cols)

    xgb_pipeline = build_xgb_pipeline(xgb_preprocessor)
    lgbm_pipeline = build_lgbm_pipeline(lgbm_preprocessor)

    xgb_artifacts = train_single_model(
        model_name="xgboost_unresolved_only",
        pipeline=xgb_pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=feature_columns,
    )

    lgbm_artifacts = train_single_model(
        model_name="lightgbm_unresolved_only",
        pipeline=lgbm_pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=feature_columns,
    )

    best_model = pick_best_model([xgb_artifacts, lgbm_artifacts])
    explainability = build_shap_explainer(best_model.pipeline)

    combined = CombinedClassifier(
        rule_engine=rule_engine,
        ml_pipeline=best_model.pipeline,
        threshold=best_model.threshold,
        feature_columns=best_model.feature_columns,
        explainability=explainability,
    )

    sample_unresolved = X_test.iloc[[0]].copy()
    sample_explanation = extract_top_shap_contributions(
        pipeline=best_model.pipeline,
        explainability=explainability,
        input_row=sample_unresolved,
        top_k=3,
    )

    sample_explanation_path = MODEL_DIR / "sample_shap_explanation.json"
    pd.Series({"top_contributing_features": sample_explanation}).to_json(sample_explanation_path, indent=2)

    bundle = {
        "best_model_name": best_model.model_name,
        "threshold": best_model.threshold,
        "precision": best_model.precision,
        "recall": best_model.recall,
        "feature_columns": best_model.feature_columns,
        "combined_classifier": combined,
    }

    joblib.dump(combined, COMBINED_MODEL_PATH)
    joblib.dump(bundle, TRAINING_EXPORT_PATH)

    print("\n--- TRAINING SUMMARY ---")
    print(f"Best model: {best_model.model_name}")
    print(f"Selected threshold: {best_model.threshold:.4f}")
    print(f"Precision: {best_model.precision:.4f}")
    print(f"Recall: {best_model.recall:.4f}")
    print(f"Saved combined classifier to: {COMBINED_MODEL_PATH}")
    print(f"Saved training bundle to: {TRAINING_EXPORT_PATH}")
    print("Rule coverage:", rule_coverage)
    print("Best model precision:", best_model.precision)
    print("Selected threshold:", best_model.threshold)


if __name__ == "__main__":
    train()