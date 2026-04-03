from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


@dataclass
class ExplainabilityArtifacts:
    explainer: Any
    transformed_feature_names: list[str]


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    return [str(name) for name in feature_names]


def build_shap_explainer(pipeline: Pipeline) -> ExplainabilityArtifacts:
    model = pipeline.named_steps["model"]
    explainer = shap.Explainer(model)
    transformed_feature_names = get_transformed_feature_names(pipeline)

    return ExplainabilityArtifacts(
        explainer=explainer,
        transformed_feature_names=transformed_feature_names,
    )


def prettify_shap_feature_name(feature_name: str) -> str:
    feature_name = feature_name.replace("categorical__", "")
    feature_name = feature_name.replace("numeric__", "")

    if feature_name.startswith("merchant_"):
        return f"merchant = {feature_name.replace('merchant_', '')}"
    if feature_name.startswith("category_"):
        return f"category = {feature_name.replace('category_', '')}"
    if feature_name.startswith("archetype_"):
        return f"archetype = {feature_name.replace('archetype_', '')}"

    return feature_name


def _serialize_feature_value(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def extract_top_shap_contributions(
    pipeline: Pipeline,
    explainability: ExplainabilityArtifacts,
    input_row: pd.DataFrame,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    preprocessor = pipeline.named_steps["preprocessor"]

    transformed = preprocessor.transform(input_row)
    transformed_df = pd.DataFrame(
        transformed.toarray() if hasattr(transformed, "toarray") else transformed,
        columns=explainability.transformed_feature_names,
    )

    shap_values = explainability.explainer(transformed_df)
    values = shap_values.values

    if values.ndim == 3:
        row_vals = values[0, :, 1]
    elif values.ndim == 2:
        row_vals = values[0]
    else:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

    row_features = transformed_df.iloc[0]

    contribs = []
    for feature_name, shap_val in zip(transformed_df.columns, row_vals):
        shap_val = float(shap_val)
        direction = (
            "pushes_toward_essential"
            if shap_val >= 0
            else "pushes_toward_non_essential"
        )

        contribs.append(
            {
                "feature": feature_name,
                "display_feature": prettify_shap_feature_name(feature_name),
                "feature_value": _serialize_feature_value(row_features[feature_name]),
                "shap_value": round(shap_val, 6),
                "abs_shap_value": round(abs(shap_val), 6),
                "direction": direction,
            }
        )

    contribs.sort(key=lambda x: x["abs_shap_value"], reverse=True)
    return contribs[:top_k]