"""Shared scikit-learn preprocessing builders for Spotter.ai models."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_MODEL_FEATURES,
    LINEAR_NUMERIC_FEATURES,
    NUMERIC_MODEL_FEATURES,
)


def build_tabular_preprocessor(
    scale_numeric: bool = False,
    include_city_names: bool = False,
    include_quote_signal: bool = False,
    dense_output: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer aligned with `FreightFeatureEngineer` output."""
    num_cols = list(NUMERIC_MODEL_FEATURES)
    if include_quote_signal:
        num_cols.append("quote_signal")

    cat_cols = list(CATEGORICAL_MODEL_FEATURES)
    if include_city_names:
        cat_cols = ["pickup", "delivery"] + cat_cols

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5 if include_city_names else None,
                sparse_output=not dense_output,
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(num_steps), num_cols),
            ("categorical", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def build_linear_rpm_preprocessor() -> ColumnTransformer:
    """Build a compact scaled preprocessor for the linear RPM trend/base stage."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", num_pipe, list(LINEAR_NUMERIC_FEATURES)),
            ("categorical", cat_pipe, list(CATEGORICAL_MODEL_FEATURES)),
        ],
        remainder="drop",
    )
