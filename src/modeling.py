
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from src.features import build_features


# Numerical columns used by the ETA model
NUMERIC_FEATURES = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "rating",
    "avg_prep_min",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_count",
    "is_rain",
    "distance_rain_interaction"
]


# Categorical columns used by the ETA model
CATEGORICAL_FEATURES = [
    "city",
    "items",
    "weather",
    "payment_mode",
    "promo_used",
    "cuisine",
    "price_tier",
    "distance_band"
]


def build_eta_preprocessor(model_family="linear"):
    """
    Build preprocessing steps for ETA prediction.

    linear:
        - Removes redundant is_rain feature.
        - One-hot encoding with drop='first'.

    tree:
        - Keeps all numerical features.
        - Uses full one-hot encoding.
    """

    if model_family not in ["linear", "tree"]:
        raise ValueError(
            "model_family must be either 'linear' or 'tree'"
        )

    # Copy numerical features so the original list is unchanged
    numeric_features = NUMERIC_FEATURES.copy()

    # Remove redundant feature only for linear models
    if model_family == "linear":
        numeric_features.remove("is_rain")

    # Numerical preprocessing
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # One-hot encoding configuration
    if model_family == "linear":
        encoder = OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        )
    else:
        encoder = OneHotEncoder(
            handle_unknown="ignore"
        )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder)
        ]
    )

    # Combine numerical and categorical preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor


def make_eta_pipeline(model, freq_counts, model_family="linear"):
    """
    Create the complete ETA prediction pipeline.

    Pipeline order:
    1. Feature engineering
    2. Missing-value handling
    3. Numerical scaling
    4. Categorical encoding
    5. Machine-learning model
    """

    feature_step = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False
    )

    preprocessor = build_eta_preprocessor(model_family)

    eta_pipeline = Pipeline(
        steps=[
            ("features", feature_step),
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return eta_pipeline
