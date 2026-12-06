
"""
SHAP explainability for the Zomato cancellation-risk model.

Trains an XGBoost classifier using training data only,
calculates SHAP values, verifies model explanations,
and saves global and individual feature importance.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import shap

from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]


# ==================================================
# 1. LOAD TRAINING DATA
# ==================================================

print("=" * 65)
print("CANCELLATION MODEL - SHAP EXPLAINABILITY")
print("=" * 65)

train_path = ROOT / "data" / "train.csv"

if not train_path.exists():
    raise FileNotFoundError(
        f"Training file not found: {train_path}"
    )

train = pd.read_csv(train_path)

print("\nTraining data loaded.")
print("Original training rows:", len(train))


# ==================================================
# 2. REMOVE TARGET AND LEAKAGE COLUMNS
# ==================================================

target = "cancelled"

if target not in train.columns:
    raise ValueError(
        "The 'cancelled' column is missing from training data."
    )

excluded = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X = train.drop(
    columns=excluded,
    errors="ignore"
).copy()

y = train[target].astype(int)

if y.nunique() != 2:
    raise ValueError(
        "The target must contain both classes: 0 and 1."
    )

positive_count = int((y == 1).sum())
negative_count = int((y == 0).sum())

if positive_count == 0:
    raise ValueError(
        "No positive cancellation examples found."
    )

print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("Cancelled orders:", positive_count)
print("Non-cancelled orders:", negative_count)


# ==================================================
# 3. FEATURE ENGINEERING
# ==================================================

if "order_ts" in X.columns:

    X["order_ts"] = pd.to_datetime(
        X["order_ts"],
        errors="coerce"
    )

    X["order_hour"] = X["order_ts"].dt.hour

    X["order_dayofweek"] = (
        X["order_ts"].dt.day_of_week
    )

    X["order_month"] = X["order_ts"].dt.month

    X = X.drop(
        columns=["order_ts"]
    )

print("\nTimestamp feature engineering completed.")


# ==================================================
# 4. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# ==================================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

print("\nNumeric features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

if not numeric_features and not categorical_features:
    raise ValueError(
        "No usable features found in the training data."
    )


# ==================================================
# 5. PREPROCESSING
# ==================================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "onehot",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    )
])

transformers = []

if numeric_features:
    transformers.append(
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        )
    )

if categorical_features:
    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ==================================================
# 6. TRANSFORM TRAINING DATA
# ==================================================

print("\nFitting preprocessing...")

X_transformed = preprocessor.fit_transform(X)

if sparse.issparse(X_transformed):
    X_transformed = X_transformed.tocsr()

feature_names = np.asarray(
    preprocessor.get_feature_names_out(),
    dtype=str
)

print("Preprocessing completed.")

print(
    "Transformed feature count:",
    len(feature_names)
)

if X_transformed.shape[1] != len(feature_names):
    raise ValueError(
        "Feature count does not match transformed data."
    )


# ==================================================
# 7. TRAIN XGBOOST MODEL
# ==================================================

scale_pos_weight = (
    negative_count / positive_count
)

print("\nScale positive weight:", scale_pos_weight)

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

print("\nTraining XGBoost...")

model.fit(
    X_transformed,
    y
)

print("XGBoost training completed successfully.")


# ==================================================
# 8. GET CANCELLATION PROBABILITIES
# ==================================================

probabilities = model.predict_proba(
    X_transformed
)[:, 1]

if not np.all(np.isfinite(probabilities)):
    raise ValueError(
        "Model produced invalid cancellation probabilities."
    )

print("\nProbability calculation completed.")


# ==================================================
# 9. SELECT HIGH, MEDIAN AND LOW RISK EXAMPLES
# ==================================================

high_idx = int(np.argmax(probabilities))

low_idx = int(np.argmin(probabilities))

median_probability = float(
    np.median(probabilities)
)

median_idx = int(
    np.argmin(
        np.abs(
            probabilities - median_probability
        )
    )
)

example_indices = [
    high_idx,
    median_idx,
    low_idx
]

example_labels = {
    high_idx: "High risk",
    median_idx: "Median risk",
    low_idx: "Low risk"
}

print("\nEXAMPLE ORDER PROBABILITIES")

for idx in example_indices:

    print(
        example_labels[idx],
        "| Row:",
        idx,
        "| Cancellation probability:",
        round(float(probabilities[idx]), 4),
        "| Actual:",
        int(y.iloc[idx])
    )


# ==================================================
# 10. SELECT DATA FOR SHAP ANALYSIS
# ==================================================

rng = np.random.default_rng(42)

global_indices = rng.choice(
    len(X),
    size=min(500, len(X)),
    replace=False
)

selected_indices = np.unique(
    np.concatenate([
        global_indices,
        np.array(example_indices)
    ])
)

X_selected = X_transformed[selected_indices]

print("\nRows selected for SHAP:", len(selected_indices))


# ==================================================
# 11. CALCULATE SHAP VALUES
# ==================================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_output = explainer.shap_values(
    X_selected
)

if isinstance(shap_output, list):

    if len(shap_output) == 2:
        shap_values = np.asarray(shap_output[1])
    else:
        shap_values = np.asarray(shap_output[0])

else:

    shap_values = np.asarray(shap_output)

    if (
        shap_values.ndim == 3
        and shap_values.shape[-1] == 2
    ):
        shap_values = shap_values[:, :, 1]

    elif (
        shap_values.ndim == 3
        and shap_values.shape[0] == 2
    ):
        shap_values = shap_values[1, :, :]

if shap_values.ndim != 2:
    raise ValueError(
        f"Unexpected SHAP dimensions: {shap_values.shape}"
    )

if shap_values.shape[1] != len(feature_names):
    raise ValueError(
        "SHAP feature count does not match feature names. "
        f"SHAP shape: {shap_values.shape}, "
        f"features: {len(feature_names)}"
    )

if not np.all(np.isfinite(shap_values)):
    raise ValueError(
        "SHAP produced invalid values."
    )

print("SHAP calculation completed.")


# ==================================================
# 12. GET BASE VALUE
# ==================================================

base_value = explainer.expected_value

base_value = np.asarray(
    base_value
).reshape(-1)

base_value = float(base_value[-1])

print("SHAP base value:", base_value)


# ==================================================
# 13. VERIFY SHAP ADDITIVITY
# ==================================================

print("\nSHAP ADDITIVITY CHECK")

raw_margin = model.predict(
    X_selected,
    output_margin=True
)

raw_margin = np.asarray(
    raw_margin
).reshape(-1)

reconstructed_margin = (
    base_value + np.sum(
        shap_values,
        axis=1
    )
)

max_error = float(
    np.max(
        np.abs(
            raw_margin - reconstructed_margin
        )
    )
)

print(
    "Maximum absolute error:",
    max_error
)

assert max_error < 1e-4, (
    "SHAP additivity verification failed."
)

print("SHAP additivity verification PASSED.")


# ==================================================
# 14. VERIFY PROBABILITY CONSISTENCY
# ==================================================

print("\nPROBABILITY CONSISTENCY CHECK")

predicted_probabilities = model.predict_proba(
    X_selected
)[:, 1]

# Convert raw model margins into probabilities.
# Clipping prevents numerical overflow.

safe_margin = np.clip(
    raw_margin,
    -700,
    700
)

margin_probabilities = 1.0 / (
    1.0 + np.exp(-safe_margin)
)

probability_error = float(
    np.max(
        np.abs(
            predicted_probabilities - margin_probabilities
        )
    )
)

print(
    "Maximum probability consistency error:",
    probability_error
)

assert probability_error < 1e-4, (
    "Probability consistency verification failed."
)

print(
    "Probability consistency verification PASSED."
)


# ==================================================
# 15. GLOBAL TOP 5 IMPORTANT FEATURES
# ==================================================

global_importance = np.mean(
    np.abs(shap_values),
    axis=0
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": global_importance
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

top5 = importance_df.head(5)

print("\n" + "=" * 65)
print("TOP 5 GLOBAL FEATURES")
print("=" * 65)

print(
    top5.to_string(index=False)
)


# ==================================================
# 16. EXPLAIN HIGH, MEDIAN AND LOW RISK ORDERS
# ==================================================

example_rows = []

for original_idx in example_indices:

    positions = np.where(
        selected_indices == original_idx
    )[0]

    if len(positions) == 0:
        raise ValueError(
            "Example row was not found in selected SHAP rows."
        )

    position = int(positions[0])

    values = shap_values[position]

    top_indices = np.argsort(
        np.abs(values)
    )[::-1][:3]

    full_margin = float(
        base_value + np.sum(values)
    )

    print("\n" + "=" * 65)

    print(
        example_labels[original_idx]
    )

    print(
        "Training row:",
        original_idx
    )

    print(
        "Cancellation probability:",
        round(float(probabilities[original_idx]), 4)
    )

    print(
        "Actual cancelled:",
        int(y.iloc[original_idx])
    )

    print(
        "Base value:",
        round(base_value, 6)
    )

    print(
        "Raw model margin:",
        round(full_margin, 6)
    )

    print("\nTop 3 SHAP contributions:")

    for feature_idx in top_indices:

        feature = str(
            feature_names[feature_idx]
        )

        contribution = float(
            values[feature_idx]
        )

        print(
            feature,
            "| SHAP contribution:",
            round(contribution, 6)
        )

        example_rows.append({
            "example": example_labels[original_idx],
            "training_row_index": original_idx,
            "cancellation_probability": float(
                probabilities[original_idx]
            ),
            "actual_cancelled": int(
                y.iloc[original_idx]
            ),
            "base_value": base_value,
            "feature": feature,
            "shap_contribution": contribution,
            "full_raw_margin": full_margin,
            "additivity_error": abs(
                full_margin - float(raw_margin[position])
            )
        })


# ==================================================
# 17. SAVE SHAP RESULTS
# ==================================================

output_dir = ROOT / "experiments"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

importance_path = (
    output_dir / "cancel_shap_global.csv"
)

examples_path = (
    output_dir / "cancel_shap_examples.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

pd.DataFrame(example_rows).to_csv(
    examples_path,
    index=False
)

print("\n" + "=" * 65)
print("SHAP RESULTS SAVED")
print("=" * 65)

print("experiments/cancel_shap_global.csv")
print("experiments/cancel_shap_examples.csv")

print("\nSHAP EXPLAINABILITY COMPLETED SUCCESSFULLY.")
