
"""
Final cancellation-risk classification model.

Trains Logistic Regression using training data only,
evaluates the selected threshold on test data,
and saves the final model and evaluation results.
"""

import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

RESULT_PATH = ROOT / "experiments" / "cancel_final_results.json"


print("=" * 70)
print("FINAL CANCELLATION-RISK MODEL")
print("=" * 70)


# ==================================================
# 2. CHECK REQUIRED FILES
# ==================================================

for file_path in [TRAIN_PATH, TEST_PATH, THRESHOLD_PATH]:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# ==================================================
# 3. LOAD DATA
# ==================================================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("\nDATA LOADED")

print("Training rows:", len(train))
print("Testing rows:", len(test))


if "cancelled" not in train.columns:
    raise ValueError(
        "The cancelled column is missing from training data."
    )

if "cancelled" not in test.columns:
    raise ValueError(
        "The cancelled column is missing from test data."
    )


# ==================================================
# 4. SEPARATE FEATURES AND TARGET
# ==================================================

excluded_columns = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X_train = train.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

X_test = test.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

y_train = train["cancelled"].astype(int)
y_test = test["cancelled"].astype(int)


# Keep exactly the training feature columns and order.
X_test = X_test.reindex(
    columns=X_train.columns
)

print("\nFEATURE INFORMATION")

print("Training features:", X_train.shape[1])
print("Testing features:", X_test.shape[1])

print("Training cancellations:", int(y_train.sum()))
print("Testing cancellations:", int(y_test.sum()))

print(
    "Training cancellation rate:",
    round(float(y_train.mean()), 4)
)

print(
    "Testing cancellation rate:",
    round(float(y_test.mean()), 4)
)


# ==================================================
# 5. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# ==================================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

print("\nNUMERIC FEATURES")
print(numeric_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)

if not numeric_features and not categorical_features:
    raise ValueError(
        "No usable features were found."
    )


# ==================================================
# 6. CREATE PREPROCESSING PIPELINES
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
# 7. CREATE FINAL LOGISTIC REGRESSION PIPELINE
# ==================================================

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

final_pipeline = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "classifier",
        logistic_model
    )
])


# ==================================================
# 8. TRAIN FINAL MODEL
# ==================================================

print("\n" + "=" * 70)
print("TRAINING FINAL LOGISTIC REGRESSION MODEL")
print("=" * 70)

final_pipeline.fit(
    X_train,
    y_train
)

print("Final model training completed successfully.")


# ==================================================
# 9. LOAD SELECTED THRESHOLD
# ==================================================

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:

    threshold_data = json.load(file)


def find_threshold(data):
    """
    Find the selected threshold in the saved JSON file.
    """

    possible_keys = [
        "best_threshold",
        "optimal_threshold",
        "selected_threshold",
        "threshold"
    ]

    if isinstance(data, dict):

        for key in possible_keys:

            if key in data:

                value = data[key]

                if isinstance(value, (int, float)):
                    return float(value)

        for value in data.values():

            result = find_threshold(value)

            if result is not None:
                return result

    return None


selected_threshold = find_threshold(threshold_data)

if selected_threshold is None:
    raise ValueError(
        "Could not find the selected threshold in "
        "models/cancel_threshold.json. "
        "Check the JSON file structure."
    )

if not 0 < selected_threshold < 1:
    raise ValueError(
        f"Invalid threshold value: {selected_threshold}"
    )

print("\nSELECTED THRESHOLD")
print("Threshold:", selected_threshold)


# ==================================================
# 10. PREDICT TEST PROBABILITIES
# ==================================================

print("\nGenerating test probabilities...")

test_probabilities = final_pipeline.predict_proba(
    X_test
)[:, 1]

if not np.all(np.isfinite(test_probabilities)):
    raise ValueError(
        "Invalid probabilities were generated."
    )

print("Test probability generation completed.")


# ==================================================
# 11. EVALUATION FUNCTION
# ==================================================

FN_COST = 120
FP_COST = 15


def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    total_cost = (
        FN_COST * fn +
        FP_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },
        "total_cost_inr": int(total_cost),
        "cost_per_1000_orders_inr": float(cost_per_1000)
    }


# ==================================================
# 12. EVALUATE SELECTED THRESHOLD AND 0.50
# ==================================================

print("\n" + "=" * 70)
print("TEST SET EVALUATION")
print("=" * 70)

selected_results = evaluate_threshold(
    y_test,
    test_probabilities,
    selected_threshold
)

default_results = evaluate_threshold(
    y_test,
    test_probabilities,
    0.50
)


def print_results(name, results):

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    print("Threshold:", results["threshold"])

    print("Accuracy:", round(results["accuracy"], 4))
    print("Precision:", round(results["precision"], 4))
    print("Recall:", round(results["recall"], 4))
    print("F1 Score:", round(results["f1"], 4))

    print("PR-AUC:", round(results["pr_auc"], 4))
    print("ROC-AUC:", round(results["roc_auc"], 4))

    print("\nConfusion Matrix:")

    print(
        np.array([
            [
                results["confusion_matrix"]["tn"],
                results["confusion_matrix"]["fp"]
            ],
            [
                results["confusion_matrix"]["fn"],
                results["confusion_matrix"]["tp"]
            ]
        ])
    )

    print(
        "Total cost (INR):",
        results["total_cost_inr"]
    )

    print(
        "Cost per 1000 orders (INR):",
        round(
            results["cost_per_1000_orders_inr"],
            2
        )
    )


print_results(
    "SELECTED THRESHOLD TEST RESULTS",
    selected_results
)

print_results(
    "DEFAULT 0.50 THRESHOLD TEST RESULTS",
    default_results
)


# ==================================================
# 13. COMPARE THRESHOLDS
# ==================================================

cost_savings = (
    default_results["cost_per_1000_orders_inr"]
    -
    selected_results["cost_per_1000_orders_inr"]
)

print("\n" + "=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(
    "Selected threshold:",
    selected_threshold
)

print(
    "Selected threshold cost per 1000:",
    round(
        selected_results["cost_per_1000_orders_inr"],
        2
    )
)

print(
    "Default threshold cost per 1000:",
    round(
        default_results["cost_per_1000_orders_inr"],
        2
    )
)

print(
    "Cost savings per 1000 orders:",
    round(cost_savings, 2)
)


# ==================================================
# 14. SAVE FINAL PIPELINE
# ==================================================

print("\n" + "=" * 70)
print("SAVING FINAL MODEL")
print("=" * 70)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    final_pipeline,
    MODEL_PATH
)

model_size_mb = (
    MODEL_PATH.stat().st_size / (1024 * 1024)
)

sha256_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("Model saved:", MODEL_PATH.relative_to(ROOT))

print(
    "Model size (MB):",
    round(model_size_mb, 4)
)

print("SHA256:", sha256_hash)

if model_size_mb >= 25:
    raise ValueError(
        "Final cancellation model exceeds the 25 MB limit."
    )

print("Model size requirement PASSED.")


# ==================================================
# 15. RELOAD MODEL AND VERIFY PREDICTIONS
# ==================================================

print("\nVerifying saved model...")

loaded_pipeline = joblib.load(
    MODEL_PATH
)

reloaded_probabilities = loaded_pipeline.predict_proba(
    X_test
)[:, 1]

reload_error = float(
    np.max(
        np.abs(
            test_probabilities - reloaded_probabilities
        )
    )
)

print(
    "Maximum reload prediction difference:",
    reload_error
)

assert reload_error < 1e-10, (
    "Reloaded model predictions do not match."
)

print("Model reload verification PASSED.")


# ==================================================
# 16. SAVE FINAL RESULTS
# ==================================================

RESULT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

final_results = {
    "model": "Logistic Regression",
    "positive_class": 1,
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "training_cancelled": int(y_train.sum()),
    "test_cancelled": int(y_test.sum()),
    "selected_threshold": selected_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "selected_threshold_test_results": selected_results,
    "default_threshold_test_results": default_results,
    "cost_savings_per_1000_orders_inr": float(cost_savings),
    "model_path": "models/cancel_pipeline.joblib",
    "model_size_mb": float(model_size_mb),
    "model_sha256": sha256_hash,
    "reload_max_probability_difference": reload_error,
    "reload_verification": "PASSED"
}

with open(
    RESULT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_results,
        file,
        indent=4
    )

print("\n" + "=" * 70)
print("FINAL CANCELLATION MODEL COMPLETED")
print("=" * 70)

print("\nSaved files:")

print("models/cancel_pipeline.joblib")
print("experiments/cancel_final_results.json")

print("\nAll verification checks passed.")
