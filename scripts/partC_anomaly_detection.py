
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ORDERS_PATH = ROOT / "data" / "orders_cleaned.csv"
TRUTH_PATH = ROOT / "data" / "anomaly_truth.csv"

EXPERIMENTS_DIR = ROOT / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ISOLATION_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

RANDOM_STATE = 42


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def evaluate_method(method_name, y_true, y_pred):

    return {
        "Method": method_name,
        "Flagged_Count": int(np.sum(y_pred)),
        "True_Positives": int(np.sum((y_true == 1) & (y_pred == 1))),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("PART C - TASK 3: ANOMALY DETECTION")
print("=" * 70)

orders = pd.read_csv(ORDERS_PATH)
truth = pd.read_csv(TRUTH_PATH)

print("\nORDERS LOADED:", len(orders))
print("KNOWN ANOMALY IDS:", len(truth))


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

required_columns = [
    "order_id",
    "order_value_inr",
    *ISOLATION_FEATURES,
]

missing_columns = [
    col for col in required_columns
    if col not in orders.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in orders dataset: {missing_columns}"
    )

if "order_id" not in truth.columns:
    raise ValueError(
        "anomaly_truth.csv must contain order_id."
    )

if orders["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs found in cleaned orders.")

if truth["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs found in anomaly truth.")

truth_ids = set(truth["order_id"])
order_ids = set(orders["order_id"])

missing_truth_ids = truth_ids - order_ids

print("Truth IDs not found in cleaned orders:", len(missing_truth_ids))

if missing_truth_ids:
    raise ValueError(
        "Some known anomaly IDs are missing from orders_cleaned.csv. "
        "Check the cleaned dataset before evaluation."
    )

# Label each cleaned order using anomaly_truth.csv
y_true = orders["order_id"].isin(truth_ids).astype(int).to_numpy()

print("Actual anomalies in cleaned orders:", int(y_true.sum()))
print("Normal orders:", int(len(y_true) - y_true.sum()))


# --------------------------------------------------
# METHOD A: Z-SCORE
# --------------------------------------------------

print("\n" + "-" * 70)
print("METHOD A: Z-SCORE")
print("-" * 70)

values = orders["order_value_inr"].astype(float)

mean_value = values.mean()
std_value = values.std(ddof=0)

if std_value == 0:
    raise ValueError("Standard deviation of order value is zero.")

z_scores = (values - mean_value) / std_value

z_predictions = (z_scores.abs() > 3).astype(int).to_numpy()

print(f"Mean order value: {mean_value:.4f}")
print(f"Standard deviation: {std_value:.4f}")
print("Flagged orders:", int(z_predictions.sum()))


# --------------------------------------------------
# METHOD B: IQR RULE
# --------------------------------------------------

print("\n" + "-" * 70)
print("METHOD B: INTERQUARTILE RANGE")
print("-" * 70)

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

iqr_predictions = (
    (values < lower_bound) |
    (values > upper_bound)
).astype(int).to_numpy()

print(f"Q1: {q1:.4f}")
print(f"Q3: {q3:.4f}")
print(f"IQR: {iqr:.4f}")
print(f"Lower bound: {lower_bound:.4f}")
print(f"Upper bound: {upper_bound:.4f}")
print("Flagged orders:", int(iqr_predictions.sum()))


# --------------------------------------------------
# METHOD C: ISOLATION FOREST
# --------------------------------------------------

print("\n" + "-" * 70)
print("METHOD C: ISOLATION FOREST")
print("-" * 70)

X = orders[ISOLATION_FEATURES].copy()

# Convert all five features to numeric
for column in ISOLATION_FEATURES:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

print("\nMissing values before imputation:")
print(X.isnull().sum().to_string())

# Median imputation
imputer = SimpleImputer(strategy="median")

X_imputed = imputer.fit_transform(X)

print("\nMissing values after imputation:", int(np.isnan(X_imputed).sum()))

isolation_forest = IsolationForest(
    n_estimators=100,
    contamination=0.01,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

isolation_predictions = (
    isolation_forest.fit_predict(X_imputed) == -1
).astype(int)

print(
    "Isolation Forest flagged orders:",
    int(isolation_predictions.sum())
)


# --------------------------------------------------
# EVALUATE ALL THREE METHODS
# --------------------------------------------------

print("\n" + "=" * 70)
print("ANOMALY DETECTION EVALUATION")
print("=" * 70)

results = [
    evaluate_method(
        "Z-Score",
        y_true,
        z_predictions
    ),
    evaluate_method(
        "IQR",
        y_true,
        iqr_predictions
    ),
    evaluate_method(
        "Isolation Forest (0.01)",
        y_true,
        isolation_predictions
    ),
]

results_df = pd.DataFrame(results)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format,
        }
    )
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

metrics_path = (
    EXPERIMENTS_DIR / "partC_anomaly_detection_metrics.csv"
)

results_df.to_csv(metrics_path, index=False)

predictions_df = pd.DataFrame({
    "order_id": orders["order_id"],
    "actual_anomaly": y_true,
    "z_score_flag": z_predictions,
    "iqr_flag": iqr_predictions,
    "isolation_forest_flag": isolation_predictions,
})

predictions_path = (
    EXPERIMENTS_DIR / "partC_anomaly_detection_predictions.csv"
)

predictions_df.to_csv(predictions_path, index=False)

print("\nFILES SAVED:")
print(metrics_path)
print(predictions_path)

print("\nTASK 3 COMPUTATION COMPLETED.")
