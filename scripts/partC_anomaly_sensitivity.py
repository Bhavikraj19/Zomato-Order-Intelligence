
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ORDERS_PATH = ROOT / "data" / "orders_cleaned.csv"
TRUTH_PATH = ROOT / "data" / "anomaly_truth.csv"

EXPERIMENTS_DIR = ROOT / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

CONTAMINATION_LEVELS = [0.005, 0.01, 0.02]

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("PART C - TASK 4: ISOLATION FOREST SENSITIVITY")
print("=" * 70)

orders = pd.read_csv(ORDERS_PATH)
truth = pd.read_csv(TRUTH_PATH)

truth_ids = set(truth["order_id"])

y_true = orders["order_id"].isin(truth_ids).astype(int).to_numpy()

print("\nOrders:", len(orders))
print("Actual anomalies:", int(y_true.sum()))


# --------------------------------------------------
# MEDIAN IMPUTATION
# --------------------------------------------------

X = orders[FEATURES].copy()

for column in FEATURES:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

print("Missing values after imputation:", int(np.isnan(X_imputed).sum()))


# --------------------------------------------------
# SENSITIVITY EXPERIMENTS
# --------------------------------------------------

results = []
prediction_results = pd.DataFrame({
    "order_id": orders["order_id"],
    "actual_anomaly": y_true,
})

print("\nRUNNING ISOLATION FOREST EXPERIMENTS")

for contamination in CONTAMINATION_LEVELS:

    print(f"\nContamination: {contamination}")

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    predictions = (
        model.fit_predict(X_imputed) == -1
    ).astype(int)

    flagged = int(predictions.sum())
    true_positives = int(
        np.sum((y_true == 1) & (predictions == 1))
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

    results.append({
        "Contamination": contamination,
        "Flagged_Count": flagged,
        "True_Positives": true_positives,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    })

    prediction_results[
        f"isolation_forest_{contamination}"
    ] = predictions

    print("Flagged:", flagged)
    print("True positives:", true_positives)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("SENSITIVITY ANALYSIS RESULTS")
print("=" * 70)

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
    EXPERIMENTS_DIR / "partC_anomaly_sensitivity.csv"
)

predictions_path = (
    EXPERIMENTS_DIR / "partC_anomaly_sensitivity_predictions.csv"
)

results_df.to_csv(metrics_path, index=False)
prediction_results.to_csv(predictions_path, index=False)

print("\nFILES SAVED:")
print(metrics_path)
print(predictions_path)

print("\nTASK 4 SENSITIVITY COMPUTATION COMPLETED.")
