
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Load training data only
# --------------------------------------------------

train = pd.read_csv(ROOT / "data" / "train.csv")

TARGET = "cancelled"

excluded = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X = train.drop(columns=excluded)
y = train[TARGET]

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("=" * 65)
print("CANCELLATION THRESHOLD OPTIMIZATION")
print("=" * 65)

print("Training rows:", len(X))


# --------------------------------------------------
# 2. Build preprocessing and model
# --------------------------------------------------

preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numeric_features
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical_features
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])


# --------------------------------------------------
# 3. Generate out-of-fold probabilities
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating out-of-fold probabilities...")

oof_probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

print("OOF probabilities generated:", len(oof_probabilities))


# --------------------------------------------------
# 4. Search thresholds
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

FN_COST = 120
FP_COST = 15

results = []

for threshold in thresholds:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    cost_per_1000 = total_cost / len(y) * 1000

    results.append({
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "total_cost_inr": int(total_cost),
        "cost_per_1000_inr": float(cost_per_1000)
    })

results_df = pd.DataFrame(results)


# --------------------------------------------------
# 5. Find minimum-cost threshold
# --------------------------------------------------

best_index = results_df["total_cost_inr"].idxmin()

best_result = results_df.loc[best_index]

best_threshold = float(best_result["threshold"])

print("\nBEST THRESHOLD")
print(best_result.to_string())

print("\nBEST THRESHOLD:", best_threshold)
print(
    "Minimum estimated cost per 1000 orders: INR",
    round(best_result["cost_per_1000_inr"], 2)
)


# --------------------------------------------------
# 6. Compare with default threshold 0.50
# --------------------------------------------------

default_result = results_df.loc[
    results_df["threshold"] == 0.50
].iloc[0]

print("\nDEFAULT THRESHOLD (0.50)")
print(default_result.to_string())

print("\nCOST COMPARISON")
print(
    "Default threshold cost per 1000:",
    round(default_result["cost_per_1000_inr"], 2)
)

print(
    "Optimized threshold cost per 1000:",
    round(best_result["cost_per_1000_inr"], 2)
)


# --------------------------------------------------
# 7. Save threshold results
# --------------------------------------------------

output_dir = ROOT / "experiments"
output_dir.mkdir(exist_ok=True)

results_df.to_csv(
    output_dir / "cancel_threshold_results.csv",
    index=False
)

models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)

threshold_data = {
    "model": "Default Logistic Regression",
    "threshold": best_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "cost_per_1000_orders_inr": float(
        best_result["cost_per_1000_inr"]
    ),
    "method": "5-fold out-of-fold predictions on training data only"
}

with open(
    models_dir / "cancel_threshold.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(threshold_data, file, indent=4)

print("\nThreshold saved to models/cancel_threshold.json")
print("Threshold results saved to experiments/cancel_threshold_results.csv")

print("\nTHRESHOLD OPTIMIZATION COMPLETED SUCCESSFULLY.")
