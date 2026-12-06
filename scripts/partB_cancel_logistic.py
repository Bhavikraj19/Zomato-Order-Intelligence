
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

TARGET = "cancelled"

# Exclude leakage and identifier columns
excluded = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

features = [col for col in train.columns if col not in excluded]

X_train = train[features]
y_train = train[TARGET]

X_test = test[features]
y_test = test[TARGET]

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("=" * 65)
print("CANCELLATION LOGISTIC REGRESSION")
print("=" * 65)

print("\nFeatures used:")
print(features)


# --------------------------------------------------
# 2. Build preprocessing pipeline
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
            ("onehot", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]),
        categorical_features
    )
])


# --------------------------------------------------
# 3. Evaluation function
# --------------------------------------------------

def evaluate_model(name, model, X_test, y_test):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    return probabilities


# --------------------------------------------------
# 4. Default Logistic Regression
# --------------------------------------------------

default_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

default_model.fit(X_train, y_train)

default_probabilities = evaluate_model(
    "DEFAULT LOGISTIC REGRESSION",
    default_model,
    X_test,
    y_test
)


# --------------------------------------------------
# 5. Balanced Logistic Regression
# --------------------------------------------------

balanced_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

balanced_model.fit(X_train, y_train)

balanced_probabilities = evaluate_model(
    "BALANCED LOGISTIC REGRESSION",
    balanced_model,
    X_test,
    y_test
)


# --------------------------------------------------
# 6. Compare probabilities and predictions
# --------------------------------------------------

comparison = pd.DataFrame({
    "actual_cancelled": y_test.iloc[:5].values,
    "default_probability": default_probabilities[:5],
    "default_prediction": (
        default_probabilities[:5] >= 0.5
    ).astype(int),
    "balanced_probability": balanced_probabilities[:5],
    "balanced_prediction": (
        balanced_probabilities[:5] >= 0.5
    ).astype(int)
})

print("\nFIRST FIVE TEST ORDERS")
print(comparison.to_string(index=False))


# --------------------------------------------------
# 7. Manual metric verification
# --------------------------------------------------

for name, model in [
    ("Default", default_model),
    ("Balanced", balanced_model)
]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    manual_precision = tp / (tp + fp) if tp + fp else 0
    manual_recall = tp / (tp + fn) if tp + fn else 0

    print(f"\n{name} manual metric verification:")
    print("Manual precision:", round(manual_precision, 6))
    print("Manual recall:", round(manual_recall, 6))

print("\nLOGISTIC REGRESSION EXPERIMENTS COMPLETED.")
