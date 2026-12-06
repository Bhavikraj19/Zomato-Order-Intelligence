
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Load datasets
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

TARGET = "cancelled"

# Intentionally leaky features
leaky_features = [
    "refund_issued",
    "delivery_time_min"
]

X_train = train[leaky_features]
y_train = train[TARGET]

X_test = test[leaky_features]
y_test = test[TARGET]

# Build pipeline
preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        leaky_features
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Train and evaluate
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

leaky_auc = roc_auc_score(y_test, probabilities)

print("=" * 60)
print("CANCELLATION DATA LEAKAGE DEMONSTRATION")
print("=" * 60)

print("\nFeatures used:")
print(leaky_features)

print("\nTest ROC-AUC:", round(leaky_auc, 4))

print("\nWHY THIS IS LEAKAGE:")
print("refund_issued is associated with a post-cancellation outcome.")
print("delivery_time_min is not an appropriate order-time input.")
print("These fields must be excluded from the real cancellation model.")

print("\nLEAKAGE DEMONSTRATION COMPLETED.")
