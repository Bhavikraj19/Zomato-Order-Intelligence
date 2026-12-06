
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN

from xgboost import XGBClassifier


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
print("CANCELLATION FIVE-FOLD MODEL COMPARISON")
print("=" * 65)

print("Training rows:", len(X))
print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)


# --------------------------------------------------
# 2. Preprocessing
# --------------------------------------------------

def make_preprocessor():

    return ColumnTransformer([
        (
            "numeric",
            SkPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            SkPipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore"
                ))
            ]),
            categorical_features
        )
    ])


# --------------------------------------------------
# 3. Define models
# --------------------------------------------------

positive_weight = (y == 0).sum() / (y == 1).sum()

models = {

    "Default Logistic Regression": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Balanced Logistic Regression": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "SMOTE Logistic Regression": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("sampler", SMOTE(random_state=42)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "ADASYN Logistic Regression": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("sampler", ADASYN(random_state=42)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest Balanced": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42
        ))
    ]),

    "XGBoost": ImbPipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        ))
    ])
}


# --------------------------------------------------
# 4. Same stratified folds for every model
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}

results = []

for name, model in models.items():

    print("\nRunning:", name)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    results.append({
        "model": name,
        "precision_mean": scores["test_precision"].mean(),
        "recall_mean": scores["test_recall"].mean(),
        "f1_mean": scores["test_f1"].mean(),
        "pr_auc_mean": scores["test_pr_auc"].mean(),
        "pr_auc_std": scores["test_pr_auc"].std(ddof=1),
        "roc_auc_mean": scores["test_roc_auc"].mean()
    })


# --------------------------------------------------
# 5. Compare results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="pr_auc_mean",
    ascending=False
)

print("\n" + "=" * 65)
print("FINAL FIVE-FOLD MODEL COMPARISON")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

# Save results
output_path = ROOT / "experiments" / "cancel_cv_comparison.csv"

output_path.parent.mkdir(exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

print("\nBEST MODEL BY MEAN PR-AUC:")
print(results_df.iloc[0]["model"])

print("\nCROSS-VALIDATION COMPLETED SUCCESSFULLY.")
