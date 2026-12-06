
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score, roc_auc_score


# --------------------------------------------------
# 1. Load training and test data
# --------------------------------------------------

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

TARGET = "cancelled"

excluded = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X_train = train.drop(columns=excluded)
y_train = train[TARGET]

X_test = test.drop(columns=excluded)
y_test = test[TARGET]

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()


# --------------------------------------------------
# 2. Preprocessing
# --------------------------------------------------

def make_preprocessor():
    return ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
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


# --------------------------------------------------
# 3. Gini impurity calculation
# --------------------------------------------------

def calculate_gini(labels):

    counts = np.bincount(
        np.asarray(labels, dtype=int),
        minlength=2
    )

    probabilities = counts / counts.sum()

    return 1 - np.sum(probabilities ** 2)


root_gini = calculate_gini(y_train)

print("=" * 65)
print("DECISION TREE CANCELLATION CLASSIFIER")
print("=" * 65)

print("\nRoot Gini impurity:", round(root_gini, 6))

# Verify root Gini manually
p0 = (y_train == 0).mean()
p1 = (y_train == 1).mean()

manual_gini = 1 - (p0 ** 2 + p1 ** 2)

assert np.isclose(root_gini, manual_gini)

print("Manual Gini:", round(manual_gini, 6))
print("Gini verification PASSED.")


# --------------------------------------------------
# 4. Build full and pruned trees
# --------------------------------------------------

models = {
    "Full Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Pruned Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=20,
        ccp_alpha=0.0005,
        random_state=42,
        class_weight="balanced"
    )
}

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    train_probabilities = pipeline.predict_proba(X_train)[:, 1]
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    train_pr_auc = average_precision_score(
        y_train,
        train_probabilities
    )

    test_pr_auc = average_precision_score(
        y_test,
        test_probabilities
    )

    test_roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    results.append({
        "model": name,
        "train_pr_auc": train_pr_auc,
        "test_pr_auc": test_pr_auc,
        "test_roc_auc": test_roc_auc,
        "tree_depth": pipeline.named_steps["classifier"].get_depth(),
        "leaf_nodes": pipeline.named_steps["classifier"].get_n_leaves()
    })

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("Train PR-AUC:", round(train_pr_auc, 4))
    print("Test PR-AUC:", round(test_pr_auc, 4))
    print("Test ROC-AUC:", round(test_roc_auc, 4))
    print("Tree depth:", pipeline.named_steps["classifier"].get_depth())
    print("Leaf nodes:", pipeline.named_steps["classifier"].get_n_leaves())

    # Print decision rules up to depth 4
    feature_names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    rules = export_text(
        pipeline.named_steps["classifier"],
        feature_names=list(feature_names),
        max_depth=4
    )

    print("\nDECISION RULES (MAX DEPTH 4)")
    print(rules)


# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = ROOT / "experiments" / "cancel_decision_tree.csv"

output_path.parent.mkdir(exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

print("\nResults saved to:", output_path)
print("\nDECISION TREE EXPERIMENT COMPLETED.")
