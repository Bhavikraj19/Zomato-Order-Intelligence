import json
import sys
from pathlib import Path

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score

from src.modeling import make_eta_pipeline


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

# Frequency counts learned from the training dataset
freq_counts = train["restaurant_id"].value_counts().to_dict()

print("=" * 60)
print("ETA MODEL EXPERIMENTS")
print("=" * 60)

print("Training rows:", len(train))
print("Training features:", X_train.shape[1])


# --------------------------------------------------
# 2. Set up 5-fold cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 3. Helper function to evaluate a model
# --------------------------------------------------

results = []


def evaluate_model(model, model_name):
    """
    Evaluate a model using 5-fold cross-validation.
    Returns mean and standard deviation of RMSE.
    """

    pipeline = make_eta_pipeline(
        model=model,
        freq_counts=freq_counts,
        model_family="linear"
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    # Convert negative RMSE into positive RMSE
    rmse_scores = -scores

    mean_rmse = rmse_scores.mean()
    std_rmse = rmse_scores.std()

    results.append({
        "model": model_name,
        "cv_rmse_mean": mean_rmse,
        "cv_rmse_std": std_rmse
    })

    print(
        f"{model_name:<25} "
        f"Mean RMSE: {mean_rmse:.4f} | "
        f"Std RMSE: {std_rmse:.4f}"
    )

    return mean_rmse, std_rmse


# --------------------------------------------------
# 4. Evaluate Linear Regression
# --------------------------------------------------

print("\n1. Linear Regression")
print("-" * 60)

evaluate_model(
    LinearRegression(),
    "Linear Regression"
)


# --------------------------------------------------
# 5. Evaluate KNN for odd K values from 3 to 31
# --------------------------------------------------

print("\n2. K-Nearest Neighbors")
print("-" * 60)

for k in range(3, 32, 2):

    knn = KNeighborsRegressor(
        n_neighbors=k,
        weights="uniform"
    )

    evaluate_model(
        knn,
        f"KNN (k={k})"
    )


# --------------------------------------------------
# 6. Save experiment results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="cv_rmse_mean",
    ascending=True
).reset_index(drop=True)

Path("experiments").mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    "experiments/eta_linear_knn_cv.csv",
    index=False
)


# --------------------------------------------------
# 7. Display final comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL COMPARISON - LOWER RMSE IS BETTER")
print("=" * 60)

print(results_df.to_string(index=False))

best_model = results_df.iloc[0]

print("\nBest model:", best_model["model"])
print("Best mean CV RMSE:", round(best_model["cv_rmse_mean"], 4))

print("\nResults saved to:")
print("experiments/eta_linear_knn_cv.csv")

print("\nETA LINEAR AND KNN EXPERIMENTS COMPLETED")
