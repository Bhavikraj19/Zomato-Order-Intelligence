
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    KFold
)
from sklearn.metrics import mean_squared_error

from src.modeling import make_eta_pipeline


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

print("=" * 65)
print("ETA RANDOMIZED SEARCH - RANDOM FOREST")
print("=" * 65)

print("Total training rows:", len(train))


# --------------------------------------------------
# 2. Reuse the official ETA validation split
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 3. Create Random Forest pipeline
# --------------------------------------------------

rf_pipeline = make_eta_pipeline(
    RandomForestRegressor(
        bootstrap=True,
        random_state=42,
        n_jobs=1
    ),
    freq_counts,
    model_family="tree"
)


# --------------------------------------------------
# 4. Define search configurations
# --------------------------------------------------

param_distributions = {
    "model__n_estimators": [200, 300, 400, 500, 600],
    "model__max_depth": [None, 10, 15, 20, 25, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 3, 4],
    "model__max_features": [0.5, 0.7, 1.0]
}


# --------------------------------------------------
# 5. Configure 5-fold cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 6. Randomized Search - 20 configurations
# --------------------------------------------------

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    refit=True,
    error_score="raise"
)


print("\nStarting RandomizedSearchCV...")
print("Configurations:", 20)
print("Cross-validation folds:", 5)

random_search.fit(X_fit, y_fit)


# --------------------------------------------------
# 7. Display best configuration
# --------------------------------------------------

best_model = random_search.best_estimator_

best_cv_rmse = -random_search.best_score_

print("\n" + "=" * 65)
print("RANDOMIZED SEARCH RESULTS")
print("=" * 65)

print("\nBest parameters:")

print(
    json.dumps(
        random_search.best_params_,
        indent=4
    )
)

print("\nBest CV RMSE:", round(best_cv_rmse, 4))


# --------------------------------------------------
# 8. Evaluate on the official validation split
# --------------------------------------------------

val_predictions = best_model.predict(X_val)

val_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        val_predictions
    )
)

print("\nValidation RMSE:", round(val_rmse, 4))


# --------------------------------------------------
# 9. Save all 20 search results
# --------------------------------------------------

Path("experiments").mkdir(
    parents=True,
    exist_ok=True
)

cv_results = pd.DataFrame(random_search.cv_results_)

cv_results["mean_test_rmse"] = (
    -cv_results["mean_test_score"]
)

cv_results["std_test_rmse"] = (
    cv_results["std_test_score"]
)

cv_results = cv_results.sort_values(
    "mean_test_rmse"
)

cv_results.to_csv(
    "experiments/eta_random_search_results.csv",
    index=False
)


# --------------------------------------------------
# 10. Save best parameters separately
# --------------------------------------------------

best_results = {
    "best_parameters": random_search.best_params_,
    "best_cv_rmse": float(best_cv_rmse),
    "validation_rmse": float(val_rmse),
    "number_of_configurations": 20,
    "cross_validation_folds": 5,
    "random_state": 42
}

with open(
    "experiments/eta_random_search_best.json",
    "w"
) as file:
    json.dump(
        best_results,
        file,
        indent=4
    )


# --------------------------------------------------
# 11. Final output
# --------------------------------------------------

print("\nSaved files:")
print("experiments/eta_random_search_results.csv")
print("experiments/eta_random_search_best.json")

print("\nRANDOMIZED SEARCH COMPLETED SUCCESSFULLY")
