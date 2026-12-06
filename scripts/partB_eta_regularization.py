
import sys
from pathlib import Path

# Add project root before importing src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, GridSearchCV

from src.modeling import make_eta_pipeline


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

print("=" * 60)
print("ETA REGULARIZATION EXPERIMENTS")
print("=" * 60)

print("Training rows:", len(train))


# --------------------------------------------------
# 2. Cross-validation setup
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Nine alpha values on a logarithmic scale
alpha_values = np.logspace(-4, 4, 9)

results = []


# --------------------------------------------------
# 3. Helper function for GridSearchCV
# --------------------------------------------------

def run_regularization(model, model_name, param_grid):

    pipeline = make_eta_pipeline(
        model=model,
        freq_counts=freq_counts,
        model_family="linear"
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    best_rmse = -search.best_score_

    best_model = search.best_estimator_.named_steps["model"]

    coefficients = best_model.coef_

    zero_coefficients = int(
        np.sum(np.isclose(coefficients, 0, atol=1e-8))
    )

    result = {
        "model": model_name,
        "best_params": str(search.best_params_),
        "cv_rmse_mean": best_rmse,
        "zero_coefficients": zero_coefficients
    }

    results.append(result)

    print("\nModel:", model_name)
    print("Best parameters:", search.best_params_)
    print("Best CV RMSE:", round(best_rmse, 4))
    print("Number of coefficients:", len(coefficients))
    print("Zero coefficients:", zero_coefficients)

    return search


# --------------------------------------------------
# 4. Ridge Regression
# --------------------------------------------------

print("\n1. RIDGE REGRESSION")
print("-" * 60)

ridge_search = run_regularization(
    model=Ridge(),
    model_name="Ridge",
    param_grid={
        "model__alpha": alpha_values
    }
)


# --------------------------------------------------
# 5. Lasso Regression
# --------------------------------------------------

print("\n2. LASSO REGRESSION")
print("-" * 60)

lasso_search = run_regularization(
    model=Lasso(max_iter=20000),
    model_name="Lasso",
    param_grid={
        "model__alpha": alpha_values
    }
)


# --------------------------------------------------
# 6. ElasticNet Regression
# --------------------------------------------------

print("\n3. ELASTICNET REGRESSION")
print("-" * 60)

elastic_search = run_regularization(
    model=ElasticNet(max_iter=20000),
    model_name="ElasticNet",
    param_grid={
        "model__alpha": alpha_values,
        "model__l1_ratio": [0.1, 0.5, 0.9]
    }
)


# --------------------------------------------------
# 7. Save results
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
    "experiments/eta_regularization_cv.csv",
    index=False
)


# --------------------------------------------------
# 8. Display comparison
# --------------------------------------------------

print("\n" + "=" * 60)
print("REGULARIZATION MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to:")
print("experiments/eta_regularization_cv.csv")

print("\nETA REGULARIZATION EXPERIMENTS COMPLETED")
