
import sys
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor

from src.modeling import make_eta_pipeline


# --------------------------------------------------
# 1. Load training data and calculate SHA256
# --------------------------------------------------

train_path = Path("data/train.csv")
train = pd.read_csv(train_path)

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()

print("=" * 65)
print("ETA EXPERIMENT LOG")
print("=" * 65)
print("Training rows:", len(train))
print("SHA256:", sha256)


# --------------------------------------------------
# 2. Create the official validation split
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training split:", len(X_fit))
print("Validation split:", len(X_val))


# --------------------------------------------------
# 3. Define experiment candidates
# --------------------------------------------------

candidates = [
    ("Linear Regression", LinearRegression()),

    ("KNN (k=3)", KNeighborsRegressor(n_neighbors=3)),
    ("KNN (k=5)", KNeighborsRegressor(n_neighbors=5)),
    ("KNN (k=7)", KNeighborsRegressor(n_neighbors=7)),
    ("KNN (k=9)", KNeighborsRegressor(n_neighbors=9)),
    ("KNN (k=11)", KNeighborsRegressor(n_neighbors=11)),
    ("KNN (k=13)", KNeighborsRegressor(n_neighbors=13)),
    ("KNN (k=15)", KNeighborsRegressor(n_neighbors=15)),
    ("KNN (k=17)", KNeighborsRegressor(n_neighbors=17)),
    ("KNN (k=19)", KNeighborsRegressor(n_neighbors=19)),
    ("KNN (k=21)", KNeighborsRegressor(n_neighbors=21)),
    ("KNN (k=23)", KNeighborsRegressor(n_neighbors=23)),
    ("KNN (k=25)", KNeighborsRegressor(n_neighbors=25)),
    ("KNN (k=27)", KNeighborsRegressor(n_neighbors=27)),
    ("KNN (k=29)", KNeighborsRegressor(n_neighbors=29)),
    ("KNN (k=31)", KNeighborsRegressor(n_neighbors=31)),

    ("Ridge", Ridge(alpha=10.0)),
    ("Lasso", Lasso(alpha=0.01, max_iter=20000)),
    ("ElasticNet", ElasticNet(
        alpha=0.01,
        l1_ratio=0.9,
        max_iter=20000
    ))
]


# --------------------------------------------------
# 4. Use the same five-fold CV for every candidate
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

records = []

for index, (model_name, estimator) in enumerate(candidates, start=1):

    print(f"\nExperiment {index}/{len(candidates)}: {model_name}")

    pipeline = make_eta_pipeline(
        estimator,
        freq_counts,
        model_family="linear"
    )

    # CV uses only the 80% training portion.
    cv_scores = cross_val_score(
        pipeline,
        X_fit,
        y_fit,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1
    )

    cv_rmse_mean = float(-cv_scores.mean())
    cv_rmse_std = float(cv_scores.std())

    # Fit on training split and evaluate on validation split.
    pipeline.fit(X_fit, y_fit)

    val_predictions = pipeline.predict(X_val)

    val_rmse = float(
        np.sqrt(mean_squared_error(y_val, val_predictions))
    )

    # Record actual parameters.
    params = pipeline.named_steps["model"].get_params()

    params_json = json.dumps(
        params,
        default=str,
        sort_keys=True
    )

    records.append({
        "run_id": f"ETA_{index:03d}",
        "model": model_name,
        "data_version": sha256,
        "params_json": params_json,
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Five-fold CV on 80% training split; validation on fixed 20% split. Test data not used."
    })

    print("CV RMSE:", round(cv_rmse_mean, 4))
    print("CV standard deviation:", round(cv_rmse_std, 4))
    print("Validation RMSE:", round(val_rmse, 4))


# --------------------------------------------------
# 5. Save experiment log
# --------------------------------------------------

columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

log_df = pd.DataFrame(records, columns=columns)

Path("experiments").mkdir(exist_ok=True)

output_path = Path("experiments/experiment_log.csv")
log_df.to_csv(output_path, index=False)

# --------------------------------------------------
# 6. Verify the experiment log
# --------------------------------------------------

assert len(log_df) >= 12
assert log_df["run_id"].is_unique
assert log_df["data_version"].nunique() == 1
assert log_df["data_version"].iloc[0] == sha256

assert log_df[
    ["test_rmse", "test_mae", "test_r2"]
].replace("", np.nan).isna().all().all()

print("\n" + "=" * 65)
print("EXPERIMENT LOG CREATED SUCCESSFULLY")
print("=" * 65)

print("Total experiments:", len(log_df))
print("Unique data hashes:", log_df["data_version"].nunique())
print("Output:", output_path)

print("\nBest validation experiment:")
print(
    log_df.loc[
        log_df["val_rmse"].idxmin(),
        ["run_id", "model", "cv_rmse_mean", "val_rmse"]
    ].to_string()
)

print("\nTest metrics are empty for all experiments.")
print("Experiment log verification PASSED.")
