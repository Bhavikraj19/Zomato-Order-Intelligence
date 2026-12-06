
import json
import pandas as pd
from pathlib import Path

log_path = Path("experiments/experiment_log.csv")
log = pd.read_csv(log_path)

data_hash = log["data_version"].iloc[0]

# Actual results from the official 80/20 validation split.
tree_experiments = [
    {
        "run_id": "ETA_020",
        "model": "Random Forest baseline",
        "data_version": data_hash,
        "params_json": json.dumps({
            "n_estimators": 400,
            "max_features": 1.0,
            "min_samples_leaf": 2,
            "bootstrap": True,
            "random_state": 42
        }),
        "cv_rmse_mean": "",
        "cv_rmse_std": "",
        "val_rmse": 5.255890,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Official validation result; OOB RMSE 5.297573. Separate 5-fold CV not calculated."
    },
    {
        "run_id": "ETA_021",
        "model": "XGBoost",
        "data_version": data_hash,
        "params_json": json.dumps({
            "n_estimators": 1000,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 3,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 1,
            "early_stopping_rounds": 30,
            "random_state": 42
        }),
        "cv_rmse_mean": "",
        "cv_rmse_std": "",
        "val_rmse": 4.968393,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Official validation result; best iteration 192. Separate 5-fold CV not calculated."
    },
    {
        "run_id": "ETA_022",
        "model": "Random Forest randomized search",
        "data_version": data_hash,
        "params_json": json.dumps({
            "n_estimators": 500,
            "min_samples_split": 10,
            "min_samples_leaf": 2,
            "max_features": 0.7,
            "max_depth": 15,
            "random_state": 42
        }),
        "cv_rmse_mean": 5.32295259095944,
        "cv_rmse_std": 0.119689,
        "val_rmse": 5.215124604872506,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Best of 20 RandomizedSearchCV configurations; 5-fold CV on official training split."
    }
]

new_rows = pd.DataFrame(tree_experiments)

# Prevent duplicate rows if this script is run again.
new_rows = new_rows[~new_rows["run_id"].isin(log["run_id"])]

log = pd.concat([log, new_rows], ignore_index=True)

log.to_csv(log_path, index=False)

# Verify the completed log.
check = pd.read_csv(log_path)

assert len(check) >= 12
assert check["run_id"].is_unique
assert check["data_version"].nunique() == 1
assert check["data_version"].iloc[0] == data_hash

assert check[
    ["test_rmse", "test_mae", "test_r2"]
].isna().all().all()

print("Tree experiments added successfully.")
print("Total experiments:", len(check))
print("\nModel comparison:")
print(
    check[["run_id", "model", "cv_rmse_mean", "val_rmse"]]
    .sort_values("val_rmse")
    .to_string(index=False)
)
print("\nAll test metrics remain empty.")
