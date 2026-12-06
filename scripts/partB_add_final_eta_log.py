
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

log_path = ROOT / "experiments" / "experiment_log.csv"
train_path = ROOT / "data" / "train.csv"
results_path = ROOT / "experiments" / "eta_final_results.json"

# Load existing experiment log and final evaluation results
log = pd.read_csv(log_path)

with open(results_path, "r", encoding="utf-8") as file:
    results = json.load(file)

# Calculate the training data hash
data_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()

# Prevent duplicate FINAL records
if "FINAL" in log["run_id"].astype(str).values:
    raise ValueError("A FINAL row already exists. No changes made.")

# Create the final experiment record
final_row = {
    "run_id": "FINAL",
    "model": "ElasticNet",
    "data_version": data_hash,
    "params_json": json.dumps(results["parameters"]),
    "cv_rmse_mean": results["cross_validation_rmse_mean"],
    "cv_rmse_std": results["cross_validation_rmse_std"],
    "val_rmse": results["validation_rmse"],
    "test_rmse": results["test_metrics"]["rmse"],
    "test_mae": results["test_metrics"]["mae"],
    "test_r2": results["test_metrics"]["r2"],
    "notes": "Final selected model trained on all training rows; test set evaluated once."
}

log = pd.concat(
    [log, pd.DataFrame([final_row])],
    ignore_index=True
)

# Verify the experiment log
assert log["run_id"].is_unique, "Duplicate run IDs found!"
assert log["data_version"].nunique() == 1, "Data hashes do not match!"

non_final = log["run_id"] != "FINAL"

assert log.loc[
    non_final,
    ["test_rmse", "test_mae", "test_r2"]
].isna().all().all(), "Non-FINAL rows must have empty test metrics!"

assert log.loc[
    log["run_id"] == "FINAL",
    ["test_rmse", "test_mae", "test_r2"]
].notna().all().all(), "FINAL test metrics are missing!"

log.to_csv(log_path, index=False)

print("FINAL experiment added successfully.")
print("Total experiments:", len(log))
print("\nFINAL experiment:")
print(log[log["run_id"] == "FINAL"].to_string(index=False))
print("\nExperiment log verification PASSED.")
