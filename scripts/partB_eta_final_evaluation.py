
import sys
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.modeling import make_eta_pipeline


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

TARGET = "delivery_time_min"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

print("=" * 65)
print("FINAL ETA MODEL EVALUATION")
print("=" * 65)

print("Training rows:", len(train))
print("Test rows:", len(test))


# --------------------------------------------------
# 2. Helper function for metrics
# --------------------------------------------------

def calculate_metrics(y_true, predictions):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


# --------------------------------------------------
# 3. Train final ElasticNet on all training data
# --------------------------------------------------

print("\nTraining final ElasticNet model...")

final_model = make_eta_pipeline(
    model=ElasticNet(
        alpha=0.01,
        l1_ratio=0.9,
        max_iter=20000
    ),
    freq_counts=freq_counts,
    model_family="linear"
)

final_model.fit(X_train, y_train)

# Final test evaluation
final_predictions = final_model.predict(X_test)

final_metrics = calculate_metrics(y_test, final_predictions)

print("\nFINAL ELASTICNET TEST METRICS")
print(final_metrics)


# --------------------------------------------------
# 4. Baseline test comparison
# --------------------------------------------------

baseline_prediction = np.full(
    len(y_test),
    y_train.mean()
)

baseline_metrics = calculate_metrics(
    y_test,
    baseline_prediction
)

print("\nBASELINE TEST METRICS")
print(baseline_metrics)


# --------------------------------------------------
# 5. Random Forest baseline test comparison
# --------------------------------------------------

print("\nTraining Random Forest comparison model...")

rf_model = make_eta_pipeline(
    model=RandomForestRegressor(
        n_estimators=400,
        max_features=1.0,
        min_samples_leaf=2,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
        random_state=42
    ),
    freq_counts=freq_counts,
    model_family="tree"
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_metrics = calculate_metrics(y_test, rf_predictions)

print("\nRANDOM FOREST TEST METRICS")
print(rf_metrics)


# --------------------------------------------------
# 6. Residual analysis for final ElasticNet
# --------------------------------------------------

residuals = y_test.to_numpy() - final_predictions

residual_summary = {
    "mean": float(np.mean(residuals)),
    "std": float(np.std(residuals, ddof=1)),
}

print("\nTEST RESIDUAL SUMMARY")
print(residual_summary)


# --------------------------------------------------
# 7. RMSE by city
# --------------------------------------------------

city_results = []

for city, indices in test.groupby("city").groups.items():
    positions = test.index.get_indexer(indices)

    city_rmse = np.sqrt(
        mean_squared_error(
            y_test.iloc[positions],
            final_predictions[positions]
        )
    )

    city_results.append({
        "city": city,
        "rows": len(positions),
        "rmse": float(city_rmse)
    })

city_results = pd.DataFrame(city_results)

print("\nRMSE BY CITY")
print(city_results.to_string(index=False))


# --------------------------------------------------
# 8. RMSE by distance band
# --------------------------------------------------

distance_bands = pd.cut(
    test["distance_km"],
    bins=[-np.inf, 3, 8, np.inf],
    labels=["short", "medium", "long"]
)

distance_results = []

for band in ["short", "medium", "long"]:
    mask = distance_bands == band

    if mask.sum() == 0:
        continue

    distance_rmse = np.sqrt(
        mean_squared_error(
            y_test.loc[mask],
            final_predictions[mask.to_numpy()]
        )
    )

    distance_results.append({
        "distance_band": band,
        "rows": int(mask.sum()),
        "rmse": float(distance_rmse)
    })

# Missing distance is reported separately
missing_mask = test["distance_km"].isna()

if missing_mask.sum() > 0:
    missing_rmse = np.sqrt(
        mean_squared_error(
            y_test.loc[missing_mask],
            final_predictions[missing_mask.to_numpy()]
        )
    )

    distance_results.append({
        "distance_band": "missing",
        "rows": int(missing_mask.sum()),
        "rmse": float(missing_rmse)
    })

distance_results = pd.DataFrame(distance_results)

print("\nRMSE BY DISTANCE BAND")
print(distance_results.to_string(index=False))


# --------------------------------------------------
# 9. Save final pipeline
# --------------------------------------------------

models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(exist_ok=True)

model_path = models_dir / "eta_pipeline.joblib"

joblib.dump(final_model, model_path)

model_size_mb = model_path.stat().st_size / (1024 * 1024)

model_hash = hashlib.sha256(
    model_path.read_bytes()
).hexdigest()

print("\nMODEL SAVED")
print("Path:", model_path)
print(f"Size: {model_size_mb:.2f} MB")
print("SHA256:", model_hash)

assert model_size_mb < 25, "Model exceeds 25 MB!"


# --------------------------------------------------
# 10. Reload model and verify predictions
# --------------------------------------------------

loaded_model = joblib.load(model_path)

original_predictions = final_model.predict(X_test.head(5))
reloaded_predictions = loaded_model.predict(X_test.head(5))

assert np.allclose(
    original_predictions,
    reloaded_predictions,
    atol=1e-6
), "Reloaded model predictions do not match!"

print("\nModel reload verification PASSED.")
print("First five predictions:")
print(reloaded_predictions)


# --------------------------------------------------
# 11. Save final evaluation results
# --------------------------------------------------

results = {
    "selected_model": "ElasticNet",
    "parameters": {
        "alpha": 0.01,
        "l1_ratio": 0.9,
        "max_iter": 20000
    },
    "validation_rmse": 4.779343,
    "cross_validation_rmse_mean": 4.807462,
    "cross_validation_rmse_std": 0.134028,
    "test_metrics": final_metrics,
    "baseline_test_metrics": baseline_metrics,
    "random_forest_test_metrics": rf_metrics,
    "residual_summary": residual_summary,
    "city_rmse": city_results.to_dict(orient="records"),
    "distance_rmse": distance_results.to_dict(orient="records"),
    "model_size_mb": model_size_mb,
    "model_sha256": model_hash
}

results_path = PROJECT_ROOT / "experiments" / "eta_final_results.json"

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nResults saved to:", results_path)
print("\nFINAL ETA EVALUATION COMPLETED SUCCESSFULLY.")
