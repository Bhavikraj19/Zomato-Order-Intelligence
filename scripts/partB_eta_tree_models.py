
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor

from src.features import build_features
from src.modeling import make_eta_pipeline, build_eta_preprocessor


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

TARGET = "delivery_time_min"

X = train.drop(columns=[TARGET])
y = train[TARGET]

freq_counts = train["restaurant_id"].value_counts().to_dict()

print("=" * 65)
print("ETA TREE MODEL EXPERIMENTS")
print("=" * 65)

print("Total training rows:", len(train))


# --------------------------------------------------
# 2. Create the one official ETA validation split
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining rows for fitting:", len(X_fit))
print("Validation rows:", len(X_val))


def calculate_rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


results = []


# --------------------------------------------------
# 3. Linear Regression validation baseline
# --------------------------------------------------

print("\n1. LINEAR REGRESSION")
print("-" * 65)

linear_pipeline = make_eta_pipeline(
    LinearRegression(),
    freq_counts,
    model_family="linear"
)

linear_pipeline.fit(X_fit, y_fit)

linear_predictions = linear_pipeline.predict(X_val)

linear_rmse = calculate_rmse(
    y_val,
    linear_predictions
)

print("Validation RMSE:", round(linear_rmse, 4))

results.append({
    "model": "Linear Regression",
    "validation_rmse": linear_rmse
})


# --------------------------------------------------
# 4. Lasso validation
# --------------------------------------------------

print("\n2. LASSO")
print("-" * 65)

lasso_pipeline = make_eta_pipeline(
    Lasso(alpha=0.01, max_iter=20000),
    freq_counts,
    model_family="linear"
)

lasso_pipeline.fit(X_fit, y_fit)

lasso_predictions = lasso_pipeline.predict(X_val)

lasso_rmse = calculate_rmse(
    y_val,
    lasso_predictions
)

print("Validation RMSE:", round(lasso_rmse, 4))

results.append({
    "model": "Lasso",
    "validation_rmse": lasso_rmse
})


# --------------------------------------------------
# 5. Random Forest with OOB evaluation
# --------------------------------------------------

print("\n3. RANDOM FOREST")
print("-" * 65)

rf_model = RandomForestRegressor(
    n_estimators=400,
    max_features=1.0,
    min_samples_leaf=2,
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)

rf_pipeline = make_eta_pipeline(
    rf_model,
    freq_counts,
    model_family="tree"
)

rf_pipeline.fit(X_fit, y_fit)

rf_predictions = rf_pipeline.predict(X_val)

rf_rmse = calculate_rmse(
    y_val,
    rf_predictions
)

fitted_rf = rf_pipeline.named_steps["model"]

oob_rmse = calculate_rmse(
    y_fit,
    fitted_rf.oob_prediction_
)

print("Validation RMSE:", round(rf_rmse, 4))
print("OOB R2:", round(fitted_rf.oob_score_, 4))
print("OOB RMSE:", round(oob_rmse, 4))

results.append({
    "model": "Random Forest",
    "validation_rmse": rf_rmse,
    "oob_rmse": oob_rmse
})


# --------------------------------------------------
# 6. Random Forest feature importance
# --------------------------------------------------

print("\nRandom Forest feature importance")

rf_preprocessor = rf_pipeline.named_steps["preprocessor"]

rf_feature_names = rf_preprocessor.get_feature_names_out()

rf_importance = fitted_rf.feature_importances_

rf_impurity_df = pd.DataFrame({
    "model": "Random Forest",
    "importance_type": "impurity",
    "feature": rf_feature_names,
    "importance": rf_importance
})

rf_permutation = permutation_importance(
    rf_pipeline,
    X_val,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

rf_permutation_df = pd.DataFrame({
    "model": "Random Forest",
    "importance_type": "permutation",
    "feature": X_val.columns,
    "importance": rf_permutation.importances_mean
})

print("\nTop 10 Random Forest impurity features:")
print(
    rf_impurity_df.sort_values(
        "importance",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nTop 10 Random Forest permutation features:")
print(
    rf_permutation_df.sort_values(
        "importance",
        ascending=False
    ).head(10).to_string(index=False)
)


# --------------------------------------------------
# 7. Prepare features for XGBoost
# --------------------------------------------------

print("\n4. XGBOOST")
print("-" * 65)

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

X_fit_features = feature_transformer.fit_transform(
    X_fit,
    y_fit
)

X_val_features = feature_transformer.transform(X_val)

xgb_preprocessor = build_eta_preprocessor(
    model_family="tree"
)

X_fit_processed = xgb_preprocessor.fit_transform(
    X_fit_features,
    y_fit
)

X_val_processed = xgb_preprocessor.transform(
    X_val_features
)


# --------------------------------------------------
# 8. Train XGBoost with early stopping
# --------------------------------------------------

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=3,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=30,
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

xgb_model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_predictions = xgb_model.predict(X_val_processed)

xgb_rmse = calculate_rmse(
    y_val,
    xgb_predictions
)

print("Validation RMSE:", round(xgb_rmse, 4))
print("Best iteration:", xgb_model.best_iteration)

results.append({
    "model": "XGBoost",
    "validation_rmse": xgb_rmse,
    "best_iteration": xgb_model.best_iteration
})


# --------------------------------------------------
# 9. XGBoost feature importance
# --------------------------------------------------

xgb_feature_names = xgb_preprocessor.get_feature_names_out()

xgb_importance_df = pd.DataFrame({
    "model": "XGBoost",
    "importance_type": "gain",
    "feature": xgb_feature_names,
    "importance": xgb_model.feature_importances_
})

print("\nTop 10 XGBoost features:")
print(
    xgb_importance_df.sort_values(
        "importance",
        ascending=False
    ).head(10).to_string(index=False)
)


# Build a fitted pipeline around the XGBoost model
xgb_pipeline = Pipeline(
    steps=[
        ("features", feature_transformer),
        ("preprocessor", xgb_preprocessor),
        ("model", xgb_model)
    ]
)

xgb_permutation = permutation_importance(
    xgb_pipeline,
    X_val,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

xgb_permutation_df = pd.DataFrame({
    "model": "XGBoost",
    "importance_type": "permutation",
    "feature": X_val.columns,
    "importance": xgb_permutation.importances_mean
})


# --------------------------------------------------
# 10. Save all results
# --------------------------------------------------

Path("experiments").mkdir(
    parents=True,
    exist_ok=True
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "experiments/eta_tree_validation.csv",
    index=False
)

importance_df = pd.concat(
    [
        rf_impurity_df,
        rf_permutation_df,
        xgb_importance_df,
        xgb_permutation_df
    ],
    ignore_index=True
)

importance_df.to_csv(
    "experiments/eta_tree_feature_importance.csv",
    index=False
)


# --------------------------------------------------
# 11. Final comparison
# --------------------------------------------------

print("\n" + "=" * 65)
print("ETA VALIDATION MODEL COMPARISON")
print("=" * 65)

print(
    results_df.sort_values(
        "validation_rmse"
    ).to_string(index=False)
)

print("\nResults saved:")
print("experiments/eta_tree_validation.csv")
print("experiments/eta_tree_feature_importance.csv")

print("\nETA TREE MODEL EXPERIMENTS COMPLETED")
