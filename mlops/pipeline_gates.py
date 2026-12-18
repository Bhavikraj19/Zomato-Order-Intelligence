
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA = ROOT / "data" / "train.csv"
DEFAULT_TEST = ROOT / "data" / "test.csv"
DEFAULT_ETA_MODEL = ROOT / "models" / "eta_pipeline.joblib"
DEFAULT_CANCEL_MODEL = ROOT / "models" / "cancel_pipeline.joblib"
DEFAULT_THRESHOLD = ROOT / "models" / "cancel_threshold.json"

REQUIRED_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "delivery_time_min",
    "cancelled",
]

INPUT_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]


class GateResults:
    def __init__(self):
        self.results = []

    def add(self, name, passed, reason):
        self.results.append((name, passed, reason))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {reason}")

    @property
    def passed(self):
        return all(result[1] for result in self.results)


def data_quality_gate(data_path, min_minority_rate=0.05):
    results = GateResults()

    try:
        data = pd.read_csv(data_path)
    except Exception as exc:
        results.add("Data quality", False, f"Cannot read data: {exc}")
        return results

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    results.add(
        "Required columns",
        not missing_columns,
        f"Missing columns: {missing_columns}" if missing_columns
        else f"All {len(REQUIRED_COLUMNS)} required columns found."
    )

    if missing_columns:
        return results

    results.add(
        "Dataset size",
        len(data) > 0,
        f"Training rows: {len(data)}"
    )

    missing_targets = data[
        ["delivery_time_min", "cancelled"]
    ].isna().sum().sum()

    results.add(
        "Target completeness",
        missing_targets == 0,
        f"Missing target values: {missing_targets}"
    )

    feature_missing = data[INPUT_COLUMNS].isna().sum().sum()

    results.add(
        "Feature missingness",
        True,
        f"Found {feature_missing} missing feature values; "
        "accepted because the saved preprocessing pipeline " 
        "handles imputation."
    )

    constant_features = [
        col for col in INPUT_COLUMNS
        if data[col].nunique(dropna=False) <= 1
    ]

    results.add(
        "Constant features",
        len(constant_features) == 0,
        f"Constant features: {constant_features}"
    )

    valid_labels = set(data["cancelled"].dropna().unique())
    labels_valid = valid_labels.issubset({0, 1}) and len(valid_labels) == 2

    results.add(
        "Cancellation labels",
        labels_valid,
        f"Observed labels: {sorted(valid_labels)}"
    )

    if labels_valid:
        proportions = data["cancelled"].value_counts(normalize=True)
        minority_rate = float(proportions.min())

        results.add(
            "Cancellation class balance",
            minority_rate >= min_minority_rate,
            f"Minority rate: {minority_rate:.2%}; "
            f"minimum required: {min_minority_rate:.2%}"
        )

    return results


def model_gate(eta_path, cancel_path, threshold_path):
    results = GateResults()

    paths = {
        "ETA model artifact": eta_path,
        "Cancellation model artifact": cancel_path,
        "Threshold configuration": threshold_path,
    }

    for name, path in paths.items():
        results.add(
            name,
            path.exists(),
            f"Found: {path}" if path.exists()
            else f"File not found: {path}"
        )

    if not all(path.exists() for path in paths.values()):
        return results, None, None, None

    try:
        eta_model = joblib.load(eta_path)
        cancel_model = joblib.load(cancel_path)

        results.add(
            "ETA pipeline structure",
            hasattr(eta_model, "named_steps")
            and all(
                step in eta_model.named_steps
                for step in ["features", "preprocessor", "model"]
            ),
            "Expected ETA pipeline steps verified."
        )

        results.add(
            "Cancellation pipeline structure",
            hasattr(cancel_model, "named_steps")
            and all(
                step in cancel_model.named_steps
                for step in ["preprocessor", "classifier"]
            ),
            "Expected cancellation pipeline steps verified."
        )

        with open(threshold_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        threshold = float(config["threshold"])

        results.add(
            "Cancellation threshold",
            0 < threshold < 1,
            f"Saved threshold: {threshold}"
        )

        return results, eta_model, cancel_model, threshold

    except Exception as exc:
        results.add(
            "Model loading and configuration",
            False,
            f"Loading or validation failed: {exc}"
        )
        return results, None, None, None


def output_gate(test_path, eta_model, cancel_model):
    results = GateResults()

    if eta_model is None or cancel_model is None:
        results.add(
            "Prediction outputs",
            False,
            "Models unavailable; predictions cannot be tested."
        )
        return results

    try:
        test_data = pd.read_csv(test_path)

        missing = sorted(set(INPUT_COLUMNS) - set(test_data.columns))

        if missing:
            results.add(
                "Prediction input columns",
                False,
                f"Missing columns: {missing}"
            )
            return results

        sample = test_data[INPUT_COLUMNS].head(100)

        if sample.empty:
            results.add(
                "Prediction input rows",
                False,
                "Test dataset contains no rows."
            )
            return results

        eta_predictions = np.asarray(
            eta_model.predict(sample), dtype=float
        ).reshape(-1)

        cancel_predictions = np.asarray(
            cancel_model.predict_proba(sample), dtype=float
        )

        results.add(
            "ETA prediction count and finiteness",
            len(eta_predictions) == len(sample)
            and np.isfinite(eta_predictions).all(),
            f"Generated {len(eta_predictions)} ETA predictions."
        )

        results.add(
            "ETA prediction range",
            (eta_predictions > 0).all(),
            f"Minimum ETA: {eta_predictions.min():.3f} minutes."
        )

        valid_probabilities = (
            cancel_predictions.ndim == 2
            and cancel_predictions.shape == (len(sample), 2)
            and np.isfinite(cancel_predictions).all()
            and (
                (cancel_predictions >= 0)
                & (cancel_predictions <= 1)
            ).all()
        )

        results.add(
            "Cancellation probability range",
            valid_probabilities,
            "All probabilities must be finite and between 0 and 1."
        )

    except Exception as exc:
        results.add(
            "Prediction execution",
            False,
            f"Prediction failed: {exc}"
        )

    return results


def run_release_gates(args):
    print("\n=== ZOMATO RELEASE GATES ===\n")

    data_results = data_quality_gate(
        args.train,
        args.min_minority_rate
    )

    print("\n--- MODEL GATES ---")

    model_results, eta_model, cancel_model, threshold = model_gate(
        args.eta_model,
        args.cancel_model,
        args.threshold
    )

    print("\n--- OUTPUT GATES ---")

    output_results = output_gate(
        args.test,
        eta_model,
        cancel_model
    )

    all_results = (
        data_results.results
        + model_results.results
        + output_results.results
    )

    passed = all(result[1] for result in all_results)

    print("\n=== RELEASE DECISION ===")

    print(f"Total checks: {len(all_results)}")
    print(f"Passed: {sum(result[1] for result in all_results)}")
    print(f"Failed: {sum(not result[1] for result in all_results)}")
    print(f"Cancellation threshold: {threshold}")

    if passed:
        print("\nRELEASE GATE RESULT: PASS")
        return 0

    print("\nRELEASE GATE RESULT: FAIL")
    return 1


def main():
    parser = argparse.ArgumentParser(
        description="Zomato Order Intelligence release gates."
    )

    parser.add_argument("--train", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--eta-model", type=Path, default=DEFAULT_ETA_MODEL)
    parser.add_argument(
        "--cancel-model", type=Path, default=DEFAULT_CANCEL_MODEL
    )
    parser.add_argument("--threshold", type=Path, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--min-minority-rate",
        type=float,
        default=0.05,
        help="Minimum cancellation minority-class rate (default: 0.05)."
    )

    args = parser.parse_args()

    if not 0 < args.min_minority_rate < 0.5:
        parser.error("--min-minority-rate must be between 0 and 0.5.")

    sys.exit(run_release_gates(args))


if __name__ == "__main__":
    main()
