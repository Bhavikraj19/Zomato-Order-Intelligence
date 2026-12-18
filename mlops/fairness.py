
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

THRESHOLD = 0.12

MODEL_FEATURES = [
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


def calculate_group_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = len(y_true)

    return {
        "orders": total,
        "actual_cancellations": int(y_true.sum()),
        "predicted_high_risk": int(y_pred.sum()),
        "selection_rate": float(y_pred.mean()) if total else 0.0,
        "tpr": float(tp / (tp + fn)) if tp + fn else 0.0,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_fairness(data):
    model = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")

    features = data[MODEL_FEATURES].copy()
    actual = data["cancelled"].astype(int).to_numpy()

    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    results = {}

    for city in sorted(data["city"].dropna().unique()):
        mask = data["city"].to_numpy() == city

        results[city] = calculate_group_metrics(
            actual[mask],
            predictions[mask],
        )

    selection_rates = [
        values["selection_rate"] for values in results.values()
    ]
    tpr_values = [values["tpr"] for values in results.values()]

    max_selection = max(selection_rates) if selection_rates else 0.0
    min_selection = min(selection_rates) if selection_rates else 0.0

    selection_ratio = (
        min_selection / max_selection if max_selection > 0 else 0.0
    )

    summary = {
        "threshold": THRESHOLD,
        "group": "city",
        "demographic_parity_difference": (
            max_selection - min_selection
        ),
        "equal_opportunity_difference": (
            max(tpr_values) - min(tpr_values)
            if tpr_values else 0.0
        ),
        "selection_ratio": selection_ratio,
        "groups_evaluated": len(results),
        "limitations": [
            "Synthetic dataset; results do not establish real-world fairness.",
            "City is used as a grouping variable, not a protected attribute.",
            "Small cancellation counts can make group metrics unstable.",
            "Zero TPR is reported when a group has no actual cancellations.",
        ],
        "city_metrics": results,
    }

    return summary


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    test_data = pd.read_csv(DATA_DIR / "test.csv")

    report = evaluate_fairness(test_data)

    output_path = REPORT_DIR / "fairness_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n=== CITY-WISE FAIRNESS EVALUATION ===")
    print("Threshold:", report["threshold"])
    print(
        "Demographic parity difference:",
        round(report["demographic_parity_difference"], 4),
    )
    print(
        "Equal opportunity difference:",
        round(report["equal_opportunity_difference"], 4),
    )
    print("Selection ratio:", round(report["selection_ratio"], 4))

    print("\n=== CITY METRICS ===")

    for city, metrics in report["city_metrics"].items():
        print(
            f"{city:12} "
            f"Selection: {metrics['selection_rate']:.3f} | "
            f"TPR: {metrics['tpr']:.3f} | "
            f"FPR: {metrics['fpr']:.3f} | "
            f"Precision: {metrics['precision']:.3f}"
        )

    print("\nReport saved:", output_path)


if __name__ == "__main__":
    main()
