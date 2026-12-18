
import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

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

MEDIUM_THRESHOLD = 0.12
HIGH_THRESHOLD = 0.30


def calculate_risk_band(probability):
    if probability >= HIGH_THRESHOLD:
        return "high"
    if probability >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def run_human_oversight():
    model = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")

    with open(
        MODEL_DIR / "cancel_threshold.json",
        encoding="utf-8",
    ) as file:
        threshold_config = json.load(file)

    threshold = threshold_config["threshold"]

    if threshold != MEDIUM_THRESHOLD:
        raise ValueError(
            f"Expected cancellation threshold {MEDIUM_THRESHOLD}, "
            f"but found {threshold}"
        )

    data = pd.read_csv(DATA_DIR / "test.csv")

    probabilities = model.predict_proba(
        data[MODEL_FEATURES]
    )[:, 1]

    results = pd.DataFrame({
        "actual": data["cancelled"].astype(int),
        "probability": probabilities,
    })

    results["risk_band"] = results["probability"].apply(
        calculate_risk_band
    )

    total_orders = len(results)
    actual = results["actual"]
    predicted = (results["probability"] >= threshold).astype(int)

    false_negatives = int(((actual == 1) & (predicted == 0)).sum())
    false_positives = int(((actual == 0) & (predicted == 1)).sum())

    fn_cost = threshold_config["false_negative_cost_inr"]
    fp_cost = threshold_config["false_positive_cost_inr"]

    total_cost = (
        false_negatives * fn_cost
        + false_positives * fp_cost
    )

    bands = {}

    actions = {
        "low": "Routine monitoring; no additional intervention.",
        "medium": "Monitor order status and consider a support check.",
        "high": "Prioritize human review and consider proactive customer assistance.",
    }

    for band in ["low", "medium", "high"]:
        group = results[results["risk_band"] == band]

        bands[band] = {
            "orders": len(group),
            "orders_per_1000": round(
                len(group) / total_orders * 1000, 2
            ),
            "actual_cancellations": int(group["actual"].sum()),
            "cancellation_rate": round(
                float(group["actual"].mean()) if len(group) else 0,
                4,
            ),
            "human_action": actions[band],
        }

    report = {
        "dataset": "Held-out test data",
        "total_orders": total_orders,
        "cancellation_threshold": threshold,
        "high_risk_threshold": HIGH_THRESHOLD,
        "risk_bands": bands,
        "overall_metrics": {
            "actual_cancellations": int(actual.sum()),
            "flagged_orders": int(predicted.sum()),
            "false_negatives": false_negatives,
            "false_positives": false_positives,
            "total_cost_inr": round(float(total_cost), 2),
            "cost_per_1000_orders_inr": round(
                total_cost / total_orders * 1000, 2
            ),
        },
        "oversight_policy": (
            "Risk scores support human decision-making. "
            "No automatic punitive action is permitted."
        ),
    }

    return report


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = run_human_oversight()

    output_path = REPORT_DIR / "human_oversight.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n=== HUMAN OVERSIGHT RISK BANDS ===")
    print("Total orders:", report["total_orders"])

    for band, details in report["risk_bands"].items():
        print(f"\n{band.upper()} RISK")
        print("Orders:", details["orders"])
        print("Orders per 1,000:", details["orders_per_1000"])
        print("Actual cancellations:", details["actual_cancellations"])
        print("Cancellation rate:", details["cancellation_rate"])
        print("Action:", details["human_action"])

    print("\n=== COST SUMMARY ===")
    print(report["overall_metrics"])
    print("\nReport saved:", output_path)


if __name__ == "__main__":
    main()
