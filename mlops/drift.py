
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

CATEGORICAL_FEATURES = ["weather"]

PSI_THRESHOLD = 0.20
KS_PVALUE_THRESHOLD = 0.05
EPSILON = 1e-6
RANDOM_SEED = 42


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna().astype(float)
    current = pd.Series(current).dropna().astype(float)

    if len(reference) == 0 or len(current) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(
        np.quantile(reference, quantiles)
    )

    if len(breakpoints) < 2:
        return 0.0

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference, bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current, bins=breakpoints
    )

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    reference_pct = np.clip(reference_pct, EPSILON, None)
    current_pct = np.clip(current_pct, EPSILON, None)

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def calculate_categorical_psi(reference, current):
    reference = pd.Series(reference).fillna("missing").astype(str)
    current = pd.Series(current).fillna("missing").astype(str)

    categories = sorted(
        set(reference.unique()) | set(current.unique())
    )

    reference_pct = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    current_pct = (
        current.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    reference_pct = np.clip(
        reference_pct.to_numpy(), EPSILON, None
    )

    current_pct = np.clip(
        current_pct.to_numpy(), EPSILON, None
    )

    return float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )


def detect_drift(reference, current):
    results = []

    for feature in NUMERIC_FEATURES:
        ref_values = reference[feature].dropna()
        cur_values = current[feature].dropna()

        ks_stat, ks_pvalue = ks_2samp(
            ref_values, cur_values
        )

        psi = calculate_psi(ref_values, cur_values)

        drift_detected = (
            psi >= PSI_THRESHOLD
            or ks_pvalue < KS_PVALUE_THRESHOLD
        )

        results.append({
            "feature": feature,
            "type": "numeric",
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "psi": psi,
            "drift_detected": bool(drift_detected),
        })

    for feature in CATEGORICAL_FEATURES:
        psi = calculate_categorical_psi(
            reference[feature], current[feature]
        )

        results.append({
            "feature": feature,
            "type": "categorical",
            "ks_statistic": None,
            "ks_pvalue": None,
            "psi": psi,
            "drift_detected": bool(
                psi >= PSI_THRESHOLD
            ),
        })

    return results


def simulate_shift(current):
    """Create a shifted copy without changing the original dataset."""

    shifted = current.copy()
    rng = np.random.default_rng(RANDOM_SEED)

    # Shift distance by adding 4 km
    shifted["distance_km"] = shifted["distance_km"] + 4

    # Make exactly 25% of weather values heavy_rain
    total_rows = len(shifted)
    heavy_rain_count = int(round(total_rows * 0.25))

    original_weather = (
        current["weather"].fillna("missing").astype(str)
    )

    non_heavy = original_weather[
        original_weather != "heavy_rain"
    ]

    categories = non_heavy.value_counts(normalize=True)

    shifted_weather = rng.choice(
        categories.index.to_numpy(),
        size=total_rows,
        p=categories.to_numpy(),
    )

    heavy_indices = rng.choice(
        total_rows,
        size=heavy_rain_count,
        replace=False,
    )

    shifted_weather[heavy_indices] = "heavy_rain"
    shifted["weather"] = shifted_weather

    return shifted


def save_report(results, filename):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"Report saved: {output_path}")


def print_results(results):
    print(
        pd.DataFrame(results).to_string(index=False)
    )


def main():
    reference = pd.read_csv(DATA_DIR / "train.csv")
    current = pd.read_csv(DATA_DIR / "test.csv")

    # Baseline drift check
    print("\n=== BASELINE DRIFT CHECK ===")

    baseline_results = detect_drift(reference, current)
    print_results(baseline_results)

    save_report(
        baseline_results,
        "drift_baseline.json"
    )

    # Simulated drift check
    print("\n=== SIMULATED DRIFT CHECK ===")

    shifted = simulate_shift(current)

    print(
        "Distance shift: +4 km"
    )

    print(
        "Heavy rain percentage:",
        round(
            (shifted["weather"] == "heavy_rain").mean() * 100,
            2
        ),
        "%"
    )

    shifted_results = detect_drift(reference, shifted)
    print_results(shifted_results)

    save_report(
        shifted_results,
        "drift_simulated.json"
    )

    print("\nDrift detection completed.")


if __name__ == "__main__":
    main()
