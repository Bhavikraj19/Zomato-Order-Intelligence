
from mlops.human_oversight import (
    MEDIUM_THRESHOLD,
    HIGH_THRESHOLD,
    calculate_risk_band,
    run_human_oversight,
)


def test_low_risk_band():
    assert calculate_risk_band(0.05) == "low"


def test_medium_risk_band():
    assert calculate_risk_band(0.20) == "medium"


def test_high_risk_band():
    assert calculate_risk_band(0.40) == "high"


def test_threshold_boundaries():
    assert calculate_risk_band(MEDIUM_THRESHOLD) == "medium"
    assert calculate_risk_band(HIGH_THRESHOLD) == "high"


def test_risk_thresholds_are_preserved():
    assert MEDIUM_THRESHOLD == 0.12
    assert HIGH_THRESHOLD == 0.30


def test_human_oversight_evaluation():
    report = run_human_oversight()

    assert report["total_orders"] == 2392
    assert report["cancellation_threshold"] == 0.12

    bands = report["risk_bands"]

    assert set(bands.keys()) == {"low", "medium", "high"}

    total_band_orders = sum(
        details["orders"] for details in bands.values()
    )

    assert total_band_orders == report["total_orders"]


def test_cost_calculation():
    report = run_human_oversight()
    metrics = report["overall_metrics"]

    expected_cost = (
        metrics["false_negatives"] * 120
        + metrics["false_positives"] * 15
    )

    assert metrics["total_cost_inr"] == expected_cost


def test_human_oversight_policy():
    report = run_human_oversight()

    assert "No automatic punitive action" in report["oversight_policy"]
