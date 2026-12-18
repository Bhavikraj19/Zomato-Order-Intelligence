
import pandas as pd

from mlops.fairness import (
    THRESHOLD,
    calculate_group_metrics,
    evaluate_fairness,
)


def test_fairness_uses_existing_threshold():
    assert THRESHOLD == 0.12


def test_group_metrics_calculation():
    actual = [1, 1, 0, 0]
    predicted = [1, 0, 1, 0]

    metrics = calculate_group_metrics(actual, predicted)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fn"] == 1
    assert metrics["selection_rate"] == 0.5
    assert metrics["tpr"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["precision"] == 0.5


def test_fairness_evaluation_covers_all_cities():
    data = pd.read_csv("data/test.csv")

    report = evaluate_fairness(data)

    expected_cities = set(data["city"].dropna().unique())
    actual_cities = set(report["city_metrics"].keys())

    assert actual_cities == expected_cities
    assert report["threshold"] == 0.12


def test_fairness_summary_values_are_valid():
    data = pd.read_csv("data/test.csv")

    report = evaluate_fairness(data)

    assert 0 <= report["demographic_parity_difference"] <= 1
    assert 0 <= report["equal_opportunity_difference"] <= 1
    assert 0 <= report["selection_ratio"] <= 1


def test_group_counts_match_test_dataset():
    data = pd.read_csv("data/test.csv")

    report = evaluate_fairness(data)

    for city, metrics in report["city_metrics"].items():
        expected_count = int((data["city"] == city).sum())
        assert metrics["orders"] == expected_count
