
import pandas as pd

from mlops.drift import detect_drift, simulate_shift


def test_baseline_has_no_drift():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    results = pd.DataFrame(detect_drift(train, test))

    assert not results["drift_detected"].any()


def test_simulated_distance_drift_is_detected():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    shifted = simulate_shift(test)
    results = pd.DataFrame(detect_drift(train, shifted))

    distance = results[results["feature"] == "distance_km"]
    assert distance["drift_detected"].iloc[0]


def test_simulated_weather_drift_is_detected():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    shifted = simulate_shift(test)
    results = pd.DataFrame(detect_drift(train, shifted))

    weather = results[results["feature"] == "weather"]
    assert weather["drift_detected"].iloc[0]


def test_simulation_does_not_modify_original_data():
    test = pd.read_csv("data/test.csv")
    original = test.copy(deep=True)

    simulate_shift(test)

    pd.testing.assert_frame_equal(test, original)
