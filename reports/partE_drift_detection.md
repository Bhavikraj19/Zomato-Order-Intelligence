
# Part E - Task 5: Data Drift Detection

## Objective

Implement a data drift detection system to monitor changes in input feature distributions and identify potential differences between baseline and incoming data.

## Features Monitored

### Numeric Features
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used

### Categorical Features
- weather

## Drift Detection Methods

### 1. Population Stability Index (PSI)

PSI measures the difference between reference and current data distributions.

Threshold:
- PSI >= 0.20: Drift detected.
- PSI < 0.20: No significant drift.

### 2. Kolmogorov-Smirnov Test

The KS test compares numeric feature distributions.

Threshold:
- p-value < 0.05: Drift detected.
- p-value >= 0.05: No significant drift.

Categorical features are evaluated using PSI.

## Baseline Drift Results

The training dataset (9,568 rows) was compared with the test dataset (2,392 rows).

All seven monitored features showed no significant drift.

Report:
`reports/drift_baseline.json`

## Simulated Drift Experiment

Two artificial distribution changes were introduced:

1. Increased every delivery distance by 4 km.
2. Increased the heavy-rain category to exactly 25% of the dataset.

### Results

| Feature | PSI | Drift |
|---|---:|---|
| distance_km | 7.657689 | Detected |
| weather | 0.232358 | Detected |

The remaining features showed no drift.

Report:
`reports/drift_simulated.json`

## Automated Testing

Test file:
`tests/test_drift.py`

Four automated tests passed:

1. Baseline data contains no detected drift.
2. Simulated distance drift is detected.
3. Simulated weather drift is detected.
4. Simulation does not modify the original dataset.

Command:

```bash
python -m pytest tests/test_drift.py -v
```

Result: **4 passed**

## Conclusion

The drift detection system successfully identifies significant changes in numeric and categorical feature distributions.

Baseline data showed stable distributions, while the simulated experiment correctly detected changes in delivery distance and weather.

This provides a foundation for monitoring input data quality and identifying distribution changes before they affect model performance.
