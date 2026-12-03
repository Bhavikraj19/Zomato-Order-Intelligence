# Part A - Exploratory Data Analysis

## 1. Dataset Information

- Training rows: 9568
- Raw dataset rows: 12400
- Cleaned dataset rows: 11960

## 2. Skewness Before and After Log Transformation

| Feature           |   Skewness Before Log |   Skewness After Log |
|:------------------|----------------------:|---------------------:|
| delivery_time_min |              0.717260 |            -0.073006 |
| order_value_inr   |             10.577801 |             0.674052 |

## 3. Top 3 Correlated Features with Delivery Time

| Feature       |   Correlation with Delivery Time |
|:--------------|---------------------------------:|
| distance_km   |                         0.782005 |
| prep_time_min |                         0.370282 |
| rider_load    |                         0.191450 |

## 4. Data Quality Assessment

| Dimension    | Defect                                               |   Affected Rows | Cleaning Step                               |
|:-------------|:-----------------------------------------------------|----------------:|:--------------------------------------------|
| Accuracy     | Zero or negative item count / distance               |              40 | Step 4: Remove invalid rows                 |
| Completeness | Missing cells in specified columns: 1245             |            1210 | Training-set median/mode imputation         |
| Consistency  | Inconsistent city labels: 76; weather NA labels: 246 |             322 | Step 2: Standardize city and weather values |
| Timeliness   | Unparseable or out-of-range order timestamps         |               0 | Step 2: Parse and validate order timestamps |

## 5. Interpretation
- Positive skewness indicates a longer tail towards higher values.
- Negative skewness indicates a longer tail towards lower values.
- A smaller absolute skewness after log transformation means the distribution became more symmetric.
- Correlation indicates the strength and direction of a relationship, not causation.
- Data-quality affected-row counts are measured on the raw dataset. EDA statistics and correlations use training data only.
