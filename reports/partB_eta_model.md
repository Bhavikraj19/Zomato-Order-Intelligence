# Part B — Stage 1: ETA Regression Model

## 1. Objective

The objective of this stage is to predict the delivery time of a Zomato order using order details, restaurant information, distance, weather, preparation time, rider workload, and time-related features.

The target variable is `delivery_time_min`.

The dataset contains:
- Training rows: 9,568
- Test rows: 2,392

The test dataset was kept separate during model development, cross-validation, hyperparameter tuning, and model selection. It was used for the final evaluation only.

## 2. Data Leakage Register

The following columns were excluded from the ETA model:

| Column | Reason for exclusion |
|---|---|
| `order_id` | Unique order identifier; not a useful generalizable prediction feature |
| `customer_id` | Customer identifier; excluded to avoid relying on high-cardinality identity information |
| `cancelled` | Outcome information that is not appropriate for ETA prediction |
| `refund_issued` | Leakage-prone field associated with cancellation and post-order outcomes |
| `delivery_time_min` | Target variable; must never be included as an input |
| `is_value_outlier` | Data-quality annotation, not an operational input assumed to be available to the prediction service |

### Features retained with serving-time assumptions

- `prep_time_min`: retained under the assumption that the restaurant provides an estimated preparation time when the ETA is calculated. If this value is only known after preparation, it would not be valid for an order-time prediction.
- `rider_load`: retained under the assumption that the current rider workload is available when the ETA is displayed. It must represent current workload, not a future value.
- `order_ts`: converted into hour-based features rather than used as a raw timestamp.
- `restaurant_id`: used for training-set frequency encoding instead of one-hot encoding.

These assumptions must be checked against a real production data pipeline before deployment.

## 3. Feature Engineering

Feature engineering was implemented in `src/features.py` using `build_features(df, freq_counts)`.

The following features were created:

1. **Restaurant information:** joined `restaurants.csv` using `restaurant_id`.
2. **Hour:** extracted from `order_ts`.
3. **Peak-hour flag:** `is_peak_hour` is 1 for hours 19, 20, and 21.
4. **Cyclical hour features:** `hour_sin` and `hour_cos` represent the circular nature of time.
5. **Restaurant frequency:** `restaurant_order_count` is calculated using training-set restaurant frequencies. Unseen restaurants receive 0.
6. **Rain indicator:** `is_rain` identifies rain and heavy-rain conditions.
7. **Interaction feature:** `distance_rain_interaction` combines distance and rain conditions.
8. **Distance bands:** distance is grouped into short (up to 3 km), medium (over 3 km up to 8 km), and long (over 8 km).

The feature engineering function is the first step of the saved scikit-learn pipeline.

## 4. Preprocessing Pipeline

The preprocessing pipeline contains:

- Numerical columns: median imputation followed by standard scaling.
- Categorical columns: most-frequent imputation followed by one-hot encoding.
- Linear models: one-hot encoding uses `drop="first"` and `handle_unknown="ignore"`.
- Tree models: full one-hot encoding is used.

All preprocessing is fitted within the training pipeline to prevent information from validation or test data entering the fitted transformations.

The linear pipeline excludes the numerical `is_rain` feature because it duplicates information represented by the one-hot weather categories. This avoids exact linear dependence in the design matrix.

## 5. Linear Model Diagnostics

The official ETA validation split was created once using:

- `test_size=0.20`
- `random_state=42`

This produced:
- Model-fitting rows: 7,654
- Validation rows: 1,914

The linear design matrix was checked for rank deficiency.

| Diagnostic | Result |
|---|---:|
| Design matrix rows | 7,654 |
| Design matrix columns | 51 |
| Columns including intercept | 52 |
| Matrix rank | 52 |
| Result | Full column rank |

The design matrix has full column rank after removing the redundant `is_rain` feature from the linear pipeline.

### Top three Linear Regression coefficients

| Feature | Coefficient |
|---|---:|
| `weather_heavy_rain` | 14.2487 |
| `distance_km` | 11.3619 |
| `weather_rain` | 6.1155 |

Numerical features are standardized, so numerical coefficients represent the expected change associated with a one-standard-deviation increase in that feature, holding other features constant.

## 6. Linear and KNN Model Comparison

Five-fold cross-validation was performed using shuffled folds with `random_state=42`.

| Model | CV RMSE Mean | CV RMSE Std | Validation RMSE |
|---|---:|---:|---:|
| Linear Regression | 4.8231 | 0.1337 | 4.7923 |
| KNN (k=3) | 7.7004 | 0.2266 | 7.5154 |
| KNN (k=5) | 7.3283 | 0.2011 | 7.1404 |
| KNN (k=7) | 7.1586 | 0.1641 | 6.9300 |
| KNN (k=9) | 7.1018 | 0.1874 | 6.8805 |
| KNN (k=11) | 7.0503 | 0.1930 | 6.7962 |
| KNN (k=13) | 7.0478 | 0.2011 | 6.8037 |
| KNN (k=15) | 7.0414 | 0.1934 | 6.8158 |
| KNN (k=17) | 7.0569 | 0.1974 | 6.8673 |
| KNN (k=19) | 7.0601 | 0.2058 | 6.8618 |
| KNN (k=21) | 7.0766 | 0.2155 | 6.8655 |
| KNN (k=23) | 7.0905 | 0.2136 | 6.8668 |
| KNN (k=25) | 7.1089 | 0.2197 | 6.8580 |
| KNN (k=27) | 7.1256 | 0.2221 | 6.8761 |
| KNN (k=29) | 7.1429 | 0.2219 | 6.8844 |
| KNN (k=31) | 7.1633 | 0.2111 | 6.9015 |

Linear Regression performed substantially better than KNN.

## 7. Regularization Experiments

Ridge, Lasso, and ElasticNet were tested using a logarithmic alpha grid with nine values from 0.0001 to 10,000. ElasticNet also tested multiple `l1_ratio` values.

| Model | Best Parameters | CV RMSE | Validation RMSE |
|---|---|---:|---:|
| Ridge | alpha = 10.0 | 4.8136 | 4.7825 |
| Lasso | alpha = 0.01 | 4.8054 | 4.7802 |
| ElasticNet | alpha = 0.01, l1_ratio = 0.9 | 4.8075 | 4.7793 |

Lasso produced 26 zero-valued coefficients at its selected regularization strength.

ElasticNet achieved the lowest validation RMSE among the evaluated linear-family models and was selected as the final ETA model.

## 8. Tree-Based Model Experiments

### Random Forest baseline

The baseline Random Forest used 400 trees, `max_features=1.0`, `min_samples_leaf=2`, bootstrap sampling, and random state 42.

| Metric | Result |
|---|---:|
| OOB R² | 0.8687 |
| OOB RMSE | 5.2976 |
| Validation RMSE | 5.2559 |

### XGBoost

XGBoost used an official validation split for early stopping, with 30 rounds of early stopping.

- Validation RMSE: 4.9684
- Best iteration: 192

### Random Forest randomized search

RandomizedSearchCV tested 20 configurations with five-fold cross-validation on the official 80% model-fitting split.

Best parameters:

- `n_estimators=500`
- `max_depth=15`
- `max_features=0.7`
- `min_samples_split=10`
- `min_samples_leaf=2`

Results:

- Best CV RMSE: 5.3230
- CV standard deviation: 0.1197
- Validation RMSE: 5.2151

The randomized-search Random Forest did not outperform ElasticNet.

### Tree feature importance

The baseline Random Forest impurity importance highlighted:

1. `distance_km`
2. `prep_time_min`
3. `distance_rain_interaction`
4. `rider_load`
5. `is_peak_hour`

Random Forest permutation importance also identified distance, preparation time, weather, and order time as useful predictive features.

XGBoost gain importance highlighted the distance bands, distance, distance-rain interaction, preparation time, and weather features.

Feature importance describes predictive contribution in these fitted models; it does not establish causation.

The Random Forest baseline and XGBoost did not have five-fold CV results recorded in the experiment log. Their validation results are reported separately rather than presenting missing CV values as measured results.

## 9. Final Model Selection

ElasticNet was selected because it achieved the best validation RMSE among the evaluated candidates.

Selected parameters:

```text
alpha = 0.01
l1_ratio = 0.9
max_iter = 20000
```

The selected model was then retrained on all 9,568 training rows and evaluated on the 2,392 test rows.

### Final test results

| Metric | ElasticNet | Baseline | Random Forest |
|---|---:|---:|---:|
| RMSE | **4.9173** | 14.7496 | 5.3432 |
| MAE | **3.5314** | 11.3617 | 3.9306 |
| R² | **0.8888** | -0.0001 | 0.8688 |

ElasticNet achieved the lowest test RMSE and MAE among these three final comparisons.

The test results were not used to select or tune the model.

## 10. Test Residual Analysis

Residuals were calculated as:

`Actual delivery time - Predicted delivery time`

| Measure | Result |
|---|---:|
| Mean residual | -0.0447 minutes |
| Residual standard deviation | 4.9182 minutes |

The mean residual is close to zero, indicating little overall average prediction bias on the test set. Individual predictions still have meaningful errors.

### RMSE by city

| City | Test rows | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 4.6240 |
| Delhi | 450 | 4.7343 |
| Hyderabad | 426 | 4.9284 |
| Mumbai | 525 | 4.8212 |
| Pune | 473 | 5.4651 |

Pune has the highest city-level RMSE among the reported cities.

### RMSE by distance band

| Distance band | Test rows | RMSE |
|---|---:|---:|
| Short | 950 | 3.5967 |
| Medium | 1,132 | 4.3022 |
| Long | 219 | 5.7890 |
| Missing distance | 91 | 13.7716 |

Prediction errors increase with distance. Orders with missing distance have considerably higher RMSE, showing that missing distance information is an important weakness.

A production system should improve distance-data collection and consider an explicit fallback strategy for orders where distance is unavailable.

## 11. Saved Model and Reproducibility

The final pipeline was saved at:

`models/eta_pipeline.joblib`

- Model size: approximately 0.01 MB
- Maximum permitted size: 25 MB
- Model SHA256:

`3444dc19f013ef5902a3372bc947f6fd47174cd21b72a32e0445b0c18b57bb76`

The saved model was reloaded successfully. Predictions from the original and reloaded model matched within an absolute tolerance of 1e-6 on five test examples.

The experiment log is stored at:

`experiments/experiment_log.csv`

It contains 22 development experiment records and one `FINAL` record. All records share the same training-data SHA256:

`6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

Only the `FINAL` record contains test RMSE, MAE, and R².

## 12. Limitations

1. The dataset is synthetic, so real-world delivery patterns may differ.
2. The model assumes preparation time and rider workload are available at ETA prediction time. This must be verified in a real system.
3. Missing distance is associated with much higher prediction error.
4. Long-distance orders have higher RMSE than short-distance orders.
5. Feature importance indicates predictive relationships, not causal effects.
6. Restaurant frequency encoding may be less reliable for new restaurants or restaurants with very few historical orders.
7. Real deployment would require monitoring prediction errors, data quality, and model drift.

## 13. Conclusion

The ETA regression stage is complete.

ElasticNet was selected with alpha 0.01 and l1_ratio 0.9. It achieved a test RMSE of 4.9173 minutes, MAE of 3.5314 minutes, and R² of 0.8888.

The final model is saved, its hash is recorded, and model reload verification passed.

The results show that distance, preparation time, weather, and rider workload are important predictive inputs. Missing distance remains a major limitation that should be addressed before real-world deployment.