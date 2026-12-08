# Part C — Customer Intelligence

## Project: Zomato Order Intelligence Platform

This part develops customer intelligence capabilities using customer segmentation, anomaly detection, and collaborative filtering. The objective is to understand customer behaviour, identify unusual orders, and recommend restaurants based on user preferences.

---

## Task 1 — Customer Segmentation

### 1.1 Dataset and Features

The customer dataset contains 1,800 customers and six columns.

Four numerical features were selected for segmentation:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised before applying K-Means so that differences in their scales would not dominate the clustering process.

### 1.2 K-Means Clustering

K-Means was evaluated for K values from 2 to 7. Each model used 10 initialisations and random seed 42.

WCSS and the exact Dunn index were calculated to evaluate the clustering results.

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

**Selected K = 3.**

K=3 was selected because it provides a strong reduction in WCSS and achieves the highest Dunn index among the tested values. This indicates a useful balance between compact clusters and separation between clusters.

---

## Task 2 — Segment Profiles and PCA

### 2.1 Customer Segment Profiles

The three customer segments were analysed using their original feature values.

| Segment | Customers | Percentage | Monthly Orders | Average Order Value (₹) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 338 | 18.78% | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 1 | 842 | 46.78% | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 2 | 620 | 34.44% | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

### 2.2 Segment Names and Business Actions

**Segment 0 — Late-Night Premium Customers**

These customers have the highest average order value and late-night ordering share. They can be targeted with premium meal combinations and late-night promotions.

**Segment 1 — Low-Engagement Customers**

These customers have the lowest monthly order frequency and average order value. Personalised reactivation offers and relevant restaurant recommendations can encourage repeat orders.

**Segment 2 — Frequent Promo-Responsive Customers**

These customers order most frequently and have the highest promotion usage. Loyalty rewards and personalised offers can help retain them without relying on unnecessary blanket discounts.

### 2.3 Principal Component Analysis (PCA)

PCA was applied to the four standardised customer features.

| Principal Component | Explained Variance |
|---|---:|
| PC1 | 53.4105% |
| PC2 | 40.4573% |
| PC3 | 3.3699% |
| PC4 | 2.7622% |

The first two principal components retain approximately 93.87% of the total variance, while three components retain approximately 97.24%.

The two-dimensional PCA representation is useful for visualising customer segments, but PCA is a linear transformation and may not preserve every complex or business-relevant difference between customers. Some information is lost when reducing the data to two dimensions.

---

## Task 3 — Anomaly Detection

### 3.1 Objective

Anomaly detection was performed to identify unusual orders in the cleaned orders dataset.

The dataset contains 11,960 orders. Ground-truth anomaly information was obtained from `anomaly_truth.csv` by matching order IDs.

There are 120 actual anomalies.

### 3.2 Methods Used

Three anomaly detection methods were evaluated:

1. **Z-score:** Flags orders whose absolute Z-score for `order_value_inr` is greater than 3.
2. **IQR:** Flags orders outside the lower and upper bounds calculated using the interquartile range.
3. **Isolation Forest:** Uses `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`. Missing values were filled using median imputation, with contamination set to 0.01.

### 3.3 Results

| Method | Flagged Orders | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### 3.4 Interpretation

Z-score identified all 120 known anomalies without false positives in this dataset.

IQR also detected all actual anomalies but flagged 36 additional normal orders.

Isolation Forest detected 117 of the 120 actual anomalies, with three false positives.

---

## Task 4 — Sensitivity Analysis and Limitations

### 4.1 Isolation Forest Sensitivity

Isolation Forest was tested using three contamination values while keeping the feature set, median imputation, and random seed unchanged.

| Contamination | Flagged Orders | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### 4.2 Recommended Method and Limitations

Isolation Forest with contamination 0.01 is recommended because it achieves the best balance, with 97.5% precision, 97.5% recall and an F1 score of 0.9750. Although Z-score achieved perfect results on this dataset, `order_value_inr` has a high skewness of 10.577801, making Z-score less reliable when extreme values distort the mean and standard deviation. Isolation Forest provides a strong balance between detecting anomalies and avoiding false alarms.

---

## Task 5 — Item-Based Collaborative Filtering

### 5.1 Dataset Information

The interaction dataset contains user ratings for restaurants.

| Metric | Value |
|---|---:|
| Total ratings | 19,694 |
| Unique users | 2,996 |
| Unique restaurants | 80 |
| Training ratings | 15,755 |
| Testing ratings | 3,939 |
| Matrix sparsity | 91.78% |

Matrix sparsity was calculated as:

**Sparsity = 1 − (Number of observed ratings / Total possible user-restaurant ratings)**

The high sparsity means most users have not rated most restaurants.

### 5.2 Train-Test Split

The ratings were randomly divided into 80% training data and 20% testing data using random seed 42.

The user means and item-item cosine similarities were calculated using only the training ratings. This ensures that held-out ratings do not influence model fitting.

### 5.3 Item-Based Collaborative Filtering

The recommendation model follows these steps:

1. Build a user-restaurant rating matrix using training ratings.
2. Calculate each user's average rating using only their training ratings.
3. Mean-center each user's ratings by subtracting their average.
4. Treat unrated entries as zero in the mean-centered matrix.
5. Calculate cosine similarity between restaurant columns.
6. Predict ratings using the user's mean and the similarity-weighted deviations of their rated restaurants.

For a target restaurant, only positive-similarity restaurants rated by the user are considered. At most 10 neighbours are selected, ordered by highest similarity, with smaller restaurant IDs breaking ties.

If no positive-similarity neighbours are available, the user's mean rating is used. If the user has no training ratings, the global training mean is used.

### 5.4 Prediction Formula

The predicted rating is:

**Predicted Rating = User Mean + (Weighted Sum of Centred Neighbour Ratings / Sum of Absolute Similarities)**

The model was evaluated using Root Mean Squared Error (RMSE).

### 5.5 RMSE Comparison

| Model | Test RMSE |
|---|---:|
| Global Mean Predictor | 1.175105 |
| Item-Based Collaborative Filtering | 1.005450 |

Item-based collaborative filtering achieved a lower RMSE than the global mean predictor.

This indicates that using similarities between restaurants and individual user rating patterns improves rating predictions compared with predicting the same global average for every user. Despite the high matrix sparsity of 91.78%, the item-based approach provides useful predictive information.

### 5.6 Top-5 Restaurant Recommendations

After evaluation, the model was refitted using the complete interactions dataset.

Restaurants already rated by each user were excluded from their recommendation candidates. Predictions were rounded to six decimal places, sorted in descending order, and ties were resolved using the smaller restaurant ID.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

User 3 receives the same predicted rating for these recommendations because the model falls back to the user's mean rating when no positive-similarity neighbours are available. Restaurant IDs are ordered ascending to resolve the equal predicted ratings.

---

## Final Conclusion

Part C successfully developed three customer intelligence capabilities:

- **Customer Segmentation:** Divided customers into three meaningful groups and identified business actions for each segment.
- **Anomaly Detection:** Compared Z-score, IQR, and Isolation Forest, including a sensitivity analysis of contamination levels.
- **Collaborative Filtering:** Built an item-based recommendation system that achieved a lower test RMSE than the global mean baseline and generated top-five restaurant recommendations for three users.

These results can help a food delivery platform understand customer behaviour, identify unusual orders, improve customer targeting, and provide personalised restaurant recommendations.

## Generated Files

### Task 1 — Segmentation
- `experiments/partC_segmentation_metrics.csv`
- `experiments/partC_customer_cluster_labels.csv`
- `experiments/partC_customer_standardised.csv`

### Task 2 — Profiles and PCA
- `experiments/partC_segment_sizes.csv`
- `experiments/partC_segment_profile_means.csv`
- `experiments/partC_segment_city_distribution.csv`
- `experiments/partC_pca_explained_variance.csv`
- `experiments/partC_pca_segment_centroids.csv`
- `experiments/partC_customer_pca_coordinates.csv`

### Task 3 — Anomaly Detection
- `experiments/partC_anomaly_detection_metrics.csv`
- `experiments/partC_anomaly_detection_predictions.csv`

### Task 4 — Sensitivity Analysis
- `experiments/partC_anomaly_sensitivity.csv`
- `experiments/partC_anomaly_sensitivity_predictions.csv`

### Task 5 — Collaborative Filtering
- `experiments/partC_cf_rmse.csv`
- `experiments/partC_cf_test_predictions.csv`
- `experiments/partC_cf_top5_recommendations.csv`

### Scripts
- `scripts/partC_segmentation.py`
- `scripts/partC_segment_profiles_pca.py`
- `scripts/partC_anomaly_detection.py`
- `scripts/partC_anomaly_sensitivity.py`
- `scripts/partC_collaborative_filtering.py`