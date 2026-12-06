# Part B – Stage 2: Cancellation-Risk Classification

## 1. Objective

The objective of this stage is to predict whether a Zomato food order will be cancelled.

This is a binary classification problem:

- `0` – Order not cancelled
- `1` – Order cancelled

The main challenge is class imbalance because cancelled orders represent only a small percentage of the dataset.

The model should identify potentially cancelled orders while balancing false positives and false negatives.

## 2. Dataset and Class Distribution

The dataset was divided into training and testing sets.

| Dataset | Total orders | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|---:|
| Training | 9,568 | 8,942 | 626 |
| Testing | 2,392 | 2,235 | 157 |

Class distribution:

- Training cancellation rate: 6.54%
- Testing cancellation rate: 6.56%

### Baseline performance

A dummy classifier that always predicts that an order will not be cancelled achieves:

- Training accuracy: 93.46%
- No-skill PR-AUC baseline: 0.0654

Although the baseline accuracy is high, it fails to identify cancelled orders.

Therefore, accuracy alone is not sufficient for evaluating this classification problem. Precision, recall, F1-score and PR-AUC are also important.

## 3. Data Leakage Demonstration

A Logistic Regression model was intentionally trained using two features:

- `refund_issued`
- `delivery_time_min`

The model achieved a test ROC-AUC of **0.9975**.

However, these features contain information that may only become available after an order has progressed or been cancelled.

Using them at order time would introduce data leakage.

Therefore, both features were excluded from the actual cancellation-risk model.

Other excluded columns:

- `order_id`
- `customer_id`
- `cancelled`
- `is_value_outlier`

The target column `cancelled` was retained separately as the prediction label.

## 4. Logistic Regression Models

Two Logistic Regression models were evaluated:

1. Default Logistic Regression
2. Logistic Regression with `class_weight="balanced"`

### Default Logistic Regression

| Metric | Result |
|---|---:|
| Accuracy | 93.73% |
| Precision | 0.7692 |
| Recall | 0.0637 |
| F1-score | 0.1176 |
| ROC-AUC | 0.8046 |
| PR-AUC | 0.3152 |

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2,232 | 3 |
| Actual 1 | 147 | 10 |

The default model has high precision but very low recall. It identifies only a small proportion of cancelled orders at the default threshold of 0.50.

### Balanced Logistic Regression

| Metric | Result |
|---|---:|
| Accuracy | 87.79% |
| Precision | 0.2680 |
| Recall | 0.4968 |
| F1-score | 0.3482 |
| ROC-AUC | 0.8046 |
| PR-AUC | 0.3086 |

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2,022 | 213 |
| Actual 1 | 79 | 78 |

The balanced model identifies more cancelled orders but also produces more false positives.

### Probability versus class prediction

The model generates a cancellation probability for every order.

A threshold is then used to convert that probability into a class prediction.

For example:

- Probability = 0.02: predicted class 0 at threshold 0.50.
- Probability = 0.45: predicted class 0 at threshold 0.50.
- Probability = 0.86: predicted class 1 at threshold 0.50.

This demonstrates why probability prediction and class prediction are different.

## 5. Five-Fold Stratified Cross-Validation

Six classification approaches were compared using five-fold stratified cross-validation on the training data.

The same folds were used for every model.

SMOTE and ADASYN were applied inside their respective imbalanced-learn pipelines, ensuring that resampling was performed only on training folds.

### Model comparison

| Model | Precision | Recall | F1-score | PR-AUC | PR-AUC Std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.4990 | 0.0495 | 0.0896 | **0.2588** | 0.0330 | 0.7772 |
| Balanced Logistic Regression | 0.2266 | 0.4218 | 0.2946 | 0.2502 | 0.0296 | 0.7759 |
| XGBoost | 0.1757 | 0.5591 | 0.2671 | 0.2465 | 0.0361 | 0.7666 |
| ADASYN Logistic Regression | 0.2681 | 0.3339 | 0.2973 | 0.2453 | 0.0280 | 0.7746 |
| SMOTE Logistic Regression | 0.2643 | 0.3371 | 0.2961 | 0.2453 | 0.0294 | 0.7754 |
| Balanced Random Forest | 0.1411 | 0.6822 | 0.2337 | 0.2255 | 0.0329 | 0.7584 |

### Best model

Default Logistic Regression achieved the highest mean PR-AUC of 0.2588.

However, the difference between the top models is relatively small.

Balanced Logistic Regression and resampling-based methods provide higher recall, while default Logistic Regression provides higher precision.

The final model selection was based on mean PR-AUC, as required by the experiment.

**Feature engineering note:** The cross-validation and threshold-optimization experiments used the original `order_ts` column as a categorical feature. The SHAP analysis used engineered hour, day-of-week and month features. These are separate experiments and their feature representations should not be treated as identical.

## 6. Decision Tree Experiments

Decision Tree classification was evaluated using both a full tree and a pruned tree.

The manual calculation of root-node Gini impurity was also verified using an assertion.

### Root Gini impurity

Calculated root Gini impurity:

`0.122292`

The manual calculation matched the implementation.

### Full Decision Tree

| Metric | Result |
|---|---:|
| Training PR-AUC | 1.0000 |
| Testing PR-AUC | 0.0961 |
| Testing ROC-AUC | 0.5894 |
| Tree depth | 57 |
| Leaf nodes | 967 |

The full tree perfectly fits the training data but performs poorly on the testing data. This indicates severe overfitting.

### Pruned Decision Tree

| Metric | Result |
|---|---:|
| Training PR-AUC | 0.2257 |
| Testing PR-AUC | 0.1869 |
| Testing ROC-AUC | 0.7390 |
| Tree depth | 5 |
| Leaf nodes | 28 |

The pruned tree performs better on unseen data and is less complex.

Decision rules were also printed up to a maximum depth of four for interpretability.

## 7. Threshold Optimization

The default classification threshold of 0.50 is not necessarily suitable for an imbalanced classification problem.

A threshold optimization experiment was performed using out-of-fold training probabilities generated through five-fold stratified cross-validation.

The following business costs were assigned:

- False Negative (FN): ₹120
- False Positive (FP): ₹15

The total cost formula was:

`Total Cost = (120 × FN) + (15 × FP)`

Thresholds between 0.05 and 0.95 were evaluated at intervals of 0.01.

### Best threshold

The selected threshold was:

`0.12`

### Out-of-fold training results

| Metric | Threshold 0.12 | Threshold 0.50 |
|---|---:|---:|
| Precision | 0.2217 | 0.4844 |
| Recall | 0.4633 | 0.0495 |
| F1-score | 0.2999 | 0.0899 |
| Total cost | ₹55,590 | ₹71,895 |
| Cost per 1,000 orders | ₹5,809.99 | ₹7,514.11 |

Estimated savings:

`₹1,704.12 per 1,000 orders`

This represents approximately 22.7% lower estimated cost.

These are out-of-fold training estimates. The test set was not used to select the threshold.

The selected threshold was saved in:

`models/cancel_threshold.json`

## 8. SHAP Explainability

SHAP (SHapley Additive exPlanations) was used to understand the features influencing cancellation predictions.

An XGBoost classifier was trained using training data only.

Timestamp information was converted into:

- `order_hour`
- `order_dayofweek`
- `order_month`

The original timestamp column was removed.

The resulting transformed feature count was 22.

### Global top five features

| Rank | Feature | Mean Absolute SHAP |
|---|---|---:|
| 1 | Order value | 0.540687 |
| 2 | Distance | 0.522662 |
| 3 | Rider load | 0.521608 |
| 4 | COD payment | 0.422935 |
| 5 | Promo used | 0.266240 |

These features had the largest average absolute SHAP contributions in the selected sample.

### Individual order explanations

Three training examples were selected.

**High-risk order**

- Training row: 2338
- Cancellation probability: 0.9803
- Actual cancellation: 1

Top SHAP contributions:

| Feature | Contribution |
|---|---:|
| Rider load | +1.818856 |
| Distance | +1.078855 |
| COD payment | +0.818112 |

**Median-risk order**

- Training row: 8018
- Cancellation probability: 0.2134
- Actual cancellation: 0

Top SHAP contributions:

| Feature | Contribution |
|---|---:|
| COD payment | +0.783975 |
| Order value | -0.764641 |
| Rider load | -0.737817 |

**Low-risk order**

- Training row: 7902
- Cancellation probability: 0.0032
- Actual cancellation: 0

Top SHAP contributions:

| Feature | Contribution |
|---|---:|
| Order value | -2.230951 |
| Rider load | -1.094373 |
| Distance | -0.910848 |

Positive SHAP contributions push the model output towards a higher cancellation score, while negative contributions push it towards a lower score.

### SHAP verification

The following checks were completed:

- SHAP additivity verification: PASSED.
- Probability consistency verification: PASSED.
- Maximum additivity error: approximately `0.00000358`.
- Maximum probability consistency error: approximately `0.00000006`.

Generated files:

- `experiments/cancel_shap_global.csv`
- `experiments/cancel_shap_examples.csv`

## 9. Final Cancellation-Risk Model

The final selected classification model is Logistic Regression.

It was trained using the complete training dataset and evaluated on the separate testing dataset.

The selected threshold of 0