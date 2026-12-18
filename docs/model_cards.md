
# Model Cards — Zomato Order Intelligence Platform

## 1. Delivery Time Prediction Model

### Model Overview
- Model name: ETA Prediction Model
- Algorithm: ElasticNet Regression
- Task: Predict food delivery time in minutes.
- Model file: `models/eta_pipeline.joblib`
- Pipeline steps: Feature preprocessing and ElasticNet regression.

### Intended Use
- Estimate expected delivery time for an order.
- Support delivery planning and customer communication.
- Help operations teams understand delivery-time patterns.

### Evaluation Results

| Metric | Test Result |
|---|---:|
| RMSE | 4.9173 minutes |
| MAE | 3.5314 minutes |
| R² Score | 0.88884 |

### Input Features
- Restaurant ID
- Order timestamp
- City
- Number of items
- Order value
- Delivery distance
- Preparation time
- Rider load
- Weather
- Payment mode
- Promotional usage

### Limitations
- Trained using synthetic data.
- Real-world traffic and unusual weather conditions may affect accuracy.
- Predictions depend on the quality and availability of input features.
- Performance may vary across cities and operating conditions.

### Risks
- Incorrect estimates may create unrealistic customer expectations.
- Operational changes may cause prediction drift.
- Predictions should not be treated as guaranteed delivery times.

### Human Oversight
- Monitor prediction errors regularly.
- Investigate significant changes in delivery patterns.
- Use operational judgment when predictions appear unrealistic.

---

## 2. Cancellation Risk Prediction Model

### Model Overview
- Model name: Cancellation Risk Model
- Algorithm: Logistic Regression
- Task: Predict the probability that an order will be cancelled.
- Model file: `models/cancel_pipeline.joblib`
- Decision threshold: 0.12
- Threshold selection: Five-fold out-of-fold predictions on training data.

### Intended Use
- Identify orders that may require additional attention.
- Help support teams prioritize potentially risky orders.
- Assist operations teams with cancellation prevention.

### Evaluation Results

| Metric | Test Result |
|---|---:|
| Accuracy | 0.8645 |
| Precision | 0.2477 |
| Recall | 0.5223 |
| F1 Score | 0.3361 |
| PR-AUC | 0.3152 |
| ROC-AUC | 0.8046 |
| Cost per 1,000 orders | ₹5,324 |

### Input Features
- Restaurant ID
- Order timestamp
- City
- Number of items
- Order value
- Delivery distance
- Preparation time
- Rider load
- Weather
- Payment mode
- Promotional usage

### Decision Threshold
The cancellation model uses a threshold of 0.12.

An order is flagged as high-risk when its predicted cancellation probability is greater than or equal to 0.12.

The threshold was selected using out-of-fold predictions on training data, not by tuning against the test set.

### Limitations
- Trained using synthetic data.
- Cancellation events may be relatively uncommon.
- Precision is limited, so some flagged orders will not actually be cancelled.
- Model performance may vary across cities and over time.
- Predicted risk does not establish that a customer intends to cancel.

### Risks
- False negatives may cause missed opportunities to prevent cancellations.
- False positives may waste support-team resources.
- Unequal prediction performance across cities may create operational disparities.

### Human Oversight
- High-risk predictions should trigger review or assistance, not automatic punitive action.
- Support staff should consider the order context before intervening.
- Monitor fairness metrics and prediction performance regularly.

---

## 3. Responsible AI and Governance

Both models are decision-support tools.

The platform must:
- Protect customer and operational information.
- Avoid exposing personal information in logs and reports.
- Monitor model performance and data drift.
- Evaluate performance across cities.
- Keep humans involved in important operational decisions.
- Document model limitations and changes.

## 4. Dataset and Evaluation Disclaimer

This project uses synthetic data for educational and demonstration purposes.

Reported evaluation metrics represent performance on the project's held-out test dataset. They do not establish real-world production performance.

Before real-world deployment, models require validation using representative production data, privacy review, fairness assessment, and ongoing monitoring.
