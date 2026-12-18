
# Model Selection and Decision Log

## 1. Project Overview

The Zomato Order Intelligence Platform uses machine learning to support:
- Delivery-time prediction.
- Cancellation-risk prediction.
- Customer support assistance.

This document records the major model selection decisions and their reasoning.

---

## 2. ETA Prediction — ElasticNet Regression

### Decision
Selected ElasticNet Regression as the final delivery-time prediction model.

### Reasoning
- Provides strong predictive performance.
- Combines L1 and L2 regularization.
- Helps control model complexity.
- Offers a relatively simple and maintainable pipeline.

### Test Results

| Metric | Result |
|---|---:|
| RMSE | 4.9173 minutes |
| MAE | 3.5314 minutes |
| R² | 0.88884 |

### Final Decision
ElasticNet was selected as the final ETA model based on its test performance and suitability for the project.

---

## 3. Cancellation Risk — Logistic Regression

### Decision
Selected Logistic Regression as the final cancellation-risk model instead of the MLP challenger.

### Reasoning
- Better precision-recall performance.
- Lower estimated operational cost.
- Simpler to interpret and maintain.
- Suitable for probability-based risk classification.

### Model Comparison

| Metric | Logistic Regression | MLP |
|---|---:|---:|
| Test PR-AUC | 0.3152 | 0.2460 |
| Estimated cost per 1,000 orders | ₹5,324 | ₹7,349 |

### Final Decision
Logistic Regression was retained because it performed better on the project's selected evaluation criteria.

---

## 4. Cancellation Threshold Selection

### Decision
The final cancellation-risk threshold is **0.12**.

### Selection Method
- Used five-fold out-of-fold predictions on training data.
- Considered the relative costs of false negatives and false positives.
- False negative cost: ₹120.
- False positive cost: ₹15.
- Did not tune the threshold using the held-out test set.

### Operational Meaning
An order is classified as high-risk when its predicted cancellation probability is greater than or equal to 0.12.

This threshold supports prioritization. It does not mean that the order will definitely be cancelled.

---

## 5. Support Assistant Decisions

### Retrieval
- Embedding model: all-MiniLM-L6-v2.
- Vector database: Chroma.
- Retrieval methods: Dense retrieval, BM25, and Reciprocal Rank Fusion.
- Cross-encoder reranking was evaluated.

### Retrieval Evaluation
The hybrid retrieval and cross-encoder approach achieved Hit@3 of 87.5%, while cross-encoder reranking achieved MRR of 0.8631.

### Safety
- Input guardrails and output sanitization are used.
- Out-of-scope requests are evaluated.
- The assistant should avoid unsupported answers and follow documented help-center information.

---

## 6. Responsible AI Considerations

The selected models are intended for decision support, not automatic punitive decisions.

Key considerations:
- Monitor performance across cities.
- Evaluate data drift.
- Protect personal information.
- Keep human review for high-impact decisions.
- Reassess models when data or operating conditions change.

---

## 7. Final Decision Summary

| Component | Final Selection |
|---|---|
| ETA prediction | ElasticNet Regression |
| Cancellation prediction | Logistic Regression |
| Cancellation threshold | 0.12 |
| Support embeddings | all-MiniLM-L6-v2 |
| Vector database | Chroma |
| Retrieval strategy | Hybrid retrieval with reranking |

## 8. Evaluation Disclaimer

All reported results are based on synthetic project data. These results should not be interpreted as guarantees of real-world production performance.

