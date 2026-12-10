## 9. Final Cancellation-Risk Model

The final selected classification model is Logistic Regression.

It was trained using the complete training dataset and evaluated on the separate testing dataset.

The selected decision threshold is 0.12, based on five-fold out-of-fold predictions from the training data using the specified business costs:

- False Negative cost: ₹120
- False Positive cost: ₹15

### Final test performance

| Metric | Result |
|---|---:|
| Accuracy | 0.8645 |
| Precision | 0.2477 |
| Recall | 0.5223 |
| F1-score | 0.3361 |
| PR-AUC | 0.3152 |
| ROC-AUC | 0.8046 |
| Cost per 1,000 orders | ₹5,324.00 |

### Confusion matrix at threshold 0.12

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actually not cancelled | 1,986 | 249 |
| Actually cancelled | 75 | 82 |

At the default threshold of 0.5, the estimated cost was ₹7,393.39 per 1,000 orders. The selected threshold reduced the estimated test cost by ₹2,069.40 per 1,000 orders.

The threshold was selected using training-only out-of-fold predictions. The test set was used only for final evaluation.

### Model artifact and verification

- Saved model: `models/cancel_pipeline.joblib`
- Model size: approximately 0.263 MB
- SHA-256: `08f4db106698d92a2027ff6b9146784cf7024832ed25f5ea5e0705f004cb63ab`
- Reload maximum probability difference: 0.0
- Reload verification: PASSED

The final model and selected threshold are retained for downstream use.

## 10. Conclusion

Logistic Regression was selected as the final cancellation-risk model based on its cross-validation performance and business-cost evaluation.

The threshold of 0.12 provides a better balance between identifying cancelled orders and limiting false-positive costs than the default threshold of 0.5.

The final model passed its save-and-reload verification and is retained as the serving model for the project.