# Part B — Stage 3: PyTorch Neural Network for Cancellation Risk

## 1. Objective

The objective of Stage 3 was to develop a PyTorch Multi-Layer Perceptron (MLP) to predict whether a Zomato order would be cancelled.

The MLP was developed as a challenger model and compared against the Logistic Regression model selected in Stage 2.

## 2. Dataset and Preprocessing

The same training and testing datasets used in Stage 2 were used.

- Training rows: 9,568
- Testing rows: 2,392
- Training cancellations: 626
- Testing cancellations: 157
- Training cancellation rate: 6.54%
- Testing cancellation rate: 6.56%

A stratified 80:20 split was created from the training data for model training and validation.

- Model training rows: 7,654
- Validation rows: 1,914

The fitted preprocessing pipeline from Stage 2 was reused to maintain the same transformed feature representation for the challenger comparison.

- Original input features: 11
- Transformed input features: 9,036
- Leakage-related columns such as `refund_issued` and `delivery_time_min` were excluded.

The test dataset was kept separate for final evaluation.

## 3. Neural Network Architecture

The MLP architecture contained:

1. Input layer with 9,036 input features.
2. Hidden layer with 64 neurons.
3. Batch Normalization and ReLU activation.
4. Hidden layer with 32 neurons.
5. Batch Normalization and ReLU activation.
6. Output layer with one neuron.

He (Kaiming) initialization was used for the network weights.

The parameter-count calculation was checked against the actual PyTorch parameter count using an assertion.

## 4. Training Configuration

- Framework: PyTorch
- Device: CPU
- Optimizer: Adam
- Initial learning rate: 0.001
- Weight decay: 0.0001
- Batch size: 256
- Loss: `BCEWithLogitsLoss`
- Positive-class weight: 14.2774
- Maximum epochs: 60
- Early stopping patience: 8
- Validation metric: PR-AUC

A `ReduceLROnPlateau` scheduler reduced the learning rate when validation performance stopped improving.

Validation evaluation was performed without gradient calculation.

## 5. Training Results

The training log is saved at:

`experiments/cancel_mlp_training_log.csv`

The best validation PR-AUC was achieved at epoch 4.

- Best epoch: 4
- Best validation PR-AUC: 0.262212
- Early stopping: training stopped at epoch 12.
- Learning rate reductions: epochs 8 and 12.

The best-performing model checkpoint was saved during training.

## 6. Model Saving and Reload Verification

The trained model was saved at:

`models/cancel_mlp.pt`

- Model file size: 2,329,333 bytes (approximately 2.22 MiB).
- A fresh model instance was created and loaded from the saved checkpoint.
- Maximum logit difference after reloading: 0.0.
- Reload verification tolerance: 1e-6.

The reload consistency assertion passed successfully.

## 7. Test Evaluation

The Stage 2 selected threshold of 0.12 was reused without tuning on the test set.

| Metric | MLP Result |
|---|---:|
| Accuracy | 0.6622 |
| Precision | 0.1220 |
| Recall | 0.6688 |
| F1-score | 0.2100 |
| PR-AUC | 0.2460 |
| ROC-AUC | 0.7338 |

Confusion matrix:

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actually not cancelled | 1,479 | 756 |
| Actually cancelled | 52 | 105 |

Business cost assumptions:

- False Negative cost: ₹120
- False Positive cost: ₹15

MLP estimated cost per 1,000 orders: ₹7,349.50.

## 8. Comparison with Stage 2

Both models were evaluated on the same test set using the same threshold of 0.12.

| Metric | Stage 2 Logistic Regression | Stage 3 PyTorch MLP |
|---|---:|---:|
| Accuracy | 0.8645 | 0.6622 |
| Precision | 0.2477 | 0.1220 |
| Recall | 0.5223 | 0.6688 |
| F1-score | 0.3361 | 0.2100 |
| PR-AUC | 0.3152 | 0.2460 |
| ROC-AUC | 0.8046 | 0.7338 |
| Cost per 1,000 orders | ₹5,324.00 | ₹7,349.50 |

The MLP achieved higher recall, detecting more actual cancellations. However, it also produced many more false positives.

The MLP's estimated cost was approximately ₹2,025.50 higher per 1,000 orders than Logistic Regression.

## 9. Recommendation

The Stage 2 Logistic Regression remains the preferred cancellation-risk model.

Although the PyTorch MLP achieved higher recall, Logistic Regression achieved better PR-AUC, ROC-AUC, precision, accuracy and estimated business cost.

The MLP demonstrates a successfully implemented neural-network challenger with class-weighted loss, validation-based early stopping, learning-rate scheduling and checkpoint reload verification.

However, the additional model complexity did not provide sufficient improvement for the current business objective. Therefore, Logistic Regression remains the recommended serving model.

The final serving model is:

`models/cancel_pipeline.joblib`

The MLP challenger weights are retained separately:

`models/cancel_mlp.pt`

## 10. Conclusion

Stage 3 successfully implemented and evaluated a PyTorch MLP for cancellation prediction.

The training history confirmed that the best validation PR-AUC was achieved at epoch 4. The saved checkpoint passed reload verification.

The final test comparison showed that Logistic Regression remains the stronger model for the current cancellation-risk prediction task, while the MLP serves as a useful neural-network challenger.