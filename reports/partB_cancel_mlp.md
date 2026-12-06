# Part B – Stage 3: PyTorch Neural Network for Cancellation Risk

## 1. Objective

The objective of Stage 3 was to develop a PyTorch Multi-Layer Perceptron (MLP) to predict whether a Zomato order would be cancelled.

The neural network was developed as a challenger model and compared against the Logistic Regression model selected in Stage 2.

## 2. Dataset and Preprocessing

The same training and testing datasets used in Stage 2 were used.

- Training rows: 9,568
- Testing rows: 2,392
- Training cancellations: 626
- Testing cancellations: 157
- Training cancellation rate: 6.54%
- Testing cancellation rate: 6.56%

A stratified 80:20 split was created from the training dataset for model training and validation.

- Model training rows: 7,654
- Validation rows: 1,914

The following preprocessing was applied:

- Numeric features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and One-Hot Encoding.
- Preprocessing was fitted only on the model-training split.
- The test dataset was kept separate until final evaluation.

The final transformed input contained 7,336 features.

Leakage-related columns such as `refund_issued` and `delivery_time_min` were excluded.

## 3. Neural Network Architecture

The MLP architecture contained:

1. Input layer with 7,336 input features.
2. Hidden layer with 64 neurons.
3. Batch Normalization.
4. ReLU activation.
5. Hidden layer with 32 neurons.
6. Batch Normalization.
7. ReLU activation.
8. Output layer with one neuron.

He initialization was used for the network weights.

## 4. Training Configuration

- Framework: PyTorch
- Device: CPU
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 256
- Positive-class weighted Binary Cross-Entropy loss.
- Positive class weight: 14.2774
- Maximum epochs: 60
- Early stopping patience: 8
- Validation metric: PR-AUC

A learning-rate scheduler was used to reduce the learning rate when validation performance stopped improving.

Validation evaluation was performed without gradient calculation.

## 5. Training Results

The best validation PR-AUC was achieved at epoch 5.

- Best epoch: 5
- Best validation PR-AUC: 0.244819
- Early stopping triggered at epoch 13.

The training history was saved in:

`experiments/cancel_mlp_training_log.csv`

## 6. Model Saving and Reload Verification

The trained model was saved at:

`models/cancel_mlp.pt`

Model size: 1.8065 MB.

A fresh model instance was created and loaded from the saved checkpoint.

Maximum validation logit difference after reloading: 0.0.

The reload verification passed successfully.

## 7. Test Evaluation

The Stage 2 selected threshold of 0.12 was reused without tuning on the test set.

| Metric | MLP Result |
|---|---:|
| Accuracy | 0.6296 |
| Precision | 0.1223 |
| Recall | 0.7516 |
| F1-score | 0.2103 |
| PR-AUC | 0.2418 |
| ROC-AUC | 0.7475 |

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1388 | 847 |
| Actual 1 | 39 | 118 |

Business cost assumptions:

- False Negative cost: ₹120
- False Positive cost: ₹15

MLP cost per 1,000 orders: ₹7,267.98.

## 8. Comparison with Stage 2

Both models were evaluated on the same test set using the same threshold of 0.12.

| Metric | Stage 2 Logistic Regression | Stage 3 PyTorch MLP |
|---|---:|---:|
| PR-AUC | 0.3152 | 0.2418 |
| Precision | 0.2477 | 0.1223 |
| Recall | 0.5223 | 0.7516 |
| F1-score | 0.3361 | 0.2103 |
| Cost per 1,000 orders | ₹5,324.00 | ₹7,267.98 |

The MLP achieved higher recall, detecting more cancelled orders. However, it also generated substantially more false positives.

The Stage 2 Logistic Regression achieved better PR-AUC, precision, F1-score and lower business cost.

## 9. Recommendation

The Stage 2 Logistic Regression remains the preferred cancellation-risk model. Although the PyTorch MLP achieved higher recall, its lower precision and higher false-positive count increased the estimated business cost. Its test PR-AUC was also lower than the Logistic Regression model. The MLP demonstrates a successfully implemented neural-network alternative, including class-weighted loss, validation-based early stopping and checkpoint reload verification. However, the additional model complexity does not provide sufficient improvement for the current business objective. Therefore, the Stage 2 Logistic Regression is recommended for deployment.

## 10. Conclusion

Stage 3 successfully implemented and evaluated a PyTorch MLP for cancellation prediction. The model trained successfully, early stopping selected the best checkpoint, and reload verification passed. The final comparison showed that Logistic Regression remains the stronger model for the current cancellation-risk prediction task.