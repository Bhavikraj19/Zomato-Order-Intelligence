# Part B — Stage 3: Neural-Network Challenger

## 1. Objective

The objective of Stage 3 is to build a neural network using PyTorch for cancellation-risk prediction and compare it fairly against the Stage 2 Logistic Regression model.

The positive class is `cancelled = 1`. Since cancellations are relatively rare, the model uses positive-class weighting and Precision-Recall AUC (PR-AUC) as its main validation metric.

The same training and test files and the fitted preprocessing from Stage 2 are reused. The test set is reserved for final model comparison and is not used for training, early stopping, or model selection.

## 2. Data and preprocessing

| Item | Value |
|---|---:|
| Training rows | 9,568 |
| Testing rows | 2,392 |
| Original input features | 11 |
| Transformed training features | 9,036 |
| Transformed test features | 9,036 |
| Training cancellations | 626 |
| Test cancellations | 157 |
| Model-training rows after validation split | 7,654 |
| Validation rows | 1,914 |
| Training cancellation rate | 6.55% |
| Validation cancellation rate | 6.53% |

The fitted `preprocessor` was extracted from `models/cancel_pipeline.joblib`. It contains the Stage 2 numeric imputation and scaling and categorical imputation and one-hot encoding.

The same fitted transformer was applied to the training and test features. The transformed matrices were converted into dense `float32` arrays for PyTorch.

The validation set was created using a stratified 80/20 split with random seed 42.

## 3. Neural-network architecture

The model was implemented by subclassing `torch.nn.Module`.

| Layer | Operation | Output units |
|---|---|---:|
| Input | Preprocessed features | 9,036 |
| Hidden layer 1 | Linear → BatchNorm → ReLU | 64 |
| Hidden layer 2 | Linear → BatchNorm → ReLU | 32 |
| Output | Linear | 1 |

The output layer does not use Batch Normalisation or ReLU. It produces logits for `BCEWithLogitsLoss`.

He (Kaiming) initialisation was applied to the linear-layer weights, and linear-layer biases were initialised to zero.

### Parameter-count verification

The parameter count was calculated independently using a formula and PyTorch.

**Linear layer parameters:**

- First layer: (9,036 × 64) + 64 = 578,368
- Second layer: (64 × 32) + 32 = 2,080
- Output layer: (32 × 1) + 1 = 33
- Total linear parameters = 580,481

**Batch Normalisation parameters:**

- First BatchNorm: 64 scale + 64 shift = 128
- Second BatchNorm: 32 scale + 32 shift = 64
- Total BatchNorm parameters = 192

| Method | Parameter count |
|---|---:|
| Formula calculation | 580,673 |
| `sum(p.numel() for p in model.parameters())` | 580,673 |

The assertion confirmed that both counts are equal.

## 4. Training configuration

| Setting | Value |
|---|---|
| Loss function | BCEWithLogitsLoss |
| Class weighting | Positive class weighted |
| Positive class weight | 14.2774 |
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 256 |
| DataLoader shuffle | True |
| Optimisation steps per batch | 5 |
| Validation split | 20%, stratified |
| Random seed | 42 |
| Learning-rate scheduler | ReduceLROnPlateau |
| Early-stopping metric | Validation PR-AUC |
| Early-stopping patience | 8 epochs |
| Maximum epochs | 60 |

The positive class weight was calculated as:

`negative training examples / positive training examples`

`7153 / 501 = 14.2774`

Five optimisation steps were performed for each mini-batch in this order:

1. Zero gradients.
2. Forward pass.
3. Calculate loss.
4. Backward pass.
5. Optimiser step.

Validation evaluation was performed with gradient tracking disabled.

## 5. Training history

The scheduler reduced the learning rate when validation PR-AUC stopped improving. Training stopped early after eight consecutive epochs without improvement.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|
| 1 | 0.826979 | 0.244883 | 0.00100 |
| 2 | 0.257641 | 0.170494 | 0.00100 |
| 3 | 0.051509 | 0.228348 | 0.00100 |
| 4 | 0.019000 | 0.262212 | 0.00100 |
| 5 | 0.009442 | 0.251908 | 0.00100 |
| 6 | 0.006161 | 0.229315 | 0.00100 |
| 7 | 0.004472 | 0.252752 | 0.00100 |
| 8 | 0.003028 | 0.248393 | 0.00050 |
| 9 | 0.002477 | 0.236652 | 0.00050 |
| 10 | 0.002098 | 0.241993 | 0.00050 |
| 11 | 0.001780 | 0.239045 | 0.00050 |
| 12 | 0.001538 | 0.237427 | 0.00025 |

**Best epoch:** 4

**Best validation PR-AUC:** 0.262212

**Early stopping:** Triggered at epoch 12 because validation PR-AUC did not improve for eight consecutive epochs.

The learning rate was reduced from 0.001 to 0.0005 at epoch 8 and then to 0.00025 at epoch 12.

## 6. Model saving and reload verification

The best model weights were saved to:

`models/cancel_mlp.pt`

A fresh instance of the same architecture was created, and the saved weights were loaded into it.

The validation logits from the original best model and the reloaded model were compared.

| Verification | Result |
|---|---:|
| Maximum validation logit difference | 0.0 |
| Required tolerance | 0.000001 |
| Assertion | Passed |

The model file size was approximately **2.2214 MB**, which is below the 25 MB requirement.

## 7. Stage 2 versus Stage 3 comparison

The Stage 2 threshold was selected using training out-of-fold predictions and was fixed at **0.12**. The same threshold was applied to both models. Neither model was tuned using the test set.

Both models were evaluated on the same 2,392 test orders.

| Metric | Stage 2 Logistic Regression | Stage 3 PyTorch MLP |
|---|---:|---:|
| Accuracy | 0.86455 | 0.66221 |
| Precision | 0.24773 | 0.12195 |
| Recall | 0.52229 | 0.66879 |
| PR-AUC | **0.31522** | 0.24597 |
| ROC-AUC | 0.80463 | 0.73384 |
| Cost per 1,000 orders | **₹5,324.00** | ₹7,349.50 |

### Confusion matrices

**Stage 2 Logistic Regression**

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actually not cancelled | 1,986 | 249 |
| Actually cancelled | 75 | 82 |

**Stage 3 PyTorch MLP**

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actually not cancelled | 1,479 | 756 |
| Actually cancelled | 52 | 105 |

The MLP achieved higher recall, detecting more actual cancellations. However, it also produced many more false positives, reducing its precision and accuracy.

The MLP's estimated cost was ₹7,349.50 per 1,000 orders, compared with ₹5,324.00 for Logistic Regression. This is approximately ₹2,025.50 more per 1,000 orders.

## 8. Final recommendation

Stage 2 Logistic Regression is recommended for serving.

Although the Stage 3 PyTorch MLP achieved higher recall (0.6688 compared with 0.5223), Logistic Regression performed better on the primary evaluation metrics:

- Higher PR-AUC: 0.3152 compared with 0.2460.
- Higher ROC-AUC: 0.8046 compared with 0.7338.
- Higher accuracy: 0.8645 compared with 0.6622.
- Lower estimated business cost: ₹5,324.00 compared with ₹7,349.50 per 1,000 orders.

The MLP generated more false positives, resulting in a higher estimated business cost despite identifying more cancelled orders.

Therefore, Logistic Regression provides the better balance of ranking performance and business cost for this project.

The MLP remains a useful neural-network challenger, but it does not outperform the selected Logistic Regression model on the primary PR-AUC metric or the business-cost evaluation.

The final serving model remains:

`models/cancel_pipeline.joblib`

The MLP challenger weights are retained separately:

`models/cancel_mlp.pt`