
"""
Part B - Stage 3: PyTorch MLP for cancellation-risk prediction.

Uses the fitted Stage 2 preprocessing pipeline.
"""

import sys
import json
import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

STAGE2_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

MODEL_PATH = ROOT / "models" / "cancel_mlp.pt"
LOG_PATH = ROOT / "experiments" / "cancel_mlp_training_log.csv"
RESULT_PATH = ROOT / "experiments" / "cancel_mlp_results.json"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

TRAINING_STEPS_PER_BATCH = 5

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

DEVICE = torch.device("cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

print("=" * 75)
print("PART B - STAGE 3: PYTORCH CANCELLATION MLP")
print("=" * 75)

print("Device:", DEVICE)


# ============================================================
# 3. CHECK FILES
# ============================================================

for path in [
    TRAIN_PATH,
    TEST_PATH,
    STAGE2_MODEL_PATH,
    THRESHOLD_PATH
]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. LOAD DATA AND STAGE 2 PIPELINE
# ============================================================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

stage2_pipeline = joblib.load(STAGE2_MODEL_PATH)

# Reuse the exact fitted preprocessing from Stage 2.
preprocessor = stage2_pipeline.named_steps["preprocessor"]

print("\nDATA INFORMATION")
print("Training rows:", len(train))
print("Testing rows:", len(test))

excluded_columns = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X = train.drop(columns=excluded_columns, errors="ignore").copy()
X_test = test.drop(columns=excluded_columns, errors="ignore").copy()

X_test = X_test.reindex(columns=X.columns)

y = train["cancelled"].astype(int).to_numpy()
y_test = test["cancelled"].astype(int).to_numpy()

print("Number of original features:", X.shape[1])
print("Training cancellations:", int(y.sum()))
print("Testing cancellations:", int(y_test.sum()))


# ============================================================
# 5. TRANSFORM USING THE FITTED STAGE 2 PREPROCESSOR
# ============================================================

print("\nREUSING FITTED STAGE 2 PREPROCESSING")

X_transformed = preprocessor.transform(X)
X_test_transformed = preprocessor.transform(X_test)


def to_dense_float32(matrix):
    """Convert transformed features into dense float32 arrays."""

    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    return np.asarray(matrix, dtype=np.float32)


X_transformed = to_dense_float32(X_transformed)
X_test_transformed = to_dense_float32(X_test_transformed)

input_dim = X_transformed.shape[1]

print("Transformed training shape:", X_transformed.shape)
print("Transformed testing shape:", X_test_transformed.shape)
print("Input feature count:", input_dim)

assert X_transformed.shape[1] == X_test_transformed.shape[1]


# ============================================================
# 6. STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

indices = np.arange(len(y))

train_indices, val_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train = X_transformed[train_indices]
X_val = X_transformed[val_indices]

y_train = y[train_indices]
y_val = y[val_indices]

print("\nTRAIN / VALIDATION SPLIT")
print("Model training rows:", len(y_train))
print("Validation rows:", len(y_val))
print("Training cancellation rate:", round(float(y_train.mean()), 4))
print("Validation cancellation rate:", round(float(y_val.mean()), 4))


# ============================================================
# 7. CREATE PYTORCH DATASETS AND DATALOADERS
# ============================================================

train_features_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

train_target_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
).view(-1, 1)

val_features_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

val_target_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
).view(-1, 1)

test_features_tensor = torch.tensor(
    X_test_transformed,
    dtype=torch.float32
)

train_dataset = TensorDataset(
    train_features_tensor,
    train_target_tensor
)

val_dataset = TensorDataset(
    val_features_tensor,
    val_target_tensor
)

test_dataset = TensorDataset(
    test_features_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=512,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=512,
    shuffle=False
)

print("\nDATALOADER INFORMATION")
print("Training batch size:", BATCH_SIZE)
print("Training batches per epoch:", len(train_loader))
print("Training shuffle: True")


# ============================================================
# 8. DEFINE THE MLP ARCHITECTURE
# ============================================================

class CancellationMLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        self.initialize_weights()

    def initialize_weights(self):

        for layer in self.modules():

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


model = CancellationMLP(input_dim).to(DEVICE)

print("\nMLP ARCHITECTURE")
print(model)


# ============================================================
# 9. PARAMETER COUNT - TWO METHODS
# ============================================================

# Linear layer parameters:
# Layer 1: input_size * 64 weights + 64 biases
# Layer 2: 64 * 32 weights + 32 biases
# Layer 3: 32 * 1 weights + 1 bias

linear_parameters = (
    input_dim * 64 + 64
    + 64 * 32 + 32
    + 32 * 1 + 1
)

# BatchNorm has two trainable parameters per feature:
# gamma (scale) and beta (shift).

batchnorm_parameters = (
    2 * 64
    + 2 * 32
)

formula_parameter_count = (
    linear_parameters + batchnorm_parameters
)

pytorch_parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nPARAMETER COUNT VERIFICATION")

print("Linear layer parameters:", linear_parameters)
print("BatchNorm parameters:", batchnorm_parameters)

print("Parameter count using formula:", formula_parameter_count)
print("Parameter count using PyTorch:", pytorch_parameter_count)

assert formula_parameter_count == pytorch_parameter_count, (
    "Parameter count mismatch!"
)

print("Parameter count assertion PASSED.")


# ============================================================
# 10. CLASS WEIGHTING AND LOSS
# ============================================================

positive_count = int(np.sum(y_train == 1))
negative_count = int(np.sum(y_train == 0))

if positive_count == 0:
    raise ValueError("No positive cancellation examples.")

positive_weight = negative_count / positive_count

pos_weight_tensor = torch.tensor(
    [positive_weight],
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight_tensor
)

print("\nCLASS WEIGHTING")
print("Negative examples:", negative_count)
print("Positive examples:", positive_count)
print("Positive class weight:", round(positive_weight, 4))


# ============================================================
# 11. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)


# ============================================================
# 12. HELPER FUNCTIONS
# ============================================================

def predict_logits(model_to_use, data_loader):

    model_to_use.eval()

    predictions = []

    with torch.no_grad():

        for batch in data_loader:

            batch_X = batch[0].to(DEVICE)

            logits = model_to_use(batch_X).squeeze(1)

            predictions.extend(
                logits.cpu().numpy().tolist()
            )

    return np.asarray(predictions, dtype=np.float64)


def sigmoid(values):

    return 1.0 / (
        1.0 + np.exp(-np.clip(values, -50, 50))
    )


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)]
        ],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_inr": int(total_cost),
        "cost_per_1000_orders_inr": float(cost_per_1000)
    }


# ============================================================
# 13. TRAINING LOOP
# ============================================================

print("\n" + "=" * 75)
print("STARTING MLP TRAINING")
print("=" * 75)

best_val_pr_auc = -np.inf
best_epoch = 0
epochs_without_improvement = 0

best_state = None
training_history = []

early_stopping_trigger = "Maximum epoch limit reached"

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    epoch_loss_total = 0.0
    number_of_batches = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        # Five optimization steps for each mini-batch.
        for _ in range(TRAINING_STEPS_PER_BATCH):

            # Step 1: Zero gradients.
            optimizer.zero_grad()

            # Step 2: Forward pass.
            logits = model(batch_X)

            # Step 3: Calculate loss.
            loss = criterion(logits, batch_y)

            # Step 4: Backward pass.
            loss.backward()

            # Step 5: Update model parameters.
            optimizer.step()

        epoch_loss_total += float(loss.item())
        number_of_batches += 1

    average_epoch_loss = (
        epoch_loss_total / max(number_of_batches, 1)
    )

    # Evaluate validation data without gradient tracking.
    validation_logits = predict_logits(
        model,
        val_loader
    )

    validation_probabilities = sigmoid(validation_logits)

    validation_pr_auc = average_precision_score(
        y_val,
        validation_probabilities
    )

    # Update scheduler using validation PR-AUC.
    scheduler.step(validation_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    training_history.append({
        "epoch": epoch,
        "training_loss": average_epoch_loss,
        "validation_pr_auc": float(validation_pr_auc),
        "learning_rate": float(current_lr)
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Loss: {average_epoch_loss:.5f} | "
        f"Validation PR-AUC: {validation_pr_auc:.5f} | "
        f"LR: {current_lr:.7f}"
    )

    if validation_pr_auc > best_val_pr_auc:

        best_val_pr_auc = float(validation_pr_auc)
        best_epoch = epoch

        best_state = copy.deepcopy(model.state_dict())

        epochs_without_improvement = 0

        # Save only the model weights as required.
        torch.save(best_state, MODEL_PATH)

        print("  Best model weights saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        early_stopping_trigger = (
            f"Stopped at epoch {epoch}: "
            f"validation PR-AUC did not improve for "
            f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
        )

        print("\nEARLY STOPPING TRIGGERED")
        print(early_stopping_trigger)

        break


# ============================================================
# 14. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    LOG_PATH,
    index=False
)

print("\nTRAINING HISTORY SAVED")
print("Path:", LOG_PATH)

print("\nCOMPLETE EPOCH TABLE")
print(history_df.to_string(index=False))

print("\nBest epoch:", best_epoch)
print("Best validation PR-AUC:", round(best_val_pr_auc, 6))
print("Early stopping information:", early_stopping_trigger)


# ============================================================
# 15. RELOAD BEST WEIGHTS INTO A FRESH MODEL
# ============================================================

print("\n" + "=" * 75)
print("MODEL RELOAD VERIFICATION")
print("=" * 75)

reloaded_model = CancellationMLP(input_dim).to(DEVICE)

saved_state = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

reloaded_model.load_state_dict(saved_state)
reloaded_model.eval()

verification_model = CancellationMLP(input_dim).to(DEVICE)
verification_model.load_state_dict(best_state)
verification_model.eval()

original_logits = predict_logits(
    verification_model,
    val_loader
)

reloaded_logits = predict_logits(
    reloaded_model,
    val_loader
)

max_logit_difference = float(
    np.max(np.abs(original_logits - reloaded_logits))
)

print("Maximum validation logit difference:", max_logit_difference)

assert max_logit_difference <= 1e-6, (
    "Reload verification failed!"
)

print("Reload verification PASSED.")


# ============================================================
# 16. LOAD STAGE 2 THRESHOLD
# ============================================================

with open(
    THRESHOLD_PATH,
    "r",
    encoding="utf-8"
) as file:

    threshold_data = json.load(file)

selected_threshold = float(threshold_data["threshold"])

print("\nSTAGE 2 SELECTED THRESHOLD")
print(selected_threshold)


# ============================================================
# 17. EVALUATE MLP ON TEST SET
# ============================================================

print("\n" + "=" * 75)
print("MLP TEST EVALUATION")
print("=" * 75)

mlp_test_logits = predict_logits(
    reloaded_model,
    test_loader
)

mlp_test_probabilities = sigmoid(mlp_test_logits)

mlp_test_metrics = calculate_metrics(
    y_test,
    mlp_test_probabilities,
    selected_threshold
)

print("\nMLP TEST METRICS")

for key, value in mlp_test_metrics.items():
    print(f"{key}: {value}")


# ============================================================
# 18. EVALUATE STAGE 2 LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 75)
print("STAGE 2 LOGISTIC REGRESSION TEST EVALUATION")
print("=" * 75)

stage2_test_probabilities = (
    stage2_pipeline.predict_proba(X)[:, 1]
    if False
    else stage2_pipeline.predict_proba(X_test)[:, 1]
)

stage2_metrics = calculate_metrics(
    y_test,
    stage2_test_probabilities,
    selected_threshold
)

print("\nSTAGE 2 TEST METRICS")

for key, value in stage2_metrics.items():
    print(f"{key}: {value}")


# ============================================================
# 19. MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Stage 2 Logistic Regression",
        "pr_auc": stage2_metrics["pr_auc"],
        "precision": stage2_metrics["precision"],
        "recall": stage2_metrics["recall"],
        "cost_per_1000_orders_inr":
            stage2_metrics["cost_per_1000_orders_inr"]
    },
    {
        "model": "Stage 3 PyTorch MLP",
        "pr_auc": mlp_test_metrics["pr_auc"],
        "precision": mlp_test_metrics["precision"],
        "recall": mlp_test_metrics["recall"],
        "cost_per_1000_orders_inr":
            mlp_test_metrics["cost_per_1000_orders_inr"]
    }
])

print("\n" + "=" * 75)
print("STAGE 2 VS STAGE 3 COMPARISON")
print("=" * 75)

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.5f}"
    )
)


# ============================================================
# 20. MODEL RECOMMENDATION
# ============================================================

if mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]:

    winner = "PyTorch MLP"

else:

    winner = "Stage 2 Logistic Regression"

if (
    mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]
    and
    mlp_test_metrics["cost_per_1000_orders_inr"]
    <= stage2_metrics["cost_per_1000_orders_inr"]
):

    recommendation = (
        "The PyTorch MLP is preferred because it achieved higher "
        "test PR-AUC without increasing operating cost. It can model "
        "nonlinear relationships, but is more complex and less "
        "interpretable than Logistic Regression. Its validation-based "
        "early stopping and checkpoint reload verification passed. "
        "The test set was used only for final comparison."
    )

elif mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]:

    recommendation = (
        "The MLP achieved higher test PR-AUC but its operating cost "
        "was higher. Stage 2 Logistic Regression remains the safer "
        "operational choice under the current false-negative and "
        "false-positive costs. Logistic Regression is also easier "
        "to interpret. Further validation would be needed before "
        "considering the MLP for deployment."
    )

else:

    recommendation = (
        "Stage 2 Logistic Regression remains preferred because the "
        "MLP did not improve test PR-AUC. Logistic Regression is "
        "simpler and more interpretable, and the MLP's added "
        "complexity is not justified by the current results. "
        "Operating costs should also be considered alongside recall "
        "and precision. The test set was used only for final comparison."
    )

print("\nMODEL RECOMMENDATION")
print(recommendation)

print("Recommendation word count:", len(recommendation.split()))


# ============================================================
# 21. SAVE FINAL RESULTS
# ============================================================

results = {
    "model": "PyTorch MLP",

    "architecture": [
        "Linear(input, 64)",
        "BatchNorm1d(64)",
        "ReLU",
        "Linear(64, 32)",
        "BatchNorm1d(32)",
        "ReLU",
        "Linear(32, 1)"
    ],

    "parameter_count": {
        "linear_parameters": int(linear_parameters),
        "batchnorm_parameters": int(batchnorm_parameters),
        "formula_count": int(formula_parameter_count),
        "pytorch_count": int(pytorch_parameter_count),
        "assertion_passed": True
    },

    "training_configuration": {
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "training_steps_per_batch": TRAINING_STEPS_PER_BATCH,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "positive_class_weight": float(positive_weight),
        "best_epoch": int(best_epoch),
        "best_validation_pr_auc": float(best_val_pr_auc),
        "early_stopping_trigger": early_stopping_trigger
    },

    "selected_threshold": selected_threshold,

    "reload_verification": {
        "passed": True,
        "maximum_logit_difference": max_logit_difference
    },

    "stage2_logistic_regression": stage2_metrics,
    "stage3_pytorch_mlp": mlp_test_metrics,

    "recommended_model": winner,
    "recommendation": recommendation,

    "files": {
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "training_log": str(LOG_PATH.relative_to(ROOT))
    }
}

with open(
    RESULT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(results, file, indent=4)

print("\nFINAL RESULTS SAVED")
print(RESULT_PATH)

print("\nMODEL FILE")
print(MODEL_PATH)

print("\nMODEL SIZE (MB)")
print(round(MODEL_PATH.stat().st_size / (1024 * 1024), 4))

print("\n" + "=" * 75)
print("PART B - STAGE 3 COMPLETED")
print("=" * 75)
