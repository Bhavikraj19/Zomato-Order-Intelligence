
"""
Part B - Stage 3: PyTorch MLP for cancellation-risk prediction.

Architecture:
Input -> Linear(64) -> BatchNorm -> ReLU
      -> Linear(32) -> BatchNorm -> ReLU
      -> Linear(1)

Uses:
- Stratified 80:20 train/validation split
- Training-only preprocessing
- Weighted BCE loss
- Adam optimizer
- 5 optimization steps per batch
- ReduceLROnPlateau scheduler
- Early stopping using validation PR-AUC
- Best checkpoint saving and reload verification
- Comparison against the Stage 2 Logistic Regression model
"""

import sys
import json
import copy
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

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

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print("=" * 75)
print("PART B - STAGE 3: PYTORCH CANCELLATION MLP")
print("=" * 75)

print("\nDevice:", DEVICE)


# ============================================================
# 3. CHECK REQUIRED FILES
# ============================================================

required_files = [
    TRAIN_PATH,
    TEST_PATH,
    STAGE2_MODEL_PATH,
    THRESHOLD_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# ============================================================
# 4. LOAD DATA
# ============================================================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("\nDATA LOADED")

print("Training rows:", len(train))
print("Testing rows:", len(test))

if "cancelled" not in train.columns:
    raise ValueError("Training target 'cancelled' is missing.")

if "cancelled" not in test.columns:
    raise ValueError("Testing target 'cancelled' is missing.")


# ============================================================
# 5. SEPARATE FEATURES AND TARGET
# ============================================================

excluded_columns = [
    "order_id",
    "customer_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier"
]

X = train.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

X_test = test.drop(
    columns=excluded_columns,
    errors="ignore"
).copy()

X_test = X_test.reindex(columns=X.columns)

y = train["cancelled"].astype(int).to_numpy()
y_test = test["cancelled"].astype(int).to_numpy()

print("\nFEATURE INFORMATION")

print("Number of features:", X.shape[1])
print("Training cancellations:", int(y.sum()))
print("Testing cancellations:", int(y_test.sum()))

print("Training cancellation rate:", round(float(y.mean()), 4))
print("Testing cancellation rate:", round(float(y_test.mean()), 4))


# ============================================================
# 6. STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTRAIN / VALIDATION SPLIT")

print("Model training rows:", len(X_train))
print("Validation rows:", len(X_val))

print(
    "Model training cancellation rate:",
    round(float(y_train.mean()), 4)
)

print(
    "Validation cancellation rate:",
    round(float(y_val.mean()), 4)
)


# ============================================================
# 7. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# ============================================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

print("\nNUMERIC FEATURES")
print(numeric_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)


# ============================================================
# 8. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "onehot",
        OneHotEncoder(handle_unknown="ignore")
    )
])

transformers = []

if numeric_features:

    transformers.append(
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        )
    )

if categorical_features:

    transformers.append(
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)

print("\nFITTING PREPROCESSOR ON MODEL TRAINING DATA ONLY")

preprocessor.fit(X_train)

X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)


# ============================================================
# 9. KEEP TRANSFORMED DATA SPARSE
# ============================================================

def convert_to_sparse(matrix):
    """
    Convert transformed data into CSR sparse format.

    This avoids converting the entire one-hot encoded
    dataset into a large dense matrix.
    """

    if sp.issparse(matrix):
        return matrix.tocsr().astype(np.float32)

    return sp.csr_matrix(
        np.asarray(matrix, dtype=np.float32)
    )


X_train_transformed = convert_to_sparse(
    X_train_transformed
)

X_val_transformed = convert_to_sparse(
    X_val_transformed
)

X_test_transformed = convert_to_sparse(
    X_test_transformed
)

input_dim = X_train_transformed.shape[1]

print("\nTRANSFORMED FEATURE INFORMATION")

print("Input dimensions:", input_dim)
print("Training matrix:", X_train_transformed.shape)
print("Validation matrix:", X_val_transformed.shape)
print("Testing matrix:", X_test_transformed.shape)


# ============================================================
# 10. DEFINE THE MLP ARCHITECTURE
# ============================================================

class CancellationMLP(nn.Module):
    """
    Neural network for binary cancellation prediction.
    """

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
        """
        He initialization for linear layers.
        """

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
# 11. CLASS WEIGHTING
# ============================================================

positive_count = int(np.sum(y_train == 1))
negative_count = int(np.sum(y_train == 0))

if positive_count == 0:
    raise ValueError("No positive cancellation examples in training split.")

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
# 12. OPTIMIZER AND LEARNING RATE SCHEDULER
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
# 13. HELPER FUNCTIONS
# ============================================================

def get_dense_batch(matrix, indices):
    """
    Convert only the requested sparse batch to dense format.
    """

    batch = matrix[indices].toarray()

    return torch.tensor(
        batch,
        dtype=torch.float32,
        device=DEVICE
    )


def predict_logits(model_to_use, matrix, batch_size=512):
    """
    Predict raw logits using no_grad evaluation.
    """

    model_to_use.eval()

    all_logits = []

    with torch.no_grad():

        for start in range(0, matrix.shape[0], batch_size):

            end = min(
                start + batch_size,
                matrix.shape[0]
            )

            batch_indices = np.arange(start, end)

            batch = get_dense_batch(
                matrix,
                batch_indices
            )

            logits = model_to_use(batch).squeeze(1)

            all_logits.extend(
                logits.cpu().numpy().tolist()
            )

    return np.asarray(all_logits, dtype=np.float64)


def sigmoid(values):
    """
    Convert raw logits into probabilities.
    """

    return 1.0 / (1.0 + np.exp(-np.clip(values, -50, 50)))


def calculate_metrics(y_true, probabilities, threshold):
    """
    Calculate classification metrics and cancellation cost.
    """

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
        +
        fp * FALSE_POSITIVE_COST
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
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

        "cost_per_1000_orders_inr": float(
            cost_per_1000
        )
    }


# ============================================================
# 14. TRAINING LOOP
# ============================================================

print("\n" + "=" * 75)
print("STARTING MLP TRAINING")
print("=" * 75)

best_val_pr_auc = -np.inf
best_epoch = 0
epochs_without_improvement = 0

best_state = None

training_history = []

number_of_training_rows = len(y_train)

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    shuffled_indices = np.random.permutation(
        number_of_training_rows
    )

    epoch_loss_total = 0.0
    number_of_batches = 0

    for start in range(
        0,
        number_of_training_rows,
        BATCH_SIZE
    ):

        batch_indices = shuffled_indices[
            start:start + BATCH_SIZE
        ]

        # Avoid a batch of one because BatchNorm needs
        # more than one observation during training.
        if len(batch_indices) < 2:
            continue

        batch_X = get_dense_batch(
            X_train_transformed,
            batch_indices
        )

        batch_y = torch.tensor(
            y_train[batch_indices],
            dtype=torch.float32,
            device=DEVICE
        ).view(-1, 1)

        # Five optimization steps for each batch.
        batch_loss = 0.0

        for _ in range(TRAINING_STEPS_PER_BATCH):

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            optimizer.step()

            batch_loss = float(loss.item())

        epoch_loss_total += batch_loss
        number_of_batches += 1

    average_epoch_loss = (
        epoch_loss_total / max(number_of_batches, 1)
    )

    # Validation prediction without gradient calculation.
    validation_logits = predict_logits(
        model,
        X_val_transformed
    )

    validation_probabilities = sigmoid(
        validation_logits
    )

    validation_pr_auc = average_precision_score(
        y_val,
        validation_probabilities
    )

    # Update learning rate based on validation PR-AUC.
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

    # Save the best model based on validation PR-AUC.
    if validation_pr_auc > best_val_pr_auc:

        best_val_pr_auc = float(validation_pr_auc)
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        checkpoint = {
            "state_dict": best_state,
            "input_dim": input_dim,
            "best_epoch": best_epoch,
            "best_validation_pr_auc": best_val_pr_auc
        }

        torch.save(
            checkpoint,
            MODEL_PATH
        )

        print("  Best model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print(
            "\nEarly stopping triggered. "
            "Validation PR-AUC did not improve."
        )

        break


# ============================================================
# 15. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    LOG_PATH,
    index=False
)

print("\nTRAINING HISTORY SAVED")
print("Path:", LOG_PATH)

print("\nBest epoch:", best_epoch)
print("Best validation PR-AUC:", round(best_val_pr_auc, 6))


# ============================================================
# 16. RELOAD BEST MODEL INTO A FRESH INSTANCE
# ============================================================

print("\n" + "=" * 75)
print("MODEL RELOAD VERIFICATION")
print("=" * 75)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

reloaded_model = CancellationMLP(
    checkpoint["input_dim"]
).to(DEVICE)

reloaded_model.load_state_dict(
    checkpoint["state_dict"]
)

reloaded_model.eval()

# Compare logits from the original best state and reloaded model.
verification_model = CancellationMLP(
    input_dim
).to(DEVICE)

verification_model.load_state_dict(
    best_state
)

verification_model.eval()

original_logits = predict_logits(
    verification_model,
    X_val_transformed
)

reloaded_logits = predict_logits(
    reloaded_model,
    X_val_transformed
)

max_logit_difference = float(
    np.max(
        np.abs(
            original_logits - reloaded_logits
        )
    )
)

print(
    "Maximum validation logit difference:",
    max_logit_difference
)

assert max_logit_difference <= 1e-6, (
    "Reload verification failed: logits do not match."
)

print("Reload verification PASSED.")


# ============================================================
# 17. LOAD STAGE 2 THRESHOLD
# ============================================================

with open(
    THRESHOLD_PATH,
    "r",
    encoding="utf-8"
) as file:

    threshold_data = json.load(file)

selected_threshold = float(
    threshold_data["threshold"]
)

print("\nSTAGE 2 SELECTED THRESHOLD")
print(selected_threshold)


# ============================================================
# 18. EVALUATE MLP ON THE TEST SET
# ============================================================

print("\n" + "=" * 75)
print("MLP TEST EVALUATION")
print("=" * 75)

mlp_test_logits = predict_logits(
    reloaded_model,
    X_test_transformed
)

mlp_test_probabilities = sigmoid(
    mlp_test_logits
)

mlp_test_metrics = calculate_metrics(
    y_test,
    mlp_test_probabilities,
    selected_threshold
)

print("\nMLP TEST METRICS")

for key, value in mlp_test_metrics.items():
    print(f"{key}: {value}")


# ============================================================
# 19. EVALUATE STAGE 2 LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 75)
print("STAGE 2 LOGISTIC REGRESSION TEST EVALUATION")
print("=" * 75)

stage2_pipeline = joblib.load(
    STAGE2_MODEL_PATH
)

stage2_test_probabilities = (
    stage2_pipeline.predict_proba(X_test)[:, 1]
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
# 20. COMPARE THE TWO MODELS
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Stage 2 Logistic Regression",
        "pr_auc": stage2_metrics["pr_auc"],
        "precision": stage2_metrics["precision"],
        "recall": stage2_metrics["recall"],
        "f1": stage2_metrics["f1"],
        "cost_per_1000_orders_inr":
            stage2_metrics["cost_per_1000_orders_inr"]
    },
    {
        "model": "Stage 3 PyTorch MLP",
        "pr_auc": mlp_test_metrics["pr_auc"],
        "precision": mlp_test_metrics["precision"],
        "recall": mlp_test_metrics["recall"],
        "f1": mlp_test_metrics["f1"],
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
# 21. GENERATE MODEL RECOMMENDATION
# ============================================================

if mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]:

    winner = "PyTorch MLP"

elif mlp_test_metrics["pr_auc"] < stage2_metrics["pr_auc"]:

    winner = "Stage 2 Logistic Regression"

else:

    winner = "Both models have equal PR-AUC"

if (
    mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]
    and
    mlp_test_metrics["cost_per_1000_orders_inr"]
    <= stage2_metrics["cost_per_1000_orders_inr"]
):

    recommendation = (
        "The PyTorch MLP is the preferred candidate because it "
        "achieved higher test PR-AUC without increasing the "
        "estimated cancellation cost. It learned nonlinear "
        "relationships between the order features while using "
        "class-weighted training. The model was selected using "
        "validation PR-AUC, and its saved checkpoint passed the "
        "reload verification. The test set was used only for "
        "final comparison. The MLP can be considered for deployment "
        "after further monitoring and validation."
    )

elif (
    mlp_test_metrics["pr_auc"] > stage2_metrics["pr_auc"]
):

    recommendation = (
        "The PyTorch MLP achieved higher test PR-AUC, indicating "
        "better ranking of cancellation risk, but its estimated "
        "cancellation cost was higher. The Stage 2 Logistic "
        "Regression remains the safer operational choice under "
        "the current false-negative and false-positive costs. "
        "The MLP is a useful challenger, but its threshold and "
        "probability calibration should be studied using training "
        "or validation data before deployment."
    )

else:

    recommendation = (
        "The Stage 2 Logistic Regression remains the preferred "
        "model because the PyTorch MLP did not improve test PR-AUC. "
        "The MLP demonstrates a neural-network alternative, but "
        "added complexity is not justified by the current results. "
        "The MLP was trained using a stratified validation split, "
        "early stopping and class-weighted loss. Its saved model "
        "also passed reload verification. The test set was used "
        "only for final evaluation and comparison."
    )

print("\nMODEL RECOMMENDATION")
print(recommendation)


# ============================================================
# 22. SAVE FINAL RESULTS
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
        "best_validation_pr_auc": float(best_val_pr_auc)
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

    json.dump(
        results,
        file,
        indent=4
    )

print("\nFINAL RESULTS SAVED")
print(RESULT_PATH)

print("\nMODEL FILE")
print(MODEL_PATH)

print("\nMODEL SIZE (MB)")
print(
    round(
        MODEL_PATH.stat().st_size / (1024 * 1024),
        4
    )
)

print("\n" + "=" * 75)
print("PART B - STAGE 3 COMPLETED")
print("=" * 75)
