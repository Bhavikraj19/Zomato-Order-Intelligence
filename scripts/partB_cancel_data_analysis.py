
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load datasets
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

TARGET = "cancelled"

print("=" * 60)
print("CANCELLATION DATA ANALYSIS")
print("=" * 60)

# 1. Dataset sizes
print("\n1. DATASET INFORMATION")
print("Training rows:", len(train))
print("Testing rows:", len(test))

# 2. Training cancellation counts
print("\n2. TRAINING CANCELLATION COUNTS")
print(train[TARGET].value_counts().sort_index())

# 3. Training cancellation percentages
print("\n3. TRAINING CANCELLATION PERCENTAGES")
print(
    (train[TARGET].value_counts(normalize=True).sort_index() * 100)
    .round(2)
)

# 4. Test cancellation counts
print("\n4. TEST CANCELLATION COUNTS")
print(test[TARGET].value_counts().sort_index())

# 5. Test cancellation percentages
print("\n5. TEST CANCELLATION PERCENTAGES")
print(
    (test[TARGET].value_counts(normalize=True).sort_index() * 100)
    .round(2)
)

# 6. Baseline: always predict not cancelled
never_cancelled_accuracy = (train[TARGET] == 0).mean()

print("\n6. BASELINE ACCURACY")
print(
    "Always predicting NOT CANCELLED:",
    round(never_cancelled_accuracy * 100, 2),
    "%"
)

# 7. No-skill PR-AUC baseline
positive_rate = train[TARGET].mean()

print("\n7. NO-SKILL PR-AUC BASELINE")
print("Positive class rate:", round(positive_rate, 4))

# 8. Missing values
print("\n8. MISSING VALUES")
print(train.isnull().sum())

print("\nCANCELLATION DATA ANALYSIS COMPLETED.")
