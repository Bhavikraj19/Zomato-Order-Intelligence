
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import flag_outliers, impute_train_test


# STEP 1: Load cleaned data
orders = pd.read_csv("data/orders_cleaned.csv")

print("Total cleaned rows:", len(orders))


# STEP 2: Split into 80% training and 20% testing
train, test = train_test_split(
    orders,
    test_size=0.20,
    random_state=42,
    stratify=orders["cancelled"]
)

print("\nTraining rows:", len(train))
print("Testing rows:", len(test))


# STEP 3: Detect outliers using training data only
train, test = flag_outliers(train, test)


# STEP 4: Save original split files with missing values
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\nSaved data/train.csv")
print("Saved data/test.csv")


# STEP 5: Fill missing values using training statistics
train_imputed, test_imputed = impute_train_test(train, test)


# STEP 6: Save imputed files
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("\nSaved data/train_imputed.csv")
print("Saved data/test_imputed.csv")

print("\nTask 4 completed successfully!")
