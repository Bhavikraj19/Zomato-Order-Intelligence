
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.modeling import make_eta_pipeline


# 1. Load training data
train = pd.read_csv("data/train.csv")

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

freq_counts = train["restaurant_id"].value_counts().to_dict()


# 2. Reuse the exact ETA validation split
X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# 3. Build and fit Linear Regression pipeline
pipeline = make_eta_pipeline(
    LinearRegression(),
    freq_counts,
    model_family="linear"
)

pipeline.fit(X_fit, y_fit)


# 4. Get the transformed design matrix
feature_step = pipeline.named_steps["features"]
preprocessor = pipeline.named_steps["preprocessor"]

X_features = feature_step.transform(X_fit)
X_processed = preprocessor.transform(X_features)

# Convert sparse matrix to dense if necessary
if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()


# 5. Include intercept column
X_with_intercept = np.column_stack([
    np.ones(X_processed.shape[0]),
    X_processed
])

# Calculate original rank and column count
matrix_rank = np.linalg.matrix_rank(X_with_intercept)
number_of_columns = X_with_intercept.shape[1]


# 6. Check whether is_rain causes rank deficiency
feature_names = list(preprocessor.get_feature_names_out())

rain_feature = "numeric__is_rain"

if rain_feature in feature_names:

    rain_index = feature_names.index(rain_feature)

    X_without_is_rain = np.delete(
        X_with_intercept,
        rain_index + 1,
        axis=1
    )

    rank_without_is_rain = np.linalg.matrix_rank(
        X_without_is_rain
    )

    print("\nRANK CHECK AFTER REMOVING is_rain")
    print("-" * 60)

    print(
        "Rank after removing is_rain:",
        rank_without_is_rain
    )

    print(
        "Columns after removing is_rain:",
        X_without_is_rain.shape[1]
    )

else:
    print("\nThe feature numeric__is_rain was not found.")


# 7. Display original rank diagnostics
print("\n" + "=" * 60)
print("LINEAR MODEL RANK DIAGNOSTICS")
print("=" * 60)

print("Design matrix shape:", X_processed.shape)
print("Columns including intercept:", number_of_columns)
print("Matrix rank:", matrix_rank)

if matrix_rank == number_of_columns:
    print("Result: Full column rank")
else:
    print("Result: Rank deficient")
    print("Some columns are linearly dependent.")


# 8. Get feature names and coefficients
coefficients = pipeline.named_steps["model"].coef_

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    "absolute_coefficient",
    ascending=False
)


# 9. Display top three coefficients
print("\nTOP 3 LINEAR REGRESSION COEFFICIENTS")
print("-" * 60)

print(
    coefficient_df.head(3)[
        ["feature", "coefficient"]
    ].to_string(index=False)
)


# 10. Save results
Path("experiments").mkdir(
    parents=True,
    exist_ok=True
)

coefficient_df.to_csv(
    "experiments/eta_linear_coefficients.csv",
    index=False
)

print("\nSaved:")
print("experiments/eta_linear_coefficients.csv")

print("\nLINEAR DIAGNOSTICS COMPLETED")
