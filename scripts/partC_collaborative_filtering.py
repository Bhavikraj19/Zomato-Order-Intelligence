
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "interactions.csv"
EXPERIMENTS_DIR = ROOT / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
TOP_K_NEIGHBOURS = 10
RECOMMENDATION_USERS = [1, 2, 3]
TOP_N_RECOMMENDATIONS = 5


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 75)
print("PART C - TASK 5: ITEM-BASED COLLABORATIVE FILTERING")
print("=" * 75)

interactions = pd.read_csv(DATA_PATH)

required_columns = {"user_id", "restaurant_id", "rating"}

if not required_columns.issubset(interactions.columns):
    raise ValueError(
        f"Dataset must contain these columns: {required_columns}"
    )

if interactions[list(required_columns)].isnull().any().any():
    raise ValueError("Missing values found in interaction data.")

if interactions.duplicated(
    subset=["user_id", "restaurant_id"]
).any():
    raise ValueError("Duplicate user-restaurant pairs found.")

users = sorted(interactions["user_id"].unique())
restaurants = sorted(interactions["restaurant_id"].unique())

n_users = len(users)
n_restaurants = len(restaurants)
n_ratings = len(interactions)

# Matrix sparsity
total_possible_ratings = n_users * n_restaurants
sparsity = 1 - (n_ratings / total_possible_ratings)

print("\nDATASET INFORMATION")
print("Total ratings:", n_ratings)
print("Unique users:", n_users)
print("Unique restaurants:", n_restaurants)
print(f"Matrix sparsity: {sparsity:.6f}")
print(f"Matrix sparsity percentage: {sparsity * 100:.2f}%")


# --------------------------------------------------
# TRAIN-TEST SPLIT
# --------------------------------------------------

indices = np.arange(len(interactions))

train_indices, test_indices = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_data = interactions.iloc[train_indices].copy()
test_data = interactions.iloc[test_indices].copy()

print("\nTRAIN-TEST SPLIT")
print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))


# --------------------------------------------------
# FUNCTION: FIT ITEM-BASED COLLABORATIVE FILTERING
# --------------------------------------------------

def fit_item_based(data, all_users, all_restaurants):

    # User-restaurant rating matrix
    rating_matrix = data.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    rating_matrix = rating_matrix.reindex(
        index=all_users,
        columns=all_restaurants
    )

    # Calculate each user's mean using only available ratings
    user_means = rating_matrix.mean(axis=1)

    # Global mean of the supplied training ratings
    global_mean = float(data["rating"].mean())

    # Mean-center each user's ratings
    centered_matrix = rating_matrix.sub(
        user_means,
        axis=0
    )

    # Unrated entries are treated as zero
    centered_matrix = centered_matrix.fillna(0)

    # Item-item cosine similarity
    similarity_array = cosine_similarity(
        centered_matrix.T
    )

    similarity_matrix = pd.DataFrame(
        similarity_array,
        index=all_restaurants,
        columns=all_restaurants
    )

    return (
        rating_matrix,
        user_means,
        global_mean,
        centered_matrix,
        similarity_matrix
    )


# --------------------------------------------------
# FUNCTION: PREDICT ONE USER-RESTAURANT RATING
# --------------------------------------------------

def predict_rating(
    user_id,
    restaurant_id,
    rating_matrix,
    user_means,
    global_mean,
    similarity_matrix
):

    # If the user has no training ratings, use global mean
    if user_id not in rating_matrix.index:
        return global_mean

    user_mean = user_means.loc[user_id]

    if pd.isna(user_mean):
        return global_mean

    # Restaurants already rated by this user in training
    user_ratings = rating_matrix.loc[user_id].dropna()

    # Keep only positive-similarity neighbours
    neighbours = []

    for neighbour_id, rating in user_ratings.items():

        if neighbour_id == restaurant_id:
            continue

        similarity = similarity_matrix.loc[
            restaurant_id,
            neighbour_id
        ]

        if similarity > 0:
            neighbours.append(
                (neighbour_id, float(rating), float(similarity))
            )

    # Sort by highest similarity.
    # For equal similarities, smaller restaurant ID comes first.
    neighbours.sort(
        key=lambda item: (-item[2], item[0])
    )

    # Keep at most 10 neighbours
    neighbours = neighbours[:TOP_K_NEIGHBOURS]

    # If there are no positive neighbours, use user mean
    if len(neighbours) == 0:
        return float(user_mean)

    numerator = 0.0
    denominator = 0.0

    for neighbour_id, rating, similarity in neighbours:

        centered_rating = rating - user_mean

        numerator += similarity * centered_rating
        denominator += abs(similarity)

    if denominator == 0:
        return float(user_mean)

    prediction = user_mean + numerator / denominator

    return float(prediction)


# --------------------------------------------------
# FIT USING TRAINING DATA ONLY
# --------------------------------------------------

print("\nFITTING MODEL USING TRAINING RATINGS ONLY")

(
    train_matrix,
    train_user_means,
    train_global_mean,
    train_centered_matrix,
    train_similarity
) = fit_item_based(
    train_data,
    users,
    restaurants
)

print("Training global mean:", round(train_global_mean, 6))
print("Training user means calculated.")
print("Item-item cosine similarities calculated.")


# --------------------------------------------------
# TEST RMSE: GLOBAL MEAN PREDICTOR
# --------------------------------------------------

global_predictions = np.full(
    len(test_data),
    train_global_mean,
    dtype=float
)

actual_ratings = test_data["rating"].to_numpy(dtype=float)

global_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        global_predictions
    )
)


# --------------------------------------------------
# TEST RMSE: ITEM-BASED COLLABORATIVE FILTERING
# --------------------------------------------------

item_predictions = []

for row in test_data.itertuples(index=False):

    prediction = predict_rating(
        user_id=row.user_id,
        restaurant_id=row.restaurant_id,
        rating_matrix=train_matrix,
        user_means=train_user_means,
        global_mean=train_global_mean,
        similarity_matrix=train_similarity
    )

    item_predictions.append(prediction)

item_predictions = np.array(
    item_predictions,
    dtype=float
)

item_rmse = np.sqrt(
    mean_squared_error(
        actual_ratings,
        item_predictions
    )
)


# --------------------------------------------------
# DISPLAY TEST RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("TEST RMSE COMPARISON")
print("=" * 75)

print(f"Global mean predictor RMSE: {global_rmse:.6f}")
print(f"Item-based CF RMSE:         {item_rmse:.6f}")

if item_rmse < global_rmse:
    print("Result: Item-based CF has lower RMSE.")
else:
    print("Result: Global mean predictor has lower or equal RMSE.")


# Save test predictions
test_predictions = test_data.copy()

test_predictions["global_mean_prediction"] = global_predictions
test_predictions["item_based_prediction"] = item_predictions

test_predictions.to_csv(
    EXPERIMENTS_DIR / "partC_cf_test_predictions.csv",
    index=False
)


# Save RMSE metrics
rmse_results = pd.DataFrame([
    {
        "Model": "Global Mean",
        "RMSE": global_rmse
    },
    {
        "Model": "Item-Based Collaborative Filtering",
        "RMSE": item_rmse
    }
])

rmse_results.to_csv(
    EXPERIMENTS_DIR / "partC_cf_rmse.csv",
    index=False
)


# --------------------------------------------------
# REFIT USING ALL INTERACTIONS
# --------------------------------------------------

print("\n" + "=" * 75)
print("REFITTING USING ALL INTERACTIONS FOR RECOMMENDATIONS")
print("=" * 75)

(
    full_matrix,
    full_user_means,
    full_global_mean,
    full_centered_matrix,
    full_similarity
) = fit_item_based(
    interactions,
    users,
    restaurants
)

print("Full-data global mean:", round(full_global_mean, 6))


# --------------------------------------------------
# GENERATE TOP-5 RECOMMENDATIONS
# --------------------------------------------------

recommendation_rows = []

for user_id in RECOMMENDATION_USERS:

    if user_id not in full_matrix.index:
        print(f"\nUser {user_id} not found. Skipping.")
        continue

    # Exclude all restaurants already rated by this user
    already_rated = set(
        interactions.loc[
            interactions["user_id"] == user_id,
            "restaurant_id"
        ]
    )

    candidates = [
        restaurant_id
        for restaurant_id in restaurants
        if restaurant_id not in already_rated
    ]

    user_recommendations = []

    for restaurant_id in candidates:

        prediction = predict_rating(
            user_id=user_id,
            restaurant_id=restaurant_id,
            rating_matrix=full_matrix,
            user_means=full_user_means,
            global_mean=full_global_mean,
            similarity_matrix=full_similarity
        )

        # Round to six decimals for ranking and output
        rounded_prediction = round(prediction, 6)

        user_recommendations.append({
            "user_id": user_id,
            "restaurant_id": restaurant_id,
            "predicted_rating": rounded_prediction
        })

    # Highest predicted rating first.
    # Ties are broken by smaller restaurant ID.
    user_recommendations.sort(
        key=lambda item: (
            -item["predicted_rating"],
            item["restaurant_id"]
        )
    )

    top_recommendations = user_recommendations[
        :TOP_N_RECOMMENDATIONS
    ]

    recommendation_rows.extend(top_recommendations)

    print(f"\nTOP 5 RECOMMENDATIONS FOR USER {user_id}")

    for rank, recommendation in enumerate(
        top_recommendations,
        start=1
    ):
        print(
            f"{rank}. Restaurant "
            f"{recommendation['restaurant_id']} "
            f"- Predicted rating: "
            f"{recommendation['predicted_rating']:.6f}"
        )


# --------------------------------------------------
# SAVE RECOMMENDATIONS
# --------------------------------------------------

recommendations_df = pd.DataFrame(
    recommendation_rows,
    columns=[
        "user_id",
        "restaurant_id",
        "predicted_rating"
    ]
)

recommendations_path = (
    EXPERIMENTS_DIR / "partC_cf_top5_recommendations.csv"
)

recommendations_df.to_csv(
    recommendations_path,
    index=False
)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 75)
print("TASK 5 COMPLETED")
print("=" * 75)

print("\nSaved files:")
print(EXPERIMENTS_DIR / "partC_cf_rmse.csv")
print(EXPERIMENTS_DIR / "partC_cf_test_predictions.csv")
print(recommendations_path)

print("\nAll recommendations exclude restaurants already rated by each user.")
