
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "customers.csv"
EXPERIMENTS_DIR = ROOT / "experiments"

EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

K_VALUES = range(2, 8)

RANDOM_STATE = 42
N_INIT = 10


# --------------------------------------------------
# EXACT DUNN INDEX
# --------------------------------------------------

def calculate_dunn_index(distance_matrix, labels):
    """
    Exact Dunn index:

    Minimum distance between points in different clusters
    divided by
    Maximum distance between two points in the same cluster.

    Uses the complete pairwise Euclidean distance matrix.
    """

    unique_clusters = np.unique(labels)

    minimum_intercluster_distance = np.inf
    maximum_intracluster_diameter = 0.0

    cluster_indices = {
        cluster: np.where(labels == cluster)[0]
        for cluster in unique_clusters
    }

    # Find maximum diameter within any cluster
    for cluster in unique_clusters:

        indices = cluster_indices[cluster]

        if len(indices) < 2:
            diameter = 0.0
        else:
            within_distances = distance_matrix[
                np.ix_(indices, indices)
            ]

            diameter = np.max(within_distances)

        maximum_intracluster_diameter = max(
            maximum_intracluster_diameter,
            diameter
        )

    # Find minimum distance between any two different clusters
    for i, cluster_a in enumerate(unique_clusters):

        indices_a = cluster_indices[cluster_a]

        for cluster_b in unique_clusters[i + 1:]:

            indices_b = cluster_indices[cluster_b]

            between_distances = distance_matrix[
                np.ix_(indices_a, indices_b)
            ]

            cluster_minimum = np.min(between_distances)

            minimum_intercluster_distance = min(
                minimum_intercluster_distance,
                cluster_minimum
            )

    if maximum_intracluster_diameter == 0:
        return np.inf

    return (
        minimum_intercluster_distance
        / maximum_intracluster_diameter
    )


# --------------------------------------------------
# LOAD CUSTOMER DATA
# --------------------------------------------------

print("=" * 65)
print("PART C - TASK 1: CUSTOMER SEGMENTATION")
print("=" * 65)

customers = pd.read_csv(DATA_PATH)

print("\nDATA LOADED")
print("Customer rows:", len(customers))
print("Customer columns:", customers.columns.tolist())


# --------------------------------------------------
# CHECK REQUIRED FEATURES
# --------------------------------------------------

missing_features = [
    feature for feature in FEATURES
    if feature not in customers.columns
]

if missing_features:
    raise ValueError(
        f"Missing required features: {missing_features}"
    )

if customers[FEATURES].isnull().any().any():
    raise ValueError(
        "Missing values found in behavioural features. "
        "Inspect the customer dataset before clustering."
    )


# --------------------------------------------------
# STANDARDISE FOUR BEHAVIOURAL FEATURES
# --------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(customers[FEATURES])

print("\nSTANDARDISATION COMPLETE")
print("Features used:", FEATURES)
print("Scaled data shape:", X_scaled.shape)

standardised_df = pd.DataFrame(
    X_scaled,
    columns=FEATURES
)

standardised_df.to_csv(
    EXPERIMENTS_DIR / "partC_customer_standardised.csv",
    index=False
)


# --------------------------------------------------
# COMPUTE EXACT PAIRWISE DISTANCES
# --------------------------------------------------

print("\nCalculating exact pairwise Euclidean distances...")

distance_matrix = squareform(
    pdist(X_scaled, metric="euclidean")
)

print("Distance matrix shape:", distance_matrix.shape)


# --------------------------------------------------
# RUN K-MEANS FOR K = 2 TO 7
# --------------------------------------------------

results = []

all_labels = customers[
    ["customer_id", "city"]
].copy()

print("\nK-MEANS RESULTS")
print("-" * 65)

for k in K_VALUES:

    print(f"\nRunning K-Means for K={k}...")

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=N_INIT,
        random_state=RANDOM_STATE
    )

    labels = kmeans.fit_predict(X_scaled)

    # WCSS: Within-Cluster Sum of Squares
    wcss = kmeans.inertia_

    # Exact Dunn index
    dunn = calculate_dunn_index(
        distance_matrix,
        labels
    )

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn
    })

    all_labels[f"cluster_k{k}"] = labels

    print(f"WCSS:       {wcss:.6f}")
    print(f"Dunn Index: {dunn:.6f}")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

metrics_path = (
    EXPERIMENTS_DIR / "partC_segmentation_metrics.csv"
)

labels_path = (
    EXPERIMENTS_DIR / "partC_customer_cluster_labels.csv"
)

results_df.to_csv(metrics_path, index=False)
all_labels.to_csv(labels_path, index=False)


# --------------------------------------------------
# DISPLAY FINAL TABLE
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL SEGMENTATION COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "WCSS": "{:.6f}".format,
            "Dunn_Index": "{:.6f}".format
        }
    )
)

print("\nFILES SAVED")
print(metrics_path)
print(labels_path)
print(
    EXPERIMENTS_DIR
    / "partC_customer_standardised.csv"
)

print("\nTASK 1 COMPUTATION COMPLETED.")
print(
    "Review the WCSS and Dunn index table "
    "before selecting the final K."
)
