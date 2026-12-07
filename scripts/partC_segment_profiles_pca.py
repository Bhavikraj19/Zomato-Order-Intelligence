
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "customers.csv"

LABELS_PATH = (
    ROOT / "experiments" / "partC_customer_cluster_labels.csv"
)

STANDARDISED_PATH = (
    ROOT / "experiments" / "partC_customer_standardised.csv"
)

OUTPUT_DIR = ROOT / "experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

CHOSEN_K = 3


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("PART C - TASK 2: SEGMENT PROFILES AND PCA")
print("=" * 70)

customers = pd.read_csv(DATA_PATH)
cluster_labels = pd.read_csv(LABELS_PATH)
standardised = pd.read_csv(STANDARDISED_PATH)

if len(customers) != len(cluster_labels):
    raise ValueError("Customer and cluster-label row counts do not match.")

if not np.allclose(
    customers["customer_id"].to_numpy(),
    cluster_labels["customer_id"].to_numpy()
):
    raise ValueError("Customer IDs do not match between the two files.")

label_column = f"cluster_k{CHOSEN_K}"

if label_column not in cluster_labels.columns:
    raise ValueError(f"Missing cluster column: {label_column}")

customers["segment"] = cluster_labels[label_column].to_numpy()

X_scaled = standardised[FEATURES].to_numpy()

print("\nDATA LOADED")
print("Customers:", len(customers))
print("Chosen K:", CHOSEN_K)


# --------------------------------------------------
# SEGMENT SIZES
# --------------------------------------------------

print("\n" + "=" * 70)
print("SEGMENT SIZES")
print("=" * 70)

segment_sizes = (
    customers["segment"]
    .value_counts()
    .sort_index()
    .rename_axis("segment")
    .reset_index(name="customer_count")
)

segment_sizes["percentage"] = (
    segment_sizes["customer_count"]
    / len(customers)
    * 100
)

print(
    segment_sizes.to_string(
        index=False,
        formatters={"percentage": "{:.2f}%".format}
    )
)

segment_sizes.to_csv(
    OUTPUT_DIR / "partC_segment_sizes.csv",
    index=False
)


# --------------------------------------------------
# ORIGINAL-SCALE FEATURE MEANS
# --------------------------------------------------

print("\n" + "=" * 70)
print("SEGMENT PROFILES: ORIGINAL FEATURE MEANS")
print("=" * 70)

profile_means = (
    customers
    .groupby("segment")[FEATURES]
    .mean()
    .round(4)
)

print(profile_means.to_string())

profile_means.to_csv(
    OUTPUT_DIR / "partC_segment_profile_means.csv"
)


# --------------------------------------------------
# CITY DISTRIBUTION BY SEGMENT
# --------------------------------------------------

print("\n" + "=" * 70)
print("CITY DISTRIBUTION BY SEGMENT")
print("=" * 70)

city_distribution = pd.crosstab(
    customers["segment"],
    customers["city"]
)

print(city_distribution.to_string())

city_distribution.to_csv(
    OUTPUT_DIR / "partC_segment_city_distribution.csv"
)


# --------------------------------------------------
# PCA ON FOUR STANDARDISED FEATURES
# --------------------------------------------------

print("\n" + "=" * 70)
print("PCA ANALYSIS")
print("=" * 70)

pca = PCA(n_components=4)

pca_coordinates = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance)

pca_results = pd.DataFrame({
    "Component": [
        "PC1", "PC2", "PC3", "PC4"
    ],
    "Explained_Variance_Ratio": explained_variance,
    "Cumulative_Explained_Variance": cumulative_variance
})

print("\nEXPLAINED VARIANCE")
print(
    pca_results.to_string(
        index=False,
        formatters={
            "Explained_Variance_Ratio": "{:.6f}".format,
            "Cumulative_Explained_Variance": "{:.6f}".format
        }
    )
)

components_95 = int(
    np.argmax(cumulative_variance >= 0.95) + 1
)

print(
    f"\nComponents needed to retain at least 95% variance: "
    f"{components_95}"
)

pca_results.to_csv(
    OUTPUT_DIR / "partC_pca_explained_variance.csv",
    index=False
)


# --------------------------------------------------
# PCA COORDINATES OF CLUSTER CENTROIDS
# --------------------------------------------------

print("\n" + "=" * 70)
print("PCA COORDINATES OF SEGMENT CENTROIDS")
print("=" * 70)

centroid_rows = []

for segment in sorted(customers["segment"].unique()):

    segment_mask = (
        customers["segment"].to_numpy() == segment
    )

    # Centroid in the four-dimensional standardised feature space
    centroid_scaled = X_scaled[segment_mask].mean(axis=0)

    # Project the centroid into PCA space
    centroid_pca = pca.transform(
        centroid_scaled.reshape(1, -1)
    )[0]

    centroid_rows.append({
        "segment": segment,
        "PC1": centroid_pca[0],
        "PC2": centroid_pca[1]
    })

centroid_df = pd.DataFrame(centroid_rows)

print(
    centroid_df.to_string(
        index=False,
        formatters={
            "PC1": "{:.6f}".format,
            "PC2": "{:.6f}".format
        }
    )
)

centroid_df.to_csv(
    OUTPUT_DIR / "partC_pca_segment_centroids.csv",
    index=False
)


# --------------------------------------------------
# SAVE CUSTOMER PCA COORDINATES
# --------------------------------------------------

customer_pca_df = pd.DataFrame({
    "customer_id": customers["customer_id"],
    "city": customers["city"],
    "segment": customers["segment"],
    "PC1": pca_coordinates[:, 0],
    "PC2": pca_coordinates[:, 1]
})

customer_pca_df.to_csv(
    OUTPUT_DIR / "partC_customer_pca_coordinates.csv",
    index=False
)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("TASK 2 COMPUTATION COMPLETED")
print("=" * 70)

print("\nFILES SAVED:")

files = [
    "partC_segment_sizes.csv",
    "partC_segment_profile_means.csv",
    "partC_segment_city_distribution.csv",
    "partC_pca_explained_variance.csv",
    "partC_pca_segment_centroids.csv",
    "partC_customer_pca_coordinates.csv",
]

for filename in files:
    print(OUTPUT_DIR / filename)

print("\nChosen K:", CHOSEN_K)
print("95% variance components:", components_95)
