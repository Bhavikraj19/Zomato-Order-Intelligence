
import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    """
    Create model features using restaurant information
    and restaurant frequencies learned from training data.

    Parameters:
        df: Raw orders DataFrame.
        freq_counts: Dictionary containing training order counts
                     for each restaurant_id.

    Returns:
        DataFrame containing engineered features.
    """

    df = df.copy()

    # 1. Join restaurant information
    restaurants = pd.read_csv("data/restaurants.csv")

    df["restaurant_id"] = pd.to_numeric(
        df["restaurant_id"], errors="coerce"
    )

    restaurants["restaurant_id"] = pd.to_numeric(
        restaurants["restaurant_id"], errors="coerce"
    )

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # 2. Extract hour from order timestamp
    order_time = pd.to_datetime(df["order_ts"], errors="coerce")

    df["hour"] = order_time.dt.hour

    # 3. Peak-hour flag: 19:00 to 21:59
    df["is_peak_hour"] = df["hour"].between(
        19, 21
    ).astype(int)

    # 4. Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # 5. Restaurant frequency encoding
    df["restaurant_order_count"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 6. Rain indicator
    weather = df["weather"].astype("string").str.lower().str.strip()

    df["is_rain"] = weather.isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    # 7. Interaction feature: distance multiplied by rain
    df["distance_rain_interaction"] = (
        pd.to_numeric(df["distance_km"], errors="coerce")
        * df["is_rain"]
    )

    # 8. Binned distance feature
    distance = pd.to_numeric(
        df["distance_km"], errors="coerce"
    )

    df["distance_band"] = pd.cut(
        distance,
        bins=[-np.inf, 3, 8, np.inf],
        labels=["short", "medium", "long"]
    )

    return df
