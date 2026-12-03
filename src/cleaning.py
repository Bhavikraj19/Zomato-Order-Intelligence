
import pandas as pd


def log_audit(df, step_name):
    """
    Record row count and missing values after each cleaning step.
    Missing values are counted only in the four specified columns.
    """

    columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    row_count = len(df)
    missing_count = df[columns].isna().sum().sum()

    with open("reports/partA_data_audit.md", "a", encoding="utf-8") as file:
        file.write(
            f"| {step_name} | {row_count} | {missing_count} |\n"
        )


def clean_orders(df):
    """
    Clean orders data using the four required cleaning steps.
    """

    df = df.copy()

    # Start a fresh audit report
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as file:
        file.write("# Part A - Data Cleaning Audit\n\n")
        file.write("| Cleaning step | Rows | Missing values |\n")
        file.write("|---|---:|---:|\n")

    # Record raw data
    log_audit(df, "Raw data")

    # STEP 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    log_audit(df, "Step 1 - Remove duplicates")

    # STEP 2: Standardise strings
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({
        "Bangalore": "Bengaluru"
    })

    df["weather"] = df["weather"].replace("NA", pd.NA)

    log_audit(df, "Step 2 - Standardise strings")

    # STEP 3: Correct data types

    # Convert values like INR 1,240 into numbers
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype("string")
        .str.replace(r"[^0-9.-]", "", regex=True)
    )

    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"],
        errors="raise"
    )

    # Parse the two date formats separately
    date_text = df["order_ts"].astype("string").str.strip()

    year_first = pd.to_datetime(
        date_text,
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    day_first = pd.to_datetime(
        date_text,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = year_first.fillna(day_first)

    log_audit(df, "Step 3 - Correct data types")

    # STEP 4: Remove impossible values
    df = df[
        (df["items"] != 0) &
        (df["distance_km"].isna() | (df["distance_km"] > 0))
    ].copy()


    log_audit(df, "Step 4 - Remove impossible values")

    return df

def flag_outliers(train, test):
    """
    Find unusual order values using IQR fences calculated
    from the training set only.
    """

    train = train.copy()
    test = test.copy()

    # Calculate IQR using training data only
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - (1.5 * iqr)
    upper_fence = q3 + (1.5 * iqr)

    # Apply the same fences to both datasets
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_fence) |
        (train["order_value_inr"] > upper_fence)
    ).astype(int)

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_fence) |
        (test["order_value_inr"] > upper_fence)
    ).astype(int)

    # Count flagged rows
    train_count = int(train["is_value_outlier"].sum())
    test_count = int(test["is_value_outlier"].sum())

    print("Training outliers:", train_count)
    print("Testing outliers:", test_count)

    # Add results to the existing audit report
    log_audit(train, "Training - Outlier detection")
    log_audit(test, "Testing - Outlier detection")

    return train, test


def impute_train_test(train, test):
    """
    Fill missing values using training-set statistics only.
    """

    train = train.copy()
    test = test.copy()

    # Find numeric columns
    numeric_columns = train.select_dtypes(
        include="number"
    ).columns

    # Calculate medians from training data only
    medians = train[numeric_columns].median()

    # Apply training medians to both datasets
    train[numeric_columns] = train[numeric_columns].fillna(medians)
    test[numeric_columns] = test[numeric_columns].fillna(medians)

    # Calculate weather mode from training data only
    weather_mode = train["weather"].mode().iloc[0]

    # Fill missing weather values
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    # Check that no missing values remain
    assert train.isna().sum().sum() == 0, "Training data still has missing values!"

    assert test.isna().sum().sum() == 0, "Testing data still has missing values!"

    print("Training missing values:", train.isna().sum().sum())
    print("Testing missing values:", test.isna().sum().sum())

    # Add results to the audit report
    log_audit(train, "Training - Imputation")
    log_audit(test, "Testing - Imputation")

    return train, test
