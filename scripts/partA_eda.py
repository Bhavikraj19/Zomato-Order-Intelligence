
import pandas as pd
import numpy as np


# =====================================================
# STEP 1: LOAD DATA
# =====================================================

# Imputed training data is used for EDA statistics.
train = pd.read_csv("data/train_imputed.csv")

# Original and cleaned datasets are used for data-quality checks.
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

cleaned = pd.read_csv("data/orders_cleaned.csv")

print("Training rows:", len(train))
print("Raw rows:", len(raw))
print("Cleaned rows:", len(cleaned))


# =====================================================
# STEP 2: SKEWNESS BEFORE AND AFTER LOG TRANSFORMATION
# =====================================================

columns = ["delivery_time_min", "order_value_inr"]

skew_results = []

for column in columns:

    values = pd.to_numeric(train[column], errors="coerce").dropna()

    original_skew = values.skew()

    # Log transformation
    if (values < 0).any():
        raise ValueError(f"{column} contains negative values.")

    log_values = np.log1p(values)

    log_skew = log_values.skew()

    skew_results.append({
        "Feature": column,
        "Skewness Before Log": original_skew,
        "Skewness After Log": log_skew
    })


skew_table = pd.DataFrame(skew_results)

print("\nSKEWNESS ANALYSIS")
print(skew_table.to_string(index=False))


# =====================================================
# STEP 3: TOP 3 CORRELATED FEATURES
# =====================================================

numeric_data = train.select_dtypes(include=np.number)

# Remove target, identifiers and columns that should not
# be treated as ordinary predictive features.
excluded_columns = [
    "delivery_time_min",
    "order_id",
    "customer_id",
    "restaurant_id",
    "cancelled",
    "is_value_outlier"
]

candidate_columns = [
    col for col in numeric_data.columns
    if col not in excluded_columns
]

correlations = numeric_data[candidate_columns].corrwith(
    train["delivery_time_min"]
).dropna()

top_three = correlations.reindex(
    correlations.abs().sort_values(ascending=False).head(3).index
)

correlation_table = pd.DataFrame({
    "Feature": top_three.index,
    "Correlation with Delivery Time": top_three.values
})

print("\nTOP 3 CORRELATED FEATURES")
print(correlation_table.to_string(index=False))


# =====================================================
# STEP 4: DATA QUALITY ANALYSIS
# =====================================================

quality_results = []


# ACCURACY: Invalid item counts and distances
items = pd.to_numeric(raw["items"], errors="coerce")
distance = pd.to_numeric(raw["distance_km"], errors="coerce")

invalid_items = (items <= 0).fillna(False)
invalid_distance = (distance <= 0).fillna(False)

accuracy_defects = int(
    (invalid_items | invalid_distance).sum()
)

quality_results.append({
    "Dimension": "Accuracy",
    "Defect": "Zero or negative item count / distance",
    "Affected Rows": accuracy_defects,
    "Cleaning Step": "Step 4: Remove invalid rows"
})


# COMPLETENESS: Missing values in specified columns
required_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]

missing_cells = int(raw[required_columns].isna().sum().sum())

missing_rows = int(raw[required_columns].isna().any(axis=1).sum())

quality_results.append({
    "Dimension": "Completeness",
    "Defect": f"Missing cells in specified columns: {missing_cells}",
    "Affected Rows": missing_rows,
    "Cleaning Step": "Training-set median/mode imputation"
})


# CONSISTENCY: City names and weather labels
city = raw["city"].astype(str).str.strip()

standard_city = city.replace({
    "Bangalore": "Bengaluru",
    "bangalore": "Bengaluru"
})

inconsistent_cities = int((city != standard_city).sum())

weather = raw["weather"].astype(str).str.strip()

inconsistent_weather = int(
    weather.str.upper().eq("NA").sum()
)

consistency_defects = inconsistent_cities + inconsistent_weather

quality_results.append({
    "Dimension": "Consistency",
    "Defect": (
        f"Inconsistent city labels: {inconsistent_cities}; "
        f"weather NA labels: {inconsistent_weather}"
    ),
    "Affected Rows": consistency_defects,
    "Cleaning Step": "Step 2: Standardize city and weather values"
})


# TIMELINESS: Check order timestamps
date1 = pd.to_datetime(
    raw["order_ts"],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

date2 = pd.to_datetime(
    raw["order_ts"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

parsed_dates = date1.fillna(date2)

outside_range = (
    parsed_dates.isna()
    | (parsed_dates < pd.Timestamp("2026-01-01"))
    | (parsed_dates >= pd.Timestamp("2026-05-01"))
)

timeliness_defects = int(outside_range.sum())

quality_results.append({
    "Dimension": "Timeliness",
    "Defect": "Unparseable or out-of-range order timestamps",
    "Affected Rows": timeliness_defects,
    "Cleaning Step": "Step 2: Parse and validate order timestamps"
})


quality_table = pd.DataFrame(quality_results)

print("\nDATA QUALITY TABLE")
print(quality_table.to_string(index=False))


# =====================================================
# STEP 5: SAVE MARKDOWN REPORT
# =====================================================

report = []

report.append("# Part A - Exploratory Data Analysis\n")

report.append("## 1. Dataset Information\n")
report.append(f"- Training rows: {len(train)}")
report.append(f"- Raw dataset rows: {len(raw)}")
report.append(f"- Cleaned dataset rows: {len(cleaned)}")

report.append("\n## 2. Skewness Before and After Log Transformation\n")
report.append(skew_table.to_markdown(index=False, floatfmt=".6f"))

report.append("\n## 3. Top 3 Correlated Features with Delivery Time\n")
report.append(correlation_table.to_markdown(index=False, floatfmt=".6f"))

report.append("\n## 4. Data Quality Assessment\n")
report.append(quality_table.to_markdown(index=False))

report.append(
    "\n## 5. Interpretation\n"
    "- Positive skewness indicates a longer tail towards higher values.\n"
    "- Negative skewness indicates a longer tail towards lower values.\n"
    "- A smaller absolute skewness after log transformation means "
    "the distribution became more symmetric.\n"
    "- Correlation indicates the strength and direction of a "
    "relationship, not causation.\n"
    "- Data-quality affected-row counts are measured on the raw dataset. "
    "EDA statistics and correlations use training data only.\n"
)

with open("reports/partA_eda.md", "w", encoding="utf-8") as file:
    file.write("\n".join(report))


print("\nReport saved: reports/partA_eda.md")
print("\nTask 7 completed successfully!")
