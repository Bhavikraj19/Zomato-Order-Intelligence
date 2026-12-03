
import pandas as pd

from src.cleaning import clean_orders


# Load raw orders
orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Original rows:", len(orders))

# Clean the orders
cleaned_orders = clean_orders(orders)

print("Cleaned rows:", len(cleaned_orders))


# TASK 3: ASSERTION CHECKS

# 1. Check for duplicate rows
assert not cleaned_orders.duplicated().any(), "Duplicate rows found!"

# 2. Check city names
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

actual_cities = set(cleaned_orders["city"].dropna().unique())

assert actual_cities == expected_cities, "City names are incorrect!"

# 3. Check items are at least 1
assert (cleaned_orders["items"] >= 1).all(), "Invalid item count found!"

# 4. Check distance is positive wherever present
assert (
    cleaned_orders["distance_km"].dropna() > 0
).all(), "Negative or zero distance found!"

# 5. Check all timestamps are parsed
assert cleaned_orders["order_ts"].notna().all(), "Missing or invalid timestamps!"

# 6. Check timestamp range
start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")

assert cleaned_orders["order_ts"].between(
    start_date, end_date
).all(), "Timestamp outside the required date range!"

# 7. Check order value is numeric
assert pd.api.types.is_numeric_dtype(
    cleaned_orders["order_value_inr"]
), "Order value is not numeric!"


# Save cleaned data
cleaned_orders.to_csv(
    "data/orders_cleaned.csv",
    index=False
)

print("\nAll assertion checks passed!")
print("Final cleaned rows:", len(cleaned_orders))
print("Cleaned data saved successfully!")
