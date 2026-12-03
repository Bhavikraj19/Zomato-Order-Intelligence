
import pandas as pd


# STEP 1: Load the three datasets
train = pd.read_csv("data/train_imputed.csv")

restaurants = pd.read_csv("data/restaurants.csv")

customers = pd.read_csv("data/customers.csv")

print("Training orders:", len(train))
print("Restaurants:", len(restaurants))
print("Customers:", len(customers))


# STEP 2: Remove customers.city to avoid duplicate city columns
customers = customers.drop(columns=["city"])


# STEP 3: Merge orders with restaurants
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant"
)

# Check that every order has a matching restaurant
assert (merged["_merge_restaurant"] == "both").all(), \
    "Some orders have no matching restaurant!"


# STEP 4: Merge with customers
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer"
)

# Check that every order has a matching customer
assert (merged["_merge_customer"] == "both").all(), \
    "Some orders have no matching customer!"


print("\nBoth merges completed successfully!")

# Save merged dataset
merged.to_csv("data/train_merged.csv", index=False)

print("Merged rows:", len(merged))
print("Saved data/train_merged.csv")


# STEP 5: Mean delivery time, order count and cancellation rate
city_weather_table = (
    merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

print("\nDelivery performance by city and weather:")
print(city_weather_table.to_string(index=False))


# STEP 6: Percentage of orders delivered above 60 minutes
merged["above_60_min"] = (
    merged["delivery_time_min"] > 60
).astype(int)

city_delay_table = (
    merged.groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        delayed_orders=("above_60_min", "sum")
    )
    .reset_index()
)

city_delay_table["percentage_above_60"] = (
    city_delay_table["delayed_orders"] /
    city_delay_table["total_orders"] * 100
)

print("\nPercentage of orders above 60 minutes by city:")
print(city_delay_table.to_string(index=False))


# Save summary tables
city_weather_table.to_csv(
    "data/city_weather_summary.csv",
    index=False
)

city_delay_table.to_csv(
    "data/city_delay_summary.csv",
    index=False
)

print("\nTask 5 completed successfully!")
