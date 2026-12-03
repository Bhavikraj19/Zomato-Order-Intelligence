
import pandas as pd
import numpy as np


# STEP 1: Load the merged training dataset
df = pd.read_csv("data/train_merged.csv")

print("Total training orders:", len(df))


# STEP 2: Convert columns into NumPy arrays
delivery_time = df["delivery_time_min"].to_numpy()
cities = df["city"].to_numpy()
weather = df["weather"].to_numpy()


# STEP 3: Find percentage of orders above 60 minutes per city
city_names = np.sort(np.unique(cities))

print("\nPercentage of orders above 60 minutes by city:")

numpy_delay_results = {}

for city in city_names:
    city_mask = cities == city

    total_orders = np.sum(city_mask)
    delayed_orders = np.sum(city_mask & (delivery_time > 60))

    percentage = (delayed_orders / total_orders) * 100

    numpy_delay_results[city] = percentage

    print(f"{city}: {percentage:.6f}%")


# STEP 4: Calculate mean delivery time by city and weather
weather_names = np.sort(np.unique(weather))

mean_matrix = np.zeros((len(city_names), len(weather_names)))

for i, city in enumerate(city_names):
    for j, condition in enumerate(weather_names):

        mask = (cities == city) & (weather == condition)

        mean_matrix[i, j] = np.mean(delivery_time[mask])


print("\nMean delivery time matrix:")
print("Cities:", city_names)
print("Weather:", weather_names)
print(mean_matrix)


# STEP 5: Compare NumPy results with Pandas results
pandas_delay = pd.read_csv("data/city_delay_summary.csv")
pandas_weather = pd.read_csv("data/city_weather_summary.csv")

for city in city_names:
    pandas_value = pandas_delay.loc[
        pandas_delay["city"] == city,
        "percentage_above_60"
    ].iloc[0]

    numpy_value = numpy_delay_results[city]

    assert np.isclose(
        pandas_value,
        numpy_value,
        atol=1e-6
    ), f"Delay percentage mismatch for {city}"


for i, city in enumerate(city_names):
    for j, condition in enumerate(weather_names):

        pandas_value = pandas_weather.loc[
            (pandas_weather["city"] == city) &
            (pandas_weather["weather"] == condition),
            "mean_delivery_time"
        ].iloc[0]

        numpy_value = mean_matrix[i, j]

        assert np.isclose(
            pandas_value,
            numpy_value,
            atol=1e-6
        ), f"Mean delivery time mismatch for {city}, {condition}"


print("\nAll NumPy and Pandas comparisons passed!")
print("Task 6 completed successfully!")
