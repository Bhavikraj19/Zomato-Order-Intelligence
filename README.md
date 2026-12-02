
# Zomato Order Intelligence Platform

## Project Description

A food delivery intelligence platform that analyzes delivery times,
cancellation risks, restaurant information, customer behavior,
and customer support queries.

## Project Structure

- data/generate_data.py - Generates synthetic project datasets.
- data/orders.csv - Raw food delivery orders.
- data/restaurants.csv - Restaurant information.
- data/customers.csv - Customer information.
- data/anomaly_truth.csv - Ground-truth injected anomaly IDs.
- data/interactions.csv - Customer-restaurant ratings.
- data/tickets.csv - Customer support tickets.
- data/help_center.json - Help center and policy documents.
- data/golden_set.json - Questions and expected documents for retrieval evaluation.

## Orders.csv Data Dictionary

| Column | Description |
|---|---|
| order_id | Unique identifier for an order |
| customer_id | Identifier of the customer |
| restaurant_id | Identifier of the restaurant |
| city | City where the order was placed |
| order_ts | Date and time of the order |
| distance_km | Distance between restaurant and customer |
| prep_time_min | Restaurant food preparation time |
| rider_load | Rider workload |
| weather | Weather conditions |
| items | Number of food items |
| order_value_inr | Total order value in Indian rupees |
| payment_mode | Payment method |
| promo_used | Whether a promotion was used |
| delivery_time_min | Actual delivery time |
| cancelled | Whether the order was cancelled |
| refund_issued | Whether a refund was issued |

## Installation

```bash
pip install -r requirements.txt
```

## Generate Data

```bash
python data/generate_data.py
```

## Note

All datasets are synthetic and generated for academic purposes.
