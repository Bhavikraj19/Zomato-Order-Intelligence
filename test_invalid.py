from fastapi.testclient import TestClient
from app.main import app

p = {
    "restaurant_id": 61,
    "order_ts": "2026-01-22 18:56:00",
    "city": "Hyderabad",
    "items": 0,
    "order_value_inr": 566,
    "distance_km": 3.63,
    "prep_time_min": 15.9,
    "rider_load": 1,
    "weather": "rain",
    "payment_mode": "card",
    "promo_used": 0
}

with TestClient(app) as c:
    print("INVALID STATUS:", c.post("/predict/eta", json=p).status_code)
