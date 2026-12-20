from fastapi.testclient import TestClient
from app.main import app

p = {
    "restaurant_id": 61,
    "order_ts": "2026-01-22 18:56:00",
    "city": "Hyderabad",
    "items": 3,
    "order_value_inr": 566.0,
    "distance_km": 3.63,
    "prep_time_min": 15.9,
    "rider_load": 1.0,
    "weather": "rain",
    "payment_mode": "card",
    "promo_used": 0
}

with TestClient(app) as c:
    print("ETA:", c.post("/predict/eta", json=p).json())
    print("CANCEL:", c.post("/predict/cancel-risk", json=p).json())
