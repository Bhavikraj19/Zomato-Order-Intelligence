
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from app.monitoring import metrics, log_event


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models"

ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"

eta_model = None
cancel_model = None
cancel_threshold = None


# -----------------------------
# Request validation
# -----------------------------

class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(gt=0)
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


# -----------------------------
# Model loading
# -----------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global eta_model, cancel_model, cancel_threshold

    if not ETA_MODEL_PATH.exists():
        raise FileNotFoundError(f"ETA model not found: {ETA_MODEL_PATH}")

    if not CANCEL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Cancellation model not found: {CANCEL_MODEL_PATH}"
        )

    if not CANCEL_THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Cancellation threshold not found: {CANCEL_THRESHOLD_PATH}"
        )

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    with open(CANCEL_THRESHOLD_PATH, "r", encoding="utf-8") as file:
        cancel_threshold = float(json.load(file)["threshold"])

    log_event("models_loaded", eta_model="ElasticNet",
              cancel_model="Logistic Regression")

    yield


# -----------------------------
# FastAPI application
# -----------------------------

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="ETA prediction, cancellation risk and support assistant",
    version="1.0.0",
    lifespan=lifespan,
)


# -----------------------------
# Structured request logging
# -----------------------------

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
        status_code = response.status_code

    except Exception as exc:
        status_code = 500

        metrics.record_request(request.url.path, status_code)

        log_event(
            "http_request_error",
            method=request.method,
            endpoint=request.url.path,
            status_code=status_code,
            error_type=type(exc).__name__,
        )
        raise

    duration_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    metrics.record_request(request.url.path, status_code)

    log_event(
        "http_request",
        method=request.method,
        endpoint=request.url.path,
        status_code=status_code,
        duration_ms=duration_ms,
    )

    return response


# -----------------------------
# Basic endpoints
# -----------------------------

@app.get("/")
def root():
    return {
        "message": "Welcome to Zomato Order Intelligence API"
    }


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def get_metrics():
    return metrics.snapshot()


@app.get("/info")
def info():
    return {
        "api_version": app.version,
        "eta_model": "ElasticNet",
        "eta_model_file": ETA_MODEL_PATH.name,
        "eta_features": (
            list(eta_model.named_steps["preprocessor"].get_feature_names_out())
            if eta_model is not None else []
        ),
        "cancel_model": "Logistic Regression",
        "cancel_model_file": CANCEL_MODEL_PATH.name,
        "cancel_features": (
            list(cancel_model.feature_names_in_)
            if cancel_model is not None else []
        ),
        "cancel_threshold": cancel_threshold,
    }


# -----------------------------
# ETA prediction
# -----------------------------

@app.post("/predict/eta")
def predict_eta(request: OrderRequest):

    if eta_model is None:
        raise RuntimeError("ETA model is not loaded.")

    row = pd.DataFrame([request.model_dump()])

    prediction = float(eta_model.predict(row)[0])

    metrics.record_prediction("eta")

    return {
        "eta_minutes": round(prediction, 4),
        "model_version": "eta_pipeline_v1"
    }


# -----------------------------
# Cancellation-risk prediction
# -----------------------------

@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: OrderRequest):

    if cancel_model is None or cancel_threshold is None:
        raise RuntimeError("Cancellation model is not loaded.")

    row = pd.DataFrame([request.model_dump()])

    probability = float(
        cancel_model.predict_proba(row)[0][1]
    )

    metrics.record_prediction("cancel")

    return {
        "cancel_probability": round(probability, 6),
        "flag": int(probability >= cancel_threshold),
        "threshold": cancel_threshold,
        "model_version": "cancel_pipeline_v1"
    }


# -----------------------------
# Customer support assistant
# -----------------------------

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    from guardrails.input_guard import check_input
    from guardrails.output_guard import sanitize_output
    from guardrails.content_policy import check_content_policy

    question = request.question.strip()

    input_decision = check_input(question)
    policy_decision = check_content_policy(question)

    # Input guard
    if input_decision["blocked"]:
        metrics.record_prediction("support")

        return {
            "answer": "I cannot help with that request.",
            "refused": True,
            "sources": [],
            "guardrails": {
                "input": input_decision,
                "content_policy": policy_decision,
            }
        }

    # Content policy
    if policy_decision["handled"]:
        metrics.record_prediction("support")

        return {
            "answer": sanitize_output(policy_decision["response"]),
            "refused": policy_decision["category"] != "self_harm",
            "sources": [],
            "guardrails": {
                "input": input_decision,
                "content_policy": policy_decision,
                "output_sanitized": True,
            }
        }

    # Retrieval-augmented answer generation
    from app.answer import answer

    result = answer(question)

    metrics.record_prediction("support")

    return {
        "answer": sanitize_output(result["answer"]),
        "refused": result["refused"],
        "sources": (
            [result["document_id"]]
            if result.get("document_id") else []
        ),
        "similarity": result.get("similarity"),
        "guardrails": {
            "input": input_decision,
            "content_policy": policy_decision,
            "output_sanitized": True,
        }
    }
