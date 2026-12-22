"""FastAPI serving layer for Swiggy Care Copilot (Part F, Task F1)."""

from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import (
    RISK_THRESHOLD,
    _load_segment_map,
    load_model,
    predict_one,
)
from src.text import classify_ticket, get_embedding_model, load_mlp_classifier

MODEL_VERSION = "v2"

# Loaded once at startup and reused across requests.
_STATE: Dict[str, Any] = {
    "model": None,
    "seg_map": None,
    "sessions": {},  # session_id -> Memory
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload models, segment table, and embedding model once at startup."""
    _STATE["model"] = load_model(MODEL_VERSION)
    _STATE["seg_map"] = _load_segment_map()
    get_embedding_model()
    load_mlp_classifier()
    yield


app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0",
    lifespan=lifespan,
)


class CleanedOrderRequest(BaseModel):
    """Exactly the fields of a cleaned order except refund_requested (incl. customer_id)."""

    order_id: str
    customer_id: str
    order_date: str
    order_hour: int = Field(..., ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(..., ge=1)
    order_value_inr: int = Field(..., ge=0)
    delivery_distance_km: float = Field(..., ge=0.0)
    promised_eta_min: int = Field(..., ge=1)
    actual_delivery_min: int = Field(..., ge=0)
    restaurant_rating: float = Field(..., ge=0.0, le=5.0)
    customer_age: float = Field(..., ge=0.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: int = Field(..., ge=0)
    is_high_value_order: bool


class PredictRiskResponse(BaseModel):
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Ticket text must not be empty or whitespace-only.")
        return stripped


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str
    session_id: str

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be empty or whitespace-only.")
        return stripped

    @field_validator("session_id")
    @classmethod
    def session_id_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("session_id must not be empty or whitespace-only.")
        return stripped


class AskResponse(BaseModel):
    answer: str
    trace: List[Dict[str, Any]]


@app.get("/health")
def health() -> Dict[str, str]:
    """Return service status and active refund-risk model version."""
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk", response_model=PredictRiskResponse)
def predict_risk_endpoint(order: CleanedOrderRequest) -> PredictRiskResponse:
    """Score refund risk for one cleaned order dict using the preloaded v2 model."""
    model = _STATE["model"] if _STATE["model"] is not None else load_model(MODEL_VERSION)
    seg_map = _STATE["seg_map"] if _STATE["seg_map"] is not None else _load_segment_map()

    try:
        prob = predict_one(order.model_dump(), version=MODEL_VERSION, model=model, seg_map=seg_map)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return PredictRiskResponse(
        risk_probability=float(prob),
        risk_threshold=float(RISK_THRESHOLD),
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage_endpoint(payload: TriageRequest) -> TriageResponse:
    """Classify a customer ticket into one of six care queues."""
    try:
        category, confidence = classify_ticket(payload.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Classification failed: {exc}") from exc
    return TriageResponse(category=category, confidence=float(confidence))


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(payload: AskRequest) -> AskResponse:
    """Run the care agent with persistent in-memory Memory keyed by session_id."""
    sessions: Dict[str, Memory] = _STATE["sessions"]
    if payload.session_id not in sessions:
        sessions[payload.session_id] = Memory()
    session = sessions[payload.session_id]

    try:
        result = run_agent(payload.message, session)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
    return AskResponse(answer=result["answer"], trace=result["trace"])
