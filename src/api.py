"""FastAPI inference service for Disuruhsuruh customer sentiment classification."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ARTIFACTS_DIR / "sentiment_pipeline.joblib")))
METADATA_PATH = Path(os.getenv("METADATA_PATH", str(ARTIFACTS_DIR / "model_metadata.json")))
MANUAL_REVIEW_THRESHOLD = float(os.getenv("MANUAL_REVIEW_THRESHOLD", "0.65"))

_STATE: Dict[str, object] = {
    "pipeline": None,
    "model_version": "tfidf-classical-v1.0.0",
    "selected_model": "unknown",
}


def load_artifacts() -> None:
    """Load serialized scikit-learn pipeline and metadata into memory once."""
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at: {MODEL_PATH}")
    _STATE["pipeline"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        _STATE["model_version"] = meta.get("model_version", _STATE["model_version"])
        _STATE["selected_model"] = meta.get("selected_model", "unknown")


def get_pipeline():
    """Return loaded pipeline, loading lazily if lifespan has not run."""
    if _STATE["pipeline"] is None:
        load_artifacts()
    return _STATE["pipeline"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Disuruhsuruh Sentiment Classification API",
    description="Binary sentiment classifier (positive vs negative) for Disuruhsuruh service reviews.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., description="Customer review text in Indonesian.")
    service_category: Optional[str] = Field(
        default=None,
        description="Optional service type: antar_barang_motor, antar_barang_mobil, titip_beli, cleaning_ruangan, cleaning_tandon_air.",
    )
    order_id: Optional[str] = Field(default=None, description="Optional order identifier from FS database.")

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Field 'text' must contain at least 2 non-whitespace characters.")
        return cleaned


class ProbabilitiesOut(BaseModel):
    negative: float
    positive: float


class PredictResponse(BaseModel):
    order_id: Optional[str] = None
    service_category: Optional[str] = None
    label: int
    sentiment: str
    confidence: float
    probabilities: ProbabilitiesOut
    needs_manual_review: bool
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    items: List[PredictRequest] = Field(..., min_length=1, max_length=100)


class BatchPredictResponse(BaseModel):
    count: int
    results: List[PredictResponse]
    model_version: str
    latency_ms: float


def _format_prediction(
    item: PredictRequest,
    prob_neg: float,
    prob_pos: float,
    latency_ms: float,
) -> PredictResponse:
    label = 1 if prob_pos >= 0.5 else 0
    confidence = max(prob_neg, prob_pos)
    return PredictResponse(
        order_id=item.order_id,
        service_category=item.service_category,
        label=label,
        sentiment="positive" if label == 1 else "negative",
        confidence=round(float(confidence), 4),
        probabilities=ProbabilitiesOut(
            negative=round(float(prob_neg), 4),
            positive=round(float(prob_pos), 4),
        ),
        needs_manual_review=bool(confidence < MANUAL_REVIEW_THRESHOLD),
        model_version=str(_STATE["model_version"]),
        latency_ms=round(float(latency_ms), 2),
    )


@app.get("/health")
def health() -> Dict[str, object]:
    """Health check endpoint reporting active model version."""
    try:
        get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc
    return {
        "status": "ok",
        "model_version": _STATE["model_version"],
        "selected_model": _STATE["selected_model"],
        "classes": {"0": "negative", "1": "positive"},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Classify a single customer review into negative (0) or positive (1)."""
    t0 = time.perf_counter()
    pipeline = get_pipeline()
    probs = pipeline.predict_proba([payload.text])[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _format_prediction(payload, float(probs[0]), float(probs[1]), elapsed_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    """Classify up to 100 customer reviews in a single vectorized inference pass."""
    t0 = time.perf_counter()
    pipeline = get_pipeline()
    texts = [item.text for item in payload.items]
    probs_matrix = pipeline.predict_proba(texts)
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_ms / max(len(payload.items), 1)
    results = [
        _format_prediction(item, float(row[0]), float(row[1]), per_item_ms)
        for item, row in zip(payload.items, probs_matrix)
    ]
    return BatchPredictResponse(
        count=len(results),
        results=results,
        model_version=str(_STATE["model_version"]),
        latency_ms=round(float(total_ms), 2),
    )
