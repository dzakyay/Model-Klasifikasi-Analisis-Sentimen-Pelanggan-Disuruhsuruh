"""Automated tests for preprocessing, trained sentiment pipeline, and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import app
from src.preprocessing import normalize_text


def test_preprocessing_preserves_and_joins_negations() -> None:
    assert "tidak_kecewa" in normalize_text("Gak kecewa sama pelayanannya")
    assert "tidak_pernah_kecewa" in normalize_text("Gak pernah kecewa pakai jasa ini")
    assert "tanpa_keluh" in normalize_text("Kurir sabar tanpa mengeluh")
    assert "kurang_bersih" in normalize_text("Hasilnya kurang bersih di sudut")
    assert normalize_text(None) == ""
    assert normalize_text("   ") == ""


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["classes"] == {"0": "negative", "1": "positive"}
    assert "model_version" in body


def test_predict_positive_and_negative_across_services() -> None:
    cases = [
        (
            "Kuras tandonnya bersih banget, lumut hilang dan air langsung jernih.",
            "cleaning_tandon_air",
            1,
            "positive",
        ),
        (
            "Air masih keruh dan berlumut padahal baru dikuras, kecewa berat.",
            "cleaning_tandon_air",
            0,
            "negative",
        ),
        (
            "Titip beli belanjaan lengkap, struk asli dikasih dan kembalian pas.",
            "titip_beli",
            1,
            "positive",
        ),
        (
            "Kurir motor telat banget dan paket penyok pas diterima.",
            "antar_barang_motor",
            0,
            "negative",
        ),
    ]
    with TestClient(app) as client:
        for text, category, expected_label, expected_sentiment in cases:
            resp = client.post(
                "/predict",
                json={
                    "text": text,
                    "service_category": category,
                    "order_id": "ORD-TEST-1",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["label"] == expected_label
            assert data["sentiment"] == expected_sentiment
            assert data["order_id"] == "ORD-TEST-1"
            assert data["service_category"] == category
            assert 0.0 <= data["confidence"] <= 1.0
            assert abs((data["probabilities"]["negative"] + data["probabilities"]["positive"]) - 1.0) < 0.01
            assert isinstance(data["needs_manual_review"], bool)


def test_predict_validation_rejects_empty_text() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422


def test_predict_batch_endpoint() -> None:
    payload = {
        "items": [
            {
                "order_id": "ORD-1",
                "service_category": "cleaning_ruangan",
                "text": "Ruangan wangi dan bersih rapi semua, mantap!",
            },
            {
                "order_id": "ORD-2",
                "service_category": "antar_barang_mobil",
                "text": "Supir telat jauh dan barang basah kena hujan.",
            },
        ]
    }
    with TestClient(app) as client:
        resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["results"][0]["label"] == 1
    assert body["results"][1]["label"] == 0
