"""Tests for Bharat Civic Scheme RAG API and Hybrid Retrieval."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.main import app


def test_health_and_schemes_list() -> None:
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["schemes_loaded"] >= 6

    s = client.get("/schemes")
    assert s.status_code == 200
    assert len(s.json()["schemes"]) >= 6


def test_hybrid_query_returns_grounded_citations() -> None:
    client = TestClient(app)
    resp = client.post(
        "/query",
        json={
            "question": "AICTE Pragati scholarship documents for girl engineering student",
            "retrieval_mode": "hybrid",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["citations"][0]["scheme_id"] == "aicte-pragati"
    assert len(data["citations"][0]["required_documents"]) >= 3
    assert len(data["citations"][0]["application_steps"]) >= 3
    assert data["latency_ms"] >= 0.0


def test_category_filter_and_eligibility_check() -> None:
    client = TestClient(app)
    q = client.post(
        "/query",
        json={"question": "cashless hospital cover 5 lakh", "category": "Healthcare"},
    )
    assert q.status_code == 200
    assert q.json()["citations"][0]["scheme_id"] == "ayushman-bharat-pmjay"

    elig = client.post(
        "/eligibility-check",
        json={
            "annual_family_income_inr": 200000,
            "is_student": True,
            "is_girl_student": False,
        },
    )
    assert elig.status_code == 200
    body = elig.json()
    pragati = next(r for r in body["results"] if r["scheme_id"] == "aicte-pragati")
    assert pragati["eligible"] is False
    nsp = next(r for r in body["results"] if r["scheme_id"] == "nsp-post-matric")
    assert nsp["eligible"] is True
