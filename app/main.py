"""FastAPI entrypoint for Bharat Civic Scheme RAG."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.rag import CivicSchemeRAG
from app.schemas import (
    EligibilityCheckRequest,
    EligibilityCheckResponse,
    SchemeQueryRequest,
    SchemeQueryResponse,
)

app = FastAPI(
    title="Bharat Civic Scheme RAG",
    version="0.1.0",
    description="Grounded Hybrid RAG assistant for Indian education & civic schemes.",
)

_rag = CivicSchemeRAG()
_UI_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _UI_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "schemes_loaded": len(_rag.retriever.schemes)}


@app.get("/schemes")
def list_schemes() -> dict[str, object]:
    return {"schemes": _rag.retriever.schemes}


@app.post("/query", response_model=SchemeQueryResponse)
def query_schemes(payload: SchemeQueryRequest) -> SchemeQueryResponse:
    return _rag.answer_query(
        question=payload.question,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        category=payload.category,
    )


@app.post("/eligibility-check", response_model=EligibilityCheckResponse)
def eligibility_check(payload: EligibilityCheckRequest) -> EligibilityCheckResponse:
    return _rag.check_eligibility(payload)
