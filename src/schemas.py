"""Pydantic schemas for grounded scheme retrieval and eligibility checks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SchemeQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    category: str | None = Field(default=None, max_length=60)
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=6)


class SchemeCitation(BaseModel):
    scheme_id: str
    name: str
    category: str
    ministry: str
    score: float
    dense_score: float
    bm25_score: float
    benefit: str
    required_documents: list[str]
    application_steps: list[str]
    official_portal: str


class SchemeQueryResponse(BaseModel):
    answer: str
    retrieval_mode: str
    latency_ms: float
    citations: list[SchemeCitation]


class EligibilityCheckRequest(BaseModel):
    annual_family_income_inr: int = Field(..., ge=0)
    is_student: bool = True
    is_girl_student: bool = False
    category: str | None = Field(default=None, max_length=60)


class EligibilityItem(BaseModel):
    scheme_id: str
    name: str
    eligible: bool
    reason: str
    benefit: str
    required_documents: list[str]
    application_steps: list[str]
    official_portal: str


class EligibilityCheckResponse(BaseModel):
    total_checked: int
    eligible_count: int
    results: list[EligibilityItem]
