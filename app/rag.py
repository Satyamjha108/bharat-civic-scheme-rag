"""Grounded RAG synthesis and structured eligibility evaluation."""

from __future__ import annotations

import time

from app.retrieval import RetrievedScheme, SchemeRetriever
from app.schemas import (
    EligibilityCheckRequest,
    EligibilityCheckResponse,
    EligibilityItem,
    SchemeCitation,
    SchemeQueryResponse,
)


class CivicSchemeRAG:
    """Answers Indian scheme queries with grounded citations and eligibility rules."""

    def __init__(self, retriever: SchemeRetriever | None = None) -> None:
        self.retriever = retriever or SchemeRetriever()

    def answer_query(
        self,
        question: str,
        top_k: int = 3,
        retrieval_mode: str = "hybrid",
        category: str | None = None,
    ) -> SchemeQueryResponse:
        t0 = time.perf_counter()
        matches: list[RetrievedScheme] = self.retriever.search(
            question, top_k=top_k, mode=retrieval_mode, category=category
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        if not matches:
            return SchemeQueryResponse(
                answer="No matching government or education scheme found for your query.",
                retrieval_mode=retrieval_mode,
                latency_ms=latency_ms,
                citations=[],
            )

        top = matches[0].scheme
        docs_preview = ", ".join(top.get("required_documents", [])[:3])
        answer = (
            f"Top match: **{top['name']}** ({top['ministry']}). "
            f"Benefit: {top['benefit']} "
            f"Key documents required: {docs_preview}. "
            f"Apply at {top['official_portal']}."
        )

        citations = [
            SchemeCitation(
                scheme_id=m.scheme["scheme_id"],
                name=m.scheme["name"],
                category=m.scheme["category"],
                ministry=m.scheme["ministry"],
                score=round(m.score, 4),
                dense_score=round(m.dense_score, 4),
                bm25_score=round(m.bm25_score, 4),
                benefit=m.scheme["benefit"],
                required_documents=m.scheme["required_documents"],
                application_steps=m.scheme["application_steps"],
                official_portal=m.scheme["official_portal"],
            )
            for m in matches
        ]
        return SchemeQueryResponse(
            answer=answer,
            retrieval_mode=retrieval_mode,
            latency_ms=latency_ms,
            citations=citations,
        )

    def check_eligibility(self, req: EligibilityCheckRequest) -> EligibilityCheckResponse:
        results: list[EligibilityItem] = []
        for s in self.retriever.schemes:
            if req.category and s["category"].lower() != req.category.lower():
                continue
            elig = s.get("eligibility", {})
            max_inc = elig.get("max_family_income_inr")
            sid = s["scheme_id"]

            eligible = True
            reason = "Meets income and target group criteria."

            if max_inc is not None and req.annual_family_income_inr > max_inc:
                eligible = False
                reason = (
                    f"Family income INR {req.annual_family_income_inr:,} exceeds "
                    f"limit INR {max_inc:,}."
                )
            elif sid == "aicte-pragati" and not (req.is_student and req.is_girl_student):
                eligible = False
                reason = "Requires applicant to be a girl student in an AICTE technical course."
            elif s["category"] == "Education" and not req.is_student:
                eligible = False
                reason = "Requires active student enrollment."

            results.append(
                EligibilityItem(
                    scheme_id=sid,
                    name=s["name"],
                    eligible=eligible,
                    reason=reason,
                    benefit=s["benefit"],
                    required_documents=s["required_documents"],
                    application_steps=s["application_steps"],
                    official_portal=s["official_portal"],
                )
            )

        eligible_count = sum(1 for r in results if r.eligible)
        return EligibilityCheckResponse(
            total_checked=len(results),
            eligible_count=eligible_count,
            results=results,
        )
