"""Hugging Face Spaces Gradio entrypoint for Bharat Civic Scheme RAG."""

from __future__ import annotations

import gradio as gr

from src.rag import CivicSchemeRAG
from src.schemas import EligibilityCheckRequest

_rag = CivicSchemeRAG()


def search_schemes(
    question: str,
    retrieval_mode: str,
    category: str,
    top_k: int,
) -> tuple[str, str]:
    """Run grounded Hybrid RAG query and return (summary_markdown, citations_markdown)."""
    if not question.strip():
        return "Please enter a question about an Indian education or civic scheme.", ""

    cat_filter = None if category == "All Categories" else category
    resp = _rag.answer_query(
        question=question,
        top_k=int(top_k),
        retrieval_mode=retrieval_mode,
        category=cat_filter,
    )

    summary = (
        f"### Grounded Answer\n"
        f"{resp.answer}\n\n"
        f"**Mode:** `{resp.retrieval_mode}` · **Latency:** `{resp.latency_ms:.3f} ms`"
    )

    cards: list[str] = []
    for idx, c in enumerate(resp.citations, start=1):
        docs = "\n".join(f"- {d}" for d in c.required_documents)
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(c.application_steps, start=1))
        cards.append(
            f"#### [{idx}] {c.name} (`{c.category}`)\n"
            f"**Ministry:** {c.ministry} · **RRF Score:** `{c.score:.4f}` "
            f"(Dense: `{c.dense_score:.3f}`, BM25: `{c.bm25_score:.3f}`)\n\n"
            f"**Benefit:** {c.benefit}\n\n"
            f"**Required Documents:**\n{docs}\n\n"
            f"**Application Workflow:**\n{steps}\n\n"
            f"**Official Portal:** [{c.official_portal}]({c.official_portal})\n\n---"
        )

    return summary, "\n".join(cards) if cards else "No matching scheme citations found."


def check_eligibility(
    annual_income_inr: int,
    is_student: bool,
    is_girl_student: bool,
    category: str,
) -> str:
    """Evaluate structured eligibility rules across all curated schemes."""
    cat_filter = None if category == "All Categories" else category
    resp = _rag.check_eligibility(
        EligibilityCheckRequest(
            annual_family_income_inr=int(annual_income_inr),
            is_student=is_student,
            is_girl_student=is_girl_student,
            category=cat_filter,
        )
    )
    lines = [f"### Eligible for **{resp.eligible_count} / {resp.total_checked}** Schemes\n"]
    for item in resp.results:
        badge = "✅ ELIGIBLE" if item.eligible else "❌ NOT ELIGIBLE"
        lines.append(
            f"- **{badge} — {item.name}**: {item.reason}  \n"
            f"  *Benefit:* {item.benefit} · [Portal]({item.official_portal})"
        )
    return "\n".join(lines)


with gr.Blocks(title="Bharat Civic Scheme RAG") as demo:
    gr.Markdown(
        "# Bharat Civic Scheme RAG\n"
        "Grounded **Hybrid Search (Dense + BM25 RRF)** assistant for Indian student "
        "scholarships, education loans, and civic welfare schemes."
    )

    with gr.Tab("Ask About Schemes"):
        with gr.Row():
            q_input = gr.Textbox(
                label="Ask a Question",
                value="AICTE Pragati scholarship documents for girl engineering student",
                scale=3,
            )
            mode_input = gr.Dropdown(
                choices=["hybrid", "dense", "bm25"],
                value="hybrid",
                label="Retrieval Mode",
            )
            cat_input = gr.Dropdown(
                choices=["All Categories", "Education", "Healthcare", "Skill & Employment"],
                value="All Categories",
                label="Category Filter",
            )
            topk_input = gr.Slider(1, 6, value=3, step=1, label="Top-K")

        search_btn = gr.Button("Search Schemes", variant="primary")
        answer_out = gr.Markdown()
        citations_out = gr.Markdown()

        search_btn.click(
            search_schemes,
            inputs=[q_input, mode_input, cat_input, topk_input],
            outputs=[answer_out, citations_out],
        )
        gr.Examples(
            examples=[
                ["NSP post matric scholarship documents Aadhaar OTR", "hybrid", "Education", 3],
                ["Ayushman Bharat PM-JAY cashless hospital cover", "hybrid", "Healthcare", 2],
                ["Vidya Lakshmi collateral free education loan", "hybrid", "Education", 3],
            ],
            inputs=[q_input, mode_input, cat_input, topk_input],
        )

    with gr.Tab("Eligibility Checker"):
        with gr.Row():
            inc_input = gr.Number(value=240000, label="Annual Family Income (INR)")
            stu_input = gr.Checkbox(value=True, label="Active Student")
            girl_input = gr.Checkbox(value=True, label="Girl Student")
            elig_cat = gr.Dropdown(
                choices=["All Categories", "Education", "Healthcare", "Skill & Employment"],
                value="All Categories",
                label="Category",
            )
        elig_btn = gr.Button("Check Eligibility", variant="primary")
        elig_out = gr.Markdown()
        elig_btn.click(
            check_eligibility,
            inputs=[inc_input, stu_input, girl_input, elig_cat],
            outputs=[elig_out],
        )

if __name__ == "__main__":
    demo.launch()
