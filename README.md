# Bharat Civic Scheme RAG

[![Live Interactive Demo](https://img.shields.io/badge/GitHub%20Pages-Live%20Interactive%20Demo-0EA5E9?style=for-the-badge&logo=githubpages&logoColor=white)](https://satyamjha108.github.io/bharat-civic-scheme-rag/)

A grounded **Hybrid Retrieval-Augmented Generation (RAG)** assistant that helps Indian students and citizens check **eligibility**, **required documents**, and **step-by-step application workflows** across education, healthcare, and skill schemes.

---

## Problem Statement

Indian students and citizens often miss scholarships, education loans, and welfare benefits because eligibility criteria, income caps, and required documents are scattered across multiple portals. **Bharat Civic Scheme RAG** indexes a curated, structured knowledge base (`data/schemes.json`) and pairs **Hybrid Search (Dense + BM25 RRF)** with deterministic **Pydantic eligibility rules** so every answer is grounded in official scheme records.

---

## System Architecture

![Architecture Diagram](assets/architecture.svg)

```mermaid
flowchart LR
    A[Curated Schemes KB JSON] --> B[Dense Feature-Hash Index]
    A --> C[BM25Plus Lexical Index]
    Q[Citizen / Student Query] --> D[Hybrid RRF Retriever]
    B --> D
    C --> D
    D --> E[Grounded Citations + Docs + Steps]
    F[Income & Profile Input] --> G[Pydantic Eligibility Engine]
    A --> G
    E --> H[FastAPI + Web UI]
    G --> H
```

---

## Sample Queries & Structured Outputs

- **Query:** `"AICTE Pragati scholarship documents for girl engineering student"`
  - **Top Match:** `AICTE Pragati Scholarship for Girl Students` (`INR 50,000/annum`)
  - **Required Documents:** 10th/12th marksheets, Family Income Certificate (< INR 8 Lakh), AICTE Admission Letter, Aadhaar-seeded Bank Passbook, Parent declaration.
- **Eligibility Check (`POST /eligibility-check`):** Evaluates `annual_family_income_inr`, `is_student`, `is_girl_student`, and `category` across all schemes with explicit pass/fail reasons.

---

## Evaluation Metrics

![Benchmark Output](assets/demo_output.svg)

| Mode | Recall@1 | Recall@3 | Avg Latency (ms) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 1.000 | 0.513 | 0.012 |
| `bm25` | 1.000 | 1.000 | 0.499 | 0.012 |
| **`hybrid` (RRF)** | **1.000** | **1.000** | **0.537** | **0.012** |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start FastAPI + Web UI (http://127.0.0.1:8000)
uvicorn src.main:app --reload

# Run reproducible benchmarks & quality gates
python scripts/benchmark.py
ruff check .
pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
