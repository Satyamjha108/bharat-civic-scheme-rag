"""Reproducible evaluation benchmark for Bharat Civic Scheme RAG."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval import SchemeRetriever  # noqa: E402

EVAL_CASES = [
    ("NSP post matric scholarship documents Aadhaar OTR", "nsp-post-matric"),
    ("AICTE Pragati 50000 scholarship for girl engineering student", "aicte-pragati"),
    ("PM YASASVI OBC EBC DNT scholarship", "pm-yasasvi"),
    ("Vidya Lakshmi collateral free education loan CELAF", "vidya-lakshmi"),
    ("Ayushman Bharat PM-JAY cashless hospital cover 5 lakh", "ayushman-bharat-pmjay"),
    ("NAPS apprenticeship monthly stipend DBT reimbursement", "naps-apprenticeship"),
]


def main() -> None:
    retriever = SchemeRetriever()
    summary = []
    tracemalloc.start()

    for mode in ("dense", "bm25", "hybrid"):
        hits_at_1 = 0
        hits_at_3 = 0
        latencies: list[float] = []
        for query, expected_id in EVAL_CASES:
            t0 = time.perf_counter()
            res = retriever.search(query, top_k=3, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000)
            ids = [r.scheme["scheme_id"] for r in res]
            if ids and ids[0] == expected_id:
                hits_at_1 += 1
            if expected_id in ids:
                hits_at_3 += 1

        summary.append(
            {
                "mode": mode,
                "recall_at_1": round(hits_at_1 / len(EVAL_CASES), 3),
                "recall_at_3": round(hits_at_3 / len(EVAL_CASES), 3),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
            }
        )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    payload = {
        "queries": len(EVAL_CASES),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
        "modes": summary,
    }
    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
