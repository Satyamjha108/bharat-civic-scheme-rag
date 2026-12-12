"""Hybrid BM25 + Dense Embedding retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Plus

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def embed_text(text: str, dim: int = 256) -> list[float]:
    """Deterministic normalized feature-hashing dense embedding."""
    vec = [0.0] * dim
    tokens = tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class RetrievedScheme:
    scheme: dict[str, Any]
    score: float
    dense_score: float
    bm25_score: float


class SchemeRetriever:
    """Loads curated Indian scheme KB and runs Hybrid RRF search."""

    def __init__(self, kb_path: Path | None = None, rrf_k: int = 60) -> None:
        default_kb = Path(__file__).resolve().parent.parent / "data" / "schemes.json"
        self.kb_path = kb_path or default_kb
        self.rrf_k = rrf_k
        self.schemes: list[dict[str, Any]] = json.loads(
            self.kb_path.read_text(encoding="utf-8")
        )
        self._corpus_texts = [self._to_searchable_text(s) for s in self.schemes]
        self._dense_vecs = [embed_text(t) for t in self._corpus_texts]
        self._tokenized = [tokenize(t) for t in self._corpus_texts]
        self._bm25 = BM25Plus(self._tokenized)

    @staticmethod
    def _to_searchable_text(s: dict[str, Any]) -> str:
        elig = s.get("eligibility", {})
        parts = [
            s.get("name", ""),
            s.get("category", ""),
            s.get("ministry", ""),
            s.get("benefit", ""),
            elig.get("target_group", ""),
            " ".join(s.get("required_documents", [])),
            " ".join(s.get("application_steps", [])),
        ]
        return " ".join(parts)

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        category: str | None = None,
    ) -> list[RetrievedScheme]:
        if not query.strip() or not self.schemes:
            return []

        eligible = [
            i
            for i, s in enumerate(self.schemes)
            if not category or s.get("category", "").lower() == category.lower()
        ]
        if not eligible:
            return []

        q_vec = embed_text(query)
        dense_scores = [cosine_similarity(q_vec, v) for v in self._dense_vecs]
        q_tokens = tokenize(query)
        raw_bm25 = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self.schemes)
        bm25_scores = [float(x) for x in raw_bm25]

        if mode == "dense":
            order = sorted(eligible, key=lambda i: dense_scores[i], reverse=True)
            return [
                RetrievedScheme(self.schemes[i], dense_scores[i], dense_scores[i], bm25_scores[i])
                for i in order[:top_k]
            ]

        if mode == "bm25":
            order = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)
            return [
                RetrievedScheme(self.schemes[i], bm25_scores[i], dense_scores[i], bm25_scores[i])
                for i in order[:top_k]
            ]

        dense_order = sorted(eligible, key=lambda i: dense_scores[i], reverse=True)
        bm25_order = sorted(eligible, key=lambda i: bm25_scores[i], reverse=True)
        dense_rank = {idx: r + 1 for r, idx in enumerate(dense_order)}
        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}

        rrf_scores = {
            i: (1.0 / (self.rrf_k + dense_rank[i])) + (1.0 / (self.rrf_k + bm25_rank[i]))
            for i in eligible
        }
        order = sorted(eligible, key=lambda i: rrf_scores[i], reverse=True)
        return [
            RetrievedScheme(self.schemes[i], rrf_scores[i], dense_scores[i], bm25_scores[i])
            for i in order[:top_k]
        ]
