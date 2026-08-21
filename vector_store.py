"""
vector_store.py

A lightweight, fully local FAISS-backed vector store for the Merlin's
Magical Mail knowledge base.

On first use it loads the support articles in data/knowledge_base.json,
embeds them with a local sentence-transformers model (no external API
calls, no API key required), and builds an in-memory FAISS index for
cosine-similarity search. rag.py calls get_vector_store().search(...)
to retrieve the top-k most relevant articles for a customer question.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = Path(__file__).parent / "data" / "knowledge_base.json"
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


@dataclass
class RetrievedChunk:
    """A single knowledge-base article retrieved for a query, along with
    its cosine-similarity score."""

    title: str
    text: str
    score: float


class VectorStore:
    """An in-memory FAISS index over the knowledge base articles."""

    def __init__(self, articles: List[dict], model_name: str = EMBEDDING_MODEL_NAME):
        if not articles:
            raise ValueError("Knowledge base is empty - nothing to index.")

        self._model = SentenceTransformer(model_name)
        self._titles = [a["title"] for a in articles]
        self._texts = [a["text"] for a in articles]
        self.num_articles = len(articles)

        # Normalized embeddings + inner product = cosine similarity.
        embeddings = self._model.encode(self._texts, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")

        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Return the top_k most relevant articles for the given query."""
        top_k = max(1, min(top_k, self.num_articles))

        query_vec = self._model.encode([query], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")

        scores, indices = self._index.search(query_vec, top_k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(
                RetrievedChunk(
                    title=self._titles[idx],
                    text=self._texts[idx],
                    score=float(score),
                )
            )
        return results


def _load_articles() -> List[dict]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Build (once per process) and return the shared VectorStore
    singleton. Cached with lru_cache so Streamlit reruns and repeated
    evaluation calls don't re-embed the knowledge base every time."""
    articles = _load_articles()
    return VectorStore(articles)
