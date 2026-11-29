"""Hybrid retriever: BM25 (keywords) + dense embeddings, fused with RRF, then reranked.

Build the dense index once:  uv run python -m rag.retriever
"""
import json
import re
import unicodedata
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from rag.config import CANDIDATES, CHUNKS_PATH, EMBEDDING_MODEL, INDEX_DIR, RERANKER_MODEL, TOP_K

EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"

# Small French stop-word list: these words carry no meaning for keyword search.
STOPWORDS = set(
    "le la les un une des du de d l et ou a au aux en dans pour par sur avec sans ce cet cette ces "
    "est sont etre je tu il elle on nous vous ils elles qui que quoi quel quelle quels quelles "
    "mon ma mes ton ta tes son sa ses leur leurs ne pas plus se s y comment faut il peut".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, remove accents, split on non-letters, drop stop words (for BM25)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS and len(t) > 1]


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@lru_cache
def embedder():
    """Load the embedding model only once (it takes a few seconds)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL, max_length=512)


def build_index() -> None:
    """Embed every chunk and save the matrix. e5 models expect a 'passage: ' prefix."""
    chunks = load_chunks()
    texts = ["passage: " + c["text"] for c in chunks]
    vectors = embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, vectors.astype(np.float32))
    print(f"Saved {vectors.shape} embeddings to {EMBEDDINGS_PATH}")


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score = sum of 1/(k + rank) over the rankings.
    It merges BM25 and dense results without having to calibrate their scores."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    """Holds the chunks, the BM25 index and the embedding matrix in memory."""

    def __init__(self):
        self.chunks = load_chunks()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.vectors = np.load(EMBEDDINGS_PATH)
        assert len(self.vectors) == len(self.chunks), "Index out of date: run `python -m rag.retriever`"

    def _bm25(self, query: str, allowed: np.ndarray) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        scores[~allowed] = -np.inf
        return list(np.argsort(-scores)[:CANDIDATES])

    def _dense(self, query: str, allowed: np.ndarray) -> list[int]:
        q = embedder().encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.vectors @ q  # cosine similarity (vectors are normalised)
        scores[~allowed] = -np.inf
        return list(np.argsort(-scores)[:CANDIDATES])

    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid_rerank", domain: str | None = None) -> list[dict]:
        """Return the k best chunks for the query.
        mode: 'bm25' | 'dense' | 'hybrid' | 'hybrid_rerank' (used for the ablation study).
        domain: optional metadata filter, 'M' or 'K'."""
        allowed = np.array([domain is None or c["domain"] == domain for c in self.chunks])
        if mode == "bm25":
            ranked = self._bm25(query, allowed)
        elif mode == "dense":
            ranked = self._dense(query, allowed)
        else:
            ranked = rrf([self._bm25(query, allowed), self._dense(query, allowed)])[:CANDIDATES]
            if mode == "hybrid_rerank":
                # The cross-encoder reads (query, chunk) together: slower but more precise.
                scores = reranker().predict([(query, self.chunks[i]["text"]) for i in ranked])
                ranked = [ranked[i] for i in np.argsort(-scores)]
        return [self.chunks[i] for i in ranked[:k]]


def doc_ids(chunks: list[dict]) -> list[str]:
    """Unique ROME codes of a list of chunks, in rank order (used for retrieval metrics)."""
    return list(dict.fromkeys(c["code"] for c in chunks))


if __name__ == "__main__":
    build_index()
    r = Retriever()
    for c in r.search("Quelles études pour devenir développeur informatique ?"):
        print(c["chunk_id"], "|", c["text"][:100].replace("\n", " "))
