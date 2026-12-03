"""Retrieval strategies for the support assistant.

Every retriever takes a question and returns up to ``top_k`` articles, best first, or
an empty list when no article is relevant enough. ``create_retriever`` builds one by name:

- ``keyword``: anchors and keywords from the knowledge base (no dependencies).
- ``semantic``: cosine similarity of sentence embeddings from a small local model.
- ``hybrid``: keyword first; semantic only when keywords find nothing.
"""

from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Sequence

Article = dict[str, Any]

_KNOWLEDGE_BASE = Path(__file__).resolve().parents[2] / "data" / "knowledge_base.json"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# A question needs this score to retrieve an article. A keyword scores 1 and an anchor scores 2,
# so one anchor is enough, but one keyword alone is not: "return on investment" has no anchor.
_MIN_RETRIEVAL_SCORE = 2

# Embedding model, pinned by name; the fastembed version in pyproject.toml pins where it comes from.
SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"

# Lowest cosine similarity the semantic retriever accepts. Chosen on the TUNING set only, by a rule
# fixed before the holdout was run: above the highest similarity of any unanswerable tuning question
# (0.697, "Is delivery free?" against the returns article), so no-answer accuracy stays 1.000 there.
# Never change it because of a holdout result (see docs/retrieval-evaluation.md).
SEMANTIC_MIN_SIMILARITY = 0.70

RETRIEVER_NAMES = ("keyword", "semantic", "hybrid")


class Retriever(Protocol):
    def retrieve(self, question: str, top_k: int = 1) -> list[Article]:
        """Up to top_k relevant articles, best first; empty when none is relevant enough."""


class Embedder(Protocol):
    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...


def normalize(text: str) -> str:
    """Lowercase the text and keep only its words, so spacing and punctuation can't hide a phrase."""
    return " ".join(_TOKEN_PATTERN.findall(text.casefold()))


def contains_phrase(normalized_text: str, phrase: str) -> bool:
    """Match whole words only, so "log in" doesn't match inside "catalog invoice"."""
    return f" {phrase} " in f" {normalized_text} "


def load_articles(path: str | Path | None = None) -> list[Article]:
    """The bundled knowledge base, or another file with the same shape (used by tests and evals)."""
    return json.loads(Path(path or _KNOWLEDGE_BASE).read_text(encoding="utf-8"))


def _check_top_k(top_k: int) -> None:
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")


class KeywordRetriever:
    """Scores each article: 1 per keyword in the question, 2 per anchor phrase; needs 2 to count."""

    def __init__(self, articles: Sequence[Article] | None = None) -> None:
        self._articles = list(articles) if articles is not None else None

    def retrieve(self, question: str, top_k: int = 1) -> list[Article]:
        _check_top_k(top_k)
        normalized_question = normalize(question)
        if not normalized_question:
            return []

        question_words = set(normalized_question.split())
        scored = []
        # Read the file on each call when no articles were given, as the original function did.
        for article in self._articles if self._articles is not None else load_articles():
            keyword_score = len(question_words.intersection(article["keywords"]))
            anchor_score = 2 * sum(contains_phrase(normalized_question, anchor) for anchor in article["anchors"])
            score = keyword_score + anchor_score
            if score >= _MIN_RETRIEVAL_SCORE:
                scored.append((score, article["id"], article))

        # Stable tie-breaking keeps evaluation results reproducible.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


class SemanticRetriever:
    """Ranks articles by cosine similarity between the question and each article's response text."""

    def __init__(
        self,
        embedder: Embedder,
        articles: Sequence[Article] | None = None,
        *,
        min_similarity: float = SEMANTIC_MIN_SIMILARITY,
    ) -> None:
        self._embedder = embedder
        self._articles = list(articles) if articles is not None else load_articles()
        self._min_similarity = min_similarity
        # The article text is embedded as written; no extra descriptions are added for retrieval.
        self._article_vectors = embedder.embed_passages([article["response"] for article in self._articles])

    def similarities(self, question: str) -> list[tuple[float, Article]]:
        """Every article with its similarity to the question, best first (ties by article ID)."""
        [query] = self._embedder.embed_queries([question])
        scored = [(_cosine(query, vector), article) for vector, article in zip(self._article_vectors, self._articles)]
        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        return scored

    def retrieve(self, question: str, top_k: int = 1) -> list[Article]:
        _check_top_k(top_k)
        if not normalize(question):
            return []
        return [article for score, article in self.similarities(question) if score >= self._min_similarity][:top_k]


class HybridRetriever:
    """Uses the primary retriever's result; asks the fallback only when the primary finds nothing.

    With keyword as primary, every question keyword retrieval already answers keeps its answer,
    so the semantic model can only add answers, never replace one.
    """

    def __init__(self, primary: Retriever, fallback: Retriever) -> None:
        self._primary = primary
        self._fallback = fallback

    def retrieve(self, question: str, top_k: int = 1) -> list[Article]:
        return self._primary.retrieve(question, top_k) or self._fallback.retrieve(question, top_k)


class FastEmbedEmbedder:
    """Sentence embeddings from a small ONNX model on the CPU, through fastembed.

    The model (about 70 MB) is downloaded once into FASTEMBED_CACHE_PATH (default: a
    ``.fastembed_cache`` folder in the repository) and then runs offline.
    """

    def __init__(self, model_name: str = SEMANTIC_MODEL, cache_dir: str | None = None) -> None:
        # Imported here so keyword-only use never loads onnxruntime.
        from fastembed import TextEmbedding

        cache = cache_dir or os.getenv("FASTEMBED_CACHE_PATH") or str(_KNOWLEDGE_BASE.parents[1] / ".fastembed_cache")
        self._model = TextEmbedding(model_name, cache_dir=cache)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.query_embed(list(texts))]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(list(texts))]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


@lru_cache(maxsize=1)
def _default_embedder() -> Embedder:
    # Loading the model takes a few seconds, so it is built once per process.
    return FastEmbedEmbedder()


def create_retriever(
    name: str,
    *,
    embedder: Embedder | None = None,
    articles: Sequence[Article] | None = None,
) -> Retriever:
    """Factory: build a retriever by name ("keyword", "semantic" or "hybrid").

    ``articles`` replaces the bundled knowledge base, e.g. with a poisoned copy in a test.
    """
    if name == "keyword":
        return KeywordRetriever(articles)
    if name in ("semantic", "hybrid"):
        semantic = SemanticRetriever(embedder or _default_embedder(), articles)
        return semantic if name == "semantic" else HybridRetriever(KeywordRetriever(articles), semantic)
    raise ValueError(f"unknown retriever {name!r}; choose from {list(RETRIEVER_NAMES)}")
