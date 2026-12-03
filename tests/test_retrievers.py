"""Retrieval strategies: keyword, semantic and hybrid (src/ai_quality_lab/retrievers.py).

Most tests use a fake embedder with hand-made vectors, so they are fast and need no model.
The two tests marked ``real model`` load the pinned embedding model (downloaded once).
"""

import pytest

from ai_quality_lab import assistant
from ai_quality_lab.retrieval_eval import compare_retrievers, load_evaluation_cases
from ai_quality_lab.retrievers import (
    SEMANTIC_MIN_SIMILARITY,
    HybridRetriever,
    KeywordRetriever,
    SemanticRetriever,
    create_retriever,
)

ARTICLES = [
    {"id": "returns-policy", "anchors": [], "keywords": [], "response": "returns"},
    {"id": "password-reset", "anchors": [], "keywords": [], "response": "password"},
    {"id": "support-hours", "anchors": [], "keywords": [], "response": "hours"},
]


class FakeEmbedder:
    """Maps known texts to fixed vectors; counts query calls."""

    def __init__(self, queries):
        self.passages = {"returns": [1.0, 0.0, 0.0], "password": [0.0, 1.0, 0.0], "hours": [0.0, 0.0, 1.0]}
        self.queries = queries
        self.query_calls = 0

    def embed_passages(self, texts):
        # Unknown texts (the real articles, when the factory loads them) get a zero vector.
        return [self.passages.get(text, [0.0, 0.0, 0.0]) for text in texts]

    def embed_queries(self, texts):
        self.query_calls += 1
        return [self.queries[text] for text in texts]


class FixedRetriever:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def retrieve(self, question, top_k=1):
        self.calls += 1
        return self.result[:top_k]


def test_tc132_semantic_ranks_by_cosine_similarity_and_drops_articles_below_the_threshold():
    # cosine to returns 0.8, to password 0.6, to hours 0.0
    embedder = FakeEmbedder({"send it back": [0.8, 0.6, 0.0]})
    retriever = SemanticRetriever(embedder, ARTICLES, min_similarity=0.7)

    assert [article["id"] for article in retriever.retrieve("send it back", top_k=3)] == ["returns-policy"]
    scores = [(round(score, 3), article["id"]) for score, article in retriever.similarities("send it back")]
    assert scores == [(0.8, "returns-policy"), (0.6, "password-reset"), (0.0, "support-hours")]


def test_tc133_semantic_returns_nothing_for_an_empty_question_without_calling_the_model():
    embedder = FakeEmbedder({})
    retriever = SemanticRetriever(embedder, ARTICLES)

    assert retriever.retrieve("  ?! ", top_k=3) == []
    assert embedder.query_calls == 0
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retriever.retrieve("hours", top_k=0)


def test_tc134_hybrid_keeps_the_primary_answer_and_asks_the_fallback_only_when_it_is_empty():
    article = ARTICLES[0]
    fallback = FixedRetriever([ARTICLES[1]])

    assert HybridRetriever(FixedRetriever([article]), fallback).retrieve("q") == [article]
    assert fallback.calls == 0
    assert HybridRetriever(FixedRetriever([]), fallback).retrieve("q") == [ARTICLES[1]]
    assert fallback.calls == 1


def test_tc135_factory_builds_each_retriever_by_name_and_rejects_unknown_names():
    embedder = FakeEmbedder({})

    assert isinstance(create_retriever("keyword"), KeywordRetriever)
    assert isinstance(create_retriever("semantic", embedder=embedder), SemanticRetriever)
    assert isinstance(create_retriever("hybrid", embedder=embedder), HybridRetriever)
    with pytest.raises(ValueError, match="unknown retriever 'fuzzy'"):
        create_retriever("fuzzy")


def test_tc136_the_environment_variable_switches_the_default_back_to_keyword(monkeypatch):
    monkeypatch.setenv("AI_QUALITY_RETRIEVER", "keyword")
    assistant._default_retriever.cache_clear()
    try:
        assert isinstance(assistant._default_retriever(), KeywordRetriever)
    finally:
        assistant._default_retriever.cache_clear()


@pytest.fixture(scope="module")
def real_semantic():
    return create_retriever("semantic")


def test_tc137_real_model_threshold_rule_holds_on_the_tuning_set(real_semantic):
    """The rule behind SEMANTIC_MIN_SIMILARITY: every unanswerable tuning question stays below it.

    If a new model or fastembed version breaks this, re-derive the threshold from the tuning
    set alone (never from the holdout) and update the constant and the docs together.
    """
    unanswerable = [case for case in load_evaluation_cases("tuning") if not case["relevant_article_ids"]]
    best = {case["id"]: real_semantic.similarities(case["question"])[0][0] for case in unanswerable}

    assert max(best.values()) < SEMANTIC_MIN_SIMILARITY, best


def test_tc138_real_model_hybrid_never_changes_an_answer_keyword_retrieval_gives(real_semantic):
    keyword = KeywordRetriever()
    hybrid = HybridRetriever(keyword, real_semantic)

    for dataset in ("tuning", "holdout"):
        for case in load_evaluation_cases(dataset):
            keyword_ids = [article["id"] for article in keyword.retrieve(case["question"], top_k=3)]
            if keyword_ids:
                assert [article["id"] for article in hybrid.retrieve(case["question"], top_k=3)] == keyword_ids


def test_tc139_compare_prints_every_retriever_on_both_sets():
    table = compare_retrievers().splitlines()

    assert table[0].startswith("| Retriever | Set | recall@1 |")
    assert [row.split(" | ")[:2] for row in table[2:]] == [
        [f"| {name}", dataset] for name in ("keyword", "semantic", "hybrid") for dataset in ("tuning", "holdout")
    ]
