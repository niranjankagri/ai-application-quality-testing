"""Precision@k and the blind retrieval holdout (data/retrieval_holdout.json).

The holdout measures how retrieval handles questions it was never tuned on. These
tests check the metric maths and protect the holdout from leaking into tuning; they
do not set a minimum holdout score (CI only reports it).
"""

import hashlib
import json

import pytest

from ai_quality_lab.assistant import _load_articles
from ai_quality_lab.retrieval_eval import (
    calculate_retrieval_metrics,
    evaluate_by_category,
    find_misses,
    load_evaluation_cases,
    main,
)

# Changing the holdout on purpose (e.g. after the knowledge base changes) means
# updating this value in the same reviewed commit, and saying why in the PR.
# Never change a question or label to make retrieval pass.
_HOLDOUT_FINGERPRINT = "4b6d18fc3ddf4dffc87445a5588e2be69f09b38b37d92ac3cfbba5655ab07799"
_HOLDOUT_CATEGORIES = {"paraphrase", "typo", "ambiguous", "unanswerable"}


def test_tc126_precision_at_k_divides_by_the_articles_returned_in_the_top_k():
    metrics = calculate_retrieval_metrics(
        # one right of two returned / one right of one / nothing returned
        [["article-a", "article-b"], ["article-b"], []],
        [{"article-b"}, {"article-b"}, {"article-c"}],
        k_values=(1, 2),
    )

    assert metrics["precision@1"] == pytest.approx((0 + 1 + 0) / 3)
    assert metrics["precision@2"] == pytest.approx((1 / 2 + 1 + 0) / 3)
    assert metrics["recall@2"] == pytest.approx(2 / 3)


def test_tc127_a_set_of_only_unanswerable_questions_reports_only_no_answer_accuracy():
    metrics = calculate_retrieval_metrics([[], ["article-a"]], [set(), set()])

    assert metrics == {"no_answer_accuracy": 0.5}


def test_tc128_holdout_is_frozen_and_separate_from_the_tuning_set():
    holdout = load_evaluation_cases("holdout")
    tuning = load_evaluation_cases("tuning")
    canonical = json.dumps(holdout, sort_keys=True, separators=(",", ":")).encode()

    assert hashlib.sha256(canonical).hexdigest() == _HOLDOUT_FINGERPRINT
    normalized_tuning = {str(case["question"]).lower() for case in tuning}
    assert not [case["id"] for case in holdout if str(case["question"]).lower() in normalized_tuning]


def test_tc129_holdout_covers_every_category_with_valid_labels():
    holdout = load_evaluation_cases("holdout")
    article_ids = {article["id"] for article in _load_articles()}

    assert {case["category"] for case in holdout} == _HOLDOUT_CATEGORIES
    assert len({case["id"] for case in holdout}) == len(holdout)
    for case in holdout:
        assert set(case["relevant_article_ids"]) <= article_ids, case["id"]
        assert (case["category"] == "unanswerable") == (not case["relevant_article_ids"]), case["id"]


def test_tc130_category_breakdown_and_misses_name_the_failing_questions():
    cases = [
        {"id": "a", "category": "typo", "question": "suport hours", "relevant_article_ids": ["support-hours"]},
        {"id": "b", "category": "unanswerable", "question": "Do you ship abroad?", "relevant_article_ids": []},
    ]

    by_category = evaluate_by_category(cases)

    assert set(by_category) == {"typo", "unanswerable"}
    assert by_category["unanswerable"] == {"no_answer_accuracy": 1.0}
    assert [miss["id"] for miss in find_misses(cases)] == ["a"]


def test_tc131_holdout_report_never_fails_the_build(capsys):
    assert main(["--dataset", "holdout", "--report-only"]) == 0

    output = capsys.readouterr().out
    assert "Dataset: holdout (25 queries)" in output
    assert "precision@1:" in output
    assert "Report only: no quality gate applied." in output
