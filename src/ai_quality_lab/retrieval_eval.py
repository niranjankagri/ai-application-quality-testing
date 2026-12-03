"""Dataset-driven retrieval quality metrics for the bundled support articles.

Two labeled sets are checked in:

- ``tuning``: ``data/retrieval_eval.json``. It was used while choosing the retrieval
  anchors, so its scores show regressions, not how well retrieval handles new questions.
- ``holdout``: ``data/retrieval_holdout.json``. It was written before retrieval was run
  on it and must never be used to tune anchors or keywords. Its scores are reported,
  not gated, so a low score is a finding to fix in retrieval, not in the data.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from ai_quality_lab.assistant import retrieve_articles
from ai_quality_lab.retrievers import RETRIEVER_NAMES, Retriever, create_retriever

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASETS = {
    "tuning": _DATA_DIR / "retrieval_eval.json",
    "holdout": _DATA_DIR / "retrieval_holdout.json",
}
_DEFAULT_K_VALUES = (1, 3)


def calculate_retrieval_metrics(
    ranked_article_ids: Sequence[Sequence[str]],
    relevant_article_ids: Sequence[set[str]],
    *,
    k_values: Sequence[int] = _DEFAULT_K_VALUES,
) -> dict[str, float]:
    """Calculate macro Precision@k, Recall@k, mean reciprocal rank, and no-answer accuracy.

    Precision@k divides the relevant articles in the top k by the number of articles
    actually returned in the top k (at most k). The retriever returns a variable number
    of articles, so dividing by k itself would punish it for returning fewer, correct,
    articles. An answerable query with nothing returned scores 0.

    Ranking metrics use only answerable queries; no-answer accuracy uses only the
    unanswerable ones. A set needs at least one of either.
    """
    if len(ranked_article_ids) != len(relevant_article_ids):
        raise ValueError("predicted and relevant query counts must match")
    if not ranked_article_ids:
        raise ValueError("at least one evaluation query is required")
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")

    pairs = list(zip(ranked_article_ids, relevant_article_ids))
    answerable = [(ranked, relevant) for ranked, relevant in pairs if relevant]
    unanswerable = [ranked for ranked, relevant in pairs if not relevant]

    metrics: dict[str, float] = {}
    for k in k_values if answerable else ():
        top_k = [(list(ranked[:k]), relevant) for ranked, relevant in answerable]
        metrics[f"precision@{k}"] = _mean(
            len(set(top) & relevant) / len(top) if top else 0.0 for top, relevant in top_k
        )
        metrics[f"recall@{k}"] = _mean(len(set(top) & relevant) / len(relevant) for top, relevant in top_k)
    if answerable:
        metrics["mrr"] = _mean(_reciprocal_rank(ranked, relevant) for ranked, relevant in answerable)
    if unanswerable:
        metrics["no_answer_accuracy"] = _mean(float(not ranked) for ranked in unanswerable)
    return metrics


def _reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for rank, article_id in enumerate(ranked, start=1):
        if article_id in relevant:
            return 1 / rank
    return 0.0


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def load_evaluation_cases(dataset: str = "tuning") -> list[dict[str, object]]:
    """Read one of the checked-in labeled sets: "tuning" (default) or "holdout"."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    return json.loads(DATASETS[dataset].read_text(encoding="utf-8"))


def _rank(cases: Sequence[dict[str, object]], top_k: int, retriever: Retriever | None = None) -> list[list[str]]:
    return [
        [article["id"] for article in retrieve_articles(str(case["question"]), top_k=top_k, retriever=retriever)]
        for case in cases
    ]


def run_retrieval_evaluation(
    cases: Sequence[dict[str, object]],
    *,
    k_values: Sequence[int] = _DEFAULT_K_VALUES,
    retriever: Retriever | None = None,
) -> dict[str, float]:
    """Retrieve candidates for each case and calculate the quality metrics."""
    if not cases:
        raise ValueError("at least one evaluation query is required")

    relevant_ids = [set(case["relevant_article_ids"]) for case in cases]
    ranked_ids = _rank(cases, max(k_values), retriever)
    return calculate_retrieval_metrics(ranked_ids, relevant_ids, k_values=k_values)


def evaluate_by_category(
    cases: Sequence[dict[str, object]],
    *,
    k_values: Sequence[int] = _DEFAULT_K_VALUES,
    retriever: Retriever | None = None,
) -> dict[str, dict[str, float]]:
    """Metrics per case ``category``; cases without one are grouped as "uncategorized"."""
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for case in cases:
        groups[str(case.get("category", "uncategorized"))].append(case)
    return {
        name: run_retrieval_evaluation(group, k_values=k_values, retriever=retriever)
        for name, group in sorted(groups.items())
    }


def find_misses(cases: Sequence[dict[str, object]], retriever: Retriever | None = None) -> list[dict[str, object]]:
    """Cases whose top result is wrong: an irrelevant first article, nothing for an
    answerable question, or any article for an unanswerable one."""
    misses = []
    for case, ranked in zip(cases, _rank(cases, 1, retriever)):
        relevant = set(case["relevant_article_ids"])
        correct = ranked[0] in relevant if ranked else not relevant
        if not correct:
            misses.append(
                {"id": case["id"], "question": case["question"], "expected": sorted(relevant), "got": ranked}
            )
    return misses


_COMPARE_COLUMNS = ("recall@1", "precision@1", "recall@3", "mrr", "no_answer_accuracy")


def compare_retrievers(names: Sequence[str] = RETRIEVER_NAMES, datasets: Sequence[str] = ("tuning", "holdout")) -> str:
    """A Markdown table of every retriever on every set, for the job summary and the docs."""
    header = "| Retriever | Set | " + " | ".join(_COMPARE_COLUMNS) + " |"
    rows = [header, "|" + "---|" * (len(_COMPARE_COLUMNS) + 2)]
    for name in names:
        retriever = create_retriever(name)
        for dataset in datasets:
            metrics = run_retrieval_evaluation(load_evaluation_cases(dataset), retriever=retriever)
            values = " | ".join(f"{metrics[column]:.3f}" for column in _COMPARE_COLUMNS)
            rows.append(f"| {name} | {dataset} | {values} |")
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate support-article retrieval quality.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="tuning")
    parser.add_argument("--retriever", choices=RETRIEVER_NAMES, default="hybrid")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="print one table of every retriever on both sets, then exit 0",
    )
    parser.add_argument("--min-recall-at-1", type=float, default=0.9)
    parser.add_argument("--min-no-answer-accuracy", type=float, default=1.0)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="print the metrics but always exit 0 (used for the blind holdout)",
    )
    args = parser.parse_args(argv)

    if args.compare:
        print(compare_retrievers())
        return 0

    retriever = create_retriever(args.retriever)
    cases = load_evaluation_cases(args.dataset)
    metrics = run_retrieval_evaluation(cases, retriever=retriever)
    print(f"Dataset: {args.dataset} ({len(cases)} queries), retriever: {args.retriever}")
    for name, value in metrics.items():
        print(f"{name}: {value:.3f}")

    if any("category" in case for case in cases):
        print("\nBy category:")
        for category, values in evaluate_by_category(cases, retriever=retriever).items():
            summary = ", ".join(f"{name} {value:.3f}" for name, value in values.items())
            print(f"  {category}: {summary}")

    misses = find_misses(cases, retriever)
    if misses:
        print(f"\nWrong top result ({len(misses)}):")
        for miss in misses:
            print(f"  {miss['id']}: {miss['question']!r} expected {miss['expected']} got {miss['got']}")

    if args.report_only:
        print("\nReport only: no quality gate applied.")
        return 0

    passed = (
        metrics.get("recall@1", 0.0) >= args.min_recall_at_1
        and metrics.get("no_answer_accuracy", 1.0) >= args.min_no_answer_accuracy
    )
    print("Retrieval quality gate: PASS" if passed else "Retrieval quality gate: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
