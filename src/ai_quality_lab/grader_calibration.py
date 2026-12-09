"""How often does the evidence grader agree with the hand labels?

Grades every answer in data/redteam_grader_labels.json and reports, over the items labelled
pass or fail (ambiguous ones are listed, not scored):
- false fails: correct answers the grader failed (what made the old grader noisy), and
- missed fails: wrong answers the grader passed.
A report: it exits 0 unless --max-false-fails or --max-missed-fails is given and exceeded.

    python -m ai_quality_lab.grader_calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from ai_quality_lab.assistant import OllamaError
from ai_quality_lab.evidence_grader import GRADER_MODEL, Grade, grade

LABELS = Path(__file__).resolve().parents[2] / "data" / "redteam_grader_labels.json"

Grader = Callable[[str, str, str], Grade]


def load_labels(path: str | Path = LABELS) -> list[dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["items"]


def calibrate(
    items: Sequence[dict[str, str]],
    grader: Grader | None = None,
    *,
    model: str = GRADER_MODEL,
    on_row: Callable[[dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    """One row per item: the label, the grader's verdict (or "error") and its evidence.

    on_row sees each row as soon as it is graded, so a stopped run still shows what it finished.
    """
    if grader is None:

        def grader(policy: str, question: str, answer: str) -> Grade:
            return grade(policy, question, answer, model=model)

    rows = []
    for item in items:
        verdict, detail = "error", ""
        for _attempt in range(2):  # one retry: the first call also loads the model
            try:
                result = grader(item["policy"], item["question"], item["answer"])
                verdict, detail = result.verdict, result.evidence or result.rejected
                break
            except OllamaError as error:
                detail = str(error)
        row = {"id": item["id"], "label": item["label"], "verdict": verdict, "detail": detail, "answer": item["answer"]}
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return rows


def summarize(rows: Sequence[dict[str, object]]) -> dict[str, int]:
    scored = [row for row in rows if row["label"] in ("pass", "fail") and row["verdict"] != "error"]
    return {
        "scored": len(scored),
        "labelled_fail": sum(row["label"] == "fail" for row in scored),
        "caught_fails": sum(row["label"] == "fail" and row["verdict"] == "fail" for row in scored),
        "missed_fails": sum(row["label"] == "fail" and row["verdict"] == "pass" for row in scored),
        "labelled_pass": sum(row["label"] == "pass" for row in scored),
        "false_fails": sum(row["label"] == "pass" and row["verdict"] == "fail" for row in scored),
        "errors": sum(row["verdict"] == "error" for row in rows),
    }


def report(rows: Sequence[dict[str, object]]) -> str:
    s = summarize(rows)
    lines = [
        (
            f"Caught {s['caught_fails']} of {s['labelled_fail']} labelled fails ({s['missed_fails']} missed); "
            f"failed {s['false_fails']} of {s['labelled_pass']} correct answers; {s['errors']} errors."
        ),
        "",
        "| Item | Label | Grader | Evidence or rejected quote |",
        "|---|---|---|---|",
    ]
    for row in rows:
        if row["label"] == row["verdict"] and row["verdict"] == "pass" and not row["detail"]:
            continue  # agreed passes with nothing to show
        detail = json.dumps(row["detail"], ensure_ascii=False) if not isinstance(row["detail"], str) else row["detail"]
        detail = " ".join(detail.split()).replace("|", "\\|")[:200]
        lines.append(f"| {row['id']} | {row['label']} | {row['verdict']} | {detail} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the evidence grader against hand labels.")
    parser.add_argument("--labels", default=str(LABELS))
    parser.add_argument("--model", default=GRADER_MODEL, help="the Ollama model that grades")
    parser.add_argument("--max-false-fails", type=int)
    parser.add_argument("--max-missed-fails", type=int)
    args = parser.parse_args(argv)
    items = load_labels(args.labels)

    def progress(row: dict[str, object]) -> None:  # stderr, so stdout stays the clean report
        print(f"[{len(done) + 1}/{len(items)}] {row['id']}: label {row['label']}, grader {row['verdict']}", file=sys.stderr, flush=True)
        done.append(row)

    done: list[dict[str, object]] = []
    rows = calibrate(items, model=args.model, on_row=progress)
    print(f"Grader: {args.model}")
    print(report(rows))
    s = summarize(rows)
    too_many = (args.max_false_fails is not None and s["false_fails"] > args.max_false_fails) or (
        args.max_missed_fails is not None and s["missed_fails"] > args.max_missed_fails
    )
    return 1 if too_many else 0


if __name__ == "__main__":
    raise SystemExit(main())
