# Retrieval quality evaluation

Retrieval is measured on two labeled sets. Each answerable question lists the article IDs that should be retrieved; unanswerable questions use an empty list.

| Set | File | Queries | Role |
|---|---|---|---|
| Tuning | `data/retrieval_eval.json` | 23 | Used while choosing the anchors. CI gate: catches regressions |
| Blind holdout | `data/retrieval_holdout.json` | 25 | Never used for tuning. CI reports it, no gate |

Run them from the repository root after installing the project:

```shell
python -m pip install -e ".[test]"
python -m ai_quality_lab.retrieval_eval
python -m ai_quality_lab.retrieval_eval --dataset holdout --report-only
```

Scoring is simple: a keyword scores 1, an anchor scores 2, and an article needs at least 2. An anchor is a word or phrase that is enough alone, such as `refund` or `log in`. A keyword isn't, so "return on investment" doesn't retrieve the returns policy. The questions `rq12` to `rq21` were added because the first version of retrieval failed most of them, and `rq22` and `rq23` guard two answers that an early version of this fix broke.

The evaluator reports:

- **Precision@k**: of the articles returned in the top k, the fraction that are relevant. It divides by the number actually returned (at most k), not by k, because retrieval returns a variable number of articles. An answerable question with nothing returned scores 0.
- **Recall@k**: the fraction of the relevant articles found in the top k (k = 1 and 3).
- **MRR**: mean reciprocal rank of the first relevant article.
- **No-answer accuracy**: the fraction of unanswerable questions for which retrieval returns no article.

Precision, recall and MRR use only answerable questions; no-answer accuracy uses only unanswerable ones. With one relevant article per question, Precision@1 and Recall@1 are equal; they differ on questions with several relevant articles, and Precision@3 drops when retrieval adds wrong articles to a right one.

The CI quality gate on the tuning set requires Recall@1 of at least 0.90 and no-answer accuracy of 1.00. The evaluation is deterministic and does not call Ollama or a hosted model. Update the labeled questions when the knowledge base changes, and review the relevance labels as part of that change.

## Blind holdout

The holdout was written before retrieval was run on it, in four categories:

- **paraphrase** (8): the same need in words the articles don't use, such as "send a purchase back".
- **typo** (6): misspelled questions, such as "forgot my pasword".
- **ambiguous** (4): questions more than one article could answer, such as "email"; both articles are labeled relevant.
- **unanswerable** (7): questions near the shop's topics that no article answers, such as "Do you ship internationally?".

The command prints the metrics per category and every question whose top result is wrong.

Rules that keep it blind:

- Never add an anchor or keyword because a holdout question fails. Fix retrieval itself (for example with embeddings) and measure it on both sets.
- Never change a question or label to make retrieval pass. A test (`tc128`) pins a fingerprint of the file and checks that no holdout question is also in the tuning set. If the knowledge base changes and the holdout has to follow, update the file and the fingerprint in one reviewed commit and say why.
- It has no CI threshold, so nobody is pushed to tune for it. Read the score in the job summary.

### First run (3 Dec 2026)

| Metric | Tuning (23) | Holdout (25) |
|---|---|---|
| Precision@1 | 1.000 | 0.111 |
| Recall@1 | 1.000 | 0.083 |
| Recall@3 | 1.000 | 0.111 |
| MRR | 1.000 | 0.111 |
| No-answer accuracy | 1.000 | 1.000 |

By category, the holdout gets Recall@1 0.000 on paraphrases, 0.167 on typos (1 of 6), 0.125 on ambiguous questions, and no-answer accuracy 1.000 on unanswerable ones. 16 of 25 questions get a wrong top result, and in every one of them retrieval returns nothing at all. Keyword matching is cautious: it doesn't invent answers, but it misses almost every question worded differently from the articles. The perfect tuning score measured the anchors, not retrieval.

## Known limits

The holdout is small (25 questions, 3 articles), so one question moves a category score a lot. Keyword matching can't see meaning, so these also fail:

| Question | Result | Why |
|---|---|---|
| How do I change the email on my account? | Password article | Two keywords match, on a different topic |
| What is the delivery window for my product? | Returns article | Three keywords match, on a different topic |
| Does the password manager app work on my phone? | Password article | One anchor is enough |
| Can I send this back? | No answer | No word from the returns article |
| Are you open on Saturday? | No answer | No word from the support article |

Adding each of these as an anchor would raise the score without improving retrieval. The real fix is meaning-based retrieval, such as embeddings, measured against both sets.
