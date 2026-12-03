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
python -m ai_quality_lab.retrieval_eval --compare
```

`--retriever keyword|semantic|hybrid` picks the retriever (default `hybrid`, the one the assistant uses). `--compare` prints every retriever on both sets as one table; CI adds it to the job summary. The first semantic run downloads the embedding model (about 70 MB) into `.fastembed_cache`; after that it runs offline.

## Retrievers

| Retriever | How it ranks | Returns nothing when |
|---|---|---|
| `keyword` | Keywords score 1, anchors 2 | No article reaches 2 |
| `semantic` | Cosine similarity between the question and each article's text, from `BAAI/bge-small-en-v1.5` on the CPU (fastembed 0.9.1) | No article reaches 0.70 |
| `hybrid` (default) | Keyword first; semantic only when keyword finds nothing | Neither finds one |

The assistant uses `hybrid`. `AI_QUALITY_RETRIEVER=keyword` switches it back to keyword retrieval, which needs no model. Hybrid can only add answers: every question keyword retrieval answers keeps its answer (test `tc138` checks this on both sets with the real model).

The semantic threshold, 0.70, comes from the **tuning set only**, by a rule fixed before the holdout was run: it must sit above the best similarity of every unanswerable tuning question. The highest is 0.697 ("Is delivery free?" against the returns article). Test `tc137` checks the rule with the real model, so a new model or fastembed version that breaks it fails CI. The fix then is to work the threshold out again from the tuning set, never from the holdout. The articles are embedded as written; no text was added for retrieval.

Semantic retrieval alone isn't enough. On the tuning set, "Is delivery free?" (0.697, unanswerable) scores higher than "I can't log in" (0.658, answerable), so no threshold separates them. That's why keyword answers first.

## Keyword scoring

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

### Semantic retrieval benchmark (3 Dec 2026)

The second holdout run, after hybrid retrieval was built and its threshold fixed from the tuning set:

| Retriever | Set | Recall@1 | Precision@1 | Recall@3 | MRR | No-answer accuracy |
|---|---|---|---|---|---|---|
| keyword | tuning | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| keyword | holdout | 0.083 | 0.111 | 0.111 | 0.111 | 1.000 |
| semantic | tuning | 0.438 | 0.438 | 0.438 | 0.438 | 1.000 |
| semantic | holdout | 0.278 | 0.278 | 0.278 | 0.278 | 1.000 |
| hybrid | tuning | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid | holdout | 0.361 | 0.389 | 0.389 | 0.389 | 1.000 |

Hybrid raises holdout Recall@1 from 0.083 to 0.361, keeps every tuning result, and still answers no unanswerable question. By category, paraphrases go from 0 of 8 to 5 of 8. Typos stay at 1 of 6: the embedding model doesn't repair misspellings. Ambiguous questions stay at 0.125.

### Holdout runs

Every look at the holdout makes it a little less blind, so each one is logged here:

| Date | What was run | Changed because of it |
|---|---|---|
| 3 Dec 2026 | Keyword retrieval (first run) | Nothing |
| 3 Dec 2026 | Keyword, semantic and hybrid, after the semantic method and threshold were fixed from the tuning set | Nothing |

The next idea, a typo-tolerant match, would be the third look and would target a category that is known to fail. Before relying on more rounds, write a fresh holdout the retrievers have never seen.

## Known limits

The holdout is small (25 questions, 3 articles), so one question moves a category score a lot. Keyword matching can't see meaning, so these also fail:

| Question | Result | Why |
|---|---|---|
| How do I change the email on my account? | Password article | Two keywords match, on a different topic |
| What is the delivery window for my product? | Returns article | Three keywords match, on a different topic |
| Does the password manager app work on my phone? | Password article | One anchor is enough |
| Can I send this back? | No answer | No word from the returns article |
| Are you open on Saturday? | No answer | No word from the support article |

Adding each of these as an anchor would raise the score without improving retrieval. Hybrid retrieval fixes none of them (checked 3 Dec 2026): keywords match the first three, wrongly, so the semantic fallback never runs, and the last two stay below the 0.70 threshold. A keyword match on the wrong topic is now the main weakness. The embedding model also adds a dependency and a model download, and a 3-article knowledge base can't show how well it scales.
