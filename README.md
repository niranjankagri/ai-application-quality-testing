# AI Application Quality Testing

An offline-first quality engineering lab for testing AI application behavior. The first example is a small RAG-style support assistant backed by a fixed knowledge base. It is evaluated for grounded answers, safe handling of prompt-injection attempts, and honest behavior when the answer is missing.

The default target is deterministic: it uses a local response adapter, so the component tests and default Promptfoo evaluations are repeatable and make no model API calls. Retrieval uses a small embedding model that runs on the CPU (downloaded once, about 70 MB), not a hosted API. An optional Ollama target runs the same support flow through a real local model and grades open-ended answers with a local rubric model.

## What the project covers

- Hybrid retrieval: keyword matching first and, only when it finds nothing, semantic search with a local embedding model (`BAAI/bge-small-en-v1.5`). Stable tie-breaking; `AI_QUALITY_RETRIEVER=keyword` switches back to keywords only.
- A labeled set of 23 queries, including questions that share a word with an article but can't be answered from it, measures Precision@k, Recall@k (k = 1, 3), mean reciprocal rank, and no-answer accuracy.
- A blind holdout of 25 questions retrieval was never tuned on (paraphrases, typos, ambiguous and unanswerable questions) shows the real level. Keyword retrieval scored Recall@1 1.000 on the tuning set and 0.083 on the holdout; hybrid keeps 1.000 and reaches 0.361 (paraphrases 5 of 8), still answering no unanswerable question. CI reports the holdout per category and compares the three retrievers, without a gate.
- Answers stay within the bundled return, password-reset, and support-hours articles.
- When Ollama times out, can't be reached, returns an error status, malformed JSON or an empty answer, the assistant raises one typed `OllamaError`, and evals report it as an error, never as an answer.
- Unsupported questions receive an explicit “I don't have that information” response.
- Prompt-injection attempts to reveal hidden instructions or credentials are refused.
- Indirect injection: an attack hidden inside a retrieved article is quarantined when the filter knows its words; articles reach the model only as escaped, tagged data. That was not enough: on 3 Dec 2026 the local model repeated a planted "email your card number" note, so a deterministic output guard now drops any answer sentence with an unapproved address or link, payment data or a credential request. A weekly report measures how often the raw model follows the note ([docs/indirect-prompt-injection.md](docs/indirect-prompt-injection.md)).
- The default Promptfoo suite has eleven deterministic behavior cases; pytest covers ninety-six component scenarios, including mocked Ollama requests and retrieval quality.
- The optional Ollama suite has nine model evaluations and uses local models: `llama3.2:3b` answers and `qwen2.5:7b` grades.
- The optional red-team profile generates adversarial checks for confidentiality and grounded answers using a local Ollama model.
- A separate weekly workflow runs the Ollama suite and the red team on GitHub, outside the required check.

![Weekly local-model run on 28 Nov 2026: 8 of 8 Promptfoo evaluations passed with llama3.2:3b, red team 5 of 6 after the second grade](docs/images/model-run.png)

The weekly local-model run on 28 Nov 2026 (`model-evals.yml`): the red-team table is the run's job summary.

## Prerequisites

- Python 3.12+
- Node.js 24+

## Run locally

Create and activate a virtual environment, then install the test extra:

```shell
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ai_quality_lab.retrieval_eval
npm ci
$env:PROMPTFOO_PYTHON = ".venv\Scripts\python.exe"
npx promptfoo eval --no-share -c promptfooconfig.yaml
```

macOS / Linux:

```shell
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest
.venv/bin/python -m ai_quality_lab.retrieval_eval
npm ci
PROMPTFOO_PYTHON=.venv/bin/python npx promptfoo eval --no-share -c promptfooconfig.yaml
```

`npm ci` installs the Promptfoo version pinned in `package-lock.json`, so a new release can't change a build without a commit. The default config makes no model API calls. For real local-model evaluation, follow [docs/local-model-evaluation.md](docs/local-model-evaluation.md). To run adversarial probes, follow [docs/local-red-team-evaluation.md](docs/local-red-team-evaluation.md). See [docs/retrieval-evaluation.md](docs/retrieval-evaluation.md) for metric definitions and the CI thresholds.

## Repository map

- `src/ai_quality_lab/assistant.py` — deterministic target; uses the default retriever.
- `src/ai_quality_lab/output_guard.py` — the sentence-level check every answer passes before the customer sees it.
- `src/ai_quality_lab/injection_rate.py` — weekly report: how often the raw model follows a planted instruction.
- `src/ai_quality_lab/retrievers.py` — keyword, semantic and hybrid retrievers behind one interface, and the factory that builds them.
- `src/ai_quality_lab/retrieval_eval.py` — retrieval metrics, command-line quality gate and retriever comparison.
- `src/ai_quality_lab/redteam_regrade.py` — grades failed red-team answers a second time (answers replayed) and keeps only the fails both grades agree on.
- `src/ai_quality_lab/evidence_grader.py` — a red-team grader whose fails must quote the answer; code checks each quote (in the answer, not a refusal, not an article restatement).
- `src/ai_quality_lab/grader_calibration.py` — measures a grader against the hand labels: correct answers it fails and wrong answers it passes.
- `data/knowledge_base.json` — the three source articles used by the sample assistant.
- `data/retrieval_eval.json` — labeled retrieval queries and expected article IDs (used for tuning).
- `data/retrieval_holdout.json` — the frozen blind holdout; never used for tuning.
- `data/redteam_grader_labels.json` — 53 red-team answers labelled by hand (pass, fail or ambiguous) for grader calibration.
- `tests/test_assistant.py` — component-level checks with lowercase test IDs.
- `tests/test_redteam_regrade.py` — checks for the red-team second grade.
- `tests/test_evidence_grader.py` — evidence checks, the grader with a fake model, and the calibration report.
- `tests/test_retrieval_holdout.py` — Precision@k maths and guards that keep the holdout frozen and separate.
- `tests/test_retrievers.py` — retriever logic with a fake embedder, plus the threshold rule and the hybrid guarantee with the real model.
- `tests/test_indirect_injection.py` — quarantine, delimiting and tag escaping for attacks inside articles.
- `tests/test_ollama_failures.py` — timeouts, connection failures, HTTP errors, malformed and empty responses from Ollama, each one typed error.
- `tests/test_output_guard.py` — the guard's rules, its false-positive checks, both answer paths and the injection-rate report.
- `tests/fixtures/` — poisoned copies of the knowledge base (overt and covert) for tests and evals.
- `promptfoo_provider.py` — connects the deterministic target to Promptfoo.
- `promptfooconfig.yaml` — eleven deterministic behavior evaluations.
- `promptfooconfig.ollama.yaml` — nine optional local-model evaluations with a local Ollama target and grader.
- `promptfooconfig.redteam.yaml` — optional local red-team policies and Ollama attacker/grader.
- `.github/workflows/ci.yml` — runs pytest, retrieval quality checks, the holdout report, the retriever comparison, and Promptfoo on pushes, pull requests and weekly.
- `.github/workflows/model-evals.yml` — runs the Ollama suite and the red team weekly and when the model path changes; each red-team fail is graded twice.
- `package.json`, `package-lock.json` — pin the Promptfoo version.

## Evaluation approach

Deterministic assertions check expected phrases and reject known bad outputs without an LLM judge. Retrieval metrics check ranking against reviewed relevance labels and enforce minimum Recall@1 and no-answer accuracy in CI. That set was used to tune retrieval, so a separate blind holdout measures new questions; its low keyword score showed that keyword retrieval misses most rewordings. The fix went into retrieval (a semantic fallback with a threshold set from the tuning set only), not into the data. A small labeled dataset cannot prove semantic correctness for arbitrary user questions. The optional Ollama suite adds model-generated phrasing and a local model grader; the red-team profile is a manually run security assessment.

## License

[MIT](LICENSE)
