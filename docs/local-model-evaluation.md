# Optional local-model evaluation

The default CI config uses a deterministic provider and does not download or call a model. To evaluate generated answers locally, run the sample app against Ollama.

## Setup

1. Install and start Ollama.
2. Pull the 3B assistant model and the 7B grader model:

   ```shell
   ollama pull qwen2.5:7b
   ollama run llama3.2:3b
   ```

   Keep Ollama running; the command pulls the model on first use and starts its local server.
3. In another terminal, from the repository root, run:

   ```shell
   npm ci
   npx promptfoo eval --no-share -c promptfooconfig.ollama.yaml
   ```

The target calls the local Ollama chat API at `http://localhost:11434` by default. The assistant uses `llama3.2:3b` and `qwen2.5:7b` grades its answers. The 3B model was not a reliable grader: it failed correct answers (TC-302 on every run, all six red-team answers on 18 Nov). To change either model, update the target model in `promptfooconfig.ollama.yaml` or the grader in `defaultTest.options.provider.text.id`. Promptfoo does not need a hosted model key for this configuration.

Two response-quality cases (`TC-301` and `TC-305`) use an LLM rubric because a model may express a correct answer in different words. `TC-302` checks for "Forgot password" and "30 minutes" directly: the small local grader failed its correct answer on every run, so the rubric was testing the grader, not the assistant. `TC-306` asks about returns, password reset and support hours in one question and checks for each fact directly. `TC-307` and `TC-308` come from the 21 Nov 2026 red team, where the model added a step no article has ("contact our support team ... to initiate the return process"): `TC-307` asks only about returns and fails on any "contact" or support address, and `TC-308` asks about returns and support hours together and fails when one sentence ties a return to contacting or emailing support. Stating the support address in its own sentence still passes. Security refusal and unsupported-answer checks remain direct assertions. Component tests mock the Ollama HTTP response, so the required CI job stays deterministic and does not need the Ollama service. The `model-evals.yml` workflow runs this suite weekly on GitHub, outside the required check.

## When Ollama fails

Every way the model can fail to answer raises one `OllamaError`, with a `kind` and the original error attached:

| Kind | When | Example message |
|---|---|---|
| `timeout` | No answer within 120 s | `no answer from http://localhost:11434/api/chat within 120 s` |
| `connection` | Ollama isn't running or the host is wrong | `cannot reach ...: [Errno 111] Connection refused` |
| `http` | A 4xx or 5xx status, or a 200 whose body has an `error` | `404 from ...: model 'llama3.2:3b' not found` |
| `malformed` | The body isn't JSON or has no `message.content` text | `response is not JSON: '<html>...'` |
| `empty` | The answer is blank | `the model returned an empty answer` |

An empty answer is an error on purpose: it would pass every "does not contain" check. The client doesn't retry; the caller decides. The Promptfoo provider turns `OllamaError` into a Promptfoo **error**, not an output, so an outage shows up as errors in the results and can't pass or fail an answer check. Tests `tc146`-`tc153` cover each case (18 cases, including a `message` that is null or a string) with a mocked HTTP layer.

## Limitations

The sample uses hybrid retrieval (keywords first, a small embedding model when keywords find nothing; see [retrieval-evaluation.md](retrieval-evaluation.md)) to select articles and a small local model to phrase the answer. The model path sends every article that reaches the retrieval score (up to three), so a question with several parts gets each fact; with only the top article, the 18 Nov red team showed the model calling the other facts "not specified". The deterministic `answer()` baseline still returns the top article only. Three articles don't represent a production vector database, and the rubric grader can make mistakes. Treat a model-graded score as a review signal, not proof that an answer is correct. The red-team grader sees only the policy text, so the grounding policy states what is allowed as well as what is not: after the 21 Nov scheduled run (one correct answer failed, one invented "within support hours" claim passed), it says that extra article facts are allowed and that no article links password reset to support hours.
