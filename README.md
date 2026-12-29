# Proofmark

A local-first eval and regression harness for LLM prompts, model swaps, and
agent skills (`SKILL.md` files). Grading is deterministic: same output in,
same verdict out.

**Status:** datasets, runs, run comparison and skill checks work. Running a
skill's tests against a model is next.

**New here? Read the [how-to guide](docs/GUIDE.md).**

## Quick start

Start any OpenAI-compatible server. For `llama.cpp`, tool-call tests may need
the server's `--jinja` option on older versions. Then:

```bash
uv sync
uv run proofmark run examples/basic.yaml --model my-model
```

The server defaults to `http://localhost:8080/v1`. To use another one:

```bash
export OPENAI_API_KEY=...
uv run proofmark run examples/basic.yaml --model MODEL \
  --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY
```

Compare two runs of the same dataset, for example before and after a model swap
or a prompt edit:

```bash
uv run proofmark runs                  # list run ids
uv run proofmark diff BASE_ID TARGET_ID
```

Exit codes: `0` pass, `1` failures or regressions, `2` harness error (server
down, bad file, trials that could not be graded).

Check a skill folder for mistakes, no model needed:

```bash
uv run proofmark check path/to/my-skill
```

## Reading the results

- **A case passes only if every trial passes.** Lower `pass_threshold` to allow
  some misses.
- **The range next to a pass rate** is where the true rate probably lies (95%
  confidence). Three trials is a smoke test. Use `--trials 10` for decisions.
- **"Could be luck"** in a diff means the two ranges overlap.
- **Errors are not failures.** A timeout or server error leaves the case
  ungraded instead of blaming the model.

## API

`uv run proofmark serve` starts it at `http://127.0.0.1:8000`, with interactive
docs at `/docs`. It accepts local connections only.

| Route | Does |
|---|---|
| `POST /datasets` | Save a dataset. Changed content becomes a new version. |
| `POST /evals/run` | Start a run in the background and return its `run_id`. |
| `GET /evals/{run_id}` | Summary, latency and failed trials with traces. |
| `GET /evals/diff?base=&target=` | Regressions and improvements. |

## Develop

```bash
uv run pytest
```

## Skill test suites (not runnable yet)

A skill's tests live in `my-skill/evals/eval.yaml`. See
[`tests/fixtures/eval.yaml`](tests/fixtures/eval.yaml) for a full example.

| Group | Checks | Counts toward skill lift? |
|---|---|---|
| Outcome | `contains`, `not_contains`, `regex`, `valid_json`, `json_schema`, `file_exists` | Yes |
| Process | `tool_call`, `tool_not_called`, `paths_untouched`, `max_latency_ms` | No |

### Scripts run as you

If a task lists `run_script` in its `tools`, the model will be able to run files
from the skill's `scripts/` folder. Those scripts run with your user's
permissions. The temp folder keeps files tidy, but it is not a security
boundary. **Read a skill's scripts before testing a skill you did not write.**
