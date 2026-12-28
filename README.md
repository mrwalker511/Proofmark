# Proofmark

A local-first eval and regression harness for LLM prompts, model swaps, and
agent skills (`SKILL.md` files). Grading is deterministic: same output in,
same verdict out.

**Status:** early build. The test-suite format, graders, SQLite storage and model
client exist. There is no command or API to run them yet.

## Develop

```bash
uv sync
uv run pytest
```

## Skill test suites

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
