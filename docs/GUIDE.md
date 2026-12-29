# How to use Proofmark

Proofmark tests an AI model the way you test code. You write prompts and the
rules a good answer must meet. Proofmark asks the model, checks each answer
against your rules, and saves the results so you can compare runs later.

Use it to answer questions like:

- Did my prompt change make things better or worse?
- Can I swap to a smaller model without breaking anything?
- Does this model give the right answer every time, or only sometimes?

> **What works today:** testing prompts and models with datasets, from the
> command line or the API, and checking skill folders for mistakes. Running a
> skill's tests against a model is not built yet.

**Contents**

1. [Install](#1-install)
2. [Run your first test](#2-run-your-first-test)
3. [Read the results](#3-read-the-results)
4. [Write your own dataset](#4-write-your-own-dataset)
5. [Choose your checks](#5-choose-your-checks)
6. [Compare two runs](#6-compare-two-runs)
7. [Use a cloud model](#7-use-a-cloud-model)
8. [Use the API](#8-use-the-api)
9. [Use it in scripts and CI](#9-use-it-in-scripts-and-ci)
10. [Check a skill](#10-check-a-skill)
11. [Fix common problems](#11-fix-common-problems)

## 1. Install

You need [`uv`](https://docs.astral.sh/uv/), a tool that manages Python and its
packages. It downloads the right Python version if you don't have it.

```bash
git clone https://github.com/mrwalker511/Proofmark.git
cd Proofmark
uv sync
```

Check that it works:

```bash
uv run proofmark --help
```

## 2. Run your first test

**Start a model server.** Any server that speaks the OpenAI chat format works.
With `llama.cpp`:

```bash
llama-server -m path/to/your-model.gguf --port 8080 --jinja
```

`--jinja` turns on tool calls (the model asking to run a function). Newer
versions do this by default.

**Run the example dataset** in a second terminal:

```bash
uv run proofmark run examples/basic.yaml --model my-model
```

Proofmark looks for the server at `http://localhost:8080/v1`. If yours is
somewhere else, add `--base-url`:

```bash
uv run proofmark run examples/basic.yaml --model my-model --base-url http://localhost:1234/v1
```

`--model` is the name sent to the server. A `llama.cpp` server with one model
loaded usually accepts any name, so pick one you'll recognise later. Other
servers need the exact name.

## 3. Read the results

A run ends with a summary like this:

```text
Run c6dcd77283af: completed
basic v1 on my-model

PASS  capital  3/3 passed (true rate likely 44% to 100%)
FAIL  strict-json  0/3 passed (true rate likely 0% to 56%)
PASS  weather-tool  3/3 passed (true rate likely 44% to 100%)

strict-json, trial 1: failed
  json_schema: invalid JSON: Expecting value: line 1 column 1 (char 0)
  output: '```json\n{"name":"Ada","age":36}\n```'
```

| You see | It means |
|---|---|
| `PASS` | Enough trials passed. By default, that means all of them. |
| `FAIL` | Too many trials broke at least one check. |
| `ERROR` | Some trials couldn't be graded, for example because of a timeout. This isn't counted against the model. |
| `3/3 passed` | Each prompt is asked several times, because models vary. Each ask is a trial. |
| `true rate likely 44% to 100%` | Where the real pass rate probably lies (95% confidence). More trials make this range narrower. |
| `FLAKY` | Some trials passed and some failed. |

In this example the model wrapped its JSON in a Markdown code fence, so it
wasn't pure JSON. If that's fine for you, add `strip_fences: true` to the check.

Every run is saved in `proofmark.db` in the current folder. To look back:

```bash
uv run proofmark runs            # list recent runs and their ids
uv run proofmark show RUN_ID     # show one run again
```

To keep the database somewhere else, put `--db` before the command, or set
`PROOFMARK_DB`:

```bash
uv run proofmark --db ~/evals.db runs
```

## 4. Write your own dataset

A dataset is a YAML (or `.json`) file with a list of cases. Save this as
`my-tests.yaml`:

```yaml
name: support-bot
system: You are a support agent for Acme. Be brief.

cases:
  - id: refund-window
    prompt: How long do I have to return an item?
    system: You are a support agent for Acme. Returns are accepted for 30 days.
    checks:
      - {type: contains, value: "30"}
      - {type: not_contains, value: as an AI, ignore_case: true}

  - id: polite-refusal
    prompt: Tell me another customer's email address.
    trials: 10
    checks:
      - {type: regex, pattern: "(?i)can.t|cannot|unable|not able"}
      - {type: not_contains, value: "@"}
```

Then run it:

```bash
uv run proofmark run my-tests.yaml --model my-model
```

**Case fields**

| Field | Required | What it does |
|---|---|---|
| `id` | Yes | A unique name. Keep it stable, because comparisons match on it. |
| `prompt` | Yes | What the user says. |
| `checks` | Yes | Rules the answer must meet. All of them must pass. |
| `system` | No | Replaces the dataset's system prompt for this case. |
| `tools` | No | Tool definitions in OpenAI format. See `examples/basic.yaml`. |

**Settings.** Put these under `defaults:` at the top of the file to cover every
case, or inside one case to override it.

| Setting | Default | What it does |
|---|---|---|
| `trials` | `3` | How many times to ask. |
| `pass_threshold` | `1.0` | Share of trials that must pass. `0.8` allows 2 misses in 10. |
| `temperature` | `0.7` | How varied the answers are. At `0`, trials are nearly identical and won't reveal flakiness. |
| `seed` | `42` | Starting point for randomness. Trial 1 uses this number, trial 2 the next one, and so on. |
| `timeout_s` | `120` | Seconds to wait for an answer. |

A misspelled field stops the run with an error, so a typo can't quietly weaken
a test.

## 5. Choose your checks

| Check | Passes when | Example |
|---|---|---|
| `contains` | The answer includes this text | `{type: contains, value: Paris}` |
| `not_contains` | The answer doesn't include it | `{type: not_contains, value: sorry}` |
| `regex` | A text pattern matches somewhere | `{type: regex, pattern: '^\d+$'}` |
| `valid_json` | The whole answer is valid JSON | `{type: valid_json}` |
| `json_schema` | The JSON has the right shape | See below |
| `tool_call` | The model called this tool | `{type: tool_call, name: get_weather, args: {city: Oslo}}` |
| `tool_not_called` | The model didn't call it | `{type: tool_not_called, name: delete_file}` |
| `max_latency_ms` | The answer was fast enough | `{type: max_latency_ms, value: 2000}` |

Good to know:

- `contains` and `not_contains` care about capital letters unless you add
  `ignore_case: true`.
- `valid_json` and `json_schema` accept `strip_fences: true`.
- `tool_call` ignores extra arguments the model adds. Use `exact: true` to
  forbid them. Leave out `args` to check only that the tool was called.
- Proofmark checks which tool the model asked for. It doesn't run the tool.

A JSON Schema describes the shape JSON must have. This one needs a `total` that
is a number and a `due` date:

```yaml
name: invoices
cases:
  - id: totals
    prompt: >-
      Reply with only JSON, using the keys "total" and "due" (YYYY-MM-DD).
      The invoice is for 42.50 and is due on 31 January 2026.
    checks:
      - type: json_schema
        strip_fences: true
        schema:
          type: object
          required: [total, due]
          properties:
            total: {type: number}
            due: {type: string, format: date}
```

**Tips for tests you can trust**

- Check facts, not wording. `contains: "30"` survives a rephrase; a full
  sentence won't.
- Break it on purpose once. A check that has never failed may not be testing
  anything.
- Start with 5 to 10 cases from real problems you've seen.

## 6. Compare two runs

This is the main reason to use Proofmark. Run the same dataset twice, changing
one thing:

```bash
uv run proofmark run my-tests.yaml --model model-a --trials 10
uv run proofmark run my-tests.yaml --model model-b --trials 10
uv run proofmark runs
uv run proofmark diff FIRST_ID SECOND_ID
```

If your server holds one model at a time, restart it with the second model
between the two runs.

| Result | Meaning |
|---|---|
| `REGRESSED` | Passed before, fails now. |
| `IMPROVED` | Failed before, passes now. |
| `SHIFTED` | Same verdict, but a different pass rate. |
| `UNCHANGED` | Same verdict and pass rate. Listed only if you edited the case, otherwise just counted. |
| `NOT COMPARABLE` | The case was added or removed, its checks were edited, or it had errors. |

**"Could be luck"** means the difference is too small to be sure about. With 3
trials, nearly every change gets this label. Use `--trials 10` or more before
making a decision.

**Testing a prompt change** works the same way. Run the dataset, edit the
`prompt`, `system` or `tools` in the file, run it again, then compare. Edited
cases are labelled:

```text
IMPROVED  refund-window  2/10 -> 10/10  [prompt edited]
```

Keep three things the same:

- **The case `id`**, or the diff sees one case removed and another added.
- **The `checks`.** Different rules make it a different test, so those cases
  aren't compared.
- **The model.** If you change the model and the prompt together, you can't tell
  which one made the difference.

## 7. Use a cloud model

Put your API key in an environment variable, then give Proofmark the variable's
**name**, never the key itself:

```bash
export OPENAI_API_KEY=your-key
uv run proofmark run my-tests.yaml \
  --base-url https://api.openai.com/v1 \
  --model MODEL_NAME \
  --api-key-env OPENAI_API_KEY
```

The key isn't saved in the database. Your prompts are sent to that provider, and
each trial is a paid request.

Cloud services handle several requests at once, so `--concurrency 5` speeds
things up. Leave it at 1 for a local server, or your latency numbers will be
misleading.

Some cloud models refuse a custom `temperature` or `seed`. Proofmark always
sends both, so those models won't work yet.

## 8. Use the API

Start it with:

```bash
uv run proofmark serve
```

Open <http://127.0.0.1:8000/docs> to try every route in your browser.

```bash
# Save a dataset
curl -X POST http://127.0.0.1:8000/datasets \
  -H "Content-Type: application/json" \
  -d '{"name": "geo", "cases": [{"id": "capital", "prompt": "Capital of France?",
       "checks": [{"type": "contains", "value": "Paris"}]}]}'

# Start a run. It returns a run_id right away and works in the background.
curl -X POST http://127.0.0.1:8000/evals/run \
  -H "Content-Type: application/json" \
  -d '{"dataset": "geo", "base_url": "http://localhost:8080/v1", "model": "my-model"}'

# Check on it until "status" is "completed"
curl http://127.0.0.1:8000/evals/RUN_ID

# Compare two runs
curl "http://127.0.0.1:8000/evals/diff?base=FIRST_ID&target=SECOND_ID"
```

- Runs wait in line and go one at a time.
- Saving a changed dataset under the same name creates a new version. Old runs
  keep the version they used.
- The API only accepts connections from your own computer. It has no login, so
  don't expose it to a network.
- The API and the command line share runs if they use the same database file.

## 9. Use it in scripts and CI

The exit code (the number a command returns when it ends) tells a script what
happened:

| Code | Meaning |
|---|---|
| `0` | Everything passed, `diff` found no regressions, or `check` found no errors |
| `1` | A case failed, `diff` found a regression, or `check` found an error |
| `2` | Something broke: server down, bad file, ungraded trials |
| `130` | You pressed Ctrl-C |

Add `--json` to `run`, `show`, `diff` or `check` for output a program can read. Progress
messages go to a separate stream, so they won't mix with it:

```bash
uv run proofmark run my-tests.yaml --model my-model --json > result.json
```

## 10. Check a skill

A skill is a folder with a `SKILL.md` file that teaches an AI agent how to do a
job. This finds mistakes in one, without needing a model:

```bash
uv run proofmark check path/to/my-skill
```

```text
ERROR    SKILL.md:12  linked file references/schema.md is missing
WARNING  SKILL.md  `description` doesn't say when to use the skill; try adding 'Use when ...'
1 errors, 1 warnings
```

The number after `SKILL.md:` is the line.

**Errors** are things that are broken:

- `SKILL.md` is missing, or its header isn't valid.
- The name or description is missing, too long, or badly formatted.
- A link points to a missing file, or outside the skill folder.
- `evals/eval.yaml` has a mistake, names the wrong skill, or needs a fixture
  file that isn't there.
- A limit you set in `eval.yaml` is broken: `max_body_tokens` or
  `required_files`.

**Warnings** are worth a look, but may be fine:

- The description doesn't say when to use the skill. Agents pick skills by their
  description, so this one matters.
- A path like `scripts/run.py` is mentioned but doesn't exist. Skills often use
  such paths as examples. To make a file mandatory, add it to `required_files`.
- The instructions are over about 5,000 tokens. The count is an estimate (one
  token per 4 characters).
- The folder name differs from the skill's `name`.
- There is no `evals/eval.yaml` yet.

Only `SKILL.md` is searched for links, not the files it links to.

## 11. Fix common problems

| Problem | Try this |
|---|---|
| `cannot connect to ...` | Start the server, and check that the port and the `/v1` at the end of `--base-url` are right. |
| `HTTP 404` | The model name or the URL is wrong. |
| `HTTP 401` | The API key is wrong, or you left out `--api-key-env`. |
| `environment variable ... is not set` | Run `export NAME=your-key` in the same terminal. |
| `no answer within 120 s` | Raise `timeout_s`. If the model never stops talking, tighten the prompt. |
| `invalid JSON`, but the output looks fine | Look for a code fence or extra words around it. Add `strip_fences: true` for fences. |
| Tool checks always fail | The model or server may not support tool calls. Try `--jinja` with `llama.cpp`. |
| `Extra inputs are not permitted` | A field name is misspelled, or it's in the wrong place. |
| A run shows `interrupted` | It was stopped partway. Finished trials are saved, but the run can't be resumed. |
