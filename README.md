# prompt-ci

Unit tests for LLM prompts and LLM-powered functions.

You write a suite in YAML: a **target** (a prompt template sent to Claude, or a Python function from your own project) and a list of **tests** (inputs and variables). `prompt-ci run` then:

- runs the tests concurrently, with a timeout on every call;
- caches every successful answer, so re-runs are free;
- stops calling the model once the run reaches a spending limit;
- logs tokens, cost and latency for every test.

Day 6 status: suites, the runner, the cache and the cost guard work. Checks (assertions on the output) are parsed but reported as `not run`; they arrive on Day 7.

## 30-second quickstart (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

prompt-ci run examples/python_target/suite.yaml       # no API key needed

Copy-Item .env.example .env                            # then put your key in .env
prompt-ci run examples/haiku/suite.yaml               # 3 real calls, a fraction of a cent
prompt-ci run examples/haiku/suite.yaml               # again: all 3 cached, $0
```

## Command

```
prompt-ci run SUITE.yaml [--no-cache] [--out results/] [--max-cost 1.00] [--only TEST_ID] [--dry-run]
                         [--timeout 60] [--concurrency 5] [--cache-dir .prompt-ci-cache] [-v]
```

| Option | Meaning |
|---|---|
| `--no-cache` | Don't read the cache. Successful results are still written to it. |
| `--out DIR` | Where results go: `DIR/<timestamp>.jsonl` plus `DIR/latest.jsonl`, one JSON line per test. |
| `--max-cost USD` | Cost guard (default 1.00). Before each uncached call, if the run has already spent this much, no new calls start and the remaining tests are marked `skipped`. Cache hits are still served because they cost nothing. Up to `--concurrency` calls can be in flight when the limit is reached, so a run can go slightly over. |
| `--only ID` | Run just this test (repeatable). |
| `--dry-run` | List the tests and which are cache hits or misses. Calls nothing, writes nothing. |
| `--timeout S` | Per-call timeout in seconds (default 60). |
| `--concurrency N` | Calls in flight at once (default 5). |

Exit codes: `0` all tests ran OK, `1` a test errored or was skipped, `2` invalid suite or arguments.

`ANTHROPIC_API_KEY` comes from the environment, or from a `.env` file in the current folder (see `.env.example`).

## Suite format

```yaml
name: my suite
target:                  # see "Target types" below
  type: prompt
  prompt: prompt.md
  model: claude-haiku-5-5
  max_tokens: 200
cache_files:             # optional: files whose contents are part of the cache key
  - prompt.md
defaults:                # optional: applied to every test
  vars: { tone: friendly }
  checks:
    - type: line_count   # Day 7
      equals: 3
tests:
  - id: autumn           # required, unique
    description: A seasonal topic
    input: some text     # or input_file: path/to/input.txt (not both); optional
    vars: { topic: autumn leaves }   # merged over defaults.vars
    checks: []           # added after defaults.checks
```

Paths (`prompt`, `cache_files`, `input_file`, `python_path`) are relative to the suite file. Unknown keys are errors, so a typo fails loudly. Every validation error names the field and the test, for example:

```
tests[1] (id='compiler').vars: no value for placeholder(s) {{topic}}; add them to the test's vars or defaults.vars
target.max_tokens: is required
```

## Target types

### `type: prompt`: a template sent to Claude

```yaml
target:
  type: prompt
  prompt: haiku.md          # template file with {{var}} placeholders
  model: claude-haiku-5-5
  max_tokens: 200
  thinking: disabled        # optional: adaptive | disabled (omit = the model's default)
  effort: low               # optional: low | medium | high | xhigh | max
```

- **Filling the template:** each `{{name}}` is filled from the test's vars. `{{input}}` is the test's input. A placeholder with no value is a validation error.
- **One message per test:** the filled template is sent as a single user message.
- **No sampling parameters:** `temperature`, `top_p` and `top_k` are never sent, because the current API rejects them.
- **Cost:** priced from the model that actually answered (`response.model`).
- **Failed answers:** a reply cut off at `max_tokens`, or a refusal, is recorded as an error, never as an answer. Failed calls are never cached.

### `type: python`: your real pipeline

```yaml
target:
  type: python
  function: "app.pipeline:run_for_eval"   # imported from the suite's folder
  python_path: [../src]                    # optional extra import roots
cache_files:
  - ../src/app/pipeline.py                 # so editing the code invalidates the cache
  - ../prompts/roast.md
```

The function is called as `fn(input: str, vars: dict) -> dict`. It can be a normal function or an `async def` function. It must return at least `{"output": str | dict}`, and can also return token usage:

```python
{"output": "...", "usage": {"input_tokens": 812, "output_tokens": 140, "cost_usd": 0.0015, "model": "claude-sonnet-5-5"}}
```

If `cost_usd` is missing, prompt-ci works out the cost from `model` and the token counts. This lets a project test its whole pipeline (pre-processing, the prompt, parsing, post-processing), not just one prompt. An exception, a timeout or a malformed return value is recorded as that test's error, and the run continues.

## Cache

The cache key is the sha256 of:

- the target type;
- the rendered prompt (prompt targets) or the function path (python targets);
- the test's input and vars;
- the model, `max_tokens`, `thinking` and `effort`;
- the contents of every `cache_files` entry.

Entries are stored in `.prompt-ci-cache/`, which is gitignored. A cache hit costs $0 and is marked `cached: true`.

For prompt targets, editing the template changes the rendered prompt, so it causes a cache miss. For python targets, list your prompt and code files in `cache_files` so that editing them causes a miss too.

## Results

Each line in `results/latest.jsonl` looks like this:

```json
{"run_id": "20261123T220121569996Z", "suite": "haiku", "test_id": "autumn", "status": "ok",
 "output": "...", "input_tokens": 31, "output_tokens": 22, "cost_usd": 0.0000141, "latency_ms": 812,
 "model": "claude-haiku-5-5", "cached": false, "error": null,
 "checks": [{"type": "line_count", "params": {"equals": 3}, "status": "not run"}]}
```

## Development

```powershell
pytest            # no network, no API key; every model call is mocked
```
