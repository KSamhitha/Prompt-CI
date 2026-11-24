# prompt-ci

Unit tests for LLM prompts and LLM-powered functions.

You write a suite in YAML: a **target** (a prompt template sent to Claude, or a Python function from your own project) and a list of **tests** (inputs and variables). `prompt-ci run` then:

- runs the tests concurrently, with a timeout on every call;
- caches every successful answer, so re-runs are free;
- stops calling the model once the run reaches a spending limit;
- logs tokens, cost and latency for every test;
- runs **checks** (assertions) on every output, cached or not, and says pass or fail.

## 30-second quickstart (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

prompt-ci run examples/python_target/suite.yaml       # no API key needed; all checks pass
prompt-ci run examples/failing/suite.yaml; $LASTEXITCODE   # one check fails on purpose: exit code 1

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

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Every check passed, and no test errored or was skipped. |
| `1` | A check failed, or a test errored or was skipped (its checks are `not run`). |
| `2` | Invalid suite or arguments (including an unknown check type or bad check params). |

In PowerShell, read the code with `$LASTEXITCODE` right after the command.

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
  checks:                # run on every test, before the test's own checks
    - type: line_count
      equals: 3
tests:
  - id: autumn           # required, unique
    description: A seasonal topic
    input: some text     # or input_file: path/to/input.txt (not both); optional
    vars: { topic: autumn leaves }   # merged over defaults.vars
    checks:              # added after defaults.checks
      - type: contains
        value: leaves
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

## Checks

A check is an assertion on a test's output. Checks run after every test, **including cached ones**,
and are **not part of the cache key**: adding or editing a check never costs a model call. A test
passes when its call succeeded and all of its checks passed. If the call errored or was skipped, its
checks are marked `not run` and the test fails.

Each test runs `defaults.checks` first, then its own `checks`. An unknown check type or a bad
parameter is a suite error at load time (exit code 2), for example:

```
tests[1] (id='compiler').checks[0] (line_cnt): unknown check type 'line_cnt'; known types: contains, equals, ...
defaults.checks[0] (max_words).n: is required
```

### `field`: check one value of a structured output

Every check accepts an optional `field`, a dot path into a dict output. List items are numbers:
`roast`, `score`, `issues.0.source`. If the output is a JSON string, it is parsed first. A missing
field, or output that isn't JSON, fails the check with a clear detail.

```yaml
- type: number_range
  field: score
  min: 1
  max: 10
```

### Built-in checks

Text checks (`contains`, `regex_*`, word and line counts) look at the selected value as text. A
non-string value is checked as its JSON text.

| Type | Params | Passes when |
|---|---|---|
| `json_valid` | | the output parses as JSON (with `field`, the field exists) |
| `json_schema` | `schema` | the value matches a JSON Schema file (path relative to the suite) |
| `contains` | `value`, `case_sensitive` (default `false`) | the text contains `value` |
| `not_contains` | `value`, `case_sensitive` (default `false`) | the text doesn't contain `value` |
| `regex_match` | `pattern` | Python `re.search` finds the pattern |
| `regex_absent` | `pattern` | Python `re.search` doesn't find it |
| `max_words` / `min_words` | `n` | word count (split on whitespace) is `<= n` / `>= n` |
| `line_count` | `equals`, or `min` and/or `max` | the number of non-blank lines fits |
| `equals` | `value` (any JSON type) | the value is exactly equal: `"7"` is not `7`, and `true` is not `1` |
| `number_range` | `min` and/or `max` (inclusive) | the value is a number (or a string holding one, like `"7"`) in range |

One example of each:

```yaml
checks:
  - type: json_valid
  - type: json_schema
    schema: schemas/roast.schema.json
  - type: contains
    value: semicolon
  - type: not_contains
    value: As an AI
    case_sensitive: true
  - type: regex_match
    pattern: '\d+/10'
  - type: regex_absent
    pattern: '(?i)todo|fixme'
  - type: max_words
    n: 25
  - type: min_words
    n: 3
  - type: line_count
    equals: 3          # or: min: 2, max: 5
  - type: equals
    field: verdict
    value: approve
  - type: number_range
    field: score
    min: 1
    max: 10
```

Regex flags go inside the pattern, for example `(?i)` to ignore case and `(?m)` to make `^`/`$` match at each line.

### Custom checks: `type: python`

```yaml
- type: python
  function: "checks:ends_with_suffix"   # imported from the suite's folder (plus target.python_path)
```

The function is called as `fn(output, test, context)`. Here `output` is the selected value (the whole
output, or `field`), `test` is the test from the suite, and `context` is
`{"test_id", "input", "vars", "suite_dir"}`. So a project can compare the output against the
evidence in its test, such as linter findings passed in through `vars`. It may return:

```python
return True                                          # or False
return False, "score 11 is out of range"            # (passed, detail)
return {"passed": True, "detail": "cites ruff E501"}
```

Any other return value, an exception, or an `async` function fails the check, with the problem as
the detail. The module is imported the first time the check runs, so `--dry-run` never imports
project code. See [examples/python_target/checks.py](examples/python_target/checks.py).

## Cache

The cache key is the sha256 of:

- the target type;
- the rendered prompt (prompt targets) or the function path (python targets);
- the test's input and vars;
- the model, `max_tokens`, `thinking` and `effort`;
- the contents of every `cache_files` entry.

Entries are stored in `.prompt-ci-cache/`, which is gitignored. A cache hit costs $0 and is marked `cached: true`.
Checks are not in the key: they run again on every result, cached or not.

For prompt targets, editing the template changes the rendered prompt, so it causes a cache miss. For python targets, list your prompt and code files in `cache_files` so that editing them causes a miss too.

## Results

The terminal shows one row per test and check (PASS in green, FAIL in red, NOT RUN in yellow).
Then it shows the pass rate by check type, the overall pass rate (checks passed / checks run),
the total cost and the wall time.

Each line in `results/latest.jsonl` (and `results/<run_id>.jsonl`) looks like this:

```json
{"run_id": "20261123T220121569996Z", "suite": "haiku", "test_id": "autumn", "status": "ok",
 "output": "...", "input_tokens": 31, "output_tokens": 22, "cost_usd": 0.0000141, "latency_ms": 812,
 "model": "claude-haiku-5-5", "cached": false, "error": null,
 "checks": [{"type": "line_count", "params": {"equals": 3}, "status": "pass", "passed": true,
             "detail": "3 lines (expected 3)"}]}
```

`status` is `pass`, `fail` or `not run`. `passed` is `true`, `false` or `null` (not run).

### `results/summary.json`

Each run also overwrites `results/summary.json` with numbers that CI can compare between runs:

```json
{
  "run_id": "20261124T012023227472Z",
  "suite": "failing",
  "passed": false,
  "pass_rate": 0.8,
  "checks": {"run": 5, "passed": 4, "failed": 1, "not_run": 0},
  "by_check_type": {
    "max_words": {"run": 1, "passed": 0, "failed": 1, "not_run": 0, "pass_rate": 0.0}
  },
  "tests": {
    "too-long": {"passed": false, "status": "ok", "cached": false, "checks_passed": 1,
                 "checks_failed": 1, "checks_not_run": 0, "error": null}
  },
  "tests_passed": 1,
  "tests_failed": 1,
  "cost_usd": 0.0,
  "wall_time_s": 0.02,
  "stopped_by_cost": false
}
```

`pass_rate` is `null` when no check ran. `passed` matches exit code 0.

## Examples

| Suite | Shows |
|---|---|
| [examples/haiku](examples/haiku/suite.yaml) | A prompt target with `line_count` and `max_words` checks. Needs an API key the first time, then runs from the cache at $0. |
| [examples/python_target](examples/python_target/suite.yaml) | A python target with `equals`, `contains`, `regex_absent` and a custom check ([checks.py](examples/python_target/checks.py)). No key needed. |
| [examples/failing](examples/failing/suite.yaml) | `field` paths into a dict output, and one check that **fails on purpose**, to show a red FAIL and exit code 1. No key needed. |

## Development

```powershell
pytest            # no network, no API key; every model call is mocked
```
