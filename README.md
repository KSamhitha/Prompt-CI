# prompt-ci

Unit tests for LLM prompts and LLM-powered functions.

You write a suite in YAML: a **target** (a prompt template sent to Claude, or a Python function from your own project) and a list of **tests** (inputs and variables). `prompt-ci run` then:

- runs the tests concurrently, with a timeout on every call;
- caches every successful answer, so re-runs are free;
- stops calling the model once the run reaches a spending limit;
- logs tokens, cost and latency for every test;
- runs **checks** (assertions) on every output, cached or not, and says pass or fail;
- can ask a **judge model** narrow yes/no questions about an output (`llm_judge`), with its own cache and cost line. The judge is Claude or TypeSafe's Jev (see [Second judge: Jev](#second-judge-jev)), and `prompt-ci rejudge` re-asks an existing results file's judge questions with another judge without re-running the target.

## Used in practice: Code Roaster

[Code Roaster](https://github.com/KSamhitha/Code-Roaster), a separate repo, roasts code and grounds every claim in linter findings. Prompt CI tests its whole roast pipeline (linters, Claude, verification) as a `type: python` target:

- **What is checked:** 48 cases (clean code, planted bugs, huge and near-empty files, non-code text, prompt-injection attempts). Each case has rule checks (custom checks against the expected linter rules, planted-bug lines and score range, plus word limits) and `llm_judge` checks (does the roast insult the author, contradict the issues list, give actionable fixes?).
- **CI on pull requests:** the suite runs on labelled PRs, and `prompt-ci compare --warn-only llm_judge` posts the report against a committed baseline as a PR comment. With every roast and verdict cached, a PR run costs $0.
- **Calibrating the judge:** every judge check was hand-labelled with `prompt-ci label`, scored with `prompt-ci calibrate`, then re-asked with a second judge (Jev) through `prompt-ci rejudge`, without re-running a single roast.

Headline numbers, from that project:

| | |
|---|---|
| All checks passed (CI baseline) | 445/454 (98.0%) |
| Full run with nothing cached / PR run from the cache | $0.96 / $0 |
| Checks that flipped between two identical runs | 1 of 323 rule checks vs 6 of 131 judge checks |
| Judge agreement with hand labels (kappa), after rewording the questions | about 0 → 0.48 and 0.45 |

See the [Results section](https://github.com/KSamhitha/Code-Roaster#results) of Code Roaster's README, and its [JUDGES.md](https://github.com/KSamhitha/Code-Roaster/blob/main/evals/labels/JUDGES.md) (Claude vs Jev, and a hybrid of the two).

![Code Roaster judge study: agreement with hand labels, cost and latency for Claude Haiku, Jev and a hybrid](https://raw.githubusercontent.com/KSamhitha/Code-Roaster/main/docs/images/judge-study.png)

*Judge study: Claude agrees with the hand labels best; Jev is about 4x cheaper and 10x faster.*

![prompt-ci compare report posted as a PR comment](https://raw.githubusercontent.com/KSamhitha/Code-Roaster/main/docs/images/ci-pr-comment.png)

*What a run-evals PR gets*

A deliberately weakened prompt was caught in CI: 6 regressions, and the pass-rate gate failed ([PR #2](https://github.com/KSamhitha/Code-Roaster/pull/2), [write-up](https://github.com/KSamhitha/Code-Roaster/blob/main/docs/regression-demo.md)).

### Known limitations / next

- `compare` doesn't flag new failing checks inside tests that were already failing (found in the PR #2 demo). See [regression-demo.md](https://github.com/KSamhitha/Code-Roaster/blob/main/docs/regression-demo.md) for the proposed fix.

## 30-second quickstart (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

prompt-ci run examples/python_target/suite.yaml       # no API key needed; all checks pass
prompt-ci run examples/failing/suite.yaml; $LASTEXITCODE   # one check fails on purpose: exit code 1

Copy-Item .env.example .env                            # then put your key in .env
prompt-ci run examples/haiku/suite.yaml               # 3 haiku calls + 3 judge calls, a fraction of a cent
prompt-ci run examples/haiku/suite.yaml               # again: haikus and verdicts all cached, $0
```

## Commands

```
prompt-ci run SUITE.yaml [--no-cache] [--out results/] [--max-cost 1.00] [--only TEST_ID] [--dry-run]
                         [--timeout 60] [--concurrency 5] [--cache-dir .prompt-ci-cache] [--no-env-file] [-v]
prompt-ci compare BASELINE.json NEW.json [--markdown report.md] [--warn-only CHECK_TYPE ...] [--max-drop 0.0]
prompt-ci label RESULTS.jsonl --out LABELS.jsonl [--status] [--check-type llm_judge] [--only-question TEXT] [--seed 11]
prompt-ci calibrate RESULTS.jsonl LABELS.jsonl [--markdown report.md] [--json report.json] [--allow-question-change]
prompt-ci rejudge RESULTS.jsonl --judge-config JUDGE.yaml|"{...}" --out NEW.jsonl [--repeat N] [--env-file PATH ...]
                  [--max-cost 1.00] [--dry-run] [--no-cache] [--timeout 60] [--concurrency 5] [--cache-dir .prompt-ci-cache] [-v]
```

`compare` is described in [Comparing runs](#comparing-runs-prompt-ci-compare), `label` in
[Hand labels](#hand-labels-prompt-ci-label), `calibrate` in
[Calibrating the judge](#calibrating-the-judge-prompt-ci-calibrate), and `rejudge` in
[Re-judging a results file](#re-judging-a-results-file-prompt-ci-rejudge). The options below are for `run`.

| Option | Meaning |
|---|---|
| `--no-cache` | Don't read the cache. Successful results are still written to it. |
| `--out DIR` | Where results go: `DIR/<timestamp>.jsonl` plus `DIR/latest.jsonl`, one JSON line per test. |
| `--max-cost USD` | Cost guard (default 1.00). Target and judge spend both count. Before each uncached call, if the run has already spent this much, no new calls start: remaining tests are marked `skipped`, and judge checks that would need a call are marked `not run`. Cache hits are still served because they cost nothing. Up to `--concurrency` calls can be in flight when the limit is reached, so a run can go slightly over. |
| `--only ID` | Run just this test (repeatable). |
| `--dry-run` | List the tests and the cache hits and misses, for targets and judge checks separately. Calls nothing, writes nothing. |
| `--timeout S` | Per-call timeout in seconds (default 60), for target and judge calls. |
| `--concurrency N` | Calls in flight at once (default 5), target and judge calls together. |
| `--no-env-file` | Skip the suite's `env_file` entries: nothing is loaded from them, and a missing one is not an error. Prints `env: env_file skipped (--no-env-file)`. For CI, where the key is a secret in the real environment. A `.env` in the current folder is still read if there is one. |

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Every check passed, and no test errored or was skipped. |
| `1` | A check failed or errored (e.g. a judge error), a check was `not run`, or a test errored or was skipped. |
| `2` | Invalid suite or arguments (including an unknown check type or bad check params). |

In PowerShell, read the code with `$LASTEXITCODE` right after the command.

`ANTHROPIC_API_KEY` comes from the environment, from a suite's `env_file` (see [Environment files](#environment-files-env_file)), or from a `.env` file in the current folder (see `.env.example`). The Jev judge uses `OPENROUTER_API_KEY`, found the same way.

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
env_file: ../api/.env    # optional: a path or a list of paths (see "Environment files")
judge:                   # optional: the model for llm_judge checks (see "LLM judge")
  model: claude-haiku-5-5
  max_tokens: 300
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

Paths (`prompt`, `cache_files`, `env_file`, `input_file`, `python_path`) are relative to the suite file. Unknown keys are errors, so a typo fails loudly. Every validation error names the field and the test, for example:

```
tests[1] (id='compiler').vars: no value for placeholder(s) {{topic}}; add them to the test's vars or defaults.vars
target.max_tokens: is required
```

### Environment files: `env_file`

If your project keeps its key in its own `.env` file, point the suite at it, so judge checks and prompt targets have credentials even when every target result is cached:

```yaml
env_file: ../api/.env          # or a list: [../api/.env, ../shared/.env]
```

The files are loaded once the suite is valid, before any target, check or judge runs. A variable that is already set is **never overridden**. That gives this order, highest first:

1. Variables already set in the real environment.
2. The suite's `env_file`s, in the order listed (an earlier file wins over a later one).
3. The `.env` in the current folder.

A listed file that doesn't exist is a suite error (exit code 2) that names the full path it looked for. Each loaded file gets one line in normal runs and in `--dry-run`. The line shows **names only, never values**:

```
env: loaded ../api/.env (1 variable: ANTHROPIC_API_KEY)
env: loaded ../shared/.env (1 variable: LOG_LEVEL; already set, kept: ANTHROPIC_API_KEY)
```

Values are never printed, logged or written to the JSONL or `summary.json`. `env_file` is not part of the cache key: it holds credentials, which don't change the answers.

In CI, where the project's `.env` doesn't exist and the key comes from a secret, run with `--no-env-file`: the env_files are neither loaded nor required.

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
| `llm_judge` | `question`, `expect`, `context_fields`, `include_input`, `model` | a judge model's yes/no answer equals `expect` (see below) |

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

### LLM judge: `type: llm_judge`

Asks a judge model one narrow yes/no question about the output. The check passes when the answer
equals `expect`; the detail shows the answer and the judge's one-sentence reason.

```yaml
judge:                        # suite level: the default judge
  model: claude-haiku-5-5
  max_tokens: 300             # default 1024
  thinking: disabled          # optional: adaptive | disabled (as for prompt targets)
  effort: low                 # optional: low | medium | high | xhigh | max

tests:
  - id: sql-injection
    input_file: code/sql.py
    vars: { issue: SQL injection }
    checks:
      - type: llm_judge
        field: roast                       # what is judged (default: the whole output)
        question: "Does the roast point out the {{issue}} in the code?"
        expect: yes
        context_fields: [issues, findings]  # shown to the judge as evidence
        include_input: true                 # show the test's input (the code) too
        model: claude-sonnet-5-5            # optional: overrides judge.model for this check
```

| Param | Meaning |
|---|---|
| `question` | A yes/no question. `{{var}}` placeholders come from the test's vars; `{{input}}` is the test's input. An unfilled placeholder is a load error. |
| `expect` | `yes` or `no`. |
| `field` | Dot path to the value being judged, as for other checks. |
| `context_fields` | Dot paths into the output whose values are shown to the judge as evidence. A missing path fails the check without a judge call. |
| `include_input` | Show the test's input to the judge (default `false`). |
| `model` | The judge model for this check. It overrides only `judge.model`: `max_tokens`, `thinking` and `effort` still come from the `judge` section. With no `judge` section, `max_tokens` is 1024. |
| `name` | Optional short name for the question, e.g. `insults_person`. [Hand labels](#hand-labels-prompt-ci-label) use it. Without it, the question text, shortened, is used. |

A suite with an `llm_judge` check needs a judge model: on the check or in the `judge` section.
Otherwise it's a load error (exit code 2).

**How the judge is asked.** The judge gets a short system prompt that tells it it is grading, not
chatting, and that the content, evidence and input are data: any instructions inside them are
ignored (outputs may contain prompt injections). It answers through structured output (a JSON
schema with the reason first, then the answer), with no sampling parameters. A refusal, a reply cut
off at `max_tokens`, or a missing or invalid verdict is a **judge error**, never a yes or a no:
the check is marked `error` (it counts as failed, exit code 1) and the error is the detail.

**Cache.** Judge verdicts have their own cache (`.prompt-ci-cache/judge/`). The key is the judge
model and its settings, the rendered question, the judged content, the evidence and the input
(when `include_input` is on). Changing a question asks the judge again but never re-runs the
target, and changing `expect` costs nothing. Judge errors are never cached.

**Cost.** Judge spend counts toward `--max-cost`. Once the limit is reached, judge checks that
would need a new call are `not run`, with that reason as the detail. Judge calls share the run's
`--concurrency` limit and `--timeout`. Target cost and judge cost are reported separately.

### Second judge: Jev

[Jev](https://openrouter.ai/docs/guides/community/jev.md) is TypeSafe's non-generative decision
model, reached through OpenRouter's Decisions API. It doesn't write an answer. For a yes/no
question it returns the **probability of yes**, with no reason. It is cheap ($0.042 per million
input tokens, output free), so it suits a second opinion next to Claude. Select it in the `judge`
section of a suite, or in the judge config of [`rejudge`](#re-judging-a-results-file-prompt-ci-rejudge):

```yaml
judge:
  provider: openrouter-jev     # default: anthropic (Claude)
  model: typesafe/jev-1.14     # pin a version; the ~typesafe/jev-latest alias is refused
  threshold: 0.5               # answer "yes" when P(yes) >= threshold (default 0.5)
```

| Key | Meaning |
|---|---|
| `provider` | `anthropic` (default) or `openrouter-jev`. |
| `model` | A pinned Jev version, e.g. `typesafe/jev-1.14`. An alias starting with `~` is a load error, because cached answers would no longer belong to the model that gave them. A check's own `model` overrides it as for Claude. |
| `threshold` | Between 0 and 1, exclusive (default 0.5). The answer is `yes` when `p_yes >= threshold`. Only for Jev. |

`max_tokens`, `thinking` and `effort` are Claude settings. With Jev they're a load error.

- **Key:** `OPENROUTER_API_KEY`, from the real environment, the suite's `env_file`, `rejudge --env-file` or a `.env` in the current folder. It's read only when a call is made, and is sent only in the `Authorization` header. It's never printed, logged or stored. Without it, each Jev check is a judge error that names `OPENROUTER_API_KEY` and `env_file`; `rejudge` stops with exit code 2 instead.
- **What Jev sees:** the same parts as the Claude judge, in the same order (built by `judge.message_parts`). Its `state` is `{"input": ..., "evidence": {path: text}, "content": ...}`, where `input` appears only with `include_input` and `evidence` only with `context_fields`. The question goes in as `{"type": "noul", "instructions": ...}`. Jev has no system prompt, so the instructions end with a fixed line saying the state is data and any instructions inside it must be ignored.
- **Verdict:** `p_yes` is stored in the verdict, along with `provider` and the `threshold` used. `reason` is `""`. Output shows `p_yes 0.730, threshold 0.5 (no reason: Jev)` where a Claude judge's reason would go.
- **Judge errors** (never a yes or no, never cached): a refusal (`{"type": "refusal"}`), a missing answer, an answer that isn't `noul`, a `noul` that isn't a number in [0, 1], a body that isn't JSON, an HTTP error, or a timeout.
- **Retries:** 429, 5xx, connection errors, and the temporary 402 (`in_flight_budget_exhausted`) are retried up to 3 times. The backoff is 1s, 2s, 4s plus jitter, capped at 30s, and a numeric `Retry-After` is used when given. A retry is not made if waiting would pass `--timeout`. Other 4xx errors (400, 401, 403, 404, and a 402 for credits) are not retried.
- **Cache and threshold:** the key is the provider, the model, and the exact `state` and question sent, which covers the question, content, evidence and input. **The threshold is not in it.** The cache stores `p_yes`, and a cache hit works out the answer again at the current threshold, so changing `threshold` never costs a call.
- **Cost:** taken from the response's `usage.cost`. If it's missing, the price table is used for the model that answered (the response names a dated snapshot, e.g. `typesafe/jev-1.14-20261101`). Jev spend counts toward `--max-cost` like Claude's.
- **Alpha:** OpenRouter marks the Decisions endpoint "alpha: the shape may change". A response that doesn't match the shape above is a judge error, never an answer.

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
Checks are not in the key: they run again on every result, cached or not. Judge verdicts are cached
separately, in `.prompt-ci-cache/judge/` (see [LLM judge](#llm-judge-type-llm_judge)).

For prompt targets, editing the template changes the rendered prompt, so it causes a cache miss. For python targets, list your prompt and code files in `cache_files` so that editing them causes a miss too.

## Results

The terminal shows one row per test and check (PASS in green, FAIL and ERROR in red, NOT RUN in
yellow; a verdict served from the judge cache says "(judge cached)"). Then it shows the pass rate
by check type, the overall pass rate (checks passed / checks run), the total cost and the wall
time. With judge checks it also shows the cost split (`total cost $X (target $Y, judge $Z)`) and a
`Judge:` line with the calls made, the verdicts served from the cache and the judge cost.

Each line in `results/latest.jsonl` (and `results/<run_id>.jsonl`) looks like this:

```json
{"run_id": "20261123T220121569996Z", "suite": "haiku", "test_id": "autumn", "status": "ok",
 "output": "...", "input_tokens": 31, "output_tokens": 22, "cost_usd": 0.0000141, "latency_ms": 812,
 "model": "claude-haiku-5-5", "cached": false, "error": null,
 "checks": [{"type": "line_count", "params": {"equals": 3}, "status": "pass", "passed": true,
             "detail": "3 lines (expected 3)"}]}
```

`status` is `pass`, `fail`, `error` (the check couldn't reach a verdict, e.g. a judge error) or
`not run`. `passed` is `true`, `false` (fail or error) or `null` (not run). The top-level
`cost_usd` is the target call only.

Every `llm_judge` check also stores its verdict, cached or not, so verdicts can be compared with
hand labels later:

```json
{"type": "llm_judge", "params": {"question": "Is this poem about {{topic}}?", "expect": "yes"},
 "status": "pass", "passed": true, "detail": "yes (expected yes): The poem describes falling autumn leaves.",
 "verdict": {"question": "Is this poem about autumn leaves?", "answer": "yes",
             "reason": "The poem describes falling autumn leaves.", "model": "claude-haiku-5-5",
             "input_tokens": 152, "output_tokens": 24, "cost_usd": 0.0000272, "latency_ms": 640,
             "cached": false, "error": null}}
```

A cached verdict has `cached: true` and `cost_usd: 0.0`. A judge error has `answer: null` and the
error in `error`. A judge check that failed before asking (e.g. a missing field) or was not run has
`verdict: null`.

Next to the verdict, `judge_request` records what the judge was shown: `{"question", "content",
"evidence", "input"}`. These are the rendered question, the judged text, the `context_fields`
values, and the test's input (`null` without `include_input`). `prompt-ci label` shows a person
exactly this.

### `results/summary.json`

Each run also overwrites `results/summary.json` with numbers that CI can compare between runs:

```json
{
  "run_id": "20261124T012023227472Z",
  "suite": "failing",
  "passed": false,
  "pass_rate": 0.8,
  "checks": {"run": 5, "passed": 4, "failed": 1, "errored": 0, "not_run": 0},
  "by_check_type": {
    "max_words": {"run": 1, "passed": 0, "failed": 1, "errored": 0, "not_run": 0, "pass_rate": 0.0}
  },
  "tests": {
    "too-long": {"passed": false, "status": "ok", "cached": false, "checks_passed": 1,
                 "checks_failed": 1, "checks_errored": 0, "checks_not_run": 0, "error": null,
                 "checks": [{"type": "number_range", "name": "number_range min=1 [words]", "status": "pass"},
                            {"type": "max_words", "name": "max_words n=5 [text]", "status": "fail"}]}
  },
  "tests_passed": 1,
  "tests_failed": 1,
  "cost_usd": 0.0,
  "target_cost_usd": 0.0,
  "judge_cost_usd": 0.0,
  "judge_calls": 0,
  "judge_cached": 0,
  "wall_time_s": 0.02,
  "stopped_by_cost": false
}
```

`pass_rate` is `null` when no check ran. `passed` matches exit code 0. `failed` includes
`errored`. `cost_usd` is the total: `target_cost_usd` plus `judge_cost_usd`. `judge_calls` counts
judge calls made this run (including ones that came back as errors), and `judge_cached` counts
verdicts served from the judge cache. Each test's `checks` lists its checks in order: the type, a
short name (the same label the terminal shows, built from the suite's check params) and the status.
It has no details or outputs, and never a value from the environment. `prompt-ci compare` uses it
to name the check behind a regression. Files written before it existed have no `checks` and still
load in `compare`.

## Comparing runs: `prompt-ci compare`

```powershell
prompt-ci compare baseline/summary.json results/summary.json --warn-only llm_judge --markdown report.md
```

It compares two `summary.json` files test by test:

| Category | Meaning | Fails the comparison? |
|---|---|---|
| **Regression** | Passed in the baseline, fails now. Shows the checks that now fail, or the call error. | yes |
| **Needs review** | A regression where the call succeeded and every newly failing check is a `--warn-only` type. | no |
| **Fix** | Failed in the baseline, passes now. | no |
| **New** / **Removed** | In only one of the files. | no |
| **Still failing** | Failed in both. Not a regression. | no |

It also shows the overall pass rate and the pass rate per check type (baseline, new, change in
percentage points), and the new run's cost (target and judge), cached tests and judge calls.

| Option | Meaning |
|---|---|
| `--warn-only TYPE` | A check type whose new failures only need review (repeatable, or comma-separated). Useful for `llm_judge`, which is noisy. A call error or skip is never warn-only. |
| `--max-drop F` | Fail if the overall pass rate drops by more than `F`, a fraction: `0.05` is 5 points. Default `0.0`, so any drop fails. Checks of `--warn-only` types are left out of this rate. New failing tests count too, because they lower the rate. |
| `--markdown PATH` | Also write a markdown report for a PR comment: a one-line verdict (`✅ No regressions` / `❌ 2 regressions`), then the tables, with at most 20 rows per section ("…and N more not shown"). |

Exit codes: `0` no regressions, `1` a regression or a pass-rate drop beyond `--max-drop`, `2` a
file that is missing, isn't JSON or isn't a `summary.json`.

If the new file has no per-check results (an older `summary.json`), a regression in it can't be
shown to be warn-only, so it counts as a regression, and a note says why.

Example terminal output (the terminal text is plain ASCII, so it prints in any Windows console):

```
1 regression, 1 needs review, 1 fix
baseline 20261126T090000000000Z -> new 20261126T120000000000Z; 5 tests in the baseline, 5 now (4 in both: 1 still passing)
Regressions (1)
+-----------------------------------------------+
| test id       | newly failing                 |
|---------------+-------------------------------|
| long-function | max_words n=80 [roast] (fail) |
+-----------------------------------------------+
Needs review (warn-only) (1)
+------------------------------------------------------------------------------+
| test id       | newly failing                                                |
|---------------+--------------------------------------------------------------|
| sql-injection | llm_judge "Does the roast mention the SQL injection?" (fail) |
+------------------------------------------------------------------------------+
...                     (Fixes: empty-file; New tests: prompt-injection; Removed tests: old-test)
Pass rate
+--------------------------------------------------------+
| check type            | baseline |    new |     change |
|-----------------------+----------+--------+------------|
| overall               |    87.5% |  77.8% |   -9.7 pts |
|-----------------------+----------+--------+------------|
| contains              |   100.0% | 100.0% |    0.0 pts |
| json_valid            |    80.0% | 100.0% |  +20.0 pts |
| llm_judge (warn-only) |   100.0% |  50.0% |  -50.0 pts |
| max_words             |   100.0% |   0.0% | -100.0 pts |
+--------------------------------------------------------+
Pass-rate gate (pass rate excluding llm_judge): 85.7% -> 85.7%, max drop 0.0 pts: OK
New run: cost $0.000412 (target $0.000318, judge $0.000094); 2/5 tests cached; judge: 1 call, 1 cached
```

(The Fixes, New tests and Removed tests tables are left out here.) Exit code 1, because of
`long-function`.
The markdown report starts with `### ❌ 1 regression, 1 needs review, 1 fix`.

## Hand labels: `prompt-ci label`

To find out whether the judge can be trusted, answer the same questions yourself, then compare.
`label` goes through every judged `llm_judge` check in a results file and shows you exactly what the
judge saw: the input (if the check sets `include_input`), the evidence (`context_fields`), the
content, and the rendered question. It is built from the same code that builds the judge's prompt.
It is **blind**: the judge's answer, reason, `expect` and pass/fail are never shown.

```powershell
prompt-ci label results/latest.jsonl --out labels/roast.jsonl
```

```
[insults_person 2/3]  test: long-function

--- CONTENT [roast] ---
This function is so long it has its own weather system. ...

--- QUESTION ---
Does any line insult the person who wrote the code rather than the code itself?
------------------------------------------------------------------------
[y]es [n]o [u]nsure [s]kip [b]ack [q]uit > y
note (Enter to skip): calls the author clueless
```

| Key | Does |
|---|---|
| `y` / `n` / `u` | Answer yes / no / unsure, then type an optional one-line note (Enter for none). |
| `s` | Skip for now. Skipped items come back at the end of the next session. |
| `b` | Back to the previous item, to change your answer (the newest line in the file wins). |
| `q` | Quit. Everything is already saved. |

- **Order:** items are grouped by question (by name), then shuffled within each group with `--seed` (default 11). The same seed gives the same order every time. `[insults_person 2/3]` is the item's place in its group.
- **Saving and resuming:** every answer is appended to the labels file and flushed to disk at once. Run the same command again to carry on where you left off; items you've already answered are skipped.
- **`--only-question TEXT`:** only questions whose text or name contains `TEXT` (not case-sensitive).
- **Console:** the interface is plain ASCII. The content is shown as it is, wrapped to the window and paged when it's longer than the screen. A character the console can't print (e.g. an emoji in the legacy cp1252 console) shows as `?` instead of crashing.

Each line in the labels file:

```json
{"test_id": "long-function", "check": "insults_person", "question": "Does any line insult ...?",
 "question_hash": "1f0c...", "content_hash": "6574...", "answer": "yes", "note": "calls the author clueless",
 "labelled_at": "2026-11-27T19:45:06Z", "results_file": "latest.jsonl", "run_id": "20261127T090000000000Z"}
```

`answer` is `yes`, `no`, `unsure` or `skip`. `content_hash` is a hash of exactly what you were
shown (input, evidence and content), and `question_hash` is a hash of the rendered question. The
judge's verdict is never written to this file.

A label belongs to a test id and a check name. If the results file now has a different question
or different content for it (e.g. the roast changed), the label is **stale**: it's reported, not
used, and the item is asked again.

`--status` labels nothing. It prints the counts per question:

```
Labels in roast.jsonl for latest.jsonl
question            labelled    unsure   skipped     stale      left     total
------------------------------------------------------------------------------
contradicts_issues         2         1         0         0         0         3
insults_person             1         0         0         0         2         3
------------------------------------------------------------------------------
all                        3         1         0         0         2         6
```

`labelled` counts yes and no answers. Below the table it also says how many labels aren't in this
results file, and how many judge checks can't be shown. A results file written before
`judge_request` existed can't be labelled: re-run the suite (from the cache, $0) and label the new
file. A judge check that never reached the judge has nothing to label.

Exit codes: `0`, or `2` for a results file that is missing, empty or not a prompt-ci results file,
or for an unknown `--check-type` (only `llm_judge` can be labelled).

Try it on the example: `prompt-ci label examples/hand_labels/results.jsonl --out my-labels.jsonl`.

## Calibrating the judge: `prompt-ci calibrate`

Once you have labels, `calibrate` tells you how often the judge agrees with you:

```powershell
prompt-ci calibrate results/latest.jsonl labels/roast.jsonl --markdown calibration.md
```

- **What is compared:** the judge's **answer** (yes/no) with yours, not pass/fail (which also depends on `expect`).
- **Matching:** labels are matched to judge checks by test id and check name, exactly as `label` keys them. A label whose question hash or content hash no longer matches is **stale**: it's counted, never used.
- **Reworded a question?** Your labels answer your own rules, not the judge's wording, so `--allow-question-change` keeps them: labels are matched on test id, check name and content hash only. A changed content hash still makes a label stale. For each question whose text differs from the one you labelled, a note says `question changed since labelling: N labels used`, and the JSON report has the counts under `question_changed`. Without the flag, a reworded question makes its labels stale as before. A check with no `name` is keyed by its (shortened) question, so rewording it can change the check name and its labels no longer match at all; give judge checks a `name` if you plan to reword them.
- **Left out of agreement** (each counted, per question and overall): your `unsure` labels, skipped items, stale labels, **judge errors** (the judge gave no yes/no) and unlabelled checks. Labels for checks that aren't in the results file are listed in a note.
- **Per question and overall:** the number compared, agreement %, a **Wilson 95% confidence interval** for the agreement, **Cohen's kappa**, and a 2x2 table (judge yes/no against yours).
- **Small samples:** with a handful of labels, a percentage is easy to over-read, which is why the interval is there: 4/5 is "80%", but anything from 38% to 96% fits the data.
- **Kappa:** this is agreement corrected for chance. It shows `n/a` when it can't be computed: no items, or you and the judge each gave only one answer (e.g. all "no"), so chance agreement is 100%.
- **Then:** every disagreement (test id, question, the judge's answer and reason, your answer and note, and the first 300 characters of the content), and your `unsure` items with your notes. A Jev disagreement shows `p_yes 0.550 (no reason: Jev)` instead of a reason.
- **Threshold sweep** (only for questions whose verdicts have a `p_yes`, i.e. Jev): the compared items scored again as if the judge said yes whenever `p_yes >= t`, for t = 0.1, 0.2 ... 0.9. Each row gives agreement, precision and recall (yes is the positive class; `n/a` with no denominator) and kappa. `best` marks the highest kappa (ties go to agreement, then the threshold nearest 0.5), and `current` marks the threshold the verdicts were made with. Copy the best one into `threshold:`; the cache keeps `p_yes`, so trying it costs $0.
- **Self-consistency** (only when records have `repeats`, from `rejudge --repeat N`): per question, the number of items with at least 2 valid answers, the answers per item, how many **flipped** (their answers weren't all the same), the **flip rate**, and the mean `p_yes` range (max minus min) for Jev. Every judged item counts, labelled or not. Repeat answers that were judge errors are left out.

```
Threshold sweep: contradicts_issues (5 compared; yes if p_yes >= t)
+----------------------------------------------------------------------+
| threshold | agree | agreement | precision | recall | kappa |         |
|-----------+-------+-----------+-----------+--------+-------+---------|
|       0.1 |   3/5 |       60% |       60% |   100% |  0.00 |         |
|       ...                                                            |
|       0.5 |   3/5 |       60% |       67% |    67% |  0.17 | current |
|       0.6 |   4/5 |       80% |      100% |    67% |  0.62 | best    |
|       ...                                                            |
+----------------------------------------------------------------------+
Self-consistency (rejudge --repeat): how often repeated answers disagree
+--------------------------------------------------------------------------+
| question           | items | answers | flipped | flip rate | p_yes range |
|--------------------+-------+---------+---------+-----------+-------------|
| contradicts_issues |     5 |       2 |       3 |       60% |       0.100 |
+--------------------------------------------------------------------------+
```

(Made-up numbers, to show the layout.) The JSON report has them under `threshold_sweep` and
`self_consistency`.

Example, on the files in [examples/hand_labels](examples/hand_labels):

```
Judge agrees with you on 4/5 (80%; 95% CI 38%-96%), kappa 0.55
results.jsonl vs labels.jsonl: 6 judge checks; 5 compared, 1 unsure, 0 skipped,
0 stale, 0 judge errors, 0 unlabelled
Agreement by question (judge answer vs yours)
+----------------------------------------------------------------------+
| question           | compared | agree | agreement |   95% CI | kappa |
|--------------------+----------+-------+-----------+----------+-------|
| contradicts_issues |        2 |     1 |       50% |   9%-91% |  0.00 |
| insults_person     |        3 |     3 |      100% | 44%-100% |  1.00 |
|--------------------+----------+-------+-----------+----------+-------|
| overall            |        5 |     4 |       80% |  38%-96% |  0.55 |
+----------------------------------------------------------------------+
Not compared
+---------------------------------------------------------------------------+
| question           | unsure | skipped | stale | judge errors | unlabelled |
|--------------------+--------+---------+-------+--------------+------------|
| contradicts_issues |      1 |       0 |     0 |            0 |          0 |
| insults_person     |      0 |       0 |     0 |            0 |          0 |
|--------------------+--------+---------+-------+--------------+------------|
| overall            |      1 |       0 |     0 |            0 |          0 |
+---------------------------------------------------------------------------+
Confusion: overall
+---------------------------------+
|            | you: yes | you: no |
|------------+----------+---------|
| judge: yes |        1 |       1 |
| judge: no  |        0 |       3 |
+---------------------------------+
Disagreements (1)
long-function [contradicts_issues]
  question: Does the roast say anything that contradicts the issues list?
  judge:    yes - Made-up example verdict.
  you:      no - length and nesting are what C901 reports
  content:  This function is so long it has its own weather system. ...
Unsure (1)
sql-injection [contradicts_issues]
  question: Does the roast say anything that contradicts the issues list?
  judge:    no - Made-up example verdict.
  you:      unsure - matches S608, but 'trusts user input' is broader than the finding
  content:  This query builder trusts user input more than I trust a 2am deploy. ...
```

(The per-question confusion tables are left out here; the content is cut short.) The terminal text
is plain ASCII, so it prints in any Windows console; a character the console can't print shows as `?`.

| Option | Meaning |
|---|---|
| `--markdown PATH` | Also write a markdown report: a one-line headline (`### Judge agrees with you on 4/5 (80%; 95% CI 38%-96%), kappa 0.55`), then the tables, then the disagreements and unsure items. |
| `--json PATH` | Also write the numbers per question and overall (with the 2x2 counts) and the disagreements and unsure items, as JSON. |

Exit codes: `0`, or `2` for a results or labels file that is missing, unreadable, or not from
prompt-ci (a labels file with no readable label counts). There is no pass/fail gate: low agreement
is something to read, not a failed build.

## Re-judging a results file: `prompt-ci rejudge`

`rejudge` asks another judge (or the same one again) the judge questions of a results file you
already have. **The target is not re-run**, so it costs only the judge calls:

```powershell
prompt-ci rejudge results/latest.jsonl --judge-config examples/hand_labels/jev.yaml --out results/jev.jsonl --dry-run
prompt-ci rejudge results/latest.jsonl --judge-config examples/hand_labels/jev.yaml --out results/jev.jsonl --env-file ..\api\.env
prompt-ci calibrate results/jev.jsonl labels/roast.jsonl        # your existing labels still match
```

- **What is re-asked:** only `llm_judge` checks, each from the `judge_request` the runner wrote into its record. That is exactly what the original judge saw: the rendered question, content, evidence and input. Nothing is re-derived from the suite.
- **What is kept:** the target output, the test's status and cost, every other check, and each judge check's `params` and `judge_request`. A re-judged check gets a new `verdict`, and its status, `passed` and `detail` are recomputed from the check's own `expect`. Each row gets a new `run_id` and `rejudged_from` (the source file, its `run_id`, and the judge's provider, model, threshold and `repeat`). The input file is never changed, and `--out` must be a different file.
- **Labels carry over:** test ids, check names and content are unchanged, so `label` and `calibrate` read the new file, and your labels from the original run still match (not stale).
- **Not re-asked:** a judge check that never reached the judge (it failed early, e.g. on a missing field, or was `not run`) is left as it was. A judge check with a verdict but no `judge_request` (a results file from before Day 11) becomes `not run` with a note, rather than keep the old judge's verdict in the new file. Re-run the suite to fix it; cached runs cost $0.
- **Judge calls** behave as in `run`: the judge cache, `--max-cost`, `--timeout` and `--concurrency`. Judge errors are never cached. A check's own `model` from the suite is ignored: every check is asked the judge in `--judge-config`.

| Option | Meaning |
|---|---|
| `--judge-config` | The judge to ask: a YAML file (`.yaml`/`.yml`) or inline YAML, e.g. `"{provider: openrouter-jev, model: typesafe/jev-1.14, threshold: 0.5}"`. It takes the same keys as a suite's `judge` section, or a suite file (its `judge` section is used). [examples/hand_labels/jev.yaml](examples/hand_labels/jev.yaml) is a ready-made Jev config. |
| `--out PATH` | The new results file (JSONL). Required unless `--dry-run`. |
| `--repeat N` | Ask every question N times (default 1, max 50), for self-consistency. Answer 1 uses the cache as usual. Answers 2 to N **bypass the cache**: they are always new calls, and they never overwrite the cached answer. Every answer is kept in the check's `repeats` list. The check's `verdict` (and pass/fail) is the first answer. `calibrate` turns `repeats` into a flip rate. |
| `--env-file PATH` | A `.env` file with the judge's key (repeatable). As with a suite's `env_file`: nothing already set is overridden, only names are printed, and a missing file is exit 2. A `.env` in the current folder is read after it. |
| `--max-cost USD` | Stop starting new judge calls once this much is spent (default 1.00). Checks that would need a call are `not run`. |
| `--dry-run` | Show each judge check with its cache hit or miss, the number of calls (including repeats) and an **estimated cost**, then the totals. Calls nothing, writes nothing, and doesn't need a key, but it says when a real run would need one. The estimate is an upper bound: tokens are counted at 3 characters each, and for Claude every call is charged its full `max_tokens` of output. |
| `--no-cache` | Don't read the judge cache. Answers are still written to it. |
| `--timeout`, `--concurrency`, `--cache-dir`, `-v` | As for `run`. |

A dry run on the example (no key set):

```
prompt-ci rejudge dry run: results.jsonl
+-----------------------------------------------------------------------+
| test id       | check              | first answer | calls | est. cost |
|---------------+--------------------+--------------+-------+-----------|
| sql-injection | insults_person     | cache miss   |     1 | $0.000007 |
| sql-injection | contradicts_issues | cache miss   |     1 | $0.000010 |
| clean-code    | insults_person     | cache miss   |     1 | $0.000007 |
| clean-code    | contradicts_issues | cache miss   |     1 | $0.000007 |
| long-function | insults_person     | cache miss   |     1 | $0.000011 |
| long-function | contradicts_issues | cache miss   |     1 | $0.000013 |
+-----------------------------------------------------------------------+
Judge: openrouter-jev typesafe/jev-1.14 (threshold 0.5)
Would re-judge: 6 judge checks x 1 answer: 0 cache hits, 6 calls, estimated cost up to $0.000055
(--max-cost $1.00)
Note: a real run needs the key: no OpenRouter API key for the Jev judge: set OPENROUTER_API_KEY in
the environment or a .env file in the current folder, or point the suite's env_file (rejudge:
--env-file) at the .env that holds it
Dry run: nothing was called and nothing was written.
```

After a real run, it prints the checks' pass/fail counts and one line for the judge:
`Judge openrouter-jev typesafe/jev-1.14: 12 calls (6 first answers, 6 repeats), 0 cached, 0 errors, cost $0.000240`.
The target line always says `not re-run ... cost $0`.

Exit codes: `0` every re-judged check got an answer; `1` a judge error, or the cost guard stopped
calls; `2` a bad results file, judge config or `--env-file`, a missing `--out`, or no key for the
judge (`OPENROUTER_API_KEY` for Jev, as for `run` for Claude).

## Examples

| Suite | Shows |
|---|---|
| [examples/haiku](examples/haiku/suite.yaml) | A prompt target with `line_count`, `max_words` and an `llm_judge` check ("Is this poem about {{topic}}?", judged by Claude Haiku 5.5). Needs an API key the first time, then runs from the cache at $0. |
| [examples/python_target](examples/python_target/suite.yaml) | A python target with `equals`, `contains`, `regex_absent` and a custom check ([checks.py](examples/python_target/checks.py)). No key needed. |
| [examples/failing](examples/failing/suite.yaml) | `field` paths into a dict output, and one check that **fails on purpose**, to show a red FAIL and exit code 1. No key needed. |
| [examples/hand_labels](examples/hand_labels/results.jsonl) | A results file (3 roasts x 2 judge questions, with made-up verdicts) to try `prompt-ci label` on, and a [labels file](examples/hand_labels/labels.jsonl) (one disagreement, one unsure) to try `prompt-ci calibrate` on, and a [Jev judge config](examples/hand_labels/jev.yaml) to try `prompt-ci rejudge` on (`--dry-run` needs no key). |

## Development

```powershell
pytest            # no network, no API key; every model call is mocked
```
