# prompt-ci: project context

## What this is
prompt-ci is a small, reusable Python 3.14 package and CLI that runs test suites against LLM prompts and LLM-powered functions, like unit tests for prompts. Its first real user is the Code Roaster project (sibling folder `../code-roaster`), but it must work for any project: nothing Code Roaster specific belongs in this package.

## Stack
- Typer (CLI), Pydantic v2 (suite format), PyYAML, the official Anthropic Python SDK, Rich (terminal output), jsonschema (the `json_schema` check), pytest.
- Developed on Windows with PowerShell; Python 3.14.

## Rules
- No secrets in code. `ANTHROPIC_API_KEY` comes from the environment or a `.env` file. Keep `.env.example` up to date; `.env` stays in `.gitignore`.
- Suite `env_file` (`src/prompt_ci/env.py`): one path or a list, relative to the suite, loaded by the CLI after the suite validates and before anything runs. Nothing is ever overridden: real environment, then the env_files in order, then the cwd `.env`. A missing file is a suite error (exit 2). Print file and variable names only, never values (not in the terminal, logs, JSONL, summary.json or errors). Not part of the cache key. Nothing may read the key or create an Anthropic client at import time or while parsing the suite. `run --no-env-file` (for CI, where the key is a real-environment secret) skips the env_files entirely: no load and no missing-file error; the cwd `.env` is still read.
- `prompt-ci compare BASELINE NEW` (`src/prompt_ci/compare.py`) reads two summary.json files. Per-test `checks` in summary.json (type, short name, status) are what it uses to name the check behind a regression; keep the old fields, and keep files without `checks` loading. Never add values from env, outputs or details there. Regression = passed before, fails now; it's "needs review" (not a failure) only if the call succeeded and every newly failing check is a `--warn-only` type. `--max-drop` gates the overall pass rate with warn-only types left out. Exit 0 / 1 regression / 2 unreadable file. Terminal text stays ASCII (the legacy Windows console is cp1252); emoji only in the `--markdown` file.
- Every model call has a timeout. Cache aggressively. Never spend money in tests: mock all model calls (tests must pass with no network and no API key).
- Log tokens, cost and latency for every call. Price from the model that actually answered (`response.model`), not the model requested.
- Checks are never part of the cache key: changing a check must never cost a model call. Checks run on every result, cached or not. New checks go in the registry in `src/prompt_ci/checks.py` (a class with `type`, a Pydantic `Params` model and `check()`), and their params are validated when the suite loads.
- LLM judge (`llm_judge` check, `src/prompt_ci/judge.py`): judges sit behind the small, model-agnostic `Judge` protocol (`judge(question, content, context) -> Verdict`), so another vendor's judge can be added later; `make_judge` picks the implementation. The check only builds the request (`prepare`) and reads the verdict (`decide`); the runner makes the call, so judge calls get the cache, `--max-cost` and the concurrency limit like targets do.
- Judge verdicts are cached separately (`.prompt-ci-cache/judge/`, key = judge model + settings + rendered question + content + evidence + input). Changing a question must never re-run the target. A judge error (refusal, `max_tokens`, missing or invalid verdict, timeout) is a check `error`, never a yes or no, and is never cached. Every verdict goes into the JSONL check record (it's compared with hand labels later). Target cost and judge cost are reported separately.
- Hand labels (`prompt-ci label`, `src/prompt_ci/label.py`): a person answers the judge's questions, blind. What is shown comes from the `judge_request` the runner writes into each judge check record, rendered with `judge.message_parts` (the same code that builds the judge's prompt). Never rebuild it separately. Never show the judge's answer, reason, `expect` or pass/fail, and never write the verdict to the labels file. A label is keyed by (test_id, check name: the check's `name` or its question shortened). It's stale if its question or content hash no longer matches. The labels file is append-only (the last line wins). UI text is ASCII; the content is printed as it is, with unprintable characters replaced.
- The judge prompt treats the content, evidence and input as data and tells the judge to ignore instructions inside them (outputs may contain prompt injections). Don't weaken this.
- `examples/failing/` fails on purpose (exit code 1). Don't "fix" it.
- Plan before coding: show a short plan and the files you will touch. Run pytest before saying a task is done. Small commits with clear messages. Don't refactor unrelated code.

## Claude API facts (learned in Code Roaster; don't rediscover them)
- API version 2026-10-21 rejects `temperature`, `top_p` and `top_k` with a 400. Never send them.
- Claude Sonnet 5.5 and Opus 5.5 reject forced `tool_choice` (`"any"` / `"tool"`). If structured output is needed, use `tool_choice: auto` with `strict: true` tools.
- A response with `stop_reason == "max_tokens"` is cut off and must never be treated as a valid answer (record it as an error).
- For structured output with no tool at all, use `output_config: {format: {type: "json_schema", schema: ...}}` (the judge does). Claude Haiku 5.5 supports it.
- Claude Haiku 5.5 thinks by default, which uses up a small `max_tokens`; send `thinking: disabled` for short answers (accepted at effort `high` or below). Opus 5.5 and Sonnet 5.5 reject `disabled`.
- PyYAML reads a bare `yes`/`no` as a boolean (`expect: yes` arrives as `True`); the `llm_judge` params convert it back.
