# prompt-ci: project context

## What this is
prompt-ci is a small, reusable Python 3.14 package and CLI that runs test suites against LLM prompts and LLM-powered functions, like unit tests for prompts. Its first real user is the Code Roaster project (sibling folder `../code-roaster`), but it must work for any project: nothing Code Roaster specific belongs in this package.

## Stack
- Typer (CLI), Pydantic v2 (suite format), PyYAML, the official Anthropic Python SDK, Rich (terminal output), jsonschema (the `json_schema` check), pytest.
- Developed on Windows with PowerShell; Python 3.14.

## Rules
- No secrets in code. `ANTHROPIC_API_KEY` comes from the environment or a `.env` file. Keep `.env.example` up to date; `.env` stays in `.gitignore`.
- Every model call has a timeout. Cache aggressively. Never spend money in tests: mock all model calls (tests must pass with no network and no API key).
- Log tokens, cost and latency for every call. Price from the model that actually answered (`response.model`), not the model requested.
- Checks are never part of the cache key: changing a check must never cost a model call. Checks run on every result, cached or not. New checks go in the registry in `src/prompt_ci/checks.py` (a class with `type`, a Pydantic `Params` model and `check()`), and their params are validated when the suite loads.
- `examples/failing/` fails on purpose (exit code 1). Don't "fix" it.
- Plan before coding: show a short plan and the files you will touch. Run pytest before saying a task is done. Small commits with clear messages. Don't refactor unrelated code.

## Claude API facts (learned in Code Roaster; don't rediscover them)
- API version 2026-10-21 rejects `temperature`, `top_p` and `top_k` with a 400. Never send them.
- Claude Sonnet 5.5 and Opus 5.5 reject forced `tool_choice` (`"any"` / `"tool"`). If structured output is needed, use `tool_choice: auto` with `strict: true` tools.
- A response with `stop_reason == "max_tokens"` is cut off and must never be treated as a valid answer (record it as an error).
