# Dev log


## Day 6 (Mon 23 Nov): runner, cache, cost guard

- prompt-ci is a reusable CLI for testing prompts and LLM-powered functions. Two target types: `prompt` (template + model) and `python` (any function, so a project can test its real pipeline, not just a prompt file).
- Cache: sha256 of the target, rendered prompt or function, input, vars, model, max_tokens and the contents of cache_files. Errors, timeouts, refusals and cut-off replies are never cached.
- Cost guard: --max-cost stops new uncached calls (cache hits still run, since they're free); --dry-run shows hits and misses without calling anything.
- Live check: 3 Haiku calls cost $0.000063 in 4.4s; the second run was all cached at $0 in 0.06s. Editing the template made all 3 miss, as intended.
- Claude Haiku 5.5 thinks by default, which would use up a small max_tokens, so the example turns thinking off.
- Safety: a test fixture fails any test that creates a real Anthropic client, so the test suite can never spend money. A missing API key gives one clear error instead of SDK noise.
- 43 tests pass, and each commit's tests pass on their own.


## Day 7 (Mon 23 Nov): checks

- Check registry with built-in checks: json_valid, json_schema, contains / not_contains, regex_match / regex_absent, max_words / min_words, line_count, equals, number_range. Unknown check types are load errors (exit 2).
- Checks can target one field of a structured output with a dot path (e.g. "roast", "score", "issues.0.source"): needed because the Code Roaster returns JSON.
- Custom checks: any Python function returning a bool, a (bool, detail) tuple or a dict; exceptions fail the check instead of crashing the run. The context includes the test's vars and input, so checks can compare against evidence like linter findings.
- Checks are not part of the cache key, so changing a check never costs a new model call: the haiku suite got new checks and re-ran from the cache at $0.
- Exit codes: 0 all passed, 1 any check failed or a test errored or was skipped, 2 invalid suite. results/summary.json holds overall and per-check pass rates for Day 10's GitHub Action.
- examples/failing fails on purpose to show exit code 1.
- 104 tests pass, at every commit.

