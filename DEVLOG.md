# Dev log

## Day 6 (Mon 23 Nov): runner, cache, cost guard

- prompt-ci is a reusable CLI for testing prompts and LLM-powered functions. Two target types: `prompt` (template + model) and `python` (any function, so a project can test its real pipeline, not just a prompt file).

- Cache: sha256 of the target, rendered prompt or function, input, vars, model, max_tokens and the contents of cache_files. Errors, timeouts, refusals and cut-off replies are never cached.

- Cost guard: --max-cost stops new uncached calls (cache hits still run, since they're free); --dry-run shows hits and misses without calling anything.

- Live check: 3 Haiku calls cost $0.000063 in 4.4s; the second run was all cached at $0 in 0.06s. Editing the template made all 3 miss, as intended.

- Claude Haiku 5.5 thinks by default, which would use up a small max_tokens, so the example turns thinking off.

- Safety: a test fixture fails any test that creates a real Anthropic client, so the test suite can never spend money. A missing API key gives one clear error instead of SDK noise.

- 43 tests pass, and each commit's tests pass on their own.

