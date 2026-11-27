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


## Day 8 changes in Code Roaster 


## Day 9, part A (Wed 25 Nov): LLM-as-judge check
- New llm_judge check type: asks a model a narrow yes/no question about an output, with optional evidence (context_fields) and the test's input (include_input). Questions can use {{vars}} and {{input}}; an unfilled placeholder is a load error.
- Judge interface is model-agnostic (judge(question, content, context) -> Verdict), so a second judge (Jev) can be added in Week 3 behind the same interface.
- Structured output via a JSON schema (reason first, answer limited to yes/no) instead of a tool, which avoids the forced tool_choice problem. A refusal, a cut-off reply or a missing verdict is a judge error, never a yes or no.
- The judge reads untrusted content (including prompt-injection test files), so its prompt treats everything as data, and closing tags inside the content are escaped so they can't break out of their block.
- The runner makes judge calls, so they get the same cache, --max-cost guard and concurrency limit as target calls. Judge calls are cached separately: changing a question re-asks the judge but never re-runs the target. Judge errors are never cached.
- New check status "error" (counts as failed, exit 1). summary.json reports target_cost_usd and judge_cost_usd separately, plus judge_calls, judge_cached and errored counts. --dry-run shows judge hits and misses separately (judge keys are only known when the target is cached, because the key includes the judged output).
- Every verdict (answer, reason, model, cost, cached) is stored in the JSONL results, for comparing the judge with my own hand labels in Week 3.
- Gotchas: YAML reads a bare `expect: yes` as the boolean True, so the check converts it back. Haiku 5.5 thinks by default and would use up a small max_tokens, so the judge section supports thinking: disabled.
- Haiku example: 3 judge calls cost $0.000253 in total; the second run was fully cached at $0. The judge's reasons were honest about partial evidence (e.g. "plausibly evokes a compiler error, though the 2am time is never stated").
- Small fix: every *_cost_usd field in summary.json is now always a float (0.0, never 0).
- 141 tests pass.

### Day 9 follow-up (Thu 26 Nov): suite-level env_file
- Bug: in the Code Roaster suite every judge check errored with "no Claude API credentials". The key lives in ../api/.env, which only the project's adapter loaded, and only on an uncached roast. With every roast cached, nothing loaded it.
- Fix: suites can list `env_file` (a path or a list, relative to the suite). The files are loaded before anything runs. Precedence: real environment, then env_files in order, then the cwd .env; nothing is overridden. A missing file is exit 2 and names the resolved path.
- Only names are shown ("env: loaded ../api/.env (1 variable: ANTHROPIC_API_KEY)"), never values. Not part of the cache key. The credentials error now suggests env_file.
- Also fixed: a suite error's header named the last test instead of the suite file.
- New tests use fake sentinel values and check they never reach the output, JSONL or summary.json; one runs the real judge code with a fake client to show it gets a key that exists only in the env_file.


## Day 10, part A (Thu 26 Nov): compare and --no-env-file, for the GitHub Action
- `run --no-env-file`: skips the suite's env_files (no load, no missing-file error) and prints "env: env_file skipped (--no-env-file)". In CI the key is a secret in the real environment and the project's .env doesn't exist.
- summary.json tests now list their checks (type, short name, status), so compare can say which check caused a regression. No details or env values; all old fields kept.
- New `prompt-ci compare BASELINE NEW`: regressions, needs review, fixes, new, removed and still-failing tests; pass rate overall and per check type (old, new, change); cost (target and judge) and cache counts for the new run. Exit 0 / 1 / 2.
- `--warn-only llm_judge`: a test whose only new failures are judge checks goes under "Needs review" and doesn't fail CI, because the judge is noisy. A call error or skip is never warn-only.
- `--max-drop` gates the overall pass rate with warn-only types left out (default 0.0: any drop fails). Since a passing baseline test had every check passing, "newly failing checks" is just its non-passing checks now: no need to match checks between runs, and an old-format baseline works.
- `--markdown` writes a PR-comment report: a one-line verdict, then tables capped at 20 rows per section.
- Gotcha: the legacy Windows console is cp1252, and Rich crashed printing "→" (CliRunner didn't catch it). Terminal text is now ASCII only, and a test guards it; the emoji stay in the markdown file.
- Checked by hand: the python example's summary.json compared with itself exits 0 ("No regressions"); a copy with `hello` flipped to fail exits 1 and names it.
- 177 tests pass.