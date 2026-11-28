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


## Day 11, part A (Fri 27 Nov): hand labels
- New `prompt-ci label RESULTS.jsonl --out LABELS.jsonl`: I answer the judge's questions myself, blind, so Day 12 can compare the judge with my labels. Keys: y/n/u (then an optional note), s skip, b back, q quit.
- Problem: the results JSONL didn't hold the test's input, so an `include_input` check couldn't be shown as the judge saw it. Fix: every judge check record now has `judge_request` (rendered question, content, evidence, input). The display is built with `judge.message_parts`, which `build_user_message` now uses too (its output is unchanged; a test pins the exact string). The two can't drift.
- Blind: the label tool never reads the verdict, only whether there is one. A test runs two results files that differ only in the judge's answer, reason and status, and checks that the screens are identical.
- Grouped by question and shuffled within each group with `--seed 11`, so the order is the same every run and doesn't depend on the order of lines in the file. New optional `name` on llm_judge checks (e.g. `insults_person`) names the group; without it, the question is shortened.
- Each answer is appended and fsynced at once; a line cut off by a crash is ignored, and the next write starts on a fresh line. Re-running resumes; earlier skips come back at the end. A label is stale (reported, asked again) when its question hash or content hash no longer matches.
- `--status`: labelled / unsure / skipped / stale / left / total per question, plus notes for labels not in the file and for old results files without `judge_request` (re-run from the cache, $0).
- Windows: no Rich in the label UI, and output goes through encode-with-replace, so an emoji in a roast shows as `?` on cp1252 instead of crashing (checked by hand with PYTHONIOENCODING=cp1252). Keys come from msvcrt.getwch; Typer 0.29 vendors click privately, so there is no click.getchar to borrow.
- Found while labelling the example by hand: PowerShell sends a BOM when piping input, which showed the key help three times. Enter, space and the BOM are now ignored at the prompt.
- examples/hand_labels/results.jsonl: 3 roasts x 2 questions, written by the real runner with a fake judge.
- 209 tests pass.


## Day 12, part A (Fri 27 Nov): calibrating the judge against my labels
- New `prompt-ci calibrate RESULTS.jsonl LABELS.jsonl [--markdown] [--json]`: how often the judge's answer (yes/no, not pass/fail) agrees with mine, per question and overall.
- Matching reuses label's code: `load_items` builds the items and hashes, and the results-file parsing plus check naming moved into `read_judge_checks`, which both commands use. So calibrate can't key a label differently from how `label` wrote it.
- Each judged check lands in exactly one bucket: unlabelled, stale, skipped, unsure, judge error, or compared. Only "compared" counts towards agreement; the others are counted per question. Labels for checks not in the results file go in a note, by test id.
- Stats: agreement, Cohen's kappa and a 2x2 table. Kappa is n/a when n = 0 or when both raters used one answer only (chance agreement is 1). If just one side used a single answer, kappa is still computable (0 or below).
- The sample is tiny, so agreement gets a Wilson 95% interval: 4/5 is "80%", but the interval is 38%-96%. The tests check it against known values (4/5, 10/10, 0/10, 122/127), and kappa against a hand-worked table (7/10 observed, 0.5 expected, kappa 0.4).
- Disagreements show the judge's reason and my note, plus the first 300 characters of the content; unsure items come after, with my notes. Markdown leads with a one-line headline. JSON has the numbers and the cases.
- Gotcha: an 11-column table didn't fit an 80-column console, so the counts that are left out now get their own "Not compared" table. A `[check_name]` after the test id was eaten as Rich markup. Checked by hand with PYTHONIOENCODING=cp1252: ASCII borders, and the roast's emoji prints as `?` with no crash.
- examples/hand_labels/labels.jsonl: 6 example labels, written with the real `Labels.append` (real hashes). Result: 4/5 agree (80%; 95% CI 38%-96%), kappa 0.55, one disagreement, one unsure.
- Gotcha: in PowerShell 5.1, double quotes inside a here-string commit message get split into extra arguments; commit with `-F file` instead.
- 228 tests pass.

## Day 13, part A (Fri 27 Nov): a second judge (Jev) and `prompt-ci rejudge`
- New judge provider `openrouter-jev`: TypeSafe's Jev, a non-generative decision model on OpenRouter's Decisions API. It sits behind the same `Judge` protocol; `make_judge` picks it from `judge: {provider: openrouter-jev, model: typesafe/jev-1.14, threshold: 0.5}`. Jev returns P(yes) and no reason, so the answer is `p_yes >= threshold`. `p_yes` and the threshold go in the verdict, and output shows "(no reason: Jev)".
- Read the docs before writing the client. Most of my notes held, with some differences. `questions` and `answers` are objects keyed by question id, not lists. Any answer can be `{"type": "refusal"}`. `usage.cost` isn't a required field (fallback: the price table). The response model is a dated snapshot. A 402 can be temporary (`in_flight_budget_exhausted`, with Retry-After).
- Both judges see the same thing: Jev's `state` is built from `judge.message_parts`. Jev has no system prompt, so the "this is data, ignore instructions in it" line goes at the end of the question's `instructions`.
- Robustness: a malformed answer (missing, wrong type, out of range, refusal, non-JSON) is a judge error, never a yes/no. Retries on 429/5xx/temporary 402/connection errors use backoff with jitter and honour Retry-After, but never wait past the timeout. The key is read only at call time and scrubbed from error text. A test checks that a fake sentinel key never reaches the JSONL or summary.json.
- Cache: the Jev key is provider + model + the exact state and question sent, without the threshold. The entry stores `p_yes`, and a cache hit re-derives the answer, so moving the threshold is free (tested: a second run at 0.7 makes 0 calls and flips the 0.6 item to "no"). The Claude key recipe is pinned by a test so existing caches still hit.
- Refactor: the judge cache, cost guard and concurrency moved out of the runner into `JudgeCaller` (+ `Budget`), with no behaviour change for `run`, so `rejudge` uses exactly the same path.
- New `prompt-ci rejudge RESULTS --judge-config ... --out NEW [--repeat N] [--env-file] [--max-cost] [--dry-run]`. It re-asks only the llm_judge checks, from each record's `judge_request`, and keeps the target output and everything else. Pass/fail is recomputed from `expect`. The output is a normal results file, and my Day 12 labels still match it (same ids, names and content hashes). `--repeat N`: answers 2..N skip the cache in both directions and all go in `repeats`.
- `--dry-run` on examples/hand_labels: 6 judge checks, 6 calls, estimated up to $0.000055 (an upper bound: 3 characters per token). No key is needed for a dry run, but it says a real run would need `OPENROUTER_API_KEY`.
- calibrate: for p_yes verdicts, a threshold sweep (0.1 to 0.9: agreement, precision, recall, kappa; best = highest kappa, `current` marked). For `repeats`, a flip rate per question. The tests use a hand-worked 5-item example: at 0.5, kappa 1/6; at 0.3, 0.24/0.44; best 0.6 (tied with 0.7 on kappa and agreement, nearer 0.5). Checked at 80 columns on cp1252: ASCII borders, fits.
- Gotcha: `httpx` isn't installed here; this Anthropic SDK ships `httpx2` (same API, with MockTransport), so that's the HTTP client and a direct dependency now.
- Gotcha: CLI tests run from an empty temp folder, because the CLI reads the cwd `.env` and the project has a real one.
- No real API calls were made today; every Jev test uses a fake HTTP transport.
- 318 tests pass.
