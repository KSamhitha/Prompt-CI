"""prompt-ci command line."""

import logging
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.markup import escape

from prompt_ci.cache import DEFAULT_CACHE_DIR, Cache
from prompt_ci.calibrate import CalibrateError, calibrate, print_calibration, write_json
from prompt_ci.calibrate import markdown_report as calibration_markdown
from prompt_ci.compare import CompareError, compare, load_summary, markdown_report, print_comparison
from prompt_ci.env import format_env_line, load_env_files
from prompt_ci.label import DEFAULT_SEED, LabelError, Labels, Session, console_io, format_status, load_items
from prompt_ci.output import print_plan, print_summary, write_results, write_summary
from prompt_ci.runner import DEFAULT_CONCURRENCY, DEFAULT_MAX_COST, DEFAULT_TIMEOUT_S, UnknownTestError, plan, run_suite
from prompt_ci.suite import SuiteError, load_suite

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Unit tests for LLM prompts and LLM-powered functions.")

# Exit codes: 0 every check passed and no test errored or was skipped; 1 a check failed or a test
# errored or was skipped; 2 invalid suite or arguments. For `compare`: 0 no regressions, 1 a
# regression (or a pass-rate drop beyond --max-drop), 2 an invalid or unreadable summary.json.
# `label` and `calibrate`: 0, or 2 for a bad or unreadable file (calibrate has no pass/fail gate).
# `rejudge`: 0 every re-judged check got an answer; 1 a judge error or the cost guard stopped calls;
# 2 a bad results file, judge config or --env-file, or no key for the judge.
EXIT_OK, EXIT_FAILED, EXIT_INVALID = 0, 1, 2


@app.callback()
def main() -> None:
    """prompt-ci: run test suites against prompts and LLM-powered functions."""


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(metavar="SUITE.yaml", help="Suite file to run.")],
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Don't read the cache (results are still written to it).")] = False,
    out: Annotated[Path, typer.Option("--out", help="Folder for results JSONL files.")] = Path("results"),
    max_cost: Annotated[float, typer.Option("--max-cost", min=0, help="Stop starting new calls once the run has spent this much (USD).")] = DEFAULT_MAX_COST,
    only: Annotated[list[str] | None, typer.Option("--only", help="Run only this test id (repeatable).")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would run and the cache hits/misses; call nothing.")] = False,
    timeout: Annotated[float, typer.Option("--timeout", min=1, help="Per-call timeout in seconds.")] = DEFAULT_TIMEOUT_S,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1, help="Calls in flight at once.")] = DEFAULT_CONCURRENCY,
    cache_dir: Annotated[Path, typer.Option("--cache-dir", help="Cache folder.")] = DEFAULT_CACHE_DIR,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log every call.")] = False,
    no_env_file: Annotated[bool, typer.Option("--no-env-file", help="Skip the suite's env_file entries (e.g. in CI, where the key is a secret in the environment).")] = False,
) -> None:
    """Run a suite."""
    console = Console()
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(name)s %(message)s")

    try:
        # Reads no environment variables and creates no client.
        suite = load_suite(suite_path, check_env_files=not no_env_file)
    except SuiteError as e:
        console.print(f"[bold red]Invalid suite:[/bold red] {escape(str(e))}", highlight=False)
        raise typer.Exit(EXIT_INVALID)

    # Credentials, before any target, check or judge runs. Precedence: the real environment, then
    # the suite's env_file(s) in order, then .env in the current folder. Nothing is overridden, and
    # only file and variable names are printed, never values. --no-env-file skips the env_files
    # (not loaded, and a missing one is not an error); the cwd .env is still loaded if it exists.
    if no_env_file:
        console.print("[dim]env: env_file skipped (--no-env-file)[/dim]", highlight=False)
    else:
        for load in load_env_files([(f, suite.resolve(f).resolve()) for f in suite.env_files]):
            console.print(f"[dim]{escape(format_env_line(load))}[/dim]", highlight=False)
    load_dotenv(find_dotenv(usecwd=True), override=False)

    cache = Cache(cache_dir)
    try:
        if dry_run:
            print_plan(suite.name, plan(suite, cache, use_cache=not no_cache, only=only), console)
            raise typer.Exit(EXIT_OK)
        report = run_suite(suite, cache=cache, use_cache=not no_cache, max_cost=max_cost, timeout=timeout,
                           concurrency=concurrency, only=only)
    except UnknownTestError as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}", highlight=False)
        raise typer.Exit(EXIT_INVALID)

    path = write_results(report, out)
    summary = write_summary(report, out)
    print_summary(report, console)
    console.print(f"[dim]Results: {escape(str(path))} (and {escape(str(out / 'latest.jsonl'))}); "
                  f"summary: {escape(str(summary))}[/dim]")
    raise typer.Exit(EXIT_OK if report.all_passed else EXIT_FAILED)


@app.command("compare")
def compare_cmd(
    baseline: Annotated[Path, typer.Argument(metavar="BASELINE.json", help="summary.json of the baseline run.")],
    new: Annotated[Path, typer.Argument(metavar="NEW.json", help="summary.json of the new run.")],
    markdown: Annotated[Path | None, typer.Option("--markdown", help="Also write a markdown report (e.g. for a PR comment).")] = None,
    warn_only: Annotated[list[str] | None, typer.Option("--warn-only", metavar="CHECK_TYPE", help="A check type whose new failures only need review and don't fail the comparison (repeatable, or comma-separated).")] = None,
    max_drop: Annotated[float, typer.Option("--max-drop", min=0, max=1, help="Fail if the pass rate (excluding --warn-only types) drops by more than this fraction.")] = 0.0,
) -> None:
    """Compare two summary.json files. Exit 1 on a regression, 2 on an unreadable file."""
    console = Console()
    try:
        old_summary, new_summary = load_summary(baseline), load_summary(new)
    except CompareError as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}", highlight=False)
        raise typer.Exit(EXIT_INVALID)
    types = [t.strip() for value in warn_only or [] for t in value.split(",") if t.strip()]
    cmp = compare(old_summary, new_summary, warn_only=types, max_drop=max_drop)
    print_comparison(cmp, console)
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(markdown_report(cmp), encoding="utf-8")
        console.print(f"[dim]Markdown report: {escape(str(markdown))}[/dim]", highlight=False)
    raise typer.Exit(EXIT_FAILED if cmp.failed else EXIT_OK)


@app.command("label")
def label_cmd(
    results: Annotated[Path, typer.Argument(metavar="RESULTS.jsonl", help="A results file from prompt-ci run.")],
    out: Annotated[Path, typer.Option("--out", help="Labels file (JSONL); appended to, and read to resume.")],
    check_type: Annotated[str, typer.Option("--check-type", help="Which checks to label.")] = "llm_judge",
    only_question: Annotated[str | None, typer.Option("--only-question", help="Only questions whose text or name contains this (case-insensitive).")] = None,
    seed: Annotated[int, typer.Option("--seed", help="Shuffle seed: the same seed gives the same order.")] = DEFAULT_SEED,
    status: Annotated[bool, typer.Option("--status", help="Show the counts per question; label nothing.")] = False,
) -> None:
    """Label judge checks by hand, blind (the judge's answer is never shown). Resumes where you left off."""
    io = console_io()
    try:
        loaded = load_items(results, check_type=check_type, only_question=only_question, seed=seed)
        labels = Labels.read(out)
    except LabelError as e:
        io.write(f"Error: {e}\n")
        raise typer.Exit(EXIT_INVALID)
    if status:
        io.write("\n".join(format_status(loaded, labels, results)) + "\n")
        raise typer.Exit(EXIT_OK)
    if not loaded.items:
        io.write(f"Nothing to label in {results.name}" + (f" matching {only_question!r}" if only_question else "") + ".\n")
        raise typer.Exit(EXIT_OK)
    Session(loaded, labels, results, io).run()
    raise typer.Exit(EXIT_OK)


@app.command("rejudge")
def rejudge_cmd(
    results: Annotated[Path, typer.Argument(metavar="RESULTS.jsonl", help="A results file from prompt-ci run.")],
    judge_config: Annotated[str, typer.Option("--judge-config", help="The judge to ask: a YAML file, or inline YAML, e.g. \"{provider: openrouter-jev, model: typesafe/jev-1.14, threshold: 0.5}\".")],
    out: Annotated[Path | None, typer.Option("--out", help="New results file (JSONL) to write. Required unless --dry-run.")] = None,
    repeat: Annotated[int, typer.Option("--repeat", min=1, max=50, help="Ask each question N times (answers 2..N skip the cache); every answer is kept.")] = 1,
    env_file: Annotated[list[Path] | None, typer.Option("--env-file", help=".env file with the judge's key (repeatable; never overrides the environment).")] = None,
    max_cost: Annotated[float, typer.Option("--max-cost", min=0, help="Stop starting new judge calls once this much (USD) is spent.")] = DEFAULT_MAX_COST,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show what would be called and the estimated cost; call and write nothing.")] = False,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Don't read the judge cache (answers are still written to it).")] = False,
    timeout: Annotated[float, typer.Option("--timeout", min=1, help="Per-call timeout in seconds.")] = DEFAULT_TIMEOUT_S,
    concurrency: Annotated[int, typer.Option("--concurrency", min=1, help="Calls in flight at once.")] = DEFAULT_CONCURRENCY,
    cache_dir: Annotated[Path, typer.Option("--cache-dir", help="Cache folder.")] = DEFAULT_CACHE_DIR,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Log every call.")] = False,
) -> None:
    """Re-ask only the llm_judge checks of a results file with another judge; the target is not re-run."""
    from prompt_ci import rejudge as rj
    from prompt_ci.judge import JEV_KEY_ENV, JEV_PROVIDER, NO_OPENROUTER_KEY
    from prompt_ci.targets import NO_CREDENTIALS, has_credentials

    console = Console()
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(name)s %(message)s")

    def fail(message: str) -> None:
        console.print(f"[bold red]Error:[/bold red] {escape(message)}", highlight=False)
        raise typer.Exit(EXIT_INVALID)

    if out is None and not dry_run:
        fail("--out is required (the new results file), unless --dry-run")
    if out is not None and results.resolve() == out.resolve():
        fail("--out must be a new file, not the results file being re-judged")
    try:
        settings = rj.load_judge_config(judge_config)
        loaded = rj.load(results, settings)
    except rj.RejudgeError as e:
        fail(str(e))

    # Credentials: the real environment, then --env-file(s) in order, then .env in the current
    # folder. Nothing is overridden; only file and variable names are printed, never values.
    files = list(env_file or [])
    missing = [f for f in files if not f.is_file()]
    if missing:
        fail(f"--env-file: file not found: {', '.join(str(m.resolve()) for m in missing)}")
    for load in load_env_files([(str(f), f.resolve()) for f in files]):
        console.print(f"[dim]{escape(format_env_line(load))}[/dim]", highlight=False)
    load_dotenv(find_dotenv(usecwd=True), override=False)

    if settings.provider == JEV_PROVIDER:
        no_key = None if os.environ.get(JEV_KEY_ENV) else NO_OPENROUTER_KEY
    else:
        no_key = None if has_credentials() else NO_CREDENTIALS

    cache = Cache(cache_dir)
    if dry_run:
        rows = rj.plan(loaded, cache, repeat=repeat, use_cache=not no_cache)
        key_note = (f"a real run needs the key: {no_key}") if no_key and any(r.calls for r in rows) else None
        rj.print_plan(results, settings, loaded, rows, repeat=repeat, max_cost=max_cost, key_note=key_note,
                      console=console)
        raise typer.Exit(EXIT_OK)
    if no_key and loaded.jobs:
        fail(no_key)

    report = rj.rejudge(loaded, settings, results.name, cache=cache, use_cache=not no_cache, repeat=repeat,
                        max_cost=max_cost, timeout=timeout, concurrency=concurrency)
    try:
        rj.write(report, out)
    except OSError as e:
        fail(f"can't write {out}: {e}")
    rj.print_report(report, console)
    console.print(f"[dim]Results: {escape(str(out))}[/dim]", highlight=False)
    raise typer.Exit(EXIT_OK if report.ok else EXIT_FAILED)


@app.command("calibrate")
def calibrate_cmd(
    results: Annotated[Path, typer.Argument(metavar="RESULTS.jsonl", help="A results file from prompt-ci run.")],
    labels: Annotated[Path, typer.Argument(metavar="LABELS.jsonl", help="Your labels, from prompt-ci label.")],
    markdown: Annotated[Path | None, typer.Option("--markdown", help="Also write a markdown report.")] = None,
    json_out: Annotated[Path | None, typer.Option("--json", help="Also write the numbers and cases as JSON.")] = None,
    allow_question_change: Annotated[bool, typer.Option("--allow-question-change", help="Keep labels whose judge question was reworded (match on test id, check name and content only).")] = False,
) -> None:
    """Compare the judge's answers with your hand labels: agreement, 95% CI, Cohen's kappa, disagreements."""
    console = Console()
    try:
        cal = calibrate(results, labels, allow_question_change=allow_question_change)
    except CalibrateError as e:
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}", highlight=False)
        raise typer.Exit(EXIT_INVALID)
    print_calibration(cal, console)
    for path, write, what in ((markdown, lambda p: p.write_text(calibration_markdown(cal), encoding="utf-8"), "Markdown report"),
                              (json_out, lambda p: write_json(cal, p), "JSON")):
        if path is None:
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path)
        except OSError as e:
            console.print(f"[bold red]Error:[/bold red] can't write {escape(str(path))}: {escape(str(e))}", highlight=False)
            raise typer.Exit(EXIT_INVALID)
        console.print(f"[dim]{what}: {escape(str(path))}[/dim]", highlight=False)
    raise typer.Exit(EXIT_OK)
