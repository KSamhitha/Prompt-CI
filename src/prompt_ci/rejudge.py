"""`prompt-ci rejudge`: ask another judge the same questions about an existing results file, without
re-running the target.

Only llm_judge checks are re-asked, each from the `judge_request` the runner wrote into its record
(exactly what the original judge saw: rendered question, content, evidence, input). The target
output, the other checks and `judge_request` itself are left as they were; each re-judged check gets
a new verdict and its pass/fail is recomputed from the check's own `expect`. The output is a normal
results file, so `label` and `calibrate` read it (its labels still match: same test ids, check names
and content).

Judge calls go through runner.JudgeCaller, so they get the judge cache, --max-cost, the timeout and
the concurrency limit exactly like `run`. With --repeat N each question is asked N times; answers 2..N
skip the cache (neither read nor written) and every answer is kept in the check's `repeats`, for
self-consistency. The check's verdict is the first answer.

A judge check with a verdict but no `judge_request` (a results file older than Day 11) can't be
re-asked: it becomes "not run" rather than keep the old judge's verdict in a file that claims to be
the new judge's. A judge check that never reached the judge (it failed early or wasn't run) is left
as it was.
"""

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prompt_ci.cache import Cache, judge_cache_key
from prompt_ci.checks import ERROR, FAIL, NOT_RUN, PASS, JudgeRequest, decide_verdict, normalize_expect
from prompt_ci.judge import (JEV_PROVIDER, JUDGE_SYSTEM, JudgeContext, JudgeSettings, Verdict, build_user_message,
                             estimate_jev_tokens)
from prompt_ci.label import LabelError, judge_checks_of, read_result_rows
from prompt_ci.pricing import budget_cost
from prompt_ci.runner import (DEFAULT_CONCURRENCY, DEFAULT_MAX_COST, DEFAULT_TIMEOUT_S, Budget, JudgeCaller,
                              JudgeFactory, judge_cache_for, new_run_id, verdict_record)
from prompt_ci.suite import JudgeConfig

NO_REQUEST_DETAIL = ("not re-judged: this results file predates judge_request, so what the judge saw is unknown; "
                     "re-run the suite (cached runs cost $0)")
CHARS_PER_TOKEN = 3  # over-estimates tokens, so dry-run costs are upper bounds
PLAN_ROWS = 50


class RejudgeError(Exception):
    """A results file or judge config that can't be used (exit code 2)."""


# --- judge config ----------------------------------------------------------------------------------


def load_judge_config(value: str) -> JudgeSettings:
    """--judge-config: a YAML file, or inline YAML such as "{provider: openrouter-jev, model:
    typesafe/jev-1.14}". Either the judge section itself or a mapping with a `judge:` key (a suite)."""
    path = Path(value)
    looks_like_file = path.suffix.lower() in (".yaml", ".yml", ".json")
    if looks_like_file and not path.is_file():
        raise RejudgeError(f"--judge-config: file not found: {value}")
    try:
        text = path.read_text(encoding="utf-8") if looks_like_file else value
    except (OSError, UnicodeDecodeError) as e:
        raise RejudgeError(f"--judge-config: can't read {value}: {e}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RejudgeError(f"--judge-config: not valid YAML: {e}") from None
    if isinstance(data, dict) and isinstance(data.get("judge"), dict):
        data = data["judge"]
    if not isinstance(data, dict):
        raise RejudgeError("--judge-config: expected a judge section, e.g. "
                           "\"{provider: openrouter-jev, model: typesafe/jev-1.14, threshold: 0.5}\"")
    try:
        return JudgeConfig.model_validate(data).settings()
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'judge'}: {err['msg']}" for err in e.errors())
        raise RejudgeError(f"--judge-config: {problems}") from None


def describe(settings: JudgeSettings) -> str:
    text = f"{settings.provider} {settings.model}"
    if settings.threshold is not None:
        text += f" (threshold {settings.threshold:g})"
    return text


# --- what to re-ask --------------------------------------------------------------------------------


@dataclass
class Job:
    """One judge check to re-ask."""

    row: dict[str, Any]
    name: str
    check: dict[str, Any]
    request: JudgeRequest
    expect: str

    @property
    def test_id(self) -> str:
        return self.row["test_id"]


@dataclass
class Loaded:
    rows: list[dict[str, Any]]
    jobs: list[Job]
    no_request: list[dict[str, Any]] = field(default_factory=list)  # judged, but no judge_request
    not_asked: int = 0  # never reached the judge: left as they were
    bad_expect: list[dict[str, Any]] = field(default_factory=list)


def load(results: Path, settings: JudgeSettings) -> Loaded:
    try:
        rows = read_result_rows(results)
    except LabelError as e:
        raise RejudgeError(str(e)) from None
    loaded = Loaded(rows, [])
    for row, name, check in judge_checks_of(rows):
        req = check.get("judge_request")
        if not isinstance(req, dict):
            if check.get("verdict"):
                loaded.no_request.append(check)
            else:
                loaded.not_asked += 1
            continue
        expect = normalize_expect((check.get("params") or {}).get("expect"))
        if expect not in ("yes", "no"):
            loaded.bad_expect.append(check)
            continue
        context = JudgeContext(dict(req.get("evidence") or {}), req.get("input"))
        request = JudgeRequest(settings, str(req.get("question", "")), str(req.get("content", "")), context)
        loaded.jobs.append(Job(row, name, check, request, expect))
    return loaded


# --- dry run ---------------------------------------------------------------------------------------


def estimate_call_cost(req: JudgeRequest) -> float:
    """An upper bound on one judge call: input tokens over-counted from the text, and for Claude
    every max_tokens of output. Unpriced models count at the top known price."""
    s = req.settings
    if s.provider == JEV_PROVIDER:
        return budget_cost(s.model, estimate_jev_tokens(req.question, req.content, req.context), 0)
    chars = len(JUDGE_SYSTEM) + len(build_user_message(req.question, req.content, req.context))
    return budget_cost(s.model, math.ceil(chars / CHARS_PER_TOKEN), s.max_tokens)


@dataclass
class PlanRow:
    test_id: str
    check: str
    first: str  # "hit" | "miss" | "miss (--no-cache)"
    calls: int
    cost: float


def plan(loaded: Loaded, cache: Cache, *, repeat: int, use_cache: bool) -> list[PlanRow]:
    """What a rejudge would call. Reads the judge cache only."""
    judge_cache = judge_cache_for(cache)
    rows = []
    for job in loaded.jobs:
        if not use_cache:
            first = "miss (--no-cache)"
        else:
            first = "hit" if judge_cache.has(judge_cache_key(job.request)) else "miss"
        calls = (0 if first == "hit" else 1) + (repeat - 1)
        rows.append(PlanRow(job.test_id, job.name, first, calls, calls * estimate_call_cost(job.request)))
    return rows


def print_plan(results: Path, settings: JudgeSettings, loaded: Loaded, rows: list[PlanRow], *, repeat: int,
               max_cost: float, key_note: str | None, console: Console) -> None:
    table = Table(title=f"prompt-ci rejudge dry run: {escape(results.name)}", title_justify="left")
    for col, justify in (("test id", "left"), ("check", "left"), ("first answer", "left"), ("calls", "right"),
                         ("est. cost", "right")):
        table.add_column(col, justify=justify, overflow="fold")
    for r in rows[:PLAN_ROWS]:
        table.add_row(escape(r.test_id), escape(r.check), f"cache {r.first}", str(r.calls), f"${r.cost:.6f}",
                      style="green" if r.calls == 0 else "yellow")
    console.print(table)
    if len(rows) > PLAN_ROWS:
        console.print(f"[dim]... and {len(rows) - PLAN_ROWS} more[/dim]", highlight=False)
    hits = sum(r.first == "hit" for r in rows)
    calls = sum(r.calls for r in rows)
    cost = sum(r.cost for r in rows)
    console.print(f"[bold]Judge:[/bold] {escape(describe(settings))}", highlight=False)
    console.print(f"[bold]Would re-judge:[/bold] {len(rows)} judge checks x {repeat} "
                  f"answer{'s' if repeat != 1 else ''}: {hits} cache hits, {calls} calls, "
                  f"estimated cost up to ${cost:.6f} (--max-cost ${max_cost:.2f})", highlight=False)
    if cost > max_cost:
        console.print("[yellow]Note:[/yellow] the estimate is over --max-cost; a real run would stop starting "
                      "calls when it reaches it.", highlight=False)
    for note in notes(loaded):
        console.print(f"[yellow]Note:[/yellow] {escape(note)}", highlight=False)
    if key_note:
        console.print(f"[yellow]Note:[/yellow] {escape(key_note)}", highlight=False)
    console.print("Dry run: nothing was called and nothing was written.")


def notes(loaded: Loaded) -> list[str]:
    out = []
    if loaded.no_request:
        out.append(f"{len(loaded.no_request)} judge check(s) have no judge_request (the results file predates it) "
                   "and will be 'not run'; re-run the suite to re-judge them.")
    if loaded.not_asked:
        out.append(f"{loaded.not_asked} judge check(s) never reached the judge (failed early or not run); kept as they were.")
    if loaded.bad_expect:
        out.append(f"{len(loaded.bad_expect)} judge check(s) have no valid expect (yes/no) and will be errors.")
    return out


# --- run -------------------------------------------------------------------------------------------


@dataclass
class Report:
    settings: JudgeSettings
    rows: list[dict[str, Any]]
    loaded: Loaded
    repeat: int
    max_cost: float
    run_id: str
    stopped_by_cost: bool = False
    calls: int = 0  # judge calls made (errors included)
    repeat_calls: int = 0  # of those, answers 2..N
    cached: int = 0
    cost: float = 0.0
    errors: int = 0  # judge calls that came back as errors

    def count(self, status: str) -> int:
        return sum(j.check["status"] == status for j in self.loaded.jobs)

    @property
    def ok(self) -> bool:
        """Exit 0: every re-judged check got an answer (pass or fail) and nothing was stopped."""
        return not self.stopped_by_cost and self.count(ERROR) == 0 and self.count(NOT_RUN) == 0


def _set(check: dict[str, Any], status: str, detail: str, verdict: dict[str, Any] | None) -> None:
    check["status"] = status
    check["passed"] = {PASS: True, FAIL: False, ERROR: False}.get(status)
    check["detail"] = detail
    check["verdict"] = verdict


async def rejudge_async(loaded: Loaded, settings: JudgeSettings, results_name: str, *, cache: Cache,
                        use_cache: bool = True, repeat: int = 1, max_cost: float = DEFAULT_MAX_COST,
                        timeout: float = DEFAULT_TIMEOUT_S, concurrency: int = DEFAULT_CONCURRENCY,
                        judge_factory: JudgeFactory | None = None) -> Report:
    budget = Budget(max_cost)
    caller = JudgeCaller(cache, budget, asyncio.Semaphore(max(1, concurrency)), timeout, judge_factory)
    report = Report(settings, loaded.rows, loaded, repeat, max_cost, new_run_id())

    def tally(verdict: Verdict, cached: bool, index: int) -> None:
        if cached:
            report.cached += 1
            return
        report.calls += 1
        report.repeat_calls += index > 0
        report.cost += verdict.cost_usd or 0.0
        report.errors += not verdict.ok

    async def one(job: Job) -> None:
        answers: list[tuple[Verdict, bool]] = []
        for i in range(repeat):
            # Answers 2..N bypass the cache both ways: each is a fresh call, and none replaces the first.
            got = await caller.verdict(job.request, job.test_id, read_cache=use_cache and i == 0, write_cache=i == 0)
            if got is None:  # cost guard
                break
            tally(*got, i)
            answers.append(got)
        check = job.check
        check.pop("repeats", None)
        if not answers:
            _set(check, NOT_RUN, budget.stop_detail("judge call"), None)
            return
        records = [verdict_record(job.request.question, v, cached, settings) for v, cached in answers]
        first = answers[0][0]
        if not first.ok:
            _set(check, ERROR, f"judge error: {first.error}", records[0])
        else:
            result = decide_verdict(first, job.expect, settings.threshold)
            _set(check, PASS if result.passed else FAIL, result.detail, records[0])
        if repeat > 1:
            check["repeats"] = records

    try:
        await asyncio.gather(*(one(j) for j in loaded.jobs))
    finally:
        await caller.aclose()
    report.stopped_by_cost = budget.stopped

    for check in loaded.no_request:
        check.pop("repeats", None)
        _set(check, NOT_RUN, NO_REQUEST_DETAIL, None)
    for check in loaded.bad_expect:
        _set(check, ERROR, "not re-judged: expect must be yes or no", None)
    judge_info = {"provider": settings.provider, "model": settings.model, "threshold": settings.threshold,
                  "repeat": repeat}
    for row in loaded.rows:
        row["rejudged_from"] = {"results_file": results_name, "run_id": row.get("run_id"), "judge": judge_info}
        row["run_id"] = report.run_id
    return report


def rejudge(loaded: Loaded, settings: JudgeSettings, results_name: str, **kwargs: Any) -> Report:
    return asyncio.run(rejudge_async(loaded, settings, results_name, **kwargs))


def write(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in report.rows)
    path.write_text(text, encoding="utf-8")


def print_report(report: Report, console: Console) -> None:
    n = len(report.loaded.jobs)
    console.print(f"[bold]Re-judged:[/bold] {n} judge checks with {escape(describe(report.settings))}"
                  + (f", {report.repeat} answers each" if report.repeat > 1 else ""), highlight=False)
    console.print(f"[bold]Checks:[/bold] {report.count(PASS)} pass, {report.count(FAIL)} fail, "
                  f"{report.count(ERROR)} error, {report.count(NOT_RUN)} not run", highlight=False)
    first_calls = report.calls - report.repeat_calls
    console.print(f"[bold]Judge {escape(report.settings.provider)} {escape(report.settings.model)}:[/bold] "
                  f"{report.calls} calls ({first_calls} first answers, {report.repeat_calls} repeats), "
                  f"{report.cached} cached, {report.errors} errors, cost ${report.cost:.6f}", highlight=False)
    console.print("[dim]Target: not re-run (outputs kept as they were), cost $0[/dim]", highlight=False)
    for note in notes(report.loaded):
        console.print(f"[yellow]Note:[/yellow] {escape(note)}", highlight=False)
    if report.stopped_by_cost:
        console.print(f"[bold yellow]Cost guard:[/bold yellow] spend reached --max-cost ${report.max_cost:.2f}; "
                      f"{report.count(NOT_RUN)} judge check(s) not re-judged. Raise --max-cost to run them.",
                      highlight=False)
