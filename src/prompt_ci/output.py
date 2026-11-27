"""Results files (JSONL and summary.json) and the Rich terminal summary."""

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prompt_ci.checks import ERROR, FAIL, NOT_RUN, PASS
from prompt_ci.runner import PlanItem, Result, RunReport

SUMMARY_FILE = "summary.json"


def write_results(report: RunReport, out_dir: Path) -> Path:
    """One JSON line per result in <out>/<run_id>.jsonl, and the same in <out>/latest.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in report.results:
        lines.append(json.dumps({"run_id": report.run_id, "suite": report.suite_name, **r.to_dict()}, ensure_ascii=False))
    text = "\n".join(lines) + "\n"
    path = out_dir / f"{report.run_id}.jsonl"
    path.write_text(text, encoding="utf-8")
    (out_dir / "latest.jsonl").write_text(text, encoding="utf-8")
    return path


def summary_dict(report: RunReport) -> dict[str, Any]:
    """What CI compares between runs: pass rates, per-test pass/fail, cost."""
    return {
        "run_id": report.run_id,
        "suite": report.suite_name,
        "passed": report.all_passed,
        "pass_rate": report.pass_rate,
        # "failed" includes "errored" (a check that couldn't reach a verdict, e.g. a judge error).
        "checks": {"run": report.checks_run, "passed": report.count_checks(PASS),
                   "failed": report.count_checks(FAIL) + report.count_checks(ERROR),
                   "errored": report.count_checks(ERROR), "not_run": report.count_checks(NOT_RUN)},
        "by_check_type": report.by_check_type(),
        "tests": {
            r.test_id: {"passed": r.passed, "status": r.status, "cached": r.cached,
                        "checks_passed": r.count_checks(PASS),
                        "checks_failed": r.count_checks(FAIL) + r.count_checks(ERROR),
                        "checks_errored": r.count_checks(ERROR),
                        "checks_not_run": r.count_checks(NOT_RUN), "error": r.error,
                        # Per check, for `prompt-ci compare`: the type, a short name built from the
                        # suite's own params (never from env values) and the status. No details.
                        "checks": [{"type": c["type"], "name": check_label(c), "status": c["status"]}
                                   for c in r.checks]}
            for r in report.results
        },
        "tests_passed": sum(r.passed for r in report.results),
        "tests_failed": sum(not r.passed for r in report.results),
        "cost_usd": report.total_cost,  # target + judge
        "target_cost_usd": report.target_cost,
        "judge_cost_usd": report.judge_cost,
        "judge_calls": report.judge_calls,
        "judge_cached": report.judge_cached,
        "wall_time_s": round(report.wall_time_s, 3),
        "stopped_by_cost": report.stopped_by_cost,
    }


def write_summary(report: RunReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SUMMARY_FILE
    path.write_text(json.dumps(summary_dict(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _rate(passed: int, run: int) -> str:
    return f"{passed}/{run} ({passed / run:.0%})" if run else "n/a (no checks ran)"


def check_label(check: dict[str, Any], limit: int = 48) -> str:
    """A short name for a check, e.g. 'line_count equals=3' or 'contains "HELLO" [roast]'."""
    params = dict(check["params"])
    field = params.pop("field", None)
    parts = [check["type"]]
    main_param = {"contains": "value", "not_contains": "value", "equals": "value", "regex_match": "pattern",
                  "regex_absent": "pattern", "python": "function", "json_schema": "schema",
                  "llm_judge": "question"}.get(check["type"])
    if main_param in params:
        v = params.pop(main_param)
        parts.append(f"/{v}/" if main_param == "pattern" else v if main_param in ("function", "schema")
                     else json.dumps(v, ensure_ascii=False))
    parts += [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in params.items()]
    if field:
        parts.append(f"[{field}]")
    label = " ".join(parts)
    return label if len(label) <= limit else label[: limit - 3] + "..."


_STATUS_STYLE = {PASS: ("PASS", "green"), FAIL: ("FAIL", "bold red"), NOT_RUN: ("NOT RUN", "yellow"),
                 ERROR: ("ERROR", "bold red")}


def _rows(r: Result) -> list[tuple[str, str, str, str]]:
    """(check, result, style, detail) rows for one test."""
    rows = []
    if r.status != "ok":
        word, style = ("SKIPPED", "yellow") if r.status == "skipped" else ("ERROR", "bold red")
        rows.append(("(call)", word, style, r.error or ""))
    for c in r.checks:
        word, style = _STATUS_STYLE[c["status"]]
        detail = c["detail"]
        if c.get("verdict") and c["verdict"]["cached"]:
            detail += " (judge cached)"
        rows.append((check_label(c), word, style, detail))
    if not rows:
        rows.append(("(no checks)", "ok", "dim", ""))
    return rows


def print_summary(report: RunReport, console: Console) -> None:
    table = Table(title=f"prompt-ci: {escape(report.suite_name)}", title_justify="left")
    table.add_column("test id", no_wrap=True)
    table.add_column("check", overflow="fold", max_width=50)
    table.add_column("result", no_wrap=True)
    table.add_column("detail", overflow="fold", ratio=1)
    for r in report.results:
        rows = _rows(r)
        test_cell = escape(r.test_id) + (" [dim](cached)[/dim]" if r.cached else "")
        for i, (label, word, style, detail) in enumerate(rows):
            table.add_row(test_cell if i == 0 else "", escape(label), f"[{style}]{word}[/]", escape(detail),
                          end_section=i == len(rows) - 1)
    console.print(table)

    by_type = report.by_check_type()
    if by_type:
        types = Table(title="Pass rate by check type", title_justify="left")
        types.add_column("check type")
        types.add_column("passed", justify="right")
        types.add_column("not run", justify="right")
        for name, row in by_type.items():
            style = "red" if row["failed"] else ("green" if row["run"] else "yellow")
            types.add_row(escape(name), f"[{style}]{_rate(row['passed'], row['run'])}[/]", str(row["not_run"]))
        console.print(types)

    n = len(report.results)
    passed_tests = sum(r.passed for r in report.results)
    errors, skipped, not_run = report.count("error"), report.count("skipped"), report.count_checks(NOT_RUN)
    check_errors = report.count_checks(ERROR)
    colour = "green" if report.all_passed else "red"
    console.print(
        f"[bold]Checks:[/bold] [{colour}]{_rate(report.count_checks(PASS), report.checks_run)} passed[/]"
        + (f", [red]{check_errors} errored[/]" if check_errors else "")
        + (f", [yellow]{not_run} not run[/]" if not_run else "")
    )
    judged = report.has_judge_checks
    cost = f"total cost ${report.total_cost:.6f}" + (
        f" (target ${report.target_cost:.6f}, judge ${report.judge_cost:.6f})" if judged else "")
    console.print(
        f"[bold]Tests:[/bold] [{colour}]{passed_tests}/{n} passed[/], {report.cached} cached, "
        + (f"[red]{errors} errored[/], " if errors else "")
        + (f"[yellow]{skipped} skipped[/], " if skipped else "")
        + f"{cost}, wall time {report.wall_time_s:.2f}s"
    )
    if judged:
        console.print(f"[bold]Judge:[/bold] {report.judge_calls} calls, {report.judge_cached} cached, "
                      f"cost ${report.judge_cost:.6f}")
    if report.stopped_by_cost:
        judge_not_run = sum(c["status"] == NOT_RUN and c["detail"].startswith("not run: judge")
                            for r in report.results for c in r.checks)
        console.print(
            f"[bold yellow]Cost guard:[/bold yellow] run spend reached --max-cost ${report.max_cost:.2f}; "
            f"stopped starting new calls: skipped {skipped} test(s)"
            + (f" and did not run {judge_not_run} judge check(s)" if judge_not_run else "")
            + ". Raise --max-cost to run them."
        )


def print_plan(suite_name: str, items: list[PlanItem], console: Console) -> None:
    judged = any(i.judge_hits or i.judge_misses for i in items)
    table = Table(title=f"prompt-ci dry run: {escape(suite_name)}", title_justify="left")
    table.add_column("test id")
    table.add_column("cache")
    table.add_column("key")
    if judged:
        table.add_column("judge")
    table.add_column("error", overflow="fold")
    for it in items:
        style = {"hit": "green", "error": "red"}.get(it.cache, "yellow")
        if it.cache == "hit" and it.judge_misses:
            style = "yellow"
        row = [escape(it.test_id), it.cache, (it.key or "")[:12]]
        if judged:
            parts = [f"{it.judge_hits} hit"] if it.judge_hits else []
            if it.judge_misses:
                parts.append(f"{it.judge_misses} miss" + (" (after target)" if it.judge_after_target else ""))
            row.append(", ".join(parts))
        table.add_row(*row, escape(it.error or ""), style=style)
    console.print(table)
    hits = sum(i.cache == "hit" for i in items)
    errors = sum(i.cache == "error" for i in items)
    misses = len(items) - hits - errors
    console.print(f"[bold]Would run:[/bold] {len(items)} tests: {hits} cache hits, {misses} calls"
                  + (f", {errors} errors" if errors else "") + ".")
    if judged:
        j_hits, j_misses = sum(i.judge_hits for i in items), sum(i.judge_misses for i in items)
        after = sum(i.judge_after_target for i in items)
        console.print(f"[bold]Judge:[/bold] {j_hits + j_misses} judge checks: {j_hits} cache hits, {j_misses} calls"
                      + (f" ({after} known only after the target answers)" if after else "") + ".")
    console.print("Dry run: nothing was called.")
