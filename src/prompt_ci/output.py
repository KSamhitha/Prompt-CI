"""Results files (JSONL and summary.json) and the Rich terminal summary."""

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prompt_ci.checks import FAIL, NOT_RUN, PASS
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
        "checks": {"run": report.checks_run, "passed": report.count_checks(PASS),
                   "failed": report.count_checks(FAIL), "not_run": report.count_checks(NOT_RUN)},
        "by_check_type": report.by_check_type(),
        "tests": {
            r.test_id: {"passed": r.passed, "status": r.status, "cached": r.cached,
                        "checks_passed": r.count_checks(PASS), "checks_failed": r.count_checks(FAIL),
                        "checks_not_run": r.count_checks(NOT_RUN), "error": r.error}
            for r in report.results
        },
        "tests_passed": sum(r.passed for r in report.results),
        "tests_failed": sum(not r.passed for r in report.results),
        "cost_usd": report.total_cost,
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
                  "regex_absent": "pattern", "python": "function", "json_schema": "schema"}.get(check["type"])
    if main_param in params:
        v = params.pop(main_param)
        parts.append(f"/{v}/" if main_param == "pattern" else v if main_param in ("function", "schema")
                     else json.dumps(v, ensure_ascii=False))
    parts += [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in params.items()]
    if field:
        parts.append(f"[{field}]")
    label = " ".join(parts)
    return label if len(label) <= limit else label[: limit - 3] + "..."


_STATUS_STYLE = {PASS: ("PASS", "green"), FAIL: ("FAIL", "bold red"), NOT_RUN: ("NOT RUN", "yellow")}


def _rows(r: Result) -> list[tuple[str, str, str, str]]:
    """(check, result, style, detail) rows for one test."""
    rows = []
    if r.status != "ok":
        word, style = ("SKIPPED", "yellow") if r.status == "skipped" else ("ERROR", "bold red")
        rows.append(("(call)", word, style, r.error or ""))
    for c in r.checks:
        word, style = _STATUS_STYLE[c["status"]]
        rows.append((check_label(c), word, style, c["detail"]))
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
    colour = "green" if report.all_passed else "red"
    console.print(
        f"[bold]Checks:[/bold] [{colour}]{_rate(report.count_checks(PASS), report.checks_run)} passed[/]"
        + (f", [yellow]{not_run} not run[/]" if not_run else "")
    )
    console.print(
        f"[bold]Tests:[/bold] [{colour}]{passed_tests}/{n} passed[/], {report.cached} cached, "
        + (f"[red]{errors} errored[/], " if errors else "")
        + (f"[yellow]{skipped} skipped[/], " if skipped else "")
        + f"total cost ${report.total_cost:.6f}, wall time {report.wall_time_s:.2f}s"
    )
    if report.stopped_by_cost:
        console.print(
            f"[bold yellow]Cost guard:[/bold yellow] run spend reached --max-cost ${report.max_cost:.2f}; "
            f"stopped starting new calls and skipped {skipped} test(s). Raise --max-cost to run them."
        )


def print_plan(suite_name: str, items: list[PlanItem], console: Console) -> None:
    table = Table(title=f"prompt-ci dry run: {escape(suite_name)}", title_justify="left")
    table.add_column("test id")
    table.add_column("cache")
    table.add_column("key")
    table.add_column("error", overflow="fold")
    for it in items:
        style = {"hit": "green", "error": "red"}.get(it.cache, "yellow")
        table.add_row(escape(it.test_id), it.cache, (it.key or "")[:12], escape(it.error or ""), style=style)
    console.print(table)
    hits = sum(i.cache == "hit" for i in items)
    errors = sum(i.cache == "error" for i in items)
    misses = len(items) - hits - errors
    console.print(f"[bold]Would run:[/bold] {len(items)} tests: {hits} cache hits, {misses} calls"
                  + (f", {errors} errors" if errors else "") + ". Dry run: nothing was called.")
