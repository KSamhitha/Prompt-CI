"""Results files (JSONL) and the Rich terminal summary."""

import json
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prompt_ci.runner import PlanItem, RunReport


def write_results(report: RunReport, out_dir: Path) -> Path:
    """One JSON line per result in <out>/<timestamp>.jsonl, and the same in <out>/latest.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    lines = []
    for r in report.results:
        lines.append(json.dumps({"run_id": run_id, "suite": report.suite_name, **r.to_dict()}, ensure_ascii=False))
    text = "\n".join(lines) + "\n"
    path = out_dir / f"{run_id}.jsonl"
    path.write_text(text, encoding="utf-8")
    (out_dir / "latest.jsonl").write_text(text, encoding="utf-8")
    return path


def _cost(value: float | None) -> str:
    return "?" if value is None else f"${value:.6f}"


def print_summary(report: RunReport, console: Console) -> None:
    table = Table(title=f"prompt-ci: {escape(report.suite_name)}", title_justify="left")
    for col, kw in [("test id", {"no_wrap": True}), ("model", {"no_wrap": True}),
                    ("tokens in/out", {"justify": "right", "no_wrap": True}),
                    ("cost", {"justify": "right", "no_wrap": True}), ("latency", {"justify": "right", "no_wrap": True}),
                    ("cached", {"justify": "center"}), ("error", {"overflow": "fold", "ratio": 1})]:
        table.add_column(col, **kw)
    for r in report.results:
        style = {"error": "red", "skipped": "yellow"}.get(r.status, "")
        table.add_row(
            escape(r.test_id),
            escape(r.model or "-"),
            f"{r.input_tokens}/{r.output_tokens}",
            _cost(r.cost_usd),
            f"{r.latency_ms} ms",
            "yes" if r.cached else "no",
            escape(r.error or ""),
            style=style,
        )
    console.print(table)

    n = len(report.results)
    errors, skipped = report.count("error"), report.count("skipped")
    console.print(
        f"[bold]Totals:[/bold] {n} tests, {report.cached} cached, "
        f"[{'red' if errors else 'green'}]{errors} errors[/], "
        + (f"[yellow]{skipped} skipped[/], " if skipped else "")
        + f"total cost ${report.total_cost:.6f}, wall time {report.wall_time_s:.2f}s"
    )
    if any(r.checks for r in report.results):
        console.print("[dim]Checks: not run yet (check registry is a stub until Day 7).[/dim]")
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
