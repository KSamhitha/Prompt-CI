"""`prompt-ci compare`: compare two summary.json files (a baseline and a new run).

Per test:
- REGRESSION: passed in the baseline, fails now. When the new run is OK and every newly failing
  check is a --warn-only type (e.g. the noisy llm_judge), it goes under "Needs review" instead and
  doesn't fail the comparison. A baseline test that passed had every check passing, so the newly
  failing checks are simply the checks that aren't passing now.
- FIX: failed in the baseline, passes now.
- STILL FAILING: failed in both (not a regression).
- NEW / REMOVED: in only one of the two files.

Plus the overall pass rate and the pass rate per check type (old, new, change). The --max-drop gate
compares the overall pass rate with the --warn-only types left out.

Older summary.json files (no per-test `checks` list) still load. If the NEW file has no per-check
results, a regression can't be shown to be warn-only, so it counts as a regression.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

PASS = "pass"
MAX_MARKDOWN_ROWS = 20
_EPS = 1e-9  # so a drop of exactly --max-drop is not a failure because of float rounding

REGRESSION, NEEDS_REVIEW, FIX, NEW, REMOVED, STILL_FAILING = (
    "regression", "needs_review", "fix", "new", "removed", "still_failing")
SECTIONS = [  # (category, terminal title, markdown title, column header)
    (REGRESSION, "Regressions", "❌ Regressions", "newly failing"),
    (NEEDS_REVIEW, "Needs review (warn-only)", "⚠️ Needs review (warn-only)", "newly failing"),
    (FIX, "Fixes", "✅ Fixes", "now"),
    (NEW, "New tests", "🆕 New tests", "result"),
    (REMOVED, "Removed tests", "➖ Removed tests", "was"),
    (STILL_FAILING, "Still failing", "Still failing", "failing checks"),
]


class CompareError(ValueError):
    """An invalid or unreadable summary.json (exit code 2)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")  # newer files may have more fields


class CheckEntry(_Model):
    type: str
    name: str = ""
    status: str

    def label(self) -> str:
        return f"{self.name or self.type} ({self.status})"


class TestEntry(_Model):
    passed: bool
    status: str = "ok"
    cached: bool = False
    error: str | None = None
    checks: list[CheckEntry] | None = None  # None in summary.json files written before compare existed


class TypeRow(_Model):
    run: int = 0
    passed: int = 0


class Summary(_Model):
    run_id: str = ""
    suite: str = ""
    pass_rate: float | None = None
    tests: dict[str, TestEntry]
    by_check_type: dict[str, TypeRow] = {}
    cost_usd: float | None = None
    target_cost_usd: float | None = None
    judge_cost_usd: float | None = None
    judge_calls: int | None = None
    judge_cached: int | None = None


def load_summary(path: Path) -> Summary:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise CompareError(f"{path}: can't read the file ({e.strerror or e})") from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise CompareError(f"{path}: not valid JSON ({e})") from None
    try:
        return Summary.model_validate(raw)
    except ValidationError as e:
        problems = [f"{'.'.join(map(str, err['loc'])) or '(top level)'}: {err['msg']}" for err in e.errors()[:5]]
        raise CompareError(f"{path}: not a prompt-ci summary.json:\n  " + "\n  ".join(problems)) from None


@dataclass
class TestChange:
    test_id: str
    detail: str  # what failed, or the result, depending on the section


@dataclass
class RateRow:
    name: str
    old: float | None
    new: float | None
    warn_only: bool = False

    @property
    def change(self) -> float | None:
        return None if self.old is None or self.new is None else self.new - self.old


@dataclass
class Comparison:
    baseline: Summary
    new: Summary
    warn_only: list[str]
    max_drop: float
    sections: dict[str, list[TestChange]] = field(default_factory=dict)
    still_passing: int = 0
    rates: list[RateRow] = field(default_factory=list)  # overall first, then one per check type
    gate_old: float | None = None
    gate_new: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def regressions(self) -> list[TestChange]:
        return self.sections[REGRESSION]

    @property
    def gate_drop(self) -> float | None:
        return None if self.gate_old is None or self.gate_new is None else self.gate_old - self.gate_new

    @property
    def drop_exceeded(self) -> bool:
        return self.gate_drop is not None and self.gate_drop > self.max_drop + _EPS

    @property
    def failed(self) -> bool:
        return bool(self.regressions) or self.drop_exceeded


def _failing(t: TestEntry) -> list[CheckEntry]:
    return [c for c in t.checks or [] if c.status != PASS]


def _why(t: TestEntry) -> str:
    """Why a test fails: the call, or its non-passing checks."""
    if t.status == "skipped":
        return "test skipped" + (f": {t.error}" if t.error else "")
    if t.status != "ok":
        return "call error" + (f": {_short(t.error)}" if t.error else "")
    if t.checks is None:
        return "failed (no per-check results in this summary.json)"
    return ", ".join(c.label() for c in _failing(t)) or "failed"


def _short(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _gate_rate(s: Summary, warn_only: set[str]) -> float | None:
    """Overall pass rate, leaving out the warn-only check types."""
    if not warn_only or not s.by_check_type:
        return s.pass_rate
    rows = [r for name, r in s.by_check_type.items() if name not in warn_only]
    run = sum(r.run for r in rows)
    return sum(r.passed for r in rows) / run if run else None


def _type_rate(r: TypeRow | None) -> float | None:
    return r.passed / r.run if r is not None and r.run else None


def compare(baseline: Summary, new: Summary, warn_only: list[str] | None = None, max_drop: float = 0.0) -> Comparison:
    warn = sorted(set(warn_only or []))
    cmp = Comparison(baseline, new, warn, max_drop, sections={cat: [] for cat, *_ in SECTIONS})
    for test_id, now in new.tests.items():
        before = baseline.tests.get(test_id)
        if before is None:
            cmp.sections[NEW].append(TestChange(test_id, "pass" if now.passed else _why(now)))
        elif before.passed and now.passed:
            cmp.still_passing += 1
        elif before.passed:
            newly = _failing(now)
            warn_only_ok = (now.status == "ok" and now.checks is not None and newly
                            and all(c.type in warn for c in newly))
            cmp.sections[NEEDS_REVIEW if warn_only_ok else REGRESSION].append(TestChange(test_id, _why(now)))
        elif now.passed:
            cmp.sections[FIX].append(TestChange(test_id, "pass"))
        else:
            cmp.sections[STILL_FAILING].append(TestChange(test_id, _why(now)))
    for test_id, before in baseline.tests.items():
        if test_id not in new.tests:
            cmp.sections[REMOVED].append(TestChange(test_id, "pass" if before.passed else "fail"))

    cmp.rates.append(RateRow("overall", baseline.pass_rate, new.pass_rate))
    for name in sorted(set(baseline.by_check_type) | set(new.by_check_type)):
        cmp.rates.append(RateRow(name, _type_rate(baseline.by_check_type.get(name)),
                                 _type_rate(new.by_check_type.get(name)), warn_only=name in warn))
    cmp.gate_old, cmp.gate_new = _gate_rate(baseline, set(warn)), _gate_rate(new, set(warn))

    if baseline.suite and new.suite and baseline.suite != new.suite:
        cmp.notes.append(f"the files are from different suites: {baseline.suite!r} and {new.suite!r}")
    if any(t.checks is None for t in new.tests.values()):
        cmp.notes.append("the new summary.json has no per-check results (written by an older prompt-ci), "
                         "so no regression in it can be marked warn-only")
    return cmp


# --- formatting ------------------------------------------------------------------------------------


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def _pts(change: float | None) -> str:
    if change is None:
        return "n/a"
    pts = change * 100
    return "0.0 pts" if abs(pts) < 0.05 else f"{pts:+.1f} pts"


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def verdict(cmp: Comparison) -> tuple[bool, str]:
    """(ok, text) for the one-line verdict, e.g. (False, '2 regressions, 1 needs review')."""
    parts = []
    if cmp.regressions:
        parts.append(_plural(len(cmp.regressions), "regression"))
    elif cmp.drop_exceeded:  # a regression drops the rate too; say so only when it's the sole reason
        parts.append(f"pass rate dropped {cmp.gate_drop * 100:.1f} pts (max {cmp.max_drop * 100:.1f})")
    if not parts:
        parts.append("No regressions")
    if cmp.sections[NEEDS_REVIEW]:
        parts.append(f"{len(cmp.sections[NEEDS_REVIEW])} need{'s' if len(cmp.sections[NEEDS_REVIEW]) == 1 else ''} review")
    if cmp.sections[FIX]:
        parts.append(_plural(len(cmp.sections[FIX]), "fix", "fixes"))
    return not cmp.failed, ", ".join(parts)


def _gate_text(cmp: Comparison, arrow: str = "->") -> str:
    scope = f"pass rate excluding {', '.join(cmp.warn_only)}" if cmp.warn_only else "overall pass rate"
    if cmp.gate_drop is None:
        return f"Pass-rate gate ({scope}): not applied (no checks ran in one of the runs)"
    result = "FAIL" if cmp.drop_exceeded else "OK"
    return (f"Pass-rate gate ({scope}): {_pct(cmp.gate_old)} {arrow} {_pct(cmp.gate_new)}, "
            f"max drop {cmp.max_drop * 100:.1f} pts: {result}")


def _cost_text(s: Summary) -> str:
    def usd(v: float | None) -> str:
        return "n/a" if v is None else f"${v:.6f}"

    cost = f"cost {usd(s.cost_usd)}"
    if s.target_cost_usd is not None or s.judge_cost_usd is not None:
        cost += f" (target {usd(s.target_cost_usd)}, judge {usd(s.judge_cost_usd)})"
    cached = sum(t.cached for t in s.tests.values())
    text = f"{cost}; {cached}/{len(s.tests)} tests cached"
    if s.judge_calls or s.judge_cached or "llm_judge" in s.by_check_type:
        text += f"; judge: {_plural(s.judge_calls or 0, 'call')}, {s.judge_cached or 0} cached"
    return text


def _counts_text(cmp: Comparison) -> str:
    both = len(cmp.new.tests) - len(cmp.sections[NEW])
    return (f"{len(cmp.baseline.tests)} tests in the baseline, {len(cmp.new.tests)} now "
            f"({both} in both: {cmp.still_passing} still passing)")


def print_comparison(cmp: Comparison, console: Console) -> None:
    ok, text = verdict(cmp)
    console.print(f"[bold {'green' if ok else 'red'}]{escape(text)}[/]", highlight=False)
    console.print(f"[dim]baseline {escape(cmp.baseline.run_id or '?')} -> new {escape(cmp.new.run_id or '?')}; "
                  f"{escape(_counts_text(cmp))}[/dim]", highlight=False)
    for note in cmp.notes:
        console.print(f"[yellow]Note:[/yellow] {escape(note)}", highlight=False)
    for cat, title, _, column in SECTIONS:
        rows = cmp.sections[cat]
        if not rows:
            continue
        style = {REGRESSION: "red", NEEDS_REVIEW: "yellow", FIX: "green"}.get(cat, "")
        table = Table(title=f"{title} ({len(rows)})", title_justify="left", title_style=f"bold {style}".strip())
        table.add_column("test id", no_wrap=True)
        table.add_column(column, overflow="fold", ratio=1)
        for row in rows:
            table.add_row(escape(row.test_id), escape(row.detail))
        console.print(table)

    rates = Table(title="Pass rate", title_justify="left")
    rates.add_column("check type")
    for col in ("baseline", "new", "change"):
        rates.add_column(col, justify="right")
    for r in cmp.rates:
        change = r.change
        style = "red" if change is not None and change < -_EPS else ("green" if change and change > _EPS else "")
        name = "[bold]overall[/bold]" if r is cmp.rates[0] else escape(r.name) + (" [dim](warn-only)[/dim]" if r.warn_only else "")
        rates.add_row(name, _pct(r.old), _pct(r.new), f"[{style}]{_pts(change)}[/]" if style else _pts(change),
                      end_section=r is cmp.rates[0])
    console.print(rates)
    console.print(("[red]" if cmp.drop_exceeded else "[dim]") + escape(_gate_text(cmp)) + "[/]", highlight=False)
    console.print(f"[bold]New run:[/bold] {escape(_cost_text(cmp.new))}", highlight=False)


def _md(text: str) -> str:
    """Make text safe inside a markdown table cell."""
    return (" ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")
            .replace("<", "&lt;").replace(">", "&gt;").replace("`", "'"))


def markdown_report(cmp: Comparison, max_rows: int = MAX_MARKDOWN_ROWS) -> str:
    ok, text = verdict(cmp)
    suite = cmp.new.suite or cmp.baseline.suite
    lines = [f"### {'✅' if ok else '❌'} {text}", "",
             f"prompt-ci compare{f' · suite `{_md(suite)}`' if suite else ''} · {_md(_counts_text(cmp))}", ""]
    lines += [f"> **Note:** {_md(note)}" for note in cmp.notes] + ([""] if cmp.notes else [])
    for cat, _, title, column in SECTIONS:
        rows = cmp.sections[cat]
        if not rows:
            continue
        lines += [f"#### {title} ({len(rows)})", "", f"| Test | {column.capitalize()} |", "|---|---|"]
        lines += [f"| {_md(r.test_id)} | {_md(r.detail)} |" for r in rows[:max_rows]]
        if len(rows) > max_rows:
            lines += ["", f"_…and {len(rows) - max_rows} more not shown._"]
        lines.append("")

    lines += ["#### Pass rate", "", "| Check type | Baseline | New | Change |", "|---|---:|---:|---:|"]
    overall, *types = cmp.rates
    lines.append(f"| **overall** | {_pct(overall.old)} | {_pct(overall.new)} | {_pts(overall.change)} |")
    for r in types[:max_rows]:
        name = _md(r.name) + (" (warn-only)" if r.warn_only else "")
        lines.append(f"| {name} | {_pct(r.old)} | {_pct(r.new)} | {_pts(r.change)} |")
    if len(types) > max_rows:
        lines += ["", f"_…and {len(types) - max_rows} more check types not shown._"]
    lines += ["", _md(_gate_text(cmp, arrow="→")), "", f"**New run:** {_md(_cost_text(cmp.new))}", ""]
    return "\n".join(lines)
