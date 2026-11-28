"""`prompt-ci calibrate`: how often does the llm_judge agree with my hand labels?

Labels (from `prompt-ci label`) are matched to judge checks by (test id, check name), the same keys
and hashes `label` uses. A label whose question hash or content hash no longer matches is stale: it
is counted, never used. With --allow-question-change only the content hash must match (my labels
answer my own rules, not the judge's wording); labels used despite a reworded question are counted
per question and reported in a note. The judge's ANSWER (yes/no) is compared with mine, not pass/fail (which
also depends on `expect`).

Each judged check falls in exactly one bucket, tried in this order: unlabelled, stale, skipped,
unsure, judge error (the judge gave no yes/no), compared. Only "compared" items count towards
agreement, Cohen's kappa and the 2x2 table; the others are counted and reported.

With a handful of labels a percentage is easy to over-read, so agreement also gets a Wilson 95%
confidence interval. Kappa is "n/a" when it can't be computed (no items, or both raters used one
answer only, so chance agreement is 1).
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prompt_ci.compare import _md
from prompt_ci.label import (LABELLED, LEFT, SKIPPED, STALE, UNSURE, Item, LabelError, Labels, load_items,
                             printable, read_judge_checks)

Z_95 = 1.959963984540054
CONTENT_CHARS = 300
OVERALL = "overall"
BUCKETS = ("compared", "unsure", "skipped", "stale", "judge_errors", "unlabelled")


class CalibrateError(Exception):
    """A results or labels file that can't be used (exit code 2)."""


# --- statistics ------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for k successes out of n (None when n is 0)."""
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def cohen_kappa(yy: int, yn: int, ny: int, nn: int) -> float | None:
    """Cohen's kappa for a 2x2 table (judge answer first, mine second: yn = judge yes, me no).
    None when there are no items or chance agreement is 1 (both raters gave one answer only)."""
    n = yy + yn + ny + nn
    if n == 0:
        return None
    observed = (yy + nn) / n
    judge_yes, me_yes = (yy + yn) / n, (yy + ny) / n
    expected = judge_yes * me_yes + (1 - judge_yes) * (1 - me_yes)
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)


@dataclass
class Stats:
    yy: int = 0  # judge yes, me yes
    yn: int = 0  # judge yes, me no
    ny: int = 0  # judge no, me yes
    nn: int = 0  # judge no, me no
    unsure: int = 0
    skipped: int = 0
    stale: int = 0
    judge_errors: int = 0
    unlabelled: int = 0

    @property
    def compared(self) -> int:
        return self.yy + self.yn + self.ny + self.nn

    @property
    def agree(self) -> int:
        return self.yy + self.nn

    @property
    def agreement(self) -> float | None:
        return self.agree / self.compared if self.compared else None

    @property
    def ci(self) -> tuple[float, float] | None:
        return wilson(self.agree, self.compared)

    @property
    def kappa(self) -> float | None:
        return cohen_kappa(self.yy, self.yn, self.ny, self.nn)

    @property
    def total(self) -> int:
        return self.compared + self.unsure + self.skipped + self.stale + self.judge_errors + self.unlabelled

    def add(self, bucket: str, judge: str | None = None, me: str | None = None) -> None:
        if bucket == "compared":
            cell = ("y" if judge == "yes" else "n") + ("y" if me == "yes" else "n")
            setattr(self, cell, getattr(self, cell) + 1)
        else:
            setattr(self, bucket, getattr(self, bucket) + 1)

    def to_json(self) -> dict[str, Any]:
        ci = self.ci
        return {"compared": self.compared, "agree": self.agree, "agreement": self.agreement,
                "ci95": list(ci) if ci else None, "kappa": self.kappa,
                "confusion": {"judge_yes_me_yes": self.yy, "judge_yes_me_no": self.yn,
                              "judge_no_me_yes": self.ny, "judge_no_me_no": self.nn},
                "unsure": self.unsure, "skipped": self.skipped, "stale": self.stale,
                "judge_errors": self.judge_errors, "unlabelled": self.unlabelled, "total": self.total}


# --- matching --------------------------------------------------------------------------------------


@dataclass
class Case:
    """One item shown in the report: a disagreement or an unsure label."""

    test_id: str
    check: str
    question: str
    judge_answer: str | None
    judge_reason: str
    my_answer: str
    note: str
    content_start: str

    def to_json(self) -> dict[str, Any]:
        return {"test_id": self.test_id, "check": self.check, "question": self.question,
                "judge_answer": self.judge_answer, "judge_reason": self.judge_reason,
                "my_answer": self.my_answer, "note": self.note, "content_start": self.content_start}


@dataclass
class Calibration:
    results_name: str
    labels_name: str
    questions: dict[str, Stats] = field(default_factory=dict)  # by check name, sorted
    overall: Stats = field(default_factory=Stats)
    disagreements: list[Case] = field(default_factory=list)
    unsure: list[Case] = field(default_factory=list)
    orphans: list[tuple[str, str]] = field(default_factory=list)  # labels for checks not in the results file
    no_request: int = 0
    not_asked: int = 0
    bad_lines: int = 0
    allow_question_change: bool = False
    question_changed: dict[str, int] = field(default_factory=dict)  # by check name: labels used despite a reworded question

    def notes(self) -> list[str]:
        out = []
        for name, n in self.question_changed.items():
            out.append(f"{name}: question changed since labelling: {_n(n, 'label')} used (--allow-question-change)")
        if self.orphans:
            tests = sorted({t for t, _ in self.orphans})
            shown = ", ".join(tests[:10]) + (f", ... ({len(tests) - 10} more)" if len(tests) > 10 else "")
            note = f"{_n(len(self.orphans), 'label')} for checks not in {self.results_name} (not used): {shown}"
            if self.allow_question_change:
                note += (". A check without a `name` is keyed by its question: give it a `name` so its labels"
                         " survive rewording.")
            out.append(note)
        if self.no_request:
            out.append(f"{_n(self.no_request, 'judge check')} can't be matched: the results file predates "
                       "judge_request. Re-run the suite (cached runs cost $0).")
        if self.not_asked:
            out.append(f"{_n(self.not_asked, 'judge check')} never reached the judge (failed early or not run).")
        if self.bad_lines:
            out.append(f"{_n(self.bad_lines, 'unreadable line')} in {self.labels_name} ignored.")
        return out

    def to_json(self) -> dict[str, Any]:
        return {"results_file": self.results_name, "labels_file": self.labels_name,
                "overall": self.overall.to_json(),
                "questions": {name: s.to_json() for name, s in self.questions.items()},
                "disagreements": [c.to_json() for c in self.disagreements],
                "unsure": [c.to_json() for c in self.unsure],
                "labels_not_in_results": [{"test_id": t, "check": c} for t, c in self.orphans],
                "judge_checks_without_request": self.no_request,
                "judge_checks_not_asked": self.not_asked,
                "unreadable_label_lines": self.bad_lines,
                "allow_question_change": self.allow_question_change,
                "question_changed": dict(self.question_changed)}


def content_start(item: Item, limit: int = CONTENT_CHARS) -> str:
    text = " ".join(" ".join(p.text for p in item.parts if p.tag == "content").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def calibrate(results: Path, labels_path: Path, *, allow_question_change: bool = False) -> Calibration:
    try:
        loaded = load_items(results)  # same items, keys and hashes as `prompt-ci label`
        verdicts = {(row["test_id"], name): check.get("verdict")
                    for row, name, check in read_judge_checks(results)}
        if not labels_path.is_file():
            raise LabelError(f"labels file not found: {labels_path}")
        labels = Labels.read(labels_path)
    except LabelError as e:
        raise CalibrateError(str(e)) from None
    if not labels.latest:
        raise CalibrateError(f"{labels_path.name} has no labels; is this a file from prompt-ci label?")

    cal = Calibration(results.name, labels_path.name, no_request=loaded.no_request, not_asked=loaded.not_asked,
                      bad_lines=labels.bad_lines, allow_question_change=allow_question_change)
    keys = {it.key for it in loaded.items}
    cal.orphans = sorted(k for k in labels.latest if k not in keys)
    for name in sorted({it.check for it in loaded.items}):
        cal.questions[name] = Stats()

    for it in sorted(loaded.items, key=lambda i: (i.check, i.test_id)):
        verdict = verdicts.get(it.key) or {}
        judge = verdict.get("answer")
        state = labels.state(it, ignore_question=allow_question_change)
        rec = labels.latest.get(it.key) or {}
        if state not in (LEFT, STALE) and rec.get("question_hash") != it.question_hash:  # only with the flag
            cal.question_changed[it.check] = cal.question_changed.get(it.check, 0) + 1
        bucket = {LEFT: "unlabelled", STALE: "stale", SKIPPED: "skipped", UNSURE: "unsure"}.get(state)
        if bucket is None:  # LABELLED: a yes or no from me
            bucket = "compared" if judge in ("yes", "no") else "judge_errors"
        for stats in (cal.questions[it.check], cal.overall):
            stats.add(bucket, judge, rec.get("answer"))
        if bucket == "unsure" or (bucket == "compared" and judge != rec.get("answer")):
            reason = str(verdict.get("reason") or verdict.get("error") or "")
            case = Case(it.test_id, it.check, it.question, judge if judge in ("yes", "no") else None, reason,
                        rec.get("answer", ""), rec.get("note") or "", content_start(it))
            (cal.unsure if bucket == "unsure" else cal.disagreements).append(case)
    return cal


# --- formatting ------------------------------------------------------------------------------------


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.0%}"


def _ci(ci: tuple[float, float] | None) -> str:
    return "n/a" if ci is None else f"{ci[0]:.0%}-{ci[1]:.0%}"


def _kappa(k: float | None) -> str:
    return "n/a" if k is None else f"{k:.2f}"


def headline(cal: Calibration) -> str:
    s = cal.overall
    if not s.compared:
        return "No labels to compare yet (0 judge checks with both a yes/no label and a judge answer)"
    return (f"Judge agrees with you on {s.agree}/{s.compared} ({_pct(s.agreement)}; 95% CI {_ci(s.ci)}), "
            f"kappa {_kappa(s.kappa)}")


def counts_line(cal: Calibration) -> str:
    s = cal.overall
    return (f"{cal.results_name} vs {cal.labels_name}: {_n(s.total, 'judge check')}; {s.compared} compared, "
            f"{s.unsure} unsure, {s.skipped} skipped, {s.stale} stale, {_n(s.judge_errors, 'judge error')}, "
            f"{s.unlabelled} unlabelled")


AGREEMENT_COLUMNS = ("compared", "agree", "agreement", "95% CI", "kappa")
LEFT_OUT_COLUMNS = ("unsure", "skipped", "stale", "judge errors", "unlabelled")


def _agreement_cells(s: Stats) -> list[str]:
    return [str(s.compared), str(s.agree), _pct(s.agreement), _ci(s.ci), _kappa(s.kappa)]


def _left_out_cells(s: Stats) -> list[str]:
    return [str(s.unsure), str(s.skipped), str(s.stale), str(s.judge_errors), str(s.unlabelled)]


TABLES = (("Agreement by question (judge answer vs yours)", "Agreement by question", AGREEMENT_COLUMNS, _agreement_cells),
          ("Not compared", "Not compared", LEFT_OUT_COLUMNS, _left_out_cells))


def _rows(cal: Calibration) -> list[tuple[str, Stats]]:
    return list(cal.questions.items()) + [(OVERALL, cal.overall)]


def print_calibration(cal: Calibration, console: Console) -> None:
    def safe(text: str) -> str:  # the content may hold characters a cp1252 console can't print
        return escape(printable(text, console.encoding))

    ok = cal.overall.compared > 0
    console.print(f"[bold]{safe(headline(cal))}[/bold]" if ok else f"[yellow]{safe(headline(cal))}[/yellow]",
                  highlight=False)
    console.print(f"[dim]{safe(counts_line(cal))}[/dim]", highlight=False)
    for note in cal.notes():
        console.print(f"[yellow]Note:[/yellow] {safe(note)}", highlight=False)

    rows = _rows(cal)
    for title, _, columns, cells in TABLES:
        table = Table(title=title, title_justify="left")
        table.add_column("question", overflow="fold", min_width=12)
        for col in columns:
            table.add_column(col, justify="right", no_wrap=True)
        for i, (name, s) in enumerate(rows):
            label = "[bold]overall[/bold]" if name == OVERALL else safe(name)
            table.add_row(label, *cells(s), end_section=i == len(rows) - 2)  # a line above overall
        console.print(table)

    for name, s in rows:
        if len(rows) == 2 and name != OVERALL:
            continue  # one question: its table is the overall table
        t = Table(title=f"Confusion: {'overall' if name == OVERALL else name}", title_justify="left")
        t.add_column("")
        t.add_column("you: yes", justify="right")
        t.add_column("you: no", justify="right")
        t.add_row("judge: yes", str(s.yy), str(s.yn))
        t.add_row("judge: no", str(s.ny), str(s.nn))
        console.print(t)

    for title, cases in (("Disagreements", cal.disagreements), ("Unsure", cal.unsure)):
        if not cases:
            continue
        console.print(f"[bold]{title} ({len(cases)})[/bold]", highlight=False)
        for c in cases:
            console.print(f"[bold]{safe(c.test_id)}[/bold] [dim]{safe(f'[{c.check}]')}[/dim]", highlight=False)
            console.print(f"  question: {safe(c.question)}", highlight=False)
            console.print(f"  judge:    {safe(c.judge_answer or 'error')}" + (f" - {safe(c.judge_reason)}" if c.judge_reason else ""),
                          highlight=False)
            console.print(f"  you:      {safe(c.my_answer)}" + (f" - {safe(c.note)}" if c.note else ""), highlight=False)
            console.print(f"  content:  {safe(c.content_start)}", highlight=False)


def markdown_report(cal: Calibration) -> str:
    lines = [f"### {_md(headline(cal))}", "", _md(counts_line(cal)), ""]
    lines += [f"> **Note:** {_md(note)}" for note in cal.notes()] + ([""] if cal.notes() else [])
    rows = _rows(cal)
    for _, title, columns, cells in TABLES:
        lines += [f"#### {title}", "", "| Question | " + " | ".join(c[0].upper() + c[1:] for c in columns) + " |",
                  "|---|" + "---:|" * len(columns)]
        for name, s in rows:
            label = "**overall**" if name == OVERALL else _md(name)
            lines.append(f"| {label} | " + " | ".join(cells(s)) + " |")
        lines.append("")
    for name, s in rows:
        if len(rows) == 2 and name != OVERALL:
            continue
        lines += [f"#### Confusion: {_md(name)}", "", "| | You: yes | You: no |", "|---|---:|---:|",
                  f"| **Judge: yes** | {s.yy} | {s.yn} |", f"| **Judge: no** | {s.ny} | {s.nn} |", ""]
    for title, cases in (("Disagreements", cal.disagreements), ("Unsure", cal.unsure)):
        lines += [f"#### {title} ({len(cases)})", ""]
        if not cases:
            lines += ["None.", ""]
        for c in cases:
            judge = f"**{c.judge_answer or 'error'}**" + (f": {_md(c.judge_reason)}" if c.judge_reason else "")
            me = f"**{_md(c.my_answer)}**" + (f": {_md(c.note)}" if c.note else "")
            lines += [f"- **{_md(c.test_id)}** ({_md(c.check)}): {_md(c.question)}",
                      f"  - Judge: {judge}", f"  - You: {me}", f"  - Content: {_md(c.content_start)}", ""]
    return "\n".join(lines)


def write_json(cal: Calibration, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
