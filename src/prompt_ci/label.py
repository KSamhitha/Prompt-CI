"""Hand labels: a person answers the same yes/no questions the llm_judge answered, blind.

`prompt-ci label RESULTS.jsonl --out LABELS.jsonl` shows every judge check exactly as the judge saw
it (built with `judge.message_parts`, the same code that builds the judge's prompt) and never shows
the judge's answer or reason. Each answer is appended to the labels file right away, so quitting at
any point loses nothing and running the same command again resumes. The labels file never holds the
judge's verdict.

A label belongs to (test id, check name). It is *stale* when the question or what was shown (the
content hash) no longer matches the results file, e.g. after the roast changed; a stale item is
asked again.
"""

import hashlib
import json
import os
import random
import shutil
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prompt_ci.judge import JudgeContext, MessagePart, message_parts

ANSWERS = {"y": "yes", "n": "no", "u": "unsure"}
SKIP = "skip"
DEFAULT_SEED = 11
LABELABLE_TYPES = ("llm_judge",)

# States of an item, given the labels file.
LABELLED, UNSURE, SKIPPED, STALE, LEFT = "labelled", "unsure", "skipped", "stale", "left"
STATES = (LABELLED, UNSURE, SKIPPED, STALE, LEFT)


class LabelError(Exception):
    """A results or labels file that can't be used (exit code 2)."""


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def short_question(question: str, limit: int = 40) -> str:
    """A check name from its question when the check has no `name`: whitespace collapsed, cut short."""
    q = " ".join(question.split())
    return q if len(q) <= limit else q[: limit - 3] + "..."


@dataclass
class Item:
    """One judge check to label: what the judge was shown, and nothing of what it answered."""

    test_id: str
    check: str  # the question's short name: the check's `name`, or its question shortened
    field: str | None  # the check's `field` (what the content is), for the heading
    question: str  # rendered, as the judge got it
    parts: list[MessagePart]
    run_id: str | None
    question_hash: str = ""
    content_hash: str = ""

    def __post_init__(self):
        self.question_hash = short_hash(self.question)
        shown = [[p.tag, p.field, p.text] for p in self.parts if p.tag != "question"]
        self.content_hash = short_hash(json.dumps(shown, ensure_ascii=False))

    @property
    def key(self) -> tuple[str, str]:
        return (self.test_id, self.check)


@dataclass
class Loaded:
    items: list[Item]  # in labelling order
    not_asked: int = 0  # judge checks with no verdict (failed before asking, or not run): nothing to label
    no_request: int = 0  # judge checks from a results file written before judge_request existed


def read_result_rows(path: Path) -> list[dict[str, Any]]:
    """Every result row of a results JSONL, in file order (raises LabelError for a bad file)."""
    if not path.is_file():
        raise LabelError(f"results file not found: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise LabelError(f"can't read results file {path}: {e}") from None
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise LabelError(f"{path.name} line {n} is not JSON ({e.msg}); is this a prompt-ci results file?") from None
        if not isinstance(row, dict) or not isinstance(row.get("test_id"), str) or not isinstance(row.get("checks"), list):
            raise LabelError(f"{path.name} line {n} is not a prompt-ci result (needs test_id and checks)")
        rows.append(row)
    if not rows:
        raise LabelError(f"{path.name} has no results")
    return rows


def read_judge_checks(path: Path, check_type: str = "llm_judge") -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    """(result row, check name, check record) for every `check_type` check in a results JSONL, in
    file order. The name is the check's `name`, or its question shortened; a second check with the
    same name in one test gets " #2". `load_items`, `prompt-ci calibrate` and `rejudge` all key on it."""
    return judge_checks_of(read_result_rows(path), check_type)


def judge_checks_of(rows: list[dict[str, Any]], check_type: str = "llm_judge") -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    """read_judge_checks for rows already read (the tuples hold the rows' own dicts)."""
    out = []
    for row in rows:
        names_seen: dict[str, int] = {}
        for check in row["checks"]:
            if not isinstance(check, dict) or check.get("type") != check_type:
                continue
            params = check.get("params") or {}
            name = params.get("name") or short_question(str(params.get("question", "")))
            names_seen[name] = names_seen.get(name, 0) + 1
            if names_seen[name] > 1:  # two checks with the same name in one test
                name = f"{name} #{names_seen[name]}"
            out.append((row, name, check))
    return out


def load_items(path: Path, *, check_type: str = "llm_judge", only_question: str | None = None,
               seed: int = DEFAULT_SEED) -> Loaded:
    """Every judged check in a results JSONL, grouped by question (groups in name order) and
    shuffled within each group with `seed`, so the order is the same on every run."""
    if check_type not in LABELABLE_TYPES:
        raise LabelError(f"--check-type: {check_type!r} can't be labelled; labelable types: {', '.join(LABELABLE_TYPES)}")
    loaded = Loaded([])
    needle = only_question.lower() if only_question else None
    for row, name, check in read_judge_checks(path, check_type):
        params = check.get("params") or {}
        if not check.get("verdict"):
            loaded.not_asked += 1
            continue
        req = check.get("judge_request")
        if not isinstance(req, dict):
            loaded.no_request += 1
            continue
        question = req.get("question", "")
        if needle and needle not in question.lower() and needle not in name.lower():
            continue
        ctx = JudgeContext(dict(req.get("evidence") or {}), req.get("input"))
        loaded.items.append(Item(row["test_id"], name, params.get("field"), question,
                                 message_parts(question, req.get("content", ""), ctx), row.get("run_id")))
    loaded.items = order_items(loaded.items, seed)
    return loaded


def order_items(items: list[Item], seed: int) -> list[Item]:
    groups: dict[str, list[Item]] = {}
    for it in sorted(items, key=lambda i: i.test_id):
        groups.setdefault(it.check, []).append(it)
    out = []
    for name in sorted(groups):
        group = groups[name]
        random.Random(f"{seed}/{name}").shuffle(group)
        out += group
    return out


# --- the labels file -------------------------------------------------------------------------------


@dataclass
class Labels:
    path: Path
    latest: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)  # last line wins
    bad_lines: int = 0

    @classmethod
    def read(cls, path: Path) -> "Labels":
        labels = cls(path)
        if path.is_dir():
            raise LabelError(f"--out {path} is a folder; give a labels file, e.g. labels.jsonl")
        if not path.exists():
            return labels
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise LabelError(f"can't read labels file {path}: {e}") from None
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                labels.latest[(rec["test_id"], rec["check"])] = rec
            except (json.JSONDecodeError, KeyError, TypeError):
                labels.bad_lines += 1  # e.g. a line cut short by a crash: ignored, never fatal
        return labels

    def state(self, item: Item, *, ignore_question: bool = False) -> str:
        """The item's label state. With `ignore_question` (calibrate --allow-question-change) a
        reworded question doesn't make the label stale; changed content still does."""
        rec = self.latest.get(item.key)
        if rec is None:
            return LEFT
        if rec.get("content_hash") != item.content_hash or \
                (not ignore_question and rec.get("question_hash") != item.question_hash):
            return STALE
        return {"yes": LABELLED, "no": LABELLED, "unsure": UNSURE, SKIP: SKIPPED}.get(rec.get("answer"), LEFT)

    def append(self, item: Item, answer: str, note: str, results_file: str) -> dict[str, Any]:
        """Append one label and flush it to disk. Never holds the judge's verdict."""
        rec = {"test_id": item.test_id, "check": item.check, "question": item.question,
               "question_hash": item.question_hash, "content_hash": item.content_hash, "answer": answer,
               "note": note, "labelled_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "results_file": results_file, "run_id": item.run_id}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # If an earlier write was cut off mid-line, start on a fresh line so this one stays readable.
        needs_newline = False
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as f:
                f.seek(-1, os.SEEK_END)
                needs_newline = f.read(1) != b"\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(("\n" if needs_newline else "") + json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.latest[item.key] = rec
        return rec

    def orphans(self, items: list[Item]) -> int:
        """Labels for checks that aren't in this results file (or not in this --only-question)."""
        keys = {i.key for i in items}
        return sum(k not in keys for k in self.latest)


# --- status ----------------------------------------------------------------------------------------


def status_counts(items: list[Item], labels: Labels) -> dict[str, dict[str, int]]:
    """Per check name (in labelling order), then "all": how many items are in each state."""
    out: dict[str, dict[str, int]] = {}
    total = dict.fromkeys(STATES, 0) | {"total": 0}
    for it in items:
        row = out.setdefault(it.check, dict.fromkeys(STATES, 0) | {"total": 0})
        state = labels.state(it)
        for r in (row, total):
            r[state] += 1
            r["total"] += 1
    out["all"] = total
    return out


def format_status(loaded: Loaded, labels: Labels, results: Path) -> list[str]:
    counts = status_counts(loaded.items, labels)
    width = max([len(n) for n in counts] + [len("question")])
    cols = ("labelled", "unsure", "skipped", "stale", "left", "total")
    head = "question".ljust(width) + "".join(f"  {c:>8}" for c in cols)
    lines = [f"Labels in {labels.path.name} for {results.name}", head, "-" * len(head)]
    for name, row in counts.items():
        if name == "all":
            lines.append("-" * len(head))
        lines.append(name.ljust(width) + "".join(f"  {row[c]:>8}" for c in cols))
    lines += notes(loaded, labels)
    return lines


def notes(loaded: Loaded, labels: Labels) -> list[str]:
    out = []
    stale = sum(labels.state(i) == STALE for i in loaded.items)
    if stale:
        out.append(f"{_n(stale, 'label')} stale: the question or the content changed since; asked again.")
    if orphans := labels.orphans(loaded.items):
        out.append(f"{_n(orphans, 'label')} in {labels.path.name} not in this results file (or this --only-question).")
    if loaded.no_request:
        out.append(f"{_n(loaded.no_request, 'judge check')} can't be shown: the results file predates judge_request. "
                   "Re-run the suite (cached runs cost $0) and label the new results file.")
    if loaded.not_asked:
        out.append(f"{_n(loaded.not_asked, 'judge check')} never reached the judge (failed early or not run): nothing to label.")
    if labels.bad_lines:
        out.append(f"{_n(labels.bad_lines, 'unreadable line')} in {labels.path.name} ignored.")
    return out


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# --- terminal I/O ----------------------------------------------------------------------------------


def printable(text: str, encoding: str | None) -> str:
    """Text the console can print: characters its encoding lacks (e.g. emoji on cp1252) are replaced."""
    enc = encoding or "utf-8"
    try:
        return text.encode(enc, errors="replace").decode(enc, errors="replace")
    except LookupError:
        return text.encode("ascii", errors="replace").decode("ascii")


@dataclass
class IO:
    write: Callable[[str], None]
    read_key: Callable[[], str]
    read_line: Callable[[], str]
    width: int = 100
    height: int = 30


def read_key() -> str:
    """One keypress, without Enter. When stdin isn't a console (piped input, tests), one character."""
    if not sys.stdin.isatty():
        ch = sys.stdin.read(1)
        if not ch:
            raise EOFError
        return ch
    if os.name == "nt":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # arrow and function keys come as two characters
            msvcrt.getwch()
            return ""
        return ch
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def console_io() -> IO:
    def write(text: str) -> None:
        sys.stdout.write(printable(text, sys.stdout.encoding))
        sys.stdout.flush()

    size = shutil.get_terminal_size((100, 30))
    return IO(write, read_key, input, width=max(40, size.columns - 1), height=max(10, size.lines))


def wrap(text: str, width: int) -> list[str]:
    """Wrap each line to width, keeping the text's own line breaks and blank lines."""
    out = []
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if len(line) <= width:
            out.append(line)
        else:
            # drop_whitespace trims at the wrap points only; the line's own indentation is kept.
            out += textwrap.wrap(line, width, replace_whitespace=False, break_long_words=True,
                                 break_on_hyphens=False) or [""]
    return out


_HEADINGS = {"input": "INPUT (the test's input)", "content": "CONTENT", "question": "QUESTION"}


def screen_lines(item: Item, position: str, width: int, note: str = "") -> list[str]:
    """What the person sees for one item: the parts the judge got, in the judge's order."""
    rule = "=" * min(width, 72)
    lines = [rule, f"{position}  test: {item.test_id}"]
    if note:
        lines.append(note)
    for p in item.parts:
        if p.tag == "evidence":
            heading = f"EVIDENCE [{p.field}]"
        elif p.tag == "content" and item.field:
            heading = f"CONTENT [{item.field}]"
        else:
            heading = _HEADINGS.get(p.tag, p.tag.upper())
        lines += ["", f"--- {heading} ---"] + wrap(p.text, width)
    lines.append("-" * min(width, 72))
    return lines


PROMPT = "[y]es [n]o [u]nsure [s]kip [b]ack [q]uit > "


class Quit(Exception):
    pass


class Session:
    """The interactive loop. Every answer is appended to the labels file before the next item."""

    def __init__(self, loaded: Loaded, labels: Labels, results: Path, io: IO):
        self.loaded, self.labels, self.results, self.io = loaded, labels, results, io
        # Position of each item within its question group, for "[name 12/48]".
        index: dict[tuple[str, str], int] = {}
        sizes: dict[str, int] = {}
        for it in loaded.items:
            sizes[it.check] = sizes.get(it.check, 0) + 1
            index[it.key] = sizes[it.check]
        self.group_pos = {k: (i, sizes[k[1]]) for k, i in index.items()}
        todo = [i for i in loaded.items if labels.state(i) in (LEFT, STALE)]
        skipped = [i for i in loaded.items if labels.state(i) == SKIPPED]
        self.queue = todo + skipped  # where I left off first; earlier skips come back at the end
        self.answered = 0
        self.skipped_now = 0

    def say(self, text: str = "") -> None:
        self.io.write(text + "\n")

    def key(self) -> str:
        try:
            k = self.io.read_key()
        except (EOFError, KeyboardInterrupt, StopIteration):
            raise Quit from None
        if k in ("\x03", "\x04", "\x1a"):  # Ctrl+C, Ctrl+D, Ctrl+Z
            raise Quit
        return k.lower()

    def show(self, item: Item) -> None:
        i, n = self.group_pos[item.key]
        state = self.labels.state(item)
        note = ""
        if state == STALE:
            note = "(relabel: the question or content changed since your last label)"
        elif state in (LABELLED, UNSURE, SKIPPED):
            rec = self.labels.latest[item.key]
            note = f"(your answer so far: {rec['answer']}" + (f"; note: {rec['note']}" if rec.get("note") else "") + ")"
        lines = screen_lines(item, f"[{item.check} {i}/{n}]", self.io.width, note)
        page = max(5, self.io.height - 2)
        while len(lines) > page:
            self.io.write("\n".join(lines[:page]) + "\n")
            lines = lines[page:]
            self.io.write("-- more: press any key --")
            self.key()
            self.say()
        self.io.write("\n".join(lines) + "\n")

    def run(self) -> None:
        total = len(self.loaded.items)
        left = len(self.queue)
        self.say(f"{self.results.name}: {_n(total, 'judge check')} to label, {left} still to do. "
                 f"Labels go to {self.labels.path} (saved after every answer).")
        for line in notes(self.loaded, self.labels):
            self.say(line)
        pos = 0
        try:
            while pos < len(self.queue):
                item = self.queue[pos]
                self.show(item)
                while True:
                    self.io.write(PROMPT)
                    k = self.key()
                    while k.isspace() or k in ("", "﻿"):  # Enter, space, arrow keys, a piped BOM
                        k = self.key()
                    self.say(k if k.isprintable() else "")
                    if k == "q":
                        raise Quit
                    if k == "b":
                        if pos == 0:
                            self.say("Nothing to go back to.")
                            continue
                        pos -= 1
                        break
                    if k == "s":
                        self.labels.append(item, SKIP, "", self.results.name)
                        self.skipped_now += 1
                        pos += 1
                        break
                    if k in ANSWERS:
                        self.io.write("note (Enter to skip): ")
                        try:
                            note = " ".join(self.io.read_line().split())
                        except (EOFError, KeyboardInterrupt, StopIteration):
                            note = ""
                        self.labels.append(item, ANSWERS[k], note, self.results.name)
                        self.answered += 1
                        pos += 1
                        break
                    self.say("Keys: y yes, n no, u unsure, s skip, b back, q quit.")
            self.say()
            done = sum(self.labels.state(i) in (LABELLED, UNSURE) for i in self.loaded.items)
            self.say(f"Done: {done}/{total} labelled ({_n(self.answered, 'answer')} this session).")
            still_skipped = sum(self.labels.state(i) == SKIPPED for i in self.loaded.items)
            if still_skipped:
                self.say(f"{still_skipped} skipped; run the same command again to label them.")
        except Quit:
            self.say()
            self.say(f"Saved ({_n(self.answered, 'answer')} this session). Run the same command again to resume.")
