"""prompt-ci label: blind hand labels for judge checks. Keypresses are simulated; no console, no network."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompt_ci.cli import app
from prompt_ci.label import IO, Labels, Session, load_items, printable, status_counts, wrap

REASON = "JUDGE-REASON-zebra: the roast mocks the code only."
runner = CliRunner()


def judge_check(question, content, *, name=None, field="roast", evidence=None, input=None, answer="no",
                reason=REASON, status="pass"):
    params = {"question": question, "expect": "no"}
    if name:
        params["name"] = name
    if field:
        params["field"] = field
    return {"type": "llm_judge", "params": params, "status": status, "passed": status == "pass",
            "detail": f"{answer} (expected no): {reason}",
            "verdict": {"question": question, "answer": answer, "reason": reason, "model": "claude-haiku-5-5",
                        "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0001, "latency_ms": 300,
                        "cached": False, "error": None},
            "judge_request": {"question": question, "content": content, "evidence": evidence or {}, "input": input}}


def row(test_id, *checks, run_id="RUN1"):
    return {"run_id": run_id, "suite": "s", "test_id": test_id, "status": "ok", "output": {"roast": "x"},
            "checks": [{"type": "max_words", "params": {"n": 5}, "status": "pass", "passed": True, "detail": "ok"},
                       *checks]}


def standard_rows(**kw):
    """Three tests, two questions each: 'insults_person' and 'contradicts'."""
    rows = []
    for t in ("alpha", "beta", "gamma"):
        rows.append(row(t,
                        judge_check("Does it insult the person?", f"roast of {t}", name="insults_person", **kw),
                        judge_check("Does it contradict the issues?", f"roast of {t}", name="contradicts",
                                    evidence={"issues": [{"line": 3, "rule": "S307"}]}, input=f"code of {t}", **kw)))
    return rows


def write_results(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


class FakeIO:
    def __init__(self, keys="", notes=(), width=100, height=1000):
        self.keys, self.notes, self.out = list(keys), list(notes), []
        self.io = IO(self.out.append, self._key, self._line, width=width, height=height)

    def _key(self):
        if not self.keys:
            raise EOFError
        return self.keys.pop(0)

    def _line(self):
        return self.notes.pop(0) if self.notes else ""

    @property
    def text(self):
        return "".join(self.out)


def session(results, out, keys="", notes=(), **io_kw):
    fake = FakeIO(keys, notes, **io_kw)
    Session(load_items(results), Labels.read(out), results, fake.io).run()
    return fake


def label_lines(out: Path):
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def results(tmp_path):
    return write_results(tmp_path / "results.jsonl", standard_rows())


# --- blind -----------------------------------------------------------------------------------------


def test_shows_what_the_judge_saw_and_never_the_verdict(tmp_path, results):
    fake = session(results, tmp_path / "labels.jsonl", keys="yyyyyy")
    text = fake.text
    for t in ("alpha", "beta", "gamma"):
        assert f"roast of {t}" in text and f"code of {t}" in text
    assert "Does it insult the person?" in text and '"rule": "S307"' in text
    assert "EVIDENCE [issues]" in text and "CONTENT [roast]" in text and "INPUT" in text
    assert "JUDGE-REASON" not in text and "zebra" not in text and "expected" not in text


def test_output_is_identical_whatever_the_judge_answered(tmp_path):
    a = write_results(tmp_path / "a.jsonl", standard_rows(answer="no", reason="Nope.", status="pass"))
    b = write_results(tmp_path / "b.jsonl", standard_rows(answer="yes", reason="Yes it does.", status="fail"))
    out_a = session(a, tmp_path / "la.jsonl", keys="ynuyns").text.replace("a.jsonl", "X").replace("la.jsonl", "Y")
    out_b = session(b, tmp_path / "lb.jsonl", keys="ynuyns").text.replace("b.jsonl", "X").replace("lb.jsonl", "Y")
    assert out_a == out_b


def test_items_are_built_with_the_judges_own_message_parts(results):
    from prompt_ci.judge import JudgeContext, message_parts

    item = next(i for i in load_items(results).items if i.check == "contradicts")
    req = json.loads(results.read_text(encoding="utf-8").splitlines()[0])["checks"][2]["judge_request"]
    if item.test_id == "alpha":
        assert item.parts == message_parts(req["question"], req["content"], JudgeContext(req["evidence"], req["input"]))
    assert [p.tag for p in item.parts] == ["input", "evidence", "content", "question"]


def test_labels_file_never_contains_the_verdict(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    session(results, out, keys="ynusyy", notes=["funny but fine", "", ""])
    text = out.read_text(encoding="utf-8")
    assert "JUDGE-REASON" not in text and "verdict" not in text and "expect" not in text
    for rec in label_lines(out):
        assert set(rec) == {"test_id", "check", "question", "question_hash", "content_hash", "answer", "note",
                            "labelled_at", "results_file", "run_id"}
        assert rec["results_file"] == "results.jsonl" and rec["run_id"] == "RUN1"
    assert [r["answer"] for r in label_lines(out)] == ["yes", "no", "unsure", "skip", "yes", "yes"]
    assert label_lines(out)[0]["note"] == "funny but fine"


# --- order -----------------------------------------------------------------------------------------


def test_seeded_order_is_stable_grouped_and_independent_of_file_order(tmp_path):
    rows = [row(f"t{i:02}", judge_check("Q1?", f"c{i}", name="q1"), judge_check("Q2?", f"c{i}", name="q2"))
            for i in range(12)]
    a = write_results(tmp_path / "a.jsonl", rows)
    b = write_results(tmp_path / "b.jsonl", list(reversed(rows)))
    order = lambda p, seed=11: [i.key for i in load_items(p, seed=seed).items]  # noqa: E731
    assert order(a) == order(a) == order(b)
    names = [k[1] for k in order(a)]
    assert names == ["q1"] * 12 + ["q2"] * 12  # grouped by question
    assert [k[0] for k in order(a)][:12] != sorted(k[0] for k in order(a)[:12])  # shuffled within the group
    assert order(a, seed=12) != order(a)


def test_only_question_filters_by_text_or_name(results):
    assert {i.check for i in load_items(results, only_question="INSULT").items} == {"insults_person"}
    assert {i.check for i in load_items(results, only_question="contradicts").items} == {"contradicts"}


def test_progress_shows_position_in_the_question_group(tmp_path, results):
    text = session(results, tmp_path / "l.jsonl", keys="yyyy").text
    assert "[contradicts 1/3]" in text and "[contradicts 3/3]" in text and "[insults_person 1/3]" in text


# --- resume, back, skip ----------------------------------------------------------------------------


def test_quit_saves_and_rerun_resumes_where_i_left_off(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    first = session(results, out, keys="yn" + "q")
    assert "Saved (2 answers this session)" in first.text
    order = [i.key for i in load_items(results).items]
    assert [(r["test_id"], r["check"]) for r in label_lines(out)] == order[:2]

    second = session(results, out, keys="y")  # then EOF: quits
    # order[0:3] are the "contradicts" group: the two labelled ones are not shown again.
    assert "[contradicts 1/3]" not in second.text and "[contradicts 2/3]" not in second.text
    assert f"[contradicts 3/3]  test: {order[2][0]}" in second.text and "4 still to do" in second.text
    assert [(r["test_id"], r["check"]) for r in label_lines(out)] == order[:3]


def test_back_relabels_the_previous_item(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    fake = session(results, out, keys="y" + "b" + "n" + "q")
    order = [i.key for i in load_items(results).items]
    recs = label_lines(out)
    assert [(r["test_id"], r["check"], r["answer"]) for r in recs] == [(*order[0], "yes"), (*order[0], "no")]
    assert "(your answer so far: yes)" in fake.text
    assert Labels.read(out).latest[order[0]]["answer"] == "no"  # the last line wins


def test_back_at_the_first_item_says_so(tmp_path, results):
    fake = session(results, tmp_path / "l.jsonl", keys="bq")
    assert "Nothing to go back to." in fake.text


def test_skipped_items_come_back_at_the_end_next_time(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    order = [i.key for i in load_items(results).items]
    session(results, out, keys="s" + "q")
    loaded, labels = load_items(results), Labels.read(out)
    s = Session(loaded, labels, results, FakeIO().io)
    assert [i.key for i in s.queue] == order[1:] + order[:1]
    assert status_counts(loaded.items, labels)["all"]["skipped"] == 1


def test_unknown_key_shows_help(tmp_path, results):
    assert "Keys: y yes, n no" in session(results, tmp_path / "l.jsonl", keys="xq").text


# --- stale -----------------------------------------------------------------------------------------


def test_changed_content_makes_a_label_stale_and_it_is_asked_again(tmp_path):
    results = write_results(tmp_path / "r.jsonl", standard_rows())
    out = tmp_path / "labels.jsonl"
    session(results, out, keys="yyyyyy")
    assert status_counts(load_items(results).items, Labels.read(out))["all"]["labelled"] == 6

    rows = standard_rows()
    rows[1]["checks"][1]["judge_request"]["content"] = "a different roast of beta"  # beta, insults_person
    write_results(results, rows)
    loaded, labels = load_items(results), Labels.read(out)
    counts = status_counts(loaded.items, labels)
    assert counts["insults_person"]["stale"] == 1 and counts["all"]["labelled"] == 5
    fake = session(results, out, keys="n")
    assert "a different roast of beta" in fake.text and "relabel" in fake.text
    assert status_counts(load_items(results).items, Labels.read(out))["all"] == {
        "labelled": 6, "unsure": 0, "skipped": 0, "stale": 0, "left": 0, "total": 6}


def test_changed_question_makes_a_label_stale(tmp_path):
    results = write_results(tmp_path / "r.jsonl", standard_rows())
    out = tmp_path / "labels.jsonl"
    session(results, out, keys="yyyyyy")
    rows = standard_rows()
    rows[0]["checks"][2]["judge_request"]["question"] = "Does it contradict any issue?"
    write_results(results, rows)
    assert status_counts(load_items(results).items, Labels.read(out))["contradicts"]["stale"] == 1


# --- status ----------------------------------------------------------------------------------------


def test_status_counts_and_cli(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    order = [i.key for i in load_items(results).items]  # contradicts x3, then insults_person x3
    session(results, out, keys="yus" + "n" + "q")  # contradicts: yes, unsure, skip; insults: no
    counts = status_counts(load_items(results).items, Labels.read(out))
    assert counts["contradicts"] == {"labelled": 1, "unsure": 1, "skipped": 1, "stale": 0, "left": 0, "total": 3}
    assert counts["insults_person"] == {"labelled": 1, "unsure": 0, "skipped": 0, "stale": 0, "left": 2, "total": 3}
    assert counts["all"]["total"] == 6 and order[3][1] == "insults_person"

    res = runner.invoke(app, ["label", "--status", str(results), "--out", str(out)])
    assert res.exit_code == 0, res.output
    lines = res.output.splitlines()
    assert any(l.split() == ["contradicts", "1", "1", "1", "0", "0", "3"] for l in lines), res.output
    assert any(l.split() == ["insults_person", "1", "0", "0", "0", "2", "3"] for l in lines)
    assert any(l.split() == ["all", "2", "1", "1", "0", "2", "6"] for l in lines)
    assert res.output.isascii()


def test_status_notes_old_files_and_checks_that_never_reached_the_judge(tmp_path):
    old = judge_check("Q?", "c", name="q")
    del old["judge_request"]
    early = judge_check("Q?", "c", name="q", status="fail")
    early["verdict"] = None
    results = write_results(tmp_path / "r.jsonl", [row("a", old), row("b", early)])
    res = runner.invoke(app, ["label", "--status", str(results), "--out", str(tmp_path / "l.jsonl")])
    assert res.exit_code == 0
    assert "1 judge check can't be shown" in res.output and "Re-run the suite" in res.output
    assert "never reached the judge" in res.output


def test_labels_for_checks_not_in_the_results_file_are_reported(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    session(results, out, keys="y")
    other = write_results(tmp_path / "other.jsonl", [row("zeta", judge_check("Q?", "c", name="q"))])
    res = runner.invoke(app, ["label", "--status", str(other), "--out", str(out)])
    assert "1 label in labels.jsonl not in this results file" in res.output


# --- CLI, files, errors ----------------------------------------------------------------------------


def test_cli_labels_with_simulated_keys_and_resumes(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    res = runner.invoke(app, ["label", str(results), "--out", str(out)], input="y\nn  a note \nq")
    assert res.exit_code == 0, res.output
    assert [(r["answer"], r["note"]) for r in label_lines(out)] == [("yes", ""), ("no", "a note")]
    assert "JUDGE-REASON" not in res.output
    again = runner.invoke(app, ["label", str(results), "--out", str(out)], input="q")
    assert again.exit_code == 0 and "4 still to do" in again.output


@pytest.mark.parametrize("content, error", [
    (None, "results file not found"),
    ("not json\n", "line 1 is not JSON"),
    ('{"hello": 1}\n', "line 1 is not a prompt-ci result"),
    ("", "has no results"),
])
def test_missing_or_invalid_results_file_exits_2(tmp_path, content, error):
    path = tmp_path / "results.jsonl"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    for extra in ([], ["--status"]):
        res = runner.invoke(app, ["label", *extra, str(path), "--out", str(tmp_path / "l.jsonl")])
        assert res.exit_code == 2 and error in res.output, res.output


def test_unknown_check_type_exits_2(tmp_path, results):
    res = runner.invoke(app, ["label", str(results), "--out", str(tmp_path / "l.jsonl"), "--check-type", "contains"])
    assert res.exit_code == 2 and "can't be labelled" in res.output


def test_nothing_to_label_exits_0(tmp_path, results):
    res = runner.invoke(app, ["label", str(results), "--out", str(tmp_path / "l.jsonl"), "--only-question", "zzz"])
    assert res.exit_code == 0 and "Nothing to label" in res.output


def test_append_survives_a_cut_off_last_line(tmp_path, results):
    out = tmp_path / "labels.jsonl"
    session(results, out, keys="y")
    out.write_text(out.read_text(encoding="utf-8") + '{"test_id": "beta", "che', encoding="utf-8")  # a crash mid-write
    session(results, out, keys="n")
    labels = Labels.read(out)
    assert labels.bad_lines == 1 and len(labels.latest) == 2


# --- console ---------------------------------------------------------------------------------------


def test_unprintable_characters_are_replaced_not_a_crash():
    text = "Nice -> code → \U0001F525 café"
    assert printable(text, "cp1252") == "Nice -> code ? ? café"
    assert printable(text, "utf-8") == text
    printable(text, "cp1252").encode("cp1252")  # really printable


def test_ui_text_is_ascii_and_roast_text_is_shown_as_is(tmp_path):
    results = write_results(tmp_path / "r.jsonl", [row("a", judge_check("Q?", "café \U0001F525", name="q"))])
    fake = session(results, tmp_path / "l.jsonl", keys="y")
    assert "café \U0001F525" in fake.text
    assert fake.text.replace("café \U0001F525", "").isascii()


def test_long_content_is_wrapped_and_paged(tmp_path):
    long = " ".join(f"word{i}" for i in range(400)) + "\n\nsecond paragraph"
    results = write_results(tmp_path / "r.jsonl", [row("a", judge_check("Q?", long, name="q"))])
    fake = session(results, tmp_path / "l.jsonl", keys=" " * 40 + "y", width=60, height=12)
    text = fake.text
    assert text.count("-- more: press any key --") > 3
    assert text.index("second paragraph") < text.index("[y]es [n]o")  # the prompt comes after the last page
    assert "Keys:" not in text  # leftover spaces at the prompt are ignored quietly
    content = [l for l in text.replace("-- more: press any key --", "\n").splitlines() if "word" in l]
    assert content and all(len(line) <= 60 for line in content)
    assert "word0 " in text and "word399" in text and "second paragraph" in text
    assert " ".join(text.split()).count("word200") == 1  # shown once, in full
    assert wrap("a\n\nb", 10) == ["a", "", "b"]
    assert wrap("    indented code line here", 12) == ["    indented", "code line", "here"]


def test_the_example_results_file_loads():
    path = Path(__file__).resolve().parent.parent / "examples" / "hand_labels" / "results.jsonl"
    loaded = load_items(path)
    assert len(loaded.items) == 6 and {i.check for i in loaded.items} == {"insults_person", "contradicts_issues"}
    assert loaded.no_request == loaded.not_asked == 0


def test_labels_a_real_run_with_include_input(tmp_path, make_suite, cache):
    """End to end: the runner's JSONL is what the label tool reads."""
    from test_judge import PIPE, PYTHON_SUITE, JudgeSpy

    from prompt_ci.output import write_results as write_jsonl
    from prompt_ci.runner import run_suite

    extra = "        context_fields: [issues]\n        include_input: true\n        name: mentions_problem"
    suite = make_suite(PYTHON_SUITE.format(extra=extra), **{"pipe.py": PIPE})
    report = run_suite(suite, cache=cache, judge_factory=JudgeSpy(reason="SPY-REASON"))
    path = write_jsonl(report, tmp_path / "results")
    (item,) = load_items(path).items
    assert item.check == "mentions_problem" and item.field == "roast"
    fake = session(path, tmp_path / "l.jsonl", keys="y")
    assert "x = eval(input())" in fake.text and "Shame about the eval()" in fake.text and '"S307"' in fake.text
    assert "SPY-REASON" not in fake.text
