"""prompt-ci calibrate: judge answers vs hand labels. Files only; no network."""

import json
from pathlib import Path

import pytest

from prompt_ci.calibrate import CalibrateError, calibrate, cohen_kappa, headline, markdown_report, wilson
from prompt_ci.label import Labels, load_items


def judge_check(name, content, answer="no", reason="judge reason", error=None, question=None):
    question = question or f"Question {name}?"
    verdict = {"question": question, "answer": answer, "reason": reason if answer else None,
               "model": "claude-haiku-5-5", "cost_usd": 0.0, "cached": False, "error": error}
    return {"type": "llm_judge", "params": {"question": question, "expect": "no", "name": name, "field": "roast"},
            "status": "pass" if answer == "no" else ("error" if answer is None else "fail"),
            "passed": answer == "no", "detail": "", "verdict": verdict,
            "judge_request": {"question": question, "content": content, "evidence": {}, "input": None}}


def row(test_id, *checks):
    return {"run_id": "RUN1", "suite": "s", "test_id": test_id, "status": "ok", "output": {}, "checks": list(checks)}


def write_jsonl(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def label(results: Path, out: Path, answers: dict[tuple[str, str], str | tuple[str, str]]) -> Path:
    """Write labels through the real Labels.append, so the hashes are the ones `label` writes."""
    labels = Labels.read(out)
    for item in load_items(results).items:
        if item.key in answers:
            answer = answers[item.key]
            answer, note = answer if isinstance(answer, tuple) else (answer, "")
            labels.append(item, answer, note, results.name)
    return out


def table_results(tmp_path, cells: dict[str, int], name="q") -> tuple[Path, dict]:
    """One question; cells like {"yy": 4, "yn": 1, ...} (judge answer first). Returns results + answers."""
    rows, answers = [], {}
    for cell, count in cells.items():
        for i in range(count):
            tid = f"{cell}-{i}"
            rows.append(row(tid, judge_check(name, f"content {tid}", answer="yes" if cell[0] == "y" else "no")))
            answers[(tid, name)] = "yes" if cell[1] == "y" else "no"
    return write_jsonl(tmp_path / "results.jsonl", rows), answers


# --- statistics ------------------------------------------------------------------------------------


def test_kappa_on_a_hand_worked_example():
    # judge yes/me yes 4, judge yes/me no 1, judge no/me yes 2, judge no/me no 3 (n = 10).
    # observed = 7/10 = 0.7; judge yes 5/10, me yes 6/10; expected = .5*.6 + .5*.4 = 0.5
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
    assert cohen_kappa(4, 1, 2, 3) == pytest.approx(0.4)
    assert cohen_kappa(5, 0, 0, 5) == pytest.approx(1.0)  # perfect agreement, both classes
    # Judge always yes, me 3 yes 1 no: observed .75, expected 1*.75 + 0*.25 = .75 -> kappa 0 (computable)
    assert cohen_kappa(3, 1, 0, 0) == pytest.approx(0.0)
    # Systematic disagreement: observed 0, expected .5 -> -1
    assert cohen_kappa(0, 2, 2, 0) == pytest.approx(-1.0)


@pytest.mark.parametrize("cells", [(5, 0, 0, 0), (0, 0, 0, 7), (0, 0, 0, 0)])
def test_kappa_is_none_when_both_raters_use_one_class_or_there_are_no_items(cells):
    assert cohen_kappa(*cells) is None


def test_wilson_interval_values():
    lo, hi = wilson(4, 5)  # p = .8, n = 5
    assert lo == pytest.approx(0.3755, abs=1e-4) and hi == pytest.approx(0.9638, abs=1e-4)
    lo, hi = wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=1e-4) and hi == pytest.approx(1.0)
    lo, hi = wilson(0, 10)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = wilson(122, 127)
    assert lo == pytest.approx(0.9112, abs=1e-3) and hi == pytest.approx(0.9832, abs=1e-3)
    assert wilson(0, 0) is None


def test_agreement_kappa_and_confusion_from_files(tmp_path):
    results, answers = table_results(tmp_path, {"yy": 4, "yn": 1, "ny": 2, "nn": 3})
    cal = calibrate(results, label(results, tmp_path / "labels.jsonl", answers))
    s = cal.overall
    assert (s.yy, s.yn, s.ny, s.nn) == (4, 1, 2, 3)
    assert (s.compared, s.agree, s.agreement) == (10, 7, 0.7)
    assert s.kappa == pytest.approx(0.4)
    assert cal.questions["q"].kappa == pytest.approx(0.4)
    assert len(cal.disagreements) == 3
    assert headline(cal) == "Judge agrees with you on 7/10 (70%; 95% CI 40%-89%), kappa 0.40"


def test_single_class_kappa_is_na(tmp_path):
    results, answers = table_results(tmp_path, {"nn": 4})
    cal = calibrate(results, label(results, tmp_path / "labels.jsonl", answers))
    assert cal.overall.agreement == 1.0 and cal.overall.kappa is None
    assert headline(cal).endswith("kappa n/a")


def test_judge_answer_is_compared_not_pass_fail(tmp_path):
    # expect: no, judge says yes -> the check fails; I say yes too -> that's agreement.
    results = write_jsonl(tmp_path / "r.jsonl", [row("t", judge_check("q", "c", answer="yes"))])
    cal = calibrate(results, label(results, tmp_path / "l.jsonl", {("t", "q"): "yes"}))
    assert cal.overall.agree == 1 and not cal.disagreements


# --- what's left out -------------------------------------------------------------------------------


def test_stale_unsure_skipped_judge_errors_and_unlabelled_are_excluded_and_counted(tmp_path):
    rows = [row(t, judge_check("q", f"roast of {t}", answer="no")) for t in ("agree", "stale", "unsure", "skip", "left")]
    rows.append(row("err", judge_check("q", "roast of err", answer=None, error="judge reply cut off at max_tokens")))
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("agree", "q"): "no", ("stale", "q"): "yes",
                                                     ("unsure", "q"): ("unsure", "can't tell from the snippet"),
                                                     ("skip", "q"): "skip", ("err", "q"): "yes"})
    # The roast for "stale" changes after it was labelled: its label must not be used.
    rows[1]["checks"][0]["judge_request"]["content"] = "a different roast"
    write_jsonl(results, rows)

    cal = calibrate(results, labels)
    s = cal.overall
    assert (s.compared, s.agree, s.stale, s.unsure, s.skipped, s.judge_errors, s.unlabelled, s.total) == \
        (1, 1, 1, 1, 1, 1, 1, 6)
    assert not cal.disagreements  # the stale "yes" vs the judge's "no" is not a disagreement
    [u] = cal.unsure
    assert (u.test_id, u.note, u.judge_answer) == ("unsure", "can't tell from the snippet", "no")


def test_changed_question_makes_the_label_stale(tmp_path):
    rows = [row("t", judge_check("q", "c", answer="no", question="Old question?"))]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("t", "q"): "yes"})
    write_jsonl(results, [row("t", judge_check("q", "c", answer="no", question="New question?"))])
    cal = calibrate(results, labels)
    assert cal.overall.stale == 1 and cal.overall.compared == 0
    assert headline(cal).startswith("No labels to compare yet")
    assert not cal.question_changed and not any("question changed" in n for n in cal.notes())


def reworded(tmp_path):
    """Three tests labelled under "Old question?"; then the question is reworded, and test "c" also
    gets new content."""
    old = [row(t, judge_check("q", f"roast {t}", answer="no", question="Old question?")) for t in "abc"]
    results = write_jsonl(tmp_path / "r.jsonl", old)
    labels = label(results, tmp_path / "l.jsonl", {("a", "q"): "no", ("b", "q"): "yes", ("c", "q"): "no"})
    new = [row(t, judge_check("q", "new roast c" if t == "c" else f"roast {t}", answer="no", question="New question?"))
           for t in "abc"]
    write_jsonl(results, new)
    return results, labels


def test_allow_question_change_keeps_labels_when_only_the_question_changed(tmp_path):
    results, labels = reworded(tmp_path)
    cal = calibrate(results, labels, allow_question_change=True)
    s = cal.overall
    assert (s.compared, s.agree, s.stale) == (2, 1, 1)  # "c" changed content too: still stale
    [d] = cal.disagreements
    assert (d.test_id, d.question) == ("b", "New question?")  # the current wording is shown
    assert cal.question_changed == {"q": 2}
    assert "q: question changed since labelling: 2 labels used (--allow-question-change)" in cal.notes()
    data = cal.to_json()
    assert data["allow_question_change"] is True and data["question_changed"] == {"q": 2}


def test_without_the_flag_a_reworded_question_is_still_stale(tmp_path):
    results, labels = reworded(tmp_path)
    cal = calibrate(results, labels)
    assert (cal.overall.compared, cal.overall.stale) == (0, 3)
    assert cal.question_changed == {} and cal.to_json()["allow_question_change"] is False


def test_allow_question_change_with_an_unchanged_question_adds_no_note(tmp_path):
    results, answers = table_results(tmp_path, {"yy": 2, "nn": 1})
    cal = calibrate(results, label(results, tmp_path / "l.jsonl", answers), allow_question_change=True)
    assert cal.overall.compared == 3 and not cal.question_changed
    assert not any("question changed" in n for n in cal.notes())


def test_labels_for_tests_not_in_the_results_file_are_reported(tmp_path):
    old = write_jsonl(tmp_path / "old.jsonl", [row("gone", judge_check("q", "c")), row("kept", judge_check("q", "c"))])
    labels = label(old, tmp_path / "l.jsonl", {("gone", "q"): "no", ("kept", "q"): "no"})
    new = write_jsonl(tmp_path / "new.jsonl", [row("kept", judge_check("q", "c"))])
    cal = calibrate(new, labels)
    assert cal.orphans == [("gone", "q")]
    assert cal.overall.compared == 1
    assert any("1 label for checks not in new.jsonl (not used): gone" in n for n in cal.notes())


def test_per_question_and_overall(tmp_path):
    rows = [row(t, judge_check("insults", f"r {t}", answer="no"), judge_check("contradicts", f"r {t}", answer="yes"))
            for t in ("a", "b")]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("a", "insults"): "no", ("b", "insults"): "no",
                                                     ("a", "contradicts"): "no", ("b", "contradicts"): "yes"})
    cal = calibrate(results, labels)
    assert list(cal.questions) == ["contradicts", "insults"]
    assert cal.questions["insults"].agreement == 1.0
    assert cal.questions["contradicts"].agreement == 0.5
    assert (cal.overall.compared, cal.overall.agree) == (4, 3)
    [d] = cal.disagreements
    assert (d.test_id, d.check, d.judge_answer, d.my_answer) == ("a", "contradicts", "yes", "no")


def test_disagreement_shows_reason_note_and_the_start_of_the_content(tmp_path):
    long = "word " * 200
    results = write_jsonl(tmp_path / "r.jsonl", [row("t", judge_check("q", long, answer="yes", reason="It mocks the author."))])
    cal = calibrate(results, label(results, tmp_path / "l.jsonl", {("t", "q"): ("no", "mocks the code only")}))
    [d] = cal.disagreements
    assert d.judge_reason == "It mocks the author." and d.note == "mocks the code only"
    assert len(d.content_start) <= 303 and d.content_start.endswith("...")


# --- bad files -------------------------------------------------------------------------------------


def test_missing_or_empty_labels_file_is_an_error(tmp_path):
    results = write_jsonl(tmp_path / "r.jsonl", [row("t", judge_check("q", "c"))])
    with pytest.raises(CalibrateError, match="labels file not found"):
        calibrate(results, tmp_path / "nope.jsonl")
    (tmp_path / "junk.jsonl").write_text("not json\n", encoding="utf-8")
    with pytest.raises(CalibrateError, match="has no labels"):
        calibrate(results, tmp_path / "junk.jsonl")
    with pytest.raises(CalibrateError, match="results file not found"):
        calibrate(tmp_path / "missing.jsonl", tmp_path / "junk.jsonl")


# --- markdown --------------------------------------------------------------------------------------


def test_markdown_report(tmp_path):
    rows = [row(t, judge_check("insults", f"roast | of <{t}>", answer=a)) for t, a in (("a", "yes"), ("b", "no"), ("c", "no"))]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("a", "insults"): ("no", "only the code"), ("b", "insults"): "no",
                                                     ("c", "insults"): ("unsure", "borderline")})
    md = markdown_report(calibrate(results, labels))
    first = md.splitlines()[0]
    assert first == "### Judge agrees with you on 1/2 (50%; 95% CI 9%-91%), kappa 0.00"
    assert "#### Agreement by question" in md and "| **overall** | 2 | 1 | 50% |" in md and "| 95% CI |" in md
    assert "#### Not compared" in md and "| **overall** | 1 | 0 | 0 | 0 | 0 |" in md
    assert "| **Judge: yes** | 0 | 1 |" in md and "| **Judge: no** | 0 | 1 |" in md
    assert "#### Disagreements (1)" in md and "only the code" in md and "judge reason" in md
    assert "#### Unsure (1)" in md and "borderline" in md
    assert "roast \\| of &lt;a&gt;" in md  # content is escaped for markdown


# --- CLI -------------------------------------------------------------------------------------------


def invoke(*args):
    from typer.testing import CliRunner

    from prompt_ci.cli import app

    return CliRunner().invoke(app, ["calibrate", *map(str, args)])


def test_cli_prints_tables_and_disagreements_and_writes_reports(tmp_path):
    rows = [row(t, judge_check("insults", f"roast of {t} \U0001f525", answer=a)) for t, a in (("a", "yes"), ("b", "no"))]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("a", "insults"): ("no", "only the code"), ("b", "insults"): "no"})
    md, js = tmp_path / "out" / "cal.md", tmp_path / "out" / "cal.json"
    res = invoke(results, labels, "--markdown", md, "--json", js)
    assert res.exit_code == 0, res.output
    out = res.output
    assert "Judge agrees with you on 1/2 (50%; 95% CI 9%-91%), kappa 0.00" in out
    for text in ("Agreement by question", "Not compared", "Confusion: overall", "judge: yes", "you: no",
                 "Disagreements (1)", "a [insults]", "only the code", "judge reason", "roast of a"):
        assert text in out
    assert not any(ch in out for ch in "→±✅❌⚠")  # our own text is ASCII (cp1252 console)
    assert md.read_text(encoding="utf-8").startswith("### Judge agrees with you on 1/2")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["overall"]["compared"] == 2 and data["overall"]["kappa"] == 0.0
    assert data["questions"]["insults"]["confusion"]["judge_yes_me_no"] == 1
    assert data["disagreements"][0]["note"] == "only the code"


def test_cli_exit_2_for_bad_files(tmp_path):
    results = write_jsonl(tmp_path / "r.jsonl", [row("t", judge_check("q", "c"))])
    labels = label(results, tmp_path / "l.jsonl", {("t", "q"): "no"})
    (tmp_path / "bad.jsonl").write_text("{not json\n", encoding="utf-8")
    for args in ((tmp_path / "missing.jsonl", labels), (tmp_path / "bad.jsonl", labels),
                 (results, tmp_path / "missing.jsonl"), (results, tmp_path / "bad.jsonl")):
        res = invoke(*args)
        assert res.exit_code == 2, res.output
        assert "Error:" in res.output


def test_cli_allow_question_change(tmp_path):
    results, labels = reworded(tmp_path)
    res = invoke(results, labels)
    assert res.exit_code == 0 and "No labels to compare yet" in res.output
    assert "question changed" not in res.output
    res = invoke(results, labels, "--allow-question-change")
    assert res.exit_code == 0, res.output
    assert "Judge agrees with you on 1/2" in res.output
    assert "question changed since labelling: 2 labels used" in " ".join(res.output.split())


def test_cli_exit_0_even_when_the_judge_disagrees_everywhere(tmp_path):
    results, answers = table_results(tmp_path, {"yn": 3})
    res = invoke(results, label(results, tmp_path / "l.jsonl", answers))
    assert res.exit_code == 0 and "Judge agrees with you on 0/3 (0%" in res.output


def test_the_example_labels_file_calibrates():
    root = Path(__file__).parent.parent / "examples" / "hand_labels"
    cal = calibrate(root / "results.jsonl", root / "labels.jsonl")
    s = cal.overall
    assert (s.total, s.compared, s.agree, s.unsure, s.stale) == (6, 5, 4, 1, 0) and not cal.orphans
    assert s.kappa == pytest.approx(0.545, abs=1e-3)  # (0.8 - 0.56) / (1 - 0.56)
    assert [d.test_id for d in cal.disagreements] == ["long-function"]


# --- threshold sweep (judges with p_yes) -----------------------------------------------------------

from prompt_ci.calibrate import Flips, threshold_sweep  # noqa: E402

# (judge p_yes, my label), worked by hand below.
SWEEP_PAIRS = [(0.95, "yes"), (0.75, "yes"), (0.55, "no"), (0.35, "yes"), (0.15, "no")]


def test_sweep_maths_on_a_hand_worked_example():
    rows = {r.threshold: r for r in threshold_sweep(SWEEP_PAIRS).rows}
    assert list(rows) == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # t=0.5: judge yes for .95 .75 .55 -> yy 2, yn 1, ny 1, nn 1. Agreement 3/5; precision 2/3; recall 2/3.
    # Judge yes .6, me yes .6 -> expected .36 + .16 = .52; kappa (.6 - .52) / .48 = 1/6.
    r = rows[0.5]
    assert (r.yy, r.yn, r.ny, r.nn) == (2, 1, 1, 1)
    assert r.agreement == pytest.approx(0.6) and r.precision == pytest.approx(2 / 3) and r.recall == pytest.approx(2 / 3)
    assert r.kappa == pytest.approx(1 / 6)
    # t=0.3: yy 3, yn 1, nn 1 -> agreement .8, precision .75, recall 1; expected .48 + .08 = .56 -> kappa .24/.44
    r = rows[0.3]
    assert (r.yy, r.yn, r.ny, r.nn) == (3, 1, 0, 1)
    assert r.precision == pytest.approx(0.75) and r.recall == 1.0 and r.kappa == pytest.approx(0.24 / 0.44)
    # t=0.6: yy 2, ny 1, nn 2 -> agreement .8, precision 1, recall 2/3; expected .24 + .24 = .48 -> kappa .32/.52
    r = rows[0.6]
    assert (r.yy, r.yn, r.ny, r.nn) == (2, 0, 1, 2) and r.precision == 1.0
    assert r.kappa == pytest.approx(0.32 / 0.52)
    # t=0.1: the judge always says yes: kappa 0 (computable), precision 3/5, recall 1
    assert rows[0.1].kappa == pytest.approx(0.0) and rows[0.1].precision == pytest.approx(0.6)


def test_best_threshold_is_highest_kappa_with_ties_to_agreement_then_nearest_half():
    sweep = threshold_sweep(SWEEP_PAIRS)
    # 0.6 and 0.7 tie on kappa (.615) and agreement (.8): 0.6 is nearer 0.5.
    assert sweep.best == 0.6 and sweep.n == 5


def test_p_yes_equal_to_the_threshold_counts_as_yes():
    rows = {r.threshold: r for r in threshold_sweep([(0.5, "yes"), (0.2, "no")]).rows}
    assert rows[0.5].yy == 1 and rows[0.2].yn == 1


def test_precision_and_recall_are_none_without_a_denominator():
    rows = {r.threshold: r for r in threshold_sweep([(0.05, "no"), (0.02, "no")]).rows}
    assert rows[0.5].precision is None and rows[0.5].recall is None and rows[0.5].kappa is None
    assert threshold_sweep([]).best is None


def jev_check(name, content, p_yes, threshold=0.5, repeats=None):
    check = judge_check(name, content, answer="yes" if p_yes >= threshold else "no", reason="")
    check["verdict"].update({"p_yes": p_yes, "threshold": threshold, "provider": "openrouter-jev",
                             "model": "typesafe/jev-1.14-20261101"})
    if repeats is not None:
        check["repeats"] = repeats
    return check


def test_calibrate_sweeps_only_questions_with_p_yes(tmp_path):
    rows = [row(f"t{i}", jev_check("jev_q", f"c{i}", p), judge_check("claude_q", f"c{i}"))
            for i, (p, _) in enumerate(SWEEP_PAIRS)]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    answers = {(f"t{i}", "jev_q"): me for i, (_, me) in enumerate(SWEEP_PAIRS)}
    answers |= {(f"t{i}", "claude_q"): "no" for i in range(5)}
    cal = calibrate(results, label(results, tmp_path / "l.jsonl", answers))
    assert list(cal.sweeps) == ["jev_q"]
    sweep = cal.sweeps["jev_q"]
    assert sweep.best == 0.6 and sweep.current == 0.5 and sweep.n == 5
    data = cal.to_json()["threshold_sweep"]["jev_q"]
    assert data["best"] == 0.6 and len(data["rows"]) == 9 and data["rows"][4]["kappa"] == pytest.approx(1 / 6)
    # A Jev disagreement has no reason: show its p_yes instead.
    (d,) = [c for c in cal.disagreements if c.check == "jev_q" and c.test_id == "t2"]
    assert d.judge_reason == "p_yes 0.550 (no reason: Jev)"

    res = invoke(results, tmp_path / "l.jsonl", "--markdown", tmp_path / "cal.md")
    flat = " ".join(res.output.split())
    assert res.exit_code == 0, res.output
    assert "Threshold sweep: jev_q (5 compared; yes if p_yes >= t)" in flat and "best" in flat and "current" in flat
    assert "Threshold sweep: claude_q" not in flat
    md = (tmp_path / "cal.md").read_text(encoding="utf-8")
    assert "#### Threshold sweep: jev_q" in md and "| **0.6** |" in md


# --- flip rate (rejudge --repeat) ------------------------------------------------------------------


def rep(answer, p=None, error=None):
    r = {"answer": answer, "error": error, "cached": False}
    if p is not None:
        r["p_yes"] = p
    return r


def test_flip_rate_maths():
    f = Flips()
    f.add([rep("yes", 0.9), rep("yes", 0.8), rep("yes", 0.7)])  # stable; p range .2
    f.add([rep("yes", 0.6), rep("no", 0.4), rep("yes", 0.55)])  # flipped; p range .2
    f.add([rep("no"), rep(None, error="judge refused (Jev)")])  # one valid answer: not counted
    f.add([rep("no"), rep("no")])  # stable, no p_yes
    assert (f.items, f.flipped, f.answers, f.errors) == (3, 1, 3, 1)
    assert f.rate == pytest.approx(1 / 3)
    assert f.mean_spread == pytest.approx(0.2)
    assert Flips().rate is None and Flips().mean_spread is None


def test_calibrate_reports_flip_rate_per_question_from_repeats(tmp_path):
    stable = [rep("no", 0.2), rep("no", 0.25)]
    flippy = [rep("yes", 0.55), rep("no", 0.45)]
    rows = [row("a", jev_check("q1", "ca", 0.2, repeats=stable), jev_check("q2", "ca", 0.55, repeats=flippy)),
            row("b", jev_check("q1", "cb", 0.55, repeats=flippy), jev_check("q2", "cb", 0.55, repeats=flippy))]
    results = write_jsonl(tmp_path / "r.jsonl", rows)
    labels = label(results, tmp_path / "l.jsonl", {("a", "q1"): "no"})
    cal = calibrate(results, labels)
    assert cal.flips["q1"].items == 2 and cal.flips["q1"].rate == 0.5  # unlabelled items count too
    assert cal.flips["q2"].rate == 1.0
    assert cal.to_json()["self_consistency"]["q1"]["flip_rate"] == 0.5
    res = invoke(results, labels)
    assert res.exit_code == 0 and "Self-consistency" in res.output and "50%" in res.output


def test_no_sweep_or_flip_tables_for_plain_claude_results(tmp_path):
    results, answers = table_results(tmp_path, {"yy": 2, "nn": 2})
    cal = calibrate(results, label(results, tmp_path / "l.jsonl", answers))
    assert cal.sweeps == {} and cal.flips == {}
    res = invoke(results, tmp_path / "l.jsonl")
    assert "Threshold sweep" not in res.output and "Self-consistency" not in res.output
