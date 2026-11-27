"""`prompt-ci compare`. Summaries are built by hand; no suite runs, no network."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompt_ci.cli import app
from prompt_ci.compare import (FIX, NEEDS_REVIEW, NEW, REGRESSION, REMOVED, STILL_FAILING, Summary, compare,
                               markdown_report)

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def check(type_, status="pass", name=None):
    return {"type": type_, "name": name or type_, "status": status}


def entry(*checks, status="ok", cached=False, error=None):
    return {"passed": status == "ok" and all(c["status"] == "pass" for c in checks), "status": status,
            "cached": cached, "checks_passed": sum(c["status"] == "pass" for c in checks),
            "checks_failed": sum(c["status"] in ("fail", "error") for c in checks),
            "checks_errored": sum(c["status"] == "error" for c in checks),
            "checks_not_run": sum(c["status"] == "not run" for c in checks), "error": error, "checks": list(checks)}


def summary(tests: dict, run_id="run", **extra) -> dict:
    """A summary.json dict with pass rates computed from the tests, like the real one."""
    by_type: dict = {}
    for t in tests.values():
        for c in t["checks"]:
            row = by_type.setdefault(c["type"], {"run": 0, "passed": 0, "failed": 0, "errored": 0, "not_run": 0})
            if c["status"] == "not run":
                row["not_run"] += 1
            else:
                row["run"] += 1
                row["passed" if c["status"] == "pass" else "failed"] += 1
    for row in by_type.values():
        row["pass_rate"] = row["passed"] / row["run"] if row["run"] else None
    run = sum(r["run"] for r in by_type.values())
    return {"run_id": run_id, "suite": "demo", "passed": all(t["passed"] for t in tests.values()),
            "pass_rate": sum(r["passed"] for r in by_type.values()) / run if run else None,
            "by_check_type": by_type, "tests": tests,
            "cost_usd": 0.0003, "target_cost_usd": 0.0001, "judge_cost_usd": 0.0002,
            "judge_calls": 2, "judge_cached": 1, **extra}


def S(tests, **kw) -> Summary:
    return Summary.model_validate(summary(tests, **kw))


def write(tmp_path, name, data) -> Path:
    p = tmp_path / name
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return p


def invoke(*args):
    return runner.invoke(app, ["compare", *map(str, args)], env={"COLUMNS": "200"})


BASE = {
    "keeps-passing": entry(check("contains"), check("llm_judge")),
    "breaks": entry(check("contains"), check("max_words", name="max_words n=3")),
    "gets-fixed": entry(check("contains", "fail")),
    "still-broken": entry(check("contains", "fail")),
    "goes-away": entry(check("contains")),
}
NEW_RUN = {
    "keeps-passing": entry(check("contains"), check("llm_judge")),
    "breaks": entry(check("contains"), check("max_words", "fail", name="max_words n=3")),
    "gets-fixed": entry(check("contains")),
    "still-broken": entry(check("contains", "fail")),
    "brand-new": entry(check("contains")),
}


# --- categories ------------------------------------------------------------------------------------


def test_every_category():
    cmp = compare(S(BASE), S(NEW_RUN))
    ids = {cat: [c.test_id for c in rows] for cat, rows in cmp.sections.items()}
    assert ids == {REGRESSION: ["breaks"], NEEDS_REVIEW: [], FIX: ["gets-fixed"], NEW: ["brand-new"],
                   REMOVED: ["goes-away"], STILL_FAILING: ["still-broken"]}
    assert cmp.sections[REGRESSION][0].detail == "max_words n=3 (fail)"  # names the check that caused it
    assert cmp.still_passing == 1
    assert cmp.failed


def test_call_error_and_skip_are_regressions_with_the_reason():
    new = dict(BASE, breaks=entry(check("contains", "not run"), status="error", error="timeout after 60s"),
               **{"keeps-passing": entry(check("contains", "not run"), check("llm_judge", "not run"),
                                              status="skipped", error="--max-cost reached")})
    cmp = compare(S(BASE), S(new), warn_only=["llm_judge"])
    details = {c.test_id: c.detail for c in cmp.sections[REGRESSION]}
    assert details == {"breaks": "call error: timeout after 60s", "keeps-passing": "test skipped: --max-cost reached"}


def test_pass_rates_overall_and_per_check_type():
    cmp = compare(S(BASE), S(NEW_RUN))
    rates = {r.name: (r.old, r.new) for r in cmp.rates}
    assert rates["overall"] == (pytest.approx(5 / 7), pytest.approx(5 / 7))
    assert rates["max_words"] == (1.0, 0.0)
    assert rates["contains"] == (pytest.approx(3 / 5), pytest.approx(4 / 5))
    assert rates["llm_judge"] == (1.0, 1.0)
    assert cmp.rates[0].name == "overall"


# --- warn-only -------------------------------------------------------------------------------------


JUDGE_BASE = {"a": entry(check("contains"), check("llm_judge")),
              "b": entry(check("contains"), check("llm_judge"))}


def test_a_test_whose_only_new_failures_are_warn_only_needs_review_and_passes():
    new = dict(JUDGE_BASE, a=entry(check("contains"), check("llm_judge", "fail", name="llm_judge \"Funny?\"")))
    cmp = compare(S(JUDGE_BASE), S(new), warn_only=["llm_judge"])
    assert [c.test_id for c in cmp.sections[NEEDS_REVIEW]] == ["a"] and not cmp.regressions
    assert not cmp.drop_exceeded  # the gate leaves llm_judge out: contains is 100% in both
    assert not cmp.failed
    assert compare(S(JUDGE_BASE), S(new)).failed  # without --warn-only it's a regression


def test_judge_error_is_warn_only_too_but_a_mixed_failure_is_a_regression():
    errored = dict(JUDGE_BASE, a=entry(check("contains"), check("llm_judge", "error")))
    assert not compare(S(JUDGE_BASE), S(errored), warn_only=["llm_judge"]).failed

    mixed = dict(JUDGE_BASE, a=entry(check("contains", "fail"), check("llm_judge", "fail")))
    cmp = compare(S(JUDGE_BASE), S(mixed), warn_only=["llm_judge"])
    assert [c.test_id for c in cmp.regressions] == ["a"] and cmp.failed
    assert cmp.regressions[0].detail == "contains (fail), llm_judge (fail)"


def test_warn_only_from_the_cli_accepts_repeats_and_commas(tmp_path):
    new = dict(JUDGE_BASE, a=entry(check("contains"), check("llm_judge", "fail")))
    base_p, new_p = write(tmp_path, "base.json", summary(JUDGE_BASE)), write(tmp_path, "new.json", summary(new))
    assert invoke(base_p, new_p).exit_code == 1
    res = invoke(base_p, new_p, "--warn-only", "llm_judge")
    assert res.exit_code == 0, res.output
    assert "No regressions, 1 needs review" in res.output and "Needs review" in res.output
    assert invoke(base_p, new_p, "--warn-only", "python,llm_judge").exit_code == 0


# --- --max-drop ------------------------------------------------------------------------------------


def test_max_drop_gate():
    base = {"a": entry(check("contains"), check("contains")), "b": entry(check("contains", "fail"))}
    # A test that already failed gets worse: no regression, but the pass rate drops from 2/3 to 1/3.
    new = {"a": entry(check("contains"), check("contains", "fail")), "b": entry(check("contains", "fail"))}
    assert compare(S(base), S(base)).failed is False
    cmp = compare(S(base), S(new))
    assert [c.test_id for c in cmp.sections[REGRESSION]] == ["a"]
    worse = {"a": entry(check("contains"), check("contains")),
             "b": entry(check("contains", "fail"), check("contains", "fail"))}  # 2/3 -> 2/4
    cmp = compare(S(base), S(worse))
    assert not cmp.regressions and cmp.drop_exceeded and cmp.failed
    assert cmp.gate_drop == pytest.approx(2 / 3 - 1 / 2)
    assert not compare(S(base), S(worse), max_drop=0.2).failed  # a 16.7-point drop is within 20 points
    assert compare(S(base), S(worse), max_drop=0.1).failed


def test_max_drop_from_the_cli(tmp_path):
    base = {"a": entry(check("contains")), "b": entry(check("contains", "fail"))}
    new = {"a": entry(check("contains")), "b": entry(check("contains", "fail"), check("contains", "fail"))}
    base_p, new_p = write(tmp_path, "b.json", summary(base)), write(tmp_path, "n.json", summary(new))
    res = invoke(base_p, new_p)
    assert res.exit_code == 1 and "pass rate dropped 16.7 pts (max 0.0)" in res.output
    assert invoke(base_p, new_p, "--max-drop", "0.2").exit_code == 0
    assert invoke(base_p, new_p, "--max-drop", "-1").exit_code == 2  # bad arguments


# --- exit codes ------------------------------------------------------------------------------------


def test_exit_0_comparing_a_file_with_itself(tmp_path):
    p = write(tmp_path, "summary.json", summary(BASE))
    res = invoke(p, p)
    assert res.exit_code == 0, res.output
    assert "No regressions" in res.output


def test_exit_1_names_the_regression(tmp_path):
    res = invoke(write(tmp_path, "b.json", summary(BASE)), write(tmp_path, "n.json", summary(NEW_RUN)))
    assert res.exit_code == 1
    assert "1 regression, 1 fix" in res.output
    assert "breaks" in res.output and "max_words n=3 (fail)" in res.output
    for word in ("Fixes", "New tests", "Removed tests", "Still failing", "gets-fixed", "brand-new",
                 "goes-away", "still-broken"):
        assert word in res.output
    # The legacy Windows console is cp1252: our terminal text must print there (Rich draws its own
    # table borders), so no arrows or emoji.
    assert not any(ch in res.output for ch in "→±✅❌⚠🆕➖")


@pytest.mark.parametrize("content, message", [
    (None, "can't read the file"),
    ("{not json", "not valid JSON"),
    ('{"suite": "x"}', "not a prompt-ci summary.json"),
    ('{"tests": {"a": {"passed": "maybe"}}}', "tests.a.passed"),
    ("[1, 2]", "not a prompt-ci summary.json"),
])
def test_exit_2_for_an_invalid_or_unreadable_file(tmp_path, content, message):
    good = write(tmp_path, "good.json", summary(BASE))
    bad = tmp_path / "bad.json" if content is None else write(tmp_path, "bad.json", content)
    for args in ((bad, good), (good, bad)):
        res = invoke(*args)
        assert res.exit_code == 2, res.output
        assert message in res.output.replace("\n", "")


def test_a_real_summary_json_compared_with_itself_and_with_a_flipped_test(tmp_path):
    out = tmp_path / "results"
    runner.invoke(app, ["run", str(EXAMPLES / "python_target" / "suite.yaml"), "--out", str(out),
                        "--cache-dir", str(tmp_path / "cache")])
    real = out / "summary.json"
    data = json.loads(real.read_text(encoding="utf-8"))
    assert all("checks" in t for t in data["tests"].values())
    assert invoke(real, real).exit_code == 0

    test_id = next(iter(data["tests"]))
    flipped = data["tests"][test_id]
    flipped["passed"] = False
    flipped["checks"][0]["status"] = "fail"
    res = invoke(real, write(tmp_path, "flipped.json", data))
    assert res.exit_code == 1
    assert "1 regression" in res.output and test_id in res.output


# --- older summary.json files ----------------------------------------------------------------------


def old_format(data: dict) -> dict:
    """What prompt-ci wrote before compare existed: no per-test checks, no judge or split cost fields."""
    data = json.loads(json.dumps(data))
    for t in data["tests"].values():
        del t["checks"]
    for name in ("target_cost_usd", "judge_cost_usd", "judge_calls", "judge_cached"):
        del data[name]
    return data


def test_an_old_format_summary_json_still_loads(tmp_path):
    old = write(tmp_path, "old.json", old_format(summary(BASE)))
    res = invoke(old, old)
    assert res.exit_code == 0, res.output
    assert "No regressions" in res.output

    # Old baseline, new current file: the regression still names the failing check.
    res = invoke(old, write(tmp_path, "new.json", summary(NEW_RUN)))
    assert res.exit_code == 1 and "max_words n=3 (fail)" in res.output


def test_an_old_format_new_file_cant_be_warn_only():
    new = dict(JUDGE_BASE, a=entry(check("contains"), check("llm_judge", "fail")))
    cmp = compare(S(JUDGE_BASE), Summary.model_validate(old_format(summary(new))), warn_only=["llm_judge"])
    assert [c.test_id for c in cmp.regressions] == ["a"]
    assert "no per-check results" in cmp.regressions[0].detail and any("older prompt-ci" in n for n in cmp.notes)


# --- markdown --------------------------------------------------------------------------------------


def test_markdown_report(tmp_path):
    md_path = tmp_path / "out" / "report.md"
    res = invoke(write(tmp_path, "b.json", summary(BASE)), write(tmp_path, "n.json", summary(NEW_RUN)),
                 "--markdown", md_path)
    assert res.exit_code == 1
    md = md_path.read_text(encoding="utf-8")
    assert md.splitlines()[0] == "### ❌ 1 regression, 1 fix"
    assert "#### ❌ Regressions (1)" in md and "| breaks | max_words n=3 (fail) |" in md
    for title in ("✅ Fixes (1)", "🆕 New tests (1)", "➖ Removed tests (1)", "Still failing (1)"):
        assert f"#### {title}" in md
    assert "| **overall** | 71.4% | 71.4% | 0.0 pts |" in md
    assert "| contains | 60.0% | 80.0% | +20.0 pts |" in md
    assert "| max_words | 100.0% | 0.0% | -100.0 pts |" in md
    assert "**New run:** cost $0.000300 (target $0.000100, judge $0.000200); 0/5 tests cached; judge: 2 calls, 1 cached" in md

    same = tmp_path / "same.md"
    p = write(tmp_path, "s.json", summary(BASE))
    assert invoke(p, p, "--markdown", same).exit_code == 0
    assert same.read_text(encoding="utf-8").splitlines()[0] == "### ✅ No regressions"


def test_markdown_lists_at_most_20_rows_per_section_and_escapes_cells():
    base = {f"t{i:02}": entry(check("contains")) for i in range(25)}
    new = {k: entry(check("contains", "fail", name="contains \"a|b\" <x>")) for k in base}
    md = markdown_report(compare(S(base), S(new)))
    assert md.splitlines()[0] == "### ❌ 25 regressions"
    assert "Pass-rate gate (overall pass rate): 100.0% → 0.0%, max drop 0.0 pts: FAIL" in md
    assert md.count("| t") == 20 and "| t19 |" in md and "| t20 |" not in md
    assert "_…and 5 more not shown._" in md
    assert 'contains "a\\|b" &lt;x&gt; (fail)' in md
