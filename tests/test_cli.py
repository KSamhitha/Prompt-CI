import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompt_ci.cli import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


def invoke(tmp_path, *args):
    return runner.invoke(app, ["run", *args, "--out", str(tmp_path / "results"),
                               "--cache-dir", str(tmp_path / "cache")], env={"COLUMNS": "200"})


def test_python_example_runs_without_an_api_key(tmp_path):
    res = invoke(tmp_path, str(EXAMPLES / "python_target" / "suite.yaml"))
    assert res.exit_code == 0, res.output
    lines = (tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["output"] for r in rows][:2] == ["HELLO WORLD!", "QUIET PLEASE"]
    assert [len(r["checks"]) for r in rows] == [3, 3, 3]
    assert all(c["status"] == "pass" for r in rows for c in r["checks"])
    assert len(list((tmp_path / "results").glob("*.jsonl"))) == 2  # <timestamp>.jsonl + latest.jsonl

    again = invoke(tmp_path, str(EXAMPLES / "python_target" / "suite.yaml"))
    assert "3 cached" in again.output


def test_haiku_dry_run_makes_no_calls(tmp_path):
    # The autouse fixture makes creating an Anthropic client fail the test.
    res = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"), "--dry-run")
    assert res.exit_code == 0, res.output
    assert "0 cache hits, 3 calls" in res.output and "nothing was called" in res.output
    assert "Judge: 3 judge checks: 0 cache hits, 3 calls" in res.output
    assert not (tmp_path / "results").exists()


class HaikuCaller:
    """Answers every prompt with a fixed three-line haiku."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, target, prompt, timeout):
        from prompt_ci.targets import CallResult

        self.calls += 1
        return CallResult("Old pond\nfrog jumps in\nsplash", 10, 5, 0.0001, "claude-haiku-5-5")


class HaikuJudge:
    """Judge factory that answers yes, and records the questions and settings it was given."""

    def __init__(self):
        self.questions: list[str] = []
        self.settings = []

    def __call__(self, settings):
        outer = self
        outer.settings.append(settings)

        class _J:
            async def judge(self, question, content, context, *, timeout):
                from prompt_ci.judge import Verdict

                outer.questions.append(question)
                return Verdict("yes", "The poem is about the topic.", settings.model, 120, 15, 0.0000195)

        return _J()


def test_haiku_checks_pass_then_rerun_from_cache_at_zero_cost(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod
    from prompt_ci.judge import JudgeSettings

    caller, judge = HaikuCaller(), HaikuJudge()
    monkeypatch.setattr(runner_mod, "make_anthropic_caller", lambda: caller)
    monkeypatch.setattr(runner_mod, "make_judge", judge)
    res = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"))
    assert res.exit_code == 0, res.output
    row = json.loads((tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["checks"][:2] == [
        {"type": "line_count", "params": {"equals": 3}, "status": "pass", "passed": True, "detail": "3 lines (expected 3)"},
        {"type": "max_words", "params": {"n": 25}, "status": "pass", "passed": True, "detail": "6 words (max 25)"},
    ]
    judged = row["checks"][2]
    assert judged["type"] == "llm_judge" and judged["status"] == "pass"
    assert judged["verdict"]["question"] == "Is this poem about autumn leaves?"
    assert judge.settings == [JudgeSettings("claude-haiku-5-5", 300, "disabled")]
    assert "Checks: 9/9 (100%) passed" in res.output and caller.calls == 3 and len(judge.questions) == 3

    again = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"))
    assert again.exit_code == 0, again.output
    assert caller.calls == 3 and len(judge.questions) == 3  # targets and judges all cached
    assert "3 cached" in again.output and "total cost $0.000000" in again.output
    assert "Judge: 0 calls, 3 cached" in again.output
    assert again.output.count("PASS") == 9


def test_failing_example_exits_1_and_shows_the_failure(tmp_path):
    res = invoke(tmp_path, str(EXAMPLES / "failing" / "suite.yaml"))
    assert res.exit_code == 1, res.output
    assert "FAIL" in res.output and "9 words (max 5)" in res.output
    assert "Checks: 4/5 (80%) passed" in res.output


CHECKED_SUITE = """\
name: checked
target: {type: python, function: "echo_mod_cli:fn"}
defaults:
  checks: [{type: min_words, n: 1}]
tests:
  - id: short
    input: ship it
    checks: [{type: equals, field: words, value: 2}, {type: contains, field: text, value: SHIP}]
  - id: long
    input: this sentence is far too long
    checks: [{type: max_words, field: text, n: 3}]
"""


def checked_suite(tmp_path, suite_text=CHECKED_SUITE):
    d = tmp_path / "s"
    d.mkdir(exist_ok=True)
    (d / "echo_mod_cli.py").write_text(
        "def fn(i, v):\n    return {'output': {'text': i, 'words': len(i.split())}}\n", encoding="utf-8")
    (d / "suite.yaml").write_text(suite_text, encoding="utf-8")
    return str(d / "suite.yaml")


def test_a_failed_check_exits_1_and_all_passing_exits_0(tmp_path):
    res = invoke(tmp_path, checked_suite(tmp_path))
    assert res.exit_code == 1, res.output
    assert "FAIL" in res.output and "6 words (max 3)" in res.output
    assert "Checks: 4/5 (80%) passed" in res.output and "Tests: 1/2 passed" in res.output

    passing = CHECKED_SUITE.replace("n: 3}]", "n: 10}]")
    res = invoke(tmp_path, checked_suite(tmp_path, passing))
    assert res.exit_code == 0, res.output
    assert "Checks: 5/5 (100%) passed" in res.output


def test_summary_json(tmp_path):
    invoke(tmp_path, checked_suite(tmp_path))
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["run_id"] == rows[0]["run_id"]
    assert rows[1]["checks"][1] == {"type": "max_words", "params": {"field": "text", "n": 3}, "status": "fail",
                                    "passed": False, "detail": "6 words (max 3)"}
    assert summary["suite"] == "checked"
    assert summary["passed"] is False
    assert summary["pass_rate"] == 0.8
    assert summary["checks"] == {"run": 5, "passed": 4, "failed": 1, "errored": 0, "not_run": 0}
    assert summary["by_check_type"]["max_words"] == {"run": 1, "passed": 0, "failed": 1, "errored": 0, "not_run": 0,
                                                     "pass_rate": 0.0}
    assert summary["by_check_type"]["min_words"]["pass_rate"] == 1.0
    assert summary["tests"]["short"]["passed"] is True
    assert summary["tests"]["long"] == {"passed": False, "status": "ok", "cached": False, "checks_passed": 1,
                                        "checks_failed": 1, "checks_errored": 0, "checks_not_run": 0, "error": None,
                                        "checks": [{"type": "min_words", "name": "min_words n=1", "status": "pass"},
                                                   {"type": "max_words", "name": "max_words n=3 [text]", "status": "fail"}]}
    assert (summary["tests_passed"], summary["tests_failed"]) == (1, 1)
    assert summary["cost_usd"] == 0.0
    assert (summary["target_cost_usd"], summary["judge_cost_usd"]) == (0.0, 0.0)
    assert (summary["judge_calls"], summary["judge_cached"]) == (0, 0)


JUDGED_SUITE = """\
name: judged
target: {type: python, function: "echo_mod_cli:fn"}
judge: {model: claude-haiku-5-5, max_tokens: 300}
defaults:
  checks:
    - {type: llm_judge, field: text, question: "Is '{{input}}' about shipping?", expect: yes}
tests:
  - id: short
    input: ship it
  - id: long
    input: this sentence is far too long
"""


class CliJudge:
    """Judge factory for CLI tests: yes for anything mentioning 'ship', a refusal for 'refuse'."""

    def __init__(self):
        self.calls = 0

    def __call__(self, settings):
        outer = self

        class _J:
            async def judge(self, question, content, context, *, timeout):
                from prompt_ci.judge import Verdict

                outer.calls += 1
                if "refuse" in content:
                    return Verdict(None, model=settings.model, input_tokens=50, cost_usd=0.000005, error="judge refused")
                answer = "yes" if "ship" in content else "no"
                return Verdict(answer, f"Says {answer}.", settings.model, 50, 10, 0.00001)

        return _J()


def test_judge_reporting_jsonl_summary_and_terminal(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod

    judge = CliJudge()
    monkeypatch.setattr(runner_mod, "make_judge", judge)
    res = invoke(tmp_path, checked_suite(tmp_path, JUDGED_SUITE))
    assert res.exit_code == 1, res.output  # 'long' is judged "no"
    assert judge.calls == 2
    assert "total cost $0.000020 (target $0.000000, judge $0.000020)" in res.output
    assert "Judge: 2 calls, 0 cached, cost $0.000020" in res.output

    rows = [json.loads(line) for line in (tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()]
    check = rows[0]["checks"][0]
    assert check["status"] == "pass" and check["detail"] == "yes (expected yes): Says yes."
    assert check["verdict"] == {"question": "Is 'ship it' about shipping?", "answer": "yes", "reason": "Says yes.",
                                "model": "claude-haiku-5-5", "input_tokens": 50, "output_tokens": 10,
                                "cost_usd": 0.00001, "latency_ms": check["verdict"]["latency_ms"], "cached": False,
                                "error": None}
    assert rows[1]["checks"][0]["status"] == "fail" and rows[1]["cost_usd"] == 0.0  # target cost stays separate

    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["judge_calls"] == 2 and summary["judge_cached"] == 0
    assert summary["judge_cost_usd"] == pytest.approx(0.00002) and summary["target_cost_usd"] == 0.0
    assert summary["cost_usd"] == pytest.approx(0.00002)

    again = invoke(tmp_path, checked_suite(tmp_path, JUDGED_SUITE))
    assert judge.calls == 2
    assert "Judge: 0 calls, 2 cached, cost $0.000000" in again.output and "total cost $0.000000" in again.output
    assert "(judge cached)" in again.output
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["judge_calls"], summary["judge_cached"], summary["judge_cost_usd"]) == (0, 2, 0.0)


def test_judge_error_shows_error_and_exits_1(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod

    monkeypatch.setattr(runner_mod, "make_judge", CliJudge())
    suite = JUDGED_SUITE.replace("input: this sentence is far too long", "input: ship it, or refuse")
    res = invoke(tmp_path, checked_suite(tmp_path, suite))
    assert res.exit_code == 1 and "ERROR" in res.output and "judge error: judge refused" in res.output
    assert "Checks: 1/2 (50%) passed, 1 errored" in res.output
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["checks"] == {"run": 2, "passed": 1, "failed": 1, "errored": 1, "not_run": 0}
    assert summary["by_check_type"]["llm_judge"]["errored"] == 1
    assert summary["judge_calls"] == 2 and summary["judge_cost_usd"] == pytest.approx(0.000015)


def test_judge_not_run_by_max_cost_is_reported(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod

    monkeypatch.setattr(runner_mod, "make_judge", CliJudge())
    res = invoke(tmp_path, checked_suite(tmp_path, JUDGED_SUITE), "--max-cost", "0.000001", "--concurrency", "1")
    assert res.exit_code == 1, res.output
    assert "NOT RUN" in res.output and "not run: judge call not made" in res.output
    assert "did not run 1 judge check(s)" in res.output
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["stopped_by_cost"] is True and summary["judge_calls"] == 1 and summary["checks"]["not_run"] == 1


def test_dry_run_reports_judge_hits_and_misses_separately(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod

    judge = CliJudge()
    monkeypatch.setattr(runner_mod, "make_judge", judge)
    path = checked_suite(tmp_path, JUDGED_SUITE)
    res = invoke(tmp_path, path, "--dry-run")
    assert res.exit_code == 0, res.output
    assert "0 cache hits, 2 calls" in res.output
    assert "Judge: 2 judge checks: 0 cache hits, 2 calls (2 known only after the target answers)" in res.output

    invoke(tmp_path, path)  # fills both caches
    assert judge.calls == 2
    res = invoke(tmp_path, path, "--dry-run")
    assert "2 cache hits, 0 calls" in res.output and "Judge: 2 judge checks: 2 cache hits, 0 calls." in res.output

    # A new question: targets still hit, judges miss. Nothing is called by the dry run.
    (Path(path)).write_text(JUDGED_SUITE.replace("about shipping?", "about boats?"), encoding="utf-8")
    res = invoke(tmp_path, path, "--dry-run")
    assert "2 cache hits, 0 calls" in res.output and "Judge: 2 judge checks: 0 cache hits, 2 calls." in res.output
    assert judge.calls == 2 and "nothing was called" in res.output


COST_FIELDS = ("cost_usd", "target_cost_usd", "judge_cost_usd")


def test_summary_cost_fields_are_floats_when_the_run_costs_nothing(tmp_path):
    invoke(tmp_path, checked_suite(tmp_path))  # no judge checks, a free python target
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    for name in COST_FIELDS:
        assert type(summary[name]) is float and summary[name] == 0.0, name
    rows = [json.loads(line) for line in (tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(type(r["cost_usd"]) is float for r in rows)


def test_int_costs_from_custom_callers_and_judges_are_written_as_floats(tmp_path, monkeypatch):
    from prompt_ci import runner as runner_mod
    from prompt_ci.judge import Verdict
    from prompt_ci.targets import CallResult

    async def caller(target, prompt, timeout):
        return CallResult("Old pond\nfrog jumps in\nsplash", 10, 5, 0, "claude-haiku-5-5")  # int cost

    class IntJudge:
        def __init__(self, settings):
            self.settings = settings

        async def judge(self, question, content, context, *, timeout):
            return Verdict("yes", "ok", self.settings.model, 10, 2, 0)  # int cost

    monkeypatch.setattr(runner_mod, "make_anthropic_caller", lambda: caller)
    monkeypatch.setattr(runner_mod, "make_judge", IntJudge)
    for _ in range(2):  # first run: real (fake) calls; second: everything from the cache
        res = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"))
        assert res.exit_code == 0, res.output
        summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
        for name in COST_FIELDS:
            assert type(summary[name]) is float and summary[name] == 0.0, name
        rows = [json.loads(line) for line in (tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(type(r["cost_usd"]) is float for r in rows)
        verdicts = [c["verdict"] for r in rows for c in r["checks"] if c.get("verdict")]
        assert len(verdicts) == 3 and all(type(v["cost_usd"]) is float for v in verdicts)
        assert "total cost $0.000000 (target $0.000000, judge $0.000000)" in res.output


def test_invalid_suite_exits_2_with_a_clear_message(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\ntarget: {type: prompt, prompt: p.md, model: m}\ntests: [{id: a}]\n", encoding="utf-8")
    res = invoke(tmp_path, str(bad))
    assert res.exit_code == 2
    assert "target.max_tokens: is required" in res.output


def test_errors_exit_1(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "boom_mod_cli.py").write_text("def fn(i, v):\n    raise RuntimeError('nope')\n", encoding="utf-8")
    (d / "suite.yaml").write_text("name: x\ntarget: {type: python, function: 'boom_mod_cli:fn'}\ntests: [{id: a}]\n",
                                  encoding="utf-8")
    res = invoke(tmp_path, str(d / "suite.yaml"))
    assert res.exit_code == 1 and "RuntimeError: nope" in res.output and "ERROR" in res.output
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["tests"]["a"]["status"] == "error" and summary["pass_rate"] is None
