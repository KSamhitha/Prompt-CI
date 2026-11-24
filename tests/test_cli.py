import json
from pathlib import Path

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
    assert all(r["checks"] == [] for r in rows)
    assert len(list((tmp_path / "results").glob("*.jsonl"))) == 2  # <timestamp>.jsonl + latest.jsonl

    again = invoke(tmp_path, str(EXAMPLES / "python_target" / "suite.yaml"))
    assert "3 cached" in again.output


def test_haiku_dry_run_makes_no_calls(tmp_path):
    # The autouse fixture makes creating an Anthropic client fail the test.
    res = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"), "--dry-run")
    assert res.exit_code == 0, res.output
    assert "0 cache hits, 3 calls" in res.output and "nothing was called" in res.output
    assert not (tmp_path / "results").exists()


def test_haiku_checks_run(tmp_path, monkeypatch):
    from conftest import FakeCaller
    from prompt_ci import runner as runner_mod

    monkeypatch.setattr(runner_mod, "make_anthropic_caller", lambda: FakeCaller(cost=0.0001))
    res = invoke(tmp_path, str(EXAMPLES / "haiku" / "suite.yaml"))
    assert res.exit_code == 0, res.output
    row = json.loads((tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    # FakeCaller echoes the 2-line prompt, so the 3-line check fails (check-aware exit codes come next).
    assert row["checks"] == [{"type": "line_count", "params": {"equals": 3}, "status": "fail", "passed": False,
                              "detail": "2 lines (expected 3)"}]
    assert "Checks: 0/3 passed" in res.output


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
    assert res.exit_code == 1 and "RuntimeError: nope" in res.output
