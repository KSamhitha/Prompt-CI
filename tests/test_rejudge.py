"""prompt-ci rejudge: re-asks only the llm_judge checks from each record's judge_request, keeps the
target output, recomputes pass/fail, supports --repeat, and writes a file calibrate can read. All
judges are fakes (Jev on an httpx2.MockTransport); no network, no real key."""

import copy
import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompt_ci.cache import Cache
from prompt_ci.cli import app
from prompt_ci.judge import JEV_DATA_NOTE, JevJudge, JudgeSettings
from prompt_ci.rejudge import NO_REQUEST_DETAIL, RejudgeError, load, load_judge_config, rejudge
from test_jev import KEY, FakeServer, Sleeps, ok_body

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "hand_labels"
JEV = JudgeSettings("typesafe/jev-1.14", provider="openrouter-jev", threshold=0.5)
cli = CliRunner()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    """The hand-labels example (3 roasts x 2 judge questions, written by the real runner), plus a
    non-judge check on every row, and one more row whose judge check never reached the judge."""
    rows = read(EXAMPLE / "results.jsonl")
    for row in rows:
        row["checks"].insert(0, {"type": "max_words", "params": {"field": "roast", "max": 80}, "status": "pass",
                                 "passed": True, "detail": "21 words"})
    rows.append({"run_id": rows[0]["run_id"], "suite": rows[0]["suite"], "test_id": "broken", "status": "ok",
                 "output": {"nope": 1}, "checks": [{"type": "llm_judge", "params": {"field": "roast",
                 "question": "Q?", "expect": "no"}, "status": "fail", "passed": False,
                 "detail": "field 'roast' not found", "verdict": None}]})
    path = tmp_path / "results.jsonl"
    write_rows(path, rows)
    return path


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)


def factory(server):
    return lambda settings: JevJudge(settings, client=server.client(), sleep=Sleeps())


def run_rejudge(results, server, tmp_path, settings=JEV, **kw):
    loaded = load(results, settings)
    kw.setdefault("cache", Cache(tmp_path / "cache"))
    return rejudge(loaded, settings, results.name, judge_factory=factory(server), **kw)


# --- config ----------------------------------------------------------------------------------------


def test_judge_config_from_a_file_inline_yaml_or_a_suite(tmp_path):
    assert load_judge_config(str(EXAMPLE / "jev.yaml")) == JEV
    assert load_judge_config("{provider: openrouter-jev, model: typesafe/jev-1.14, threshold: 0.5}") == JEV
    suite = tmp_path / "suite.yaml"
    suite.write_text("name: x\njudge:\n  model: claude-haiku-5-5\n  max_tokens: 300\n", encoding="utf-8")
    assert load_judge_config(str(suite)) == JudgeSettings("claude-haiku-5-5", 300)


@pytest.mark.parametrize("value, error", [
    ("missing.yaml", "file not found"),
    ("[1, 2]", "expected a judge section"),
    ("{provider: openrouter-jev, model: typesafe/jev-1.14, thinking: disabled}", "thinking: not used"),
    ("{provider: openrouter-jev, model: ~typesafe/jev-latest}", "pin a version"),
    ("{model: claude-haiku-5-5, colour: red}", "colour"),
])
def test_bad_judge_config(value, error):
    with pytest.raises(RejudgeError, match=error):
        load_judge_config(value)


# --- what changes ----------------------------------------------------------------------------------


def test_rejudge_keeps_target_output_and_judge_request_and_only_replaces_judge_checks(results, tmp_path, key):
    before = read(results)
    server = FakeServer(ok_body(0.7))
    report = run_rejudge(results, server, tmp_path)
    after = report.rows
    assert len(server.requests) == 6  # 3 rows x 2 questions; "broken" never reached a judge
    for old, new in zip(before, after, strict=True):
        assert new["rejudged_from"]["run_id"] == old["run_id"] and new["run_id"] != old["run_id"]
        assert new["rejudged_from"]["judge"] == {"provider": "openrouter-jev", "model": "typesafe/jev-1.14",
                                                 "threshold": 0.5, "repeat": 1}
        for k in old:
            if k not in ("run_id", "checks"):
                assert new[k] == old[k], k  # output, status, target cost, model... untouched
        for oc, nc in zip(old["checks"], new["checks"], strict=True):
            if oc["type"] != "llm_judge" or not oc.get("verdict"):
                assert nc == oc  # other checks, and a judge check that was never asked, are untouched
                continue
            assert nc["judge_request"] == oc["judge_request"] and nc["params"] == oc["params"]
            assert nc["verdict"]["p_yes"] == 0.7 and nc["verdict"]["answer"] == "yes"
            assert nc["verdict"]["provider"] == "openrouter-jev" and nc["verdict"]["reason"] == ""
            # expect was `no` (stored by YAML as false), so a yes now fails
            assert nc["status"] == "fail" and nc["passed"] is False and "(no reason: Jev)" in nc["detail"]
            assert "repeats" not in nc


def test_rejudge_asks_exactly_what_the_original_judge_saw(results, tmp_path, key):
    server = FakeServer(ok_body())
    run_rejudge(results, server, tmp_path)
    originals = [c["judge_request"] for r in read(results) for c in r["checks"] if c.get("judge_request")]
    sent = server.bodies()
    by_content = {(b["state"]["content"], b["questions"]["q"]["instructions"]): b for b in sent}
    for req in originals:
        body = by_content[(req["content"], f"{req['question']}\n\n{JEV_DATA_NOTE}")]
        assert body["state"].get("input") == req["input"]
        if req["evidence"]:
            assert set(body["state"]["evidence"]) == set(req["evidence"])
        else:
            assert "evidence" not in body["state"]


def test_pass_fail_is_recomputed_from_expect(results, tmp_path, key):
    report = run_rejudge(results, FakeServer(ok_body(0.1)), tmp_path)
    judged = [c for r in report.rows for c in r["checks"] if c["type"] == "llm_judge" and c.get("verdict")]
    assert all(c["status"] == "pass" and c["verdict"]["answer"] == "no" for c in judged)
    assert report.ok and report.calls == 6 and report.cost == pytest.approx(6 * 0.00002)


def test_a_judge_error_is_a_check_error(results, tmp_path, key):
    report = run_rejudge(results, FakeServer((200, {"answers": {"q": {"type": "refusal"}}})), tmp_path)
    assert report.count("error") == 6 and not report.ok and report.errors == 6


def test_checks_without_judge_request_become_not_run(results, tmp_path, key):
    rows = read(results)
    for c in rows[0]["checks"]:
        c.pop("judge_request", None)
    write_rows(results, rows)
    report = run_rejudge(results, FakeServer(ok_body()), tmp_path)
    first = [c for c in report.rows[0]["checks"] if c["type"] == "llm_judge"]
    assert all(c["status"] == "not run" and c["verdict"] is None and c["detail"] == NO_REQUEST_DETAIL for c in first)
    assert report.calls == 4


def test_max_cost_stops_judge_calls(results, tmp_path, key):
    server = FakeServer(ok_body(cost=0.01))
    report = run_rejudge(results, server, tmp_path, max_cost=0.015, concurrency=1)
    assert len(server.requests) == 2 and report.stopped_by_cost and not report.ok
    assert report.count("not run") == 4


# --- cache and --repeat ----------------------------------------------------------------------------


class Counter:
    """p_yes goes 0.9, 0.1, 0.9, 0.1, ... per request, so repeats can disagree."""

    def __init__(self):
        self.n = 0

    def __call__(self, request):
        self.n += 1
        return ok_body(0.9 if self.n % 2 else 0.1)


def test_rejudge_uses_the_judge_cache(results, tmp_path, key):
    server = FakeServer(ok_body())
    run_rejudge(results, server, tmp_path)
    report = run_rejudge(results, server, tmp_path)
    assert len(server.requests) == 6 and report.cached == 6 and report.calls == 0 and report.cost == 0.0


def test_repeat_bypasses_the_cache_for_answers_2_to_n_and_records_every_answer(results, tmp_path, key):
    cache = Cache(tmp_path / "cache")
    first = FakeServer(ok_body(0.8))
    run_rejudge(results, first, tmp_path, cache=cache)  # fills the cache with p_yes 0.8
    cached_files = sorted((tmp_path / "cache" / "judge").glob("*.json"))
    snapshot = [p.read_text(encoding="utf-8") for p in cached_files]

    server = FakeServer(Counter())
    report = run_rejudge(results, server, tmp_path, cache=cache, repeat=3)
    assert len(server.requests) == 6 * 2  # answer 1 from the cache, answers 2 and 3 are calls
    assert report.cached == 6 and report.calls == 12 and report.repeat_calls == 12
    for row in report.rows[:3]:
        for c in (c for c in row["checks"] if c["type"] == "llm_judge"):
            assert [r["cached"] for r in c["repeats"]] == [True, False, False]
            assert c["repeats"][0] == c["verdict"] and c["verdict"]["p_yes"] == 0.8
            assert {r["p_yes"] for r in c["repeats"][1:]} == {0.9, 0.1}
            assert row["rejudged_from"]["judge"]["repeat"] == 3
    # Repeats never touch the cache: same files, same contents.
    assert sorted((tmp_path / "cache" / "judge").glob("*.json")) == cached_files
    assert [p.read_text(encoding="utf-8") for p in cached_files] == snapshot


def test_repeat_with_no_cache_calls_every_time(results, tmp_path, key):
    server = FakeServer(ok_body())
    run_rejudge(results, server, tmp_path)
    report = run_rejudge(results, server, tmp_path, repeat=2, use_cache=False)
    assert report.calls == 12 and report.cached == 0


def test_changing_the_threshold_on_rejudge_costs_nothing(results, tmp_path, key):
    server = FakeServer(ok_body(0.6))
    run_rejudge(results, server, tmp_path)
    strict = JudgeSettings("typesafe/jev-1.14", provider="openrouter-jev", threshold=0.7)
    report = run_rejudge(results, server, tmp_path, settings=strict)
    assert len(server.requests) == 6 and report.cached == 6
    judged = [c for r in report.rows for c in r["checks"] if c["type"] == "llm_judge" and c.get("verdict")]
    assert all(c["verdict"]["answer"] == "no" and c["verdict"]["threshold"] == 0.7 for c in judged)


# --- CLI -------------------------------------------------------------------------------------------


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """Run from an empty folder, so the CLI's cwd .env lookup can't find a real .env."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def invoke(*args):
    res = cli.invoke(app, ["rejudge", *args], env={"COLUMNS": "200"})
    res.flat = " ".join(res.output.split())  # Rich may wrap long lines
    return res


def our_text_is_ascii(output: str) -> bool:
    """Rich draws its own table borders (ASCII on a cp1252 console); everything else must be ASCII."""
    return all(ch.isascii() or "─" <= ch <= "╿" for ch in output)


def test_dry_run_on_the_example_shows_calls_and_cost_and_writes_nothing(in_tmp):
    out = in_tmp / "new.jsonl"
    res = invoke(str(EXAMPLE / "results.jsonl"), "--judge-config", str(EXAMPLE / "jev.yaml"), "--out", str(out),
                 "--repeat", "2", "--dry-run", "--cache-dir", str(in_tmp / "cache"))
    assert res.exit_code == 0, res.output
    assert "Would re-judge: 6 judge checks x 2 answers: 0 cache hits, 12 calls" in res.flat
    assert "estimated cost up to $0.000" in res.flat and "openrouter-jev typesafe/jev-1.14" in res.flat
    assert "OPENROUTER_API_KEY" in res.flat  # no key here: the dry run says a real run needs one
    assert "nothing was called" in res.flat and not out.exists()
    assert our_text_is_ascii(res.output)


def test_no_key_is_a_clear_error(in_tmp):
    res = invoke(str(EXAMPLE / "results.jsonl"), "--judge-config", str(EXAMPLE / "jev.yaml"),
                 "--out", str(in_tmp / "new.jsonl"), "--cache-dir", str(in_tmp / "cache"))
    assert res.exit_code == 2
    assert "OPENROUTER_API_KEY" in res.flat and "env_file" in res.flat and "--env-file" in res.flat
    assert not (in_tmp / "new.jsonl").exists()


@pytest.mark.parametrize("args, error", [
    (["--judge-config", "{model: claude-haiku-5-5}"], "--out is required"),
    (["--judge-config", "{provider: nope, model: x}", "--out", "x.jsonl"], "provider"),
    (["--judge-config", "{provider: openrouter-jev, model: typesafe/jev-1.14}", "--out", "x.jsonl",
      "--env-file", "missing.env"], "file not found"),
])
def test_bad_arguments_exit_2(in_tmp, args, error):
    res = invoke(str(EXAMPLE / "results.jsonl"), *args)
    assert res.exit_code == 2 and error in res.flat, res.output


def test_out_must_not_be_the_input(in_tmp):
    copy_ = in_tmp / "r.jsonl"
    shutil.copy(EXAMPLE / "results.jsonl", copy_)
    res = invoke(str(copy_), "--judge-config", str(EXAMPLE / "jev.yaml"), "--out", str(copy_))
    assert res.exit_code == 2 and "new file" in res.flat


def test_cli_rejudge_with_env_file_writes_a_file_calibrate_reads(in_tmp, monkeypatch):
    import prompt_ci.judge

    server = FakeServer(ok_body(0.3))
    monkeypatch.setattr(prompt_ci.judge, "_new_http_client", server.client)
    (in_tmp / "keys.env").write_text(f"OPENROUTER_API_KEY={KEY}\n", encoding="utf-8")
    out = in_tmp / "rejudged.jsonl"
    res = invoke(str(EXAMPLE / "results.jsonl"), "--judge-config", str(EXAMPLE / "jev.yaml"), "--out", str(out),
                 "--env-file", "keys.env", "--cache-dir", str(in_tmp / "cache"))
    assert res.exit_code == 0, res.output
    assert "env: loaded keys.env (1 variable: OPENROUTER_API_KEY)" in res.flat
    assert "6 calls (6 first answers, 0 repeats), 0 cached, 0 errors, cost $0.000120" in res.flat
    assert server.requests[0].headers["authorization"] == f"Bearer {KEY}"
    text = out.read_text(encoding="utf-8")
    assert KEY not in res.output and KEY not in text
    assert our_text_is_ascii(res.output)

    cal = cli.invoke(app, ["calibrate", str(out), str(EXAMPLE / "labels.jsonl")], env={"COLUMNS": "200"})
    assert cal.exit_code == 0, cal.output
    assert "0 stale" in cal.output  # same test ids, check names and content: labels still match


def test_rejudge_input_file_is_not_modified(results, tmp_path, key):
    before = results.read_text(encoding="utf-8")
    run_rejudge(results, FakeServer(ok_body()), tmp_path)
    assert results.read_text(encoding="utf-8") == before


def test_repeats_from_an_earlier_rejudge_are_replaced(results, tmp_path, key):
    report = run_rejudge(results, FakeServer(ok_body()), tmp_path, repeat=2)
    once = tmp_path / "once.jsonl"
    write_rows(once, copy.deepcopy(report.rows))
    again = run_rejudge(once, FakeServer(ok_body()), tmp_path, repeat=1)
    assert not any("repeats" in c for r in again.rows for c in r["checks"])
