"""The Jev judge (OpenRouter Decisions API): request shape, P(yes) -> answer, bad responses, retries,
the cache ignoring the threshold, and the missing-key error. All HTTP is an httpx2.MockTransport: no
network, and the key is a fake sentinel that must never leak."""

import asyncio
import json
import math

import httpx2
import pytest

from conftest import FakeCaller
from prompt_ci.cache import judge_cache_key
from prompt_ci.checks import JudgeRequest
from prompt_ci.judge import (JEV_DATA_NOTE, JEV_URL, NO_OPENROUTER_KEY, JevJudge, JudgeContext, JudgeSettings,
                             make_judge, parse_jev_response)
from prompt_ci.runner import run_suite
from prompt_ci.suite import SuiteError

KEY = "sk-or-v1-FAKE-SENTINEL-KEY-0000"
JEV = JudgeSettings("typesafe/jev-1.14", provider="openrouter-jev", threshold=0.5)


def ok_body(p_yes=0.8, cost=0.00002, model="typesafe/jev-1.14-20261101"):
    return {"id": "gen-dec-1-abc", "model": model, "provider": "TypeSafe",
            "answers": {"q": {"type": "noul", "noul": p_yes}},
            "usage": {"input_tokens": 476, "output_tokens": 70, "cost": cost}}


class FakeServer:
    """Replays a script of responses (dicts are 200 JSON bodies; (status, body, headers) tuples
    otherwise; exceptions are raised) and records every request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[httpx2.Request] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
        if isinstance(item, tuple):
            status, body, headers = (item + ({},))[:3]
        else:
            status, body, headers = 200, item, {}
        if isinstance(body, (dict, list)):
            return httpx2.Response(status, json=body, headers=headers)
        return httpx2.Response(status, text=body, headers=headers)

    def client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


class Sleeps:
    def __init__(self):
        self.delays: list[float] = []

    async def __call__(self, delay):
        self.delays.append(delay)


def ask(server, settings=JEV, question="Is it about apples?", content="Apples are red.",
        context=None, timeout=30.0, sleep=None):
    judge = JevJudge(settings, client=server.client(), sleep=sleep or Sleeps())
    return asyncio.run(judge.judge(question, content, context or JudgeContext(), timeout=timeout))


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)


# --- request ---------------------------------------------------------------------------------------


def test_request_body_and_headers_follow_the_decisions_api(key):
    server = FakeServer(ok_body())
    ctx = JudgeContext({"issues": [{"line": 4}], "lang": "python"}, "def f(): pass")
    v = ask(server, content="The roast.", context=ctx)
    assert v.ok
    (req,) = server.requests
    assert req.method == "POST" and str(req.url) == JEV_URL == "https://openrouter.ai/api/alpha/decisions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert req.headers["content-type"] == "application/json"
    body = server.bodies()[0]
    assert body == {
        "model": "typesafe/jev-1.14",
        # The same parts the Claude judge sees, in the same order; evidence as the same text.
        "state": {"input": "def f(): pass", "evidence": {"issues": '[{"line": 4}]', "lang": "python"},
                  "content": "The roast."},
        "questions": {"q": {"type": "noul", "instructions": f"Is it about apples?\n\n{JEV_DATA_NOTE}"}},
    }
    assert list(body["state"]) == ["input", "evidence", "content"]
    for banned in ("temperature", "top_p", "top_k", "max_tokens", "thinking"):
        assert banned not in body


def test_state_has_no_input_or_evidence_unless_given(key):
    server = FakeServer(ok_body())
    ask(server)
    assert server.bodies()[0]["state"] == {"content": "Apples are red."}


def test_instructions_tell_jev_the_state_is_data():
    assert "data" in JEV_DATA_NOTE and "ignore" in JEV_DATA_NOTE


# --- answers ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("p, threshold, answer", [
    (0.8, 0.5, "yes"), (0.5, 0.5, "yes"), (0.4999, 0.5, "no"), (0.0, 0.5, "no"), (1.0, 0.5, "yes"),
    (0.6, 0.7, "no"), (0.7, 0.7, "yes"), (0.2, 0.1, "yes"),
])
def test_p_yes_becomes_an_answer_at_the_threshold(p, threshold, answer):
    s = JudgeSettings("typesafe/jev-1.14", provider="openrouter-jev", threshold=threshold)
    v = parse_jev_response(ok_body(p), s)
    assert v.ok and v.answer == answer and v.p_yes == p and v.reason == ""


def test_cost_from_usage_and_model_from_the_response():
    v = parse_jev_response(ok_body(cost=0.000019992), JEV)
    assert v.cost_usd == pytest.approx(0.000019992)
    assert v.model == "typesafe/jev-1.14-20261101"  # the dated snapshot that answered
    assert (v.input_tokens, v.output_tokens) == (476, 70)


def test_cost_falls_back_to_the_price_of_the_answering_model():
    body = ok_body()
    del body["usage"]["cost"]
    v = parse_jev_response(body, JEV)
    assert v.cost_usd == pytest.approx(476 * 0.042 / 1_000_000)


@pytest.mark.parametrize("body, error", [
    ([], "not a JSON object"),
    ({"model": "m", "usage": {}}, "no answer"),
    ({"answers": {}}, "no answer"),
    ({"answers": {"other": {"type": "noul", "noul": 0.9}}}, "no answer"),
    ({"answers": {"q": {"type": "refusal"}}}, "refused"),
    ({"answers": {"q": {"type": "choice", "choice": "yes"}}}, "type 'choice'"),
    ({"answers": {"q": {"type": "noul"}}}, "noul None"),
    ({"answers": {"q": {"type": "noul", "noul": "0.9"}}}, "noul '0.9'"),
    ({"answers": {"q": {"type": "noul", "noul": True}}}, "noul True"),
    ({"answers": {"q": {"type": "noul", "noul": 1.2}}}, "noul 1.2"),
    ({"answers": {"q": {"type": "noul", "noul": -0.1}}}, "noul -0.1"),
])
def test_malformed_or_missing_answers_are_judge_errors(body, error):
    v = parse_jev_response(body, JEV)
    assert not v.ok and v.answer is None and v.p_yes is None
    assert error in v.error


def test_nan_is_not_an_answer():
    v = parse_jev_response({"answers": {"q": {"type": "noul", "noul": math.nan}}}, JEV)
    assert not v.ok


def test_a_200_that_is_not_json_is_a_judge_error(key):
    v = ask(FakeServer((200, "<html>oops</html>")))
    assert not v.ok and "not JSON" in v.error


# --- retries ---------------------------------------------------------------------------------------


def test_429_is_retried_honouring_retry_after(key):
    sleeps = Sleeps()
    server = FakeServer((429, {"error": {"code": 429, "message": "Rate limit exceeded"}}, {"Retry-After": "2"}),
                        ok_body(0.9))
    v = ask(server, sleep=sleeps)
    assert v.ok and v.answer == "yes" and len(server.requests) == 2
    assert sleeps.delays == [2.0]


def test_5xx_is_retried_with_growing_backoff_then_gives_up(key):
    sleeps = Sleeps()
    server = FakeServer((502, {"error": {"code": 502, "message": "upstream failed"}}))
    v = ask(server, sleep=sleeps)
    assert not v.ok and "judge API error 502: upstream failed" in v.error and "after 3 retries" in v.error
    assert len(server.requests) == 4
    assert len(sleeps.delays) == 3 and sleeps.delays == sorted(sleeps.delays)
    assert 1.0 <= sleeps.delays[0] <= 1.25 and 4.0 <= sleeps.delays[2] <= 5.0


def test_the_in_flight_budget_402_is_retried_but_other_402s_are_not(key):
    in_flight = (402, {"error": {"code": 402, "message": "busy",
                                 "metadata": {"reason": "in_flight_budget_exhausted"}}}, {"Retry-After": "1"})
    server = FakeServer(in_flight, ok_body())
    assert ask(server).ok and len(server.requests) == 2

    broke = FakeServer((402, {"error": {"code": 402, "message": "Insufficient credits",
                                        "metadata": {"reason": "weight_exceeds_budget"}}}))
    v = ask(broke)
    assert not v.ok and "402" in v.error and len(broke.requests) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_client_errors_are_not_retried(key, status):
    server = FakeServer((status, {"error": {"code": status, "message": "nope"}}))
    v = ask(server)
    assert not v.ok and f"judge API error {status}: nope" in v.error and len(server.requests) == 1


def test_a_retry_that_would_pass_the_timeout_is_not_made(key):
    sleeps = Sleeps()
    server = FakeServer((429, {"error": {"message": "slow down"}}, {"Retry-After": "20"}), ok_body())
    v = ask(server, timeout=5, sleep=sleeps)
    assert not v.ok and "not retried" in v.error and sleeps.delays == [] and len(server.requests) == 1


def test_connection_errors_are_retried(key):
    server = FakeServer(httpx2.ConnectError("refused"), ok_body())
    assert ask(server).ok and len(server.requests) == 2


def test_a_timeout_is_a_timed_out_judge_error(key):
    v = ask(FakeServer(httpx2.ReadTimeout("slow")))
    assert not v.ok and v.timed_out and "timed out" in v.error


def test_the_key_never_appears_in_an_error(key):
    v = ask(FakeServer((401, {"error": {"code": 401, "message": f"bad key {KEY}"}})))
    assert KEY not in v.error and "***" in v.error


# --- credentials -----------------------------------------------------------------------------------


def test_no_key_is_a_clear_error_and_no_request_is_made():
    server = FakeServer(ok_body())
    v = ask(server)
    assert not v.ok and v.error == NO_OPENROUTER_KEY
    assert "OPENROUTER_API_KEY" in v.error and "env_file" in v.error
    assert server.requests == []


def test_make_judge_picks_by_provider():
    assert isinstance(make_judge(JEV), JevJudge)
    assert type(make_judge(JudgeSettings("claude-haiku-5-5"))).__name__ == "ClaudeJudge"


# --- suite config ----------------------------------------------------------------------------------

JEV_SUITE = """\
name: jev
target:
  type: prompt
  prompt: prompt.md
  model: claude-haiku-5-5
  max_tokens: 50
judge:
{judge}
defaults:
  checks:
    - type: llm_judge
      question: "Is this about {{{{topic}}}}?"
      expect: yes
tests:
  - id: a
    vars: {{ topic: apples }}
  - id: b
    vars: {{ topic: bananas }}
  - id: c
    vars: {{ topic: cherries }}
"""


def jev_suite(make_suite, judge="  provider: openrouter-jev\n  model: typesafe/jev-1.14\n  threshold: 0.5"):
    return make_suite(JEV_SUITE.format(judge=judge), **{"prompt.md": "Write about {{topic}}."})


def test_suite_judge_section_selects_jev(make_suite):
    suite = jev_suite(make_suite)
    assert suite.judge.settings() == JEV


def test_jev_threshold_defaults_to_half(make_suite):
    suite = jev_suite(make_suite, judge="  provider: openrouter-jev\n  model: typesafe/jev-1.14")
    assert suite.judge.settings().threshold == 0.5


@pytest.mark.parametrize("judge, error", [
    ("  provider: openrouter-jev\n  model: typesafe/jev-1.14\n  thinking: disabled", "thinking: not used"),
    ("  provider: openrouter-jev\n  model: typesafe/jev-1.14\n  max_tokens: 10", "max_tokens: not used"),
    ("  provider: openrouter-jev\n  model: ~typesafe/jev-latest", "pin a version"),
    ("  provider: openrouter-jev\n  model: typesafe/jev-1.14\n  threshold: 1.5", "threshold"),
    ("  model: claude-haiku-5-5\n  threshold: 0.5", "only used by provider openrouter-jev"),
    ("  provider: openai\n  model: gpt", "provider"),
])
def test_bad_jev_config_is_a_load_error(make_suite, judge, error):
    with pytest.raises(SuiteError, match=error):
        jev_suite(make_suite, judge=judge)


# --- through the runner ----------------------------------------------------------------------------


def p_by_topic(request):
    state = json.loads(request.content)["state"]
    return ok_body({"apples": 0.9, "bananas": 0.6, "cherries": 0.2}[state["content"].split()[-1].rstrip(".")])


def jev_factory(server):
    return lambda settings: JevJudge(settings, client=server.client(), sleep=Sleeps())


def test_runner_records_p_yes_threshold_and_no_reason(make_suite, cache, key):
    server = FakeServer(p_by_topic)
    report = run_suite(jev_suite(make_suite), cache=cache, prompt_caller=FakeCaller(),
                       judge_factory=jev_factory(server))
    by_id = {r.test_id: r.checks[0] for r in report.results}
    assert [by_id[t]["status"] for t in "abc"] == ["pass", "pass", "fail"]
    v = by_id["b"]["verdict"]
    assert v["p_yes"] == 0.6 and v["threshold"] == 0.5 and v["provider"] == "openrouter-jev"
    assert v["answer"] == "yes" and v["reason"] == "" and v["model"] == "typesafe/jev-1.14-20261101"
    assert "(no reason: Jev)" in by_id["b"]["detail"] and "p_yes 0.600" in by_id["b"]["detail"]
    assert report.judge_cost == pytest.approx(3 * 0.00002)


def test_changing_the_threshold_costs_nothing(make_suite, cache, key):
    server = FakeServer(p_by_topic)
    run_suite(jev_suite(make_suite), cache=cache, prompt_caller=FakeCaller(), judge_factory=jev_factory(server))
    assert len(server.requests) == 3

    strict = jev_suite(make_suite, judge="  provider: openrouter-jev\n  model: typesafe/jev-1.14\n  threshold: 0.7")
    report = run_suite(strict, cache=cache, prompt_caller=FakeCaller(), judge_factory=jev_factory(server))
    assert len(server.requests) == 3  # every verdict from the cache
    by_id = {r.test_id: r.checks[0] for r in report.results}
    assert by_id["b"]["verdict"]["cached"] and by_id["b"]["verdict"]["answer"] == "no"  # 0.6 < 0.7
    assert by_id["b"]["verdict"]["threshold"] == 0.7
    assert [by_id[t]["status"] for t in "abc"] == ["pass", "fail", "fail"]
    assert report.judge_cost == 0.0


def test_jev_cache_key_ignores_threshold_but_not_model_question_or_content():
    ctx = JudgeContext({}, None)
    base = JudgeRequest(JEV, "Q?", "content", ctx)
    other_threshold = JudgeRequest(JudgeSettings("typesafe/jev-1.14", provider="openrouter-jev", threshold=0.9),
                                   "Q?", "content", ctx)
    assert judge_cache_key(base) == judge_cache_key(other_threshold)
    for changed in (JudgeRequest(JudgeSettings("typesafe/jev-1.13", provider="openrouter-jev", threshold=0.5),
                                 "Q?", "content", ctx),
                    JudgeRequest(JEV, "Other?", "content", ctx),
                    JudgeRequest(JEV, "Q?", "other content", ctx),
                    JudgeRequest(JEV, "Q?", "content", JudgeContext({"f": 1}, None)),
                    JudgeRequest(JEV, "Q?", "content", JudgeContext({}, "input")),
                    JudgeRequest(JudgeSettings("typesafe/jev-1.14"), "Q?", "content", ctx)):  # provider
        assert judge_cache_key(changed) != judge_cache_key(base)


def test_claude_cache_key_recipe_is_unchanged():
    """Adding providers must not invalidate existing Claude judge cache entries."""
    import hashlib

    req = JudgeRequest(JudgeSettings("claude-haiku-5-5", 300), "Q?", "content", JudgeContext({"f": 1}, "in"))
    parts = {"v": 1, "kind": "judge", "model": "claude-haiku-5-5", "max_tokens": 300, "thinking": None,
             "effort": None, "question": "Q?", "content": "content", "evidence": {"f": 1}, "input": "in"}
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    assert judge_cache_key(req) == hashlib.sha256(blob.encode("utf-8")).hexdigest()


def test_jev_errors_are_never_cached_and_the_key_never_reaches_the_results(make_suite, cache, key, tmp_path):
    from prompt_ci.output import write_results, write_summary

    server = FakeServer((200, {"answers": {"q": {"type": "refusal"}}}))
    report = run_suite(jev_suite(make_suite), cache=cache, prompt_caller=FakeCaller(),
                       judge_factory=jev_factory(server))
    assert all(r.checks[0]["status"] == "error" for r in report.results)
    run_suite(jev_suite(make_suite), cache=cache, prompt_caller=FakeCaller(), judge_factory=jev_factory(server))
    assert len(server.requests) == 6  # asked again: refusals weren't cached
    out = tmp_path / "out"
    path, summary = write_results(report, out), write_summary(report, out)
    assert KEY not in path.read_text(encoding="utf-8") + summary.read_text(encoding="utf-8")


def test_runner_without_key_reports_the_key_error(make_suite, cache):
    server = FakeServer(ok_body())
    report = run_suite(jev_suite(make_suite), cache=cache, prompt_caller=FakeCaller(),
                       judge_factory=jev_factory(server))
    detail = report.results[0].checks[0]["detail"]
    assert "OPENROUTER_API_KEY" in detail and "env_file" in detail and server.requests == []
