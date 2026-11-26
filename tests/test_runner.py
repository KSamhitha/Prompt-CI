import asyncio
import itertools
from types import SimpleNamespace

import pytest

from conftest import PROMPT_SUITE, FakeCaller
from prompt_ci.cache import Cache
from prompt_ci.runner import UnknownTestError, plan, run_suite
from prompt_ci.suite import PromptTarget
from prompt_ci.targets import parse_message

PROMPT = "Tell me about {{topic}}."
_module_ids = itertools.count()


def python_suite(make_suite, body: str, tests: str = "  - id: a\n    input: hello\n  - id: b\n    input: world\n"):
    """A python-target suite with a uniquely named module (sys.modules caches by name)."""
    mod = f"target_mod_{next(_module_ids)}"
    yaml_text = f"name: py\ntarget:\n  type: python\n  function: \"{mod}:fn\"\ntests:\n{tests}"
    return make_suite(yaml_text, **{f"{mod}.py": body})


# --- cost guard ------------------------------------------------------------------------------------


def test_max_cost_stops_new_calls_and_skips_the_rest(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = FakeCaller(cost=0.6)
    report = run_suite(suite, cache=cache, prompt_caller=caller, max_cost=1.0, concurrency=1)
    assert [r.status for r in report.results] == ["ok", "ok", "skipped"]
    assert len(caller.prompts) == 2  # 0.6 < 1.0 so the 2nd call starts; 1.2 >= 1.0 stops the 3rd
    assert report.stopped_by_cost
    assert "--max-cost" in report.results[2].error


def test_max_cost_zero_makes_no_calls_but_still_serves_cache_hits(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    run_suite(suite, cache=cache, prompt_caller=FakeCaller(), only=["a"])
    caller = FakeCaller()
    report = run_suite(suite, cache=cache, prompt_caller=caller, max_cost=0)
    assert caller.prompts == []
    assert [r.status for r in report.results] == ["ok", "skipped", "skipped"]
    assert report.results[0].cached


def test_unpriced_failure_still_counts_against_the_guard(make_suite, cache):
    class Timeouts(FakeCaller):
        async def __call__(self, target, prompt, timeout):
            self.prompts.append(prompt)
            await asyncio.sleep(10)

    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = Timeouts()
    # Worst case per timed-out call: 50 output tokens at Haiku 5.5 prices = $0.000025.
    report = run_suite(suite, cache=cache, prompt_caller=caller, timeout=0.05, max_cost=0.00002, concurrency=1)
    assert report.results[0].error == "timed out after 0.05s"
    assert [r.status for r in report.results] == ["error", "skipped", "skipped"]


# --- failures --------------------------------------------------------------------------------------


def test_failing_call_is_recorded_and_the_run_continues(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    report = run_suite(suite, cache=cache, prompt_caller=FakeCaller(fail_on="bananas"))
    by_id = {r.test_id: r for r in report.results}
    assert by_id["b"].status == "error" and "simulated API failure" in by_id["b"].error
    assert by_id["a"].status == by_id["c"].status == "ok"


def test_calls_run_concurrently_up_to_the_limit(make_suite, cache):
    in_flight = peak = 0

    class Slow(FakeCaller):
        async def __call__(self, target, prompt, timeout):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return await super().__call__(target, prompt, timeout)

    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    run_suite(suite, cache=cache, prompt_caller=Slow(), concurrency=2)
    assert peak == 2


def _message(stop_reason, text="hi", model="claude-haiku-5-5"):
    return SimpleNamespace(
        model=model, stop_reason=stop_reason, stop_details=None,
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        content=[SimpleNamespace(type="text", text=text)],
    )


def test_max_tokens_stop_is_never_a_valid_answer():
    target = PromptTarget(type="prompt", prompt="p.md", model="claude-haiku-5-5", max_tokens=200)
    r = parse_message(_message("max_tokens", "half a hai"), target)
    assert r.output is None and "max_tokens" in r.error
    assert r.cost_usd == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)  # still billed


def test_cost_is_priced_from_the_model_that_answered():
    target = PromptTarget(type="prompt", prompt="p.md", model="claude-haiku-5-5", max_tokens=200)
    r = parse_message(_message("end_turn", model="claude-sonnet-5-5"), target)
    assert r.ok and r.model == "claude-sonnet-5-5"
    assert r.cost_usd == pytest.approx((1000 * 2 + 200 * 10) / 1e6)


def test_refusal_is_an_error():
    target = PromptTarget(type="prompt", prompt="p.md", model="claude-haiku-5-5", max_tokens=200)
    assert parse_message(_message("refusal"), target).error == "model refused"


# --- python target ---------------------------------------------------------------------------------


def test_python_target_works(make_suite, cache):
    suite = python_suite(make_suite, """
        def fn(input, vars):
            return {"output": input.upper(),
                    "usage": {"input_tokens": 100, "output_tokens": 10, "model": "claude-haiku-5-5"}}
    """)
    report = run_suite(suite, cache=cache)
    assert [r.output for r in report.results] == ["HELLO", "WORLD"]
    assert report.results[0].cost_usd == pytest.approx((100 * 0.10 + 10 * 0.50) / 1e6)
    assert report.results[0].model == "claude-haiku-5-5"
    assert all(r.cached for r in run_suite(suite, cache=cache).results)


def test_python_target_async_function_and_dict_output(make_suite, cache):
    suite = python_suite(make_suite, """
        async def fn(input, vars):
            return {"output": {"len": len(input), "vars": vars}}
    """, tests="  - id: a\n    input: abc\n    vars: {k: 1}\n")
    r = run_suite(suite, cache=cache).results[0]
    assert r.status == "ok" and r.output == {"len": 3, "vars": {"k": 1}} and r.cost_usd == 0


def test_python_target_bad_return_and_exception_are_recorded(make_suite, cache):
    suite = python_suite(make_suite, """
        def fn(input, vars):
            if input == "hello":
                return "not a dict"
            raise ValueError("pipeline broke")
    """)
    a, b = run_suite(suite, cache=cache).results
    assert a.status == "error" and "output" in a.error
    assert b.status == "error" and b.error == "ValueError: pipeline broke"


def test_python_target_timeout(make_suite, cache):
    suite = python_suite(make_suite, """
        import time
        def fn(input, vars):
            time.sleep(5)
            return {"output": "late"}
    """, tests="  - id: a\n    input: x\n")
    r = run_suite(suite, cache=cache, timeout=0.1).results[0]
    assert r.error == "timed out after 0.1s"


def test_python_target_import_error_is_recorded(make_suite, cache):
    suite = make_suite("name: py\ntarget: {type: python, function: 'no_such_module_xyz:fn'}\ntests: [{id: a}]\n")
    r = run_suite(suite, cache=cache).results[0]
    assert r.status == "error" and "could not import 'no_such_module_xyz'" in r.error


def test_python_target_uses_python_path(make_suite, cache):
    mod = f"target_mod_{next(_module_ids)}"
    suite = make_suite(
        f"name: py\ntarget: {{type: python, function: '{mod}:fn', python_path: [src]}}\ntests: [{{id: a, input: q}}]\n",
        **{f"src/{mod}.py": "def fn(input, vars):\n    return {'output': input * 2}\n"},
    )
    assert run_suite(suite, cache=cache).results[0].output == "qq"


# --- selection and dry run -------------------------------------------------------------------------


def test_only_runs_one_test(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = FakeCaller()
    report = run_suite(suite, cache=cache, prompt_caller=caller, only=["b"])
    assert [r.test_id for r in report.results] == ["b"] and len(caller.prompts) == 1
    with pytest.raises(UnknownTestError, match="'zzz'"):
        run_suite(suite, cache=cache, prompt_caller=caller, only=["zzz"])


def test_dry_run_plan_makes_no_calls(make_suite, tmp_path):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    cache = Cache(tmp_path / "c")
    run_suite(suite, cache=cache, prompt_caller=FakeCaller(), only=["a"])
    items = plan(suite, cache)  # the autouse fixture fails the test if an Anthropic client is created
    assert [(i.test_id, i.cache) for i in items] == [("a", "hit"), ("b", "miss"), ("c", "miss")]
    assert {i.cache for i in plan(suite, cache, use_cache=False)} == {"miss (--no-cache)"}


def test_missing_credentials_is_a_clear_per_test_error(make_suite, cache, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-config"))
    for v in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(v, raising=False)
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    report = run_suite(suite, cache=cache)  # real caller; the fixture fails the test if a client is built
    assert [r.error for r in report.results] == [
        "no Claude API credentials: set ANTHROPIC_API_KEY in the environment or a .env file in the current folder, "
        "or point the suite's env_file at the .env that holds it"] * 3
