from conftest import PROMPT_SUITE, FakeCaller
from prompt_ci.cache import cache_key
from prompt_ci.runner import run_suite

PROMPT = "Tell me about {{topic}}."


def run(suite, cache, caller, **kw):
    return run_suite(suite, cache=cache, prompt_caller=caller, **kw)


def test_second_run_is_all_cache_hits_at_zero_cost(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = FakeCaller(cost=0.001)
    first = run(suite, cache, caller)
    assert [r.cached for r in first.results] == [False] * 3
    assert first.total_cost == 0.003 and len(caller.prompts) == 3

    second = run(suite, cache, caller)
    assert len(caller.prompts) == 3  # no new calls
    assert all(r.cached and r.cost_usd == 0 and r.status == "ok" for r in second.results)
    assert second.results[0].output == "answer to: Tell me about apples."
    assert second.total_cost == 0


def test_changing_a_cache_file_causes_a_miss(make_suite, cache, tmp_path):
    yaml_text = PROMPT_SUITE.replace("tests:", "cache_files: [notes.txt]\ntests:")
    suite = make_suite(yaml_text, **{"prompt.md": PROMPT, "notes.txt": "v1"})
    caller = FakeCaller()
    run(suite, cache, caller)
    assert all(r.cached for r in run(suite, cache, caller).results)

    (tmp_path / "suite" / "notes.txt").write_text("v2", encoding="utf-8")
    third = run(suite, cache, caller)
    assert not any(r.cached for r in third.results)
    assert len(caller.prompts) == 6


def test_editing_the_template_causes_a_miss(make_suite, cache, tmp_path):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = FakeCaller()
    run(suite, cache, caller)
    (tmp_path / "suite" / "prompt.md").write_text("Write a poem about {{topic}}.", encoding="utf-8")
    again = run(suite, cache, caller)
    assert not any(r.cached for r in again.results)
    assert caller.prompts[-1].startswith("Write a poem")


def test_key_changes_with_each_input(make_suite):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    a, b = suite.tests[0], suite.tests[1]
    base = cache_key(suite, a)
    assert base == cache_key(suite, a)  # stable
    assert base != cache_key(suite, b)  # different vars
    suite.target.max_tokens = 51
    assert base != cache_key(suite, a)
    suite.target.max_tokens = 50
    suite.target.model = "claude-sonnet-5-5"
    assert base != cache_key(suite, a)


def test_no_cache_skips_reading_but_still_writes(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    caller = FakeCaller()
    run(suite, cache, caller)
    fresh = run(suite, cache, caller, use_cache=False)
    assert not any(r.cached for r in fresh.results) and len(caller.prompts) == 6
    # ...and what it wrote is served on the next normal run.
    caller2 = FakeCaller()
    assert all(r.cached for r in run(suite, cache, caller2).results) and caller2.prompts == []


def test_no_cache_writes_entries_for_a_fresh_cache(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    run(suite, cache, FakeCaller(), use_cache=False)
    assert all(r.cached for r in run(suite, cache, FakeCaller()).results)


def test_failed_calls_are_not_cached(make_suite, cache):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    run(suite, cache, FakeCaller(fail_on="bananas"))
    caller = FakeCaller()
    again = run(suite, cache, caller)
    assert [r.cached for r in again.results] == [True, False, True]
    assert caller.prompts == ["Tell me about bananas."]
