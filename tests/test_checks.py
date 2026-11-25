import itertools
import json

import pytest

from conftest import PROMPT_SUITE, FakeCaller
from prompt_ci.cache import cache_key
from prompt_ci.checks import REGISTRY, CheckConfigError, CheckEnv, FieldError, build_check, select_field
from prompt_ci.runner import run_suite
from prompt_ci.suite import SuiteError

_ids = itertools.count()


@pytest.fixture
def env(tmp_path):
    return CheckEnv(tmp_path)


def run(env, type_, output, *, test=None, context=None, **params):
    check = build_check(type_, params, env)
    return check.run(output, test, context or {"input": "", "vars": {}, "test_id": "t"})


def passes(env, type_, output, **params) -> bool:
    return run(env, type_, output, **params).passed


# --- field paths -----------------------------------------------------------------------------------

NESTED = {"roast": "Nice code", "score": 7, "issues": [{"source": "ruff", "line": 3}, {"source": "mypy"}]}


@pytest.mark.parametrize("path, expected", [
    ("roast", "Nice code"), ("score", 7), ("issues.0.source", "ruff"), ("issues.1", {"source": "mypy"}),
])
def test_field_paths_into_nested_dicts_and_lists(path, expected):
    assert select_field(NESTED, path) == expected
    assert select_field(json.dumps(NESTED), path) == expected  # a JSON string is parsed first


@pytest.mark.parametrize("path, reason", [
    ("nope", "has no key 'nope'"), ("issues.5.source", r"has 2 item\(s\), no index 5"),
    ("issues.x", "must be an index"), ("score.value", "is number, not an object or list"),
])
def test_missing_field_explains_why(path, reason):
    with pytest.raises(FieldError, match=reason):
        select_field(NESTED, path)


def test_missing_field_fails_the_check_instead_of_crashing(env):
    r = run(env, "contains", NESTED, field="issues.9.source", value="ruff")
    assert not r.passed and "not found" in r.detail


def test_field_on_invalid_json_fails_the_check(env):
    r = run(env, "equals", "not json {", field="score", value=7)
    assert not r.passed and "not valid JSON" in r.detail


def test_no_field_checks_the_whole_output(env):
    assert passes(env, "contains", "Hello World", value="world")


# --- json_valid / json_schema ----------------------------------------------------------------------


def test_json_valid(env):
    assert passes(env, "json_valid", '{"a": [1, 2]}')
    assert passes(env, "json_valid", {"already": "a dict"})
    assert passes(env, "json_valid", '{"roast": "plain text"}', field="roast")  # field found = valid JSON
    assert not passes(env, "json_valid", '{"roast": ', field="roast")
    bad = run(env, "json_valid", '{"a": ')
    assert not bad.passed and "line 1" in bad.detail
    empty = run(env, "json_valid", "")
    assert not empty.passed and "empty" in empty.detail


def test_json_schema(env, tmp_path):
    schema = {"type": "object", "required": ["score"], "properties": {"score": {"type": "integer", "maximum": 10}}}
    (tmp_path / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    assert passes(env, "json_schema", '{"score": 7}', schema="schema.json")
    assert passes(env, "json_schema", {"score": 7}, schema="schema.json")
    r = run(env, "json_schema", {"score": 11}, schema="schema.json")
    assert not r.passed and "score" in r.detail and "maximum" in r.detail
    r = run(env, "json_schema", "nope", schema="schema.json")
    assert not r.passed and "not valid JSON" in r.detail
    # field selects the value to validate
    sub = {"type": "string"}
    (tmp_path / "sub.json").write_text(json.dumps(sub), encoding="utf-8")
    assert passes(env, "json_schema", NESTED, schema="sub.json", field="roast")


def test_json_schema_file_problems_are_load_errors(env, tmp_path):
    with pytest.raises(CheckConfigError, match="file not found"):
        build_check("json_schema", {"schema": "missing.json"}, env)
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(CheckConfigError, match="not valid JSON"):
        build_check("json_schema", {"schema": "bad.json"}, env)
    (tmp_path / "wrong.json").write_text('{"type": 5}', encoding="utf-8")
    with pytest.raises(CheckConfigError, match="not a valid JSON Schema"):
        build_check("json_schema", {"schema": "wrong.json"}, env)


# --- contains / not_contains / regex ---------------------------------------------------------------


def test_contains_and_not_contains(env):
    assert passes(env, "contains", "Hello World", value="WORLD")
    assert not passes(env, "contains", "Hello World", value="WORLD", case_sensitive=True)
    assert not passes(env, "contains", "", value="x")
    r = run(env, "contains", "Hello", value="bye")
    assert "'bye' not found" in r.detail
    assert passes(env, "not_contains", "Hello", value="bye")
    assert not passes(env, "not_contains", "Hello", value="HELLO")
    assert passes(env, "not_contains", "Hello", value="HELLO", case_sensitive=True)
    assert passes(env, "not_contains", "", value="x")


def test_contains_on_a_dict_searches_its_json_text(env):
    assert passes(env, "contains", NESTED, value="mypy")


def test_regex_match_and_absent(env):
    assert passes(env, "regex_match", "score: 7/10", pattern=r"\d+/10")
    assert not passes(env, "regex_match", "", pattern=r"\w")
    r = run(env, "regex_absent", "contains a TODO here", pattern="TODO|FIXME")
    assert not r.passed and "'TODO'" in r.detail
    assert passes(env, "regex_absent", "", pattern="TODO")


def test_bad_regex_is_a_load_error(env):
    with pytest.raises(CheckConfigError, match="invalid regular expression"):
        build_check("regex_match", {"pattern": "(unclosed"}, env)


# --- word and line counts --------------------------------------------------------------------------


def test_word_counts(env):
    assert passes(env, "max_words", "one two three", n=3)
    assert not passes(env, "max_words", "one two three four", n=3)
    assert passes(env, "max_words", "", n=0)
    assert passes(env, "min_words", "one two", n=2)
    r = run(env, "min_words", "", n=1)
    assert not r.passed and r.detail == "0 words (min 1)"


def test_line_count(env):
    haiku = "line one\nline two\nline three\n"
    assert passes(env, "line_count", haiku, equals=3)
    assert passes(env, "line_count", "a\n\n  \nb\nc", equals=3)  # blank lines don't count
    assert not passes(env, "line_count", "a\nb", equals=3)
    assert passes(env, "line_count", "", equals=0)
    assert passes(env, "line_count", haiku, min=2, max=4)
    assert not passes(env, "line_count", haiku, max=2)
    assert not passes(env, "line_count", haiku, min=4)


@pytest.mark.parametrize("params, msg", [
    ({}, "give equals, min or max"), ({"equals": 3, "max": 4}, "not both"), ({"min": 5, "max": 2}, "greater than"),
])
def test_line_count_bad_params(env, params, msg):
    with pytest.raises(CheckConfigError, match=msg):
        build_check("line_count", params, env)


# --- equals / number_range -------------------------------------------------------------------------


def test_equals_any_json_type(env):
    assert passes(env, "equals", "exact", value="exact")
    assert not passes(env, "equals", "exact ", value="exact")
    assert passes(env, "equals", NESTED, field="score", value=7)
    assert passes(env, "equals", NESTED, field="score", value=7.0)
    assert not passes(env, "equals", NESTED, field="score", value="7")
    assert not passes(env, "equals", {"flag": True}, field="flag", value=1)  # true is not 1
    assert passes(env, "equals", {"x": None}, field="x", value=None)
    assert passes(env, "equals", NESTED, field="issues.1", value={"source": "mypy"})
    r = run(env, "equals", "", value="x")
    assert not r.passed and r.detail == "expected 'x', got ''"


def test_equals_requires_a_value(env):
    with pytest.raises(CheckConfigError, match="value: is required"):
        build_check("equals", {}, env)


def test_number_range(env):
    assert passes(env, "number_range", NESTED, field="score", min=0, max=10)
    assert passes(env, "number_range", "  8.5 ", min=0, max=10)  # a string holding a number
    r = run(env, "number_range", NESTED, field="score", max=5)
    assert not r.passed and "above max 5" in r.detail
    assert not passes(env, "number_range", 7, min=8)


@pytest.mark.parametrize("value", ["seven", "", True, None, [7], "nan"])
def test_number_range_non_numeric_fails(env, value):
    r = run(env, "number_range", {"v": value}, field="v", min=0)
    assert not r.passed and "not a number" in r.detail


def test_number_range_needs_a_bound(env):
    with pytest.raises(CheckConfigError, match="give min, max or both"):
        build_check("number_range", {}, env)


# --- custom python checks --------------------------------------------------------------------------


def custom(env, tmp_path, body: str, output="out", **params):
    mod = f"custom_check_{next(_ids)}"
    (tmp_path / f"{mod}.py").write_text(body, encoding="utf-8")
    return run(env, "python", output, function=f"{mod}:check",
               context={"input": "the input", "vars": {"want": "out"}, "test_id": "t"}, **params)


@pytest.mark.parametrize("ret, passed, detail", [
    ("True", True, ""), ("False", False, ""),
    ("(False, 'too short')", False, "too short"), ("(True, None)", True, ""),
    ("{'passed': True, 'detail': 'ok'}", True, "ok"), ("{'passed': False}", False, ""),
])
def test_custom_check_return_shapes(env, tmp_path, ret, passed, detail):
    r = custom(env, tmp_path, f"def check(output, test, context):\n    return {ret}\n")
    assert (r.passed, r.detail) == (passed, detail)


@pytest.mark.parametrize("ret", ["None", "1", "'yes'", "(1, 'x')", "{'ok': True}", "[True]"])
def test_custom_check_bad_return_fails(env, tmp_path, ret):
    r = custom(env, tmp_path, f"def check(output, test, context):\n    return {ret}\n")
    assert not r.passed and "expected a bool" in r.detail


def test_custom_check_exception_fails_with_the_error(env, tmp_path):
    r = custom(env, tmp_path, "def check(output, test, context):\n    raise ValueError('bad evidence')\n")
    assert not r.passed and r.detail == "ValueError: bad evidence"


def test_custom_check_async_function_fails(env, tmp_path):
    r = custom(env, tmp_path, "async def check(output, test, context):\n    return True\n")
    assert not r.passed and "async" in r.detail


def test_custom_check_gets_selected_field_and_context(env, tmp_path):
    body = ("def check(output, test, context):\n"
            "    return output == context['vars']['want'] and context['input'] == 'the input'\n")
    assert custom(env, tmp_path, body, output={"roast": "out"}, field="roast").passed


def test_custom_check_import_errors_fail_the_check(env):
    r = run(env, "python", "x", function="no_such_module_xyz:check")
    assert not r.passed and "could not import" in r.detail


def test_custom_check_function_format_is_a_load_error(env):
    with pytest.raises(CheckConfigError, match="module.path:function_name"):
        build_check("python", {"function": "nocolon"}, env)


# --- validation at load time -----------------------------------------------------------------------


def test_every_listed_type_is_registered():
    assert {"json_valid", "json_schema", "contains", "not_contains", "regex_match", "regex_absent", "max_words",
            "min_words", "line_count", "equals", "number_range", "python", "llm_judge"} == set(REGISTRY)


def test_unknown_check_type_is_a_load_error_naming_the_test(make_suite):
    yaml_text = PROMPT_SUITE.replace("    vars: { topic: bananas }", "    vars: { topic: bananas }\n    checks: [{type: line_cnt, equals: 3}]")
    with pytest.raises(SuiteError) as e:
        make_suite(yaml_text, **{"prompt.md": "{{topic}}"})
    msg = str(e.value)
    assert "tests[1] (id='b').checks[0] (line_cnt): unknown check type 'line_cnt'" in msg
    assert "known types: contains, equals, json_schema" in msg


def test_bad_params_are_load_errors(make_suite):
    yaml_text = PROMPT_SUITE.replace("tests:", "defaults:\n  checks: [{type: max_words}]\ntests:").replace(
        "    vars: { topic: cherries }", "    vars: { topic: cherries }\n    checks: [{type: contains, value: x, case: true}]")
    with pytest.raises(SuiteError) as e:
        make_suite(yaml_text, **{"prompt.md": "{{topic}}"})
    msg = str(e.value)
    assert "defaults.checks[0] (max_words).n: is required" in msg
    assert "tests[2] (id='c').checks[0] (contains).case: is not a known parameter" in msg


def test_invalid_check_exits_2(tmp_path):
    from typer.testing import CliRunner

    from prompt_ci.cli import app

    d = tmp_path / "s"
    d.mkdir()
    (d / "suite.yaml").write_text("name: x\ntarget: {type: python, function: 'm:f'}\n"
                                  "tests: [{id: a, checks: [{type: nope}]}]\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["run", str(d / "suite.yaml"), "--out", str(tmp_path / "r")], env={"COLUMNS": "200"})
    assert res.exit_code == 2
    assert "tests[0] (id='a').checks[0] (nope): unknown check type 'nope'" in res.output


# --- checks in the runner --------------------------------------------------------------------------


CHECKED = PROMPT_SUITE.replace("tests:", "defaults:\n  checks: [{type: contains, value: answer}]\ntests:")


def test_checks_run_on_cached_results_without_calling_the_model(make_suite, cache):
    suite = make_suite(CHECKED, **{"prompt.md": "{{topic}}"})
    first = FakeCaller()
    run_suite(suite, cache=cache, prompt_caller=first)
    assert len(first.prompts) == 3

    # Change the check: same cache keys, no calls, the new check runs on the cached outputs.
    changed = make_suite(CHECKED.replace("value: answer", "value: bananas"), **{"prompt.md": "{{topic}}"})
    assert [cache_key(changed, c) for c in changed.tests] == [cache_key(suite, c) for c in suite.tests]
    second = FakeCaller()
    report = run_suite(changed, cache=cache, prompt_caller=second)
    assert second.prompts == []
    assert all(r.cached for r in report.results)
    assert [r.checks[0]["status"] for r in report.results] == ["fail", "pass", "fail"]
    assert report.results[1].checks[0] == {"type": "contains", "params": {"value": "bananas"}, "status": "pass",
                                           "passed": True, "detail": "found 'bananas'"}
    assert report.total_cost == 0


def test_adding_or_removing_checks_keeps_the_cache_key(make_suite):
    plain = make_suite(PROMPT_SUITE, **{"prompt.md": "{{topic}}"})
    checked = make_suite(CHECKED.replace("value: answer}]", "value: answer}, {type: max_words, n: 3}]"),
                         **{"prompt.md": "{{topic}}"})
    assert [cache_key(plain, c) for c in plain.tests] == [cache_key(checked, c) for c in checked.tests]


def test_errored_and_skipped_tests_mark_checks_not_run_and_fail(make_suite, cache):
    suite = make_suite(CHECKED, **{"prompt.md": "{{topic}}"})
    # a errors (costs nothing), b spends the whole budget, so c is skipped.
    report = run_suite(suite, cache=cache, prompt_caller=FakeCaller(cost=1.0, fail_on="apples"), max_cost=1.0,
                       concurrency=1)
    a, b, c = report.results
    assert (a.status, b.status, c.status) == ("error", "ok", "skipped")
    assert not a.passed and b.passed and not c.passed
    assert a.checks[0]["status"] == "not run" and a.checks[0]["passed"] is None
    assert a.checks[0]["detail"] == "test errored"
    assert c.checks[0]["detail"] == "test was skipped"
    assert report.checks_run == 1 and report.pass_rate == 1.0  # not-run checks aren't in the rate
    assert not report.all_passed


def test_input_and_vars_reach_custom_checks(make_suite, cache):
    mod = f"ctx_check_{next(_ids)}"
    yaml_text = CHECKED.replace("{type: contains, value: answer}", f"{{type: python, function: '{mod}:check'}}")
    body = "def check(output, test, context):\n    return context['vars']['topic'] in output, test.id\n"
    suite = make_suite(yaml_text, **{"prompt.md": "{{topic}}", f"{mod}.py": body})
    report = run_suite(suite, cache=cache, prompt_caller=FakeCaller())
    assert [(c["passed"], c["detail"]) for r in report.results for c in r.checks] == [
        (True, "a"), (True, "b"), (True, "c")]
