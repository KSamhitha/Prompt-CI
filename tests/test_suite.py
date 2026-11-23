import pytest

from conftest import PROMPT_SUITE
from prompt_ci.suite import SuiteError
from prompt_ci.template import TemplateError, render

PROMPT = "Tell me about {{topic}}."


def error_of(make_suite, yaml_text, **files) -> str:
    with pytest.raises(SuiteError) as exc:
        make_suite(yaml_text, **files)
    return str(exc.value)


def test_valid_prompt_suite_loads(make_suite):
    suite = make_suite(PROMPT_SUITE, **{"prompt.md": PROMPT})
    assert [t.id for t in suite.tests] == ["a", "b", "c"]
    assert suite.render_prompt(suite.tests[1]) == "Tell me about bananas."


def test_missing_target_field_is_named(make_suite):
    msg = error_of(make_suite, PROMPT_SUITE.replace("  max_tokens: 50\n", ""), **{"prompt.md": PROMPT})
    assert "target.max_tokens: is required" in msg


def test_bad_value_in_a_test_names_the_test_id(make_suite):
    yaml_text = PROMPT_SUITE.replace("  - id: b\n    vars: { topic: bananas }", "  - id: b\n    vars: [not, a, dict]")
    msg = error_of(make_suite, yaml_text, **{"prompt.md": PROMPT})
    assert "tests[1] (id='b').vars" in msg


def test_check_without_type_names_the_test_id(make_suite):
    yaml_text = PROMPT_SUITE.replace("    vars: { topic: cherries }", "    vars: { topic: cherries }\n    checks: [{equals: 3}]")
    msg = error_of(make_suite, yaml_text, **{"prompt.md": PROMPT})
    assert "tests[2] (id='c').checks[0].type: is required" in msg


def test_unknown_field_is_rejected(make_suite):
    msg = error_of(make_suite, PROMPT_SUITE.replace("  max_tokens: 50", "  max_tokens: 50\n  temperature: 0.2"),
                   **{"prompt.md": PROMPT})
    assert "target.temperature: is not a known field" in msg


def test_unknown_target_type(make_suite):
    msg = error_of(make_suite, "name: x\ntarget: {type: shell}\ntests: [{id: a}]\n")
    assert "target" in msg and "shell" in msg


def test_duplicate_ids(make_suite):
    msg = error_of(make_suite, PROMPT_SUITE.replace("id: c", "id: a"), **{"prompt.md": PROMPT})
    assert "duplicate test id(s): a" in msg


def test_input_and_input_file_together(make_suite):
    yaml_text = PROMPT_SUITE.replace("  - id: a\n", "  - id: a\n    input: hi\n    input_file: in.txt\n")
    msg = error_of(make_suite, yaml_text, **{"prompt.md": PROMPT, "in.txt": "x"})
    assert "tests[0] (id='a')" in msg and "not both" in msg


def test_python_function_format(make_suite):
    msg = error_of(make_suite, "name: x\ntarget: {type: python, function: mod.fn}\ntests: [{id: a}]\n")
    assert 'target.function: must look like "module.path:function_name"' in msg


def test_missing_files_are_named(make_suite):
    yaml_text = PROMPT_SUITE.replace("tests:", "cache_files: [nope.txt]\ntests:").replace(
        "  - id: a\n", "  - id: a\n    input_file: missing.txt\n")
    msg = error_of(make_suite, yaml_text)  # prompt.md not written either
    assert "target.prompt: file not found" in msg
    assert "cache_files[0]: file not found" in msg
    assert "tests[0] (id='a').input_file: file not found" in msg


def test_invalid_yaml(make_suite):
    assert "not valid YAML" in error_of(make_suite, "name: [unclosed\n")


def test_missing_template_var_names_test_and_placeholder(make_suite):
    yaml_text = PROMPT_SUITE.replace("    vars: { topic: bananas }", "    vars: {}")
    msg = error_of(make_suite, yaml_text, **{"prompt.md": PROMPT})
    assert "tests[1] (id='b').vars" in msg and "{{topic}}" in msg


def test_defaults_vars_fill_placeholders_and_tests_override(make_suite):
    yaml_text = PROMPT_SUITE.replace("tests:", "defaults:\n  vars: { topic: default-topic }\ntests:").replace(
        "    vars: { topic: bananas }", "    vars: {}")
    suite = make_suite(yaml_text, **{"prompt.md": PROMPT})
    assert suite.render_prompt(suite.tests[0]) == "Tell me about apples."
    assert suite.render_prompt(suite.tests[1]) == "Tell me about default-topic."


def test_render_reports_every_missing_placeholder():
    with pytest.raises(TemplateError) as exc:
        render("{{a}} {{ b }} {{a}} {{c}}", {"c": 1})
    assert "{{a}}, {{b}}" in str(exc.value)
    assert render("{{ x }}-{{x}}", {"x": 7}) == "7-7"
