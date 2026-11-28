"""Check registry: assertions on a test's output.

A check is a class with a `type` name, a Pydantic `Params` model and
`run(output, test, context) -> CheckResult`. Checks are built (and their params validated) when the
suite loads, so an unknown type or a bad parameter is a suite error, not a failure mid-run.

Every check accepts an optional `field`: a dot path into a dict output ("score", "issues.0.source").
If the output is a JSON string and `field` is set, it is parsed first.
"""

import copy
import dataclasses
import importlib
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from prompt_ci.judge import NO_REASON_JEV, JudgeContext, JudgeSettings, Verdict
from prompt_ci.template import TemplateError, placeholders, render

# "error": the check itself could not reach a verdict (e.g. the judge failed). Counts as failed.
PASS, FAIL, NOT_RUN, ERROR = "pass", "fail", "not run", "error"


@dataclass
class CheckResult:
    passed: bool
    detail: str = ""


@dataclass
class CheckEnv:
    """Where a check's relative paths and imports resolve from, and the suite's judge settings."""

    base_dir: Path
    import_roots: list[Path] = field(default_factory=list)
    judge: JudgeSettings | None = None


class CheckConfigError(ValueError):
    """A check's config is invalid. `problems` is a list of (param location, message)."""

    def __init__(self, problems: list[tuple[str, str]]):
        self.problems = problems
        super().__init__("; ".join(f"{loc}: {msg}" if loc else msg for loc, msg in problems))


class CheckParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str | None = Field(default=None, min_length=1, description="Dot path into a dict output.")


# --- helpers ---------------------------------------------------------------------------------------


class FieldError(Exception):
    pass


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return type(value).__name__


def preview(value: Any, limit: int = 80) -> str:
    """A short, one-line rendering of a value for check details."""
    text = repr(value) if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def text_of(value: Any) -> str:
    """Text checks work on strings; anything else is checked as its JSON text."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _json_error(e: json.JSONDecodeError, value: str) -> str:
    if not value.strip():
        return "not valid JSON: the output is empty"
    return f"not valid JSON: {e.msg} at line {e.lineno} column {e.colno}"


def select_field(output: Any, path: str | None) -> Any:
    """The value a check looks at: the whole output, or the value at `path` (dot path; list
    indexes are numbers). Raises FieldError with a readable reason if it isn't there."""
    if path is None:
        return output
    value = output
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as e:
            raise FieldError(f"field {path!r}: output is {_json_error(e, value)}") from None
    walked: list[str] = []
    for part in path.split("."):
        where = ".".join(walked) or "the output"
        if isinstance(value, dict):
            if part not in value:
                keys = ", ".join(map(repr, list(value)[:10])) or "none"
                raise FieldError(f"field {path!r} not found: {where} has no key {part!r} (keys: {keys})")
            value = value[part]
        elif isinstance(value, list):
            if not part.isdigit():
                raise FieldError(f"field {path!r} not found: {where} is a list, so {part!r} must be an index")
            if int(part) >= len(value):
                raise FieldError(f"field {path!r} not found: {where} has {len(value)} item(s), no index {part}")
            value = value[int(part)]
        else:
            raise FieldError(f"field {path!r} not found: {where} is {json_type(value)}, not an object or list")
        walked.append(part)
    return value


def _strict_equal(a: Any, b: Any) -> bool:
    """JSON equality: true is not 1, "3" is not 3, but 3 equals 3.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    both_numbers = isinstance(a, (int, float)) and isinstance(b, (int, float))
    return (type(a) is type(b) or both_numbers) and a == b


# --- base class and registry -----------------------------------------------------------------------


class Check:
    type: ClassVar[str]
    Params: ClassVar[type[CheckParams]] = CheckParams

    def __init__(self, params: CheckParams, env: CheckEnv):
        self.params = params
        self.env = env
        self.setup()

    def setup(self) -> None:
        """Load-time validation that needs the suite folder. Raise ValueError("param: message")."""

    def run(self, output: Any, test: Any, context: dict[str, Any]) -> CheckResult:
        try:
            value = select_field(output, self.params.field)
        except FieldError as e:
            return CheckResult(False, str(e))
        try:
            return self.check(value, test, context)
        except Exception as e:  # a crashing check fails; it never stops the run
            return CheckResult(False, f"check raised {type(e).__name__}: {e}")

    def check(self, value: Any, test: Any, context: dict[str, Any]) -> CheckResult:
        raise NotImplementedError


REGISTRY: dict[str, type[Check]] = {}


def register(cls: type[Check]) -> type[Check]:
    REGISTRY[cls.type] = cls
    return cls


def known_types() -> str:
    return ", ".join(sorted(REGISTRY))


def _pydantic_problems(err: ValidationError) -> list[tuple[str, str]]:
    problems = []
    for e in err.errors():
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] == "missing":
            msg = "is required"
        elif e["type"] == "extra_forbidden":
            msg = "is not a known parameter for this check (check the spelling)"
        problems.append((".".join(str(p) for p in e["loc"]), msg))
    return problems


def build_check(type_name: str, params: dict[str, Any], env: CheckEnv) -> Check:
    """Validate a check's config and build it. Raises CheckConfigError."""
    cls = REGISTRY.get(type_name)
    if cls is None:
        raise CheckConfigError([("", f"unknown check type {type_name!r}; known types: {known_types()}")])
    try:
        parsed = cls.Params.model_validate(params)
    except ValidationError as e:
        raise CheckConfigError(_pydantic_problems(e)) from None
    try:
        return cls(parsed, env)
    except ValueError as e:
        loc, sep, msg = str(e).partition(": ")
        raise CheckConfigError([(loc, msg) if sep else ("", str(e))]) from None


# --- built-in checks -------------------------------------------------------------------------------


@register
class JsonValid(Check):
    type = "json_valid"

    def check(self, value, test, context):
        # With a field, the output was already parsed and the field found; a selected string is a
        # JSON string value, not more JSON text to parse.
        if self.params.field is not None or not isinstance(value, str):
            return CheckResult(True, f"valid JSON ({json_type(value)})")
        try:
            json.loads(value)
        except json.JSONDecodeError as e:
            return CheckResult(False, _json_error(e, value))
        return CheckResult(True, "valid JSON")


class _SchemaParams(CheckParams):
    schema_: str = Field(alias="schema", min_length=1, description="JSON Schema file, relative to the suite.")


@register
class JsonSchema(Check):
    type = "json_schema"
    Params = _SchemaParams

    def setup(self):
        path = self.env.base_dir / self.params.schema_
        if not path.is_file():
            raise ValueError(f"schema: file not found: {path}")
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"schema: {path.name} is not valid JSON: {e.msg} at line {e.lineno}") from None
        cls = jsonschema.validators.validator_for(schema)
        try:
            cls.check_schema(schema)
        except jsonschema.SchemaError as e:
            raise ValueError(f"schema: {path.name} is not a valid JSON Schema: {e.message}") from None
        self.validator = cls(schema)

    def check(self, value, test, context):
        if self.params.field is None and isinstance(value, str):  # a selected field is already parsed
            try:
                value = json.loads(value)
            except json.JSONDecodeError as e:
                return CheckResult(False, _json_error(e, value))
        errors = sorted(self.validator.iter_errors(value), key=lambda e: list(map(str, e.absolute_path)))
        if not errors:
            return CheckResult(True, f"matches {self.params.schema_}")
        first = errors[0]
        where = ".".join(map(str, first.absolute_path)) or "(root)"
        message = first.message if len(first.message) <= 160 else first.message[:157] + "..."
        return CheckResult(False, f"{len(errors)} schema error(s); {where}: {message}")


class _ContainsParams(CheckParams):
    value: str = Field(min_length=1)
    case_sensitive: bool = False


class _ContainsBase(Check):
    Params = _ContainsParams

    def _found(self, value) -> bool:
        hay, needle = text_of(value), self.params.value
        if not self.params.case_sensitive:
            hay, needle = hay.casefold(), needle.casefold()
        return needle in hay


@register
class Contains(_ContainsBase):
    type = "contains"

    def check(self, value, test, context):
        if self._found(value):
            return CheckResult(True, f"found {self.params.value!r}")
        return CheckResult(False, f"{self.params.value!r} not found in {preview(text_of(value))}")


@register
class NotContains(_ContainsBase):
    type = "not_contains"

    def check(self, value, test, context):
        if self._found(value):
            return CheckResult(False, f"found {self.params.value!r} in {preview(text_of(value))}")
        return CheckResult(True, f"{self.params.value!r} not present")


class _RegexParams(CheckParams):
    pattern: str = Field(min_length=1, description="Python regular expression, matched with re.search.")

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regular expression: {e}") from None
        return v


@register
class RegexMatch(Check):
    type = "regex_match"
    Params = _RegexParams

    def check(self, value, test, context):
        m = re.search(self.params.pattern, text_of(value))
        if m:
            return CheckResult(True, f"matched {preview(m.group(0), 60)}")
        return CheckResult(False, f"no match for /{self.params.pattern}/ in {preview(text_of(value))}")


@register
class RegexAbsent(Check):
    type = "regex_absent"
    Params = _RegexParams

    def check(self, value, test, context):
        m = re.search(self.params.pattern, text_of(value))
        if m:
            return CheckResult(False, f"found {preview(m.group(0), 60)} at position {m.start()}")
        return CheckResult(True, f"no match for /{self.params.pattern}/")


class _CountParams(CheckParams):
    n: int = Field(ge=0)


def _word_count(value: Any) -> int:
    return len(text_of(value).split())


@register
class MaxWords(Check):
    type = "max_words"
    Params = _CountParams

    def check(self, value, test, context):
        count = _word_count(value)
        return CheckResult(count <= self.params.n, f"{count} words (max {self.params.n})")


@register
class MinWords(Check):
    type = "min_words"
    Params = _CountParams

    def check(self, value, test, context):
        count = _word_count(value)
        return CheckResult(count >= self.params.n, f"{count} words (min {self.params.n})")


class _LineCountParams(CheckParams):
    equals: int | None = Field(default=None, ge=0)
    min: int | None = Field(default=None, ge=0)
    max: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _one_bound(self):
        if self.equals is None and self.min is None and self.max is None:
            raise ValueError("give equals, min or max")
        if self.equals is not None and (self.min is not None or self.max is not None):
            raise ValueError("give either equals or min/max, not both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) is greater than max ({self.max})")
        return self


@register
class LineCount(Check):
    """Counts non-blank lines, so a trailing newline or a blank line between stanzas doesn't count."""

    type = "line_count"
    Params = _LineCountParams

    def check(self, value, test, context):
        count = sum(1 for line in text_of(value).splitlines() if line.strip())
        p = self.params
        if p.equals is not None:
            return CheckResult(count == p.equals, f"{count} lines (expected {p.equals})")
        ok = (p.min is None or count >= p.min) and (p.max is None or count <= p.max)
        bounds = " and ".join(f"{k} {v}" for k, v in (("min", p.min), ("max", p.max)) if v is not None)
        return CheckResult(ok, f"{count} lines ({bounds})")


class _EqualsParams(CheckParams):
    value: Any = Field(description="Expected value; any JSON type.")


@register
class Equals(Check):
    type = "equals"
    Params = _EqualsParams

    def check(self, value, test, context):
        expected = self.params.value
        if _strict_equal(value, expected):
            return CheckResult(True, f"equals {preview(expected, 60)}")
        return CheckResult(False, f"expected {preview(expected, 60)}, got {preview(value, 60)}")


class _RangeParams(CheckParams):
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _one_bound(self):
        if self.min is None and self.max is None:
            raise ValueError("give min, max or both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min:g}) is greater than max ({self.max:g})")
        return self


@register
class NumberRange(Check):
    """A number, or a string holding one (a prompt that answers "7")."""

    type = "number_range"
    Params = _RangeParams

    def check(self, value, test, context):
        number: float | None = None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        elif isinstance(value, str):
            try:
                number = float(value.strip())
            except ValueError:
                number = None
        if number is None or math.isnan(number):
            return CheckResult(False, f"not a number: {preview(value, 60)} ({json_type(value)})")
        p = self.params
        if p.min is not None and number < p.min:
            return CheckResult(False, f"{number:g} is below min {p.min:g}")
        if p.max is not None and number > p.max:
            return CheckResult(False, f"{number:g} is above max {p.max:g}")
        bounds = " and ".join(f"{k} {v:g}" for k, v in (("min", p.min), ("max", p.max)) if v is not None)
        return CheckResult(True, f"{number:g} (within {bounds})")


# --- custom python checks --------------------------------------------------------------------------


class _PythonParams(CheckParams):
    function: str = Field(description='"module.path:function_name", imported from the suite folder')

    @field_validator("function")
    @classmethod
    def _module_colon_function(cls, v: str) -> str:
        module, sep, func = v.partition(":")
        if not sep or not module.strip() or not func.strip() or ":" in func:
            raise ValueError('must look like "module.path:function_name"')
        return v


RETURN_SHAPES = "a bool, a (bool, detail) tuple or a dict {passed, detail}"


@register
class PythonCheck(Check):
    """Calls fn(output, test, context). Imported on first use, like python targets, so loading a
    suite (or a dry run) never executes project code."""

    type = "python"
    Params = _PythonParams

    def setup(self):
        self._fn = None
        self._error: str | None = None

    def _load(self):
        if self._fn is None and self._error is None:
            for root in reversed([str(r) for r in [self.env.base_dir, *self.env.import_roots]]):
                if root not in sys.path:
                    sys.path.insert(0, root)
            importlib.invalidate_caches()
            module_name, _, func_name = self.params.function.partition(":")
            try:
                module = importlib.import_module(module_name)
            except Exception as e:
                self._error = f"could not import {module_name!r}: {type(e).__name__}: {e}"
            else:
                fn = getattr(module, func_name, None)
                if callable(fn):
                    self._fn = fn
                else:
                    self._error = f"{module_name!r} has no function {func_name!r}"
        return self._fn

    def check(self, value, test, context):
        fn = self._load()
        if fn is None:
            return CheckResult(False, self._error or "could not load the check function")
        try:
            ret = fn(value, test, context)
        except Exception as e:
            return CheckResult(False, f"{type(e).__name__}: {e}")
        if inspect.iscoroutine(ret):
            ret.close()
            return CheckResult(False, f"{self.params.function} is async; custom checks must be plain functions")
        if isinstance(ret, bool):
            return CheckResult(ret)
        if isinstance(ret, tuple) and len(ret) == 2 and isinstance(ret[0], bool):
            return CheckResult(ret[0], "" if ret[1] is None else str(ret[1]))
        if isinstance(ret, dict) and isinstance(ret.get("passed"), bool) and set(ret) <= {"passed", "detail"}:
            detail = ret.get("detail")
            return CheckResult(ret["passed"], "" if detail is None else str(detail))
        return CheckResult(False, f"{self.params.function} returned {preview(ret, 60)}; expected {RETURN_SHAPES}")


# --- LLM judge -------------------------------------------------------------------------------------


class _JudgeParams(CheckParams):
    question: str = Field(min_length=1, description="A yes/no question; may use {{var}} and {{input}}.")
    expect: Literal["yes", "no"]
    context_fields: list[str] = Field(default_factory=list, description="Dot paths shown to the judge as evidence.")
    include_input: bool = False
    model: str | None = Field(default=None, min_length=1, description="Overrides judge.model for this check.")
    name: str | None = Field(default=None, min_length=1, max_length=60,
                             description="A short name for the question, e.g. insults_person (used by `prompt-ci label`).")

    @field_validator("expect", mode="before")
    @classmethod
    def _yaml_yes_no(cls, v: Any) -> Any:
        return normalize_expect(v)


def normalize_expect(v: Any) -> Any:
    """YAML 1.1 (PyYAML) reads a bare `expect: yes` as True; accept it as the word it was."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    return v.strip().lower() if isinstance(v, str) else v


def decide_verdict(verdict: Verdict, expect: str, threshold: float | None = None) -> CheckResult:
    """Pass when the answer equals `expect`. The detail has the reason, or for a judge with no
    reason (Jev) its P(yes) and threshold."""
    if verdict.p_yes is not None:
        at = f", threshold {threshold:g}" if threshold is not None else ""
        reason = f": p_yes {verdict.p_yes:.3f}{at} {NO_REASON_JEV}"
    else:
        reason = f": {verdict.reason}" if verdict.reason else ""
    return CheckResult(verdict.answer == expect, f"{verdict.answer} (expected {expect}){reason}")


@dataclass
class JudgeRequest:
    """Everything one judge call needs. The runner makes the call (cache, cost guard, concurrency)."""

    settings: JudgeSettings
    question: str
    content: str
    context: JudgeContext


@register
class LlmJudge(Check):
    """Asks a judge model a yes/no question about the output; passes when the answer equals `expect`.

    The runner drives it: prepare() builds the request (or fails early, e.g. on a missing field),
    the runner gets a Verdict (from the judge cache or a call), and decide() turns it into a result."""

    type = "llm_judge"
    Params = _JudgeParams

    def setup(self):
        base = self.env.judge
        if self.params.model is None and base is None:
            raise ValueError("model: no judge model; set model on this check or add a suite-level "
                             "judge section, e.g. judge: {model: claude-haiku-5-5}")
        if base is None:
            self.settings = JudgeSettings(self.params.model)
        elif self.params.model is not None:
            self.settings = dataclasses.replace(base, model=self.params.model)
        else:
            self.settings = base

    def question_placeholders(self) -> list[str]:
        return placeholders(self.params.question)

    def prepare(self, output: Any, context: dict[str, Any]) -> JudgeRequest | CheckResult:
        p = self.params
        try:
            value = select_field(output, p.field)
        except FieldError as e:
            return CheckResult(False, str(e))
        evidence: dict[str, Any] = {}
        for path in p.context_fields:
            try:
                evidence[path] = select_field(output, path)
            except FieldError as e:
                return CheckResult(False, f"context_fields: {e}")
        try:
            question = render(p.question, {"input": context["input"], **context["vars"]})
        except TemplateError as e:
            return CheckResult(False, f"question: {e}")
        judge_context = JudgeContext(evidence, context["input"] if p.include_input else None)
        return JudgeRequest(self.settings, question, text_of(value), judge_context)

    def decide(self, verdict: Verdict) -> CheckResult:
        """For a verdict with an answer; judge errors are handled by the runner."""
        return decide_verdict(verdict, self.params.expect, self.settings.threshold)

    def check(self, value, test, context):
        return CheckResult(False, "llm_judge checks need the runner (it makes the judge call)")


# --- running ---------------------------------------------------------------------------------------


def make_context(test_id: str, input_text: str, vars_: dict[str, Any], suite_dir: Path) -> dict[str, Any]:
    return {"test_id": test_id, "input": input_text, "vars": copy.deepcopy(vars_), "suite_dir": str(suite_dir)}


def make_record(spec: Any, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    passed = {PASS: True, FAIL: False, ERROR: False}.get(status)
    return {"type": spec.type, "params": spec.params, "status": status, "passed": passed, "detail": detail, **extra}


def run_check(spec: Any, output: Any, test: Any, context: dict[str, Any]) -> dict[str, Any]:
    result = spec.check.run(output, test, context)
    return make_record(spec, PASS if result.passed else FAIL, result.detail)


def run_checks(specs: list[Any], output: Any, test: Any, context: dict[str, Any]) -> list[dict[str, Any]]:
    """Run each built check (a suite CheckSpec) on the output. One JSON-ready dict per check.
    (llm_judge checks need a judge call; the runner handles those.)"""
    return [run_check(spec, output, test, context) for spec in specs]


def checks_not_run(specs: list[Any], reason: str) -> list[dict[str, Any]]:
    return [make_record(spec, NOT_RUN, reason) for spec in specs]
