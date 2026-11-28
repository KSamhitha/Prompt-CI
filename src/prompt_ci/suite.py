"""Suite YAML format: Pydantic models, loading, and validation errors that name the field and test id."""

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from prompt_ci.checks import Check, CheckConfigError, CheckEnv, LlmJudge, build_check
from prompt_ci.judge import ANTHROPIC_PROVIDER, DEFAULT_JEV_THRESHOLD, JEV_PROVIDER, JudgeSettings
from prompt_ci.template import TemplateError, render


class SuiteError(ValueError):
    """The suite file is invalid. The message lists every problem, one per line."""


class _Strict(BaseModel):
    # Unknown keys are errors, so a typo like `max_token:` fails loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid")


class CheckSpec(BaseModel):
    """One check as written in YAML: a `type` plus that check's parameters. parse_suite validates
    the parameters against the check registry and builds the check (see prompt_ci.checks)."""

    model_config = ConfigDict(extra="allow")
    type: str = Field(min_length=1)

    _check: Check | None = PrivateAttr(default=None)

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @property
    def check(self) -> Check:
        if self._check is None:
            raise RuntimeError(f"check {self.type!r} was not built; load suites with load_suite/parse_suite")
        return self._check


class PromptTarget(_Strict):
    type: Literal["prompt"]
    prompt: str = Field(min_length=1, description="Template file path, relative to the suite file.")
    model: str = Field(min_length=1)
    max_tokens: int = Field(gt=0)
    # Optional request settings. Omitted means the model's default. Never temperature/top_p/top_k:
    # API version 2026-10-21 rejects them.
    thinking: Literal["adaptive", "disabled"] | None = None
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


class PythonTarget(_Strict):
    type: Literal["python"]
    function: str = Field(description='"module.path:function_name"')
    python_path: list[str] = Field(default_factory=list, description="Extra import roots, relative to the suite file.")

    @field_validator("function")
    @classmethod
    def _module_colon_function(cls, v: str) -> str:
        module, sep, func = v.partition(":")
        if not sep or not module.strip() or not func.strip() or ":" in func:
            raise ValueError('must look like "module.path:function_name"')
        return v


Target = Annotated[PromptTarget | PythonTarget, Field(discriminator="type")]


class JudgeConfig(_Strict):
    """Suite-level settings for llm_judge checks (also `prompt-ci rejudge --judge-config`). A check's
    own `model` overrides `model` only. provider "anthropic" (the default) is Claude; provider
    "openrouter-jev" is TypeSafe's Jev, which takes a `threshold` and none of the Claude settings."""

    provider: Literal["anthropic", "openrouter-jev"] = ANTHROPIC_PROVIDER
    model: str = Field(min_length=1)
    max_tokens: int = Field(default=1024, gt=0)
    thinking: Literal["adaptive", "disabled"] | None = None
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    threshold: float | None = Field(default=None, gt=0, lt=1, description="Jev: answer yes when P(yes) >= threshold.")

    @model_validator(mode="after")
    def _per_provider(self):
        if self.provider == JEV_PROVIDER:
            extra = [k for k in ("max_tokens", "thinking", "effort") if k in self.model_fields_set]
            if extra:
                raise ValueError(f"{', '.join(extra)}: not used by provider {JEV_PROVIDER} (Jev takes model and threshold)")
            if self.model.startswith("~"):
                raise ValueError(f"model: {self.model!r} is an alias that moves to new releases; pin a version "
                                 "(e.g. typesafe/jev-1.14) so cached answers belong to the model that gave them")
        elif self.threshold is not None:
            raise ValueError(f"threshold: only used by provider {JEV_PROVIDER}")
        return self

    def settings(self) -> JudgeSettings:
        if self.provider == JEV_PROVIDER:
            threshold = self.threshold if self.threshold is not None else DEFAULT_JEV_THRESHOLD
            return JudgeSettings(self.model, provider=JEV_PROVIDER, threshold=threshold)
        return JudgeSettings(self.model, self.max_tokens, self.thinking, self.effort)


class Defaults(_Strict):
    vars: dict[str, Any] = Field(default_factory=dict)
    checks: list[CheckSpec] = Field(default_factory=list)


class Case(_Strict):
    """One test in a suite."""

    id: str = Field(min_length=1)
    description: str = ""
    input: str | None = None
    input_file: str | None = None
    vars: dict[str, Any] = Field(default_factory=dict)
    checks: list[CheckSpec] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v

    @model_validator(mode="after")
    def _one_input(self) -> "Case":
        if self.input is not None and self.input_file is not None:
            raise ValueError("give either input or input_file, not both")
        return self


class Suite(_Strict):
    name: str = Field(min_length=1)
    target: Target
    cache_files: list[str] = Field(default_factory=list)
    # .env file(s) to load before anything runs, relative to the suite file. Credentials, not
    # behaviour: never part of the cache key. Variables already set always win (see prompt_ci.env).
    env_file: str | list[str] | None = None
    judge: JudgeConfig | None = None
    defaults: Defaults = Field(default_factory=Defaults)
    tests: list[Case] = Field(min_length=1)

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)
    _path: Path | None = PrivateAttr(default=None)

    @field_validator("env_file")
    @classmethod
    def _env_file_not_blank(cls, v: str | list[str] | None) -> str | list[str] | None:
        if v is not None and any(not p.strip() for p in ([v] if isinstance(v, str) else v)):
            raise ValueError("paths must not be blank")
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> "Suite":
        seen: set[str] = set()
        dupes = [t.id for t in self.tests if t.id in seen or seen.add(t.id)]
        if dupes:
            raise ValueError(f"duplicate test id(s): {', '.join(sorted(set(dupes)))}")
        return self

    # --- resolved values -------------------------------------------------------------------------

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def env_files(self) -> list[str]:
        """env_file as a list, in load order, as written in the suite."""
        if self.env_file is None:
            return []
        return [self.env_file] if isinstance(self.env_file, str) else list(self.env_file)

    def resolve(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else self._base_dir / p

    def input_for(self, case: Case) -> str:
        if case.input_file is not None:
            return self.resolve(case.input_file).read_text(encoding="utf-8")
        return case.input or ""

    def vars_for(self, case: Case) -> dict[str, Any]:
        return {**self.defaults.vars, **case.vars}

    def checks_for(self, case: Case) -> list[CheckSpec]:
        return [*self.defaults.checks, *case.checks]

    def template_text(self) -> str:
        assert isinstance(self.target, PromptTarget)
        return self.resolve(self.target.prompt).read_text(encoding="utf-8")

    def render_prompt(self, case: Case, template: str | None = None) -> str:
        """The prompt sent for this test. `{{input}}` is the test's input; vars may override it."""
        text = self.template_text() if template is None else template
        return render(text, {"input": self.input_for(case), **self.vars_for(case)})


# --- loading ---------------------------------------------------------------------------------------


def _format_loc(loc: tuple[Any, ...], raw: Any) -> str:
    parts: list[str] = []
    node = raw
    i = 0
    while i < len(loc):
        key = loc[i]
        # Discriminated unions add the tag (the target's `type`) right after "target"; it isn't a
        # real key (and "prompt" is also a field name, so match it against the type, not the keys).
        if i == 1 and parts == ["target"] and isinstance(node, dict) and key == node.get("type"):
            i += 1
            continue
        if isinstance(key, int):
            label = f"[{key}]"
            child = node[key] if isinstance(node, list) and key < len(node) else None
            if parts and parts[-1] == "tests" and isinstance(child, dict) and child.get("id") is not None:
                label += f" (id={child['id']!r})"
            parts.append(label)
            node = child
        else:
            parts.append(("." if parts else "") + str(key))
            node = node.get(key) if isinstance(node, dict) else None
        i += 1
    return "".join(parts) or "(suite)"


def _format_validation_error(err: ValidationError, raw: Any) -> list[str]:
    lines = []
    for e in err.errors():
        msg = e["msg"].removeprefix("Value error, ")
        if e["type"] == "missing":
            msg = "is required"
        elif e["type"] == "extra_forbidden":
            msg = "is not a known field (check the spelling)"
        lines.append(f"{_format_loc(tuple(e['loc']), raw)}: {msg}")
    return lines


def _build_checks(specs: list[CheckSpec], where: str, env: CheckEnv, problems: list[str]) -> None:
    for j, spec in enumerate(specs):
        try:
            spec._check = build_check(spec.type, spec.params, env)
        except CheckConfigError as e:
            for loc, msg in e.problems:
                label = f"{where}.checks[{j}] ({spec.type})" + (f".{loc}" if loc else "")
                problems.append(f"{label}: {msg}")


def parse_suite(raw: Any, base_dir: Path, path: Path | None = None, check_env_files: bool = True) -> Suite:
    """Validate already-loaded YAML data. Raises SuiteError with every problem found.
    check_env_files=False (`--no-env-file`) skips the check that each env_file exists."""
    where = str(path) if path else "suite"
    if not isinstance(raw, dict):
        raise SuiteError(f"{where}: the top level must be a mapping with name, target and tests")
    try:
        suite = Suite.model_validate(raw)
    except ValidationError as e:
        raise SuiteError(f"{where} is invalid:\n  " + "\n  ".join(_format_validation_error(e, raw))) from None
    suite._base_dir = base_dir
    suite._path = path

    problems: list[str] = []
    env = CheckEnv(base_dir, [suite.resolve(p) for p in getattr(suite.target, "python_path", [])],
                   suite.judge.settings() if suite.judge else None)
    _build_checks(suite.defaults.checks, "defaults", env, problems)
    for i, case in enumerate(suite.tests):
        _build_checks(case.checks, f"tests[{i}] (id={case.id!r})", env, problems)
    for i, case in enumerate(suite.tests):
        # A judge question's {{placeholders}} must be filled by the test's vars (or be {{input}}).
        available = {"input", *suite.vars_for(case)}
        for owner, specs in (("defaults", suite.defaults.checks), (f"tests[{i}] (id={case.id!r})", case.checks)):
            for j, spec in enumerate(specs):
                if isinstance(spec._check, LlmJudge):
                    missing = [n for n in spec._check.question_placeholders() if n not in available]
                    if missing:
                        names = ", ".join(f"{{{{{n}}}}}" for n in missing)
                        problems.append(f"{owner}.checks[{j}] (llm_judge).question: no value for {names} "
                                        f"in test {case.id!r}; add them to its vars or defaults.vars")

    template: str | None = None
    if isinstance(suite.target, PromptTarget):
        p = suite.resolve(suite.target.prompt)
        if not p.is_file():
            problems.append(f"target.prompt: file not found: {p}")
        else:
            template = p.read_text(encoding="utf-8")
    for i, f in enumerate(suite.cache_files):
        if not suite.resolve(f).is_file():
            problems.append(f"cache_files[{i}]: file not found: {suite.resolve(f)}")
    single = isinstance(suite.env_file, str)
    for i, f in enumerate(suite.env_files if check_env_files else []):
        p = suite.resolve(f).resolve()
        if not p.is_file():
            problems.append(f"{'env_file' if single else f'env_file[{i}]'}: file not found: {p}")
    for i, case in enumerate(suite.tests):
        label = f"tests[{i}] (id={case.id!r})"
        if case.input_file is not None and not suite.resolve(case.input_file).is_file():
            problems.append(f"{label}.input_file: file not found: {suite.resolve(case.input_file)}")
            continue
        if template is not None:
            try:
                suite.render_prompt(case, template)
            except TemplateError as e:
                problems.append(f"{label}.vars: {e}")
    if problems:
        raise SuiteError(f"{where} is invalid:\n  " + "\n  ".join(problems))
    return suite


def load_suite(path: str | Path, check_env_files: bool = True) -> Suite:
    path = Path(path).resolve()
    if not path.is_file():
        raise SuiteError(f"suite file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise SuiteError(f"{path}: not valid YAML: {e}") from None
    return parse_suite(raw, path.parent, path, check_env_files=check_env_files)
