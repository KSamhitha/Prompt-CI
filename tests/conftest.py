import textwrap
from pathlib import Path

import pytest

from prompt_ci.suite import load_suite


@pytest.fixture(autouse=True)
def _no_real_api(monkeypatch):
    """No test may reach the real API: drop any key and make the SDK client unconstructable."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import anthropic

    def boom(*a, **k):
        raise AssertionError("a test tried to create a real Anthropic client")

    monkeypatch.setattr(anthropic, "AsyncAnthropic", boom)
    monkeypatch.setattr(anthropic, "Anthropic", boom)

    # Nor OpenRouter: no key, and the Jev judge's real HTTP client can't be created (tests hand it
    # a client on an httpx2.MockTransport instead).
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import prompt_ci.judge

    def no_http(*a, **k):
        raise AssertionError("a test tried to create a real HTTP client")

    monkeypatch.setattr(prompt_ci.judge, "_new_http_client", no_http)


def write(dir: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        p = dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text), encoding="utf-8")


@pytest.fixture
def make_suite(tmp_path):
    """Write files into tmp_path/suite and load suite.yaml from there."""

    def _make(suite_yaml: str, **files: str):
        d = tmp_path / "suite"
        write(d, {"suite.yaml": suite_yaml, **files})
        return load_suite(d / "suite.yaml")

    return _make


@pytest.fixture
def cache(tmp_path):
    from prompt_ci.cache import Cache

    return Cache(tmp_path / "cache")


class FakeCaller:
    """Stands in for the Anthropic caller. Records every prompt it gets."""

    def __init__(self, cost: float = 0.001, fail_on: str | None = None, model: str = "claude-haiku-5-5"):
        self.prompts: list[str] = []
        self.cost = cost
        self.fail_on = fail_on
        self.model = model

    async def __call__(self, target, prompt, timeout):
        from prompt_ci.targets import CallResult

        self.prompts.append(prompt)
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("simulated API failure")
        return CallResult(f"answer to: {prompt}", 10, 5, self.cost, self.model)


PROMPT_SUITE = """\
name: demo
target:
  type: prompt
  prompt: prompt.md
  model: claude-haiku-5-5
  max_tokens: 50
tests:
  - id: a
    vars: { topic: apples }
  - id: b
    vars: { topic: bananas }
  - id: c
    vars: { topic: cherries }
"""
