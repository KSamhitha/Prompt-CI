"""Suite-level env_file. Every value here is a fake sentinel; no real key is ever used."""

import json
import os
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from prompt_ci.cache import cache_key
from prompt_ci.cli import app
from prompt_ci.env import format_env_line, load_env_files
from prompt_ci.suite import SuiteError, load_suite

FAKE_KEY = "sk-ant-FAKE-SENTINEL-only-in-env-file-0000"
FAKE_A = "fake-value-A-from-first-file"
FAKE_B = "fake-value-B-from-second-file"
NAMES = ("ANTHROPIC_API_KEY", "PCI_TEST_A", "PCI_TEST_B", "PCI_TEST_C")

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Start with none of the test variables set, and restore the environment afterwards (the
    loader writes to os.environ, so setenv-then-delenv makes monkeypatch undo those writes)."""
    for name in NAMES:
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # so the repo's own .env is never read


SUITE = """\
name: env demo
target: {type: python, function: "echo_env_mod:fn"}
env_file: ENV_FILE
tests:
  - id: a
    input: ship it
    checks: [{type: contains, value: ship}]
"""


def project(tmp_path, env_file="../api/.env", suite=SUITE, files=None):
    """tmp_path/proj/suite/suite.yaml with env files under tmp_path/proj/api/."""
    files = {"api/.env": f"ANTHROPIC_API_KEY={FAKE_KEY}\n"} if files is None else files
    root = tmp_path / "proj"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    d = root / "suite"
    d.mkdir(parents=True, exist_ok=True)
    (d / "echo_env_mod.py").write_text("def fn(i, v):\n    return {'output': i}\n", encoding="utf-8")
    (d / "suite.yaml").write_text(suite.replace("ENV_FILE", env_file), encoding="utf-8")
    return d / "suite.yaml"


def invoke(tmp_path, suite_path, *args):
    return runner.invoke(app, ["run", str(suite_path), *args, "--out", str(tmp_path / "results"),
                               "--cache-dir", str(tmp_path / "cache")], env={"COLUMNS": "400"})


def all_written_text(tmp_path) -> str:
    results = tmp_path / "results"
    return "".join(p.read_text(encoding="utf-8") for p in sorted(results.glob("*.json*"))) if results.exists() else ""


# --- suite validation ------------------------------------------------------------------------------


def test_relative_path_resolves_from_the_suite_folder_not_the_cwd(tmp_path):
    path = project(tmp_path)
    suite = load_suite(path)
    assert suite.env_files == ["../api/.env"]
    assert suite.resolve("../api/.env").resolve() == (tmp_path / "proj" / "api" / ".env").resolve()
    assert "ANTHROPIC_API_KEY" not in os.environ  # loading a suite has no side effects

    res = invoke(tmp_path, path)
    assert res.exit_code == 0, res.output
    assert "env: loaded ../api/.env (1 variable: ANTHROPIC_API_KEY)" in res.output
    assert os.environ["ANTHROPIC_API_KEY"] == FAKE_KEY


def test_missing_env_file_is_exit_2_naming_the_resolved_path(tmp_path):
    path = project(tmp_path, env_file="[../api/.env, ../nope/.env]")
    res = invoke(tmp_path, path)
    assert res.exit_code == 2
    expected = str((tmp_path / "proj" / "nope" / ".env").resolve())
    assert f"env_file[1]: file not found: {expected}" in res.output.replace("\n", "")
    assert f"{path} is invalid:" in res.output.replace("\n", "")  # names the suite file, not a test
    assert "ANTHROPIC_API_KEY" not in os.environ and FAKE_KEY not in res.output

    with pytest.raises(SuiteError, match=r"env_file: file not found: .*missing\.env"):
        load_suite(project(tmp_path, env_file="missing.env"))


def test_blank_env_file_is_a_load_error(tmp_path):
    with pytest.raises(SuiteError, match="env_file: paths must not be blank"):
        load_suite(project(tmp_path, env_file='""'))


# --- --no-env-file ---------------------------------------------------------------------------------


def test_no_env_file_skips_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("PCI_TEST_C", "from-the-real-environment")  # as a CI secret would be
    path = project(tmp_path)
    for args in (["--dry-run", "--no-env-file"], ["--no-env-file"]):
        res = invoke(tmp_path, path, *args)
        assert res.exit_code == 0, res.output
        assert "env: env_file skipped (--no-env-file)" in res.output
        assert "env: loaded" not in res.output
        assert "ANTHROPIC_API_KEY" not in os.environ  # the env_file was not read
    assert os.environ["PCI_TEST_C"] == "from-the-real-environment"


def test_no_env_file_skips_the_missing_file_error(tmp_path):
    path = project(tmp_path, env_file="[../api/.env, ../nope/.env]")
    assert invoke(tmp_path, path).exit_code == 2  # without the flag: a suite error
    res = invoke(tmp_path, path, "--no-env-file")
    assert res.exit_code == 0, res.output
    assert "env: env_file skipped (--no-env-file)" in res.output and "file not found" not in res.output
    assert load_suite(path, check_env_files=False).env_files == ["../api/.env", "../nope/.env"]


def test_no_env_file_still_reads_the_cwd_dotenv(tmp_path):
    (tmp_path / ".env").write_text("PCI_TEST_C=cwd-only\n", encoding="utf-8")  # tmp_path is the cwd
    res = invoke(tmp_path, project(tmp_path), "--no-env-file")
    assert res.exit_code == 0, res.output
    assert os.environ["PCI_TEST_C"] == "cwd-only" and "ANTHROPIC_API_KEY" not in os.environ


# --- precedence ------------------------------------------------------------------------------------


def test_a_list_loads_in_order_and_the_first_file_wins(tmp_path):
    files = {"api/one.env": f"PCI_TEST_A={FAKE_A}\n",
             "api/two.env": f"PCI_TEST_A=from-two-should-lose\nPCI_TEST_B={FAKE_B}\n"}
    path = project(tmp_path, env_file="[../api/one.env, ../api/two.env]", files=files)
    res = invoke(tmp_path, path)
    assert res.exit_code == 0, res.output
    assert (os.environ["PCI_TEST_A"], os.environ["PCI_TEST_B"]) == (FAKE_A, FAKE_B)
    out = res.output
    first = out.index("env: loaded ../api/one.env (1 variable: PCI_TEST_A)")
    second = out.index("env: loaded ../api/two.env (1 variable: PCI_TEST_B; already set, kept: PCI_TEST_A)")
    assert first < second


def test_the_real_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-env-fake-value")
    res = invoke(tmp_path, project(tmp_path))
    assert res.exit_code == 0, res.output
    assert os.environ["ANTHROPIC_API_KEY"] == "real-env-fake-value"
    assert "env: loaded ../api/.env (0 variables; already set, kept: ANTHROPIC_API_KEY)" in res.output


def test_suite_env_file_beats_the_cwd_dotenv(tmp_path):
    (tmp_path / ".env").write_text("PCI_TEST_A=cwd-should-lose\nPCI_TEST_C=cwd-only\n", encoding="utf-8")
    path = project(tmp_path, files={"api/.env": f"PCI_TEST_A={FAKE_A}\n"})
    res = invoke(tmp_path, path)
    assert res.exit_code == 0, res.output
    assert os.environ["PCI_TEST_A"] == FAKE_A and os.environ["PCI_TEST_C"] == "cwd-only"


def test_loader_never_returns_values(tmp_path):
    f = tmp_path / "x.env"
    f.write_text(f"PCI_TEST_A={FAKE_A}\nPCI_TEST_B\n", encoding="utf-8")  # a bare name sets nothing
    [load] = load_env_files([("x.env", f)])
    assert (load.loaded, load.already_set) == (["PCI_TEST_A"], [])
    assert "PCI_TEST_B" not in os.environ
    assert FAKE_A not in repr(load) and FAKE_A not in format_env_line(load)


# --- secrecy and the cache -------------------------------------------------------------------------


def test_values_never_appear_in_output_jsonl_or_summary(tmp_path):
    files = {"api/.env": f"ANTHROPIC_API_KEY={FAKE_KEY}\nPCI_TEST_A={FAKE_A}\n"}
    path = project(tmp_path, files=files)
    dry = invoke(tmp_path, path, "--dry-run")
    assert dry.exit_code == 0, dry.output
    assert "env: loaded ../api/.env (2 variables: ANTHROPIC_API_KEY, PCI_TEST_A)" in dry.output

    for name in ("ANTHROPIC_API_KEY", "PCI_TEST_A"):
        os.environ.pop(name)  # so the real run loads them again
    res = invoke(tmp_path, path, "-v")
    assert res.exit_code == 0, res.output
    written = all_written_text(tmp_path)
    assert (tmp_path / "results" / "summary.json").exists() and "latest.jsonl" in os.listdir(tmp_path / "results")
    for value in (FAKE_KEY, FAKE_A):
        assert value not in dry.output and value not in res.output and value not in written


def test_cache_key_is_the_same_with_or_without_env_file(tmp_path):
    with_env = load_suite(project(tmp_path))
    without = load_suite(project(tmp_path / "other", suite=SUITE.replace("env_file: ENV_FILE\n", "")))
    assert without.env_files == []
    assert cache_key(with_env, with_env.tests[0]) == cache_key(without, without.tests[0])


# --- the judge sees a key that only exists in the env_file -----------------------------------------


JUDGED = SUITE.replace("checks: [{type: contains, value: ship}]",
                       "checks: [{type: llm_judge, question: 'Is it about shipping?', expect: yes}]"
                       ).replace("tests:", "judge: {model: claude-haiku-5-5, max_tokens: 100}\ntests:")


class FakeAsyncAnthropic:
    """Stands in for anthropic.AsyncAnthropic, which reads ANTHROPIC_API_KEY when it is constructed.
    Records the key it would have seen; answers every judge request with yes."""

    seen_keys: list[str | None] = []

    def __init__(self, **kwargs):
        FakeAsyncAnthropic.seen_keys.append(os.environ.get("ANTHROPIC_API_KEY"))
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        text = SimpleNamespace(type="text", text='{"reason": "It says ship.", "answer": "yes"}')
        return SimpleNamespace(model="claude-haiku-5-5", stop_reason="end_turn", content=[text],
                               usage=SimpleNamespace(input_tokens=40, output_tokens=10))


@pytest.fixture
def no_other_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-config"))
    for var in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    import anthropic

    FakeAsyncAnthropic.seen_keys = []
    monkeypatch.setattr(anthropic, "AsyncAnthropic", FakeAsyncAnthropic)


def test_the_judge_sees_a_key_that_only_exists_in_the_env_file(tmp_path, no_other_credentials):
    res = invoke(tmp_path, project(tmp_path, suite=JUDGED))  # the real ClaudeJudge, with a fake client
    assert res.exit_code == 0, res.output
    assert FakeAsyncAnthropic.seen_keys == [FAKE_KEY]
    row = json.loads((tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8"))
    assert row["checks"][0]["status"] == "pass" and row["checks"][0]["verdict"]["answer"] == "yes"
    assert FAKE_KEY not in res.output and FAKE_KEY not in all_written_text(tmp_path)


def test_without_env_file_the_judge_error_suggests_it(tmp_path, no_other_credentials):
    res = invoke(tmp_path, project(tmp_path, suite=JUDGED.replace("env_file: ENV_FILE\n", "")))
    assert res.exit_code == 1
    assert FakeAsyncAnthropic.seen_keys == []  # no credentials: no client is ever created
    row = json.loads((tmp_path / "results" / "latest.jsonl").read_text(encoding="utf-8"))
    assert row["checks"][0]["status"] == "error" and "env_file" in row["checks"][0]["verdict"]["error"]
