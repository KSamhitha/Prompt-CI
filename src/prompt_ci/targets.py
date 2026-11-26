"""The two target types: a prompt sent to Claude, or a Python function from the project under test."""

import asyncio
import copy
import importlib
import inspect
import os
import sys
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from prompt_ci.pricing import estimate_cost
from prompt_ci.suite import PromptTarget, PythonTarget, Suite

SDK_MAX_RETRIES = 1  # one retry on 429/5xx/connection errors, still inside our own timeout


@dataclass
class CallResult:
    output: str | dict | None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    model: str | None = None
    error: str | None = None
    timed_out: bool = False  # cost unknown; the runner charges the worst case to the cost guard

    @property
    def ok(self) -> bool:
        return self.error is None


PromptCaller = Callable[[PromptTarget, str, float], Awaitable[CallResult]]


# --- prompt target ---------------------------------------------------------------------------------


NO_CREDENTIALS = ("no Claude API credentials: set ANTHROPIC_API_KEY in the environment or a .env file in the "
                  "current folder, or point the suite's env_file at the .env that holds it")


def has_credentials() -> bool:
    """Whether the SDK has something to authenticate with: a key or token in the environment, or a
    profile saved by `ant auth login`."""
    if any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
        return True
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return (config_home / "anthropic").is_dir()


def make_anthropic_caller() -> PromptCaller:
    """A PromptCaller backed by the Anthropic SDK. The client is created on first use, so a run
    that is all cache hits (or a dry run) never needs credentials."""
    client = None

    async def call(target: PromptTarget, prompt: str, timeout: float) -> CallResult:
        nonlocal client
        import anthropic  # imported here so tests and python-only suites never touch it

        if client is None and not has_credentials():
            return CallResult(None, cost_usd=None, model=target.model, error=NO_CREDENTIALS)
        kwargs: dict[str, Any] = {
            "model": target.model,
            "max_tokens": target.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            # No temperature/top_p/top_k: API version 2026-10-21 rejects them with a 400.
        }
        if target.thinking:
            kwargs["thinking"] = {"type": target.thinking}
        if target.effort:
            kwargs["output_config"] = {"effort": target.effort}
        try:
            if client is None:
                client = anthropic.AsyncAnthropic(timeout=timeout, max_retries=SDK_MAX_RETRIES)
            response = await client.messages.create(**kwargs, timeout=timeout)
        except anthropic.APITimeoutError:
            return CallResult(None, cost_usd=None, model=target.model, error=f"timed out after {timeout:g}s",
                              timed_out=True)
        except anthropic.APIStatusError as e:
            return CallResult(None, cost_usd=None, model=target.model, error=f"API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return CallResult(None, cost_usd=None, model=target.model, error=f"connection error: {e}")
        except TypeError as e:
            if "authentication" not in str(e).lower():
                raise
            return CallResult(None, cost_usd=None, model=target.model, error=NO_CREDENTIALS)
        return parse_message(response, target)

    return call


def parse_message(response: Any, target: PromptTarget) -> CallResult:
    """Turn an Anthropic Message into a CallResult. Cost is priced from response.model, the model
    that actually answered."""
    model = getattr(response, "model", None) or target.model
    usage = response.usage
    in_tok, out_tok = int(usage.input_tokens or 0), int(usage.output_tokens or 0)
    cost = estimate_cost(model, in_tok, out_tok)
    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    result = CallResult(text, in_tok, out_tok, cost, model)
    stop = response.stop_reason
    if stop == "max_tokens":
        # Cut off mid-answer: never a valid answer, even if some text came back.
        result.output = None
        result.error = f"cut off at max_tokens ({target.max_tokens}); raise max_tokens"
    elif stop == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        result.output = None
        result.error = "model refused" + (f" ({category})" if category else "")
    return result


# --- python target ---------------------------------------------------------------------------------


class TargetError(Exception):
    pass


class _Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    model: str | None = None


class _PythonReturn(BaseModel):
    model_config = ConfigDict(extra="allow")
    output: str | dict
    usage: _Usage | None = None


def load_function(suite: Suite) -> Callable[..., Any]:
    """Import "module.path:function_name" from the suite's folder (plus target.python_path)."""
    target = suite.target
    assert isinstance(target, PythonTarget)
    roots = [str(suite.base_dir)] + [str(suite.resolve(p)) for p in target.python_path]
    for root in reversed(roots):
        if root not in sys.path:
            sys.path.insert(0, root)
    importlib.invalidate_caches()
    module_name, _, func_name = target.function.partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        raise TargetError(f"could not import {module_name!r} for target.function: {type(e).__name__}: {e}") from e
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise TargetError(f"{module_name!r} has no function {func_name!r} (target.function)")
    return fn


async def _run_in_daemon_thread(fn: Callable[..., Any], *args: Any) -> Any:
    """Like asyncio.to_thread, but in a daemon thread: if the call times out and hangs, it won't
    stop the process from exiting."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def settle(ok: bool, value: Any) -> None:
        if fut.done():
            return
        fut.set_result(value) if ok else fut.set_exception(value)

    def worker() -> None:
        try:
            value = fn(*args)
        except BaseException as e:  # noqa: BLE001 - handed to the awaiting task
            loop.call_soon_threadsafe(settle, False, e)
        else:
            loop.call_soon_threadsafe(settle, True, value)

    threading.Thread(target=worker, daemon=True, name="prompt-ci-target").start()
    return await fut


async def call_python(fn: Callable[..., Any], input_text: str, vars_: dict[str, Any], timeout: float) -> CallResult:
    """Call fn(input, vars) with a timeout and validate what it returns."""
    vars_copy = copy.deepcopy(vars_)  # the function can't mutate the suite
    try:
        if inspect.iscoroutinefunction(fn):
            raw = await asyncio.wait_for(fn(input_text, vars_copy), timeout)
        else:
            raw = await asyncio.wait_for(_run_in_daemon_thread(fn, input_text, vars_copy), timeout)
    except TimeoutError:
        return CallResult(None, cost_usd=None, error=f"timed out after {timeout:g}s", timed_out=True)
    except Exception as e:
        return CallResult(None, cost_usd=None, error=f"{type(e).__name__}: {e}")
    try:
        ret = _PythonReturn.model_validate(raw)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "return value"
        return CallResult(None, cost_usd=None, error=f'function must return a dict like {{"output": str | dict}}; {where}: {first["msg"]}')
    usage = ret.usage or _Usage()
    cost = usage.cost_usd if usage.cost_usd is not None else (
        estimate_cost(usage.model, usage.input_tokens, usage.output_tokens)
        if usage.input_tokens or usage.output_tokens
        else 0.0
    )
    return CallResult(ret.output, usage.input_tokens, usage.output_tokens, cost, usage.model)
