"""Check registry. Day 6: a stub, so every check is reported as "not run". Day 7 registers real checks."""

from collections.abc import Callable
from typing import Any

from prompt_ci.suite import CheckSpec

NOT_RUN = "not run"

# check type -> function(output, params) -> (passed, message). Empty until Day 7.
CHECKS: dict[str, Callable[[Any, dict[str, Any]], tuple[bool, str]]] = {}


def register(name: str):
    def deco(fn):
        CHECKS[name] = fn
        return fn

    return deco


def run_checks(specs: list[CheckSpec], output: Any) -> list[dict[str, Any]]:
    """One entry per check. Nothing is evaluated yet."""
    return [{"type": s.type, "params": s.params, "status": NOT_RUN} for s in specs]
