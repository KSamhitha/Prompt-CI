"""Load a suite's env_file(s) into the process environment.

Precedence: variables already set in the real environment always win; then the suite's env files,
in order (an earlier file wins over a later one); then the .env in the current folder (loaded by the
CLI afterwards). Nothing is ever overridden.

Values are never printed, logged, returned or stored: an EnvLoad holds the file and variable NAMES only.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


@dataclass
class EnvLoad:
    shown_path: str  # the path as written in the suite
    loaded: list[str] = field(default_factory=list)  # names set from this file
    already_set: list[str] = field(default_factory=list)  # names in the file that were already set


def load_env_files(files: list[tuple[str, Path]]) -> list[EnvLoad]:
    """Load each (shown_path, resolved_path) in order, setting only variables that aren't set yet."""
    loads = []
    for shown, path in files:
        load = EnvLoad(shown)
        for name, value in dotenv_values(path).items():
            if value is None:  # a bare `NAME` line with no `=`: nothing to set
                continue
            if name in os.environ:
                load.already_set.append(name)
            else:
                os.environ[name] = value
                load.loaded.append(name)
        loads.append(load)
    return loads


def format_env_line(load: EnvLoad) -> str:
    """e.g. 'env: loaded ../api/.env (1 variable: ANTHROPIC_API_KEY)'. Names only, never values."""
    n = len(load.loaded)
    text = f"{n} variable{'' if n == 1 else 's'}" + (f": {', '.join(load.loaded)}" if n else "")
    if load.already_set:
        text += f"; already set, kept: {', '.join(load.already_set)}"
    return f"env: loaded {load.shown_path} ({text})"
