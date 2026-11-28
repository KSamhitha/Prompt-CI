"""On-disk result cache. One JSON file per key in .prompt-ci-cache/."""

import hashlib
import json
from pathlib import Path
from typing import Any

from prompt_ci.suite import Case, PromptTarget, Suite

DEFAULT_CACHE_DIR = Path(".prompt-ci-cache")
KEY_VERSION = 1  # bump to invalidate every entry when the key recipe changes


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_key(suite: Suite, case: Case, rendered_prompt: str | None = None) -> str:
    """sha256 of everything that can change the answer: target type, rendered prompt (prompt
    target) or function path (python target), input, vars, model, max_tokens, request settings,
    and the contents of every cache_files entry."""
    target = suite.target
    parts: dict[str, Any] = {
        "v": KEY_VERSION,
        "target_type": target.type,
        "input": suite.input_for(case),
        "vars": suite.vars_for(case),
        "cache_files": {f: file_sha256(suite.resolve(f)) for f in suite.cache_files},
    }
    if isinstance(target, PromptTarget):
        parts |= {
            "prompt": rendered_prompt if rendered_prompt is not None else suite.render_prompt(case),
            "model": target.model,
            "max_tokens": target.max_tokens,
            "thinking": target.thinking,
            "effort": target.effort,
        }
    else:
        parts |= {"function": target.function, "model": None, "max_tokens": None}
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


JUDGE_SUBDIR = "judge"  # judge verdicts live in their own folder, apart from target results


def judge_cache_key(request: Any) -> str:
    """sha256 of everything a judge sees: its model and settings, the rendered question, the judged
    content, the evidence and the input (None unless include_input). `request` is a JudgeRequest.
    Nothing about the target is in it, so changing a question never re-runs the target.

    A Jev judge's key is its provider, model and the exact `state` and `questions` it is sent (so:
    the question, content, evidence and input). The threshold is NOT in it: the cache stores p_yes,
    and the answer is re-derived at the current threshold, so changing the threshold costs nothing."""
    from prompt_ci.judge import JEV_PROVIDER, jev_body

    s = request.settings
    if s.provider == JEV_PROVIDER:
        body = jev_body(s.model, request.question, request.content, request.context)
        parts: dict[str, Any] = {"v": KEY_VERSION, "kind": "judge", "provider": s.provider, **body}
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
    # The Claude recipe is unchanged (no provider field), so existing cache entries still hit.
    parts = {
        "v": KEY_VERSION,
        "kind": "judge",
        "model": s.model,
        "max_tokens": s.max_tokens,
        "thinking": s.thinking,
        "effort": s.effort,
        "question": request.question,
        "content": request.content,
        "evidence": request.context.evidence,
        "input": request.context.input,
    }
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Cache:
    def __init__(self, directory: Path = DEFAULT_CACHE_DIR):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def has(self, key: str) -> bool:
        return self._path(key).is_file()

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            return None  # a corrupt entry is a miss; the next successful call overwrites it

    def put(self, key: str, entry: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)  # atomic on the same volume, so readers never see half a file
