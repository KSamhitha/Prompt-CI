"""Runs a suite: concurrency limit, per-call timeout, cache, cost guard. Also builds the dry-run plan."""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from prompt_ci.cache import JUDGE_SUBDIR, Cache, cache_key, judge_cache_key
from prompt_ci.checks import (ERROR, FAIL, NOT_RUN, PASS, CheckResult, JudgeRequest, LlmJudge, checks_not_run,
                              make_context, make_record, run_check)
from prompt_ci.judge import (ANTHROPIC_PROVIDER, JEV_PROVIDER, Judge, JudgeSettings, Verdict, estimate_jev_tokens,
                             make_judge, verdict_from_cache)
from prompt_ci.pricing import budget_cost
from prompt_ci.suite import Case, PromptTarget, Suite
from prompt_ci.targets import CallResult, PromptCaller, TargetError, call_python, load_function, make_anthropic_caller
from prompt_ci.template import TemplateError

logger = logging.getLogger("prompt_ci")

DEFAULT_CONCURRENCY = 5
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_COST = 1.00


@dataclass
class Result:
    test_id: str
    status: str  # "ok" | "error" | "skipped"
    output: str | dict | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    latency_ms: int = 0
    model: str | None = None
    cached: bool = False
    error: str | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def count_checks(self, status: str) -> int:
        return sum(c["status"] == status for c in self.checks)

    @property
    def passed(self) -> bool:
        """A test passes when its call succeeded and every check passed."""
        return self.status == "ok" and all(c["status"] == PASS for c in self.checks)


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


@dataclass
class RunReport:
    suite_name: str
    results: list[Result]
    wall_time_s: float
    max_cost: float
    stopped_by_cost: bool
    run_id: str = field(default_factory=new_run_id)

    # Costs are always floats (0.0, never 0): sum() of nothing is the int 0, so start from 0.0.

    @property
    def target_cost(self) -> float:
        return sum((r.cost_usd or 0.0 for r in self.results), 0.0)

    def verdicts(self) -> list[dict[str, Any]]:
        return [c["verdict"] for r in self.results for c in r.checks if c.get("verdict")]

    @property
    def judge_cost(self) -> float:
        return sum((v["cost_usd"] or 0.0 for v in self.verdicts() if not v["cached"]), 0.0)

    @property
    def judge_calls(self) -> int:
        """Judge calls made this run (including ones that came back as errors)."""
        return sum(not v["cached"] for v in self.verdicts())

    @property
    def judge_cached(self) -> int:
        return sum(v["cached"] for v in self.verdicts())

    @property
    def has_judge_checks(self) -> bool:
        return any(c["type"] == "llm_judge" for r in self.results for c in r.checks)

    @property
    def total_cost(self) -> float:
        return self.target_cost + self.judge_cost

    def count(self, status: str) -> int:
        return sum(r.status == status for r in self.results)

    @property
    def cached(self) -> int:
        return sum(r.cached for r in self.results)

    def count_checks(self, status: str) -> int:
        return sum(r.count_checks(status) for r in self.results)

    @property
    def checks_run(self) -> int:
        return self.count_checks(PASS) + self.count_checks(FAIL) + self.count_checks(ERROR)

    @property
    def pass_rate(self) -> float | None:
        """Checks passed / checks run. None when no check ran."""
        return self.count_checks(PASS) / self.checks_run if self.checks_run else None

    def by_check_type(self) -> dict[str, dict[str, Any]]:
        """Per check type: how many ran, passed, failed (errors included), errored, weren't run, and
        the pass rate."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.results:
            for c in r.checks:
                row = out.setdefault(c["type"], {"run": 0, "passed": 0, "failed": 0, "errored": 0, "not_run": 0})
                if c["status"] == NOT_RUN:
                    row["not_run"] += 1
                else:
                    row["run"] += 1
                    row["passed" if c["status"] == PASS else "failed"] += 1
                    row["errored"] += c["status"] == ERROR
        for row in out.values():
            row["pass_rate"] = row["passed"] / row["run"] if row["run"] else None
        return dict(sorted(out.items()))

    @property
    def all_passed(self) -> bool:
        """Exit code 0: every test ran OK and every check passed."""
        return all(r.passed for r in self.results)


class UnknownTestError(ValueError):
    pass


def select_tests(suite: Suite, only: list[str] | None) -> list[Case]:
    if not only:
        return list(suite.tests)
    ids = {t.id for t in suite.tests}
    unknown = [o for o in only if o not in ids]
    if unknown:
        raise UnknownTestError(f"--only: no test with id {', '.join(map(repr, unknown))} (known: {', '.join(sorted(ids))})")
    wanted = set(only)
    return [t for t in suite.tests if t.id in wanted]


# --- dry run ---------------------------------------------------------------------------------------


@dataclass
class PlanItem:
    test_id: str
    cache: str  # "hit" | "miss" | "miss (--no-cache)" | "error"
    key: str | None = None
    error: str | None = None
    judge_hits: int = 0
    judge_misses: int = 0  # judge calls a run would make (some only after the target answers)
    judge_after_target: int = 0  # of the misses: unknown until the target answers, so counted as calls


def _plan_judges(suite: Suite, case: Case, item: PlanItem, cache: Cache, use_cache: bool) -> None:
    """Judge hits/misses for one test. A judge key needs the target's output, so it is only known
    when the target is a cache hit; otherwise every judge check counts as a call."""
    specs = [s for s in suite.checks_for(case) if isinstance(s.check, LlmJudge)]
    if not specs or item.cache == "error":
        return
    entry = cache.get(item.key) if item.cache == "hit" else None
    if entry is None:
        item.judge_misses = item.judge_after_target = len(specs)
        return
    judge_cache = judge_cache_for(cache)
    context = make_context(case.id, suite.input_for(case), suite.vars_for(case), suite.base_dir)
    for spec in specs:
        req = spec.check.prepare(entry.get("output"), context)
        if isinstance(req, CheckResult):
            continue  # fails without a judge call (e.g. a missing field)
        if use_cache and judge_cache.has(judge_cache_key(req)):
            item.judge_hits += 1
        else:
            item.judge_misses += 1


def plan(suite: Suite, cache: Cache, *, use_cache: bool = True, only: list[str] | None = None) -> list[PlanItem]:
    """What a run would do, for targets and judges. Reads the caches only: no model call, no import
    of the target."""
    items = []
    for case in select_tests(suite, only):
        try:
            key = cache_key(suite, case)
        except (TemplateError, OSError) as e:
            items.append(PlanItem(case.id, "error", error=str(e)))
            continue
        if not use_cache:
            status = "miss (--no-cache)"
        else:
            status = "hit" if cache.has(key) else "miss"
        item = PlanItem(case.id, status, key)
        _plan_judges(suite, case, item, cache, use_cache)
        items.append(item)
    return items


# --- run -------------------------------------------------------------------------------------------


JudgeFactory = Callable[[JudgeSettings], Judge]


def _usd(cost: float | None) -> float | None:
    """A cost as a float (a custom caller or judge may report 0 as an int); None stays None."""
    return None if cost is None else float(cost)


def judge_cache_for(cache: Cache) -> Cache:
    return Cache(cache.directory / JUDGE_SUBDIR)


def worst_case_judge_cost(req: JudgeRequest) -> float:
    """What a judge call that timed out (cost unknown, maybe billed in full) counts against --max-cost."""
    s = req.settings
    if s.provider == JEV_PROVIDER:  # output tokens are free; charge an over-estimate of the input
        return budget_cost(s.model, estimate_jev_tokens(req.question, req.content, req.context), 0)
    return budget_cost(s.model, 0, s.max_tokens)


def verdict_record(question: str, v: Verdict, cached: bool, settings: JudgeSettings | None = None) -> dict[str, Any]:
    """What the JSONL stores for every judge check, so verdicts can be compared with hand labels.
    A Jev verdict also has its provider, p_yes and the threshold that turned p_yes into the answer."""
    record = {"question": question, "answer": v.answer, "reason": v.reason, "model": v.model,
              "input_tokens": v.input_tokens, "output_tokens": v.output_tokens, "cost_usd": v.cost_usd,
              "latency_ms": v.latency_ms, "cached": cached, "error": v.error}
    if settings is not None and settings.provider != ANTHROPIC_PROVIDER:
        record["provider"] = settings.provider
        record["threshold"] = settings.threshold
    if v.p_yes is not None:
        record["p_yes"] = v.p_yes
    return record


def judge_request_record(req: JudgeRequest) -> dict[str, Any]:
    """What the judge was shown (the rendered question, the judged content, the evidence and the
    input, or None without include_input), so `prompt-ci label` can show a person exactly the same."""
    return {"question": req.question, "content": req.content, "evidence": req.context.evidence,
            "input": req.context.input}


@dataclass
class Budget:
    """--max-cost: what a run has spent (unpriced models count at the top price), shared by target
    and judge calls. Checked right before every uncached call."""

    max_cost: float
    spent: float = 0.0
    stopped: bool = False

    def allows_call(self) -> bool:
        if self.stopped or self.spent >= self.max_cost:
            self.stopped = True
        return not self.stopped

    def stop_detail(self, what: str) -> str:
        return f"not run: {what} not made; run spend ${self.spent:.4f} reached --max-cost ${self.max_cost:.2f}"


class JudgeCaller:
    """One judge request -> a Verdict, with the judge cache, the cost guard, the timeout and the
    shared concurrency limit. Used by `run` and by `rejudge`, so both behave the same way."""

    def __init__(self, cache: Cache, budget: Budget, sem: asyncio.Semaphore, timeout: float,
                 judge_factory: JudgeFactory | None = None):
        self.judge_cache = judge_cache_for(cache)
        self.budget = budget
        self.sem = sem
        self.timeout = timeout
        self.judge_factory = judge_factory
        self.judges: dict[JudgeSettings, Judge] = {}

    def _judge_for(self, settings: JudgeSettings) -> Judge:
        if settings not in self.judges:
            factory = self.judge_factory or make_judge
            self.judges[settings] = factory(settings)
        return self.judges[settings]

    async def _ask(self, req: JudgeRequest) -> Verdict:
        start = time.perf_counter()
        try:
            judge = self._judge_for(req.settings)
            verdict = await asyncio.wait_for(judge.judge(req.question, req.content, req.context, timeout=self.timeout),
                                             self.timeout)
        except TimeoutError:
            verdict = Verdict(None, model=req.settings.model, cost_usd=None,
                              error=f"judge timed out after {self.timeout:g}s", timed_out=True)
        except Exception as e:  # e.g. a broken judge: recorded, the run goes on
            verdict = Verdict(None, model=req.settings.model, cost_usd=None, error=f"{type(e).__name__}: {e}")
        if not verdict.latency_ms:
            verdict.latency_ms = int((time.perf_counter() - start) * 1000)
        verdict.cost_usd = _usd(verdict.cost_usd)
        if verdict.error is None and verdict.answer not in ("yes", "no"):
            verdict.error = f"judge returned no valid verdict (answer {verdict.answer!r})"
        return verdict

    def _charge(self, v: Verdict, req: JudgeRequest) -> float:
        if v.cost_usd is not None:
            return v.cost_usd
        if v.timed_out:  # may still be billed in full; count the worst case
            return worst_case_judge_cost(req)
        return budget_cost(v.model, v.input_tokens, v.output_tokens)

    async def verdict(self, req: JudgeRequest, test_id: str, *, read_cache: bool = True,
                      write_cache: bool = True) -> tuple[Verdict, bool] | None:
        """(verdict, cached), or None when the cost guard stopped the call. Judge errors are never cached."""
        key = judge_cache_key(req)
        entry = self.judge_cache.get(key) if read_cache else None
        if entry is not None:
            return verdict_from_cache(entry, req.settings), True
        async with self.sem:  # judge calls share the run's concurrency limit
            if not self.budget.allows_call():
                return None
            verdict = await self._ask(req)
        self.budget.spent += self._charge(verdict, req)
        logger.info("judge test=%s model=%s answer=%s p_yes=%s in=%d out=%d cost=%s latency_ms=%d error=%s",
                    test_id, verdict.model, verdict.answer, verdict.p_yes, verdict.input_tokens,
                    verdict.output_tokens, verdict.cost_usd, verdict.latency_ms, verdict.error)
        if verdict.ok and write_cache:
            entry = {
                "test_id": test_id, "question": req.question, "answer": verdict.answer, "reason": verdict.reason,
                "model": verdict.model, "input_tokens": verdict.input_tokens,
                "output_tokens": verdict.output_tokens, "cost_usd": verdict.cost_usd,
                "latency_ms": verdict.latency_ms, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            if verdict.p_yes is not None:
                entry["p_yes"] = verdict.p_yes  # the answer is re-derived from it at the current threshold
            self.judge_cache.put(key, entry)
        return verdict, False

    async def aclose(self) -> None:
        """Close any HTTP clients the judges opened."""
        for judge in self.judges.values():
            close = getattr(judge, "aclose", None)
            if close is not None:
                await close()


class _Runner:
    def __init__(self, suite: Suite, cache: Cache, *, use_cache: bool, max_cost: float, timeout: float,
                 concurrency: int, prompt_caller: PromptCaller | None,
                 on_result: Callable[[Result], None] | None, judge_factory: JudgeFactory | None = None):
        self.suite = suite
        self.cache = cache
        self.use_cache = use_cache
        self.budget = Budget(max_cost)
        self.timeout = timeout
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.judges = JudgeCaller(cache, self.budget, self.sem, timeout, judge_factory)
        self.prompt_caller = prompt_caller
        self.on_result = on_result
        self._fn = None
        self._fn_error: str | None = None
        self._fn_lock = asyncio.Lock()

    async def _python_fn(self):
        async with self._fn_lock:
            if self._fn is None and self._fn_error is None:
                try:
                    self._fn = load_function(self.suite)
                except TargetError as e:
                    self._fn_error = str(e)
        if self._fn_error:
            raise TargetError(self._fn_error)
        return self._fn

    async def _call(self, case: Case, prompt: str | None) -> CallResult:
        target = self.suite.target
        if isinstance(target, PromptTarget):
            if self.prompt_caller is None:
                self.prompt_caller = make_anthropic_caller()
            try:
                result = await asyncio.wait_for(self.prompt_caller(target, prompt, self.timeout), self.timeout)
            except TimeoutError:
                result = CallResult(None, cost_usd=None, model=target.model,
                                    error=f"timed out after {self.timeout:g}s", timed_out=True)
            except Exception as e:  # e.g. no credentials: recorded, the run goes on
                result = CallResult(None, cost_usd=None, model=target.model, error=f"{type(e).__name__}: {e}")
            return result
        try:
            fn = await self._python_fn()
        except TargetError as e:
            return CallResult(None, cost_usd=None, error=str(e))
        return await call_python(fn, self.suite.input_for(case), self.suite.vars_for(case), self.timeout)

    def _charge(self, call: CallResult) -> float:
        """What a finished call counts against --max-cost."""
        if call.cost_usd is not None:
            return call.cost_usd
        target = self.suite.target
        if call.timed_out and isinstance(target, PromptTarget):
            # A timed-out request may still be billed in full; count its worst case.
            return budget_cost(target.model, 0, target.max_tokens)
        return budget_cost(call.model, call.input_tokens, call.output_tokens)

    async def run_one(self, case: Case) -> Result:
        async with self.sem:
            result = await self._run_one(case)
        logger.info("test=%s status=%s model=%s in=%d out=%d cost=%s latency_ms=%d cached=%s error=%s",
                    result.test_id, result.status, result.model, result.input_tokens, result.output_tokens,
                    result.cost_usd, result.latency_ms, result.cached, result.error)
        result.checks = await self._check(case, result)  # judge calls take the semaphore themselves
        if self.on_result:
            self.on_result(result)
        return result

    async def _check(self, case: Case, result: Result) -> list[dict[str, Any]]:
        """Checks run on every result, cached or not; they are not part of the cache key, so
        editing a check never costs a target call."""
        specs = self.suite.checks_for(case)
        if result.status != "ok":
            return checks_not_run(specs, f"test {'was skipped' if result.status == 'skipped' else 'errored'}")
        try:
            input_text = self.suite.input_for(case)
        except OSError as e:
            input_text = ""
            logger.warning("test=%s could not read input for check context: %s", case.id, e)
        context = make_context(case.id, input_text, self.suite.vars_for(case), self.suite.base_dir)

        async def one(spec):
            if isinstance(spec.check, LlmJudge):
                return await self._judge_check(case, spec, result.output, context)
            return run_check(spec, result.output, case, context)

        return list(await asyncio.gather(*(one(s) for s in specs)))

    # --- judge checks ------------------------------------------------------------------------------

    async def _judge_check(self, case: Case, spec: Any, output: Any, context: dict[str, Any]) -> dict[str, Any]:
        check: LlmJudge = spec.check
        req = check.prepare(output, context)
        if isinstance(req, CheckResult):  # e.g. a missing field: fails without asking the judge
            return make_record(spec, PASS if req.passed else FAIL, req.detail, verdict=None)
        got = await self.judges.verdict(req, case.id, read_cache=self.use_cache)
        if got is None:  # cost guard, as for targets
            return make_record(spec, NOT_RUN, self.budget.stop_detail("judge call"), verdict=None)
        verdict, cached = got
        record = verdict_record(req.question, verdict, cached, req.settings)
        seen = judge_request_record(req)
        if not verdict.ok:
            return make_record(spec, ERROR, f"judge error: {verdict.error}", verdict=record, judge_request=seen)
        result = check.decide(verdict)
        return make_record(spec, PASS if result.passed else FAIL, result.detail, verdict=record, judge_request=seen)

    async def _run_one(self, case: Case) -> Result:
        start = time.perf_counter()
        elapsed = lambda: int((time.perf_counter() - start) * 1000)  # noqa: E731
        prompt = None
        try:
            if isinstance(self.suite.target, PromptTarget):
                prompt = self.suite.render_prompt(case)
            key = cache_key(self.suite, case, prompt)
        except (TemplateError, OSError) as e:
            return Result(case.id, "error", error=str(e), latency_ms=elapsed())

        if self.use_cache:
            entry = self.cache.get(key)
            if entry is not None:
                return Result(case.id, "ok", output=entry.get("output"), input_tokens=entry.get("input_tokens", 0),
                              output_tokens=entry.get("output_tokens", 0), cost_usd=0.0, latency_ms=elapsed(),
                              model=entry.get("model"), cached=True)

        # Cost guard: checked right before every uncached call.
        if not self.budget.allows_call():
            b = self.budget
            return Result(case.id, "skipped", model=getattr(self.suite.target, "model", None),
                          error=f"skipped: run spend ${b.spent:.4f} reached --max-cost ${b.max_cost:.2f}")

        call = await self._call(case, prompt)
        call.cost_usd = _usd(call.cost_usd)
        self.budget.spent += self._charge(call)
        result = Result(case.id, "ok" if call.ok else "error", output=call.output, input_tokens=call.input_tokens,
                        output_tokens=call.output_tokens, cost_usd=call.cost_usd, latency_ms=elapsed(),
                        model=call.model, error=call.error)
        if call.ok:  # failures, timeouts and truncated answers are never cached
            self.cache.put(key, {
                "test_id": case.id, "output": call.output, "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens, "cost_usd": call.cost_usd, "model": call.model,
                "latency_ms": result.latency_ms, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
        return result


async def run_suite_async(suite: Suite, *, cache: Cache, use_cache: bool = True, max_cost: float = DEFAULT_MAX_COST,
                          timeout: float = DEFAULT_TIMEOUT_S, concurrency: int = DEFAULT_CONCURRENCY,
                          only: list[str] | None = None, prompt_caller: PromptCaller | None = None,
                          on_result: Callable[[Result], None] | None = None,
                          judge_factory: JudgeFactory | None = None) -> RunReport:
    cases = select_tests(suite, only)
    runner = _Runner(suite, cache, use_cache=use_cache, max_cost=max_cost, timeout=timeout,
                     concurrency=concurrency, prompt_caller=prompt_caller, on_result=on_result,
                     judge_factory=judge_factory)
    start = time.perf_counter()
    try:
        results = await asyncio.gather(*(runner.run_one(c) for c in cases))
    finally:
        await runner.judges.aclose()
    return RunReport(suite.name, list(results), time.perf_counter() - start, max_cost, runner.budget.stopped)


def run_suite(suite: Suite, **kwargs: Any) -> RunReport:
    return asyncio.run(run_suite_async(suite, **kwargs))
