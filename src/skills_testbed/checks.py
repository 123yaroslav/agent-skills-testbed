"""One check of a skill edit, from two versions of the skill to a status.

Runs of the old version come from the cache, missing runs go to the agent. The permutation
test decides, the classifier names the cause of every failure, the report explains both.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

from skills_testbed.failure_cause import (
    SYSTEM_PROMPT,
    Cause,
    FailedRun,
    Verdict,
    action,
    build_prompt,
    parse_answer,
    sure_rules,
)
from skills_testbed.library import Library, edit, library_hash, neighbour, with_skill
from skills_testbed.llm import LLMError
from skills_testbed.regression import Sequential, permutation_pvalue, success_rate
from skills_testbed.runner import Runner, RunRequest
from skills_testbed.scenarios import Scenario, scenarios_of
from skills_testbed.store import RunKey, RunRecord, Store

Ask = Callable[[str, str], tuple[str, float]]  # (system prompt, prompt) -> text and price
DAY = 86400.0

# Tuned in notebooks/models.ipynb for 12 scenarios with 3 runs, plus 2 runs if borderline.
THRESHOLDS = Sequential(alpha1=0.02, gray=0.4, alpha2=0.08)


@dataclass(frozen=True)
class Config:
    model: str = "claude-haiku-5-5"
    runs_first: int = 3
    runs_more: int = 2
    max_reruns: int = 2  # extra tries after a broken infrastructure
    check_budget_usd: float = 5.0
    week_budget_usd: float = 45.0
    cache_days: float = 7.0
    slots: int = 8  # agents running at the same time
    thresholds: Sequential = THRESHOLDS


class BudgetError(RuntimeError):
    """The check spent its limit."""


class InfrastructureError(RuntimeError):
    """A run failed for reasons outside the agent and reruns did not help."""


class Classifier:
    """Rules, then an LLM. If the LLM is down the cause is "unsure" and the check goes on."""

    def __init__(self, store: Store, ask: Ask | None, model: str) -> None:
        self.store = store
        self.ask = ask
        self.model = model

    def classify(self, run: FailedRun) -> tuple[Verdict, float]:
        rule = sure_rules(run)
        if rule is not None:
            return rule, 0.0
        prompt = build_prompt(run)
        key = hashlib.sha256(f"{self.model}\n{SYSTEM_PROMPT}\n{prompt}".encode()).hexdigest()
        answer, cost = self.store.cached_answer(key), 0.0
        if answer is None:
            if self.ask is None:
                return Verdict(Cause.UNSURE, "llm_off"), 0.0
            try:
                answer, cost = self.ask(SYSTEM_PROMPT, prompt)
            except LLMError as e:
                return Verdict(Cause.UNSURE, "llm_unavailable", str(e)), 0.0
            self.store.save_answer(key, answer, cost)
        return parse_answer(answer, prompt), cost


class Budget:
    """Money of one check. Runs in flight may go a little over the limit, new ones stop."""

    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.spent = 0.0
        self.runs = 0

    def charge(self, usd: float) -> None:
        self.spent += usd

    def ensure(self) -> None:
        if self.spent >= self.limit:
            raise BudgetError(f"spent {self.spent:.2f} USD of {self.limit:.2f}")


class Checker:
    def __init__(self, store: Store, runner: Runner, classifier: Classifier, config: Config):
        self.store = store
        self.runner = runner
        self.classifier = classifier
        self.config = config
        self._slots = asyncio.Semaphore(config.slots)
        # Two checks often need the same old version, the second waits and takes it from cache.
        self._locks: defaultdict[RunKey, asyncio.Lock] = defaultdict(asyncio.Lock)

    def key(self, library: Library, scenario: Scenario, purpose: str = "check") -> RunKey:
        return RunKey(
            library=library_hash(library),
            scenario=scenario.id,
            digest=scenario.digest(),
            model=self.config.model,
            agent_version=self.runner.agent_version,
            purpose=purpose,
        )

    async def _one_run(
        self,
        library: Library,
        scenario: Scenario,
        key: RunKey,
        attempt: int,
        budget: Budget,
        skill_edit: str,
    ) -> None:
        """Run until the result is valid, at most 1 + max_reruns times."""
        verdict = Verdict(Cause.UNSURE, "none")
        for _ in range(1 + self.config.max_reruns):
            async with self._slots:
                budget.ensure()
                request = RunRequest(scenario, library, self.config.model, attempt)
                run = await self.runner.run(request)
                cost = run.cost_usd
                verdict = run.verdict or Verdict(Cause.UNSURE, "no_log")
                log = replace(run.log, skill_edit=skill_edit) if run.log else None
                if not run.success and run.verdict is None and log is not None:
                    verdict, llm_cost = await asyncio.to_thread(self.classifier.classify, log)
                    cost += llm_cost
            budget.charge(cost)
            budget.runs += 1
            broken = not run.success and action(verdict.cause) == "rerun"
            run_id = self.store.add_run(
                key,
                RunRecord(
                    success=run.success,
                    infrastructure=broken,
                    timed_out=run.timed_out,
                    skills=run.skills,
                    message=run.message,
                    cause="" if run.success else verdict.cause.value,
                    cause_source="" if run.success else verdict.source,
                    quote="" if run.success else verdict.quote[:300],
                    cost_usd=cost,
                    seconds=run.seconds,
                    created_at=time.time(),
                ),
            )
            if log is not None:
                self.store.save_log(run_id, asdict(log))
            if not broken:
                return
        raise InfrastructureError(f"{scenario.id}, {verdict.source}, {verdict.quote[:150]}")

    async def collect(
        self,
        library: Library,
        scenario: Scenario,
        need: int,
        budget: Budget,
        purpose: str = "check",
        skill_edit: str = "",
    ) -> list[RunRecord]:
        """The first `need` valid runs of this version, cached ones included."""
        key = self.key(library, scenario, purpose)
        since = time.time() - self.config.cache_days * DAY
        async with self._locks[key]:
            have = len(self.store.runs(key, since))
            await _all(
                self._one_run(library, scenario, key, attempt, budget, skill_edit)
                for attempt in range(have, need)
            )
            return self.store.runs(key, since)[:need]

    async def _both(
        self,
        old: Library,
        new: Library,
        scenarios: list[Scenario],
        need: int,
        budget: Budget,
    ) -> tuple[list[list[RunRecord]], list[list[RunRecord]]]:
        diff = edit(old, new)  # only runs of the new version can fail because of the edit
        jobs = [self.collect(new, s, need, budget, skill_edit=diff) for s in scenarios]
        jobs += [self.collect(old, s, need, budget) for s in scenarios]
        done: list[list[RunRecord]] = await _all(jobs)
        return done[len(scenarios) :], done[: len(scenarios)]

    async def run(self, check_id: str, skill: str, old: Library, new: Library) -> None:
        """Run the whole check and write its result. Never raises on an expected failure."""
        c, budget, started = self.config, Budget(self.config.check_budget_usd), time.time()
        near = neighbours(old, new, skill)
        scenarios = [s for name in (skill, *near) for s in scenarios_of(name)]
        result: dict[str, Any] = {
            "skill": skill,
            "neighbours": near,
            "model": c.model,
            "agent_version": self.runner.agent_version,
            "stages": [],
            "scenarios": [],
            "failures": [],
            "notes": [],
        }
        status = "passed"
        try:
            old_runs, new_runs = await self._both(old, new, scenarios, c.runs_first, budget)
            p = _pvalue(old_runs, new_runs)
            decision = c.thresholds.stage_one(p)
            result["stages"].append({"runs": c.runs_first, "p_value": p, "decision": decision})
            self.store.first_status(check_id, decision)
            if decision == "more":
                need = c.runs_first + c.runs_more
                old_runs, new_runs = await self._both(old, new, scenarios, need, budget)
                p = _pvalue(old_runs, new_runs)
                decision = c.thresholds.stage_two(p)
                result["stages"].append({"runs": need, "p_value": p, "decision": decision})
            status = "blocked" if decision == "block" else "passed"
            result |= _compare(scenarios, old_runs, new_runs, set(old))
            if status == "passed" and result["skill_choice"]["p_value"] <= c.thresholds.alpha1:
                status = "warning"
                result["notes"].append({"kind": "skill_choice", "detail": ""})
        except BudgetError as e:
            status = "warning"
            result["notes"].append({"kind": "budget", "detail": str(e)})
        except InfrastructureError as e:
            status = "warning"
            result["notes"].append({"kind": "infrastructure", "detail": str(e)})
        result |= {
            "runs_made": budget.runs,
            "cost_usd": round(budget.spent, 6),
            "seconds": round(time.time() - started, 3),
        }
        self.store.finish(check_id, status, result)


async def _all[T](jobs: Any) -> list[T]:
    """Like gather, but the first error cancels the rest, so no money goes to a dead check."""
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(job) for job in jobs]
    except* (BudgetError, InfrastructureError) as errors:
        error: BaseException = errors
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        raise error from None
    return [task.result() for task in tasks]


def neighbours(old: Library, new: Library, skill: str) -> list[str]:
    """The closest skill before the edit and after it, usually the same one.

    An edited description can move the skill towards another neighbour. The new one may lose its
    tasks to the edited skill, the former one shows whether the old confusion is gone.
    """
    covered = {name for name in old if scenarios_of(name)}
    found = [neighbour(library, skill, covered) for library in (old, new)]
    return sorted({name for name in found if name is not None})


def _outcomes(runs: list[list[RunRecord]]) -> list[list[int]]:
    return [[int(r.success) for r in scenario] for scenario in runs]


def _pvalue(old: list[list[RunRecord]], new: list[list[RunRecord]]) -> float:
    return permutation_pvalue(_outcomes(old), _outcomes(new))


def _right_choice(scenario: Scenario, run: RunRecord, library: set[str]) -> int:
    """The agent called the skill made for the scenario and no other skill of the library.

    Claude Code sometimes looks around and reads SKILL.md as a plain file. The task may still be
    solved, but the description did not do its job, so this does not count as a call.
    """
    return int(set(run.skills) & library == {scenario.skill})


def _compare(
    scenarios: list[Scenario],
    old: list[list[RunRecord]],
    new: list[list[RunRecord]],
    library: set[str],
) -> dict[str, Any]:
    rows, failures = [], []

    def choices(runs: list[list[RunRecord]]) -> list[list[int]]:
        pairs = zip(scenarios, runs, strict=True)
        return [[_right_choice(s, r, library) for r in group] for s, group in pairs]

    old_choice, new_choice = choices(old), choices(new)
    for scenario, o, n in zip(scenarios, old, new, strict=True):
        rows.append(
            {
                "scenario": scenario.id,
                "skill": scenario.skill,
                "old": [int(r.success) for r in o],
                "new": [int(r.success) for r in n],
            }
        )
        failures += [
            {
                "scenario": scenario.id,
                "cause": r.cause,
                "source": r.cause_source,
                "quote": r.quote,
                "message": r.message,
                "timed_out": r.timed_out,
                "needs_human": action(Cause(r.cause)) == "human",
            }
            for r in n
            if not r.success
        ]
    return {
        "scenarios": rows,
        "failures": failures,
        "old_rate": success_rate(_outcomes(old)),
        "new_rate": success_rate(_outcomes(new)),
        "skill_choice": {
            "old_rate": success_rate(old_choice),
            "new_rate": success_rate(new_choice),
            "p_value": permutation_pvalue(old_choice, new_choice),
        },
    }


def versions(library: Library, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Both libraries of a check. They are equal except for the edited skill."""
    skill = payload["skill"]
    return (
        with_skill(library, skill, payload["old"]),
        with_skill(library, skill, payload["new"]),
    )
