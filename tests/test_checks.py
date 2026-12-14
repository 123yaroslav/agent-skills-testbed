from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from fakes import BROKEN, LIBRARY, Script, fail, make_checker, ok, submit
from skills_testbed import checks
from skills_testbed.checks import Classifier, Config
from skills_testbed.failure_cause import Cause, FailedRun
from skills_testbed.library import with_skill
from skills_testbed.llm import LLMError
from skills_testbed.runner import AgentRun, RunRequest
from skills_testbed.store import Store
from skills_testbed.worker import Worker

NEW = with_skill(LIBRARY, "reconcile-exports", BROKEN)


def run(tmp_path: Path, script: Script, config: Config | None = None) -> tuple[Any, Any, Store]:
    checker, runner, store = make_checker(tmp_path, script, config)
    check_id = submit(store)
    asyncio.run(checker.run(check_id, "reconcile-exports", LIBRARY, NEW))
    check = store.check(check_id)
    assert check is not None
    return {**check, "result": json.loads(check["result"])}, runner, store


def test_same_quality_passes_after_three_runs(tmp_path: Path) -> None:
    check, runner, _ = run(tmp_path, lambda r, _: ok(r))
    assert check["status"] == "passed"
    assert runner.calls == {"old": 36, "new": 36}
    assert check["result"]["neighbours"] == ["data-quality"]
    assert check["first_status_at"] <= check["finished_at"]


def test_broken_version_is_blocked_with_causes(tmp_path: Path) -> None:
    def script(r: RunRequest, new: bool) -> AgentRun:
        return fail(r) if new and r.scenario.skill == "reconcile-exports" else ok(r)

    check, _, _ = run(tmp_path, script)
    assert check["status"] == "blocked"
    assert len(check["result"]["failures"]) == 18
    assert {f["cause"] for f in check["result"]["failures"]} == {"skill_bug"}


def test_borderline_result_adds_two_runs_of_both_versions(tmp_path: Path) -> None:
    def script(r: RunRequest, new: bool) -> AgentRun:
        return fail(r) if new and r.scenario.id in ("quality-1",) and r.attempt < 3 else ok(r)

    check, runner, _ = run(tmp_path, script)
    assert [s["decision"] for s in check["result"]["stages"]] == ["more", "pass"]
    assert runner.calls == {"old": 60, "new": 60}


def test_old_version_comes_from_cache(tmp_path: Path) -> None:
    checker, runner, store = make_checker(tmp_path, lambda r, _: ok(r))
    for label in ("a", "b"):
        asyncio.run(
            checker.run(submit(store, label), "reconcile-exports", LIBRARY, LIBRARY),
        )
    assert runner.calls == {"old": 36}


def test_infrastructure_failures_are_rerun_and_not_counted(tmp_path: Path) -> None:
    seen: set[tuple[str, int, bool]] = set()

    def script(r: RunRequest, new: bool) -> AgentRun:
        key = (r.scenario.id, r.attempt, new)
        if r.attempt == 0 and key not in seen:
            seen.add(key)
            return fail(r, Cause.INFRASTRUCTURE)
        return ok(r)

    check, runner, _ = run(tmp_path, script)
    assert check["status"] == "passed"
    assert check["result"]["new_rate"] == 1.0
    assert runner.calls == {"old": 48, "new": 48}


def test_dead_infrastructure_gives_a_warning_not_a_block(tmp_path: Path) -> None:
    check, _, _ = run(tmp_path, lambda r, new: fail(r, Cause.INFRASTRUCTURE) if new else ok(r))
    assert check["status"] == "warning"
    assert check["result"]["notes"][0]["kind"] == "infrastructure"


def test_budget_stops_the_check(tmp_path: Path) -> None:
    config = Config(check_budget_usd=0.2, slots=2)
    check, runner, _ = run(tmp_path, lambda r, _: ok(r), config)
    assert check["status"] == "warning"
    assert check["result"]["notes"][0]["kind"] == "budget"
    assert sum(runner.calls.values()) <= 22
    assert runner.max_running <= 2


def test_wrong_skill_choice_is_a_warning(tmp_path: Path) -> None:
    def script(r: RunRequest, new: bool) -> AgentRun:
        return AgentRun(True, "ok", 1.0, skills=("reconcile-exports",)) if new else ok(r)

    check, _, _ = run(tmp_path, script)
    assert check["status"] == "warning"
    assert check["result"]["skill_choice"]["new_rate"] == 0.5


def test_neighbours_before_and_after_the_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checks, "scenarios_of", lambda skill: [skill])

    def library(description: str) -> dict[str, dict[str, str]]:
        texts = {
            "edited": description,
            "quality": "проверка таблицы на ошибки",
            "slides": "презентация для директора",
        }
        return {
            name: {"SKILL.md": f"---\nname: {name}\ndescription: {text}\n---\n"}
            for name, text in texts.items()
        }

    old, new = library("проверка двух таблиц"), library("презентация для отдела")
    assert checks.neighbours(old, old, "edited") == ["quality"]
    assert checks.neighbours(old, new, "edited") == ["quality", "slides"]


def test_classifier_survives_a_dead_llm(tmp_path: Path) -> None:
    def down(*_: str) -> tuple[str, float]:
        raise LLMError("timeout")

    classifier = Classifier(Store(tmp_path / "t.db"), down, "m")
    verdict, cost = classifier.classify(FailedRun("t", True, {}, []))
    assert (verdict.cause, verdict.source, cost) == (Cause.UNSURE, "llm_unavailable", 0.0)


def test_classifier_asks_once_for_the_same_log(tmp_path: Path) -> None:
    asked = []

    def ask(*prompts: str) -> tuple[str, float]:
        asked.append(prompts)
        return '{"cause": "skill_bug", "quote": "wrong units here"}', 0.001

    classifier = Classifier(Store(tmp_path / "t.db"), ask, "m")
    log = FailedRun("t", True, {}, [], check_output="wrong units here")
    assert classifier.classify(log)[0].cause is Cause.SKILL_BUG
    assert classifier.classify(log)[1] == 0.0
    assert len(asked) == 1


def test_worker_resumes_a_check_of_a_dead_worker(tmp_path: Path) -> None:
    """The first worker dies in the middle, the second finishes and reuses saved runs."""
    checker, runner, store = make_checker(tmp_path, lambda r, _: ok(r), Config(slots=1))
    check_id = submit(store)

    async def work(enough: int | None) -> None:
        worker = Worker(store, checker, LIBRARY, poll=0.01, beat=0.01, stale_after=0.05)
        task = asyncio.create_task(worker.run())
        async with asyncio.timeout(20):
            while True:
                check = store.check(check_id)
                assert check is not None
                made = sum(runner.calls.values())
                if check["finished_at"] or (enough is not None and made >= enough):
                    break
                await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(work(enough=20))
    interrupted = store.check(check_id)
    assert interrupted is not None
    assert interrupted["status"] == "running"
    checker._locks.clear()
    checker._slots = asyncio.Semaphore(1)
    asyncio.run(work(enough=None))
    done = store.check(check_id)
    assert done is not None
    assert (done["status"], done["attempts"]) == ("passed", 2)
    assert 72 <= sum(runner.calls.values()) <= 74
