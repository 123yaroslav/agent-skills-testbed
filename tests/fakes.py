"""A scripted agent for the tests of the service."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from skills_testbed.checks import Checker, Classifier, Config
from skills_testbed.failure_cause import Cause, Verdict
from skills_testbed.library import Library, load_library
from skills_testbed.runner import AgentRun, RunRequest
from skills_testbed.store import Store

SKILLS = Path(__file__).parents[1] / "skills"
LIBRARY = load_library(SKILLS)
BROKEN = {"SKILL.md": LIBRARY["reconcile-exports"]["SKILL.md"] + "\nbroken\n"}

Script = Callable[[RunRequest, bool], AgentRun]  # (request, is the new version) -> run


def ok(request: RunRequest) -> AgentRun:
    return AgentRun(True, "ok", 10.0, cost_usd=0.01, skills=(request.scenario.skill,))


def fail(request: RunRequest, cause: Cause = Cause.SKILL_BUG) -> AgentRun:
    verdict = Verdict(cause, "script", "quote")
    skills = (request.scenario.skill,)
    return AgentRun(False, "bad", 10.0, cost_usd=0.01, skills=skills, verdict=verdict)


class ScriptedRunner:
    agent_version = "scripted"

    def __init__(self, script: Script) -> None:
        self.script = script
        self.calls: Counter[str] = Counter()
        self.running = 0
        self.max_running = 0

    async def run(self, request: RunRequest) -> AgentRun:
        new = "broken" in request.library["reconcile-exports"]["SKILL.md"]
        self.calls["new" if new else "old"] += 1
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        await asyncio.sleep(0)
        self.running -= 1
        return self.script(request, new)


def make_checker(
    folder: Path, script: Script, config: Config | None = None
) -> tuple[Checker, ScriptedRunner, Store]:
    store = Store(folder / "t.db")
    runner = ScriptedRunner(script)
    return Checker(store, runner, Classifier(store, None, "m"), config or Config()), runner, store


def submit(store: Store, label: str = "") -> str:
    old: Library = LIBRARY
    payload = {"skill": "reconcile-exports", "old": old["reconcile-exports"], "new": BROKEN}
    return store.submit("reconcile-exports", "old", "new", label, payload)[0]
