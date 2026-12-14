"""Settings of the service, read from environment variables with the prefix TESTBED_."""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from skills_testbed.checks import Ask, Checker, Classifier, Config
from skills_testbed.library import load_library
from skills_testbed.llm import ask_claude
from skills_testbed.runner import ClaudeRunner, ReplayRunner, Runner, SimulatedRunner
from skills_testbed.store import Store
from skills_testbed.worker import Worker

RUNNERS = ("replay", "claude", "simulated")


@dataclass(frozen=True)
class Settings:
    db: Path = Path("runs/testbed.db")
    skills: Path = Path("skills")
    recorded: Path = Path("data/processed/recorded_runs.jsonl")
    runner: str = "replay"
    model: str = "claude-haiku-5-5"  # a full name, an alias may silently change
    slots: int = 8
    parallel_checks: int = 4
    run_timeout: float = 600.0
    check_budget_usd: float = 5.0
    week_budget_usd: float = 45.0
    max_queue: int = 100
    token: str = ""  # empty means no login, fine for a service on localhost
    speed: float = 60.0  # how many times faster simulated runs go
    durations: str = ""  # CSV with a column seconds for simulated runs
    seed: int = 0  # for simulated runs
    poll: float = 0.5

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        values: dict[str, object] = {}
        for name, default in vars(cls()).items():
            raw = env.get(f"TESTBED_{name.upper()}")
            if raw is not None:
                values[name] = type(default)(raw) if not isinstance(default, Path) else Path(raw)
        settings = cls(**values)  # type: ignore[arg-type]
        if settings.runner not in RUNNERS:
            raise ValueError(f"TESTBED_RUNNER must be one of {', '.join(RUNNERS)}")
        return settings

    def ask(self) -> Ask | None:
        """The LLM is asked only next to the real agent, other runners have no key."""
        return partial(ask_claude, self.model) if self.runner == "claude" else None

    async def make_runner(self) -> Runner:
        if self.runner == "claude":
            return await ClaudeRunner.create(self.run_timeout)
        if self.runner == "replay":
            return ReplayRunner(self.recorded)
        with Path(self.durations).open(encoding="utf-8", newline="") as f:
            seconds = [min(float(r["seconds"]), self.run_timeout) for r in csv.DictReader(f)]
        return SimulatedRunner(seconds, speed=self.speed, seed=self.seed)

    async def make_worker(self) -> Worker:
        store = Store(self.db)
        config = Config(
            model=self.model,
            slots=self.slots,
            check_budget_usd=self.check_budget_usd,
            week_budget_usd=self.week_budget_usd,
        )
        classifier = Classifier(store, self.ask(), self.model)
        checker = Checker(store, await self.make_runner(), classifier, config)
        return Worker(
            store, checker, load_library(self.skills), self.parallel_checks, poll=self.poll
        )
