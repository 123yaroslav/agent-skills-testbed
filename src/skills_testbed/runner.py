"""Ways to get one agent run. Real Claude Code, a recorded run, or a simulated one."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import re
import shutil
import signal
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from skills_testbed import claude_log
from skills_testbed.failure_cause import Cause, FailedRun, Verdict
from skills_testbed.library import Library, install, library_hash
from skills_testbed.llm import clean_env
from skills_testbed.scenarios import Scenario
from skills_testbed.trajectory import skills_opened, tool_calls


@dataclass(frozen=True)
class RunRequest:
    scenario: Scenario
    library: Library
    model: str
    attempt: int = 0


@dataclass(frozen=True)
class AgentRun:
    """What one run gave. `verdict` is set when the cause is known without reading a log."""

    success: bool
    message: str
    seconds: float
    cost_usd: float = 0.0
    timed_out: bool = False
    skills: tuple[str, ...] = ()
    log: FailedRun | None = None
    verdict: Verdict | None = None


class Runner(Protocol):
    agent_version: str

    async def run(self, request: RunRequest) -> AgentRun: ...


TOOLS = "Bash,Read,Write,Edit,Glob,Grep,Skill"


def sandbox_settings() -> dict[str, Any]:
    """Commands of the agent write only to the workspace, have no network and no way out.

    The home folder is closed for reading, so the agent sees neither the keys of the user nor
    the repository with the reference answers.
    """
    home = str(Path.home())
    return {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"allowedDomains": []},
            "filesystem": {"denyRead": [home]},
        },
        "permissions": {"deny": ["WebFetch", "WebSearch", f"Read(/{home}/**)"]},
    }


class ClaudeRunner:
    """Headless Claude Code in a fresh folder with the scenario files and the skill library."""

    def __init__(self, agent_version: str, timeout: float = 600, max_usd: float = 0.5) -> None:
        self.agent_version = agent_version
        self.timeout = timeout
        self.max_usd = max_usd

    @classmethod
    async def create(cls, timeout: float = 600) -> ClaudeRunner:
        process = await asyncio.create_subprocess_exec(
            "claude", "--version", stdout=asyncio.subprocess.PIPE, env=clean_env()
        )
        out, _ = await process.communicate()
        found = re.match(rb"[\d.]+", out)
        if not found:
            raise RuntimeError("claude --version gave no version")
        return cls(f"claude-code {found.group().decode()}", timeout)

    def command(self, model: str) -> list[str]:
        command = ["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose"]
        command += ["--no-session-persistence", "--setting-sources", "project"]
        command += ["--strict-mcp-config", "--tools", TOOLS, "--allowedTools", TOOLS]
        command += ["--settings", json.dumps(sandbox_settings())]
        return [*command, "--max-budget-usd", str(self.max_usd)]

    async def run(self, request: RunRequest) -> AgentRun:
        scenario = request.scenario
        trial = f"{scenario.id}__{uuid.uuid4().hex[:8]}"
        root = Path(tempfile.mkdtemp(prefix="skill-run-")).resolve()
        workspace = root / trial
        try:
            workspace.mkdir()
            scenario.prepare(workspace)
            install(request.library, workspace / ".claude" / "skills")
            started = time.monotonic()
            stdout, timed_out = await self._execute(request.model, scenario.prompt, workspace)
            seconds = time.monotonic() - started
            outcome = scenario.check(workspace)
        finally:
            shutil.rmtree(root, ignore_errors=True)

        log = claude_log.parse(claude_log.redact(stdout).splitlines())
        opened = tuple(s for s in skills_opened(tool_calls(log.events)) if s in request.library)
        message = "the run hit the time limit" if timed_out else outcome.message
        success = outcome.success and log.finished and not log.provider_error
        result = {
            "rollout_name": trial,
            "rewards": {"reward": float(success)},
            "n_skill_invocations": len(opened),
            "partial_trajectory": not log.finished and not timed_out,
            "provider_error": log.provider_error,
        }
        skill_text = request.library.get(scenario.skill, {}).get("SKILL.md", "")
        return AgentRun(
            success=success,
            message=message,
            seconds=seconds,
            cost_usd=log.cost_usd,
            timed_out=timed_out,
            skills=opened,
            log=FailedRun(
                trial=trial,
                with_skills=bool(request.library),
                result=result,
                events=log.events,
                task=scenario.prompt,
                skill_text=skill_text,
                check_output=message,
            ),
        )

    async def _execute(self, model: str, prompt: str, workspace: Path) -> tuple[str, bool]:
        process = await asyncio.create_subprocess_exec(
            *self.command(model),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=workspace,
            env=clean_env(),
            start_new_session=True,  # own process group, so a timeout kills the tools too
        )
        assert process.stdin is not None  # noqa: S101 (opened as a pipe above)
        assert process.stdout is not None  # noqa: S101
        process.stdin.write(prompt.encode())
        process.stdin.close()
        chunks: list[bytes] = []

        async def read() -> None:
            assert process.stdout is not None  # noqa: S101
            while chunk := await process.stdout.read(65536):
                chunks.append(chunk)

        timed_out = False
        try:
            await asyncio.wait_for(read(), self.timeout)
        except TimeoutError:
            timed_out = True
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        return b"".join(chunks).decode("utf-8", "replace"), timed_out


class ReplayRunner:
    """Runs recorded earlier with real Claude Code. Free, needs no key, always the same."""

    def __init__(self, path: Path, time_scale: float = 0.0) -> None:
        self.time_scale = time_scale
        self._records: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        versions = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            versions.add(record["agent_version"])
            self._records[record["library"], record["digest"]].append(record)
        self.agent_version = f"replay of {', '.join(sorted(versions))}"

    async def run(self, request: RunRequest) -> AgentRun:
        key = (library_hash(request.library), request.scenario.digest())
        records = self._records.get(key, [])
        if request.attempt >= len(records):
            why = "no recorded run for this version, use TESTBED_RUNNER=claude"
            return AgentRun(
                success=False,
                message=why,
                seconds=0.0,
                verdict=Verdict(Cause.INFRASTRUCTURE, "not_recorded", why),
            )
        r = records[request.attempt]
        await asyncio.sleep(r["seconds"] * self.time_scale)
        verdict = Verdict(Cause(r["cause"]), r["cause_source"], r["quote"]) if r["cause"] else None
        return AgentRun(
            success=r["success"],
            message=r["message"],
            seconds=r["seconds"],
            cost_usd=r["cost_usd"],
            timed_out=r["timed_out"],
            skills=tuple(r["skills"]),
            verdict=verdict,
        )


class SimulatedRunner:
    """Random outcomes and measured durations, for load tests of the queue.

    A run takes as long as a real one, divided by `speed`. The API, the queue and the store
    work as usual, only the agent is replaced by a sleep.
    """

    agent_version = "simulated"

    def __init__(
        self, seconds: Sequence[float], success: float = 0.9, speed: float = 60, seed: int = 0
    ) -> None:
        if not seconds or speed <= 0:
            raise ValueError("need durations and a positive speed")
        self.seconds = seconds
        self.success = success
        self.speed = speed
        self._rng = random.Random(seed)  # noqa: S311 (load test, not cryptography)

    async def run(self, request: RunRequest) -> AgentRun:
        seconds = self._rng.choice(self.seconds)
        success = self._rng.random() < self.success
        await asyncio.sleep(seconds / self.speed)
        return AgentRun(
            success=success,
            message="simulated",
            seconds=seconds,
            skills=(request.scenario.skill,),
            verdict=None if success else Verdict(Cause.AGENT_ERROR, "simulated"),
        )
