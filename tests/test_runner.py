"""The runner against a fake `claude` program, so CI needs neither a key nor the agent."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from fakes import LIBRARY
from skills_testbed.failure_cause import sure_rules
from skills_testbed.library import library_hash
from skills_testbed.llm import LLMError, ask_claude, clean_env
from skills_testbed.runner import (
    AgentRun,
    ClaudeRunner,
    ReplayRunner,
    RunRequest,
    SimulatedRunner,
)
from skills_testbed.scenarios import SCENARIOS

SCENARIO = SCENARIOS["quality-1"]
REQUEST = RunRequest(SCENARIO, LIBRARY, "haiku")

SKILL_CALL = {"type": "tool_use", "id": "1", "name": "Skill", "input": {"skill": "data-quality"}}
LAUNCHED = {"type": "tool_result", "tool_use_id": "1", "content": "Launching skill: data-quality"}
LOG = [
    {"type": "assistant", "message": {"content": [SKILL_CALL]}},
    {"type": "user", "message": {"content": [LAUNCHED]}},
]
RESULT = {"type": "result", "subtype": "success", "result": "Done", "total_cost_usd": 0.01}


def fake_claude(folder: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    program = folder / "claude"
    version = 'if [ "$1" = "--version" ]; then echo "9.9.9 (Claude Code)"; exit; fi'
    program.write_text(f"#!/bin/bash\n{version}\ncat > /dev/null\n{script}\n", encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")


def run(timeout: float = 20) -> AgentRun:
    async def work() -> AgentRun:
        runner = await ClaudeRunner.create(timeout)
        assert runner.agent_version == "claude-code 9.9.9"
        return await runner.run(REQUEST)

    return asyncio.run(work())


def answer(folder: Path) -> Path:
    path = folder / "answer.csv"
    rows = [",".join(r.values()) for r in SCENARIO.case().expected]
    path.write_text("\n".join(["row,column,code", *rows]) + "\n", encoding="utf-8")
    return path


def log(folder: Path, *events: object) -> Path:
    path = folder / "log.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


def test_successful_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = log(tmp_path, *LOG, RESULT)
    skill = ".claude/skills/data-quality/SKILL.md"
    script = f"test -f {skill} && cp '{answer(tmp_path)}' issues.csv; cat '{lines}'"
    fake_claude(tmp_path, monkeypatch, script)
    result = run()
    assert result.success, result.message
    assert result.skills == ("data-quality",)
    assert result.cost_usd == 0.01


def test_cut_log_is_infrastructure_even_with_a_right_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = f"cp '{answer(tmp_path)}' issues.csv; cat '{log(tmp_path, *LOG)}'"
    fake_claude(tmp_path, monkeypatch, script)
    result = run()
    assert not result.success
    assert result.log is not None
    verdict = sure_rules(result.log)
    assert verdict is not None
    assert verdict.source == "partial_log"


def test_timeout_kills_the_agent_and_its_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "alive"
    fake_claude(tmp_path, monkeypatch, f"(sleep 2; touch '{marker}') & sleep 30")
    started = time.monotonic()
    result = run(timeout=0.5)
    assert time.monotonic() - started < 5
    assert result.timed_out
    assert result.log is not None
    assert sure_rules(result.log) is None  # a timeout is a failure of the run, not of the stand
    time.sleep(2)
    assert not marker.exists()


def test_agent_gets_a_clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("CLAUDECODE", "1")
    assert not {"AWS_SECRET_ACCESS_KEY", "CLAUDECODE"} & set(clean_env())


def test_llm_errors_have_one_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_claude(tmp_path, monkeypatch, "exit 1")
    with pytest.raises(LLMError):
        ask_claude("haiku", "system", "prompt")


def test_replay_gives_recorded_runs_in_order(tmp_path: Path) -> None:
    record = {
        "library": library_hash(LIBRARY),
        "digest": SCENARIO.digest(),
        "agent_version": "claude-code 9.9.9",
        "success": False,
        "timed_out": False,
        "skills": ["data-quality"],
        "message": "missing row",
        "cause": "skill_bug",
        "cause_source": "llm",
        "quote": "q",
        "cost_usd": 0.01,
        "seconds": 20.0,
    }
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    runner = ReplayRunner(path)
    first = asyncio.run(runner.run(REQUEST))
    assert first.verdict is not None
    assert first.verdict.cause == "skill_bug"
    missing = asyncio.run(runner.run(RunRequest(SCENARIO, LIBRARY, "haiku", attempt=1)))
    assert missing.verdict is not None
    assert missing.verdict.source == "not_recorded"


def test_simulated_runner_scales_time() -> None:
    started = time.monotonic()
    result = asyncio.run(SimulatedRunner([60.0], speed=6000).run(REQUEST))
    assert result.seconds == 60.0
    assert time.monotonic() - started < 1
