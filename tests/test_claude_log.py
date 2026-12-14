from __future__ import annotations

import json
from typing import Any

from skills_testbed.claude_log import parse, redact
from skills_testbed.failure_cause import Cause, FailedRun, sure_rules
from skills_testbed.trajectory import summarize


def message(role: str, *blocks: dict[str, Any]) -> str:
    return json.dumps({"type": role, "message": {"content": list(blocks)}})


def use(call_id: str, name: str, **arguments: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def answer(call_id: str, text: str, error: bool = False) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": error}


def result(**fields: Any) -> str:
    return json.dumps({"type": "result", "subtype": "success", "total_cost_usd": 0.01, **fields})


LOG = [
    "a warning that is not json",
    json.dumps({"type": "system", "subtype": "init"}),
    message("assistant", use("1", "Skill", skill="data-quality")),
    message("user", answer("1", "Launching skill: data-quality")),
    message("assistant", use("2", "Bash", command="cat x")),
    message("user", answer("2", "cat: permission denied", error=True)),
    message("assistant", {"type": "text", "text": "Done"}),
]


def test_stream_json_becomes_trajectory_events() -> None:
    log = parse([*LOG, result(result="Done")])
    summary = summarize(log.events)
    assert log.finished
    assert log.cost_usd == 0.01
    assert summary.skills == ("data-quality",)
    assert (summary.n_tool_calls, summary.n_failed, summary.n_environment_errors) == (2, 1, 1)
    assert log.events[-1] == {"type": "agent_message", "text": "Done"}


def test_log_without_result_is_cut() -> None:
    log = parse(LOG)
    assert not log.finished
    assert log.cost_usd == 0.0


def test_api_error_is_infrastructure_but_own_limit_is_not() -> None:
    down = parse([result(is_error=True, api_error_status=529, result="Overloaded")])
    assert down.provider_error.startswith("529")
    verdict = sure_rules(FailedRun("t", True, {"provider_error": down.provider_error}, []))
    assert verdict is not None
    assert verdict.cause is Cause.INFRASTRUCTURE
    assert parse([result(is_error=True, subtype="error_max_budget_usd")]).provider_error == ""


def test_keys_are_cut_from_logs() -> None:
    fake = "sk-ant-" + "a1" * 12
    assert redact(f"KEY={fake} ok") == "KEY=[secret] ok"
