"""Turn the stream-json output of headless Claude Code into the events of `trajectory`.

The classifier and the skill detector were written for ACP logs of SkillsBench. This adapter
lets them read the logs of the testbed itself.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

SECRETS = re.compile(r"sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}")


@dataclass(frozen=True)
class ClaudeLog:
    events: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False  # the final "result" event is there, so the log is complete
    provider_error: str = ""  # the run ended because of the API, not because of the agent
    cost_usd: float = 0.0
    final_text: str = ""


def redact(text: str) -> str:
    """An agent can print its own environment, so keys are cut before anything is saved."""
    return SECRETS.sub("[secret]", text)


def _flat(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_flat(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return ""


def _title(name: str, arguments: dict[str, Any]) -> str:
    if name == "Skill":
        return "Skill"
    for key in ("command", "file_path", "pattern"):
        if arguments.get(key):
            return str(arguments[key]) if key == "command" else f"{name} {arguments[key]}"
    return name


def parse(lines: Iterable[str]) -> ClaudeLog:
    events: list[dict[str, Any]] = []
    calls: dict[str, dict[str, Any]] = {}
    result: dict[str, Any] | None = None
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # a warning printed between events, or a line cut by a kill
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            result = event
            continue
        message = event.get("message")
        blocks = message.get("content") if isinstance(message, dict) else None
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            kind = block.get("type")
            if kind == "text" and event["type"] == "assistant":
                events.append({"type": "agent_message", "text": block.get("text", "")})
            elif kind == "tool_use":
                call = {
                    "type": "tool_call",
                    "title": _title(str(block.get("name")), block.get("input") or {}),
                    "kind": str(block.get("name", "")).lower(),
                    "status": "pending",  # stays so if the log ends before the answer
                    "content": "",
                }
                calls[str(block.get("id"))] = call
                events.append(call)
            elif kind == "tool_result" and str(block.get("tool_use_id")) in calls:
                call = calls[str(block["tool_use_id"])]
                call["status"] = "failed" if block.get("is_error") else "completed"
                call["content"] = _flat(block.get("content"))
    if result is None:
        return ClaudeLog(events)
    error = ""
    if result.get("is_error"):
        # A run stopped by its own limits has a subtype like error_max_budget_usd and is a
        # failure of the agent. Subtype "success" with is_error is an answer from the API.
        status = result.get("api_error_status")
        if status or result.get("subtype") in ("success", "error_during_execution"):
            error = f"{status or 'api error'} {str(result.get('result', ''))[:200]}".strip()
    return ClaudeLog(
        events=events,
        finished=True,
        provider_error=error,
        cost_usd=float(result.get("total_cost_usd") or 0.0),
        final_text=str(result.get("result") or ""),
    )
