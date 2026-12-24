"""One question to an LLM through the Claude Code CLI, without tools, settings or MCP servers."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping

# Nothing else from the environment reaches the CLI. A nested session would otherwise pick up
# variables of the outer Claude Code, and a container could leak unrelated secrets.
PASS_THROUGH = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TMPDIR",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
)


class LLMError(RuntimeError):
    pass


def clean_env(source: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ if source is None else source
    return {name: env[name] for name in PASS_THROUGH if name in env}


def ask_claude(
    model: str, system: str, prompt: str, seconds: float = 300, cwd: str | None = None
) -> tuple[str, float]:
    """The answer and its price in USD."""
    command = ["claude", "-p", "--model", model, "--output-format", "json"]
    command += ["--no-session-persistence", "--setting-sources", "", "--strict-mcp-config"]
    command += ["--tools", "", "--system-prompt", system]
    try:
        done = subprocess.run(  # noqa: S603 (fixed arguments, prompt goes to stdin)
            command,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=seconds,
            check=True,
            env=clean_env(),
            cwd=cwd,
        )
        data = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as e:
        raise LLMError(f"{type(e).__name__} from the model call") from e
    if data.get("is_error"):
        raise LLMError(str(data.get("result", ""))[:200])
    return str(data.get("result", "")), float(data.get("total_cost_usd") or 0.0)
