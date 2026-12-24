"""Command line of the testbed.

skills-testbed serve                         API and worker in one process
skills-testbed serve --workers 4             API only, several processes
skills-testbed worker                        worker only
skills-testbed check --skill NAME --old DIR --new DIR
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from skills_testbed.library import load_skill
from skills_testbed.settings import Settings

EXIT = {"passed": 0, "warning": 0, "blocked": 1, "error": 2}


def call(url: str, body: dict[str, Any] | None = None) -> str:
    """One request to the API. Connection errors are retried, the service may be starting."""
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("TESTBED_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    data = None if body is None else json.dumps(body).encode()
    for attempt in range(30):
        try:
            request = urllib.request.Request(url, data, headers)  # noqa: S310 (user gives the URL)
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                return str(response.read().decode())
        except urllib.error.HTTPError as e:
            sys.exit(f"{url} answered {e.code}, {e.read().decode()[:500]}")
        except (urllib.error.URLError, ConnectionError) as e:
            if attempt == 29:
                sys.exit(f"{url} does not answer, {e}")
            time.sleep(1)
    raise AssertionError("unreachable")


def check(args: argparse.Namespace) -> int:
    """Send two versions of a skill, wait for the answer, print the report."""
    body = {
        "skill": args.skill,
        "old": load_skill(args.old / args.skill),
        "new": load_skill(args.new / args.skill),
        "label": args.label,
    }
    created = json.loads(call(f"{args.url}/v1/checks", body))
    url = f"{args.url}/v1/checks/{created['id']}"
    print(f"check {created['id']}, {created['scenarios']} scenarios", file=sys.stderr)
    while (state := json.loads(call(url)))["status"] in ("queued", "running"):
        time.sleep(args.poll)
    print(call(f"{url}/report"))
    return EXIT[state["status"]]


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    embed = args.workers == 1 and not args.no_worker
    os.environ["TESTBED_EMBED"] = "1" if embed else ""
    uvicorn.run(
        "skills_testbed.cli:app_from_env",
        factory=True,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="warning",
        access_log=False,
    )
    return 0


def app_from_env() -> Any:
    from skills_testbed.api import create_app

    return create_app(embed_worker=bool(os.environ.get("TESTBED_EMBED")))


async def _work() -> None:
    await (await Settings.from_env().make_worker()).run()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="skills-testbed", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve", help="run the API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-worker", action="store_true", help="do not take checks from the queue")
    sub.add_parser("worker", help="take checks from the queue")
    p = sub.add_parser("check", help="check an edit through a running API")
    p.add_argument("--skill", required=True)
    p.add_argument("--old", type=Path, required=True, help="folder of skills before the edit")
    p.add_argument("--new", type=Path, required=True, help="folder of skills after the edit")
    p.add_argument("--label", default="")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--poll", type=float, default=2.0)
    args = parser.parse_args()
    if args.command == "serve":
        return serve(args)
    if args.command == "check":
        return check(args)
    try:
        asyncio.run(_work())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
