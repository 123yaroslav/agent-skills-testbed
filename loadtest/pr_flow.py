"""How long authors wait for a status when several PRs arrive. The real service, fake agent.

    uv run python loadtest/pr_flow.py

The API, the queue, the worker and the store are the usual ones. Only the agent is replaced by a
sleep, its length is drawn from measured runs and time goes SPEED times faster. Two sources of
durations

    stand        runs of this testbed, short CSV scenarios, median about 20 seconds
    skillsbench  Claude Code on document tasks of SkillsBench, median about 5 minutes

Saves data/processed/load_pr_flow.csv, one row per PR.
"""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

from skills_testbed.cli import call
from skills_testbed.library import load_skill

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SPEED = {"stand": 20.0, "skillsbench": 240.0}
REPEATS = 3  # random days per point


def read(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def durations(source: str, path: Path) -> None:
    if source == "stand":
        seconds = [r["seconds"] for r in read("stand_runs.csv") if r["purpose"] == "check"]
    else:
        documents = {t["task"] for t in read("tasks.csv") if t["doc_data"] == "True"}
        runs = read("claude_code_runs.csv")
        seconds = [r["total_s"] for r in runs if r["task"] in documents and r["total_s"]]
    path.write_text("seconds\n" + "\n".join(seconds) + "\n", encoding="utf-8")


def wait(url: str, ids: list[str]) -> list[dict[str, Any]]:
    states = []
    for check_id in ids:
        while (s := json.loads(call(f"{url}/v1/checks/{check_id}")))["status"] in (
            "queued",
            "running",
        ):
            time.sleep(0.2)
        states.append(s)
    return states


def experiment(
    number: int, source: str, slots: int, kind: str, load: float, repeat: int
) -> list[dict[str, Any]]:
    """Start a service of its own, warm the cache of the old version, send PRs, read times."""
    port = str(8100 + number)
    speed, url = SPEED[source], f"http://127.0.0.1:{port}"
    old = load_skill(ROOT / "skills/reconcile-exports")
    with tempfile.TemporaryDirectory() as folder:
        durations(source, Path(folder) / "seconds.csv")
        env = os.environ | {
            "TESTBED_DB": f"{folder}/t.db",
            "TESTBED_RUNNER": "simulated",
            "TESTBED_DURATIONS": f"{folder}/seconds.csv",
            "TESTBED_SPEED": str(speed),
            "TESTBED_SLOTS": str(slots),
            "TESTBED_POLL": "0.02",
            "TESTBED_SEED": str(number),
        }
        command = [
            sys.executable,
            "-m",
            "skills_testbed.cli",
            "serve",
            "--port",
            str(8100 + number),
        ]
        server = subprocess.Popen(command, env=env, cwd=ROOT)  # noqa: S603
        try:

            def send(label: str) -> str:
                new = {"SKILL.md": old["SKILL.md"] + f"\n{label}\n"} if label else old
                body = {"skill": "reconcile-exports", "old": old, "new": new, "label": label}
                return str(json.loads(call(f"{url}/v1/checks", body))["id"])

            wait(url, [send("")])  # the weekly run has already filled the cache
            ids = []
            if kind == "burst":
                ids = [send(f"pr {i}") for i in range(int(load))]
            else:  # a working day of 8 hours, `load` PRs per hour at random moments
                # The same day for every number of agents, a busier day only adds PRs to it.
                rng = random.Random(repeat)  # noqa: S311
                moments = sorted(rng.uniform(0, 8 * 3600) for _ in range(round(load * 8)))
                start = time.monotonic()
                for i, moment in enumerate(moments):
                    time.sleep(max(0.0, start + moment / speed - time.monotonic()))
                    ids.append(send(f"pr {i}"))
            states = wait(url, ids)
        finally:
            server.terminate()
            server.wait()
    return [
        {
            "durations": source,
            "slots": slots,
            "kind": kind,
            "load": load,
            "repeat": repeat,
            "pr": i,
            "first_status_min": round(s["first_status_seconds"] * speed / 60, 2),
            "final_status_min": round(s["total_seconds"] * speed / 60, 2),
            "stages": len(s["result"]["stages"]),
            "runs": s["result"]["runs_made"],
            "status": s["status"],
        }
        for i, s in enumerate(states)
    ]


def main() -> None:
    plan = list(product(["stand", "skillsbench"], [8], ["burst"], [1, 2, 4, 8, 16]))
    plan += list(product(["skillsbench"], [8, 16, 32], ["day"], [1, 2, 3, 4]))
    with ThreadPoolExecutor(max_workers=14) as pool:
        jobs = [
            pool.submit(experiment, i, *point, repeat)
            for i, (point, repeat) in enumerate(product(plan, range(REPEATS)))
        ]
        rows = [row for job in jobs for row in job.result()]
    path = DATA / "load_pr_flow.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for point in plan:
        mine = [r for r in rows if (r["durations"], r["slots"], r["kind"], r["load"]) == point]
        first = sorted(r["first_status_min"] for r in mine)
        final = sorted(r["final_status_min"] for r in mine)
        k = round(0.9 * (len(mine) - 1))
        print(point, len(mine), "PR, p90 first", first[k], "min, p90 final", final[k], "min")


if __name__ == "__main__":
    main()
