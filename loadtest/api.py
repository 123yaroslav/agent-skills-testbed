"""Load test of the HTTP API in Docker. Needs Docker Compose and k6.

    uv run python loadtest/api.py

Starts the service from compose.yaml with 1, 2 and 4 processes on as many CPUs, raises the rate
of requests step by step and saves what k6 measured to data/processed/load_api.csv.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from skills_testbed.cli import call
from skills_testbed.library import load_skill

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "load_api.csv"
URL = "http://127.0.0.1:8000"
RATES = [50, 100, 200, 400, 800, 1200, 1600, 2400, 3600, 5000]
SECONDS = 20


def compose(*args: str, **env: str) -> None:
    command = ["docker", "compose", *args]
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, **env})  # noqa: S603


def finished_check() -> str:
    """One real check, so that the status and the report have a body of the usual size."""
    body = {
        "skill": "reconcile-exports",
        "old": load_skill(ROOT / "skills/reconcile-exports"),
        "new": load_skill(ROOT / "examples/broken-units/reconcile-exports"),
        "label": "warm-up",
    }
    check_id = str(json.loads(call(f"{URL}/v1/checks", body))["id"])
    while json.loads(call(f"{URL}/v1/checks/{check_id}"))["status"] in ("queued", "running"):
        time.sleep(0.5)
    return check_id


def k6(rate: int, check_id: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        summary = Path(folder) / "summary.json"
        settings = [f"RATE={rate}", f"DURATION={SECONDS}s", f"CHECK_ID={check_id}", f"URL={URL}"]
        command = ["k6", "run", "--quiet", "--no-usage-report", "--summary-export", str(summary)]
        for s in settings:
            command += ["-e", s]
        subprocess.run(  # noqa: S603
            [*command, str(ROOT / "loadtest/api.js")], check=True, stdout=subprocess.DEVNULL
        )
        metrics: dict[str, Any] = json.loads(summary.read_text(encoding="utf-8"))["metrics"]
    return metrics


def main() -> None:
    rows = []
    for processes in (1, 2, 4):
        compose("down", "--volumes")
        env = {"API_WORKERS": str(processes), "API_CPUS": str(processes)}
        compose("up", "--detach", "--wait", **env, TESTBED_MAX_QUEUE="1000000")
        check_id = finished_check()
        compose("stop", "worker", **env)  # only the API is measured here
        for rate in RATES:
            m = k6(rate, check_id)
            t = m["http_req_duration"]
            row = {
                "processes": processes,
                "target_rps": rate,
                "done_rps": round(m["http_reqs"]["rate"], 1),
                "p50_ms": round(t["med"], 2),
                "p95_ms": round(t["p(95)"], 2),
                "p99_ms": round(t["p(99)"], 2),
                "max_ms": round(t["max"], 1),
                "failed_share": round(m["http_req_failed"]["value"], 5),
                "dropped": m.get("dropped_iterations", {}).get("count", 0),
            }
            rows.append(row)
            print(row, flush=True)
            if row["done_rps"] < 0.9 * rate:
                break  # over the limit, higher rates say nothing new
    compose("down", "--volumes")
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
