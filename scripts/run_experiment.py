"""Run the testbed on real Claude Code and save what it did.

    uv run python scripts/run_experiment.py select    # is every scenario useful
    uv run skills-testbed serve                       # in another terminal
    uv run python scripts/run_experiment.py checks    # all versions from examples/ over HTTP
    uv run python scripts/run_experiment.py export    # tables and recorded runs

Needs TESTBED_RUNNER=claude and a login in Claude Code. With recorded runs the same checks go
without the agent, see the README. `export` writes to data/processed

    recorded_runs.jsonl   valid runs of all versions, the replay runner reads them
    stand_runs.csv        every run with its price, time and cause
    stand_checks.csv      one row per check
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from skills_testbed.checks import Budget
from skills_testbed.cli import call
from skills_testbed.library import load_library, load_skill
from skills_testbed.scenarios import SCENARIOS
from skills_testbed.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
EXAMPLES = ROOT / "examples"


def versions() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = json.loads((EXAMPLES / "versions.json").read_text("utf-8"))
    return rows


async def select() -> None:
    """Stage 1 of the design doc. A scenario stays if the skill helps it and it is solvable."""
    checker = (await Settings.from_env().make_worker()).checker
    library = load_library(ROOT / "skills")
    budget = Budget(5.0)
    jobs = [
        checker.collect(lib, scenario, 3, budget, purpose="selection")
        for lib in (library, {})
        for scenario in SCENARIOS.values()
    ]
    results = await asyncio.gather(*jobs)
    half = len(SCENARIOS)
    for i, scenario in enumerate(SCENARIOS):
        with_skill = sum(r.success for r in results[i])
        without = sum(r.success for r in results[half + i])
        verdict = "keep" if with_skill >= 2 and without < 3 else "DROP"
        print(f"{scenario:12} with skill {with_skill}/3, without {without}/3, {verdict}")
    print(f"{budget.runs} new runs, {budget.spent:.3f} USD")


def checks(url: str) -> None:
    pending = {}
    for v in versions():
        body = {
            "skill": v["skill"],
            "old": load_skill(ROOT / "skills" / v["skill"]),
            "new": load_skill(EXAMPLES / v["version"] / v["skill"]),
            "label": v["version"],
        }
        pending[json.loads(call(f"{url}/v1/checks", body))["id"]] = v["version"]
    while pending:
        for check_id in list(pending):
            state = json.loads(call(f"{url}/v1/checks/{check_id}"))
            if state["status"] in ("queued", "running"):
                continue
            r = state["result"]
            p = r["stages"][-1]["p_value"] if r.get("stages") else float("nan")
            print(
                f"{pending.pop(check_id):27} {state['status']:8} "
                f"old {r.get('old_rate', 0):.2f} new {r.get('new_rate', 0):.2f} p {p:.4f} "
                f"stages {len(r.get('stages', []))} runs {r['runs_made']} "
                f"{r['cost_usd']:.3f} USD {r['seconds']:.0f} s {r['notes']}",
                flush=True,
            )
        time.sleep(5)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows in {path.relative_to(ROOT)}")


def export() -> None:
    db = sqlite3.connect(Settings.from_env().db)
    db.row_factory = sqlite3.Row
    runs = [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY id")]
    names = {r["old_hash"]: "current" for r in db.execute("SELECT old_hash FROM checks")}
    names |= {
        r["new_hash"]: r["label"]
        for r in db.execute("SELECT new_hash, label FROM checks WHERE label != ''")
    }
    with (OUT / "recorded_runs.jsonl").open("w", encoding="utf-8") as f:
        kept = [r for r in runs if r["purpose"] == "check" and not r["infrastructure"]]
        for r in kept:
            record = {k: r[k] for k in r if k not in ("id", "purpose", "infrastructure", "model")}
            record |= {
                "version": names.get(r["library"], ""),
                "success": bool(r["success"]),
                "timed_out": bool(r["timed_out"]),
                "skills": json.loads(r["skills"]),
                "seconds": round(r["seconds"], 2),
                "created_at": round(r["created_at"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(kept)} runs in data/processed/recorded_runs.jsonl")
    write_csv(
        OUT / "stand_runs.csv",
        [
            {
                "version": names.get(r["library"], "no skills"),
                **{k: r[k] for k in ("purpose", "scenario", "success", "infrastructure")},
                "timed_out": r["timed_out"],
                "skills": " ".join(json.loads(r["skills"])),
                "cause": r["cause"],
                "cause_source": r["cause_source"],
                "cost_usd": f"{r['cost_usd']:.6f}",
                "seconds": f"{r['seconds']:.2f}",
                "agent_version": r["agent_version"],
                "model": r["model"],
            }
            for r in runs
        ],
    )
    known = {v["version"]: v for v in versions()}
    rows = []
    for c in db.execute("SELECT * FROM checks ORDER BY created_at"):
        if c["label"] not in known or not c["result"]:
            continue
        r = json.loads(c["result"])
        rows.append(
            {
                "version": c["label"],
                "skill": c["skill"],
                "broken": int(known[c["label"]]["broken"]),
                "what": known[c["label"]]["what"],
                "status": c["status"],
                "stages": len(r["stages"]),
                "p_first": f"{r['stages'][0]['p_value']:.6f}" if r["stages"] else "",
                "p_last": f"{r['stages'][-1]['p_value']:.6f}" if r["stages"] else "",
                "old_rate": f"{r.get('old_rate', float('nan')):.4f}",
                "new_rate": f"{r.get('new_rate', float('nan')):.4f}",
                "right_skill_new": f"{r['skill_choice']['new_rate']:.4f}"
                if "skill_choice" in r
                else "",
                "runs_made": r["runs_made"],
                "cost_usd": f"{r['cost_usd']:.4f}",
                "seconds": f"{r['seconds']:.0f}",
            }
        )
    write_csv(OUT / "stand_checks.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["select", "checks", "export"])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.step == "select":
        asyncio.run(select())
    elif args.step == "checks":
        checks(args.url)
    else:
        export()


if __name__ == "__main__":
    main()
