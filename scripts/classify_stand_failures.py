"""Classify failed runs of broken skills again, with and without the edit from the PR.

In broken-* versions the true cause is known, the skill is wrong. Logs are saved next to the
database of the testbed, so this costs only LLM calls, about 0.1 cent each.

    TESTBED_DB=runs/real.db uv run python scripts/classify_stand_failures.py --save

Writes data/processed/stand_causes.csv. With --save the answers that saw the edit also replace the
causes in the database, the way the service works now.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from skills_testbed.checks import Classifier
from skills_testbed.failure_cause import FailedRun, Verdict, action
from skills_testbed.library import edit, load_library, load_skill, with_skill
from skills_testbed.llm import ask_claude
from skills_testbed.settings import Settings
from skills_testbed.store import Store

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "stand_causes.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    path = Settings.from_env().db
    logs = path.parent / f"{path.stem}-logs"
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    failed = db.execute(
        "SELECT r.id, r.scenario, r.message, c.label, c.skill FROM runs r"
        " JOIN checks c ON c.new_hash = r.library"
        " WHERE r.purpose = 'check' AND r.success = 0 ORDER BY r.id"
    ).fetchall()
    library = load_library(ROOT / "skills")
    classifier = Classifier(Store(path), partial(ask_claude, "haiku"), "haiku")

    def classify(row: sqlite3.Row) -> tuple[Verdict, Verdict]:
        log = FailedRun(**json.loads((logs / f"{row['id']}.json").read_text(encoding="utf-8")))
        files = load_skill(ROOT / "examples" / row["label"] / row["skill"])
        diff = edit(library, with_skill(library, row["skill"], files))
        blind, _ = classifier.classify(replace(log, skill_edit=""))
        seeing, _ = classifier.classify(replace(log, skill_edit=diff))
        return blind, seeing

    with ThreadPoolExecutor(max_workers=4) as pool:
        verdicts = list(pool.map(classify, failed))
    rows: list[dict[str, Any]] = []
    for row, (blind, seeing) in zip(failed, verdicts, strict=True):
        rows.append(
            {
                "version": row["label"],
                "scenario": row["scenario"],
                "broken": int(row["label"].startswith("broken")),
                "check_output": row["message"],
                "cause_without_edit": blind.cause.value,
                "cause_with_edit": seeing.cause.value,
                "quote": seeing.quote[:200],
            }
        )
        if args.save:
            db.execute(
                "UPDATE runs SET cause = ?, cause_source = ?, quote = ?, infrastructure = ?"
                " WHERE id = ?",
                (
                    seeing.cause.value,
                    seeing.source,
                    seeing.quote[:300],
                    int(action(seeing.cause) == "rerun"),
                    row["id"],
                ),
            )
    db.commit()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} failures in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
