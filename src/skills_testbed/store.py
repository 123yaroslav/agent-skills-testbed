"""SQLite storage shared by the API and the worker. A queue of checks and a cache of runs.

The file is the only state of the service. The API adds checks, the worker claims them, every
finished run is saved at once, so a worker that died in the middle of a check loses only the
runs that were in flight.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id TEXT PRIMARY KEY,
    skill TEXT NOT NULL,
    old_hash TEXT NOT NULL,
    new_hash TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    started_at REAL,
    first_status_at REAL,
    finished_at REAL,
    heartbeat REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    result TEXT
);
CREATE INDEX IF NOT EXISTS checks_status ON checks (status, created_at);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    library TEXT NOT NULL,
    scenario TEXT NOT NULL,
    digest TEXT NOT NULL,
    model TEXT NOT NULL,
    agent_version TEXT NOT NULL,
    purpose TEXT NOT NULL,
    success INTEGER NOT NULL,
    infrastructure INTEGER NOT NULL,
    timed_out INTEGER NOT NULL,
    skills TEXT NOT NULL,
    message TEXT NOT NULL,
    cause TEXT NOT NULL,
    cause_source TEXT NOT NULL,
    quote TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    seconds REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_key ON runs (library, digest, model, agent_version, purpose);
CREATE INDEX IF NOT EXISTS runs_created ON runs (created_at);
CREATE TABLE IF NOT EXISTS llm_cache (
    prompt_hash TEXT PRIMARY KEY, answer TEXT NOT NULL, cost_usd REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS workers (name TEXT PRIMARY KEY, heartbeat REAL NOT NULL);
"""

FINAL = ("passed", "blocked", "warning", "error")


@dataclass(frozen=True)
class RunKey:
    """Everything that can change the outcome of a run. Same key means the same experiment."""

    library: str
    scenario: str
    digest: str
    model: str
    agent_version: str
    purpose: str = "check"  # runs made to select scenarios never enter a comparison


@dataclass(frozen=True)
class RunRecord:
    success: bool
    infrastructure: bool
    timed_out: bool
    skills: tuple[str, ...]
    message: str
    cause: str
    cause_source: str
    quote: str
    cost_usd: float
    seconds: float
    created_at: float


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._local = threading.local()
        with self._write() as db:
            db.executescript(SCHEMA)

    @property
    def _db(self) -> sqlite3.Connection:
        db: sqlite3.Connection | None = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            self._local.db = db
        return db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        db = self._db
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
        except BaseException:
            db.execute("ROLLBACK")
            raise
        if db.in_transaction:  # executescript commits on its own
            db.execute("COMMIT")

    # Queue of checks

    def submit(
        self, skill: str, old_hash: str, new_hash: str, label: str, payload: dict[str, Any]
    ) -> tuple[str, bool]:
        """Add a check. The same pair of versions still in the queue is not added twice."""
        with self._write() as db:
            same = db.execute(
                "SELECT id FROM checks WHERE skill = ? AND old_hash = ? AND new_hash = ?"
                " AND label = ? AND status IN ('queued', 'running')",
                (skill, old_hash, new_hash, label),
            ).fetchone()
            if same:
                return str(same["id"]), False
            check_id = uuid.uuid4().hex[:12]
            db.execute(
                "INSERT INTO checks (id, skill, old_hash, new_hash, label, payload, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (check_id, skill, old_hash, new_hash, label, json.dumps(payload), time.time()),
            )
        return check_id, True

    def claim(self, stale_after: float) -> dict[str, Any] | None:
        """Take the oldest queued check, or a running one whose worker stopped reporting."""
        now = time.time()
        waiting = "status = 'queued' OR (status = 'running' AND heartbeat < ?)"
        if not self._db.execute(
            f"SELECT 1 FROM checks WHERE {waiting} LIMIT 1",  # noqa: S608 (constant text)
            (now - stale_after,),
        ).fetchone():
            return None
        with self._write() as db:
            oldest = f"SELECT id FROM checks WHERE {waiting} ORDER BY created_at LIMIT 1"  # noqa: S608
            row = db.execute(
                "UPDATE checks SET status = 'running', heartbeat = ?, attempts = attempts + 1,"  # noqa: S608
                f" started_at = COALESCE(started_at, ?) WHERE id = ({oldest}) RETURNING *",
                (now, now, now - stale_after),
            ).fetchone()
        return dict(row) if row else None

    def beat(self, worker: str, check_ids: list[str]) -> None:
        now = time.time()
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO workers VALUES (?, ?)", (worker, now))
            db.executemany(
                "UPDATE checks SET heartbeat = ? WHERE id = ? AND status = 'running'",
                [(now, i) for i in check_ids],
            )

    def first_status(self, check_id: str, stage: str) -> None:
        """Remember when the author first saw an answer. A restarted check keeps the old time."""
        with self._write() as db:
            db.execute(
                "UPDATE checks SET stage = ?, first_status_at = COALESCE(first_status_at, ?)"
                " WHERE id = ?",
                (stage, time.time(), check_id),
            )

    def finish(self, check_id: str, status: str, result: dict[str, Any]) -> None:
        if status not in FINAL:
            raise ValueError(f"{status} is not a final status")
        now = time.time()
        with self._write() as db:
            db.execute(
                "UPDATE checks SET status = ?, result = ?, finished_at = ?,"
                " first_status_at = COALESCE(first_status_at, ?) WHERE id = ?",
                (status, json.dumps(result, ensure_ascii=False), now, now, check_id),
            )

    def check(self, check_id: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT * FROM checks WHERE id = ?", (check_id,)).fetchone()
        return dict(row) if row else None

    def queue_position(self, check: dict[str, Any]) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) FROM checks WHERE status = 'queued' AND created_at < ?",
            (check["created_at"],),
        ).fetchone()
        return int(row[0])

    def queued(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM checks WHERE status = 'queued'").fetchone()
        return int(row[0])

    # Cache of runs

    def add_run(self, key: RunKey, run: RunRecord) -> int:
        row = {**asdict(key), **asdict(run), "skills": json.dumps(run.skills)}
        names = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._write() as db:
            cursor = db.execute(
                f"INSERT INTO runs ({names}) VALUES ({marks})",  # noqa: S608 (field names)
                tuple(row.values()),
            )
        return int(cursor.lastrowid or 0)

    def save_log(self, run_id: int, log: dict[str, Any]) -> None:
        """Logs are big and rarely read, so they are files next to the database."""
        folder = self.path.parent / f"{self.path.stem}-logs"
        folder.mkdir(exist_ok=True)
        text = json.dumps(log, ensure_ascii=False)
        (folder / f"{run_id}.json").write_text(text, encoding="utf-8")

    def runs(self, key: RunKey, since: float = 0.0) -> list[RunRecord]:
        """Runs that count in a comparison, oldest first. Broken infrastructure does not."""
        names = [f.name for f in fields(RunRecord)]
        rows = self._db.execute(
            f"SELECT {', '.join(names)} FROM runs WHERE library = ? AND digest = ?"  # noqa: S608
            " AND model = ? AND agent_version = ? AND purpose = ? AND infrastructure = 0"
            " AND created_at >= ? ORDER BY id",
            (key.library, key.digest, key.model, key.agent_version, key.purpose, since),
        ).fetchall()
        return [
            RunRecord(
                **{
                    **dict(r),
                    "success": bool(r["success"]),
                    "infrastructure": False,
                    "timed_out": bool(r["timed_out"]),
                    "skills": tuple(json.loads(r["skills"])),
                }
            )
            for r in rows
        ]

    def spent(self, since: float) -> float:
        row = self._db.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM runs WHERE created_at >= ?", (since,)
        ).fetchone()
        return float(row[0])

    # Answers of the LLM

    def cached_answer(self, prompt_hash: str) -> str | None:
        row = self._db.execute(
            "SELECT answer FROM llm_cache WHERE prompt_hash = ?", (prompt_hash,)
        ).fetchone()
        return str(row["answer"]) if row else None

    def save_answer(self, prompt_hash: str, answer: str, cost: float) -> None:
        with self._write() as db:
            db.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?)", (prompt_hash, answer, cost)
            )

    # Numbers for monitoring

    def worker_age(self) -> float | None:
        """Seconds since the freshest worker heartbeat, None if no worker ever started."""
        row = self._db.execute("SELECT MAX(heartbeat) FROM workers").fetchone()
        return None if row[0] is None else max(0.0, time.time() - float(row[0]))

    def stats(self) -> dict[str, Any]:
        week = time.time() - 7 * 86400
        checks = self._db.execute("SELECT status, COUNT(*) FROM checks GROUP BY status").fetchall()
        runs = self._db.execute(
            "SELECT COUNT(*), COALESCE(SUM(success), 0), COALESCE(SUM(infrastructure), 0),"
            " COALESCE(SUM(timed_out), 0) FROM runs"
        ).fetchone()
        waits = self._db.execute(
            "SELECT first_status_at - created_at FROM checks WHERE first_status_at IS NOT NULL"
            " AND created_at >= ? ORDER BY 1",
            (week,),
        ).fetchall()
        return {
            "checks": {str(r[0]): int(r[1]) for r in checks},
            "runs": int(runs[0]),
            "runs_success": int(runs[1]),
            "runs_infrastructure": int(runs[2]),
            "runs_timed_out": int(runs[3]),
            "spent_week_usd": self.spent(week),
            "first_status_p90_seconds": float(waits[int(0.9 * (len(waits) - 1))][0])
            if waits
            else None,
            "worker_age_seconds": self.worker_age(),
        }
