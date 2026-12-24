from __future__ import annotations

import asyncio
import csv
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fakes import BROKEN, LIBRARY, SKILLS, fail, make_checker, ok
from skills_testbed.api import create_app
from skills_testbed.settings import Settings
from skills_testbed.worker import Worker

ROOT = SKILLS.parent


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(db=tmp_path / "t.db", skills=SKILLS, max_queue=2)
    with TestClient(create_app(settings)) as client:
        yield client


def body(**changes: Any) -> dict[str, Any]:
    old = LIBRARY["reconcile-exports"]
    return {"skill": "reconcile-exports", "old": old, "new": BROKEN, **changes}


def test_check_goes_from_the_queue_to_a_report(client: TestClient, tmp_path: Path) -> None:
    created = client.post("/v1/checks", json=body(label="PR 7")).json()
    assert created["status"] == "queued"
    assert created["scenarios"] == 12
    url = f"/v1/checks/{created['id']}"
    assert client.get(url).json()["queue_position"] == 0
    assert client.get(f"{url}/report").status_code == 409

    checker, _, store = make_checker(tmp_path, lambda r, new: fail(r) if new else ok(r))

    async def work() -> None:
        task = asyncio.create_task(Worker(store, checker, LIBRARY, poll=0.01).run())
        while client.get(url).json()["status"] in ("queued", "running"):
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(work())
    state = client.get(url).json()
    assert state["status"] == "blocked"
    assert state["first_status_seconds"] <= state["total_seconds"]
    report = client.get(f"{url}/report").text
    assert "PR заблокирован" in report
    assert "| reconcile-1 | reconcile-exports | 3 из 3 | **0 из 3** |" in report
    assert client.get("/readyz").status_code == 200
    assert 'testbed_checks{status="blocked"} 1' in client.get("/metrics").text


def test_queue_is_limited_and_has_no_duplicates(client: TestClient) -> None:
    first = client.post("/v1/checks", json=body()).json()
    again = client.post("/v1/checks", json=body()).json()
    assert again["id"] == first["id"]
    assert not again["created"]
    assert client.post("/v1/checks", json=body(label="2")).status_code == 202
    assert client.post("/v1/checks", json=body(label="3")).status_code == 429


def test_bad_requests_are_rejected(client: TestClient) -> None:
    escape = {**BROKEN, "../../x": "text"}
    assert client.post("/v1/checks", json=body(new=escape)).status_code == 422
    assert client.post("/v1/checks", json=body(skill="unknown")).status_code == 404
    assert client.post("/v1/checks", json=body(new={"a": "x" * 3_000_000})).status_code == 413
    assert client.get("/v1/checks/unknown").status_code == 404
    assert client.get("/readyz").status_code == 503


def test_token_closes_everything_but_health(tmp_path: Path) -> None:
    settings = Settings(db=tmp_path / "t.db", skills=SKILLS, token="secret")  # noqa: S106
    client = TestClient(create_app(settings))
    assert client.get("/v1/checks/x").status_code == 401
    good = {"Authorization": "Bearer secret"}
    assert client.get("/v1/checks/x", headers=good).status_code == 404
    assert client.get("/healthz").status_code == 200


def test_compare_endpoint(client: TestClient) -> None:
    example = {"old": [[1, 1, 1]] * 12, "new": [[0, 0, 0]] * 4 + [[1, 1, 1]] * 8}
    answer = client.post("/v1/compare", json=example).json()
    assert answer["decision"] == "block"
    assert answer["calibrated"]
    assert answer["baseline_blocks"]
    assert client.post("/v1/compare", json={"old": [[1]], "new": [[2]]}).status_code == 422
    assert client.post("/v1/compare", json={"old": [[1]], "new": [[1], [1]]}).status_code == 422


def test_classify_endpoint_uses_rules_without_an_llm(client: TestClient) -> None:
    run = {"trial": "t", "events": [], "result": {"partial_trajectory": True}}
    answer = client.post("/v1/failures/classify", json=run).json()
    assert (answer["cause"], answer["action"]) == ("infrastructure", "rerun")
    run["result"] = {}
    assert client.post("/v1/failures/classify", json=run).json()["source"] == "llm_off"


def test_embedded_worker_replays_recorded_runs(tmp_path: Path) -> None:
    """The way a reviewer starts the service. Needs no key, runs were recorded earlier."""
    settings = Settings(
        db=tmp_path / "t.db",
        skills=SKILLS,
        recorded=ROOT / "data/processed/recorded_runs.jsonl",
        poll=0.01,
    )
    versions = json.loads((ROOT / "examples/versions.json").read_text(encoding="utf-8"))
    with (ROOT / "data/processed/stand_checks.csv").open(encoding="utf-8", newline="") as f:
        saved = {r["version"]: r["status"] for r in csv.DictReader(f)}
    with TestClient(create_app(settings, embed_worker=True)) as client:
        for v in versions:
            new = (ROOT / "examples" / v["version"] / v["skill"] / "SKILL.md").read_text("utf-8")
            request = {"skill": v["skill"], "old": LIBRARY[v["skill"]], "new": {"SKILL.md": new}}
            url = f"/v1/checks/{client.post('/v1/checks', json=request).json()['id']}"
            deadline = time.monotonic() + 20
            while (state := client.get(url).json())["status"] in ("queued", "running"):
                assert time.monotonic() < deadline
                time.sleep(0.02)
            assert state["status"] == saved[v["version"]]
            assert "Проверка упала" not in client.get(f"{url}/report").text
