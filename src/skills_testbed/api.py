"""HTTP API of the testbed.

POST /v1/checks                 put a skill edit in the queue
GET  /v1/checks/{id}            status and numbers
GET  /v1/checks/{id}/report     the report for the PR in Markdown
POST /v1/compare                the regression test alone
POST /v1/failures/classify      the failure classifier alone
GET  /healthz /readyz /metrics  for monitoring
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import threading
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from skills_testbed.checks import THRESHOLDS, Classifier, neighbours
from skills_testbed.failure_cause import FailedRun, action
from skills_testbed.library import (
    InvalidSkillError,
    library_hash,
    load_library,
    validate,
    with_skill,
)
from skills_testbed.regression import baseline_blocks, permutation_pvalue, success_rate
from skills_testbed.report import render
from skills_testbed.scenarios import scenarios_of
from skills_testbed.settings import Settings
from skills_testbed.store import FINAL, Store

MAX_BODY = 2 * 1024 * 1024
LLM_CALLS = 4  # parallel LLM calls of one API process

COMPARE_EXAMPLE: dict[str, Any] = {
    "old": [[1, 1, 1]] * 12,
    "new": [[0, 0, 1]] * 4 + [[1, 1, 1]] * 8,
}

Outcomes = Annotated[
    list[Annotated[list[Annotated[int, Field(ge=0, le=1)]], Field(min_length=1, max_length=50)]],
    Field(min_length=1, max_length=200),
]


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill: str = Field(description="Имя навыка из библиотеки")
    old: dict[str, str] = Field(description="Файлы старой версии, путь внутри папки и текст")
    new: dict[str, str] = Field(description="Файлы новой версии")
    label: str = Field(default="", max_length=200, description="Например номер PR и коммит")


class CheckCreated(BaseModel):
    id: str
    status: str
    created: bool = Field(description="false, если такая проверка уже стоит в очереди")
    neighbours: list[str] = Field(description="Чьи сценарии проверяем кроме своих")
    scenarios: int


class CheckView(BaseModel):
    id: str
    skill: str
    label: str
    status: str
    stage: str
    queue_position: int | None
    created_at: float
    first_status_seconds: float | None
    total_seconds: float | None
    result: dict[str, Any] | None


class CompareRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [COMPARE_EXAMPLE]},
    )

    old: Outcomes = Field(description="Успех (1) и провал (0) по сценариям, старая версия")
    new: Outcomes


class CompareResponse(BaseModel):
    decision: str = Field(description="block, pass или more, то есть нужны еще запуски")
    p_value: float
    old_rate: float
    new_rate: float
    baseline_blocks: bool = Field(description="Что решил бы бейзлайн по первому запуску")
    calibrated: bool = Field(description="Пороги подобраны для 12 сценариев по 3 запуска")


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial: str = Field(max_length=200)
    with_skills: bool = True
    result: dict[str, Any] = Field(default_factory=dict, description="Запись result.json")
    events: list[dict[str, Any]] = Field(max_length=5000, description="Лог в формате ACP")
    task: str = Field(default="", max_length=20_000)
    skill_text: str = Field(default="", max_length=100_000)
    check_output: str = Field(default="", max_length=20_000)
    skill_edit: str = Field(default="", max_length=100_000, description="Правка навыка из PR")


class ClassifyResponse(BaseModel):
    cause: str
    action: str = Field(description="rerun, human или count")
    source: str
    quote: str


def create_app(settings: Settings | None = None, embed_worker: bool = False) -> FastAPI:
    settings = settings or Settings.from_env()
    store = Store(settings.db)
    library = load_library(settings.skills)
    classifier = Classifier(store, settings.ask(), settings.model)
    llm_slots = threading.BoundedSemaphore(LLM_CALLS)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = None
        if embed_worker:
            task = asyncio.create_task((await settings.make_worker()).run())
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def login(authorization: Annotated[str, Header()] = "") -> None:
        expected = f"Bearer {settings.token}"
        if settings.token and not hmac.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(401, "wrong or missing token")

    app = FastAPI(
        title="Стенд для тестирования навыков LLM-агентов", version="0.1.0", lifespan=lifespan
    )
    guarded = [Depends(login)]

    @app.middleware("http")
    async def limit_body(request: Request, call_next: Any) -> Response:
        length = request.headers.get("content-length")
        if request.method == "POST" and (length is None or not length.isdigit()):
            return JSONResponse({"detail": "Content-Length is required"}, 411)
        if length and int(length) > MAX_BODY:
            return JSONResponse({"detail": f"body over {MAX_BODY} bytes"}, 413)
        response: Response = await call_next(request)
        return response

    def find(check_id: str) -> dict[str, Any]:
        check = store.check(check_id)
        if check is None:
            raise HTTPException(404, "no such check")
        return check

    @app.post("/v1/checks", status_code=202, dependencies=guarded)
    def submit(body: CheckRequest) -> CheckCreated:
        own = scenarios_of(body.skill)
        if body.skill not in library or not own:
            raise HTTPException(404, f"no scenarios for skill {body.skill!r}")
        try:
            validate(body.old)
            validate(body.new)
        except InvalidSkillError as e:
            raise HTTPException(422, str(e)) from e
        if store.queued() >= settings.max_queue:
            raise HTTPException(429, "the queue is full", headers={"Retry-After": "600"})
        old = with_skill(library, body.skill, body.old)
        new = with_skill(library, body.skill, body.new)
        near = neighbours(old, new, body.skill)
        check_id, created = store.submit(
            body.skill,
            library_hash(old),
            library_hash(new),
            body.label,
            body.model_dump(include={"skill", "old", "new"}),
        )
        return CheckCreated(
            id=check_id,
            status=find(check_id)["status"],
            created=created,
            neighbours=near,
            scenarios=len(own) + sum(len(scenarios_of(name)) for name in near),
        )

    @app.get("/v1/checks/{check_id}", dependencies=guarded)
    def status(check_id: str) -> CheckView:
        c = find(check_id)
        first, end = c["first_status_at"], c["finished_at"]
        return CheckView(
            id=c["id"],
            skill=c["skill"],
            label=c["label"],
            status=c["status"],
            stage=c["stage"],
            queue_position=store.queue_position(c) if c["status"] == "queued" else None,
            created_at=c["created_at"],
            first_status_seconds=first - c["created_at"] if first else None,
            total_seconds=end - c["created_at"] if end else None,
            result=json.loads(c["result"]) if c["result"] else None,
        )

    @app.get("/v1/checks/{check_id}/report", dependencies=guarded)
    def report(check_id: str) -> PlainTextResponse:
        c = find(check_id)
        if c["status"] not in FINAL:
            raise HTTPException(409, f"the check is {c['status']}", headers={"Retry-After": "60"})
        return PlainTextResponse(
            render(c, json.loads(c["result"])), media_type="text/markdown; charset=utf-8"
        )

    @app.post("/v1/compare", dependencies=guarded)
    def compare(body: CompareRequest) -> CompareResponse:
        if len(body.old) != len(body.new):
            raise HTTPException(422, "old and new need the same scenarios")
        p = permutation_pvalue(body.old, body.new)
        return CompareResponse(
            decision=THRESHOLDS.stage_one(p),
            p_value=p,
            old_rate=success_rate(body.old),
            new_rate=success_rate(body.new),
            baseline_blocks=baseline_blocks([o[:1] for o in body.old], [n[:1] for n in body.new]),
            calibrated=len(body.old) == 12 and all(len(r) == 3 for r in (*body.old, *body.new)),
        )

    @app.post("/v1/failures/classify", dependencies=guarded)
    def classify(body: ClassifyRequest) -> ClassifyResponse:
        with llm_slots:
            verdict, _ = classifier.classify(FailedRun(**body.model_dump()))
        return ClassifyResponse(
            cause=verdict.cause.value,
            action=action(verdict.cause),
            source=verdict.source,
            quote=verdict.quote,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        """Not ready if the storage is broken or no worker reported in the last minute."""
        age = store.worker_age()
        ready = age is not None and age < 60
        return JSONResponse({"ready": ready, "worker_age_seconds": age}, 200 if ready else 503)

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        stats = store.stats()
        lines = [f'testbed_checks{{status="{k}"}} {v}' for k, v in stats.pop("checks").items()]
        lines += [f"testbed_{name} {v}" for name, v in stats.items() if v is not None]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app
