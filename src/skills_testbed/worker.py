"""The worker. Takes checks from the queue and runs them until it is stopped."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import socket
import time

from skills_testbed.checks import DAY, Checker, versions
from skills_testbed.library import Library
from skills_testbed.store import Store

log = logging.getLogger("skills_testbed.worker")


class Worker:
    def __init__(
        self,
        store: Store,
        checker: Checker,
        library: Library,
        parallel_checks: int = 4,
        poll: float = 0.5,
        beat: float = 5.0,
        stale_after: float = 30.0,
    ) -> None:
        self.store = store
        self.checker = checker
        self.library = library
        self.parallel_checks = parallel_checks
        self.poll = poll
        self.beat = beat
        self.stale_after = stale_after
        self.name = f"{socket.gethostname()}-{os.getpid()}"
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def _check(self, check_id: str, payload: str) -> None:
        data = json.loads(payload)
        old, new = versions(self.library, data)
        try:
            await self.checker.run(check_id, data["skill"], old, new)
        except Exception as e:  # one broken check must not stop the queue
            log.exception("check %s failed", check_id)
            note = {"kind": "crash", "detail": f"{type(e).__name__}, {e}"}
            self.store.finish(check_id, "error", {"notes": [note]})
        finally:
            self._tasks.pop(check_id, None)

    def _over_week_budget(self) -> bool:
        limit = self.checker.config.week_budget_usd
        return self.store.spent(time.time() - 7 * DAY) >= limit

    async def _heartbeat(self) -> None:
        while True:
            self.store.beat(self.name, list(self._tasks))
            await asyncio.sleep(self.beat)

    async def run(self) -> None:
        heart = asyncio.create_task(self._heartbeat())
        log.info("worker %s started, agent %s", self.name, self.checker.runner.agent_version)
        try:
            while True:
                if len(self._tasks) < self.parallel_checks and not self._over_week_budget():
                    check = self.store.claim(self.stale_after)
                    if check is not None:
                        job = self._check(check["id"], check["payload"])
                        self._tasks[check["id"]] = asyncio.create_task(job)
                        continue
                await asyncio.sleep(self.poll)
        finally:
            heart.cancel()
            for task in list(self._tasks.values()):
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(heart, *self._tasks.values(), return_exceptions=True)
