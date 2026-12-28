"""HTTP routes. Every route is async so the database stays on one thread."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from proofmark import report
from proofmark.client import ClientError
from proofmark.db import Database
from proofmark.runner import PlannedRun, execute, plan_dataset_run
from proofmark.specs import Dataset, EvalRunRequest

log = logging.getLogger(__name__)


class DatasetSaved(BaseModel):
    name: str
    version: int


class RunStarted(BaseModel):
    run_id: str


def create_app(db_path: str | Path) -> FastAPI:
    db: Database
    tasks: set[asyncio.Task[None]] = set()
    one_run_at_a_time = asyncio.Lock()  # parallel runs would distort latency

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        nonlocal db
        with Database(db_path) as db:
            db.recover_stale_runs()
            yield
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def start(run: PlannedRun) -> None:
        task = asyncio.create_task(execute(db, run, gate=one_run_at_a_time))
        tasks.add(task)
        task.add_done_callback(finished)

    def finished(task: asyncio.Task[None]) -> None:
        tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()):
            log.error("eval run crashed", exc_info=exc)

    app = FastAPI(title="Proofmark", lifespan=lifespan)
    # Stops websites from reaching this server through a rebound DNS name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.post("/datasets")
    async def save_dataset(dataset: Dataset) -> DatasetSaved:
        return DatasetSaved(name=dataset.name, version=db.save_suite(dataset).version)

    @app.post("/evals/run", status_code=202)
    async def run_eval(request: EvalRunRequest) -> RunStarted:
        suite = db.latest_suite("dataset", request.dataset)
        if suite is None:
            raise HTTPException(404, f"no dataset named {request.dataset!r}")
        dataset = Dataset.model_validate(suite["spec"])
        try:
            run = plan_dataset_run(db, suite["id"], dataset, request, request)
        except ClientError as exc:
            raise HTTPException(400, str(exc)) from exc
        start(run)
        return RunStarted(run_id=run.id)

    # Declared before /evals/{run_id}, which would otherwise match "diff".
    @app.get("/evals/diff")
    async def diff_runs(base: str, target: str) -> report.RunDiff:
        try:
            return report.diff(db, base, target)
        except report.RunNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except report.NotComparable as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/evals/{run_id}")
    async def get_run(run_id: str) -> report.RunSummary:
        try:
            return report.summarize(db, run_id)
        except report.RunNotFound as exc:
            raise HTTPException(404, str(exc)) from exc

    return app
