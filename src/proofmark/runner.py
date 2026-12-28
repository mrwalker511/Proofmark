"""Runs datasets against a model and saves every trial."""

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass

from proofmark.client import ChatClient, ChatResponse, ClientError, FatalClientError
from proofmark.db import Database, Result, TraceEvent
from proofmark.graders import Evidence, GraderError, grade
from proofmark.specs import Dataset, DatasetCase, Endpoint, RunOptions, Settings

HEARTBEAT_S = 10

OnResult = Callable[[Result, int], None]  # (result, total trials planned)


@dataclass(frozen=True)
class PlannedCase:
    case: DatasetCase
    hash: str
    system: str | None
    settings: Settings


@dataclass(frozen=True)
class PlannedRun:
    id: str
    client: ChatClient
    cases: list[PlannedCase]
    concurrency: int


def _plan_case(dataset: Dataset, case: DatasetCase, options: RunOptions) -> PlannedCase:
    settings = case.settings(dataset.defaults)
    if options.trials is not None:
        settings = settings.model_copy(update={"trials": options.trials})
    system = case.system if case.system is not None else dataset.system
    # What was asked and how it was graded. Settings are left out so runs with
    # different trial counts stay comparable.
    identity = case.model_dump(mode="json", include={"prompt", "tools", "checks"})
    canonical = json.dumps(identity | {"system": system}, sort_keys=True)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return PlannedCase(case, digest, system, settings)


def plan_dataset_run(
    db: Database,
    suite_id: int,
    dataset: Dataset,
    endpoint: Endpoint,
    options: RunOptions,
) -> PlannedRun:
    """Create the run. Raises ClientError first if the API key is missing."""
    client = ChatClient(endpoint)
    cases = [_plan_case(dataset, case, options) for case in dataset.cases]
    config = {
        "concurrency": options.concurrency,
        "cases": {
            planned.case.id: {
                "hash": planned.hash,
                "arms": ["single"],
                **planned.settings.model_dump(),
            }
            for planned in cases
        },
    }
    run_id = db.create_run(
        suite_id, base_url=endpoint.base_url, model=endpoint.model, config=config
    )
    return PlannedRun(run_id, client, cases, options.concurrency)


async def execute(
    db: Database,
    run: PlannedRun,
    *,
    gate: AbstractAsyncContextManager | None = None,
    on_result: OnResult | None = None,
) -> None:
    """Run to the end. The outcome, crash or not, is recorded on the run.

    `gate` lets a caller queue runs; the run stays 'queued' until it opens.
    """
    try:
        async with run.client, _heartbeat(db, run.id), gate or nullcontext():
            db.start_run(run.id)
            await _run_trials(db, run, on_result)
    except asyncio.CancelledError:
        db.finish_run(run.id, "interrupted", "stopped before it finished")
        raise
    except ExceptionGroup as group:
        cause = group.exceptions[0]
        db.finish_run(run.id, "failed", _describe(cause))
        if not isinstance(cause, ClientError):
            raise
    except Exception as exc:
        db.finish_run(run.id, "failed", _describe(exc))
        raise
    else:
        db.finish_run(run.id, "completed")


def _describe(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, ClientError) else f"{type(exc).__name__}: {exc}"


@asynccontextmanager
async def _heartbeat(db: Database, run_id: str) -> AsyncIterator[None]:
    async def beat() -> None:
        while True:
            db.heartbeat(run_id)
            await asyncio.sleep(HEARTBEAT_S)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()


async def _run_trials(
    db: Database, run: PlannedRun, on_result: OnResult | None
) -> None:
    total = sum(planned.settings.trials for planned in run.cases)
    jobs = (
        (planned, trial)
        for planned in run.cases
        for trial in range(planned.settings.trials)
    )

    async def worker() -> None:
        for planned, trial in jobs:  # shared, so each job is taken once
            result = await _run_trial(run.client, planned, trial)
            db.save_result(run.id, result)
            if on_result:
                on_result(result, total)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(run.concurrency, total)):
            group.create_task(worker())


async def _run_trial(client: ChatClient, planned: PlannedCase, trial: int) -> Result:
    case, settings = planned.case, planned.settings
    messages = [{"role": "user", "content": case.prompt}]
    if planned.system:
        messages.insert(0, {"role": "system", "content": planned.system})
    base = {
        "case_id": case.id,
        "case_hash": planned.hash,
        "stage": "dataset",
        "arm": "single",
        "trial": trial,
    }
    try:
        answer = await client.chat(
            messages,
            temperature=settings.temperature,
            seed=settings.seed + trial,
            timeout_s=settings.timeout_s,
            tools=case.tools,
        )
    except FatalClientError:
        raise
    except ClientError as exc:
        return Result(**base, status="error", error=str(exc))

    base |= {
        "output_text": answer.text,
        "latency_ms": answer.latency_ms,
        "prompt_tokens": answer.prompt_tokens,
        "completion_tokens": answer.completion_tokens,
        "events": _events(answer),
    }
    evidence = Evidence(
        text=answer.text, latency_ms=answer.latency_ms, tool_calls=answer.tool_calls
    )
    try:
        grades = [(check, grade(check, evidence)) for check in case.checks]
    except GraderError as exc:
        return Result(**base, status="error", error=str(exc))
    passed = all(result.passed for _, result in grades)
    return Result(**base, status="passed" if passed else "failed", grades=grades)


def _events(answer: ChatResponse) -> list[TraceEvent]:
    events = [
        TraceEvent(
            "model_response",
            {"text": answer.text, "finish_reason": answer.finish_reason},
            latency_ms=answer.latency_ms,
        )
    ]
    for call in answer.message.get("tool_calls", []):
        function = call["function"]
        events.append(
            # The raw string, so malformed arguments can be inspected.
            TraceEvent(
                "tool_call", {"arguments": function["arguments"]}, function["name"]
            )
        )
    return events
