"""Turns saved trials into run summaries and run-to-run comparisons."""

import math
from typing import Any, Literal

from pydantic import BaseModel

from proofmark.db import Database
from proofmark.specs import Dataset

Verdict = Literal["pass", "fail", "error"]


class RunNotFound(LookupError):
    pass


class NotComparable(ValueError):
    pass


class Range(BaseModel):
    """95% confidence range for the true pass rate (Wilson score interval)."""

    low: float
    high: float


class CaseSummary(BaseModel):
    case_id: str
    arm: str
    # "error" means some trials could not be graded or never ran.
    verdict: Verdict
    trials: int  # planned
    passed: int
    failed: int
    errors: int
    pass_rate: float | None  # of graded trials
    pass_range: Range | None
    flaky: bool


class Latency(BaseModel):
    p50_ms: float
    p95_ms: float
    max_ms: float


class FailedTrial(BaseModel):
    case_id: str
    arm: str
    trial: int
    status: str
    error: str | None
    output_text: str | None
    failed_checks: list[dict[str, Any]]
    trace: list[dict[str, Any]]


class RunSummary(BaseModel):
    run_id: str
    status: str
    error: str | None
    suite: str
    suite_version: int
    model: str
    base_url: str
    created_at: str
    finished_at: str | None
    cases_passed: int
    cases_failed: int
    cases_error: int
    trial_pass_rate: float | None
    latency: Latency | None
    cases: list[CaseSummary]
    failures: list[FailedTrial]


class CaseChange(BaseModel):
    case_id: str
    arm: str
    base: CaseSummary | None
    target: CaseSummary | None
    edited: list[str] = []  # what changed in the case: prompt, system, tools, checks
    # False when the two pass ranges overlap: the change could be luck.
    conclusive: bool = False
    reason: str | None = None  # why it is not comparable


class RunDiff(BaseModel):
    base: str
    target: str
    regressed: list[CaseChange] = []
    improved: list[CaseChange] = []
    shifted: list[CaseChange] = []
    unchanged: list[CaseChange] = []
    not_comparable: list[CaseChange] = []
    base_latency: Latency | None
    target_latency: Latency | None


def pass_range(passed: int, total: int) -> Range:
    z = 1.96
    rate = passed / total
    scale = 1 + z * z / total
    middle = (rate + z * z / (2 * total)) / scale
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / scale
    return Range(low=max(0.0, middle - spread), high=min(1.0, middle + spread))


def _latency(results: list[dict[str, Any]]) -> Latency | None:
    values = sorted(r["latency_ms"] for r in results if r["latency_ms"] is not None)
    if not values:
        return None

    def percentile(p: float) -> float:  # nearest rank: always a real measurement
        return values[max(0, math.ceil(p * len(values)) - 1)]

    return Latency(p50_ms=percentile(0.5), p95_ms=percentile(0.95), max_ms=values[-1])


def _summarize_case(
    case_id: str, arm: str, plan: dict[str, Any], results: list[dict[str, Any]]
) -> CaseSummary:
    statuses = [result["status"] for result in results]
    passed, failed = statuses.count("passed"), statuses.count("failed")
    graded = passed + failed
    verdict: Verdict
    if graded < plan["trials"]:
        verdict = "error"
    elif passed / graded >= plan["pass_threshold"] - 1e-9:
        verdict = "pass"
    else:
        verdict = "fail"
    return CaseSummary(
        case_id=case_id,
        arm=arm,
        verdict=verdict,
        trials=plan["trials"],
        passed=passed,
        failed=failed,
        errors=statuses.count("error"),
        pass_rate=passed / graded if graded else None,
        pass_range=pass_range(passed, graded) if graded else None,
        flaky=passed > 0 and failed > 0,
    )


def _load(db: Database, run_id: str) -> dict[str, Any]:
    run = db.get_run(run_id)
    if run is None:
        raise RunNotFound(f"no run with id {run_id!r}")
    return run


def _summarize_cases(
    run: dict[str, Any], results: list[dict[str, Any]]
) -> list[CaseSummary]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault((result["case_id"], result["arm"]), []).append(result)
    # Built from the plan, so cases that never ran still show up.
    return [
        _summarize_case(case_id, arm, plan, grouped.get((case_id, arm), []))
        for case_id, plan in run["config"]["cases"].items()
        for arm in plan["arms"]
    ]


def summarize(db: Database, run_id: str) -> RunSummary:
    run = _load(db, run_id)
    suite = db.get_suite(run["suite_id"])
    results = db.get_results(run_id)
    cases = _summarize_cases(run, results)
    verdicts = [case.verdict for case in cases]
    passed = sum(case.passed for case in cases)
    graded = passed + sum(case.failed for case in cases)
    return RunSummary(
        run_id=run_id,
        status=run["status"],
        error=run["error"],
        suite=suite["name"],
        suite_version=suite["version"],
        model=run["model"],
        base_url=run["base_url"],
        created_at=run["created_at"],
        finished_at=run["finished_at"],
        cases_passed=verdicts.count("pass"),
        cases_failed=verdicts.count("fail"),
        cases_error=verdicts.count("error"),
        trial_pass_rate=passed / graded if graded else None,
        latency=_latency(results),
        cases=cases,
        failures=[
            FailedTrial(
                **{key: r[key] for key in ("case_id", "arm", "trial", "status")},
                error=r["error"],
                output_text=r["output_text"],
                failed_checks=[c for c in r["checks"] if not c["passed"]],
                trace=db.get_trace(r["id"]),
            )
            for r in results
            if r["status"] != "passed"
        ],
    )


def _case_parts(suite: dict[str, Any], case_id: str) -> dict[str, Any]:
    dataset = Dataset.model_validate(suite["spec"])
    case = next(case for case in dataset.cases if case.id == case_id)
    return {
        "prompt": case.prompt,
        "system": dataset.system_for(case),
        "tools": case.tools,
        "checks": case.checks,
    }


def diff(db: Database, base_id: str, target_id: str) -> RunDiff:
    base_run, target_run = _load(db, base_id), _load(db, target_id)
    for run in (base_run, target_run):
        if run["status"] in ("queued", "running"):
            raise NotComparable(f"run {run['id']} is still {run['status']}")
    base_suite, target_suite = (
        db.get_suite(run["suite_id"]) for run in (base_run, target_run)
    )
    if any(base_suite[key] != target_suite[key] for key in ("kind", "name")):
        raise NotComparable(
            f"runs used different suites: {base_suite['name']!r} "
            f"and {target_suite['name']!r}"
        )
    base_results, target_results = db.get_results(base_id), db.get_results(target_id)
    before = {(c.case_id, c.arm): c for c in _summarize_cases(base_run, base_results)}
    after = {
        (c.case_id, c.arm): c for c in _summarize_cases(target_run, target_results)
    }
    out = RunDiff(
        base=base_id,
        target=target_id,
        base_latency=_latency(base_results),
        target_latency=_latency(target_results),
    )
    for key in before | after:  # base order, then cases only in target
        case_id, arm = key
        old, new = before.get(key), after.get(key)
        change = CaseChange(case_id=case_id, arm=arm, base=old, target=new)
        if old is None or new is None:
            change.reason = "added" if old is None else "removed"
        else:
            if (
                base_run["config"]["cases"][case_id]["hash"]
                != target_run["config"]["cases"][case_id]["hash"]
            ):
                was = _case_parts(base_suite, case_id)
                now = _case_parts(target_suite, case_id)
                change.edited = [part for part in was if was[part] != now[part]]
            # A new prompt is still graded by the same rules. New rules are not
            # the same test.
            if "checks" in change.edited:
                change.reason = "checks edited"
            elif "error" in (old.verdict, new.verdict):
                change.reason = "error"
        if change.reason:
            out.not_comparable.append(change)
            continue
        change.conclusive = (
            old.pass_range.high < new.pass_range.low
            or new.pass_range.high < old.pass_range.low
        )
        if old.verdict != new.verdict:
            bucket = out.improved if new.verdict == "pass" else out.regressed
        elif old.pass_rate != new.pass_rate:
            bucket = out.shifted
        else:
            bucket = out.unchanged
        bucket.append(change)
    return out
