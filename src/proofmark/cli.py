"""Command line. Exit codes: 0 pass, 1 failures or regressions, 2 harness error."""

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import yaml
from pydantic import ValidationError

from proofmark import report
from proofmark.client import ClientError
from proofmark.db import Database, Result
from proofmark.runner import execute, plan_dataset_run
from proofmark.skills.static import check_skill
from proofmark.specs import Dataset, Endpoint, RunOptions

PASS, FAIL, ERROR = 0, 1, 2


def _load_dataset(path: Path) -> Dataset:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    return Dataset.model_validate(data)


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.0%}"


def _case_line(case: report.CaseSummary) -> str:
    graded = case.passed + case.failed
    line = f"{case.verdict.upper():<5} {case.case_id}  {case.passed}/{graded} passed"
    if case.pass_range:
        low, high = _percent(case.pass_range.low), _percent(case.pass_range.high)
        line += f" (true rate likely {low} to {high})"
    if case.flaky:
        line += "  FLAKY"
    if graded < case.trials:
        line += f"  {case.trials - graded} of {case.trials} trials not graded"
    return line


def _latency_line(latency: report.Latency | None) -> str:
    if latency is None:
        return "n/a"
    return f"median {latency.p50_ms:.0f} ms, p95 {latency.p95_ms:.0f} ms"


def _print_summary(summary: report.RunSummary) -> None:
    print(f"Run {summary.run_id}: {summary.status}")
    print(f"{summary.suite} v{summary.suite_version} on {summary.model}\n")
    if summary.error:
        print(f"Error: {summary.error}\n")
    for case in summary.cases:
        print(_case_line(case))
    for failure in summary.failures:
        print(f"\n{failure.case_id}, trial {failure.trial + 1}: {failure.status}")
        if failure.error:
            print(f"  {failure.error}")
        for check in failure.failed_checks:
            print(f"  {check['type']}: {check['detail']}")
        if failure.output_text:
            print(f"  output: {failure.output_text[:300]!r}")
    print(
        f"\nCases: {summary.cases_passed} passed, {summary.cases_failed} failed, "
        f"{summary.cases_error} errors. "
        f"Trials passed: {_percent(summary.trial_pass_rate)}. "
        f"Latency: {_latency_line(summary.latency)}."
    )


def _print_diff(result: report.RunDiff) -> None:
    for name in ("regressed", "improved", "shifted", "unchanged", "not_comparable"):
        for change in getattr(result, name):
            if name == "unchanged" and not change.edited:
                continue  # only counted below, to keep the output short
            line = f"{name.upper().replace('_', ' ')}  {change.case_id}"
            if change.reason:
                line += f"  ({change.reason})"
            else:
                old, new = change.base, change.target
                line += (
                    f"  {old.passed}/{old.passed + old.failed}"
                    f" -> {new.passed}/{new.passed + new.failed}"
                )
                if change.edited:
                    line += f"  [{', '.join(change.edited)} edited]"
                if name != "unchanged" and not change.conclusive:
                    line += "  (could be luck; use more --trials to be sure)"
            print(line)
    print(f"Unchanged: {len(result.unchanged)}")
    print(f"Latency before: {_latency_line(result.base_latency)}")
    print(f"Latency after:  {_latency_line(result.target_latency)}")


def _run_exit_code(summary: report.RunSummary) -> int:
    if summary.status != "completed" or summary.cases_error:
        return ERROR
    return FAIL if summary.cases_failed else PASS


def _cmd_run(args: argparse.Namespace, db: Database) -> int:
    dataset = _load_dataset(args.dataset)
    endpoint = Endpoint(
        base_url=args.base_url, model=args.model, api_key_env=args.api_key_env
    )
    options = RunOptions(trials=args.trials, concurrency=args.concurrency)
    suite = db.save_suite(dataset)
    run = plan_dataset_run(db, suite.id, dataset, endpoint, options)
    done = 0

    def progress(result: Result, total: int) -> None:
        nonlocal done
        done += 1
        print(
            f"[{done}/{total}] {result.case_id}, trial {result.trial + 1}: "
            f"{result.status}",
            file=sys.stderr,
        )

    print(f"Run {run.id} started", file=sys.stderr)
    asyncio.run(execute(db, run, on_result=progress))
    return _show(db, run.id, args.json)


def _show(db: Database, run_id: str, as_json: bool) -> int:
    summary = report.summarize(db, run_id)
    if as_json:
        print(summary.model_dump_json(indent=2))
    else:
        _print_summary(summary)
    return _run_exit_code(summary)


def _cmd_show(args: argparse.Namespace, db: Database) -> int:
    return _show(db, args.run_id, args.json)


def _cmd_diff(args: argparse.Namespace, db: Database) -> int:
    result = report.diff(db, args.base, args.target)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        _print_diff(result)
    if any(change.reason == "error" for change in result.not_comparable):
        return ERROR
    return FAIL if result.regressed else PASS


def _cmd_runs(args: argparse.Namespace, db: Database) -> int:
    for run in db.list_runs():
        print(
            f"{run['id']}  {run['created_at'][:19]}  {run['status']:<11}  "
            f"{run['suite']} v{run['version']}  {run['model']}"
        )
    return PASS


def _cmd_check(args: argparse.Namespace) -> int:
    findings = check_skill(args.skill)
    if args.json:
        print(json.dumps([asdict(finding) for finding in findings], indent=2))
    else:
        for finding in findings:
            print(
                f"{finding.severity.upper():<7}  {finding.location}  {finding.message}"
            )
        errors = sum(finding.severity == "error" for finding in findings)
        print(f"{errors} errors, {len(findings) - errors} warnings")
    return FAIL if any(f.severity == "error" for f in findings) else PASS


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from proofmark.api import create_app

    # Local only: the API has no login and can use your API keys.
    uvicorn.run(create_app(args.db), host="127.0.0.1", port=args.port)
    return PASS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="proofmark", description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        default=os.environ.get("PROOFMARK_DB", "proofmark.db"),
        help="database file (default: $PROOFMARK_DB or ./proofmark.db)",
    )
    parser.set_defaults(needs_db=True)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="test a model against a dataset file")
    run.add_argument("dataset", type=Path, help="YAML or JSON dataset file")
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", default="http://localhost:8080/v1")
    run.add_argument("--api-key-env", help="NAME of the variable holding the key")
    run.add_argument("--trials", type=int, help="replace every case's trial count")
    run.add_argument("--concurrency", type=int, default=1)
    run.set_defaults(handler=_cmd_run)

    show = commands.add_parser("show", help="show a saved run")
    show.add_argument("run_id")
    show.set_defaults(handler=_cmd_show)

    diff = commands.add_parser("diff", help="compare two runs of the same dataset")
    diff.add_argument("base")
    diff.add_argument("target")
    diff.set_defaults(handler=_cmd_diff)

    check = commands.add_parser("check", help="check a skill folder, no model needed")
    check.add_argument("skill", type=Path, help="folder that holds SKILL.md")
    check.set_defaults(handler=_cmd_check, needs_db=False)

    for command in (run, show, diff, check):
        command.add_argument("--json", action="store_true", help="print JSON")

    runs = commands.add_parser("runs", help="list recent runs")
    runs.set_defaults(handler=_cmd_runs)

    serve = commands.add_parser("serve", help="start the local API")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_cmd_serve, needs_db=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not args.needs_db:
            return args.handler(args)
        with Database(args.db) as db:
            db.recover_stale_runs()
            return args.handler(args, db)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except (
        ClientError,
        ValidationError,
        report.RunNotFound,
        report.NotComparable,
        yaml.YAMLError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return ERROR
