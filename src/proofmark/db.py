"""Thin SQLite layer. Use each Database from the thread that opened it."""

import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Self

from proofmark.graders import Grade
from proofmark.specs import Check, Dataset, SkillSuite, content_hash

SCHEMA_VERSION = 1

SuiteKind = Literal["dataset", "skill"]
FinalStatus = Literal["completed", "failed", "interrupted"]


@dataclass(frozen=True)
class SuiteRef:
    id: int
    version: int


@dataclass(frozen=True)
class TraceEvent:
    kind: Literal[
        "model_response", "tool_call", "tool_result", "file_change", "violation"
    ]
    payload: Any
    name: str | None = None
    latency_ms: float | None = None


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Literal["error", "warning"]
    message: str
    location: str | None = None


@dataclass(frozen=True)
class SkillSnapshot:
    path: str
    hash: str
    md: str


@dataclass(frozen=True)
class Result:
    """One trial of one case."""

    case_id: str
    case_hash: str
    stage: Literal["dataset", "trigger", "task"]
    arm: Literal["single", "with_skill", "baseline"]
    trial: int
    status: Literal["passed", "failed", "error"]
    triggered: bool | None = None
    output_text: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    grades: Sequence[tuple[Check, Grade]] = ()
    events: Sequence[TraceEvent] = ()


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(path, autocommit=True)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._init_schema()
        except BaseException:
            self._conn.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        with self._transaction():
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version == SCHEMA_VERSION:
                return
            if version != 0:
                raise RuntimeError(
                    f"database uses schema v{version}, "
                    f"this Proofmark needs v{SCHEMA_VERSION}"
                )
            schema = files("proofmark").joinpath("schema.sql")
            self._conn.executescript(schema.read_text(encoding="utf-8"))
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # IMMEDIATE takes the write lock up front, so read-then-write is safe
        # when the CLI and the API share one database.
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    def _insert(self, table: str, **values: Any) -> int:
        columns = ", ".join(values)
        marks = ", ".join(f":{name}" for name in values)
        cursor = self._conn.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({marks})", values
        )
        return cursor.lastrowid

    def _all(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return [_decode(row) for row in self._conn.execute(sql, args)]

    def _one(self, sql: str, *args: Any) -> dict[str, Any] | None:
        return next(iter(self._all(sql, *args)), None)

    # --- Suites ---

    def save_suite(self, suite: Dataset | SkillSuite) -> SuiteRef:
        """Store a new version, or return the latest one if nothing changed."""
        if isinstance(suite, Dataset):
            kind, name = "dataset", suite.name
        else:
            kind, name = "skill", suite.skill
        digest = content_hash(suite)
        with self._transaction():
            latest = self.latest_suite(kind, name)
            if latest and latest["content_hash"] == digest:
                return SuiteRef(latest["id"], latest["version"])
            version = latest["version"] + 1 if latest else 1
            suite_id = self._insert(
                "suites",
                kind=kind,
                name=name,
                version=version,
                content_hash=digest,
                spec_json=suite.model_dump_json(),
                created_at=_now(),
            )
        return SuiteRef(suite_id, version)

    def latest_suite(self, kind: SuiteKind, name: str) -> dict[str, Any] | None:
        return self._one(
            "SELECT * FROM suites WHERE kind = ? AND name = ? "
            "ORDER BY version DESC LIMIT 1",
            kind,
            name,
        )

    def get_suite(self, suite_id: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM suites WHERE id = ?", suite_id)

    # --- Runs ---

    def create_run(
        self,
        suite_id: int,
        *,
        base_url: str,
        model: str,
        config: dict[str, Any],
        skill: SkillSnapshot | None = None,
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        self._insert(
            "runs",
            id=run_id,
            suite_id=suite_id,
            status="queued",
            base_url=base_url,
            model=model,
            config_json=json.dumps(config),
            skill_path=skill.path if skill else None,
            skill_hash=skill.hash if skill else None,
            skill_md=skill.md if skill else None,
            created_at=(now := _now()),
            heartbeat_at=now,
        )
        return run_id

    def start_run(self, run_id: str) -> None:
        self._update_run(
            "UPDATE runs SET status = 'running' WHERE id = ? AND status = 'queued'",
            run_id,
        )

    def finish_run(
        self, run_id: str, status: FinalStatus, error: str | None = None
    ) -> None:
        self._update_run(
            "UPDATE runs SET status = ?, error = ?, finished_at = ? "
            # A live run may have been marked interrupted if the computer slept.
            "WHERE id = ? AND status IN ('queued', 'running', 'interrupted')",
            status,
            error,
            _now(),
            run_id,
        )

    def heartbeat(self, run_id: str) -> None:
        self._conn.execute(
            "UPDATE runs SET heartbeat_at = ? WHERE id = ?", (_now(), run_id)
        )

    def recover_stale_runs(self, max_age_s: float = 60) -> int:
        """Mark runs whose process died as interrupted. Returns how many."""
        cutoff = (datetime.now(UTC) - timedelta(seconds=max_age_s)).isoformat()
        return self._conn.execute(
            "UPDATE runs SET status = 'interrupted', finished_at = heartbeat_at, "
            "error = 'the process running this eval stopped' "
            "WHERE status IN ('queued', 'running') AND heartbeat_at < ?",
            (cutoff,),
        ).rowcount

    def _update_run(self, sql: str, *args: Any) -> None:
        if self._conn.execute(sql, args).rowcount != 1:
            raise ValueError("run does not exist or already left that status")

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM runs WHERE id = ?", run_id)

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._all(
            "SELECT r.id, r.status, r.model, r.created_at, s.name AS suite, "
            "s.version FROM runs r JOIN suites s ON s.id = r.suite_id "
            "ORDER BY r.created_at DESC, r.rowid DESC LIMIT ?",
            limit,
        )

    # --- Results ---

    def save_result(self, run_id: str, result: Result) -> int:
        """Save a trial with its checks and trace, all or nothing."""
        with self._transaction():
            result_id = self._insert(
                "results",
                run_id=run_id,
                case_id=result.case_id,
                case_hash=result.case_hash,
                stage=result.stage,
                arm=result.arm,
                trial=result.trial,
                status=result.status,
                triggered=result.triggered,
                output_text=result.output_text,
                latency_ms=result.latency_ms,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                error=result.error,
            )
            for idx, (check, grade) in enumerate(result.grades):
                self._insert(
                    "check_results",
                    result_id=result_id,
                    idx=idx,
                    type=check.type,
                    category=check.category,
                    passed=grade.passed,
                    detail=grade.detail,
                )
            for seq, event in enumerate(result.events):
                self._insert(
                    "trace_events",
                    result_id=result_id,
                    seq=seq,
                    kind=event.kind,
                    name=event.name,
                    payload_json=json.dumps(event.payload),
                    latency_ms=event.latency_ms,
                )
        return result_id

    def get_results(self, run_id: str) -> list[dict[str, Any]]:
        """Every trial in a run, each with its `checks`."""
        results = self._all(
            "SELECT * FROM results WHERE run_id = ? ORDER BY id", run_id
        )
        by_id = {result["id"]: result | {"checks": []} for result in results}
        for check in self._all(
            "SELECT c.* FROM check_results c JOIN results r ON r.id = c.result_id "
            "WHERE r.run_id = ? ORDER BY c.result_id, c.idx",
            run_id,
        ):
            by_id[check.pop("result_id")]["checks"].append(check)
        return list(by_id.values())

    def get_trace(self, result_id: int) -> list[dict[str, Any]]:
        return self._all(
            "SELECT seq, kind, name, payload_json, latency_ms FROM trace_events "
            "WHERE result_id = ? ORDER BY seq",
            result_id,
        )

    def save_findings(self, run_id: str, findings: Sequence[Finding]) -> None:
        with self._transaction():
            for finding in findings:
                self._insert(
                    "static_findings",
                    run_id=run_id,
                    code=finding.code,
                    severity=finding.severity,
                    message=finding.message,
                    location=finding.location,
                )

    def get_findings(self, run_id: str) -> list[dict[str, Any]]:
        return self._all(
            "SELECT code, severity, message, location FROM static_findings "
            "WHERE run_id = ? ORDER BY id",
            run_id,
        )


_BOOL_COLUMNS = {"passed", "triggered"}


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    """Turn a row into a dict: x_json becomes a parsed x, 0/1 flags become bools."""
    out: dict[str, Any] = {}
    for key, value in zip(row.keys(), row):
        if key.endswith("_json"):
            out[key.removesuffix("_json")] = json.loads(value)
        elif key in _BOOL_COLUMNS and value is not None:
            out[key] = bool(value)
        else:
            out[key] = value
    return out
