import sqlite3
from dataclasses import replace

import pytest

from proofmark.db import Database, Finding, Result, SkillSnapshot, TraceEvent
from proofmark.graders import Grade
from proofmark.specs import Contains, Dataset, MaxLatencyMs

CONTAINS = Contains(type="contains", value="x")
LATENCY = MaxLatencyMs(type="max_latency_ms", value=5)
RESULT = Result(
    case_id="a",
    case_hash="h",
    stage="task",
    arm="with_skill",
    trial=0,
    status="failed",
    output_text="hi",
    latency_ms=12.5,
    grades=[(CONTAINS, Grade(True, "found")), (LATENCY, Grade(False, "slow"))],
    events=[
        TraceEvent("model_response", {"text": "hi"}, latency_ms=12.5),
        TraceEvent("tool_call", {"path": "é"}, name="read_file"),
    ],
)


@pytest.fixture
def db(tmp_path):
    with Database(tmp_path / "p.db") as database:
        yield database


def dataset(prompt="hi"):
    case = {"id": "a", "prompt": prompt, "checks": [CONTAINS]}
    return Dataset.model_validate({"name": "d", "cases": [case]})


def new_run(db, **kwargs):
    suite = db.save_suite(dataset())
    return db.create_run(
        suite.id, base_url="http://h/v1", model="m", config={"trials": 3}, **kwargs
    )


def test_suite_versions(db):
    first = db.save_suite(dataset("one"))
    assert db.save_suite(dataset("one")) == first
    assert db.save_suite(dataset("two")).version == 2
    # Going back to old content is a new version, so "latest" stays correct.
    assert db.save_suite(dataset("one")).version == 3
    assert db.latest_suite("dataset", "d")["version"] == 3
    assert Dataset.model_validate(db.get_suite(first.id)["spec"]) == dataset("one")
    assert db.latest_suite("skill", "d") is None


def test_run_lifecycle(db):
    run_id = new_run(db, skill=SkillSnapshot("/s", "abc", "# Skill"))
    run = db.get_run(run_id)
    assert (run["status"], run["config"], run["skill_md"]) == (
        "queued",
        {"trials": 3},
        "# Skill",
    )
    db.start_run(run_id)
    assert db.get_run(run_id)["status"] == "running"
    db.finish_run(run_id, "failed", "boom")
    run = db.get_run(run_id)
    assert (run["status"], run["error"]) == ("failed", "boom")
    assert run["finished_at"] >= run["created_at"]
    with pytest.raises(ValueError):
        db.finish_run(run_id, "completed")
    with pytest.raises(ValueError):
        db.start_run("missing")
    assert db.get_run("missing") is None


def test_result_round_trip(db):
    run_id = new_run(db)
    result_id = db.save_result(run_id, RESULT)
    other = replace(RESULT, stage="trigger", trial=1, triggered=False, grades=())
    db.save_result(run_id, other)
    first, second = db.get_results(run_id)
    assert (first["id"], first["triggered"], first["status"]) == (
        result_id,
        None,
        "failed",
    )
    assert first["checks"] == [
        {
            "idx": 0,
            "type": "contains",
            "category": "outcome",
            "passed": True,
            "detail": "found",
        },
        {
            "idx": 1,
            "type": "max_latency_ms",
            "category": "process",
            "passed": False,
            "detail": "slow",
        },
    ]
    assert (second["triggered"], second["checks"]) == (False, [])
    trace = db.get_trace(result_id)
    assert [(e["seq"], e["kind"], e["name"]) for e in trace] == [
        (0, "model_response", None),
        (1, "tool_call", "read_file"),
    ]
    assert trace[1]["payload"] == {"path": "é"}


def test_failed_save_leaves_nothing_behind(db):
    run_id = new_run(db)
    bad = replace(RESULT, events=[TraceEvent("bogus", {})])
    with pytest.raises(sqlite3.IntegrityError):
        db.save_result(run_id, bad)
    assert db.get_results(run_id) == []
    db.save_result(run_id, RESULT)  # the connection is still usable
    with pytest.raises(sqlite3.IntegrityError):
        db.save_result(run_id, RESULT)  # same case, arm and trial


def test_result_needs_a_real_run(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.save_result("missing", RESULT)


def test_findings(db):
    run_id = new_run(db)
    db.save_findings(run_id, [Finding("missing_file", "error", "no x.md", "SKILL.md")])
    assert db.get_findings(run_id) == [
        {
            "code": "missing_file",
            "severity": "error",
            "message": "no x.md",
            "location": "SKILL.md",
        }
    ]


def test_data_survives_reopen_and_is_shared(tmp_path):
    path = tmp_path / "p.db"
    with Database(path) as one, Database(path) as two:
        run_id = new_run(one)
        assert two.get_run(run_id)["model"] == "m"
    with Database(path) as again:
        assert again.get_run(run_id)["model"] == "m"


def test_unknown_schema_version_is_refused(tmp_path):
    path = tmp_path / "p.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(RuntimeError, match="v99"):
        Database(path)
