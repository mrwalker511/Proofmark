import asyncio

import pytest
from fake_server import Reply, say

from proofmark import runner
from proofmark.client import ClientError
from proofmark.db import Database
from proofmark.report import NotComparable, RunNotFound, diff, pass_range, summarize
from proofmark.specs import Dataset, Endpoint, RunOptions


@pytest.fixture
def db(tmp_path):
    with Database(tmp_path / "p.db") as database:
        yield database


def dataset(*cases, name="d", **kwargs):
    base = {"prompt": "hi", "checks": [{"type": "contains", "value": "ok"}]}
    return Dataset.model_validate(
        {"name": name, "cases": [base | case for case in cases], **kwargs}
    )


def plan(db, llm, ds, **options):
    suite = db.save_suite(ds)
    endpoint = Endpoint(base_url=llm.base_url, model="m")
    return runner.plan_dataset_run(db, suite.id, ds, endpoint, RunOptions(**options))


def run(db, llm, ds, replies, **options):
    llm.replies = [say(r) if isinstance(r, str) else r for r in replies]
    planned = plan(db, llm, ds, **options)
    asyncio.run(runner.execute(db, planned))
    return planned.id


def test_requests_seeds_and_system_prompts(db, llm):
    ds = dataset(
        {"id": "a"},
        {"id": "b", "system": "case", "trials": 1, "temperature": 0},
        {"id": "c", "system": "", "trials": 1},
        system="shared",
        defaults={"trials": 2, "seed": 10},
    )
    summary = summarize(db, run(db, llm, ds, ["ok"] * 4))
    assert [r["seed"] for r in llm.requests] == [10, 11, 10, 10]
    assert [r["messages"][0]["content"] for r in llm.requests] == [
        "shared",
        "shared",
        "case",
        "hi",  # an empty system prompt turns the shared one off
    ]
    assert llm.requests[2]["temperature"] == 0
    assert (summary.status, summary.cases_passed) == ("completed", 3)
    assert summary.latency.max_ms >= summary.latency.p50_ms > 0
    assert summary.finished_at


def test_flaky_case_and_threshold(db, llm):
    ds = dataset({"id": "strict"}, {"id": "loose", "pass_threshold": 0.6})
    summary = summarize(db, run(db, llm, ds, ["ok", "no", "ok"] * 2))
    strict, loose = summary.cases
    assert (strict.verdict, strict.passed, strict.failed) == ("fail", 2, 1)
    assert (loose.verdict, loose.flaky) == ("pass", True)
    failure = summary.failures[0]
    assert (failure.case_id, failure.trial, failure.output_text) == ("strict", 1, "no")
    assert failure.failed_checks[0]["type"] == "contains"
    assert failure.trace[0]["payload"] == {"text": "no", "finish_reason": "stop"}


def test_tool_calls_are_graded_and_traced(db, llm):
    check = {"type": "tool_call", "name": "t", "args": {"x": 1}}
    ds = dataset({"id": "a", "checks": [check]}, defaults={"trials": 2})
    replies = [say(None, ("t", {"x": 1})), say(None, ("t", "{broken"))]
    summary = summarize(db, run(db, llm, ds, replies))
    assert (summary.cases[0].passed, summary.cases[0].failed) == (1, 1)
    call = summary.failures[0].trace[1]
    assert (call["name"], call["payload"]) == ("t", {"arguments": "{broken"})


def test_server_error_is_not_a_model_failure(db, llm):
    ds = dataset({"id": "a"}, {"id": "b"}, defaults={"trials": 2})
    replies = ["ok", Reply("oops", 500), "ok", "ok"]
    summary = summarize(db, run(db, llm, ds, replies))
    a, b = summary.cases
    assert (a.verdict, a.errors, a.pass_rate) == ("error", 1, 1.0)
    assert b.verdict == "pass"
    assert summary.status == "completed"
    assert summary.trial_pass_rate == 1.0
    assert "HTTP 500" in summary.failures[0].error


def test_broken_check_is_a_harness_error(db, llm):
    check = {"type": "json_schema", "schema": {"$ref": "#/missing"}}
    ds = dataset({"id": "a", "checks": [check]}, defaults={"trials": 1})
    summary = summarize(db, run(db, llm, ds, ["{}"]))
    assert summary.cases[0].verdict == "error"
    assert "broken JSON Schema" in summary.failures[0].error


def test_fatal_error_stops_the_run_and_unrun_cases_still_show(db, llm):
    ds = dataset({"id": "a", "trials": 1}, {"id": "b"})
    summary = summarize(db, run(db, llm, ds, ["ok", Reply("no such model", 404)]))
    assert (summary.status, len(llm.requests)) == ("failed", 2)
    assert "no such model" in summary.error
    assert [c.verdict for c in summary.cases] == ["pass", "error"]


def test_harness_crash_is_recorded_and_raised(db, llm, monkeypatch):
    def boom(*_):
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(runner, "grade", boom)
    llm.replies = [say("ok")]
    planned = plan(db, llm, dataset({"id": "a"}))
    with pytest.raises(ExceptionGroup):
        asyncio.run(runner.execute(db, planned))
    assert db.get_run(planned.id)["error"] == "ZeroDivisionError: bug"


def test_cancelled_run_is_marked_interrupted(db, llm):
    llm.replies = [say("ok"), say("ok", delay_s=0.3)]
    planned = plan(db, llm, dataset({"id": "a"}))

    async def go():
        first_done = asyncio.Event()
        task = asyncio.create_task(
            runner.execute(db, planned, on_result=lambda *_: first_done.set())
        )
        await first_done.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert db.get_run(planned.id)["status"] == "interrupted"
    assert len(db.get_results(planned.id)) == 1


def test_concurrency_runs_each_trial_once(db, llm):
    ds = dataset({"id": "a"}, {"id": "b"}, defaults={"trials": 5})
    run_id = run(db, llm, ds, ["ok"] * 10, concurrency=4)
    assert summarize(db, run_id).cases_passed == 2
    assert len(llm.requests) == 10


def test_trials_option_replaces_case_trials(db, llm):
    ds = dataset({"id": "a", "trials": 9})
    assert summarize(db, run(db, llm, ds, ["ok"], trials=1)).cases[0].trials == 1


def test_missing_key_creates_no_run(db, llm, monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    ds = dataset({"id": "a"})
    suite = db.save_suite(ds)
    endpoint = Endpoint(base_url=llm.base_url, model="m", api_key_env="NOPE")
    with pytest.raises(ClientError):
        runner.plan_dataset_run(db, suite.id, ds, endpoint, RunOptions())
    assert db.list_runs() == []


def test_stale_runs_are_recovered_but_live_ones_are_not(db, llm):
    planned = plan(db, llm, dataset({"id": "a"}))
    assert db.recover_stale_runs() == 0
    assert db.recover_stale_runs(max_age_s=-1) == 1
    assert db.get_run(planned.id)["status"] == "interrupted"
    # A run that was only asleep can still finish properly.
    db.finish_run(planned.id, "completed")
    assert db.recover_stale_runs(max_age_s=-1) == 0


def test_diff_buckets(db, llm):
    ids = ("same", "worse", "better", "wobbly", "edited", "gone")
    settings = {"trials": 2, "pass_threshold": 0.5}
    first = dataset(*({"id": i} for i in ids), defaults=settings)
    base = run(db, llm, first, ["ok", "ok"] * 2 + ["no", "no"] + ["ok", "ok"] * 3)
    cases = [{"id": i} for i in ids[:4]]
    new_check = [{"type": "contains", "value": "k"}]
    cases += [{"id": "edited", "checks": new_check}, {"id": "fresh"}]
    second = dataset(*cases, defaults=settings)
    replies = ["ok", "ok", "no", "no", "ok", "ok", "ok", "no"] + ["ok"] * 4
    target = run(db, llm, second, replies)
    result = diff(db, base, target)
    buckets = {
        name: [change.case_id for change in getattr(result, name)]
        for name in ("regressed", "improved", "shifted", "unchanged")
    }
    assert buckets == {
        "regressed": ["worse"],
        "improved": ["better"],
        "shifted": ["wobbly"],
        "unchanged": ["same"],
    }
    assert {c.case_id: c.reason for c in result.not_comparable} == {
        "edited": "checks edited",
        "gone": "removed",
        "fresh": "added",
    }


TOOL = {"type": "function", "function": {"name": "t"}}


@pytest.mark.parametrize(
    ("new", "edited"),
    [
        ({"prompt": "new"}, ["prompt"]),
        ({"tools": [TOOL]}, ["tools"]),
        ({"prompt": "new", "system": "s"}, ["prompt", "system"]),
        ({"trials": 3}, []),  # settings are not part of the question
    ],
)
def test_prompt_edits_are_compared_and_labelled(db, llm, new, edited):
    base = run(db, llm, dataset({"id": "a"}), ["no"] * 3)
    target = run(db, llm, dataset({"id": "a"} | new), ["ok"] * 3)
    result = diff(db, base, target)
    assert result.not_comparable == []
    assert result.improved[0].edited == edited


def test_shared_system_prompt_edit_is_labelled(db, llm):
    base = run(db, llm, dataset({"id": "a"}, system="x"), ["ok"] * 3)
    target = run(db, llm, dataset({"id": "a"}, system="y"), ["ok"] * 3)
    assert diff(db, base, target).unchanged[0].edited == ["system"]


def test_prompt_and_check_edit_together_is_not_comparable(db, llm):
    base = run(db, llm, dataset({"id": "a"}), ["ok"] * 3)
    both = {"id": "a", "prompt": "new", "checks": [{"type": "valid_json"}]}
    target = run(db, llm, dataset(both), ["1"] * 3)
    change = diff(db, base, target).not_comparable[0]
    assert (change.reason, change.edited) == ("checks edited", ["prompt", "checks"])


@pytest.mark.parametrize(("trials", "conclusive"), [(3, False), (5, True)])
def test_diff_says_when_a_change_could_be_luck(db, llm, trials, conclusive):
    ds = dataset({"id": "a"})
    base = run(db, llm, ds, ["ok"] * trials, trials=trials)
    target = run(db, llm, ds, ["no"] * trials, trials=trials)
    assert diff(db, base, target).regressed[0].conclusive is conclusive


def test_diff_with_errors_is_not_a_regression(db, llm):
    ds = dataset({"id": "a"})
    base = run(db, llm, ds, ["ok"] * 3)
    target = run(db, llm, ds, [Reply("x", 500)] * 3)
    result = diff(db, base, target)
    assert (result.regressed, result.not_comparable[0].reason) == ([], "error")


def test_diff_refusals(db, llm):
    one = run(db, llm, dataset({"id": "a"}), ["ok"] * 3)
    other = run(db, llm, dataset({"id": "a"}, name="other"), ["ok"] * 3)
    with pytest.raises(NotComparable, match="different suites"):
        diff(db, one, other)
    with pytest.raises(NotComparable, match="still queued"):
        diff(db, one, plan(db, llm, dataset({"id": "a"})).id)
    with pytest.raises(RunNotFound):
        diff(db, one, "missing")


@pytest.mark.parametrize(
    ("passed", "total", "low", "high"),
    [(3, 3, 0.44, 1.0), (10, 10, 0.72, 1.0), (0, 3, 0.0, 0.56), (2, 3, 0.21, 0.94)],
)
def test_pass_range(passed, total, low, high):
    result = pass_range(passed, total)
    assert (round(result.low, 2), round(result.high, 2)) == (low, high)
