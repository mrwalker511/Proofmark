import time

import pytest
from fake_server import say
from fastapi.testclient import TestClient

from proofmark.api import create_app
from proofmark.db import Database

DATASET = {
    "name": "d",
    "defaults": {"trials": 1},
    "cases": [
        {"id": "a", "prompt": "hi", "checks": [{"type": "contains", "value": "ok"}]}
    ],
}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "p.db"


@pytest.fixture
def api(path):
    with TestClient(create_app(path), base_url="http://localhost") as client:
        yield client


def start(api, llm, **extra):
    body = {"dataset": "d", "base_url": llm.base_url, "model": "m", **extra}
    return api.post("/evals/run", json=body)


def wait(api, run_id):
    for _ in range(200):
        run = api.get(f"/evals/{run_id}").json()
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.01)
    pytest.fail("run did not finish")


def test_full_workflow(api, llm):
    assert api.post("/datasets", json=DATASET).json() == {"name": "d", "version": 1}
    # The second run waits for the first instead of competing with it.
    llm.replies = [say("ok", delay_s=0.05), say("bad")]
    responses = [start(api, llm), start(api, llm)]
    assert [r.status_code for r in responses] == [202, 202]
    base, target = (r.json()["run_id"] for r in responses)
    assert wait(api, base)["cases_passed"] == 1
    run = wait(api, target)
    assert run["failures"][0]["output_text"] == "bad"
    result = api.get("/evals/diff", params={"base": base, "target": target}).json()
    assert [c["case_id"] for c in result["regressed"]] == ["a"]


def test_error_responses(api, llm, monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    assert start(api, llm).status_code == 404
    api.post("/datasets", json=DATASET)
    assert start(api, llm, api_key_env="NOPE").status_code == 400
    assert start(api, llm, trials=0).status_code == 422
    assert start(api, llm, typo=1).status_code == 422
    assert api.get("/evals/missing").status_code == 404
    missing = {"base": "x", "target": "y"}
    assert api.get("/evals/diff", params=missing).status_code == 404
    assert api.post("/datasets", json=DATASET | {"cases": []}).status_code == 422


def test_diff_of_an_unfinished_run_conflicts(api, llm):
    api.post("/datasets", json=DATASET)
    llm.replies = [say("ok", delay_s=0.2)]
    run_id = start(api, llm).json()["run_id"]
    response = api.get("/evals/diff", params={"base": run_id, "target": run_id})
    assert response.status_code == 409
    wait(api, run_id)


def test_websites_cannot_drive_the_api(api):
    assert api.get("/evals/x", headers={"Host": "evil.example"}).status_code == 400
    # A cross-site form can only send simple content types such as text/plain.
    response = api.post(
        "/datasets", content="{}", headers={"Content-Type": "text/plain"}
    )
    assert response.status_code == 422


def test_shutdown_marks_the_run_interrupted(path, llm):
    llm.replies = [say("ok", delay_s=0.3)]
    with TestClient(create_app(path), base_url="http://localhost") as api:
        api.post("/datasets", json=DATASET)
        run_id = start(api, llm).json()["run_id"]
    with Database(path) as db:
        assert db.get_run(run_id)["status"] == "interrupted"
