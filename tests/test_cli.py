import json
from pathlib import Path

import pytest
import yaml
from fake_server import Reply, say

from proofmark.cli import main
from proofmark.specs import Dataset

EXAMPLE = Path(__file__).parents[1] / "examples" / "basic.yaml"


@pytest.fixture
def cli(tmp_path, llm, capsys):
    dataset = tmp_path / "d.yaml"
    check = {"type": "contains", "value": "ok"}
    case = {"id": "greet", "prompt": "hi", "trials": 2, "checks": [check]}
    dataset.write_text(yaml.safe_dump({"name": "d", "cases": [case]}))

    def call(*args):
        code = main(["--db", str(tmp_path / "p.db"), *map(str, args)])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    def run(*texts, extra=()):
        llm.replies = [say(t) if isinstance(t, str) else t for t in texts]
        return call("run", dataset, "--model", "m", "--base-url", llm.base_url, *extra)

    call.run = run
    call.dataset = dataset
    return call


def test_run_show_diff_and_list(cli):
    code, out, err = cli.run("ok", "ok", extra=["--json"])
    base = json.loads(out)["run_id"]
    assert code == 0
    assert "[2/2] greet, trial 2: passed" in err

    code, out, _ = cli.run("ok", "bad")
    assert code == 1
    assert "FAIL  greet  1/2 passed" in out
    assert "FLAKY" in out
    assert "output: 'bad'" in out
    target = out.split()[1].rstrip(":")

    assert cli("show", target)[0] == 1
    code, out, _ = cli("diff", base, target)
    assert code == 1
    assert "REGRESSED  greet  2/2 -> 1/2  (could be luck" in out
    code, out, _ = cli("diff", target, base, "--json")
    assert (code, len(json.loads(out)["improved"])) == (0, 1)

    code, out, _ = cli("runs")
    assert [line.split()[0] for line in out.splitlines()] == [target, base]


def test_diff_labels_prompt_edits(cli):
    cli.run("bad", "bad")
    cli.dataset.write_text(cli.dataset.read_text().replace("prompt: hi", "prompt: yo"))
    cli.run("ok", "ok")
    cli.run("ok", "ok")
    third, second, first = (x.split()[0] for x in cli("runs")[1].splitlines())
    code, out, _ = cli("diff", first, second)
    assert code == 0
    assert "IMPROVED  greet  0/2 -> 2/2  [prompt edited]" in out
    code, out, _ = cli("diff", second, third)
    assert "greet" not in out
    assert "Unchanged: 1" in out


def test_harness_errors_exit_2(cli, tmp_path):
    code, out, _ = cli.run("ok", Reply("oops", 500))
    assert code == 2
    assert "1 of 2 trials not graded" in out
    code, out, _ = cli.run(Reply("bad key", 401))
    assert code == 2
    assert "Error: HTTP 401: bad key" in out
    assert cli("show", "missing")[0] == 2
    assert cli("diff", "x", "y")[0] == 2
    assert cli("run", tmp_path / "nope.yaml", "--model", "m")[0] == 2
    (tmp_path / "bad.yaml").write_text("a: [")
    assert cli("run", tmp_path / "bad.yaml", "--model", "m")[0] == 2
    (tmp_path / "bad.yaml").write_text("name: d")
    code, _, err = cli("run", tmp_path / "bad.yaml", "--model", "m")
    assert code == 2
    assert "cases" in err


def test_example_dataset_is_valid():
    Dataset.model_validate(yaml.safe_load(EXAMPLE.read_text()))
