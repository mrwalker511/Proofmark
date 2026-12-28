from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from proofmark.specs import Check, Dataset, Settings, SkillSuite

EXAMPLE = Path(__file__).parent / "fixtures" / "eval.yaml"
CHECK = TypeAdapter(Check)


def example() -> dict:
    return yaml.safe_load(EXAMPLE.read_text())


def dataset(**case) -> dict:
    base = {"id": "a", "prompt": "hi", "checks": [{"type": "contains", "value": "x"}]}
    return {"name": "d", "cases": [base | case]}


def test_example_suite_loads_and_round_trips():
    suite = SkillSuite.model_validate(example())
    assert suite.tasks[0].baseline is True
    assert suite.triggers.boundary[0].expect == "silent"
    assert SkillSuite.model_validate_json(suite.model_dump_json()) == suite


def test_case_overrides_only_what_it_sets():
    suite = SkillSuite.model_validate(example())
    basic, hostile = (t.settings(suite.defaults) for t in suite.tasks)
    assert basic == suite.defaults
    assert hostile == suite.defaults.model_copy(update={"trials": 5})


def test_zero_overrides_are_kept():
    ds = Dataset.model_validate(dataset(temperature=0, seed=0))
    settings = ds.cases[0].settings(Settings())
    assert (settings.temperature, settings.seed) == (0, 0)


def test_run_script_needs_no_extra_opt_in():
    data = example()
    data["tasks"][0]["tools"] = ["run_script"]
    assert SkillSuite.model_validate(data).tasks[0].tools == ["run_script"]


@pytest.mark.parametrize(
    "check",
    [
        {"type": "nope"},
        {"type": "contains", "value": ""},
        {"type": "contains", "value": "x", "ignorecase": True},  # typo
        {"type": "regex", "pattern": "("},
        {"type": "json_schema", "schema": {"type": "nope"}},
        {"type": "json_schema", "schema": {"$ref": "https://example.com/s.json"}},
        {"type": "file_exists", "path": "../x"},
        {"type": "file_exists", "path": "/etc/passwd"},
        {"type": "file_exists", "path": ""},
        {"type": "valid_json", "file": "a/../../x"},
        {"type": "tool_call", "name": "t", "exact": True},
        {"type": "paths_untouched", "paths": []},
        {"type": "max_latency_ms", "value": 0},
    ],
)
def test_bad_checks_are_rejected(check):
    with pytest.raises(ValidationError):
        CHECK.validate_python(check)


def _set_duplicate_id(d):
    d["tasks"][0]["id"] = "trig-direct"


def _set_distractor_clash(d):
    d["triggers"]["distractors"][0]["name"] = d["skill"]


def _set_process_only_baseline(d):
    d["tasks"][0]["checks"] = [{"type": "tool_not_called", "name": "x"}]


def _set_no_checks(d):
    d["tasks"][0]["checks"] = []


def _set_unknown_tool(d):
    d["tasks"][0]["tools"] = ["shell"]


def _set_missing_expect(d):
    del d["triggers"]["boundary"][0]["expect"]


def _set_escaping_fixture(d):
    d["tasks"][0]["fixtures"][0]["dest"] = "../out"


def _set_zero_trials(d):
    d["defaults"]["trials"] = 0


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set_duplicate_id, "duplicate case id"),
        (_set_distractor_clash, "distractor names"),
        (_set_process_only_baseline, "outcome check"),
        (_set_no_checks, "checks"),
        (_set_unknown_tool, "tools"),
        (_set_missing_expect, "expect"),
        (_set_escaping_fixture, "relative path"),
        (_set_zero_trials, "trials"),
    ],
)
def test_bad_suites_are_rejected(mutate, message):
    data = example()
    mutate(data)
    with pytest.raises(ValidationError, match=message):
        SkillSuite.model_validate(data)


@pytest.mark.parametrize(
    "check",
    [
        {"type": "file_exists", "path": "x"},
        {"type": "paths_untouched", "paths": ["x"]},
        {"type": "contains", "value": "x", "file": "x"},
    ],
)
def test_datasets_reject_file_checks(check):
    with pytest.raises(ValidationError, match="no sandbox"):
        Dataset.model_validate(dataset(checks=[check]))


def test_datasets_reject_duplicate_ids():
    data = dataset()
    data["cases"] *= 2
    with pytest.raises(ValidationError, match="duplicate case id"):
        Dataset.model_validate(data)
