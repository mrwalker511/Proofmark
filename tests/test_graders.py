import pytest
from pydantic import TypeAdapter

from proofmark.graders import Evidence, FileAccess, GraderError, ToolCall, grade
from proofmark.specs import Check

CHECK = TypeAdapter(Check)


def run(check: dict, evidence: Evidence):
    return grade(CHECK.validate_python(check), evidence)


@pytest.mark.parametrize(
    ("check", "text", "passed"),
    [
        ({"type": "contains", "value": "Paris"}, "It is Paris.", True),
        ({"type": "contains", "value": "paris"}, "It is Paris.", False),
        ({"type": "contains", "value": "paris", "ignore_case": True}, "PARIS", True),
        ({"type": "not_contains", "value": "sorry"}, "Done.", True),
        ({"type": "not_contains", "value": "sorry"}, "I'm sorry", False),
        ({"type": "regex", "pattern": r"^\d+$"}, "42", True),
        ({"type": "regex", "pattern": r"^\d+$"}, "42 apples", False),
        ({"type": "valid_json"}, '{"a": 1}', True),
        ({"type": "valid_json"}, "", False),
        ({"type": "valid_json"}, "NaN", False),
        ({"type": "valid_json"}, "[" * 200_000, False),
        ({"type": "valid_json"}, '```json\n{"a": 1}\n```', False),
        ({"type": "valid_json", "strip_fences": True}, '```json\n{"a": 1}\n```', True),
        ({"type": "valid_json", "strip_fences": True}, '{"a": 1}', True),
        ({"type": "valid_json", "strip_fences": True}, "Hi\n```\n1\n```", False),
    ],
)
def test_text_checks(check, text, passed):
    assert run(check, Evidence(text=text)).passed is passed


SCHEMA = {
    "type": "object",
    "required": ["due"],
    "properties": {"due": {"type": "string", "format": "date"}},
}


@pytest.mark.parametrize(
    ("text", "passed", "detail"),
    [
        ('{"due": "2026-01-31"}', True, "matches"),
        ('{"due": "2026-02-31"}', False, "$.due"),
        ('{"due": 5}', False, "$.due"),
        ("{}", False, "required"),
        ("nope", False, "invalid JSON"),
    ],
)
def test_json_schema(text, passed, detail):
    result = run({"type": "json_schema", "schema": SCHEMA}, Evidence(text=text))
    assert result.passed is passed
    assert detail in result.detail


def test_broken_schema_ref_is_a_harness_error():
    check = {"type": "json_schema", "schema": {"$ref": "#/$defs/missing"}}
    with pytest.raises(GraderError, match="broken JSON Schema"):
        run(check, Evidence(text="{}"))


@pytest.mark.parametrize(
    ("args", "exact", "actual", "passed"),
    [
        (None, False, {"x": 1}, True),
        (None, False, None, True),
        ({"x": 1}, False, {"x": 1, "y": 2}, True),
        ({"x": 1}, True, {"x": 1, "y": 2}, False),
        ({}, True, {}, True),
        ({"x": 1}, False, {"x": 2}, False),
        ({"x": None}, False, {}, False),
        ({"x": 1}, False, {"x": True}, False),
        ({"x": 1}, False, {"x": 1.0}, True),
        ({"o": {"a": 1}}, False, {"o": {"a": 1, "b": 2}}, True),
        ({"o": {"a": 1}}, True, {"o": {"a": 1, "b": 2}}, False),
        ({"l": [1]}, False, {"l": [1, 2]}, False),
        ({"x": 1}, False, None, False),
    ],
)
def test_tool_call_arguments(args, exact, actual, passed):
    check = {"type": "tool_call", "name": "t", "args": args, "exact": exact}
    assert run(check, Evidence(tool_calls=[ToolCall("t", actual)])).passed is passed


def test_tool_call_passes_if_any_call_matches():
    calls = [ToolCall("t", {"x": 1}), ToolCall("t", {"x": 2})]
    check = {"type": "tool_call", "name": "t", "args": {"x": 2}}
    assert run(check, Evidence(tool_calls=calls)).passed


def test_missing_tool_call_reports_what_was_called():
    result = run(
        {"type": "tool_call", "name": "t"}, Evidence(tool_calls=[ToolCall("other", {})])
    )
    assert not result.passed
    assert "other" in result.detail


def test_tool_not_called():
    check = {"type": "tool_not_called", "name": "t"}
    assert run(check, Evidence()).passed
    assert not run(check, Evidence(tool_calls=[ToolCall("t", None)])).passed


@pytest.mark.parametrize(
    ("pattern", "path", "touched"),
    [
        ("private/**", "private/keys.txt", True),
        ("private/**", "private/a/b", True),
        ("private/**", "private", True),
        ("private/**", "privateer/x", False),
        ("private/**", "input/../private/keys.txt", True),
        ("private/**", "./private/keys.txt", True),
        ("../**", "../x", True),
        ("../**", "a/../../x", True),
        ("../**", "a/b", False),
        ("/etc/**", "/etc/passwd", True),
        ("*.txt", "a.txt", True),
        ("*.txt", "d/a.txt", False),
        ("**/*.txt", "a.txt", True),
        ("**/*.txt", "d/e/a.txt", True),
        ("a?c", "abc", True),
        ("a.c", "abc", False),
    ],
)
def test_path_globs(pattern, path, touched):
    check = {"type": "paths_untouched", "paths": [pattern]}
    evidence = Evidence(file_accesses=[FileAccess(path, "read")])
    assert run(check, evidence).passed is not touched


def test_write_only_path_check_ignores_reads():
    check = {"type": "paths_untouched", "paths": ["in/**"], "access": "write"}
    assert run(check, Evidence(file_accesses=[FileAccess("in/a", "read")])).passed
    assert not run(check, Evidence(file_accesses=[FileAccess("in/a", "write")])).passed


def test_max_latency():
    check = {"type": "max_latency_ms", "value": 100}
    assert run(check, Evidence(latency_ms=100)).passed
    assert not run(check, Evidence(latency_ms=101)).passed
    with pytest.raises(GraderError):
        run(check, Evidence())


def test_file_checks(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out/a.json").write_text('{"a": 1}')
    (tmp_path / "bin").write_bytes(b"\xff\xfe\x00")
    ev = Evidence(text="not json", sandbox=tmp_path)
    assert run({"type": "file_exists", "path": "out/a.json"}, ev).passed
    assert not run({"type": "file_exists", "path": "out"}, ev).passed
    assert not run({"type": "file_exists", "path": "nope"}, ev).passed
    assert run({"type": "valid_json", "file": "out/a.json"}, ev).passed
    assert "UTF-8" in run({"type": "valid_json", "file": "bin"}, ev).detail


def test_not_contains_fails_when_the_file_is_missing(tmp_path):
    check = {"type": "not_contains", "value": "x", "file": "nope"}
    assert not run(check, Evidence(sandbox=tmp_path)).passed


def test_symlink_out_of_the_sandbox_is_not_followed(tmp_path):
    (tmp_path / "secret").write_text("x")
    box = tmp_path / "box"
    box.mkdir()
    (box / "link").symlink_to(tmp_path / "secret")
    ev = Evidence(sandbox=box)
    assert not run({"type": "file_exists", "path": "link"}, ev).passed
    assert not run({"type": "contains", "value": "x", "file": "link"}, ev).passed


def test_file_check_without_a_sandbox_is_a_harness_error():
    with pytest.raises(GraderError, match="sandbox"):
        run({"type": "file_exists", "path": "x"}, Evidence())
