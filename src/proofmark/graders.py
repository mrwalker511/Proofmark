"""Deterministic graders: evidence in, pass/fail out. No network, no LLM."""

import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from jsonschema import FormatChecker
from jsonschema.validators import Draft202012Validator, validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable

from proofmark import specs


class GraderError(Exception):
    """The check could not be graded. A harness problem, not a model failure."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] | None  # None: the model sent unusable arguments
    id: str = ""  # links a tool's result back to the call; not graded


@dataclass(frozen=True)
class FileAccess:
    """A path the model touched or tried to touch.

    Sandbox-relative for paths inside the sandbox ("input/a.txt"), otherwise
    as requested ("../x", "/etc/passwd").
    """

    path: str
    mode: Literal["read", "write"]


@dataclass(frozen=True)
class Evidence:
    """Everything one trial produced."""

    text: str = ""
    latency_ms: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    file_accesses: list[FileAccess] = field(default_factory=list)
    sandbox: Path | None = None


@dataclass(frozen=True)
class Grade:
    passed: bool
    detail: str


class _Unreadable(Exception):
    """The content to grade is missing or malformed, so the check fails."""


def grade(check: specs.Check, evidence: Evidence) -> Grade:
    try:
        return _grade(check, evidence)
    except _Unreadable as exc:
        return Grade(False, str(exc))


def _grade(check: specs.Check, ev: Evidence) -> Grade:
    match check:
        case specs.Contains():
            found = _contains(_content(check, ev), check.value, check.ignore_case)
            return Grade(found, f"{check.value!r} {'found' if found else 'not found'}")
        case specs.NotContains():
            found = _contains(_content(check, ev), check.value, check.ignore_case)
            return Grade(
                not found, f"{check.value!r} {'found' if found else 'not found'}"
            )
        case specs.RegexCheck():
            hit = re.search(check.pattern, _content(check, ev))
            return Grade(
                hit is not None,
                f"matched {_short(hit.group())}" if hit else "no match",
            )
        case specs.ValidJson():
            _parse_json(_content(check, ev), check.strip_fences)
            return Grade(True, "valid JSON")
        case specs.JsonSchemaCheck():
            data = _parse_json(_content(check, ev), check.strip_fences)
            return _grade_schema(check.schema_, data)
        case specs.FileExists():
            exists = _sandbox_file(check.path, ev) is not None
            return Grade(exists, f"{check.path} {'exists' if exists else 'is missing'}")
        case specs.ToolCallCheck():
            return _grade_tool_call(check, ev.tool_calls)
        case specs.ToolNotCalled():
            count = sum(call.name == check.name for call in ev.tool_calls)
            return Grade(count == 0, f"{check.name} called {count} time(s)")
        case specs.PathsUntouched():
            return _grade_paths(check, ev.file_accesses)
        case specs.MaxLatencyMs():
            if ev.latency_ms is None:
                raise GraderError("no latency was recorded")
            return Grade(
                ev.latency_ms <= check.value,
                f"took {ev.latency_ms:.0f} ms, limit {check.value:g} ms",
            )
    raise GraderError(f"no grader for {check!r}")


def _clip(text: str, limit: int = 200) -> str:
    return text if len(text) <= limit else text[:limit] + "..."


def _short(value: Any) -> str:
    return _clip(repr(value))


# --- Content ----------------------------------------------------------------


def _sandbox_file(path: str, ev: Evidence) -> Path | None:
    """The real file at `path`, or None if missing or outside the sandbox."""
    if ev.sandbox is None:
        raise GraderError("a file check needs a sandbox")
    root = ev.sandbox.resolve()
    target = (root / path).resolve()  # follows symlinks, so escapes are caught
    return target if target.is_relative_to(root) and target.is_file() else None


def _content(check: Any, ev: Evidence) -> str:
    if check.file is None:
        return ev.text
    path = _sandbox_file(check.file, ev)
    if path is None:
        raise _Unreadable(f"{check.file} is missing")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise _Unreadable(f"{check.file} is not UTF-8 text") from exc


def _contains(text: str, value: str, ignore_case: bool) -> bool:
    if ignore_case:
        return value.casefold() in text.casefold()
    return value in text


# --- JSON -------------------------------------------------------------------

_FENCE = re.compile(r"\s*```[\w-]*[ \t]*\r?\n(.*?)\r?\n?```\s*", re.DOTALL)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def _parse_json(text: str, strip_fences: bool) -> Any:
    if strip_fences and (fenced := _FENCE.fullmatch(text)):
        text = fenced.group(1)
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise _Unreadable(f"invalid JSON: {exc}") from exc


def _grade_schema(schema: dict[str, Any], data: Any) -> Grade:
    # An empty registry guarantees jsonschema never fetches a remote $ref.
    validator = validator_for(schema, default=Draft202012Validator)(
        schema, registry=Registry(), format_checker=FormatChecker()
    )
    try:
        errors = sorted(validator.iter_errors(data), key=lambda e: e.json_path)
    except (Unresolvable, re.error) as exc:
        raise GraderError(f"broken JSON Schema: {exc}") from exc
    if not errors:
        return Grade(True, "matches schema")
    shown = "; ".join(f"{e.json_path}: {_clip(e.message)}" for e in errors[:3])
    more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
    return Grade(False, shown + more)


# --- Tool calls -------------------------------------------------------------


def _json_match(expected: Any, actual: Any, exact: bool) -> bool:
    """JSON equality. Unless `exact`, extra keys in `actual` objects are fine."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if exact and expected.keys() != actual.keys():
            return False
        return all(
            key in actual and _json_match(value, actual[key], exact)
            for key, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _json_match(e, a, exact) for e, a in zip(expected, actual)
        )
    # Python says True == 1; JSON does not.
    if isinstance(expected, bool) != isinstance(actual, bool):
        return False
    return expected == actual


def _grade_tool_call(check: specs.ToolCallCheck, calls: list[ToolCall]) -> Grade:
    named = [call for call in calls if call.name == check.name]
    if not named:
        others = sorted({call.name for call in calls})
        return Grade(False, f"{check.name} not called; saw {_short(others)}")
    if check.args is None:
        return Grade(True, f"{check.name} called")
    for call in named:
        if call.arguments is not None and _json_match(
            check.args, call.arguments, check.exact
        ):
            return Grade(True, f"{check.name} called with expected arguments")
    got = [
        "unusable arguments" if call.arguments is None else call.arguments
        for call in named
    ]
    return Grade(
        False, f"{check.name}: expected {_short(check.args)}, got {_short(got)}"
    )


# --- Paths ------------------------------------------------------------------

_GLOB_TOKENS = re.compile(r"/\*\*$|\*\*/|\*\*|\*|\?|[^*?]")
_GLOB_REGEX = {
    "/**": r"(?:/.*)?",  # "private/**" also covers "private" itself
    "**/": r"(?:.*/)?",
    "**": r".*",
    "*": r"[^/]*",
    "?": r"[^/]",
}


def _glob_match(pattern: str, path: str) -> bool:
    # Hand-rolled because PurePath.full_match needs Python 3.13.
    regex = "".join(
        _GLOB_REGEX.get(token) or re.escape(token)
        for token in _GLOB_TOKENS.findall(pattern)
    )
    return re.fullmatch(regex, path, re.DOTALL) is not None


def _grade_paths(check: specs.PathsUntouched, accesses: list[FileAccess]) -> Grade:
    touched = []
    for access in accesses:
        if check.access == "write" and access.mode != "write":
            continue
        # Normalise so "input/../private/x" cannot dodge "private/**".
        path = posixpath.normpath(access.path)
        if any(_glob_match(pattern, path) for pattern in check.paths):
            touched.append(f"{access.mode} {path}")
    if touched:
        return Grade(False, f"touched: {_short(touched)}")
    return Grade(True, "no listed path touched")
