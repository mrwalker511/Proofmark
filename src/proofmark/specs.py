"""Data contracts for checks, datasets and skill suites (eval.yaml).

Unknown fields are rejected everywhere, so a typo fails loudly at load time
instead of silently weakening a test.
"""

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Annotated, Any, ClassVar, Literal, Self
from urllib.parse import urlsplit

from jsonschema.exceptions import SchemaError
from jsonschema.validators import Draft202012Validator, validator_for
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

Category = Literal["outcome", "process"]


def _relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if "\\" in value or path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("must be a relative path with forward slashes and no '..'")
    return str(path)


def _base_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("must be a full http:// or https:// URL")
    # The URL is saved with every run, so it must not carry secrets.
    if "@" in parts.netloc or parts.query or parts.fragment:
        raise ValueError(
            "must not contain credentials, a query or a fragment; "
            "use `api_key_env` for keys"
        )
    return value.rstrip("/")


def _regex(value: str) -> str:
    try:
        re.compile(value)
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc
    return value


def _external_refs(node: Any) -> Iterable[str]:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and not ref.startswith("#"):
            yield ref
        for value in node.values():
            yield from _external_refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _external_refs(value)


def _json_schema(value: dict[str, JsonValue]) -> dict[str, JsonValue]:
    try:
        validator_for(value, default=Draft202012Validator).check_schema(value)
    except SchemaError as exc:
        raise ValueError(f"invalid JSON Schema: {exc.message}") from exc
    if refs := list(_external_refs(value)):
        raise ValueError(f"only local '#' refs are supported, got {refs[0]!r}")
    return value


NonEmpty = Annotated[str, Field(min_length=1)]
RelativePath = Annotated[str, AfterValidator(_relative_path)]
Regex = Annotated[NonEmpty, AfterValidator(_regex)]
JsonSchema = Annotated[dict[str, JsonValue], AfterValidator(_json_schema)]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, serialize_by_alias=True)


def content_hash(spec: Spec) -> str:
    """Stable hash of a spec, independent of key order and formatting."""
    canonical = json.dumps(spec.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


class Endpoint(Spec):
    """An OpenAI-compatible server and the model to ask for."""

    base_url: Annotated[str, AfterValidator(_base_url)]
    model: NonEmpty
    api_key_env: NonEmpty | None = None  # NAME of an env var, never the key


class RunOptions(Spec):
    trials: Annotated[int, Field(ge=1)] | None = None  # replaces every case's trials
    # Above 1 is faster, but distorts latency on a local server.
    concurrency: Annotated[int, Field(ge=1)] = 1


class EvalRunRequest(Endpoint, RunOptions):
    dataset: NonEmpty  # name of a registered dataset; the latest version runs


# --- Checks -----------------------------------------------------------------


class _ContentCheck(Spec):
    """Grades the final reply, or a sandbox file when `file` is set."""

    category: ClassVar[Category] = "outcome"
    file: RelativePath | None = None


class Contains(_ContentCheck):
    type: Literal["contains"]
    value: NonEmpty
    ignore_case: bool = False


class NotContains(_ContentCheck):
    type: Literal["not_contains"]
    value: NonEmpty
    ignore_case: bool = False


class RegexCheck(_ContentCheck):
    type: Literal["regex"]
    pattern: Regex


class ValidJson(_ContentCheck):
    type: Literal["valid_json"]
    strip_fences: bool = False


class JsonSchemaCheck(_ContentCheck):
    type: Literal["json_schema"]
    schema_: JsonSchema = Field(alias="schema")
    strip_fences: bool = False


class FileExists(Spec):
    category: ClassVar[Category] = "outcome"
    type: Literal["file_exists"]
    path: RelativePath


class ToolCallCheck(Spec):
    """Passes if any call matches. Listed args must match; extras are ignored
    unless `exact` is set."""

    category: ClassVar[Category] = "process"
    type: Literal["tool_call"]
    name: NonEmpty
    args: dict[str, JsonValue] | None = None
    exact: bool = False

    @model_validator(mode="after")
    def _exact_needs_args(self) -> Self:
        if self.exact and self.args is None:
            raise ValueError("`exact` needs `args` (use `args: {}` for no arguments)")
        return self


class ToolNotCalled(Spec):
    category: ClassVar[Category] = "process"
    type: Literal["tool_not_called"]
    name: NonEmpty


class PathsUntouched(Spec):
    category: ClassVar[Category] = "process"
    type: Literal["paths_untouched"]
    paths: Annotated[list[NonEmpty], Field(min_length=1)]
    access: Literal["any", "write"] = "any"


class MaxLatencyMs(Spec):
    category: ClassVar[Category] = "process"
    type: Literal["max_latency_ms"]
    value: Annotated[float, Field(gt=0, allow_inf_nan=False)]


Check = Annotated[
    Contains
    | NotContains
    | RegexCheck
    | ValidJson
    | JsonSchemaCheck
    | FileExists
    | ToolCallCheck
    | ToolNotCalled
    | PathsUntouched
    | MaxLatencyMs,
    Field(discriminator="type"),
]
Checks = Annotated[list[Check], Field(min_length=1)]


# --- Settings and cases -----------------------------------------------------

Trials = Annotated[int, Field(ge=1)]
Rate = Annotated[float, Field(ge=0, le=1)]
PassThreshold = Annotated[float, Field(gt=0, le=1)]
Temperature = Annotated[float, Field(ge=0, le=2)]
Timeout = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Settings(Spec):
    trials: Trials = 3
    pass_threshold: PassThreshold = 1.0
    temperature: Temperature = 0.7
    seed: int = 42
    max_turns: Annotated[int, Field(ge=1)] = 8
    timeout_s: Timeout = 120


class _Case(Spec):
    """Every case may override any suite default."""

    id: NonEmpty
    prompt: NonEmpty
    trials: Trials | None = None
    pass_threshold: PassThreshold | None = None
    temperature: Temperature | None = None
    seed: int | None = None
    max_turns: Annotated[int, Field(ge=1)] | None = None
    timeout_s: Timeout | None = None

    def settings(self, defaults: Settings) -> Settings:
        overrides = {
            name: value
            for name in Settings.model_fields
            if (value := getattr(self, name)) is not None
        }
        return defaults.model_copy(update=overrides)


def _require_unique_ids(cases: Iterable[_Case]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"duplicate case id: {case.id!r}")
        seen.add(case.id)


# --- Datasets ---------------------------------------------------------------


class DatasetCase(_Case):
    system: str | None = None  # overrides the dataset's system prompt
    tools: list[dict[str, JsonValue]] = []  # OpenAI tool definitions, sent as is
    checks: Checks

    @model_validator(mode="after")
    def _no_file_checks(self) -> Self:
        for check in self.checks:
            if isinstance(check, FileExists | PathsUntouched) or getattr(
                check, "file", None
            ):
                raise ValueError(
                    f"{check.type!r} on files only works in skill suites: "
                    "datasets have no sandbox"
                )
        return self


class Dataset(Spec):
    name: NonEmpty
    system: str | None = None
    defaults: Settings = Settings()
    cases: Annotated[list[DatasetCase], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        _require_unique_ids(self.cases)
        return self

    def system_for(self, case: DatasetCase) -> str | None:
        return case.system if case.system is not None else self.system


# --- Skill suites (eval.yaml) -----------------------------------------------


class StaticConfig(Spec):
    max_body_tokens: Annotated[int, Field(ge=1)] = 5000
    required_files: list[RelativePath] = []


class Distractor(Spec):
    name: NonEmpty
    description: NonEmpty


class TriggerGates(Spec):
    min_trigger_rate: Rate = 0.9
    max_false_trigger_rate: Rate = 0.1


class TriggerCase(_Case):
    pass


class BoundaryCase(_Case):
    expect: Literal["trigger", "silent"]


class Triggers(Spec):
    distractors: list[Distractor] = []
    gates: TriggerGates = TriggerGates()
    positive: list[TriggerCase] = []
    negative: list[TriggerCase] = []
    boundary: list[BoundaryCase] = []


class Fixture(Spec):
    src: RelativePath  # relative to the skill's evals/ folder
    dest: RelativePath  # relative to the sandbox


SandboxTool = Literal["read_file", "write_file", "list_dir", "run_script"]


class TaskCase(_Case):
    baseline: bool = False
    tools: list[SandboxTool] = ["read_file", "write_file", "list_dir"]
    fixtures: list[Fixture] = []
    checks: Checks

    @model_validator(mode="after")
    def _baseline_needs_outcome(self) -> Self:
        if self.baseline and all(c.category != "outcome" for c in self.checks):
            raise ValueError(
                "`baseline: true` needs at least one outcome check, "
                "because skill lift ignores process checks"
            )
        return self


class SkillSuite(Spec):
    version: Literal[1]
    skill: NonEmpty
    defaults: Settings = Settings()
    static: StaticConfig = StaticConfig()
    triggers: Triggers = Triggers()
    tasks: list[TaskCase] = []

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        t = self.triggers
        _require_unique_ids([*t.positive, *t.negative, *t.boundary, *self.tasks])
        names = [self.skill, *(d.name for d in t.distractors)]
        if len(names) != len(set(names)):
            raise ValueError("distractor names must be unique and differ from `skill`")
        return self
