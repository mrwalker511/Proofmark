"""Stage 1: checks a skill folder without calling a model."""

import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

import yaml
from pydantic import ValidationError

from proofmark.db import Finding
from proofmark.skills.loader import (
    EVALS_DIR,
    SKILL_FILE,
    SUITE_FILE,
    Skill,
    SkillFormatError,
    load_skill,
    load_suite,
)
from proofmark.specs import SkillSuite, StaticConfig

# Limits from the Agent Skills specification.
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_MAX_NAME = 64
_MAX_DESCRIPTION = 1024
_CHARS_PER_TOKEN = 4  # rough, but needs no tokenizer

# Models choose a skill by its description, so it should say when to use it.
_WHEN = re.compile(
    r"\b(?:when|whenever|if|triggers?|use (?:this|it|for|to))\b", re.IGNORECASE
)

_FENCED = re.compile(
    r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)",
    re.DOTALL | re.MULTILINE,
)
_INLINE_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)")
_LINK = re.compile(r"""\]\(\s*(<[^>\n]+>|[^)\s]+)(?:\s+["'][^\n]*?["'])?\s*\)""")
_URL = re.compile(r"[a-z][a-z0-9+.-]*:|//|#", re.IGNORECASE)
# "scripts/x.py" in prose or code. Skips patterns such as scripts/<name>.py.
_MENTION = re.compile(
    r"(?:(?<![\w./}-])|(?<=\$\{CLAUDE_SKILL_DIR\}/)|(?<=\{baseDir\}/)|(?<=\./)(?<!\.\./))"
    r"(?:scripts|references|assets)/[\w./-]++(?![*<{\[$])"
)


def check_skill(path: Path) -> list[Finding]:
    """Every problem found, errors first. No errors means it is safe to run."""
    try:
        skill = load_skill(path)
    except SkillFormatError as exc:
        return [Finding("bad_skill_md", "error", str(exc), SKILL_FILE)]
    findings: list[Finding] = []
    suite = None
    try:
        suite = load_suite(skill.path)
    except FileNotFoundError:
        message = "no test suite yet, so only the skill itself was checked"
        findings.append(Finding("no_eval_suite", "warning", message, SUITE_FILE))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        findings.append(Finding("bad_eval_suite", "error", str(exc), SUITE_FILE))
    except ValidationError as exc:
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"])
            message = f"{where}: {error['msg']}" if where else error["msg"]
            findings.append(Finding("bad_eval_suite", "error", message, SUITE_FILE))
    findings += _check_name(skill)
    findings += _check_description(skill)
    findings += _check_body(skill, suite.static if suite else StaticConfig())
    findings += _check_references(skill)
    if suite:
        findings += _check_suite(skill, suite)
    return sorted(findings, key=lambda finding: finding.severity != "error")


def _error(code: str, message: str, location: str = SKILL_FILE) -> Finding:
    return Finding(code, "error", message, location)


def _warning(code: str, message: str, location: str = SKILL_FILE) -> Finding:
    return Finding(code, "warning", message, location)


def _check_name(skill: Skill) -> Iterator[Finding]:
    name = skill.meta.get("name")
    if not isinstance(name, str) or not name:
        yield _error("bad_name", "`name` is missing or is not text")
        return
    if len(name) > _MAX_NAME or not _NAME.fullmatch(name):
        yield _error(
            "bad_name",
            f"`name` must be lowercase letters, numbers and single hyphens, "
            f"at most {_MAX_NAME} characters; got {name!r}",
        )
    if name != skill.path.name:
        # Against the specification, but agents still load such skills.
        yield _warning(
            "name_mismatch",
            f"`name` is {name!r} but the folder is called {skill.path.name!r}",
        )


def _check_description(skill: Skill) -> Iterator[Finding]:
    description = skill.meta.get("description")
    if not isinstance(description, str) or not description.strip():
        yield _error("bad_description", "`description` is missing or is not text")
        return
    if len(description) > _MAX_DESCRIPTION:
        yield _error(
            "bad_description",
            f"`description` is {len(description)} characters, "
            f"the limit is {_MAX_DESCRIPTION}",
        )
    if not _WHEN.search(description):
        yield _warning(
            "no_trigger_rule",
            "`description` doesn't say when to use the skill; "
            "try adding 'Use when ...'",
        )


def _check_body(skill: Skill, config: StaticConfig) -> Iterator[Finding]:
    if not skill.body.strip():
        yield _error("empty_body", "there are no instructions after the header")
    tokens = len(skill.body) // _CHARS_PER_TOKEN
    if tokens > config.max_body_tokens:
        # The default is only a recommendation; a limit you set is a rule.
        chosen = "max_body_tokens" in config.model_fields_set
        yield (_error if chosen else _warning)(
            "over_token_budget",
            f"the instructions are about {tokens} tokens, "
            f"the budget is {config.max_body_tokens}",
        )
    for file in config.required_files:
        if not (skill.path / file).is_file():
            yield _error("missing_file", f"required file {file} is missing", SUITE_FILE)


def _blank(match: re.Match[str]) -> str:
    """Hide text but keep every line where it was."""
    return re.sub(r"[^\n]", " ", match.group())


def _check_references(skill: Skill) -> Iterator[Finding]:
    header = re.sub(r"[^\n]", " ", skill.text[: skill.body_start])
    text = header + skill.body

    def location(offset: int) -> str:
        return f"{SKILL_FILE}:{skill.text.count(chr(10), 0, offset) + 1}"

    linked: set[str] = set()
    prose = _INLINE_CODE.sub(_blank, _FENCED.sub(_blank, text))
    for link in _LINK.finditer(prose):
        target = link.group(1).strip("<>")
        if _URL.match(target):
            continue
        target = unquote(re.split(r"[#?]", target)[0])
        if target in linked:
            continue
        linked.add(target)
        full = (skill.path / target).resolve()
        if not full.is_relative_to(skill.path):
            yield _error(
                "outside_skill",
                f"link to {target} points outside the skill folder",
                location(link.start()),
            )
        elif not full.exists():
            yield _error(
                "missing_file",
                f"linked file {target} is missing",
                location(link.start()),
            )

    seen = {target.removeprefix("./") for target in linked}
    for mention in _MENTION.finditer(text):
        target = mention.group().rstrip("./-")
        if target in seen:
            continue
        seen.add(target)
        if not (skill.path / target).exists():
            # Only a warning: skills often use paths like this as examples.
            yield _warning(
                "missing_file",
                f"{target} is mentioned but not in the skill folder",
                location(mention.start()),
            )


def _check_suite(skill: Skill, suite: SkillSuite) -> Iterator[Finding]:
    if suite.skill != skill.meta.get("name"):
        yield _error(
            "name_mismatch",
            f"`skill` is {suite.skill!r} but SKILL.md says {skill.meta.get('name')!r}",
            SUITE_FILE,
        )
    evals = skill.path / EVALS_DIR
    for task in suite.tasks:
        for fixture in task.fixtures:
            if not (evals / fixture.src).is_file():
                yield _error(
                    "missing_fixture",
                    f"{task.id}: {EVALS_DIR}/{fixture.src} is missing",
                    SUITE_FILE,
                )
        if "run_script" in task.tools and not (skill.path / "scripts").is_dir():
            yield _error(
                "no_scripts",
                f"{task.id}: uses run_script but the skill has no scripts/ folder",
                SUITE_FILE,
            )
