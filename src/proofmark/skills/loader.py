"""Reads a skill folder: SKILL.md and its evals/eval.yaml."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from proofmark.specs import SkillSuite

SKILL_FILE = "SKILL.md"
EVALS_DIR = "evals"  # never shown to the model: it holds the answers
SUITE_FILE = f"{EVALS_DIR}/eval.yaml"

_FRONTMATTER = re.compile(
    r"---[ \t]*\n(.*?)^---[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE
)


class SkillFormatError(ValueError):
    """SKILL.md cannot be read at all."""


@dataclass(frozen=True)
class Skill:
    path: Path
    text: str  # the whole file, with \n line endings
    meta: dict[str, Any]  # the YAML header, not yet validated
    body_start: int  # where the instructions begin in `text`

    @property
    def body(self) -> str:
        return self.text[self.body_start :]


def load_skill(path: Path) -> Skill:
    path = path.resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"{path} is not a folder")
    try:
        # Reading as text also turns Windows line endings into \n.
        text = (path / SKILL_FILE).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise SkillFormatError(f"no {SKILL_FILE} in {path}") from None
    except UnicodeDecodeError as exc:
        raise SkillFormatError(f"{SKILL_FILE} is not UTF-8 text") from exc
    header = _FRONTMATTER.match(text)
    if header is None:
        raise SkillFormatError(
            "the file must start with a YAML header between two '---' lines"
        )
    try:
        meta = yaml.safe_load(header.group(1))
    except yaml.YAMLError as exc:
        raise SkillFormatError(
            f"the header is not valid YAML; text containing ': ' needs quotes ({exc})"
        ) from exc
    if not isinstance(meta, dict):
        raise SkillFormatError("the header must be a list of `key: value` lines")
    return Skill(path, text, meta, header.end())


def load_suite(skill_path: Path) -> SkillSuite:
    """Raises FileNotFoundError, YAMLError or ValidationError."""
    text = (skill_path / SUITE_FILE).read_text(encoding="utf-8")
    return SkillSuite.model_validate(yaml.safe_load(text))
