"""The guide's examples must keep working as the formats change."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

from proofmark.specs import Check, Dataset

GUIDE = (Path(__file__).parents[1] / "docs" / "GUIDE.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("block", re.findall(r"```yaml\n(.*?)```", GUIDE, re.DOTALL))
def test_guide_datasets_are_valid(block):
    Dataset.model_validate(yaml.safe_load(block))


@pytest.mark.parametrize("check", re.findall(r"`(\{type: .*?\})` \|", GUIDE))
def test_guide_checks_are_valid(check):
    TypeAdapter(Check).validate_python(yaml.safe_load(check))
