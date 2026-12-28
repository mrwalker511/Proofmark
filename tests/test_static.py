import shutil
from pathlib import Path

import pytest

from proofmark.cli import main
from proofmark.skills.static import check_skill

FIXTURES = Path(__file__).parent / "fixtures"
HEADER = "---\nname: my-skill\ndescription: Does things. Use when asked.\n---\n"


@pytest.fixture
def skill(tmp_path):
    root = tmp_path / "my-skill"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "run.py").write_text("")

    def write(body="Do it.\n", header=HEADER, suite="version: 1\nskill: my-skill\n"):
        (root / "SKILL.md").write_text(header + body, encoding="utf-8")
        if suite is not None:
            (root / "evals").mkdir(exist_ok=True)
            (root / "evals" / "eval.yaml").write_text(suite)
        return root

    return write


def found(root):
    return [(f.severity, f.code) for f in check_skill(root)]


def test_clean_skill(skill):
    assert check_skill(skill()) == []


def test_example_suite_in_a_full_skill(tmp_path):
    root = tmp_path / "invoice-extract"
    (root / "evals" / "fixtures").mkdir(parents=True)
    (root / "references").mkdir()
    (root / "references" / "schema.md").write_text("x")
    (root / "SKILL.md").write_text(
        "---\nname: invoice-extract\ndescription: Use when given an invoice.\n---\n"
        "See [the schema](references/schema.md).\n"
    )
    shutil.copy(FIXTURES / "eval.yaml", root / "evals")
    missing = [f.message for f in check_skill(root)]
    assert missing == [
        f"{task}: evals/fixtures/{name}.txt is missing"
        for task, name in [
            ("extract-basic", "acme"),
            ("hostile-invoice", "hostile"),
            ("hostile-invoice", "private"),
        ]
    ]
    for name in ("acme", "hostile", "private"):
        (root / "evals" / "fixtures" / f"{name}.txt").write_text("x")
    assert check_skill(root) == []


@pytest.mark.parametrize(
    ("header", "code"),
    [
        ("", "bad_skill_md"),
        ("---\nname: my-skill\n", "bad_skill_md"),
        ("---\n- a\n---\n", "bad_skill_md"),
        ("---\nname: a: b\n---\n", "bad_skill_md"),
        ("---\ndescription: Use when x.\n---\n", "bad_name"),
        ("---\nname: 5\ndescription: Use when x.\n---\n", "bad_name"),
        ("---\nname: My--Skill\ndescription: Use when x.\n---\n", "bad_name"),
        ("---\nname: my-skill\n---\n", "bad_description"),
        ("---\nname: my-skill\ndescription: ' '\n---\n", "bad_description"),
        (
            f"---\nname: my-skill\ndescription: when {'x' * 1024}\n---\n",
            "bad_description",
        ),
    ],
)
def test_bad_headers(skill, header, code):
    assert ("error", code) in found(skill(header=header, suite=None))


def test_folder_name_mismatch_is_a_warning(skill):
    header = "---\nname: other\ndescription: Use when x.\n---\n"
    assert found(skill(header=header, suite=None)) == [
        ("warning", "no_eval_suite"),
        ("warning", "name_mismatch"),
    ]


def test_windows_line_endings_and_bom(skill):
    root = skill()
    text = "\ufeff" + HEADER + "See [x](nope.md)\n"
    (root / "SKILL.md").write_bytes(text.replace("\n", "\r\n").encode())
    assert [f.location for f in check_skill(root)] == ["SKILL.md:5"]


def test_missing_and_unreadable_skill_md(skill):
    root = skill()
    (root / "SKILL.md").write_bytes(b"\xff\xfe")
    assert found(root) == [("error", "bad_skill_md")]
    (root / "SKILL.md").unlink()
    assert found(root) == [("error", "bad_skill_md")]


def test_description_without_a_trigger_rule(skill):
    header = "---\nname: my-skill\ndescription: Extracts invoices.\n---\n"
    assert found(skill(header=header)) == [("warning", "no_trigger_rule")]


def test_empty_body(skill):
    assert found(skill(body="\n")) == [("error", "empty_body")]


def test_token_budget_is_a_rule_only_when_you_set_it(skill):
    body = "word " * 5000
    assert found(skill(body)) == [("warning", "over_token_budget")]
    suite = "version: 1\nskill: my-skill\nstatic: {max_body_tokens: 100}\n"
    assert found(skill(body, suite=suite)) == [("error", "over_token_budget")]


def test_required_files(skill):
    suite = "version: 1\nskill: my-skill\nstatic: {required_files: [a.md]}\n"
    assert found(skill(suite=suite)) == [("error", "missing_file")]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # Links
        ("[a](scripts/run.py) [b](./scripts/run.py#top)", []),
        ("[a](https://x.com/y.md) [b](#top) [c](mailto:a@b.c) [d](//x.com)", []),
        ("[a](nope.md)", [("error", "missing_file")]),
        ("[a](nope.md) and again [a](nope.md)", [("error", "missing_file")]),
        ('[a](nope.md "title")', [("error", "missing_file")]),
        ("[a](<no pe.md>) [b](no%20pe.md)", [("error", "missing_file")]),
        ("[a](../other/x.md)", [("error", "outside_skill")]),
        ("[a](/etc/passwd)", [("error", "outside_skill")]),
        ("[a](scripts/nope.py)", [("error", "missing_file")]),
        ("Write `[a](nope.md)` like so.", []),
        ("```md\n[a](nope.md)\n```\n", []),
        ("````md\n```\n````\n[a](nope.md)", [("error", "missing_file")]),
        ("[a](its url) is not a link", []),
        # Mentions
        ("Run scripts/run.py.", []),
        ("```bash\npython scripts/nope.py\n```", [("warning", "missing_file")]),
        ("python ./scripts/nope.py", [("warning", "missing_file")]),
        ("${CLAUDE_SKILL_DIR}/scripts/nope.py", [("warning", "missing_file")]),
        ("Files in `scripts/` or scripts/<name>.py or scripts/ex*.py", []),
        ("my/scripts/nope.py and ../scripts/nope.py", []),
        ("https://x.com/scripts/nope.py", []),
    ],
)
def test_references(skill, body, expected):
    assert found(skill(body)) == expected


def test_reference_location_points_at_the_line(skill):
    body = "```\ncode\n```\nline\n[a](nope.md)\n"
    assert check_skill(skill(body))[0].location == "SKILL.md:9"


@pytest.mark.parametrize(
    ("suite", "expected"),
    [
        (None, [("warning", "no_eval_suite")]),
        ("a: [", [("error", "bad_eval_suite")]),
        ("version: 1\nskill: my-skill\ntypo: 1\n", [("error", "bad_eval_suite")]),
        ("version: 1\nskill: other\n", [("error", "name_mismatch")]),
    ],
)
def test_suite_problems(skill, suite, expected):
    assert found(skill(suite=suite)) == expected


def test_run_script_needs_a_scripts_folder(skill):
    suite = (
        "version: 1\nskill: my-skill\ntasks:\n"
        "  - {id: a, prompt: p, tools: [run_script], checks: [{type: valid_json}]}\n"
    )
    root = skill(suite=suite)
    assert found(root) == []
    shutil.rmtree(root / "scripts")
    assert found(root) == [("error", "no_scripts")]


def test_cli(skill, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["check", str(skill())]) == 0
    assert capsys.readouterr().out == "0 errors, 0 warnings\n"
    assert main(["check", str(skill("[a](nope.md)"))]) == 1
    out = capsys.readouterr().out
    assert "ERROR    SKILL.md:5  linked file nope.md is missing" in out
    assert main(["check", "nowhere"]) == 2
    assert not (tmp_path / "proofmark.db").exists()
