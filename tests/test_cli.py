"""The CLI is how a user inspects a constraint before trusting a model to it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

typer_testing = pytest.importorskip("typer.testing")
from stencil.cli import app  # noqa: E402

runner = typer_testing.CliRunner()

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"enum": ["positive", "negative"]},
        "confidence": {"type": "number"},
    },
    "required": ["label", "confidence"],
}


@pytest.fixture
def schema_file(tmp_path: Path) -> Path:
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(SCHEMA), encoding="utf-8")
    return path


def test_compile_reports_the_shape_of_the_automaton(schema_file: Path) -> None:
    result = runner.invoke(app, ["compile", str(schema_file)])
    assert result.exit_code == 0
    assert "DFA states" in result.output
    assert "shortest output" in result.output


def test_check_pinpoints_the_byte_that_failed(schema_file: Path) -> None:
    """The output that makes a schema debuggable rather than mysterious."""
    result = runner.invoke(app, ["check", str(schema_file), '{"label":"maybe"}'])
    assert result.exit_code == 1
    assert "rejected at byte 10" in result.output
    assert "'n' 'p'" in result.output, "it should name the enum's first letters"


def test_check_distinguishes_incomplete_from_wrong(schema_file: Path) -> None:
    """A valid prefix is not an error, and must not be reported as one."""
    result = runner.invoke(app, ["check", str(schema_file), '{"label":"pos'])
    assert result.exit_code == 1
    assert "incomplete" in result.output
    assert "rejected" not in result.output


def test_check_accepts_a_complete_output(schema_file: Path) -> None:
    result = runner.invoke(app, ["check", str(schema_file), '{"label":"positive","confidence":1}'])
    assert result.exit_code == 0
    assert "match" in result.output


def test_explain_says_what_may_come_next(schema_file: Path) -> None:
    result = runner.invoke(app, ["explain", str(schema_file), '{"label":"'])
    assert result.exit_code == 0
    assert "next byte must be" in result.output
    assert "may stop here:     no" in result.output


def test_a_schema_that_cannot_compile_fails_with_the_reason(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"type": "integer", "minimum": 18}), encoding="utf-8")
    result = runner.invoke(app, ["compile", str(path)])
    assert result.exit_code == 2
    assert "no arithmetic" in result.output


def test_regex_mode_takes_the_pattern_directly() -> None:
    result = runner.invoke(app, ["check", r"[a-z]+-[0-9]{4}", "abc-1234", "--regex"])
    assert result.exit_code == 0
