"""CLI smoke tests."""

from __future__ import annotations

from typer.testing import CliRunner

from csfm.cli import app


def test_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Cross-Sectional Factor Model" in result.stdout


def test_cli_info() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "russell3000" in result.stdout
