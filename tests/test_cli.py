from __future__ import annotations

import os

import pytest
from typer.testing import CliRunner

from interfaces.cli.main import app

runner = CliRunner()


def test_cli_help():
    """Root app should show help without error."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "iteria" in result.output.lower() or "usage" in result.output.lower()


def test_inspect_command(monkeypatch):
    """inspect should display config table without crashing."""
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-test")
    result = runner.invoke(app, ["inspect"])
    assert result.exit_code == 0
    # Should show some known config keys
    assert "Embedding" in result.output or "embedding" in result.output.lower()


def test_ask_command_no_docs(monkeypatch):
    """ask with a simple query should complete without crashing (may return empty answer)."""
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-test")
    # Use non-Chroma, non-LLM, non-Gemini fallback mode to avoid network calls in tests
    monkeypatch.setenv("ITERIA_USE_CHROMA_RETRIEVER", "false")
    monkeypatch.setenv("ITERIA_USE_LLM_GENERATOR", "false")
    monkeypatch.setenv("ITERIA_CRITIC_ALWAYS_APPROVE", "true")
    monkeypatch.setenv("ITERIA_EMBEDDING_PROVIDER", "local")
    result = runner.invoke(app, ["ask", "What is AI?"])
    assert result.exit_code == 0
