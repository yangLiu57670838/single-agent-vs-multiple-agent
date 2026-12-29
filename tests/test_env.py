"""Tests for loading OPENAI_API_KEY from a local .env file."""

from pathlib import Path

from src.utils.env import load_env


def test_load_env_reads_key_from_file(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('OPENAI_API_KEY="test-key"\n', encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    loaded = load_env(env_file)

    assert loaded["OPENAI_API_KEY"] == "test-key"


def test_load_env_does_not_override_existing_variable(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")

    loaded = load_env(env_file)

    assert loaded["OPENAI_API_KEY"] == "from-shell"


def test_load_env_ignores_missing_file(tmp_path: Path) -> None:
    assert load_env(tmp_path / "missing.env") == {}
