from __future__ import annotations

import os
from pathlib import Path

import pytest

from scagent.cli import _load_environment_files


def test_dotenv_loads_capability_key_without_overriding_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TAVILY_API_KEY=from-file\nEXTRA_TEST_KEY=loaded\n", encoding="utf-8")
    monkeypatch.setenv("SCAGENT_ENV_FILE", str(env_file))
    monkeypatch.setenv("TAVILY_API_KEY", "from-shell")
    monkeypatch.delenv("EXTRA_TEST_KEY", raising=False)

    _load_environment_files()

    assert os.environ["TAVILY_API_KEY"] == "from-shell"
    assert os.environ["EXTRA_TEST_KEY"] == "loaded"


def test_dotenv_defaults_to_the_scagent_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("HOME_TEST_KEY=from-home\n", encoding="utf-8")
    monkeypatch.delenv("SCAGENT_ENV_FILE", raising=False)
    monkeypatch.setenv("SCAGENT_HOME", str(tmp_path))
    monkeypatch.delenv("HOME_TEST_KEY", raising=False)

    _load_environment_files()

    assert os.environ["HOME_TEST_KEY"] == "from-home"


def test_a_blank_or_unfilled_client_option_does_not_hide_the_file_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TAVILY_API_KEY=from-file\nOTHER_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("SCAGENT_ENV_FILE", str(env_file))
    monkeypatch.setenv("TAVILY_API_KEY", "${user_config.tavily_api_key}")
    monkeypatch.setenv("OTHER_KEY", "")

    _load_environment_files()

    assert os.environ["TAVILY_API_KEY"] == "from-file"
    assert os.environ["OTHER_KEY"] == "from-file"
