from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def project_folder(monkeypatch):
    """The project's file paths are relative to its main folder."""
    monkeypatch.chdir(Path(__file__).parent.parent)
