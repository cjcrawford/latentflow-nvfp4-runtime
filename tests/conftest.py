"""Test isolation for this module's tests.

Importing ``latentflow.main`` loads every custom module, and modules read (and tests may write)
settings in LatentFlow's SQLite database. Point LatentFlow at a throwaway database before anything
is imported, and at a fresh one for every test, so the tests never touch the real
``workspace/latentflow.db`` (same idea as LatentFlow's own ``backend/tests/conftest.py``).

Note: because the module folder has an ``__init__.py``, pytest treats it as a package and imports
it a second time under its bare name while setting up the tests. The module guards its
registrations against double registration, and by then this file has already redirected the
database, so that second import is harmless."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault(
    "LATENTFLOW_DB_PATH",
    str(Path(tempfile.mkdtemp(prefix="latentflow-module-tests-")) / "import_time.db"),
)


@pytest.fixture(autouse=True)
def _isolated_sqlite_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LATENTFLOW_DB_PATH", str(tmp_path / "pytest_latentflow.db"))
