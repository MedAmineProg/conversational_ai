"""Shared test fixtures.

Point the database at a throwaway temp file *before* anything imports
server.database.db_setup (which binds its engine at import time). conftest.py
is loaded by pytest before any test module, so this env var is set in time.
"""

import os
import pathlib
import tempfile

_TEST_DB = pathlib.Path(tempfile.gettempdir()) / "call_assistant_pytest.db"
if _TEST_DB.exists():
    _TEST_DB.unlink()
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"

import pytest


@pytest.fixture(scope="session")
def initialized_db():
    """Create tables + seed defaults once for the whole test session."""
    from server.database.db_setup import init_database, engine
    init_database()
    yield
    # Dispose the engine so the SQLite file isn't locked (Windows) before cleanup.
    engine.dispose()
    try:
        if _TEST_DB.exists():
            _TEST_DB.unlink()
    except OSError:
        pass  # best-effort cleanup of a temp file
