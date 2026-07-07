"""Unit tests for database operations against a throwaway SQLite file.

The DB path is set to a temp file by tests/conftest.py before import, and the
`initialized_db` fixture creates the schema + seeds defaults.
"""

import pytest

from server.database import operations as ops


pytestmark = pytest.mark.usefixtures("initialized_db")


def test_default_staff_is_available():
    # init_database() seeds one available "Reception" staff member.
    assert ops.get_staff_availability() is True


def test_update_staff_status_toggles_availability():
    ops.update_staff_status("Reception", False)
    assert ops.get_staff_availability() is False
    ops.update_staff_status("Reception", True)  # restore
    assert ops.get_staff_availability() is True


def test_log_call_persists_and_is_retrievable():
    before = len(ops.get_recent_calls(limit=100))
    ops.log_call(
        client_intent="greeting",
        staff_available=True,
        response_given="Hello! How can I help?",
    )
    after = ops.get_recent_calls(limit=100)
    assert len(after) == before + 1
    # NB: get_recent_calls returns ORM objects after the session closes, so
    # their attributes are detached and not safely accessible here — we assert
    # on the persisted count only. (Returning detached rows is a known rough
    # edge in operations.py, noted for the service-layer refactor.)


def test_business_hours_seeded_for_all_seven_days():
    hours = ops.get_business_hours()
    assert len(hours) == 7
