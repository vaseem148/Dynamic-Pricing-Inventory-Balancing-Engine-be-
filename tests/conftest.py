"""Tests run against real PostgreSQL: TEST_DATABASE_URL if it is set (CI), else the development server, in a database of
their own. The server is started for the run when it is not up, and only then stopped again."""

import os
from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session")
def django_db_modify_db_settings() -> Iterator[None]:
    if os.environ.get("TEST_DATABASE_URL"):
        yield
        return
    from scripts import dev_db

    started = dev_db.start()
    yield
    if started:
        dev_db.stop()
