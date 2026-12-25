"""The queue of the nights: one night for a day, and none is lost when a worker dies."""

from datetime import timedelta
from typing import Any

import pytest
from django.db import connection
from procrastinate.contrib.django.models import ProcrastinateJob

from tests.service.conftest import new_desk
from thaman.common.market_day import FIRST_DAY
from thaman.desks.clock import end_day
from thaman.night.queue import give_back, queue_night, rescue

pytestmark = pytest.mark.django_db


def jobs() -> list[tuple[str, dict[str, Any]]]:
    return list(ProcrastinateJob.objects.order_by("id").values_list("status", "args"))


def a_worker_takes_it(silent_for: timedelta) -> None:
    """The way a worker does it, and then it says nothing more for so long."""
    with connection.cursor() as cursor:
        cursor.execute(
            "INSERT INTO procrastinate_workers (last_heartbeat)"
            " VALUES (now() - make_interval(secs => %s)) RETURNING id",
            [silent_for.total_seconds()],
        )
        row = cursor.fetchone()
        assert row is not None
        cursor.execute("UPDATE procrastinate_jobs SET status = 'doing', worker_id = %s", [row[0]])


def test_a_day_has_one_night() -> None:
    desk = new_desk(playing=True)
    end_day(desk.pk)
    end_day(desk.pk)
    queue_night(desk.pk, FIRST_DAY)
    assert jobs() == [("todo", {"desk_id": str(desk.pk), "day": FIRST_DAY.isoformat()})]


def test_the_night_of_a_dead_worker_is_given_to_another_one() -> None:
    desk = new_desk(playing=True)
    end_day(desk.pk)
    a_worker_takes_it(silent_for=timedelta(seconds=20))
    rescue()
    assert [status for status, _ in jobs()] == ["doing"], "it may only be slow"
    ProcrastinateJob.objects.all().delete()

    rescue()  # the job itself is lost
    assert [status for status, _ in jobs()] == ["todo"]
    a_worker_takes_it(silent_for=timedelta(minutes=5))
    rescue()
    assert [status for status, _ in jobs()] == ["todo"], "given back, and not a second one beside it"

    a_worker_takes_it(silent_for=timedelta())
    assert give_back(0) == 1, "a new worker at its start takes over whatever is there"
