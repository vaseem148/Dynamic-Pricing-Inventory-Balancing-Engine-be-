"""The time of a market: two minutes a day, and only while somebody looks."""

from datetime import datetime, timedelta

import pytest

from tests.service.conftest import new_desk
from thaman.common.clock import now
from thaman.common.market_day import FIRST_DAY, LAST_DAY, ONE_DAY
from thaman.common.problems import Problem
from thaman.desks import clock
from thaman.desks.clock import clock_of, days_that_are_over, end_day, look, seconds_passed, set_playing
from thaman.desks.models import Desk

pytestmark = pytest.mark.django_db
START = datetime.fromisoformat("2026-12-24T20:00:00+00:00")


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


def running(**values: object) -> Desk:
    return new_desk(**{"playing": True, "day_started_at": START, "seen_at": START, **values})


def look_at(desk: Desk, seconds: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clock, "now", lambda: at(seconds))
    look(desk)
    desk.refresh_from_db()


def test_the_day_passes_while_somebody_looks(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = running()
    for second in range(0, 130, 10):
        look_at(desk, second, monkeypatch)
        assert seconds_passed(desk, at(second)) == min(second, 120)
        assert ((desk.pk, FIRST_DAY) in days_that_are_over(at(second))) == (second >= 120)


def test_the_time_stands_still_while_nobody_looks(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = running()
    look_at(desk, 30, monkeypatch)
    # the visitor goes away for an hour: forty seconds after the last look the clock stops, at 70
    assert seconds_passed(desk, at(3600)) == 70
    assert days_that_are_over(at(3600)) == []
    look_at(desk, 3600, monkeypatch)
    assert seconds_passed(desk, at(3600)) == 70
    look_at(desk, 3630, monkeypatch)
    assert seconds_passed(desk, at(3630)) == 100
    assert days_that_are_over(at(3649)) == []
    assert days_that_are_over(at(3650)) == [(desk.pk, FIRST_DAY)]


def test_a_desk_nobody_looked_at_for_long_goes_on_where_it_stood(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = running(seconds_before=20)
    look_at(desk, 100_000, monkeypatch)
    look_at(desk, 200_000, monkeypatch)
    assert seconds_passed(desk, at(200_000)) == 100  # 20, and twice forty seconds


def test_stopped_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    desk = running()
    monkeypatch.setattr(clock, "now", lambda: at(25))
    stopped = set_playing(desk.pk, False)
    assert clock_of(stopped, at(1000)).seconds_passed == 25
    assert days_that_are_over(at(1000)) == []
    monkeypatch.setattr(clock, "now", lambda: at(1000))
    goes_on = set_playing(desk.pk, True)
    assert clock_of(goes_on, at(1010)).seconds_passed == 35


def test_the_doors_close_once() -> None:
    desk = running(seen_at=now(), day_started_at=now())
    closed = end_day(desk.pk)
    assert closed.closing
    assert clock_of(closed).seconds_passed == 120
    end_day(desk.pk)  # a second click
    end_day(desk.pk, FIRST_DAY - ONE_DAY)  # a loop that comes too late
    from procrastinate.contrib.django.models import ProcrastinateJob

    jobs = ProcrastinateJob.objects.filter(task_name="close_day")
    assert [job.args for job in jobs] == [{"desk_id": str(desk.pk), "day": FIRST_DAY.isoformat()}]


def test_after_the_last_day_there_is_no_next_one() -> None:
    desk = running(day=LAST_DAY + ONE_DAY, seconds_before=500, day_started_at=None)
    with pytest.raises(Problem, match="market_over"):
        end_day(desk.pk)
    assert not set_playing(desk.pk, True).playing
