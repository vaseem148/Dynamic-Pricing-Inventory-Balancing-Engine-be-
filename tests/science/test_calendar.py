from datetime import date

import numpy as np

from science.calendar import (
    EVENTS,
    OCCASIONS,
    SEASON_WINDOWS,
    date_of,
    day_of,
    days_until,
    event_table,
    events_on,
    known_as,
    season_table,
    season_window,
    weekday,
)
from science.types import DESK_DAYS, FIRST_DAY


def test_the_first_day_of_a_desk_is_a_monday_three_weeks_before_ramadan() -> None:
    assert date_of(0) == date(2025, 1, 20)
    assert date_of(FIRST_DAY) == date(2027, 1, 18)
    assert weekday(0) == weekday(FIRST_DAY) == 1
    assert weekday(6) == 7
    assert day_of(date(2027, 2, 8)) == FIRST_DAY + 21
    assert date_of(FIRST_DAY + DESK_DAYS - 1) == date(2027, 3, 18)


def test_ramadan_has_four_parts_that_follow_each_other() -> None:
    start = day_of(date(2026, 2, 18))
    parts = [next(e for e in events_on(start + n) if e.startswith("ramadan")) for n in range(-7, 30)]
    assert (
        parts == ["ramadan_eve"] * 7 + ["ramadan_first"] * 7 + ["ramadan_middle"] * 13 + ["ramadan_last"] * 10
    )
    assert not [e for e in events_on(start + 30) if e.startswith("ramadan")]
    assert "eid_al_fitr" in events_on(start + 30)
    assert {known_as(part) for part in parts} == {"ramadan"}


def test_the_days_until_ramadan_end_on_its_first_day_whatever_part_of_it_is_meant() -> None:
    start = day_of(date(2027, 2, 8))
    for part in EVENTS:
        if known_as(part) == "ramadan":
            assert [days_until(part, start + n) for n in (-11, -7, -1, 0, 29)] == [11, 7, 1, 0, 0]
    assert days_until("pay_day", day_of(date(2027, 1, 20))) == 5
    assert days_until("pay_day", day_of(date(2027, 2, 1))) == 0


def test_pay_day_runs_over_the_end_of_the_month() -> None:
    on = [
        day
        for day in range(day_of(date(2026, 2, 1)), day_of(date(2026, 4, 1)))
        if "pay_day" in events_on(day)
    ]
    assert [date_of(day).day for day in on] == [1, 2, 25, 26, 27, 28, 1, 2, 25, 26, 27, 28, 29, 30, 31]


def test_the_table_says_the_same_as_the_list() -> None:
    days = np.arange(-20, 960)
    table = event_table(days)
    assert table.shape == (len(EVENTS), days.size)
    for column, day in enumerate(days):
        assert {EVENTS[row] for row in np.flatnonzero(table[:, column])} == set(events_on(int(day)))


def test_an_event_ends_after_it_begins_and_the_moon_is_marked() -> None:
    for occasion in OCCASIONS:
        assert occasion.starts <= occasion.ends
        assert occasion.moon == (occasion.code in ("ramadan", "eid_al_fitr", "eid_al_adha"))


def test_the_season_of_the_ramadan_drinks_begins_before_ramadan_and_ends_with_it() -> None:
    first, last = season_window("ramadan", FIRST_DAY) or (0, 0)
    assert date_of(first) == date(2027, 1, 25)
    assert date_of(last) == date(2027, 3, 9)
    row = season_table([first - 1, first, last, last + 1])[0]
    assert row.tolist() == [0, 1, 1, 0]
    assert all(first < last for windows in SEASON_WINDOWS.values() for first, last in windows)
