"""The days of the market. The science counts them from zero, Monday 20 January 2025; people and the database have
dates. The same sums as in science.calendar, for the web process, which loads no NumPy."""

from datetime import date, timedelta

DAY_ZERO = date(2025, 1, 20)
ONE_DAY = timedelta(days=1)
FIRST_DAY = date(2027, 1, 18)  # a Monday: the old price manager goes, and Thaman begins
DESK_DAYS = 60
LAST_DAY = FIRST_DAY + (DESK_DAYS - 1) * ONE_DAY
WARM_DAYS = 14  # with the made-up staff, before the first visitor comes in
VISIT_DAY = FIRST_DAY + WARM_DAYS * ONE_DAY  # Monday, one week before Ramadan


def date_of(day: int) -> date:
    return DAY_ZERO + timedelta(days=int(day))


def day_of(when: date) -> int:
    return (when - DAY_ZERO).days
