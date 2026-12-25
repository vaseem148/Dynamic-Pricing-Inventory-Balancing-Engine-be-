"""The calendar of the shop: the date of a day, its weekday, and what is going on.

Day 0 is Monday, 20 January 2025. The dates are the true ones; those that depend on the moon are marked, and the ones of
2027 are the expected ones. Everybody may read this file: a shop knows when Ramadan is, only not what it will sell.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

DAY_ZERO = date(2025, 1, 20)
LONG_AHEAD = 400  # days: whatever comes every year has come by then

# What moves the sales of a day, in the order that every array over events has. Ramadan has four parts, because the week
# in which the cupboards are filled has little in common with the evenings before Eid.
Event = Literal[
    "ramadan_eve",
    "ramadan_first",
    "ramadan_middle",
    "ramadan_last",
    "eid_al_fitr",
    "eid_al_adha",
    "shopping_festival",
    "summer_surprises",
    "white_friday",
    "back_to_school",
    "national_day",
    "pay_day",
    "heat",
]
EVENTS: tuple[Event, ...] = get_args(Event)

# Some groups of products have a season of their own: there is little to sell before it and nothing after it.
Season = Literal["ramadan", "eid", "school", "heat"]
SEASONS: tuple[Season, ...] = get_args(Season)


@dataclass(frozen=True, slots=True)
class Occasion:
    """An event as people know it, from its first to its last day."""

    code: str
    starts: date
    ends: date
    moon: bool = False


NAMES = {
    "ramadan": ("Ramadan", "رمضان"),
    "eid_al_fitr": ("Eid Al Fitr", "عيد الفطر"),
    "eid_al_adha": ("Eid Al Adha", "عيد الأضحى"),
    "shopping_festival": ("Dubai Shopping Festival", "مهرجان دبي للتسوق"),
    "summer_surprises": ("Dubai Summer Surprises", "مفاجآت صيف دبي"),
    "white_friday": ("White Friday", "الجمعة البيضاء"),
    "back_to_school": ("Back to school", "العودة إلى المدارس"),
    "national_day": ("National Day (Eid Al Etihad)", "اليوم الوطني (عيد الاتحاد)"),
    "pay_day": ("Pay day", "أيام الرواتب"),
    "heat": ("Summer heat", "حر الصيف"),
}

OCCASIONS: tuple[Occasion, ...] = (
    Occasion("shopping_festival", date(2024, 12, 6), date(2025, 1, 12)),
    Occasion("ramadan", date(2025, 3, 1), date(2025, 3, 29), moon=True),
    Occasion("eid_al_fitr", date(2025, 3, 30), date(2025, 4, 1), moon=True),
    Occasion("eid_al_adha", date(2025, 6, 5), date(2025, 6, 8), moon=True),
    Occasion("heat", date(2025, 6, 15), date(2025, 9, 15)),
    Occasion("summer_surprises", date(2025, 6, 27), date(2025, 8, 31)),
    Occasion("back_to_school", date(2025, 8, 11), date(2025, 8, 31)),
    Occasion("white_friday", date(2025, 11, 24), date(2025, 11, 30)),
    Occasion("national_day", date(2025, 12, 1), date(2025, 12, 3)),
    Occasion("shopping_festival", date(2025, 12, 5), date(2026, 1, 11)),
    Occasion("ramadan", date(2026, 2, 18), date(2026, 3, 19), moon=True),
    Occasion("eid_al_fitr", date(2026, 3, 20), date(2026, 3, 22), moon=True),
    Occasion("eid_al_adha", date(2026, 5, 26), date(2026, 5, 29), moon=True),
    Occasion("heat", date(2026, 6, 15), date(2026, 9, 15)),
    Occasion("summer_surprises", date(2026, 7, 2), date(2026, 8, 30)),
    Occasion("back_to_school", date(2026, 8, 10), date(2026, 8, 30)),
    Occasion("white_friday", date(2026, 11, 23), date(2026, 11, 29)),
    Occasion("national_day", date(2026, 12, 1), date(2026, 12, 3)),
    Occasion("shopping_festival", date(2026, 12, 4), date(2027, 1, 17)),
    Occasion("ramadan", date(2027, 2, 8), date(2027, 3, 9), moon=True),
    Occasion("eid_al_fitr", date(2027, 3, 10), date(2027, 3, 12), moon=True),
    Occasion("eid_al_adha", date(2027, 5, 16), date(2027, 5, 19), moon=True),
    Occasion("heat", date(2027, 6, 15), date(2027, 9, 15)),
    Occasion("summer_surprises", date(2027, 7, 1), date(2027, 8, 29)),
)


def date_of(day: int) -> date:
    return DAY_ZERO + timedelta(days=int(day))


def day_of(when: date) -> int:
    return (when - DAY_ZERO).days


def weekday(day: int) -> int:
    """Monday is 1, Sunday is 7."""
    return int(day) % 7 + 1


def known_as(event: str) -> str:
    """The name under which the pages know an event: the four parts of Ramadan are one."""
    return "ramadan" if event.startswith("ramadan") else event


def _days(occasion: Occasion) -> range:
    return range(day_of(occasion.starts), day_of(occasion.ends) + 1)


@lru_cache(maxsize=1)
def _events_by_day() -> dict[int, frozenset[Event]]:
    found: dict[int, set[Event]] = {}

    def mark(event: Event, days: range) -> None:
        for day in days:
            found.setdefault(day, set()).add(event)

    for occasion in OCCASIONS:
        days = _days(occasion)
        if occasion.code == "ramadan":
            mark("ramadan_eve", range(days.start - 7, days.start))
            mark("ramadan_first", days[:7])
            mark("ramadan_middle", days[7:20])
            mark("ramadan_last", days[20:])
        else:
            event: Event = next(name for name in EVENTS if name == occasion.code)
            mark(event, days)
    for day in range(day_of(date(2024, 12, 1)), day_of(date(2027, 12, 31))):
        if date_of(day).day >= 25 or date_of(day).day <= 2:
            mark("pay_day", range(day, day + 1))  # most salaries come between the 25th and the 2nd
    return {day: frozenset(events) for day, events in found.items()}


def events_on(day: int) -> tuple[Event, ...]:
    """What is going on, in the order of EVENTS."""
    today = _events_by_day().get(int(day), frozenset())
    return tuple(event for event in EVENTS if event in today)


def event_table(days: ArrayLike) -> NDArray[np.float64]:
    """Events x days: 1 where the event is on, else 0."""
    wanted = np.atleast_1d(np.asarray(days, dtype=np.int64))
    table = np.zeros((len(EVENTS), wanted.size))
    for column, day in enumerate(wanted):
        for event in events_on(int(day)):
            table[EVENTS.index(event), column] = 1.0
    return table


def days_until(event: Event, day: int) -> int:
    """In how many days an event starts that is still to come, under the name that people know; 0 while it is on.
    Ramadan has one first day, and the week in which the cupboards are filled lies before it."""
    parts = [one for one in EVENTS if known_as(one) == known_as(event) and one != "ramadan_eve"]
    return next(ahead for ahead in range(LONG_AHEAD) if not set(parts).isdisjoint(events_on(day + ahead)))


def _season_windows() -> dict[Season, list[tuple[int, int]]]:
    """First and last day of each season. The goods lie on the shelf from the first day on."""
    windows: dict[Season, list[tuple[int, int]]] = {season: [] for season in SEASONS}
    for occasion in OCCASIONS:
        days = _days(occasion)
        if occasion.code == "ramadan":
            windows["ramadan"].append((days.start - 14, days.stop - 1))
        elif occasion.code in ("eid_al_fitr", "eid_al_adha"):
            windows["eid"].append((days.start - 12, days.stop - 1))
        elif occasion.code == "back_to_school":
            windows["school"].append((days.start - 7, days.stop + 6))
        elif occasion.code == "heat":
            windows["heat"].append((days.start - 30, days.stop + 14))
    return windows


SEASON_WINDOWS = _season_windows()


def season_table(days: ArrayLike) -> NDArray[np.float64]:
    """Seasons x days: 1 while the season lasts, else 0."""
    wanted = np.atleast_1d(np.asarray(days, dtype=np.int64))
    table = np.zeros((len(SEASONS), wanted.size))
    for row, season in enumerate(SEASONS):
        for first, last in SEASON_WINDOWS[season]:
            table[row, (wanted >= first) & (wanted <= last)] = 1.0
    return table


def season_window(season: Season, day: int) -> tuple[int, int] | None:
    """First and last day of the season that is on, or of the next one that comes."""
    return next((window for window in SEASON_WINDOWS[season] if window[1] >= day), None)
