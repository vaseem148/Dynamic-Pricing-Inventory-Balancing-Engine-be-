"""Ramadan, the festivals and the rest: when they are, and what each of them did to the sales of the last years."""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, cast

from thaman.common.market_day import LAST_DAY, ONE_DAY
from thaman.common.prepared import prepared
from thaman.contract.catalogue import CalendarEvent, CalendarPage, EventEffect
from thaman.contract.common import EventCode, Words
from thaman.contract.today import EventSoon
from thaman.desks.models import Desk

SOON = 45  # days


@dataclass(frozen=True, slots=True)
class Event:
    code: EventCode
    name: Words
    starts: date
    ends: date
    depends_on_the_moon: bool
    effects: tuple[EventEffect, ...]  # the strongest first


@lru_cache(maxsize=1)
def events() -> tuple[Event, ...]:
    """All of them, the oldest first."""
    return tuple(_event(told) for told in prepared("calendar")["events"])


def _event(told: dict[str, Any]) -> Event:
    effects = [EventEffect.model_validate(effect) for effect in told["effects"]]
    return Event(
        code=cast(EventCode, told["code"]),
        name=Words(**told["name"]),
        starts=date.fromisoformat(told["starts"]),
        ends=date.fromisoformat(told["ends"]),
        depends_on_the_moon=told["depends_on_the_moon"],
        effects=tuple(sorted(effects, key=lambda one: -abs(one.percent.value))),
    )


def page(desk: Desk) -> CalendarPage:
    return CalendarPage(
        today=desk.day,
        last_day=LAST_DAY,
        events=[
            CalendarEvent(
                code=one.code,
                name=one.name,
                starts=one.starts,
                ends=one.ends,
                depends_on_the_moon=one.depends_on_the_moon,
                past=one.ends < desk.day,
                effects=list(one.effects),
            )
            for one in events()
        ],
    )


def soon(day: date) -> list[EventSoon]:
    """What is on or comes in the next weeks, with the category that it moves most."""
    return [
        EventSoon(
            code=one.code,
            name=one.name,
            starts=one.starts,
            ends=one.ends,
            days_until=(one.starts - day).days,
            depends_on_the_moon=one.depends_on_the_moon,
            strongest_category_id=one.effects[0].category_id,
            strongest_percent=one.effects[0].percent.value,
        )
        for one in events()
        if one.effects and one.starts <= day + SOON * ONE_DAY and one.ends >= day
    ]


def event_of_week(starts: date) -> EventCode | None:
    """The event that takes up most of a week. Pay day is left out: it comes every month."""
    ends, most, found = starts + 6 * ONE_DAY, 0, None
    for one in events():
        shared = (min(ends, one.ends) - max(starts, one.starts)).days + 1
        if one.code != "pay_day" and shared > most:
            most, found = shared, one.code
    return found
