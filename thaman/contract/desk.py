"""Signing in, the clock of the market, and the live stream."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Words

Role = Literal["analyst", "manager", "store", "viewer"]
Permission = Literal[
    "suggest_prices",
    "decide_prices",
    "decide_markdowns",
    "decide_lorries",
    "mend_labels",
    "run_experiments",
    "edit_rules",
    "run_lab",
]
Topic = Literal[
    "today",
    "products",
    "proposals",
    "changes",
    "labels",
    "markdowns",
    "balance",
    "experiments",
    "lab",
    "rules",
    "log",
]


class Clock(Schema):
    """The market has a time of its own. A day passes in a few minutes, only while somebody of this desk looks."""

    day: PlainDate = Field(description="Today in the market.")
    day_number: int = Field(
        description="Days since the shop began with Thaman: 0 on 18 January 2027, 14 when a visit begins."
    )
    last_day_number: int = Field(description="The market ends after this day; then the desk can start again.")
    playing: bool
    seconds_per_day: int
    seconds_passed: int = Field(description="How much of today is over, in seconds of our time.")
    closing: bool = Field(description="The day is over and the night is being worked out.")


class Me(Schema):
    role: Role
    name: str = Field(description="The made-up person of this role.")
    store_id: int | None = Field(description="The store of a store manager; null for everybody else.")
    may: list[Permission]
    clock: Clock


class SignIn(Ask):
    role: Role
    store_id: int | None = Field(
        default=None, description="Only for a store manager. Without it, the first store."
    )


class SetClock(Ask):
    playing: bool


class StreamTicket(Schema):
    """The live stream goes straight to the API, because a serverless web site cannot hold it open. The ticket in the
    address works once and for a short time."""

    url: str
    expires_in_seconds: int


class StreamEvent(Schema):
    """What the stream sends: `event: clock` with the clock, `event: changed` with the pages that have something new,
    `event: lab` with the progress of a run, and a comment every fifteen seconds."""

    event: Literal["clock", "changed", "lab"]
    clock: Clock | None = None
    topics: list[Topic] | None = None
    lab_run_id: int | None = None
    lab_percent: int | None = None


class Person(Schema):
    role: Role
    name: str
    title: Words
