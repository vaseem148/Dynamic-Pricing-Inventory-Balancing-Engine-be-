"""The limits that every proposal keeps, and the log of who did what."""

from datetime import datetime
from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Fils, Percent
from thaman.contract.desk import Role


class Rules(Ask):
    least_margin_percent: Percent = Field(ge=0, le=60)
    largest_step_percent: Percent = Field(ge=1, le=30)
    rest_days: int = Field(ge=7, le=84, description="Days between two changes of the same price.")
    known_value_percent: Percent = Field(
        ge=0, le=30, description="How far a product everybody knows may be above the mean of the other shops."
    )
    price_level_percent: Percent = Field(
        ge=-5, le=10, description="How much dearer than its costs the whole basket may become."
    )
    labels_per_night: int = Field(ge=5, le=200, description="Changes per store in one night.")
    sure_percent: Percent = Field(
        ge=50, le=99, description="Propose only what is better with this probability."
    )
    allow_rises_with_permission: bool = Field(
        description="Off: products under the Ministry's price control are never proposed dearer."
    )
    largest_markdown_percent: int = Field(ge=10, le=80)


class RulesPage(Schema):
    rules: Rules
    usual: Rules = Field(description="The rules a new desk starts with.")
    may_edit: bool


LogAction = Literal[
    "signed_in",
    "role_changed",
    "prices_approved",
    "prices_rejected",
    "prices_reopened",
    "price_suggested",
    "price_taken_back",
    "markdowns_approved",
    "markdowns_rejected",
    "markdowns_reopened",
    "lorries_approved",
    "lorries_rejected",
    "lorries_reopened",
    "labels_mended",
    "experiment_started",
    "experiment_stopped",
    "rules_changed",
    "lab_started",
    "day_closed",
]


class RuleChanged(Schema):
    """One limit before and after. A switch is 0 or 1."""

    rule: Literal[
        "least_margin_percent",
        "largest_step_percent",
        "rest_days",
        "known_value_percent",
        "price_level_percent",
        "labels_per_night",
        "sure_percent",
        "allow_rises_with_permission",
        "largest_markdown_percent",
    ]
    old: float
    new: float


class LogEntry(Schema):
    """One line of who did what. A decision about many is one line with their number and what they are worth together;
    product, area, store and prices are there when it was about a single one."""

    id: int
    at: datetime
    market_day: PlainDate
    role: Role | None = Field(description="Null when the system did it by itself.")
    name: str
    action: LogAction
    count: int | None
    fils: Fils | None
    product_id: int | None
    cluster_id: int | None
    store_id: int | None
    old_fils: Fils | None
    new_fils: Fils | None
    reason: str | None = Field(
        description="A code: why it was a no, or how an experiment ended (`adopted`, `went_back`, `harm`)."
    )
    note: str | None
    rules: list[RuleChanged] | None = Field(description="Only for `rules_changed`.")


class LogPage(Schema):
    items: list[LogEntry]
    next: str | None = Field(description="Ask with `after=` this for the older ones; null at the end.")
