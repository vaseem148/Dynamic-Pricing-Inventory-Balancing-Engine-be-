"""The first page: how the chain is doing, what waits for a decision, and what comes next."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import EventCode, Fils, Percent, Words


class DayFigures(Schema):
    day: PlainDate
    sales_fils: Fils = Field(description="What customers paid, VAT included.")
    profit_fils: Fils = Field(
        description="Sales without VAT, minus the cost of what was sold and thrown away."
    )
    units: int
    visits: int
    wasted_fils: Fils = Field(description="Cost of what was thrown away.")
    empty_shelf_percent: Percent = Field(
        description="Share of the opening time in which a product was sold out."
    )


class DayAgainstOldRule(Schema):
    day: PlainDate
    ours_fils: Fils
    old_rule_fils: Fils


class AgainstOldRule(Schema):
    """The same shoppers on the same days, once with the decisions of this desk and once with the old rule (cost plus a
    fixed margin). Possible only in a simulated market, and therefore the true difference, not an estimate."""

    days: list[DayAgainstOldRule]
    gain_fils: Fils
    gain_percent: Percent


class ToDoItem(Schema):
    kind: Literal["proposals", "markdowns", "lorries", "silent_labels", "experiments"]
    count: int
    worth_fils: Fils | None = Field(
        description="What it should earn if it is done; null where that has no meaning."
    )


class EventSoon(Schema):
    code: EventCode
    name: Words
    starts: PlainDate
    ends: PlainDate
    days_until: int = Field(description="0 or less while it is on.")
    depends_on_the_moon: bool
    strongest_category_id: int
    strongest_percent: Percent = Field(
        description="How much more of that category was sold in the last ones."
    )


class NewsItem(Schema):
    """One line of what happened, newest first. The values belong to the code."""

    id: int
    code: Literal[
        "day_closed",
        "prices_live",
        "labels_silent",
        "sold_out",
        "waste",
        "rival_moved",
        "cost_moved",
        "experiment_clear",
        "experiment_stopped",
        "lorries_arrived",
        "event_starts",
        "event_ends",
        "proposals_ready",
    ]
    day: PlainDate
    count: int | None = None
    percent: Percent | None = None
    fils: Fils | None = None
    product_id: int | None = None
    category_id: int | None = None
    store_id: int | None = None
    rival_id: int | None = None
    experiment_id: int | None = None
    event: EventCode | None = None


class TodayPage(Schema):
    yesterday: DayFigures
    week_before: DayFigures = Field(description="The same weekday one week before yesterday.")
    last_days: list[DayFigures] = Field(description="The last 28 days, oldest first.")
    against_old_rule: AgainstOldRule
    to_do: list[ToDoItem]
    events: list[EventSoon]
    news: list[NewsItem]
