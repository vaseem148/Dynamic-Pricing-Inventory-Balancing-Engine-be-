"""Markdowns: what goes off soon, and how much to take off on which day."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Decision, Fils, Percent


class MarkdownStep(Schema):
    day: PlainDate
    percent_off: int
    price_fils: Fils
    sold: float = Field(description="Expected on that day.")
    left: float = Field(description="Expected at closing time.")


class MarkdownRow(Schema):
    id: int
    store_id: int
    product_id: int
    units: int = Field(description="Packs with this last day that are on the shelf.")
    last_day: PlainDate
    days_left: int = Field(description="1 means that today is the last day.")
    price_fils: Fils
    steps: list[MarkdownStep]
    money_fils: Fils = Field(
        description="Expected from these packs with the plan, after the cost of throwing away."
    )
    gain_over_nothing_fils: Fils
    gain_over_usual_fils: Fils = Field(
        description="Against the usual rule: 30 percent off in the last one to three days, by the life of the goods."
    )
    at_most_percent: int = Field(
        description="The most that may come off if fewer are sold than expected. A yes to the plan allows it."
    )
    state: Literal["open", "approved", "rejected", "over"]
    decided_by: str | None


class MarkdownList(Schema):
    items: list[MarkdownRow]
    open: int
    worth_fils: Fils
    wasted_last_week_fils: Fils
    wasted_old_rule_fils: Fils = Field(
        description="Of the same week and the same shoppers with the old rules."
    )


class MarkdownWay(Schema):
    """One way to deal with these packs, and what it brings."""

    code: Literal["plan", "usual", "nothing"]
    money_fils: Fils
    sold: float
    thrown_away: float


class PercentToday(Schema):
    """If this much comes off today, and the best is done on the days after."""

    percent_off: int
    price_fils: Fils
    sold_today: float
    money_fils: Fils


class Chance(Schema):
    left: int
    percent: Percent


class MarkdownPage(Schema):
    markdown: MarkdownRow
    ways: list[MarkdownWay]
    today: list[PercentToday]
    left_at_the_end: list[Chance]
    sold_per_day_normally: float
    moving_instead_fils: Fils | None = Field(
        description="What a store that needs them would make of them, if any."
    )


class DecideMarkdowns(Ask):
    ids: list[int] = Field(min_length=1, max_length=500)
    decision: Decision
