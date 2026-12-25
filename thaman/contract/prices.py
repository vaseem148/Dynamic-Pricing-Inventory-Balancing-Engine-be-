"""Proposed prices with their reasons, the decisions about them, and the changes that follow."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import (
    Ask,
    Decision,
    Driver,
    Estimate,
    EventCode,
    Fils,
    FilsEstimate,
    Note,
    Percent,
    RuleCode,
)

ProposalState = Literal["open", "approved", "rejected", "expired"]
ReasonCode = Literal["too_risky", "bad_moment", "supplier_talks", "customer_trust", "other"]


class ProposalRow(Schema):
    """One price of one product in one cluster of stores, prepared in the night for the next review of its category."""

    id: int
    product_id: int
    category_id: int
    cluster_id: int
    now_fils: Fils
    new_fils: Fils
    change_percent: Percent
    margin_now_percent: Percent
    margin_new_percent: Percent
    gain: FilsEstimate = Field(
        description="What the new price brings more than today's, per week: the profit of the whole group of products,"
        " the room that it leaves to other prices of its category, and the customers that it brings (room_fils and"
        " visits_fils of its option)."
    )
    sure_percent: Percent = Field(description="How likely it is that the new price earns more than today's.")
    driver: Driver = Field(description="The strongest reason.")
    decided_by_rule: RuleCode | None = Field(
        description="The rule that kept the price from going further, if one did."
    )
    state: ProposalState
    starts: PlainDate = Field(description="The morning on which it would be on the shelf.")
    suggested_by: str | None = Field(description="A person put another price in place of the computed one.")
    decided_by: str | None
    decided_at: PlainDate | None


class ProposalList(Schema):
    items: list[ProposalRow]
    open: int
    worth_fils: Fils = Field(description="Expected gain per week of all open ones together.")
    decide_until: PlainDate


class PriceOption(Schema):
    """One price of the ladder, and what would happen with it."""

    price_fils: Fils
    units: float = Field(description="Expected per week, all stores of the cluster.")
    units_low: float
    units_high: float
    profit: FilsEstimate = Field(
        description="Of the whole group per week, because buyers move between its products."
    )
    gain: FilsEstimate = Field(
        description="More than with today's price, per week: profit - profit of today's price + room_fils"
        " + visits_fils."
    )
    room_fils: Fils = Field(
        description="A category may not become dearer than its costs. A cut leaves room for other prices (above 0), a"
        " rise takes some of it (below 0); this is what the others earn with it per week, and it is part of the gain."
    )
    visits_fils: Fils = Field(
        description="Where the products that everybody compares are cheap, people come more often and buy other things"
        " too. What they bring per week because of this price, below 0 for a rise; part of the gain. 0 for a product"
        " that nobody compares."
    )
    sure_percent: Percent = Field(description="How likely it is that this price earns more than today's.")
    allowed: bool
    stopped_by: RuleCode | None


class RuleCheck(Schema):
    """A rule, its limit and what the proposal has. The unit belongs to the rule: percent, days or labels."""

    code: RuleCode
    limit: float
    value: float
    kept: bool
    decided: bool = Field(description="Without this rule the price would have been another one.")


class SideEffect(Schema):
    product_id: int
    units_per_week: float
    profit_fils: Fils


class RivalNow(Schema):
    rival_id: int
    price_fils: Fils


class PastPrice(Schema):
    starts: PlainDate
    price_fils: Fils
    units_per_week: float


class ProposalPage(Schema):
    proposal: ProposalRow
    options: list[PriceOption] = Field(description="The ladder around today's price, cheapest first.")
    reaction: Estimate = Field(description="Percent fewer sold when the price rises by one percent.")
    learned_from_weeks: int
    learned_from_prices: int = Field(
        description="How many different prices this product had here in two years."
    )
    drivers: list[Driver]
    rules: list[RuleCheck]
    neighbours: list[SideEffect] = Field(description="What happens to the other products of the group.")
    rivals: list[RivalNow]
    stock_days: float
    event: EventCode | None = Field(description="An event that is included in the expected sales.")
    if_wrong: FilsEstimate = Field(
        description="The gain if people react as strongly as the range allows (low) or as weakly (high)."
    )
    past: list[PastPrice] = Field(description="The prices before today's and today's, the oldest first.")
    note: str | None


class SuggestPrice(Ask):
    price_fils: Fils = Field(gt=0, le=100_000_00)
    note: Note | None = None


class DecideProposals(Ask):
    ids: list[int] = Field(min_length=1, max_length=500)
    decision: Decision
    reason: ReasonCode | None = Field(default=None, description="Asked for when it is a no.")
    note: Note | None = None


class PriceChange(Schema):
    """A decided price on its way to the shelf, or there."""

    id: int
    product_id: int
    cluster_id: int
    old_fils: Fils
    new_fils: Fils
    starts: PlainDate
    state: Literal["planned", "on_shelf", "taken_back"]
    source: Literal["proposal", "suggestion", "experiment", "take_back"]
    labels: int
    labels_right: int
    labels_silent: int
    by: str
    reason: ReasonCode | None
    note: str | None
    gain_so_far: FilsEstimate | None = Field(
        description="What it has earned since it is on the shelf, against what the old price would have earned: the"
        " profit of its group, and what it leaves to other prices and brings in visits, as in the gain of its proposal."
        " Told once a week is over."
    )


class PriceChangeList(Schema):
    items: list[PriceChange]


class TakeBack(Ask):
    reason: ReasonCode = "other"
    note: Note | None = None
