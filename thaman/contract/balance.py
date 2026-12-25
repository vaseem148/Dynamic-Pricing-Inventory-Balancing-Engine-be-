"""Moving stock from stores that have too much to stores that have too little."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Decision, Fils, Percent


class StoreStock(Schema):
    store_id: int
    too_much: int = Field(description="Products that would lie here longer than they should.")
    short: int = Field(description="Products that will be sold out before the next delivery.")
    worth_fils: Fils = Field(description="Profit that is lost here if nothing moves.")


class LorryLine(Schema):
    product_id: int
    units: int
    crates: float
    gain_fils: Fils


class Lorry(Schema):
    id: int
    from_store_id: int
    to_store_id: int
    kilometres: float
    crates: float
    crates_max: int
    cost_fils: Fils
    gain_fils: Fils = Field(description="After the cost of the lorry.")
    lines: list[LorryLine]
    leaves: PlainDate
    state: Literal["open", "approved", "on_the_road", "arrived", "rejected", "over"]
    decided_by: str | None


class StockCase(Schema):
    """Too much of one product in one store, and the three things that can be done about it."""

    product_id: int
    store_id: int
    units: int = Field(description="More than this store will sell in time.")
    move_to_store_id: int | None
    move_fils: Fils | None
    mark_down_fils: Fils
    wait_fils: Fils
    choice: Literal["move", "mark_down", "wait"]


class BalancePage(Schema):
    day: PlainDate
    stores: list[StoreStock]
    lorries: list[Lorry]
    cases: list[StockCase]
    gain_fils: Fils
    cost_fils: Fils
    units: int
    kilometres: float
    empty_shelf_percent: Percent
    empty_shelf_without_percent: Percent = Field(description="Expected for the next week if no lorry leaves.")


class DecideLorries(Ask):
    ids: list[int] = Field(min_length=1, max_length=100)
    decision: Decision
