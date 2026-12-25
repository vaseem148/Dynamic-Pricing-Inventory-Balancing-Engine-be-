"""The laboratory: rules for prices run through the same months with the same shoppers."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Estimate, Percent

StrategyCode = Literal["never_change", "cost_plus", "follow_cheapest", "thaman"]


class LabWeek(Schema):
    starts: PlainDate
    profit_percent: Percent = Field(description="Against cost plus in the same week, mean of the markets.")


class StrategyResult(Schema):
    """All percentages are against cost plus, in the same markets."""

    code: StrategyCode
    profit_percent: Estimate
    sales_percent: Estimate
    visits_percent: Estimate
    wasted_percent: Estimate = Field(description="Cost of what was thrown away, in percent of sales.")
    empty_shelf_percent: Estimate
    price_level_percent: Estimate = Field(
        description="How dear the basket everybody knows is, against the start."
    )
    weeks: list[LabWeek]


class LabResult(Schema):
    weeks: int
    markets: int = Field(description="Each market has other shoppers, other costs and other rivals.")
    strategies: list[StrategyResult]


class LabRun(Schema):
    id: int
    state: Literal["waiting", "running", "done", "failed"]
    percent: int
    weeks: int
    markets: int
    strategies: list[StrategyCode]
    least_margin_percent: Percent
    largest_step_percent: Percent
    result: LabResult | None


class LabPage(Schema):
    prepared: LabResult
    runs: list[LabRun]


class StartLabRun(Ask):
    strategies: list[StrategyCode] = Field(min_length=1, max_length=4)
    weeks: int = Field(default=12, ge=4, le=26)
    markets: int = Field(default=3, ge=1, le=5)
    least_margin_percent: Percent = Field(default=8, ge=0, le=40)
    largest_step_percent: Percent = Field(default=10, ge=1, le=30)
