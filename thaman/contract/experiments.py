"""Price experiments: half of the stores with one price, half with another."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Estimate, Fils, FilsEstimate, Percent

Verdict = Literal["too_early", "b_better", "a_better", "no_difference"]


class ExperimentRow(Schema):
    id: int
    product_id: int
    a_fils: Fils = Field(
        description="Today's price; where it is not the same in all areas, the one of most stores that keep it."
    )
    b_fils: Fils = Field(description="The price that is tried.")
    starts: PlainDate
    day: int = Field(description="Days with sales so far.")
    days: int = Field(description="Planned length.")
    state: Literal["planned", "running", "finished", "stopped"]
    stopped_by: Literal["person", "harm"] | None
    effect: FilsEstimate | None = Field(
        description="More profit with B per store and week; null before the first day."
    )
    verdict: Verdict
    adopted: bool | None = Field(description="Whether B became the price everywhere, once it is over.")


class ExperimentList(Schema):
    items: list[ExperimentRow]


class ExperimentPoint(Schema):
    """After each day: the effect, the range that stays true however often one looks, and the narrower range of a
    single look, which is wrong for somebody who looks every day."""

    day: int
    effect_fils: Fils
    low_fils: Fils
    high_fils: Fils
    single_low_fils: Fils
    single_high_fils: Fils


class StorePair(Schema):
    a_store_id: int
    b_store_id: int


class ExperimentPage(Schema):
    experiment: ExperimentRow
    points: list[ExperimentPoint]
    pairs: list[StorePair]
    units_percent: Estimate | None = Field(description="More units sold with B, in percent.")
    noise_removed_percent: Percent = Field(
        description="By looking at what each store sold before the experiment."
    )
    harm_line_fils: Fils = Field(
        description="It stops by itself when even the best end of the range is below this."
    )
    promised: FilsEstimate = Field(description="What the model expected before the start.")


class PlanExperiment(Ask):
    product_id: int
    b_fils: Fils = Field(gt=0, le=100_000_00)
    days: int = Field(default=28, ge=14, le=42)


class ExperimentPlan(Schema):
    pairs: list[StorePair]
    a_fils: Fils
    promised: FilsEstimate
    visible_after_days: int | None = Field(
        description="When a difference as large as the promised one should be clear; null if not within the length."
    )
    smallest_visible_fils: Fils = Field(
        description="The smallest difference that the planned length can show."
    )


class StopExperiment(Ask):
    adopt_b: bool = Field(description="Make B the price in all stores, or go back to A.")
