"""How good the numbers are. The market is simulated, so what the model may only guess can be looked up here."""

from ninja import Schema
from pydantic import Field

from thaman.contract.common import Estimate, EventCode, Percent


class TruthPoint(Schema):
    product_id: int
    cluster_id: int
    guess: Estimate
    truth: float


class TruthOfCategory(Schema):
    category_id: int
    bias: float
    typical_error: float
    covered_percent: Percent


class TruthOfEvent(Schema):
    event: EventCode
    category_id: int
    guess: Estimate
    truth: float


class TruthOfMarket(Schema):
    market: int
    bias: float
    typical_error: float
    covered_percent: Percent


class SimpleWay(Schema):
    """What a plain regression of sales on prices would have said, and why it is wrong: shops raise prices exactly when
    people want to buy."""

    bias: float
    typical_error: float
    covered_percent: Percent


class TruthPage(Schema):
    points: list[TruthPoint] = Field(description="Reaction to the price of every product in every cluster.")
    bias: float
    typical_error: float
    covered_percent: Percent = Field(description="How many ranges hold the truth. It should be 90.")
    simple_way: SimpleWay
    categories: list[TruthOfCategory]
    events: list[TruthOfEvent]
    other_markets: list[TruthOfMarket] = Field(description="The same method in markets it was not tuned on.")
    sales_error_percent: Percent = Field(
        description="How far off the expected sales of a product in the stores of a cluster are for one week: all "
        "differences together, as a part of all packs that were expected. On weeks that were not learned from."
    )
