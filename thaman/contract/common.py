"""Shapes that many answers share."""

from typing import Annotated, Literal

from ninja import Schema
from pydantic import ConfigDict, Field

Fils = Annotated[int, Field(description="Money in fils: 100 fils are one dirham.")]
Percent = Annotated[float, Field(description="12.5 means 12.5 percent.")]
Note = Annotated[str, Field(max_length=280)]

EventCode = Literal[
    "ramadan",
    "eid_al_fitr",
    "eid_al_adha",
    "shopping_festival",
    "summer_surprises",
    "white_friday",
    "back_to_school",
    "national_day",
    "pay_day",
    "heat",
]
RuleCode = Literal[
    "least_margin",  # the margin would fall below the least one
    "largest_step",  # too far from today's price in one step
    "rest_days",  # the last change is too recent
    "known_value",  # a product everybody knows, too far above the other shops
    "permission",  # a rise that needs the Ministry's permission
    "stock",  # a lower price would only empty the shelf earlier
    "price_level",  # the whole shop may not become dearer than its costs
    "labels_per_night",  # more changes than the staff and the labels can do in one night
]
DriverCode = Literal[
    "cost_up",
    "cost_down",
    "loyal_buyers",  # few people walk away when it costs more
    "careful_buyers",  # many people walk away when it costs more
    "rivals_higher",
    "rivals_lower",
    "stock_high",
    "stock_low",
    "event_near",
    "margin_thin",
    "brings_customers",
]


class Ask(Schema):
    """What a request may carry: a field we do not know is an error, never ignored."""

    model_config = ConfigDict(extra="forbid")


class Words(Schema):
    """A name in both languages."""

    en: str
    ar: str


class Estimate(Schema):
    """A number that was worked out from sales, with the range that holds the real one nine times out of ten."""

    value: float
    low: float
    high: float


class FilsEstimate(Schema):
    value: Fils
    low: Fils
    high: Fils


class Driver(Schema):
    """One reason for a price, the strongest first. `value` belongs to the code: percent for costs and rivals, days of
    stock for the stock, days until it starts for an event, how strongly people react for the buyers."""

    code: DriverCode
    value: float
    event: EventCode | None = None


Decision = Annotated[
    Literal["approve", "reject", "reopen"],
    Field(
        description="`reopen` undoes a yes or a no of the same day: it can be decided again, until the night begins."
    ),
]


class Outcome(Schema):
    """What became of one item of a decision about many. `problem` says why it was not done."""

    id: int
    done: bool
    problem: Literal["not_found", "already_decided", "too_late", "against_a_rule", "not_yours"] | None = None
    rule: RuleCode | None = None


class Outcomes(Schema):
    results: list[Outcome]
    done: int
    refused: int


class FieldError(Schema):
    field: str
    code: str
    message: str


class ProblemDocument(Schema):
    """An error (RFC 9457). `code` is for programs and never changes; `detail` is for people."""

    type: str
    title: str
    status: int
    code: str
    detail: str
    errors: list[FieldError] | None = None
