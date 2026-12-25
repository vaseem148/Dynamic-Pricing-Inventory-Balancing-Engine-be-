"""The electronic labels on the shelves. They are simulated, and like real ones some of them do not answer."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Ask, Fils, Percent

LabelState = Literal["right", "waiting", "silent"]


class StoreLabels(Schema):
    store_id: int
    labels: int
    right: int
    waiting: int
    silent: int = Field(description="Did not answer after three tries: somebody has to go there.")


class LabelsPage(Schema):
    stores: list[StoreLabels]
    last_night: int = Field(description="Labels that changed in the last night.")
    first_try_percent: Percent


class ShelfLabel(Schema):
    """One label. The tills get their prices at night: until the night after a silent label was mended, they charge the
    lower of the two prices, so nobody pays more than the shelf says."""

    product_id: int
    state: LabelState
    shows_fils: Fils
    should_show_fils: Fils
    till_fils: Fils
    markdown_percent: int = Field(description="0, or what is off for the packs that go off soon.")
    tries: int
    since: PlainDate


class StoreShelf(Schema):
    store: StoreLabels
    labels: list[ShelfLabel]


class MendLabels(Ask):
    product_ids: list[int] | None = Field(
        default=None, max_length=500, description="Without it: all silent ones."
    )
