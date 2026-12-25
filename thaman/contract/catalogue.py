"""The chain, its products, and the calendar."""

from typing import Literal

from ninja import Schema
from pydantic import Field

from thaman.common.plain_date import PlainDate
from thaman.contract.common import Estimate, EventCode, Fils, Percent, Words

Emirate = Literal["dubai", "sharjah", "abu_dhabi"]


class Store(Schema):
    id: int
    name: Words
    emirate: Emirate
    cluster_id: int
    latitude: float
    longitude: float
    households: int


class Cluster(Schema):
    """Stores whose customers shop alike. A price is the same in all stores of a cluster."""

    id: int
    name: Words
    store_ids: list[int]


class Category(Schema):
    id: int
    key: str = Field(
        description="For the picture of the category: `bread`, `dairy`, `meat`, `produce`, `rice`, ..."
    )
    name: Words
    fresh: bool = Field(description="Goes off within days: has markdowns.")
    review_weekday: int = Field(
        ge=1, le=7, description="Prices of the category change on this day. Monday is 1."
    )


class Group(Schema):
    """Products that can stand in for each other, such as all the milk."""

    id: int
    category_id: int
    name: Words


class Rival(Schema):
    id: int
    name: str


class Catalogue(Schema):
    chain: Words
    clusters: list[Cluster]
    stores: list[Store]
    categories: list[Category]
    groups: list[Group]
    rivals: list[Rival]


class ProductRow(Schema):
    id: int
    name: Words
    brand: str
    size: str = Field(description="As on the pack: `1 L`, `500 g`, `6 x 1.5 L`.")
    unit_price: str = Field(
        description="What the small line of a label compares by: `kg`, `L`, `100 g`, `piece`."
    )
    units_per_pack: float = Field(description="How many of that unit are in the pack: 1.5 for 1.5 L.")
    group_id: int
    category_id: int
    known_value: bool = Field(
        description="Everybody knows what it costs, so it makes the shop look dear or cheap."
    )
    needs_permission: bool = Field(
        description="A price rise needs the permission of the Ministry of Economy."
    )
    prices_fils: list[Fils] = Field(
        description="On the shelf today, one for each cluster, in the order of clusters."
    )
    cost_fils: Fils
    margin_percent: Percent = Field(description="Of the price without VAT, mean over the clusters.")
    units_last_week: int
    change_percent: Percent = Field(description="Units of the last 4 weeks against the 4 weeks before.")
    reaction: Estimate = Field(
        description="Percent fewer sold when the price rises by one percent (a positive number)."
    )
    stock_days: float = Field(description="How long the stock lasts at the present speed, all stores.")
    weeks: list[int] = Field(description="Units of the last 12 weeks, oldest first.")
    proposal_ids: list[int] = Field(description="Open proposals for this product.")


class ProductList(Schema):
    items: list[ProductRow]


class ProductWeek(Schema):
    starts: PlainDate
    units: int
    price_fils: Fils = Field(description="Mean price on the shelf, over the packs that were sold.")
    cost_fils: Fils
    offer: bool
    event: EventCode | None = None


class ProductInCluster(Schema):
    cluster_id: int
    price_fils: Fils
    reaction: Estimate
    units_last_week: int
    profit_last_week_fils: Fils
    price_since: PlainDate


class ProductInStore(Schema):
    store_id: int
    units: int
    days: float
    state: Literal["sold_out", "short", "fine", "too_much"]
    label: Literal["right", "waiting", "silent"]


class RivalPrice(Schema):
    rival_id: int
    price_fils: Fils
    seen: PlainDate


class Neighbour(Schema):
    """Another product of the group, and what it takes over."""

    product_id: int
    price_fils: Fils
    takes_percent: Percent = Field(
        description="Of the buyers who leave this product, the share that takes that one."
    )


class ProductPage(Schema):
    product: ProductRow
    clusters: list[ProductInCluster]
    weeks: list[ProductWeek] = Field(description="Two years, oldest first.")
    stores: list[ProductInStore]
    rivals: list[RivalPrice] = Field(
        description="Only for products everybody knows; the others are not compared."
    )
    neighbours: list[Neighbour]
    leave_percent: Percent = Field(
        description="Of the buyers who leave this product, the share that buys none here."
    )


class EventEffect(Schema):
    category_id: int
    percent: Estimate = Field(
        description="More (or less, negative) sold per day than without the event, same prices."
    )


class CalendarEvent(Schema):
    code: EventCode
    name: Words
    starts: PlainDate
    ends: PlainDate
    depends_on_the_moon: bool
    past: bool
    effects: list[EventEffect] = Field(description="What it did in the past ones, strongest first.")


class CalendarPage(Schema):
    today: PlainDate
    last_day: PlainDate
    events: list[CalendarEvent]
