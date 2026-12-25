"""What the parts of the science hand to each other.

Sizes, everywhere in this order: J products, S stores, K clusters of stores, G groups of products that stand in for each
other, C categories, F fresh products, A days a fresh pack may still have, R rivals. An index is the id minus one.
A `day` is the number of days since the first day of the history (a Monday); `FIRST_DAY` is the first day of a desk.
Shelf prices are fils with VAT, costs are fils without it. Arrays are read, never changed, by whoever receives them.
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

J, S, K, G, C, R = 300, 20, 4, 60, 12, 3
AGES = 14  # A: no fresh pack is on sale for longer
LOOK_DAYS = 6  # people mind the date of a reduced pack when it has fewer days left than this
HISTORY_DAYS = 728  # two years, 20 January 2025 to 17 January 2027
HISTORY_WEEKS = 103  # W: whole weeks of every category in these two years
FIRST_DAY = HISTORY_DAYS  # Monday, 18 January 2027
DESK_DAYS = 60  # up to the week after Eid Al Fitr
LAB_MARKETS = tuple(range(2, 10))  # the markets of the laboratory: other people, other events, other rivals


@dataclass(frozen=True, slots=True)
class Range:
    """A number with the range that holds the real one nine times out of ten."""

    value: float
    low: float
    high: float


# ---------------------------------------------------------------- one day


@dataclass(frozen=True, slots=True)
class Move:
    """Packs that leave one store in the night and are on sale in the other one in the morning."""

    product: int
    from_store: int
    to_store: int
    units: int


@dataclass(frozen=True, slots=True)
class ShopDay:
    """What the shop decided for one day: the only way in which it can act on the market."""

    price_fils: Ints  # J x S: what the till takes for a pack
    markdown_percent: Ints  # F x S x A: off for packs with 1, 2, 3 ... days left (0: nothing off)
    moves: tuple[Move, ...] = ()  # what the lorries take in its evening, after closing time


@dataclass(frozen=True, slots=True)
class SalesDay:
    """What came of it: everything the shop can count at closing time, and nothing it could not know."""

    day: int
    units: Ints  # J x S: packs sold, reduced ones included
    reduced: Ints  # J x S: packs sold with a markdown
    taken_fils: Ints  # J x S: money in the tills, VAT included
    wasted: Ints  # J x S: packs thrown away at closing time
    open_share: Floats  # J x S: share of the opening time with at least one pack on the shelf
    visits: Ints  # S
    cost_fils: Ints  # J: what a pack costs the shop today
    delivered: Ints  # J x S: packs that come in the night after it
    stock: Ints  # J x S: tomorrow morning, after the lorries and the deliveries of the night
    fresh_stock: Ints  # F x S x A: the fresh part of it, by the days a pack still has
    next_delivery: Ints  # J x S: days from tomorrow morning until the next delivery of the product
    rival_fils: Ints  # R x J: prices seen at the other shops; 0 for what is not compared
    moves: tuple[Move, ...] = ()  # what was really loaded: a pack that was sold could not go
    sold_by_age: Ints | None = None  # F x S x A: fresh packs sold, reduced or not, by the days they had left


# ---------------------------------------------------------------- what was seen in two years


@dataclass(frozen=True, slots=True)
class History:
    """Two years as the shop has them in its books. The weeks of a category begin on its review day, so a price is the
    same for a whole week. Week w of category c is the seven days from first_day[c] + 7 w on; the last week of every
    category ends on the day before its last review of the two years."""

    first_day: Ints  # C
    units: Ints  # J x S x W: reduced packs included
    reduced_units: Ints  # F x S x W: the ones among them that had a sticker
    price_fils: Ints  # J x S x W: on the shelf, offers included
    normal_fils: Ints  # J x K x W: without the offers
    offer: Bools  # J x W
    trial: Floats  # J x K x W: log step of a price that was tried for its own sake, else 0
    open_share: Floats  # J x S x W
    cost_fils: Ints  # J x W
    rival_fils: Ints  # R x J x W; 0 for what is not compared
    visits: Ints  # C x S x W: visits in the weeks of the category
    group_units: Ints  # G x S x D: by day, for weekdays, events and seasons
    category_units: Ints  # C x S x D: the same by category
    category_price: Floats  # C x S x D: mean log price against the normal one, by day
    visits_day: Ints  # S x D
    reduced: "ReducedLog"


@dataclass(frozen=True, slots=True)
class ReducedLog:
    """One line for each batch of fresh packs on each day on which it was near its end, reduced (percent_off above 0) or
    not (0: it stood among the newer packs at the same price)."""

    product: Ints
    store: Ints
    day: Ints
    days_left: Ints
    percent_off: Ints
    on_shelf: Ints  # packs of the batch in the morning
    sold: Ints


@dataclass(slots=True)
class Books:
    """The same day by day, for the last weeks: what a desk reads and writes. Day `first` is in column 0, and `days`
    columns are filled; when the book is full, its oldest week is torn out."""

    first: int
    days: int
    units: NDArray[np.int16]  # J x S x D
    reduced: NDArray[np.int16]  # F x S x D: only fresh goods are reduced
    wasted: NDArray[np.int16]  # F x S x D: and thrown away
    price_fils: NDArray[np.int16]  # J x S x D
    open_permille: NDArray[np.int16]  # J x S x D: thousandths of the opening time with a pack on the shelf
    visits: NDArray[np.int32]  # S x D
    cost_fils: NDArray[np.int16]  # J x D
    rival_fils: NDArray[np.int16]  # R x J x D
    price_since: Ints  # J x S: the day on which the price of today began

    @property
    def next_day(self) -> int:
        return self.first + self.days

    def columns(self, first_day: int, last_day: int) -> slice:
        """Where the days from first_day to last_day (included) are, as far as they are in the book."""
        return slice(max(first_day - self.first, 0), min(last_day + 1 - self.first, self.days))


# ---------------------------------------------------------------- what was learned


@dataclass(frozen=True, slots=True)
class Learned:
    """What the shop believes about its customers. `_sd` is the uncertainty of the number before it.

    In a group, a product with price deviation x (log price against its normal price) has the weight
    exp(level - pull * x - loss * max(x - seen, 0) + gain * max(seen - x, 0)), where `seen` is the price people
    remember. Its share of the group is its weight over the sum of the weights, and the group sells sum ** reach.
    A pile of reduced packs is liked exp(markdown_pull * -log(1 - percent off) - stale * max(LOOK_DAYS - days left, 0))
    times as much as the full packs of its product. It takes buyers from these, and fewer from the rest of the group:
    `beside_a_pile` in science/learn/expect.py.
    """

    pull: Floats  # J x K: how strongly a price moves buyers between the products of the group
    pull_sd: Floats
    reach: Floats  # G: how much of that comes from, or leaves to, outside the group (0 to 1)
    reach_sd: Floats
    loss: Floats  # G: extra when it is dearer than people remember
    gain: Floats  # G: extra when it is cheaper than they remember
    memory: float  # share of the way that the remembered price moves in a week
    normal_fils: Ints  # J x K: the price that x is measured against
    level: Floats  # J x S: log of packs per day at the normal price, a usual day, always in stock
    level_sd: Floats
    weekday: Floats  # C x 7: log factors, mean 0
    event: Floats  # C x E: log factors, in the order of science.calendar.EVENTS
    event_sd: Floats
    season: Floats  # G: log factor out of the season of a group that has one (science.calendar.season_table), else 0
    rival: Floats  # C: log change of a group's sales when the rivals are one log point dearer
    spread: Floats  # J: variance of a day's sales over its mean (1 is Poisson)
    markdown_pull: Floats  # C: how strongly the reduced price of old packs draws buyers
    markdown_pull_sd: Floats
    stale: Floats  # C: how much less people like a reduced pack for each day that it is nearer its end
    front: float  # share of the buyers at the full price who take the oldest pack; the others look for the newest
    visits_pull: float  # percent more visits when the prices that everybody compares are one percent lower
    visits_pull_sd: float
    visits_speed: float  # the part of that difference that people notice in a day
    visits_seen: Floats  # K: how cheap they were at most against the others, a log step; beyond nobody knows
    weeks_seen: int
    prices_seen: Ints  # J x K: different prices that were on the shelf


# ---------------------------------------------------------------- prices


RuleCode = Literal[
    "least_margin",
    "largest_step",
    "rest_days",
    "known_value",
    "permission",
    "stock",
    "price_level",
    "labels_per_night",
]
DriverCode = Literal[
    "cost_up",
    "cost_down",
    "loyal_buyers",
    "careful_buyers",
    "rivals_higher",
    "rivals_lower",
    "stock_high",
    "stock_low",
    "event_near",
    "margin_thin",
    "brings_customers",
]


@dataclass(frozen=True, slots=True)
class Rules:
    least_margin_percent: float = 8.0
    largest_step_percent: float = 10.0
    rest_days: int = 14
    known_value_percent: float = 5.0
    price_level_percent: float = 0.0
    labels_per_night: int = 30
    sure_percent: float = 80.0
    allow_rises_with_permission: bool = False
    largest_markdown_percent: int = 60


@dataclass(frozen=True, slots=True)
class PriceOption:
    """One price of the ladder with everything that would come of it. A person who suggests another price gets the
    answer at once, from what is stored here: so an option knows as much about its price as the proposal about the
    proposed one, and the option of the proposed price has the same numbers as the proposal."""

    price_fils: int
    units: Range  # per week, all stores of the cluster
    profit_fils: Range  # per week, the whole group
    stopped_by: RuleCode | None
    gain_fils: (
        Range  # against today's price, a week: profit of the group + room_fils + visits_fils; 0 for today's
    )
    sure_percent: float  # how likely it earns more than today's price
    if_wrong_fils: Range  # the gain if people react as strongly (low) or as weakly (high) as the range allows
    neighbours: tuple[tuple[int, float, int], ...]  # product, units per week, profit in fils per week
    # The basket of a category may not become dearer than its costs. A price that comes down makes room in it, a price
    # that goes up takes some, and this is what the room is worth: above 0 for a cut, below 0 for a rise.
    room_fils: int = 0
    # What the customers bring who come, or stay away, because everybody compares this price; 0 for the other products.
    visits_fils: int = 0


@dataclass(frozen=True, slots=True)
class RuleCheck:
    code: RuleCode
    limit: float
    value: float
    kept: bool
    decided: bool


@dataclass(frozen=True, slots=True)
class Driver:
    code: DriverCode
    value: float
    event: str | None = None


@dataclass(frozen=True, slots=True)
class PriceProposal:
    product: int
    cluster: int
    now_fils: int
    new_fils: int
    gain_fils: Range  # against today's price, a week, as in the option of this price
    sure_percent: float
    drivers: tuple[Driver, ...]  # the strongest first
    rules: tuple[RuleCheck, ...]
    options: tuple[PriceOption, ...]  # the ladder, cheapest first, with today's price among them
    reaction: Range  # percent fewer sold for one percent more
    neighbours: tuple[tuple[int, float, int], ...]  # product, units per week, profit in fils per week
    if_wrong_fils: Range  # the gain if people react as strongly (low) or as weakly (high) as the range allows
    stock_days: float
    event: str | None


# ---------------------------------------------------------------- fresh packs


@dataclass(frozen=True, slots=True)
class MarkdownStep:
    day: int
    percent_off: int
    price_fils: int
    sold: float
    left: float


@dataclass(frozen=True, slots=True)
class MarkdownWay:
    code: Literal["plan", "usual", "nothing"]
    money_fils: int
    sold: float
    thrown_away: float


@dataclass(frozen=True, slots=True)
class MarkdownPlan:
    product: int
    store: int
    units: int
    last_day: int
    price_fils: int
    steps: tuple[MarkdownStep, ...]  # if every day sells what is expected of it
    at_most_percent: int  # if fewer are sold; whoever says yes to the plan says yes to this
    ways: tuple[MarkdownWay, ...]  # plan, usual, nothing
    today: tuple[MarkdownStep, ...]  # each percentage today
    today_money_fils: tuple[int, ...]  # what comes of it, with the best steps on the days after
    left_at_the_end: tuple[float, ...]  # chance of 0, 1, 2 ... packs
    sold_per_day_normally: float


# ---------------------------------------------------------------- stock between stores


@dataclass(frozen=True, slots=True)
class LorryLine:
    product: int
    units: int
    crates: float
    gain_fils: int


@dataclass(frozen=True, slots=True)
class Lorry:
    from_store: int
    to_store: int
    kilometres: float
    crates: float
    crates_max: int
    cost_fils: int
    gain_fils: int  # after the cost
    lines: tuple[LorryLine, ...]


@dataclass(frozen=True, slots=True)
class StockCase:
    product: int
    store: int
    units: int
    move_to: int | None
    move_fils: int | None
    mark_down_fils: int
    wait_fils: int
    choice: Literal["move", "mark_down", "wait"]


@dataclass(frozen=True, slots=True)
class BalancePlan:
    lorries: tuple[Lorry, ...]
    cases: tuple[StockCase, ...]
    too_much: Ints  # S: products
    short: Ints  # S: products
    worth_fils: Ints  # S: profit that is lost there if nothing moves
    empty_percent: float  # expected for the next week with the lorries
    empty_without_percent: float


# ---------------------------------------------------------------- experiments


@dataclass(frozen=True, slots=True)
class ExperimentSetup:
    product: int
    a_fils: Ints  # K
    b_fils: int
    pairs: tuple[tuple[int, int], ...]  # store with A, store with B: alike in what they sold before
    first_day: int
    days: int
    promised_fils: Range  # more profit with B, per store and week, as the model expects it before the start
    visible_after_days: (
        int | None
    )  # when a difference as large as the promised one should be clear, None: not in time
    smallest_visible_fils: (
        int  # the smallest difference (per store and week) that the planned length can show
    )


@dataclass(frozen=True, slots=True)
class ExperimentPoint:
    day: int
    effect_fils: float  # more profit with B, per store and week
    low_fils: float  # stays true however often one looks
    high_fils: float
    single_low_fils: float  # right only for one look that was planned before
    single_high_fils: float


@dataclass(frozen=True, slots=True)
class ExperimentReading:
    points: tuple[ExperimentPoint, ...]
    units_percent: Range | None
    noise_removed_percent: float
    harm_line_fils: float
    verdict: Literal["too_early", "b_better", "a_better", "no_difference"]
    stop_for_harm: bool


# ---------------------------------------------------------------- the laboratory


StrategyCode = Literal["never_change", "cost_plus", "follow_cheapest", "thaman"]


@dataclass(frozen=True, slots=True)
class LabTotals:
    """One strategy in one market."""

    strategy: StrategyCode
    market: int
    profit_fils: Ints  # by week
    sales_fils: Ints
    visits: Ints
    wasted_fils: Ints
    empty_share: Floats
    price_level: Floats
    notes: dict[str, float] = field(default_factory=dict)
