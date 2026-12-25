"""Balance: what the lorries should move tonight, because one store has too much of it and another one too little.

Every pack has a worth where it lies. If it will be sold before the next delivery, it saves a sale that would be lost;
if not, it only saves its own cost on a later order, and less with every week that it lies there. So the first packs
that leave a full shelf cost nearly nothing, the first ones that come to an empty shelf bring a lot, and each further
pack costs a little more here and brings a little less there. Which packs go where is then a flow at the least cost
through a small network: from every store that gives, over the lorries, to every store that takes.

A lorry costs its way, there and back, and an evening's work, however little is on it. Lorries are added one after the
other, each time the one that brings the most; then every one of them is taken out again to see whether the others do
as well without it, or other ones do better. What does not bring clearly more than its way costs does not leave: on many
nights that is every lorry.

The lorries load after closing time, before the deliveries of the night. So they take what is left of the day, and what
will be delivered in the morning anyway is worth nothing to a store. Of fresh goods the oldest packs go first: they
travel to stores where so many people buy that somebody takes them in time.

A surplus may also be marked down, or simply stay. `StockCase` puts the three amounts side by side.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
from scipy.special import betainc

from science.decide.markdowns import GAIN_WORTH_A_PLAN, Ways
from science.decide.outlook import KEEPS, THROWING_AWAY, Outlook
from science.old_rule import USUAL_PERCENT
from science.types import BalancePlan, Bools, Floats, Ints, Lorry, LorryLine, StockCase

Pair = tuple[int, int]  # from store, to store
Choice = Literal["move", "mark_down", "wait"]

ENOUGH_DAYS = 28  # what lies longer than that on a shelf is too much
HOLDING = 0.005  # what a week on the shelf costs, as a part of the pack's cost: money, room and damage
HANDLING_FILS = 20.0  # to take a pack from one shelf and to put it on another
LEAST_LINE_FILS = 200.0  # what brings less is not worth looking for on the shelf
NOTHING_COMES = 0.04  # how often a supplier lets the shop down
DRIFT = 0.1  # how far the sales of the coming weeks may be off what was learned, beside the usual doubt
CASES = 120  # how many surpluses are shown: the largest ones
SAMPLES = 8  # at so many places of a surplus its worth is looked up

CRATES = 40  # what a small refrigerated lorry holds
EVENING_FILS = 5_000  # loading, unloading and the driver
KILOMETRE_FILS = 120  # there and back
LEAST_LORRY_FILS = 2_000  # what a lorry has to bring beyond its cost: for less nobody loads one at night
LORRIES, LORRIES_A_STORE = 8, 2  # a night; a store can load or unload so many
STEPS = 12  # bundles by which the worth of a stock is told; large quantities move in larger bundles
TRIES = 5  # how many of the most promising lorries are worked out exactly before one is chosen
PENNY = 100.0  # the solver counts in whole numbers: hundredths of a fils


# ---------------------------------------------------------------- the core: arrays in, lorries out


@dataclass(frozen=True, slots=True, eq=False)
class Trade:
    """What could change hands tonight, in bundles: so many packs of a product that always stay together. J x S x L:
    `give` is what a store loses with the 1st, 2nd ... bundle that leaves; it never falls; inf where none is left.
    `take` is what it wins with the 1st, 2nd ... bundle that comes; it never rises; -inf where it has enough."""

    give: Floats
    take: Floats
    crates: Floats  # J: size of a bundle
    road: Floats  # S x S: what a lorry costs
    lost: Floats = field(init=False)  # J x S x L+1: with the first 0, 1, 2 ... bundles together
    won: Floats = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "lost", _so_far(self.give))
        object.__setattr__(self, "won", _so_far(self.take))

    def some(self, lines: Ints) -> "Trade":
        return Trade(self.give[lines], self.take[lines], self.crates[lines], self.road)


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """The lorries, and how many bundles of which product are on each: E x J."""

    lorries: tuple[Pair, ...]
    load: Ints
    worth: float  # of everything that moves, the lorries paid


def _nothing(trade: Trade) -> Plan:
    return Plan((), np.zeros((0, len(trade.crates)), dtype=np.int64), 0.0)


def _so_far(steps: Floats) -> Floats:
    whole = np.zeros((*steps.shape[:2], steps.shape[2] + 1))
    np.cumsum(np.where(np.isfinite(steps), steps, 0.0), axis=2, out=whole[:, :, 1:])
    return whole


def moved(load: Ints, lorries: Sequence[Pair], stores: int) -> tuple[Ints, Ints]:
    """J x S each: bundles that leave and bundles that come."""
    leaves, comes = (np.zeros((load.shape[1], stores), dtype=np.int64) for _ in range(2))
    for (start, end), on_it in zip(lorries, load, strict=True):
        leaves[:, start] += on_it
        comes[:, end] += on_it
    return leaves, comes


def line_gains(trade: Trade, lorries: Sequence[Pair], load: Ints) -> Floats:
    """E x J: what each line of each lorry brings. Two lorries that bring the same product to a store share its gain."""
    leaves, comes = moved(load, lorries, trade.road.shape[0])
    lost = np.take_along_axis(trade.lost, leaves[..., None], axis=2)[..., 0] / np.maximum(leaves, 1)
    won = np.take_along_axis(trade.won, comes[..., None], axis=2)[..., 0] / np.maximum(comes, 1)
    ways = np.array(lorries, dtype=np.int64).reshape(-1, 2)
    return np.asarray(load * (won[:, ways[:, 1]] - lost[:, ways[:, 0]]).T)


def best_loads(trade: Trade, lorries: Sequence[Pair], room: float = CRATES) -> Ints:
    """E x J: the most valuable loads for these lorries. Where a lorry is too full, the lines that bring the least for
    their size stay behind, and what is left may still go with another one."""
    most = np.full((len(lorries), len(trade.crates)), trade.give.shape[2], dtype=np.int64)
    while True:
        load = _flow(trade, lorries, most)
        heavy = np.flatnonzero(load @ trade.crates > room + 1e-9)
        if not heavy.size:
            return load
        for lorry in heavy:
            start, end = lorries[int(lorry)]
            most[lorry] = _what_fits(
                trade.take[:, end] - trade.give[:, start], load[lorry], trade.crates, room
            )


def _what_fits(gain: Floats, load: Ints, crates: Floats, room: float) -> Ints:
    """J: as much of the load as the lorry holds, the bundles with the most gain for a crate first. `gain`: J x L."""
    product, step = np.nonzero(np.arange(gain.shape[1]) < load[:, None])
    order = np.argsort(-gain[product, step] / crates[product], kind="stable")
    kept = np.zeros_like(load)
    for one in product[order]:
        if crates[one] <= room + 1e-9:
            kept[one] += 1
            room -= crates[one]
    return kept


def _flow(trade: Trade, lorries: Sequence[Pair], most: Ints) -> Ints:
    """E x J: the flow at the least cost. Each product has a network of its own, from the source over the stores that
    give and the lorries to the stores that take and to the sink; what is not worth moving goes past it."""
    ways = np.array(lorries, dtype=np.int64).reshape(-1, 2)
    load = np.zeros(most.shape, dtype=np.int64)
    pays = trade.take[:, ways[:, 1], 0] > trade.give[:, ways[:, 0], 0]
    products = np.flatnonzero((pays & (most.T > 0)).any(axis=1))
    if not products.size:
        return load
    givers, giver_of = np.unique(ways[:, 0], return_inverse=True)
    takers, taker_of = np.unique(ways[:, 1], return_inverse=True)
    rows, steps = np.arange(products.size)[:, None], trade.give.shape[2]
    gives = 2 + rows * givers.size + np.arange(givers.size)  # the nodes; 0 is the source and 1 the sink
    takes = 2 + gives.size + rows * takers.size + np.arange(takers.size)
    lost, won = trade.give[np.ix_(products, givers)], trade.take[np.ix_(products, takers)]
    there, room = np.isfinite(lost), np.isfinite(won)

    network = SimpleMinCostFlow()
    ones = np.ones(int(there.sum()), dtype=np.int64)
    network.add_arcs_with_capacity_and_unit_cost(
        0 * ones, np.repeat(gives[..., None], steps, axis=2)[there], ones, _whole(lost[there])
    )
    ones = np.ones(int(room.sum()), dtype=np.int64)
    network.add_arcs_with_capacity_and_unit_cost(
        np.repeat(takes[..., None], steps, axis=2)[room], ones, ones, _whole(-won[room])
    )
    over = network.add_arcs_with_capacity_and_unit_cost(
        gives[:, giver_of].ravel(),
        takes[:, taker_of].ravel(),
        most.T[products].ravel(),
        0 * gives[:, giver_of].ravel(),
    )
    all_of_it = int(there.sum())
    network.add_arc_with_capacity_and_unit_cost(0, 1, all_of_it, 0)
    network.set_node_supply(0, all_of_it)
    network.set_node_supply(1, -all_of_it)
    if network.solve() != network.OPTIMAL:
        raise RuntimeError("the lorries' network has no best flow")
    load[:, products] = np.asarray(network.flows(over)).reshape(products.size, len(lorries)).T
    return load


def _whole(fils: Floats) -> Ints:
    return np.asarray(np.rint(fils * PENNY), dtype=np.int64)


def with_lorries(
    trade: Trade, lorries: Sequence[Pair], room: float = CRATES, least: float = LEAST_LINE_FILS
) -> Plan:
    """These lorries with their best loads, without the lines that bring less than `least`."""
    if not lorries:
        return _nothing(trade)
    load = best_loads(trade, lorries, room)
    load[line_gains(trade, lorries, load) < least] = 0
    cost = sum(float(trade.road[pair]) for pair in lorries)
    return Plan(tuple(lorries), load, float(line_gains(trade, lorries, load).sum()) - cost)


def promising(trade: Trade, plan: Plan, room: float, most: int, most_a_store: int) -> list[Pair]:
    """The lorries that could still join, the most valuable first, by what is left when the plan is carried out."""
    stores = trade.road.shape[0]
    at_work = np.bincount(np.array(plan.lorries, dtype=np.int64).ravel(), minlength=stores)
    if len(plan.lorries) >= most:
        return []
    leaves, comes = moved(plan.load, plan.lorries, stores)
    steps = np.arange(trade.give.shape[2])
    give = np.pad(trade.give, ((0, 0), (0, 0), (0, 1)), constant_values=np.inf)
    take = np.pad(trade.take, ((0, 0), (0, 0), (0, 1)), constant_values=-np.inf)
    give = np.take_along_axis(give, np.minimum(leaves[..., None] + steps, steps.size), axis=2)
    take = np.take_along_axis(take, np.minimum(comes[..., None] + steps, steps.size), axis=2)
    some = np.flatnonzero(take[:, :, 0].max(axis=1) > give[:, :, 0].min(axis=1))
    gain = np.maximum(take[some][:, None, :, :] - give[some][:, :, None, :], 0.0)  # product, from, to, bundle
    crates = ((gain > 0).sum(axis=3) * trade.crates[some, None, None]).sum(axis=0)
    worth = gain.sum(axis=(0, 3)) * np.minimum(1.0, room / np.maximum(crates, 1e-9)) - trade.road
    worth[(at_work >= most_a_store)[:, None] | (at_work >= most_a_store)] = -np.inf
    np.fill_diagonal(worth, -np.inf)
    worth[tuple(np.array(plan.lorries, dtype=np.int64).reshape(-1, 2).T)] = -np.inf
    order = np.argsort(-worth, axis=None, kind="stable")[: int((worth > 0).sum())]
    return [(int(pair // stores), int(pair % stores)) for pair in order]


def choose(
    trade: Trade,
    room: float = CRATES,
    most: int = LORRIES,
    most_a_store: int = LORRIES_A_STORE,
    least: float = LEAST_LINE_FILS,
) -> Plan:
    """The lorries of the night with their loads."""

    def better(now: Plan, than: Plan) -> bool:
        return now.worth > than.worth + 1e-6

    def filled_up(plan: Plan, barred: Sequence[Pair] = ()) -> Plan:
        """The plan with every further lorry that pays, the best one first."""
        while True:
            open_ways = [
                pair for pair in promising(trade, plan, room, most, most_a_store) if pair not in barred
            ]
            tried = [with_lorries(trade, [*plan.lorries, pair], room, least) for pair in open_ways[:TRIES]]
            found = max(tried, key=lambda one: one.worth, default=plan)
            if not better(found, plan):
                return plan
            plan = found

    def improved(plan: Plan) -> Plan:
        """Each lorry is taken out once: perhaps the others do as well without it, or other ones do better."""
        for pair in plan.lorries:
            if pair in plan.lorries:
                rest = with_lorries(trade, [one for one in plan.lorries if one != pair], room, least)
                other = filled_up(rest, barred=[pair])
                plan = other if better(other, plan) else plan
        return plan

    plan = filled_up(_nothing(trade))
    while better(other := improved(plan), plan):
        plan = other
    # In the end each one has to pay for itself with what is on it, and not only the plan as a whole.
    while plan.lorries:
        alone = line_gains(trade, plan.lorries, plan.load).sum(axis=1) - [
            trade.road[pair] for pair in plan.lorries
        ]
        if alone.min() > 0:
            break
        rest = [one for number, one in enumerate(plan.lorries) if number != alone.argmin()]
        plan = with_lorries(trade, rest, room, least)
    return plan


# ---------------------------------------------------------------- what a pack is worth where it lies


@dataclass(frozen=True, slots=True, eq=False)
class Shelves:
    """The stores after closing time, when the lorries load. J x S where nothing else is said."""

    stock: Floats  # packs that will be left, as far as one can tell in the morning
    next_days: (
        Ints  # J x 2: days from tomorrow morning to the next two deliveries, one of that morning included
    )
    planned: Ints  # what comes with the next delivery if it was planned long ago (seasons), 0 where the order decides
    is_planned: Bools  # J
    empty_share: Floats  # part of the time for which the shelf is usually empty
    cost_fils: Ints  # J
    per_crate: Ints  # J
    fresh: Ints  # F: the products that go off
    category_pull: Floats  # J: how strongly a reduced price draws
    kilometres: Floats  # S x S


def at_least(packs: Floats, mean: Floats, wide: Floats) -> Floats:
    """The chance that so many packs or more are asked for (negative binomial). `wide`: variance over mean, less 1."""
    shape = np.maximum(mean, 1e-9) / wide
    return np.asarray(
        np.where(packs <= 0, 1.0, 1.0 - betainc(shape, np.maximum(packs, 1e-9), 1 / (1 + wide)))
    )


def missed(packs: Floats, mean: Floats, wide: Floats) -> Floats:
    """How many are asked for in vain, on average, when so many packs are there."""
    shape = np.maximum(mean, 1e-9) / wide
    more = np.where(packs <= 0, 1.0, 1.0 - betainc(shape + 1, np.maximum(packs, 1e-9), 1 / (1 + wide)))
    return np.maximum(mean * more - packs * at_least(packs + 1, mean, wide), 0.0)


@dataclass(frozen=True, slots=True, eq=False)
class Need:
    """What will be asked for, J x S, and what comes of a pack at a certain place on the shelf."""

    ahead: Outlook  # from tomorrow on
    shelves: Shelves
    until: Floats  # J x S x D+1: packs asked for before each of the coming mornings
    miss: Floats  # what is lost with a sale, beyond the cost of the pack

    @classmethod
    def of(cls, ahead: Outlook, shelves: Shelves) -> "Need":
        until = np.zeros((*ahead.per_day.shape[:2], ahead.per_day.shape[2] + 1))
        np.cumsum(ahead.per_day, axis=2, out=until[:, :, 1:])
        miss = ahead.net - shelves.cost_fils[:, None] - (1 - ahead.reach[:, None]) * ahead.margin
        return cls(ahead, shelves, until, np.maximum(miss, 0.0))

    def before(self, days: Ints) -> tuple[Floats, Floats]:
        """J x S each: packs asked for in the first so many days (J) from tomorrow on, and how unsure that is."""
        rows = np.arange(len(days))
        mean = self.until[rows, :, np.minimum(days, self.until.shape[2] - 1)]
        doubt = self.ahead.level_sd**2 + DRIFT**2
        return mean, self.ahead.spread[:, None] - 1 + mean * doubt + 1e-6

    def weeks(self, packs: Floats) -> Floats:
        """J x S x n: how long the pack at that place will lie there, at most a year."""
        end = self.until.shape[2] - 1
        days = (self.until[:, :, None, :] < packs[..., None]).sum(axis=3)
        a_day = np.maximum((self.until[:, :, end] - self.until[:, :, end - 7]) / 7, 1e-3)[..., None]
        later = np.maximum(packs - self.until[:, :, end, None], 0) / a_day
        return np.asarray(np.minimum((np.minimum(days, end) + later) / 7, 52.0))

    def worth(self, packs: Floats) -> Floats:
        """J x S x n: what the pack at each of these places is worth. The first ones are sold first."""
        mean, wide = (part[..., None] for part in self.before(self.shelves.next_days[:, 0]))
        sold = at_least(packs, mean, wide)
        # Perhaps the next delivery does not fill the shelf: a supplier lets the shop down, or it was planned long ago
        # how much comes. Then a pack is also good for what is asked for until the one after it.
        mean, wide = (part[..., None] for part in self.before(self.shelves.next_days[:, 1]))
        later = at_least(packs + self.shelves.planned[..., None], mean, wide)
        sold = np.maximum(sold, np.where(self.shelves.is_planned, 1.0, NOTHING_COMES)[:, None, None] * later)
        cost = self.shelves.cost_fils[:, None, None]
        return np.asarray(
            sold * (self.miss[..., None] + cost) + (1 - sold) * cost * (1 - HOLDING * self.weeks(packs))
        )

    def enough(self) -> Floats:
        """J x S: what a store will sell in four weeks, or until the delivery after next if that is later. More than
        that is too much, and nobody gets more than that from another store."""
        four_weeks, _ = self.before(np.full(len(self.miss), ENOUGH_DAYS))
        after_next, _ = self.before(self.shelves.next_days[:, 1])
        return np.maximum(four_weeks, after_next - self.shelves.planned)


@dataclass(frozen=True, slots=True, eq=False)
class Goods:
    """The lines of a `Trade`: which product each one is, and how many of its packs a bundle has."""

    product: Ints
    bundle: Ints
    days_left: Ints  # of fresh packs, tomorrow morning; 0 for what keeps
    trade: Trade

    def best_line(self) -> Floats:
        """J x S x S: the most that a line can bring from one store to the other, the lorry not counted."""
        most = np.zeros((self.product.size, *self.trade.road.shape))
        for bundles in range(1, STEPS + 1):
            there = np.isfinite(self.trade.give[:, :, bundles - 1])
            lost = np.where(there, self.trade.lost[:, :, bundles], np.inf)
            won = np.where(
                np.isfinite(self.trade.take[:, :, bundles - 1]), self.trade.won[:, :, bundles], -np.inf
            )
            most = np.maximum(most, won[:, None, :] - lost[:, :, None])
        return most

    def worth_a_line(self) -> "Goods":
        """Without everything that no pair of stores would exchange."""
        lines = np.flatnonzero(self.best_line().max(axis=(1, 2)) >= LEAST_LINE_FILS)
        return Goods(self.product[lines], self.bundle[lines], self.days_left[lines], self.trade.some(lines))


def _dry_goods(need: Need, road: Floats) -> Goods:
    """Everything that keeps. Where only a few packs could help they move one by one, else in bundles."""
    shelves, stock = need.shelves, np.floor(need.shelves.stock)
    keeps = np.ones(len(stock), dtype=np.bool_)
    keeps[shelves.fresh] = False
    mean, wide = need.before(shelves.next_days[:, 0])
    later, wide_later = need.before(shelves.next_days[:, 1])
    lack = np.maximum(
        mean + np.sqrt(mean * (1 + wide)),
        (later + np.sqrt(later * (1 + wide_later)) - shelves.planned) * shelves.is_planned[:, None],
    )
    most = np.minimum(np.maximum(lack - stock, 0).max(axis=1), np.maximum(stock - mean, 0).max(axis=1))
    bundle = np.maximum(np.ceil(most / STEPS), 1).astype(np.int64)
    steps, size = np.arange(STEPS), bundle[:, None, None]
    # A bundle is worth what the pack in its middle is worth, times its packs.
    last = stock[..., None] - steps * size - (size - 1) / 2
    first = stock[..., None] + steps * size + (size + 1) / 2
    there = (steps + 1) * size <= stock[..., None]
    give = np.where(there, size * (need.worth(np.maximum(last, 0)) + HANDLING_FILS), np.inf)
    room = stock[..., None] + (steps + 1) * size <= np.ceil(need.enough())[..., None]
    take = np.where(room, size * need.worth(first), -np.inf)
    trade = Trade(
        np.maximum.accumulate(give, axis=2)[keeps],
        np.minimum.accumulate(take, axis=2)[keeps],
        (bundle / shelves.per_crate)[keeps],
        road,
    )
    product = np.flatnonzero(keeps)
    return Goods(product, bundle[keeps], np.zeros_like(product), trade)


def _fresh_goods(need: Need, ways: Ways, ages: Ints, front: float, road: Floats) -> Goods:
    """The oldest packs of each fresh product that will still be there tonight and would not be sold in time. One line
    for each product and number of days that they have left. At home they are worth what the best markdowns make of
    them; elsewhere they go to those who take the pack in front, at the full price, and save a newer one."""
    batches, stores = ways.batches, ages.shape[1]
    tonight = np.floor(ways.plan.left[np.arange(batches.last.size), batches.last - 1] + 0.5).astype(np.int64)
    some = np.flatnonzero((batches.last > 1) & (tonight > 0))
    some = some[np.argsort(batches.last[some], kind="stable")]  # the oldest first
    _, oldest = np.unique(batches.row[some] * stores + batches.store[some], return_index=True)
    some = some[oldest]
    kinds, line = np.unique(
        np.stack([batches.row[some], batches.last[some] - 1]), axis=1, return_inverse=True
    )
    row, left = kinds
    line, store, packs = line.ravel(), batches.store[some], tonight[some]
    product = need.shelves.fresh[row]
    most = np.zeros(row.size, dtype=np.int64)
    np.maximum.at(most, line, packs)
    bundle = np.maximum(np.ceil(most / STEPS), 1).astype(np.int64)
    steps = np.arange(STEPS)

    give = np.full((row.size, stores, STEPS), np.inf)
    size = bundle[line][:, None]
    from_here, down_to = packs[:, None] - steps * size, packs[:, None] - (steps + 1) * size
    money = ways.tomorrow[some]
    loses = np.take_along_axis(money, np.maximum(from_here, 0), axis=1)
    loses -= np.take_along_axis(money, np.maximum(down_to, 0), axis=1)
    give[line, store] = np.where(down_to >= 0, loses + size * HANDLING_FILS, np.inf)

    # Who comes tomorrow and until the last day of these packs, and takes the oldest one? There may be old ones already.
    asked = front * need.until[product, :, np.minimum(left, need.until.shape[2] - 1)]
    today = front * need.ahead.per_day[product][:, :, 0]
    upto = np.cumsum(ages, axis=2)
    before = np.maximum(upto[row, :, left] - np.maximum(upto[row, :, 0], today), 0)
    wide = need.ahead.spread[product][:, None] - 1 + 1e-6
    wide = wide + asked * (need.ahead.level_sd[product] ** 2 + DRIFT**2)
    place = before[..., None] + steps * bundle[:, None, None] + (bundle[:, None, None] + 1) / 2
    in_time = at_least(place, asked[..., None], wide[..., None])
    cost = need.shelves.cost_fils[product][:, None, None]
    take = bundle[:, None, None] * cost * (in_time * KEEPS - (1 - in_time) * THROWING_AWAY)
    trade = Trade(np.maximum.accumulate(give, axis=2), take, bundle / need.shelves.per_crate[product], road)
    return Goods(product, bundle, left, trade)


def _together(one: Goods, other: Goods) -> Goods:
    trade = Trade(
        np.concatenate([one.trade.give, other.trade.give]),
        np.concatenate([one.trade.take, other.trade.take]),
        np.concatenate([one.trade.crates, other.trade.crates]),
        one.trade.road,
    )
    return Goods(
        np.concatenate([one.product, other.product]),
        np.concatenate([one.bundle, other.bundle]),
        np.concatenate([one.days_left, other.days_left]),
        trade,
    )


# ---------------------------------------------------------------- the plan of a night


def propose(need: Need, ways: Ways, ages: Ints, front: float) -> BalancePlan:
    """`ways`: the markdowns of the day as they are planned; `ages` (F x S x A): the fresh packs of this morning;
    `front`: share of the buyers at the full price who take the oldest pack."""
    shelves = need.shelves
    road = np.rint(EVENING_FILS + KILOMETRE_FILS * shelves.kilometres)
    goods = _together(_dry_goods(need, road), _fresh_goods(need, ways, ages, front, road))
    goods = goods.worth_a_line()
    plan = choose(replace(goods.trade, road=road + LEAST_LORRY_FILS))
    gains = np.rint(line_gains(goods.trade, plan.lorries, plan.load))
    lorries = [
        _lorry(shelves, goods, pair, *line)
        for pair, *line in zip(plan.lorries, plan.load, gains, strict=True)
    ]
    lorries.sort(key=lambda lorry: -lorry.gain_fils)

    moves = np.zeros(shelves.stock.shape)
    for lorry in lorries:
        for line in lorry.lines:
            moves[line.product, lorry.from_store] -= line.units
            moves[line.product, lorry.to_store] += line.units
    cases, too_much, lost = _surpluses(need, ways, goods, lorries)
    mean, wide = need.before(shelves.next_days[:, 0])
    return BalancePlan(
        lorries=tuple(lorries),
        cases=cases,
        too_much=too_much,
        short=(mean > shelves.stock + 0.5).sum(axis=0).astype(np.int64),
        worth_fils=np.rint(lost + (need.miss * missed(shelves.stock, mean, wide)).sum(axis=0)).astype(
            np.int64
        ),
        empty_percent=_empty_percent(need, shelves.stock + moves),
        empty_without_percent=_empty_percent(need, shelves.stock),
    )


def _lorry(shelves: Shelves, goods: Goods, pair: Pair, load: Ints, gains: Floats) -> Lorry:
    lines = tuple(
        LorryLine(
            product=int(goods.product[line]),
            units=int(load[line] * goods.bundle[line]),
            crates=float(load[line] * goods.trade.crates[line]),
            gain_fils=int(gains[line]),
        )
        for line in sorted(np.flatnonzero(load), key=lambda one: -gains[one])
    )
    cost = int(goods.trade.road[pair])
    return Lorry(
        from_store=pair[0],
        to_store=pair[1],
        kilometres=float(shelves.kilometres[pair]),
        crates=sum(line.crates for line in lines),
        crates_max=CRATES,
        cost_fils=cost,
        gain_fils=sum(line.gain_fils for line in lines) - cost,
        lines=lines,
    )


def _empty_percent(need: Need, stock: Floats) -> float:
    """The part of the coming week for which a shelf is empty, over all products and stores. After the next delivery it
    is as it usually is."""
    days = np.minimum(need.shelves.next_days[:, 0], 7)
    mean, wide = need.before(days)
    until_then = missed(stock, mean, wide) / np.maximum(mean, 1e-9) * days[:, None]
    return float((until_then + need.shelves.empty_share * (7 - days)[:, None]).mean() / 7 * 100)


@dataclass(frozen=True, slots=True)
class Surplus:
    """More of a product than a store will sell in time, and what these packs still bring there."""

    product: int
    store: int
    units: int
    wait: float
    mark_down: float


def _surpluses(
    need: Need, ways: Ways, goods: Goods, lorries: Sequence[Lorry]
) -> tuple[tuple[StockCase, ...], Ints, Floats]:
    """The cases, those on a lorry first and then the largest ones; how many there are in each store, and what they
    lose there (S)."""
    stores, cost = need.miss.shape[1], need.shelves.cost_fils
    found = {(one.product, one.store): one for one in (*_dry_surpluses(need), *_fresh_surpluses(need, ways))}
    number, lost = np.zeros(stores, dtype=np.int64), np.zeros(stores)
    for one in found.values():
        number[one.store] += 1
        lost[one.store] += one.units * int(cost[one.product]) - max(one.wait, one.mark_down)

    cases: dict[tuple[int, int], StockCase] = {}
    for lorry in lorries:
        kept = lorry.gain_fils / (lorry.gain_fils + lorry.cost_fils)  # each line pays its part of the lorry
        for line in lorry.lines:
            place = (line.product, lorry.from_store)
            here = found.get(place)
            if here is not None and place not in cases:
                moving = max(here.wait, here.mark_down) + line.gain_fils * kept
                cases[place] = _case(here, lorry.to_store, moving, "move")
    best = goods.best_line()
    best = np.where(best > 0, best - goods.trade.road, -np.inf)
    line_of = {
        (int(goods.product[line]), int(store)): int(line)
        for line, store in np.argwhere(np.isfinite(goods.trade.give[:, :, 0]))
    }
    for here in sorted(found.values(), key=lambda one: one.wait - one.units * int(cost[one.product])):
        place = (here.product, here.store)
        if len(cases) >= CASES:
            break
        if place not in cases:
            choice: Choice = "mark_down" if here.mark_down > here.wait else "wait"
            others = best[line_of[place], here.store] if place in line_of else np.array([-np.inf])
            to = int(others.argmax())
            if np.isfinite(others[to]):  # but one lorry for these packs alone costs more than it brings
                cases[place] = _case(here, to, max(here.wait, here.mark_down) + float(others[to]), choice)
            else:  # no other store would do better with them
                cases[place] = _case(here, None, None, choice)
    return tuple(cases.values()), number, lost


def _case(here: Surplus, to: int | None, moving: float | None, choice: Choice) -> StockCase:
    return StockCase(
        product=here.product,
        store=here.store,
        units=here.units,
        move_to=to,
        move_fils=None if moving is None else round(moving),
        mark_down_fils=round(here.mark_down),
        wait_fils=round(here.wait),
        choice=choice,
    )


def _dry_surpluses(need: Need) -> list[Surplus]:
    """What keeps, and is more than enough. It is not lost: it only lies there, and saves its cost later."""
    shelves, stock = need.shelves, np.floor(need.shelves.stock)
    # Whoever had to order a whole crate of something slow has done nothing wrong.
    ordered = need.before(shelves.next_days[:, 0])[0] + shelves.per_crate[:, None]
    units = np.floor(np.maximum(stock - np.maximum(need.enough(), ordered), 0))
    units[shelves.fresh] = 0
    points = (np.arange(SAMPLES) + 0.5) / SAMPLES
    wait = need.worth(stock[..., None] - units[..., None] * points + 0.5).mean(axis=2)
    # With a sticker they would go sooner, but for less, and most who take one would have bought another pack.
    like = (1 - USUAL_PERCENT / 100) ** -shelves.category_pull[:, None]
    soon, _ = need.before(np.full(len(units), ENOUGH_DAYS))
    part = np.minimum(1, like * soon / np.maximum(units, 1))
    each = need.ahead.net * (1 - USUAL_PERCENT / 100) - (1 - need.ahead.reach[:, None]) * need.ahead.margin
    mark_down = part * each + (1 - part) * wait
    return [
        Surplus(
            int(j),
            int(s),
            int(units[j, s]),
            float(units[j, s] * wait[j, s]),
            float(units[j, s] * mark_down[j, s]),
        )
        for j, s in np.argwhere(units >= 1)
    ]


def _fresh_surpluses(need: Need, ways: Ways) -> list[Surplus]:
    """Packs that nobody would take in time. They are paid for; if nothing is done, they end in the bin."""
    batches, shape = ways.batches, need.miss.shape
    thrown, gain = np.zeros(shape), np.zeros(shape)
    place = (need.shelves.fresh[batches.row], batches.store)
    np.add.at(thrown, place, ways.nothing.left[:, 0])
    np.add.at(gain, place, np.where(ways.gain >= GAIN_WORTH_A_PLAN, ways.gain, 0))
    units = np.rint(thrown)
    wait = -THROWING_AWAY * need.shelves.cost_fils[:, None] * units
    return [
        Surplus(int(j), int(s), int(units[j, s]), float(wait[j, s]), float(wait[j, s] + gain[j, s]))
        for j, s in np.argwhere(units >= 1)
    ]
