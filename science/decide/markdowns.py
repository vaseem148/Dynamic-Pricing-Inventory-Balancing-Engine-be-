"""Markdowns: how much to take off the packs that go off soon, and on which day.

A batch is the packs of one product in one store with the same last day. How many will be asked for tomorrow is not
known, only how likely each number is. So the best percentage is worked out backwards from the last day, for every
number of packs that may be left on every morning (dynamic programming). A percentage never goes down again: nobody
takes a sticker off, and people would only learn to wait.

The steps of a plan are the way through these answers if every day sells what is expected of it. An approved plan is not
followed blindly: every evening the service asks again, with the packs that are really left, and the coming steps may
change. They never go above the highest percentage of the plan that a person has approved: from then on the service
hands it in as the `ceiling` of these packs, and what is on the stickers already as their `floor`.

Money means what a decision changes. The packs are paid for already, so a pack brings what the till keeps of its price
without VAT, and nothing when it is thrown away; that even costs something. Taken off is what the full-price packs
beside it lose. Somebody who picks an old pack at the full price leaves a newer one, which only saves its cost. Most who
take a reduced pack would have bought another one of the group, whose margin is lost. That is why 30 percent off
everything that is old costs more than it has to, and why a pack that will be sold anyway gets no sticker.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import betainc, gammaln

from science.catalogue.arrays import shelf
from science.decide.outlook import KEEPS, THROWING_AWAY, net, outlook
from science.learn.expect import SAME_PRODUCT, beside_a_pile
from science.money import reduced_price
from science.old_rule import USUAL_PERCENT, usual_days
from science.types import (
    LOOK_DAYS,
    Books,
    Bools,
    Floats,
    Ints,
    Learned,
    MarkdownPlan,
    MarkdownStep,
    MarkdownWay,
)

Places = NDArray[np.int8]  # places in PERCENTS

PERCENTS: Ints = np.array([0, 10, 20, 25, 30, 40, 50, 60], dtype=np.int64)
LOOK_AHEAD = 7  # days left; nobody has to worry about a pack that keeps longer than that
WASTE_WORTH_A_PLAN = 0.3  # packs that would be thrown away: whatever is sold in time gets no sticker
GAIN_WORTH_A_PLAN = 200.0  # fils more than doing nothing: less is not worth the walk to the shelf
# The most that a plan may need: what more than one batch in twenty of its kind needs in the end. Whoever says yes to a
# plan says yes to that too, or the packs of a bad day could not be helped any more.
NEEDED_ONCE_IN = 0.05
SAME = 1e-6  # fils: answers that are no further apart are equal, and the smaller percentage wins


# ---------------------------------------------------------------- the core: arrays in, arrays out


@dataclass(slots=True, eq=False)
class Days:
    """What may happen to some batches. Entry r - 1 of each list is the day on which a pack has r days left: the last
    day comes first, so batches of any age stand side by side. The batches are sorted by the days they still have, the
    longest first, and a day only has lines for those that are there already: the first B(r) of them. Q is the number
    of percentages to choose from, N the size of the largest batch."""

    chance: Sequence[
        Floats
    ]  # B(r) x Q x N+1: that so many packs are asked for; the last number means "or more"
    worth: Sequence[Floats]  # B(r) x Q: what each pack that is sold on that day brings
    thrown: Floats  # B: what each pack that is left after the last day costs
    sold: list[Floats] = field(init=False)  # B(r) x N+1 x Q: packs sold on average when n lie there

    def __post_init__(self) -> None:
        self.sold = []
        for (
            chance
        ) in self.chance:  # the sum of the chances that more than 0, 1, ... n - 1 packs are asked for
            more = np.maximum(1.0 - np.cumsum(chance[:, :, :-1], axis=2), 0.0)
            sold = np.zeros((chance.shape[0], chance.shape[2], chance.shape[1]))
            sold[:, 1:] = np.cumsum(more, axis=2).transpose(0, 2, 1)
            self.sold.append(sold)

    def always(self, places: Ints) -> "Days":
        """The same days for somebody who has made up his mind: `places` (B x T) says which percentage each day has."""
        chance, worth = [], []
        for column, (some, brings) in enumerate(zip(self.chance, self.worth, strict=True)):
            rows = np.arange(len(some))
            place = places[rows, column]
            chance.append(some[rows, place][:, None])
            worth.append(brings[rows, place][:, None])
        return Days(chance, worth, self.thrown)


@dataclass(frozen=True, slots=True, eq=False)
class Answers:
    """For each day (r - 1), batch, number of packs in the morning and percentage on the sticker so far."""

    choice: Sequence[Places]  # B(r) x N+1 x Q: the best percentage
    each: Sequence[
        Floats
    ]  # B(r) x N+1 x Q: money with this percentage on that day and the best ones afterwards


@dataclass(frozen=True, slots=True, eq=False)
class Course:
    """What is to be expected if somebody deals with the batches in a certain way. Column r - 1 of each table is the day
    with r days left."""

    sold: Floats  # B x T
    left: Floats  # B x T: at closing time
    money: Floats  # B
    at_the_end: Floats  # B x N+1: chance of so many packs at closing time of the last day
    stickers: Floats  # B x Q: chance that this is the highest percentage that the packs ever get


def best_answers(days: Days, highest: Ints) -> Answers:
    """Backwards from the last day. `highest` (B): place in PERCENTS of the most that may come off."""
    _, places, size = days.chance[0].shape
    after = -days.thrown[:, None, None] * np.arange(size)[:, None] * np.ones(places)
    choices, each = [], []
    for chance, worth, sold in zip(days.chance, days.worth, days.sold, strict=True):
        there = len(chance)
        after = after[:there]
        money = sold * worth[:, None, :]
        for asked in range(size - 1):
            money[:, asked + 1 :] += chance[:, None, :, asked] * after[:, 1 : size - asked]
        money[np.broadcast_to(np.arange(places) > highest[:there, None, None], money.shape)] = -np.inf
        choice = np.full(money.shape, places - 1, dtype=np.int8)
        after = money.copy()
        for place in range(places - 2, -1, -1):  # the best of this percentage and all the higher ones
            here = money[..., place] >= after[..., place + 1] - SAME
            after[..., place] = np.where(here, money[..., place], after[..., place + 1])
            choice[..., place] = np.where(here, place, choice[..., place + 1])
        choices.append(choice)
        each.append(money)
    return Answers(choices, each)


def expect(days: Days, units: Ints, start: Ints, choice: Sequence[Places] | None = None) -> Course:
    """Forwards from today: what these choices lead to; None if there is nothing to choose. `start` (B): place in
    PERCENTS of what is on the sticker now. A batch joins on the day on which it has as many days left as today."""
    batches, longest = len(units), len(days.chance)
    _, places, size = days.chance[0].shape
    sold, left, money = np.zeros((batches, longest)), np.zeros((batches, longest)), np.zeros(batches)
    lies = np.zeros((batches, size, places))  # the chance of so many packs with that sticker
    stickers = np.zeros((batches, places))
    lies[np.arange(batches), units, start] = 1.0
    for column in range(longest - 1, -1, -1):
        chance = days.chance[column]
        there = slice(0, len(chance))
        now = lies[there]
        if choice is not None:
            now = np.stack([(now * (choice[column] == place)).sum(axis=2) for place in range(places)], axis=2)
        day = (now * days.sold[column]).sum(axis=1)
        sold[there, column] = day.sum(axis=1)
        money[there] += (day * days.worth[column]).sum(axis=1)
        then = np.zeros_like(now)
        for asked in range(size - 1):
            then[:, 1 : size - asked] += now[:, asked + 1 :] * chance[:, None, :, asked]
        # Where the last pack is sold the sticker does not matter any more: only those with packs go on.
        stickers[there] += now.sum(axis=1) - then[:, 1:].sum(axis=1)
        then[:, 0] = 0
        lies[there] = then
        left[there, column] = then.sum(axis=2) @ np.arange(size)
    at_the_end = lies.sum(axis=2)
    at_the_end[:, 0] = 1 - at_the_end[:, 1:].sum(axis=1)
    return Course(sold, left, money - left[:, 0] * days.thrown, at_the_end, stickers + lies.sum(axis=1))


def steps_if_as_expected(days: Days, answers: Answers, units: Ints, start: Ints) -> tuple[Ints, Floats]:
    """B x T each: the place in PERCENTS and the packs in the morning, if every day sells what is expected of it."""
    now, lies = start.astype(np.int64), units.astype(np.float64)
    steps, mornings = (
        np.zeros((len(units), len(days.chance)), dtype=np.int64),
        np.zeros((len(units), len(days.chance))),
    )
    for column in range(len(days.chance) - 1, -1, -1):
        rows = np.arange(len(days.chance[column]))
        packs = np.floor(lies[rows] + 0.5).astype(np.int64)
        now[rows] = np.where(packs > 0, answers.choice[column][rows, packs, now[rows]], now[rows])
        steps[rows, column], mornings[rows, column] = now[rows], lies[rows]
        whole = lies[rows].astype(np.int64)
        part, table = lies[rows] - whole, days.sold[column]
        more = table[rows, np.minimum(whole + 1, table.shape[1] - 1), now[rows]]
        lies[rows] -= (1 - part) * table[rows, whole, now[rows]] + part * more
    return steps, mornings


# ---------------------------------------------------------------- how many packs are asked for


def asked_for(mean: Floats, spread: Floats, size: int) -> Floats:
    """... x size: the chance that 0, 1, 2 ... packs are asked for, the last number standing for "or more": negative
    binomial. `spread` is variance over mean, and 1 is the Poisson distribution."""
    mean = np.clip(mean, 0.0, 500.0)  # beyond that no batch is ever left
    wide = np.maximum(spread - 1.0, 1e-6)
    shape, ratio = mean / wide, wide / (1.0 + wide)
    chance = np.empty((*mean.shape, size))
    chance[..., 0] = np.exp(-shape * np.log1p(wide))
    for number in range(size - 1):
        chance[..., number + 1] = chance[..., number] * (shape + number) * (ratio / (number + 1))
    chance[..., -1] = np.maximum(1.0 - chance[..., :-1].sum(axis=-1), 0.0)
    return chance


def asked_beyond(mean: Floats, spread: Floats, before: Floats, size: int) -> Floats:
    """The same for those who find that the `before` packs which they would rather have are gone."""
    mean = np.clip(mean, 1e-9, 500.0)
    wide = np.maximum(spread - 1.0, 1e-6)
    shape, keep = mean / wide, 1.0 / (1.0 + wide)
    number = before[..., None] + np.arange(size)
    log = gammaln(number + shape[..., None]) - gammaln(shape)[..., None] - gammaln(number + 1.0)
    log += (shape * np.log(keep))[..., None] + number * np.log1p(-keep)[..., None]
    chance: Floats = np.exp(log)
    chance[..., 0] = betainc(shape, before + 1.0, keep)  # so many or fewer: nobody is left for this batch
    chance[..., -1] = np.maximum(1.0 - chance[..., :-1].sum(axis=-1), 0.0)
    return chance


def together(one: Floats, other: Floats) -> Floats:
    """The chances of the sum of two such numbers that have nothing to do with each other."""
    size = one.shape[-1]
    both = np.zeros_like(one)
    for number in range(size - 1):
        both[..., number : size - 1] += one[..., number, None] * other[..., : size - 1 - number]
    both[..., -1] = np.maximum(1.0 - both[..., :-1].sum(axis=-1), 0.0)
    return both


# ---------------------------------------------------------------- the shelf and who buys from it


@dataclass(frozen=True, slots=True, eq=False)
class FreshShelf:
    """The fresh goods on the morning of the first day: the fresh products (F) by store (S)."""

    life: Ints  # F: days on sale from the morning on which a pack comes
    ages: Ints  # F x S x A: packs by the days they still have
    floor: Ints  # F x S x A: percent on their stickers already
    ceiling: Ints  # F x S x A: the most that may come off
    morning: Floats  # F x S x D: packs that usually lie there after the delivery, on each of the coming days
    price_fils: Ints  # F x S
    cost_fils: Floats  # F


@dataclass(frozen=True, slots=True, eq=False)
class Demand:
    """What the shop expects for the coming days, at today's prices and with everything on the shelf."""

    group: Ints  # F: number of the group
    per_day: Floats  # F x S x D: packs of the product
    doubt: Floats  # F x S: variance of that number beyond pure chance, over its square
    share: Floats  # F x S: the product's part of what its group sells
    margin: Floats  # F x S: what is lost with a full-price pack of the group that is not sold, in fils
    reach: Floats  # F: how much of a gain comes from outside the group
    pull: Floats  # F: how strongly a reduced price draws
    pull_sd: Floats  # F
    stale: Floats  # F: dislike for each day nearer to the end
    front: float  # share of the full-price buyers who take the oldest pack


@dataclass(frozen=True, slots=True, eq=False)
class Batches:
    """One line for each batch, those with the most days left first."""

    row: Ints  # of the product among the fresh ones
    store: Ints
    units: Ints
    last: Ints  # days left: 1 on the last day
    start: Ints  # place in PERCENTS of what is on the sticker
    highest: Ints  # place in PERCENTS of the most that may come off

    def some(self, which: Ints | Bools | slice) -> "Batches":
        parts = (self.row, self.store, self.units, self.last, self.start, self.highest)
        return Batches(*(part[which] for part in parts))


@dataclass(frozen=True, slots=True, eq=False)
class Part:
    """Batches of about the same size, and how they sell without a sticker."""

    index: Ints  # their places among all batches
    batches: Batches
    size: int
    chance: Sequence[Floats]  # by days left, B(r) x N+1
    worth: Sequence[Floats]  # by days left, B(r)

    def some(self, which: Bools) -> "Part":
        chance = [one[which[: len(one)]] for one in self.chance]
        worth = [one[which[: len(one)]] for one in self.worth]
        longest = sum(len(one) > 0 for one in chance)
        return Part(self.index[which], self.batches.some(which), self.size, chance[:longest], worth[:longest])


@dataclass(frozen=True, slots=True, eq=False)
class Beside:
    """The other piles of reduced packs in the same group, as they are planned at the moment. B x T by days left."""

    crowd: Floats  # what they add to the group, 1 being all its full-price packs together
    worth: Floats  # what one of their packs brings


def batches_on(goods: FreshShelf, days: int) -> Batches:
    """Every batch that has at most so many days left."""
    row, store, age = np.nonzero(goods.ages[:, :, :days])
    order = np.argsort(-age, kind="stable")
    row, store, age = row[order], store[order], age[order]
    start = np.searchsorted(PERCENTS, goods.floor[row, store, age])
    highest = np.searchsorted(PERCENTS, goods.ceiling[row, store, age], side="right") - 1
    return Batches(row, store, goods.ages[row, store, age], age + 1, start, np.maximum(highest, start))


def without_stickers(
    goods: FreshShelf, demand: Demand, batches: Batches, crowd: Floats | None = None
) -> list[Part]:
    """The batches in parts, small ones together and large ones together: most have a few packs, and only those with
    forty need a table for forty. `crowd`: the reduced piles beside them, as in `Beside`."""
    parts, below = [], 0
    for most in (2, 4, 8, 16, 32, 64, 128, 10_000):
        index = np.flatnonzero((batches.units > below) & (batches.units <= most))
        below = most
        if index.size:
            some, near = batches.some(index), None if crowd is None else crowd[index]
            size, longest = int(some.units.max()) + 1, int(some.last.max())
            days = [_at_full_price(goods, demand, some, left, size, near) for left in range(1, longest + 1)]
            parts.append(Part(index, some, size, [day[0] for day in days], [day[1] for day in days]))
    return parts


def _at_full_price(
    goods: FreshShelf, demand: Demand, batches: Batches, left: int, size: int, crowd: Floats | None
) -> tuple[Floats, Floats]:
    """The chances (B(r) x N+1) and the worth (B(r)) of packs without a sticker, `left` days before their end. Some
    people take the oldest pack; the others take the newest ones for as long as there are any."""
    some = batches.some(slice(0, int((batches.last >= left).sum())))
    row, store, ahead = some.row, some.store, some.last - left
    plain = goods.ages * (goods.floor == 0)
    upto = np.zeros((*plain.shape[:2], plain.shape[2] + 1), dtype=np.int64)
    np.cumsum(plain, axis=2, out=upto[:, :, 1:])
    older = upto[row, store, some.last - 1]
    newer = upto[row, store, -1] - upto[row, store, some.last]
    # On a later day some of the older packs are sold or gone, and the order rule has filled the shelf up again.
    until = np.zeros((*demand.per_day.shape[:2], demand.per_day.shape[2] + 1))
    np.cumsum(demand.per_day, axis=2, out=until[:, :, 1:])
    in_front, in_the_back = (part * until[row, store, ahead] for part in (demand.front, 1 - demand.front))
    not_over = older - upto[row, store, np.minimum(ahead, some.last - 1)]
    older_then = np.maximum(np.minimum(not_over, older - in_front), 0)
    own = np.maximum(some.units - np.maximum(in_front - older, 0), 0)
    filled_up = goods.morning[row, store, ahead] - older_then - own
    newer_then = np.maximum(np.maximum(newer - in_the_back, filled_up), 0)
    today = ahead == 0

    daily, doubt = demand.per_day[row, store, ahead], demand.doubt[row, store]
    if crowd is not None:  # reduced packs of the group take buyers from everything at the full price
        daily = daily * (1 + crowd[: row.size, left - 1]) ** (demand.reach[row] - 1)
    front, back = demand.front * daily, (1 - demand.front) * daily
    first = asked_beyond(front, 1 + front * doubt, np.where(today, older, np.rint(older_then)), size)
    second = asked_beyond(back, 1 + back * doubt, np.where(today, newer, np.rint(newer_then)), size)
    from_front, from_back = first @ np.arange(size) + 1e-12, second @ np.arange(size)
    # The first leave a newer pack behind. The others would have found none, and some of them had taken a neighbour.
    saves = KEEPS * goods.cost_fils[row]
    brings = net(goods.price_fils[row, store]) - (1 - demand.reach[row]) * demand.margin[row, store]
    return together(first, second), (from_front * saves + from_back * brings) / (from_front + from_back)


def liked(demand: Demand, row: Ints, percent: Ints, left: Ints, pull: Floats | None = None) -> Floats:
    """How much people like a pack with a sticker, 1 being the full-price pack beside it."""
    strength = demand.pull[row] if pull is None else pull
    dislike = demand.stale[row] * np.maximum(LOOK_DAYS - left, 0)
    return np.asarray(np.exp(-strength * np.log1p(-percent / 100) - dislike))


def look_ahead(goods: FreshShelf, demand: Demand, part: Part, beside: Beside | None = None) -> Days:
    """How the coming days may go at each percentage. With a sticker the packs are one more thing to choose, beside the
    full-price packs of the group and beside its other piles. They take most from full packs of their own product."""
    chance, worth = [], []
    for left in range(1, len(part.chance) + 1):
        some = part.batches.some(slice(0, len(part.chance[left - 1])))
        row, store = some.row, some.store
        price = goods.price_fils[row, store][:, None]
        daily, share = (
            demand.per_day[row, store, some.last - left][:, None],
            demand.share[row, store][:, None],
        )
        doubt, reach = demand.doubt[row, store][:, None], demand.reach[row][:, None]
        piles = np.zeros_like(share) if beside is None else beside.crowd[: row.size, left - 1, None]
        # What is lost with a full pack of the same product, and with those of its neighbours for each one of its own.
        same = net(price) - KEEPS * goods.cost_fils[row][:, None]
        neighbours = demand.margin[row, store][:, None] / share - same
        if beside is not None:
            neighbours = neighbours + piles / share * beside.worth[: row.size, left - 1, None]
        # The unknown pull is taken as two possible ones, a standard deviation below and above the best guess.
        asked = np.zeros((row.size, PERCENTS.size - 1, part.size))
        wanted, costs = np.zeros(asked.shape[:2]), np.zeros(asked.shape[:2])
        without = (1 + piles) ** (reach - 1)
        for side in (-1, 1):
            pull = np.maximum(demand.pull[row] + side * demand.pull_sd[row], 0.3)[:, None]
            like = liked(demand, row[:, None], PERCENTS[1:], np.asarray(left), pull)
            pile, own, others = beside_a_pile(like, share, reach, piles)
            asked += asked_for(daily * pile, 1 + daily * pile * doubt, part.size) / 2
            wanted += pile / 2
            costs += ((without - own) * same + (without - others) * neighbours) / 2
        brings = net(reduced_price(price, PERCENTS[1:])) - costs / np.maximum(wanted, 1e-12)
        chance.append(np.concatenate([part.chance[left - 1][:, None], asked], axis=1))
        worth.append(np.concatenate([part.worth[left - 1][:, None], brings], axis=1))
    return Days(chance, worth, THROWING_AWAY * goods.cost_fils[part.batches.row])


# ---------------------------------------------------------------- plans that know of each other


@dataclass(slots=True, eq=False)
class Ways:
    """What was worked out for the batches that need a plan. Tables are B x T by days left."""

    batches: Batches
    decided: Bools  # B: somebody has already said how much may come off
    steps: Ints  # places in PERCENTS
    limit: Ints  # B: place in PERCENTS of the most that may be needed if fewer are sold than expected
    plan: Course
    usual: Course
    nothing: Course
    today: Floats  # B x Q: money with each percentage today and the best ones afterwards
    today_sold: Floats  # B x Q
    tomorrow: Floats  # B x N+1: money from tomorrow on, if so many packs are left tonight; 0 on the last day

    @property
    def gain(self) -> Floats:
        return self.plan.money - self.nothing.money


def _tables(count: int, longest: int, size: int) -> Course:
    return Course(
        np.zeros((count, longest)),
        np.zeros((count, longest)),
        np.zeros(count),
        np.zeros((count, size)),
        np.zeros((count, PERCENTS.size)),
    )


def _put(whole: Course, index: Ints, part: Course) -> None:
    whole.sold[index, : part.sold.shape[1]] = part.sold
    whole.left[index, : part.left.shape[1]] = part.left
    whole.money[index] = part.money
    whole.at_the_end[index, : part.at_the_end.shape[1]] = part.at_the_end
    whole.stickers[index, : part.stickers.shape[1]] = part.stickers


def piles(
    goods: FreshShelf, demand: Demand, batches: Batches, steps: Ints, mornings: Floats, before: Beside | None
) -> Beside:
    """What the reduced piles of its group in the store are to each batch, on each of its days; its own is no other.
    If all plans gave way to each other at once, nobody would be left: so each round only goes half of the way from
    what they were `before`."""
    row, store, percent = batches.row, batches.store, PERCENTS[steps]
    left = np.arange(1, steps.shape[1] + 1)
    like = liked(demand, row[:, None], percent, left) * (percent > 0) * np.minimum(mornings, 1.0)
    more = demand.share[row, store][:, None] * (
        (1 + like) ** (1 - SAME_PRODUCT) - 1
    )  # see learn's `beside_a_pile`
    worth = more * net(goods.price_fils[row, store][:, None] * (100 - percent) / 100)
    # From days left to days from today, summed over the piles of the group, and back again.
    line, column = np.nonzero(left <= batches.last[:, None])
    where = (demand.group[row[line]], store[line], batches.last[line] - 1 - column)
    here = (line, column)
    crowd, money = np.zeros(steps.shape), np.zeros(steps.shape)
    for one, others in ((more, crowd), (worth, money)):
        together_there = np.zeros((int(demand.group.max()) + 1, demand.share.shape[1], steps.shape[1]))
        np.add.at(together_there, where, one[here])
        others[here] = np.maximum(together_there[where] - one[here], 0.0)
    each = money / np.maximum(crowd, 1e-9)
    return Beside(crowd / 2 if before is None else (before.crowd + crowd) / 2, each)


ROUNDS = 2  # how often the plans look at each other before they are settled


def settle(goods: FreshShelf, demand: Demand, largest_percent: int = int(PERCENTS[-1])) -> Ways:
    """The best plan for each batch that would not be sold in time, and beside it the usual rule and doing nothing. The
    piles of a group take buyers from each other and from the full-price packs, so there are a few rounds in which each
    plan looks at the others."""
    batches = batches_on(goods, LOOK_AHEAD)
    count, longest = batches.units.size, int(batches.last.max(initial=1))
    size = int(batches.units.max(initial=0)) + 1
    decided = (batches.start > 0) | (
        goods.ceiling[batches.row, batches.store, batches.last - 1] < largest_percent
    )
    old_rule = np.arange(1, longest + 1) <= usual_days(goods.life)[batches.row][:, None]
    old_places = old_rule * int(np.searchsorted(PERCENTS, USUAL_PERCENT))
    beside: Beside | None = None
    for turn in range(ROUNDS):
        last_turn = turn == ROUNDS - 1
        risky, steps, mornings = (
            decided.copy(),
            np.zeros((count, longest), dtype=np.int64),
            np.zeros((count, longest)),
        )
        plan, usual, nothing = (_tables(count, longest, size) for _ in range(3))
        today, today_sold = (np.zeros((count, PERCENTS.size)) for _ in range(2))
        tomorrow, limit, nothing_brings = np.zeros((count, size)), batches.start.copy(), np.zeros(count)
        for whole in without_stickers(goods, demand, batches, None if beside is None else beside.crowd):
            thrown = THROWING_AWAY * goods.cost_fils[whole.batches.row]
            alone = Days(
                [one[:, None] for one in whole.chance], [one[:, None] for one in whole.worth], thrown
            )
            course = expect(alone, whole.batches.units, np.zeros(whole.index.size, dtype=np.int64))
            nothing_brings[whole.index] = course.money
            risky[whole.index] |= course.left[:, 0] >= WASTE_WORTH_A_PLAN
            if not risky[whole.index].any():
                continue
            part = whole.some(risky[whole.index])
            index, some = part.index, part.batches
            near = None if beside is None else Beside(beside.crowd[index], beside.worth[index])
            days = look_ahead(goods, demand, part, near)
            answers = best_answers(days, some.highest)
            way, lies = steps_if_as_expected(days, answers, some.units, some.start)
            steps[index, : way.shape[1]], mornings[index, : way.shape[1]] = way, lies
            for left in np.unique(some.last):
                first = np.flatnonzero(some.last == left)
                today[index[first]] = answers.each[left - 1][first, some.units[first]]
                today_sold[index[first]] = days.sold[left - 1][first, some.units[first]]
                if left > 1 and last_turn:
                    open_then = np.arange(PERCENTS.size) >= way[first, left - 1][:, None, None]
                    money = np.where(open_then, answers.each[left - 2][first], -np.inf).max(axis=2)
                    tomorrow[index[first], : part.size] = money
            if last_turn:
                stay = np.repeat(some.start[:, None], way.shape[1], axis=1)
                old = np.maximum(old_places[index][:, : way.shape[1]], stay)
                none = np.zeros_like(some.start)
                _put(plan, index, expect(days, some.units, some.start, answers.choice))
                _put(usual, index, expect(days.always(old), some.units, none))
                _put(nothing, index, expect(days.always(stay), some.units, none))
                needed = plan.stickers[index][:, ::-1].cumsum(axis=1)[:, ::-1] >= NEEDED_ONCE_IN
                limit[index] = np.where(needed, np.arange(PERCENTS.size), 0).max(axis=1)
        allowed = np.arange(PERCENTS.size) >= batches.start[:, None]
        gain = np.where(allowed, today, -np.inf).max(axis=1) - nothing_brings
        planned = risky & ((gain >= GAIN_WORTH_A_PLAN) | (batches.start > 0))
        if not last_turn:
            beside = piles(goods, demand, batches, np.where(planned[:, None], steps, 0), mornings, beside)
    some_of = np.flatnonzero(risky)
    limit = np.minimum(np.maximum(limit, steps.max(axis=1, initial=0)), batches.highest)
    return Ways(
        batches.some(some_of),
        decided[some_of],
        steps[some_of],
        limit[some_of],
        _some_lines(plan, some_of),
        _some_lines(usual, some_of),
        _some_lines(nothing, some_of),
        today[some_of],
        today_sold[some_of],
        tomorrow[some_of],
    )


def _some_lines(course: Course, lines: Ints) -> Course:
    return Course(
        course.sold[lines],
        course.left[lines],
        course.money[lines],
        course.at_the_end[lines],
        course.stickers[lines],
    )


# ---------------------------------------------------------------- from what was learned to the plans of a morning


def what_is_expected(
    learned: Learned, books: Books, price_fils: Ints, cost_fils: Ints, days: int = LOOK_AHEAD
) -> Demand:
    """The fresh goods of the coming days at these prices (J x S), as everybody else expects them too."""
    goods = shelf()
    fresh, category = goods.fresh, goods.category_of[goods.fresh]
    everything = outlook(learned, books, price_fils, cost_fils, days)
    usual = everything.per_day[fresh].mean(axis=2)
    return Demand(
        group=goods.group_of[fresh],
        per_day=everything.per_day[fresh],
        doubt=(everything.spread[fresh, None] - 1) / usual + everything.level_sd[fresh] ** 2,
        share=everything.share[fresh],
        margin=everything.margin[fresh],
        reach=everything.reach[fresh],
        pull=learned.markdown_pull[category],
        pull_sd=learned.markdown_pull_sd[category],
        stale=learned.stale[category],
        front=learned.front,
    )


def propose(
    goods: FreshShelf, demand: Demand, first_day: int, largest_percent: int
) -> tuple[MarkdownPlan, ...]:
    """The plans, the most valuable first. There is one wherever it brings more than doing nothing, and always for packs
    that somebody has decided about: those with a sticker, and those with a limit below that of the rules."""
    ways = settle(goods, demand, largest_percent)
    shown = np.flatnonzero((ways.gain >= GAIN_WORTH_A_PLAN) | ways.decided)
    shown = shown[np.argsort(-ways.gain[shown], kind="stable")]
    return tuple(_plan(goods, demand, ways, int(line), first_day) for line in shown)


def of_the_first_day(goods: FreshShelf, demand: Demand, largest_percent: int) -> Ints:
    """F x S x A: what the same plans take off on their first day. For whoever only wants to do what they say, in half
    the time: no ways are compared and no reasons written down."""
    ways = settle(goods, demand, largest_percent)
    batches, percent = ways.batches, np.zeros_like(goods.ages)
    shown = (ways.gain >= GAIN_WORTH_A_PLAN) | ways.decided
    row, store, left = batches.row[shown], batches.store[shown], batches.last[shown] - 1
    percent[row, store, left] = PERCENTS[ways.steps[shown, left]]
    return percent


def _plan(goods: FreshShelf, demand: Demand, ways: Ways, line: int, first_day: int) -> MarkdownPlan:
    batches = ways.batches
    row, store = int(batches.row[line]), int(batches.store[line])
    units, last, start = int(batches.units[line]), int(batches.last[line]), int(batches.start[line])
    price = int(goods.price_fils[row, store])

    def step(day: int, place: int, sold: float, left: float) -> MarkdownStep:
        percent = int(PERCENTS[place])
        return MarkdownStep(day, percent, reduced_price(price, percent), sold, left)

    def way(code: Literal["plan", "usual", "nothing"], course: Course) -> MarkdownWay:
        return MarkdownWay(
            code,
            round(float(course.money[line])),
            float(course.sold[line].sum()),
            float(course.left[line, 0]),
        )

    choices = range(start, int(batches.highest[line]) + 1)
    sold_today = ways.today_sold[line].tolist()
    return MarkdownPlan(
        product=int(shelf().fresh[row]),
        store=store,
        units=units,
        last_day=first_day + last - 1,
        price_fils=price,
        steps=tuple(
            step(
                first_day + last - left,
                int(ways.steps[line, left - 1]),
                float(ways.plan.sold[line, left - 1]),
                float(ways.plan.left[line, left - 1]),
            )
            for left in range(last, 0, -1)
        ),
        at_most_percent=int(PERCENTS[ways.limit[line]]),
        ways=(way("plan", ways.plan), way("usual", ways.usual), way("nothing", ways.nothing)),
        today=tuple(
            step(first_day, place, sold_today[place], units - sold_today[place]) for place in choices
        ),
        today_money_fils=tuple(round(float(ways.today[line, place])) for place in choices),
        left_at_the_end=tuple(ways.plan.at_the_end[line, : units + 1].tolist()),
        sold_per_day_normally=float(demand.per_day[row, store, 0]),
    )
