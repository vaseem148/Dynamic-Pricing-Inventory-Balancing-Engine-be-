"""One day of shopping.

Every household throws the same dice on the same day whatever the shop does: whether it comes, when, what it wants, and
how much it feels like each product. So two shops can be compared by the same people on the same day.

People come one after the other, and who comes late finds what is left. That is worked out exactly and without a loop
over people: everybody asks for the pack they like best; where more ask than there are packs, the earliest get them and
the others ask for their next best; and so on until nobody is turned away. Somebody who was turned away once can never
get that pack later, because the ones before them keep theirs, so the end is the same as letting them in one by one.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from science.calendar import events_on
from science.market.state import State
from science.market.world import (
    GAIN,
    HOUSEHOLDS,
    IMAGE_PULL,
    IMAGE_SPEED,
    LOSS,
    MARKDOWN_TRUST,
    MEMORY,
    NOTHING,
    PULL_STEP,
    SHOPPERS,
    STALE,
    TASTE_STEP,
    UNIT,
    VISITS_LEAST,
    VISITS_MOST,
    Market,
    Small,
    dice,
    grid,
)
from science.types import LOOK_DAYS, Bools, Floats, G, Ints, J, S

# Shares of the visitors by quarter of the opening time. In Ramadan they come before sunset and late in the evening.
USUAL_HOURS = np.array([0.0, 0.20, 0.40, 0.65, 1.0])
RAMADAN_HOURS = np.array([0.0, 0.10, 0.26, 0.54, 1.0])
QUARTERS = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
# Everything that can be taken has a number: first the full packs, product by product and store by store, then a row
# that stands for "no such product" in groups with fewer products than others, then the piles, and at the end "none".
NO_PRODUCT, PILES = J * S, (J + 1) * S
NEVER_OUT = 1 << 40
BLOCK = 512  # households at a time: small tables stay in the processor's own memory, which is twice as quick
# Of 65536 buyers so many take the pack in front, which is the oldest: one in five. The others look for the newest.
FRONT = 13107

_middle = (np.arange(65536) + 0.5) / 65536
# How much somebody happens to like a thing today: an extreme value for each product, by a table so that it is quick and
# the same everywhere. The chance to choose one of several things then has a formula, which science.market.truth uses.
MOOD: Small = grid(-np.log(-np.log(_middle)), 2**-10).astype(np.float32)


@dataclass(slots=True, eq=False)
class Sold:
    """What went over the till."""

    full: Ints  # J x S: packs at the shelf price
    reduced: Ints  # F x S x A: packs with a markdown, by the days they had left
    left: Ints  # F x S x A: fresh packs that are still there
    open_share: Floats  # J x S
    visits: Ints  # S


def _first_come(worth: Small, pack: Ints, nothing: Small, stock: Ints) -> Ints:
    """Rows are shoppers in the order in which they come, columns what they may take. Returns the pack each one goes
    home with; the last one of `stock` is "none", of which there is always enough."""
    none = stock.size - 1
    rows = np.arange(len(worth))
    best = worth.argmax(axis=1)
    choice = np.where(worth[rows, best] > nothing, pack[rows, best], none)
    asked = np.bincount(choice, minlength=stock.size)
    while True:
        over = asked > stock
        if not over.any():
            return choice
        asking = np.flatnonzero(over[choice])
        order = asking[np.argsort(choice[asking], kind="stable")]
        wanted = choice[order]
        place = np.arange(order.size) - np.searchsorted(wanted, wanted, side="left")
        late = order[place >= stock[wanted]]
        worth[late, best[late]] = -np.inf
        others = worth[late]
        best[late] = again = others.argmax(axis=1)
        value = others[np.arange(late.size), again]
        asked -= np.bincount(choice[late], minlength=stock.size)
        choice[late] = np.where(value > nothing[late], pack[late, again], none)
        asked += np.bincount(choice[late], minlength=stock.size)


def _take(ages: Ints, front: Ints, back: Ints) -> Ints:
    """The packs that are left when `front` were taken from the oldest on and `back` from the newest on."""
    before = np.cumsum(ages, axis=-1) - ages
    left = ages - np.clip(front[..., None] - before, 0, ages)
    behind = np.cumsum(left[..., ::-1], axis=-1)[..., ::-1] - left
    return np.asarray(left - np.clip(back[..., None] - behind, 0, left))


def deviation(market: Market, price_fils: Ints) -> NDArray[np.int16]:
    """J x S: how far a shelf price is from the one people call normal, in steps of UNIT."""
    normal = market.first_log[:, market.shelf.cluster_of]
    return np.asarray(np.rint((np.log(price_fils / 100) - normal) / UNIT), dtype=np.int16)


def rival_index(market: Market, rival_fils: Ints) -> Floats:
    """G: how dear the other shops are at the moment against their usual prices, in log points."""
    known = market.shelf.known
    usual = market.first_log[known].mean(axis=1) + market.stance
    return grid(np.asarray((np.log(rival_fils[:, known] / 100) - usual).mean(axis=0)), 2**-16)


def shopping(market: Market, state: State, price_fils: Ints, percent: Ints, rival_fils: Ints) -> Sold:
    """Lets the day's shoppers in. Changes what people remember in `state`; the shelves are left to the caller."""
    goods, day = market.shelf, state.day
    roll = dice(market.number, SHOPPERS, day)
    here, clock = roll.random(HOUSEHOLDS), roll.random(HOUSEHOLDS)

    # Who may come at all, whatever the shop's name for being dear: only they need dice for what they want.
    usual = market.visit * market.visit_factor[day]
    may = np.flatnonzero(here < usual * VISITS_MOST)
    may = may[np.argsort(clock[may], kind="stable")]
    name = np.clip(np.exp(-IMAGE_PULL * state.image[may].astype(np.float64)), VISITS_LEAST, VISITS_MOST)
    comes = here[may] < usual[may] * name

    shelf_price = deviation(market, price_fils)
    index = rival_index(market, rival_fils).astype(np.float32)
    piles = _pile_up(market, state.ages, percent)
    stock = np.concatenate([piles.full(state).ravel(), np.zeros(S, dtype=np.int64), piles.packs, [NEVER_OUT]])
    first = np.where(goods.slot_used, goods.slots * S, NO_PRODUCT)
    prices = _Prices(np.append(shelf_price.ravel(), np.zeros(S, dtype=np.int16)), index, first)
    asked = [
        _wishes(market, state, day, roll, may[at : at + BLOCK], comes[at : at + BLOCK], prices, piles, stock)
        for at in range(0, max(may.size, 1), BLOCK)
    ]

    # Goods that keep and fresh ones never stand in for each other, so the two crowds can be served one after the other.
    kept, fresh = (_serve([part[side] for part in asked], stock) for side in (0, 1))
    choice, house, in_front = (np.concatenate(pair) for pair in zip(kept, fresh, strict=True))

    # Count, and take the packs from the shelf.
    count = np.bincount(choice, minlength=stock.size)
    sold_full = count[: J * S].reshape(J, S)
    front = np.bincount(choice[in_front], minlength=stock.size)[: J * S].reshape(J, S)[goods.fresh]
    left = _take(state.ages * ~piles.marked, front, sold_full[goods.fresh] - front)
    sold_reduced = np.zeros_like(state.ages)
    sold_reduced[piles.where] = count[PILES:-1]
    left += state.ages * piles.marked - sold_reduced

    hours = np.interp(clock[house], RAMADAN_HOURS if _is_ramadan(day) else USUAL_HOURS, QUARTERS)
    last = np.zeros(stock.size)
    np.maximum.at(last, choice, hours)
    until = np.where(stock > 0, np.where(count == stock, last, 1.0), 0.0)
    open_share = until[: J * S].reshape(J, S)
    by_pile = np.zeros(state.ages.shape)
    by_pile[piles.where] = until[PILES:-1]
    open_share[goods.fresh] = np.maximum(open_share[goods.fresh], by_pile.max(axis=2))

    _remember(market, state, shelf_price, may[comes], index)
    visits = np.bincount(market.store_of[may[comes]], minlength=S)
    return Sold(sold_full, sold_reduced, left, open_share, visits)


def _is_ramadan(day: int) -> bool:
    return any(event in ("ramadan_first", "ramadan_middle", "ramadan_last") for event in events_on(day))


@dataclass(slots=True, eq=False)
class _Piles:
    """Reduced packs are things of their own beside the full ones: a pile for each product, store and days left."""

    fresh: Ints  # F: the products
    where: tuple[Ints, ...]  # fresh row, store and age of each pile
    marked: Bools  # F x S x A
    packs: Ints
    cut: Small  # what the reduced price is worth to somebody with price sensitivity 1
    dislike: Small
    table: Ints  # by place: the piles of a product in a store, -1 for none

    def full(self, state: State) -> Ints:
        """J x S: the packs that are sold at the shelf price."""
        stock = state.stock.copy()
        np.subtract.at(stock, (self.fresh[self.where[0]], self.where[1]), self.packs)
        return stock


def _pile_up(market: Market, ages: Ints, percent: Ints) -> _Piles:
    goods = market.shelf
    marked = (percent > 0) & (ages > 0)
    where = np.nonzero(marked)
    row, at, age = where
    category = goods.category_of[goods.fresh[row]]
    cut = grid(-np.log(1 - percent[where] / 100) * MARKDOWN_TRUST[category], 2**-10)
    dislike = grid(STALE[category] * np.maximum(LOOK_DAYS - (age + 1), 0), 2**-10)
    table = np.full((PILES, max(int(marked.sum(axis=2).max()), 1)), -1, dtype=np.int64)
    table[goods.fresh[row] * S + at, np.cumsum(marked, axis=2)[where] - 1] = np.arange(row.size)
    return _Piles(
        goods.fresh, where, marked, ages[where], cut.astype(np.float32), dislike.astype(np.float32), table
    )


@dataclass(slots=True, eq=False)
class _Wishes:
    """What a part of the shoppers would take, one row for each household and group, in the order in which they come."""

    house: Ints
    worth: Small  # rows x packs to choose from
    pack: Ints
    nothing: Small  # what it is worth to buy none
    in_front: Bools  # takes the pack in front


def _numbers(roll: np.random.Generator, *shape: int) -> NDArray[np.uint16]:
    """Numbers from 0 to 65535, four out of each throw."""
    size = int(np.prod(shape))
    throws = roll.integers(0, 2**64 - 1, size=(size + 3) // 4, dtype=np.uint64, endpoint=True)
    return throws.astype("<u8", copy=False).view("<u2")[:size].reshape(shape)


def _wishes(
    market: Market,
    state: State,
    day: int,
    roll: np.random.Generator,
    people: Ints,
    comes: Bools,
    prices: "_Prices",
    piles: _Piles,
    stock: Ints,
) -> tuple[_Wishes, _Wishes]:
    """What these people want today: goods that keep, and fresh ones. The dice are thrown for everybody who may come,
    so they fall the same whether somebody comes in the end or not."""
    goods, most = market.shelf, market.shelf.slots.shape[1]
    wanted = (
        market.need[people] * market.need_factor[:, :, day].T.astype(np.float32)[market.cluster_of[people]]
    )
    row, group = np.nonzero(roll.random((people.size, G), dtype=np.float32) < wanted)
    fresh = goods.fresh_row[goods.slots[group, 0]] >= 0
    draw = _numbers(roll, row.size, most + 2)
    sticker = _numbers(roll, int(fresh.sum()), most, LOOK_DAYS)

    keep = comes[row]
    kept, new = np.flatnonzero(keep & ~fresh), np.flatnonzero(keep & fresh)
    ask = _Asking(market, state, prices, stock)
    dry, _, _ = ask.wish(people[row[kept]], group[kept], np.take(draw, kept, axis=0))
    wish, plain, pull = ask.wish(people[row[new]], group[new], np.take(draw, new, axis=0))
    if piles.packs.size:
        stickers = np.take(sticker, np.flatnonzero(keep[fresh]), axis=0)
        more, which = _piles_worth(piles, plain, pull, wish.pack, stickers)
        wish.worth, wish.pack = np.hstack([wish.worth, more]), np.hstack([wish.pack, which])
    return dry, wish


@dataclass(slots=True, eq=False)
class _Prices:
    shelf: NDArray[np.int16]  # by place: step from the normal price
    rivals: Small  # G: step of the other shops
    place: Ints  # G x M: the number of the product's pack in the first store


@dataclass(slots=True, eq=False)
class _Asking:
    market: Market
    state: State
    prices: _Prices
    stock: Ints

    def wish(self, house: Ints, group: Ints, draw: NDArray[np.uint16]) -> tuple[_Wishes, Small, Small]:
        """What each product of the group is worth to each household, at a price that may be dearer or cheaper than it
        remembers; and the same without the mood of the day, with its price sensitivity, for the reduced packs."""
        market, goods = self.market, self.market.shelf
        most = goods.slots.shape[1]
        cell = goods.slots[group] + (house * J)[:, None]
        place = self.prices.place[group] + market.store_of[house][:, None]
        now = self.prices.shelf[place]
        gap = (now - self.state.seen.ravel()[cell]) * np.float32(UNIT)
        felt = now * np.float32(UNIT)
        felt += np.float32(LOSS) * np.maximum(gap, 0) + np.float32(GAIN) * np.minimum(gap, 0)
        minds = market.minds.view(np.int32).ravel()[cell].view(np.int16).reshape(*cell.shape, 2)
        pull = minds[:, :, 1] * np.float32(PULL_STEP)
        plain = minds[:, :, 0] * np.float32(TASTE_STEP) - pull * felt
        mood = MOOD[draw[:, : most + 1].astype(np.int64)]
        worth = np.where(self.stock[place] == 0, np.float32(-np.inf), plain + mood[:, :most])
        nothing = np.float32(NOTHING) - market.away[house, group] * self.prices.rivals[group] + mood[:, most]
        return _Wishes(house, worth, place, nothing, draw[:, most + 1] < FRONT), plain, pull


def _piles_worth(
    piles: _Piles, plain: Small, pull: Small, place: Ints, sticker: NDArray[np.uint16]
) -> tuple[Small, Ints]:
    """What the piles of reduced packs are worth to each shopper, and which packs they are. A pile has its own mood."""
    kinds = piles.table.shape[1]
    beside = np.flatnonzero(piles.table[:, 0][place] >= 0)
    by_cell = np.full((place.size, kinds), -1, dtype=np.int64)
    by_cell[beside] = piles.table[place.ravel()[beside]]
    found = by_cell.ravel()
    there = np.flatnonzero(found >= 0)
    pile, cell = found[there], there // kinds
    mood = MOOD[
        sticker.ravel()[cell * LOOK_DAYS + np.minimum(piles.where[2][pile], LOOK_DAYS - 1)].astype(np.int64)
    ]
    worth = np.full(found.size, -np.inf, dtype=np.float32)
    worth[there] = plain.ravel()[cell] + pull.ravel()[cell] * piles.cut[pile] - piles.dislike[pile] + mood
    # Said in full and not as "the rest", because the last few people of a day may want nothing fresh.
    shape = (len(plain), plain.shape[1] * kinds)
    return worth.reshape(shape), (PILES + np.maximum(found, 0)).reshape(shape)


def _serve(crowd: list[_Wishes], stock: Ints) -> tuple[Ints, Ints, Bools]:
    """Who gets what: the pack of each row, its household, and whether it was taken in front."""
    worth = np.concatenate([part.worth for part in crowd])
    pack = np.concatenate([part.pack for part in crowd])
    nothing = np.concatenate([part.nothing for part in crowd])
    choice = _first_come(worth, pack, nothing, stock)
    return (
        choice,
        np.concatenate([part.house for part in crowd]),
        np.concatenate([part.in_front for part in crowd]),
    )


def _remember(market: Market, state: State, now: NDArray[np.int16], house: Ints, rivals: Small) -> None:
    """Whoever was there carries home what things cost, and whether the known ones are dearer than elsewhere."""
    by_store = now.T.copy()
    for start in range(0, house.size, BLOCK):
        some = house[start : start + BLOCK]
        seen = state.seen[some]
        step = by_store[market.store_of[some]] - seen
        step += 1 << (MEMORY - 1)  # so that it is rounded to the nearest
        step >>= MEMORY
        seen += step
        state.seen[some] = seen
    apart = now[market.shelf.known].astype(np.float64) * UNIT - rivals[:, None].astype(np.float64)
    dear = grid(apart.sum(axis=0) / G, 2**-16).astype(np.float32)[market.store_of[house]]
    before = state.image[house]
    state.image[house] = before + np.float32(IMAGE_SPEED) * (dear - before)
