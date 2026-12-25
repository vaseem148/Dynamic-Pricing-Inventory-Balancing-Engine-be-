"""How goods come and go: the chain's own simple order rule, suppliers who sometimes bring less, seasons that head
office hands out by a fixed key, moves between stores, and the bin at closing time.

The product does not decide what is ordered: it only finds these stocks, too high here and too low there."""

import numpy as np

from science.calendar import SEASON_WINDOWS, SEASONS
from science.catalogue.arrays import Shelf
from science.market.state import State
from science.market.world import SUPPLIERS, VISITS_BY_WEEKDAY, Market, dice
from science.types import AGES, Bools, Floats, Ints, J, Move, S

FRESH_SAFETY, DRY_SAFETY = 0.5, 0.5  # how many typical deviations lie on the shelf beyond the expected sales
FRESH_BOXES = 4  # suppliers deliver whole crates, of fresh goods also quarters of a crate
SMOOTH = 1 / 14  # the order rule looks back about two weeks
# A supplier brings less now and then, and then at most this part of what was ordered.
SHORT_CHANCE, SHORT_MOST = 0.04, 0.6
# The goods of a season come in two parts: 55 % three days before it, 45 % when 45 % of it is over.
SEASON_PARTS = ((-3, 0.55), (0.45, 0.45))
SEASON_PLAN = 0.95  # head office buys a little less than it believes the season will take

# Everything that keeps comes twice a week, a third of the categories on the same days (Monday is 0).
DELIVERY_DAYS = ((0, 3), (1, 4), (2, 5))


def comes_on(goods: Shelf, day: int) -> Bools:
    """J: whether the product is delivered in the morning of that day. Fresh goods come every morning."""
    third = np.array([day % 7 in days for days in DELIVERY_DAYS])[goods.category_of % 3]
    return np.asarray(third | (goods.fresh_row >= 0))


def days_until(goods: Shelf, day: int) -> Ints:
    """J: days from the morning of `day` to the next delivery after it."""
    gap = np.array([next(n for n in range(1, 8) if (day + n) % 7 in days) for days in DELIVERY_DAYS])
    return np.asarray(np.where(goods.fresh_row >= 0, 1, gap[goods.category_of % 3]))


def _cover_days(goods: Shelf, day: int) -> Ints:
    """How many days the shelf should last: until the next delivery, and a little longer for fresh goods that keep."""
    cover = days_until(goods, day)
    cover[goods.fresh] = np.where(goods.life >= 10, 3, np.where(goods.life >= 5, 2, 1))
    return cover


def wanted_stock(goods: Shelf, speed: Floats, day: int) -> Floats:
    """J x S: what should lie there in the morning of `day` after the delivery."""
    ahead = np.cumsum(np.concatenate([[0.0], VISITS_BY_WEEKDAY[(day + np.arange(10)) % 7]]))
    need = speed * ahead[_cover_days(goods, day)][:, None]
    safety = np.where(goods.fresh_row >= 0, FRESH_SAFETY, DRY_SAFETY)[:, None]
    return np.asarray(need + safety * np.sqrt(need + 0.25))


def in_season(goods: Shelf, day: int) -> Bools:
    """J: goods of a season that is on, or for which head office has already sent the first part."""
    on = [
        any(first + SEASON_PARTS[0][0] <= day <= last for first, last in SEASON_WINDOWS[season])
        for season in SEASONS
    ]
    return np.asarray(np.array([*on, False])[goods.season_of_group[goods.group_of]])


def _season_parts() -> list[tuple[int, int, int, int, float]]:
    """Every delivery of the seasons: number of the season, day, first day and length of the time it is for, and the
    part of that time's goods which it brings."""
    parts = []
    for number, season in enumerate(SEASONS):
        for first, last in SEASON_WINDOWS[season]:
            length = last - first + 1
            starts = (first + SEASON_PARTS[0][0], first + int(length * SEASON_PARTS[1][0]))
            for start, (_, part) in zip(starts, SEASON_PARTS, strict=True):
                parts.append((number, start, first, length, part))
    return parts


def season_goods(market: Market, usual: Floats, day: int) -> Ints:
    """J x S: what head office sends for a season in the morning of `day`: the same to every store, big or small."""
    goods, sent = market.shelf, np.zeros((J, S), dtype=np.int64)
    for number, start, first, length, part in _season_parts():
        if start == day:
            products = np.flatnonzero(goods.season_of_group[goods.group_of] == number)
            error = np.exp(dice(market.number, SUPPLIERS, 1, first).normal(0, 0.15, J))[products]
            believed = usual[products].sum(axis=1) * np.rint(error * 256) / 256
            sent[products] = np.ceil(believed * length * SEASON_PLAN * part / S)[:, None]
    return sent


def next_deliveries(goods: Shelf, day: int) -> tuple[Ints, Bools]:
    """J x 2: days from the morning of `day` to the next two deliveries, counting one of that morning. And whether the
    first of them (J) is a part of a season, which comes as it was planned, whatever is still there."""
    days, planned = np.full((J, 2), -1, dtype=np.int64), np.zeros(J, dtype=np.bool_)
    ahead = 0
    while (days < 0).any():
        parts = [number for number, start, *_ in _season_parts() if start == day + ahead]
        part = np.isin(goods.season_of_group[goods.group_of], parts)
        comes = part | (comes_on(goods, day + ahead) & ~in_season(goods, day + ahead))
        first, second = comes & (days[:, 0] < 0), comes & (days[:, 0] >= 0) & (days[:, 1] < 0)
        days[first, 0], days[second, 1] = ahead, ahead
        planned |= first & part
        ahead += 1
    return days, planned


def deliveries(market: Market, state: State, usual: Floats, day: int) -> Ints:
    """J x S: what is brought in the morning of `day`, after the evening's order. `usual` is what head office believes
    the stores sell on a day of the season."""
    goods = market.shelf
    lack = wanted_stock(goods, state.speed, day) - state.stock
    quarter = np.maximum(goods.per_crate // FRESH_BOXES, 1)
    boxes = np.where(goods.fresh_row >= 0, quarter, goods.per_crate)[:, None]
    order = np.ceil(lack / boxes) * boxes
    order[~comes_on(goods, day) | in_season(goods, day)] = 0
    order = np.maximum(order, 0).astype(np.int64)

    roll = dice(market.number, SUPPLIERS, 2, day)
    short, part, round_trip = roll.random(J), roll.random(J), roll.random((J, S))
    for product in np.flatnonzero((short < SHORT_CHANCE) & (order.sum(axis=1) > 0)):
        # The lorry goes from store to store until it is empty: the last ones on its way get nothing.
        way = np.argsort(round_trip[product], kind="stable")
        there = int(order[product].sum() * part[product] * SHORT_MOST)
        before = np.cumsum(order[product][way]) - order[product][way]
        order[product][way] = np.clip(there - before, 0, order[product][way])
    whole: Ints = order + season_goods(market, usual, day)
    return whole


def put_on_shelf(goods: Shelf, state: State, brought: Ints) -> None:
    state.stock += brought
    state.ages[np.arange(goods.fresh.size), :, goods.life - 1] += brought[goods.fresh]


def move_packs(goods: Shelf, state: State, moves: tuple[Move, ...]) -> tuple[Move, ...]:
    """Loads the lorries of the evening. Of fresh goods the oldest packs go first. A pack that is not there any more
    cannot be loaded: what is returned is what really went."""
    done: list[Move] = []
    for move in moves:
        if move.from_store == move.to_store or move.units <= 0:
            raise ValueError(f"not a move: {move}")
        units = min(move.units, int(state.stock[move.product, move.from_store]))
        if units == 0:
            continue
        state.stock[move.product, move.from_store] -= units
        state.stock[move.product, move.to_store] += units
        row = int(goods.fresh_row[move.product])
        if row >= 0:
            there = state.ages[row, move.from_store]
            loaded = np.clip(units - (np.cumsum(there) - there), 0, there)
            state.ages[row, move.from_store] = there - loaded
            state.ages[row, move.to_store] += loaded
        done.append(Move(move.product, move.from_store, move.to_store, units))
    return tuple(done)


def close(goods: Shelf, state: State, left: Ints, sold: Ints, open_share: Floats) -> Ints:
    """Closing time: the last packs of the day go to the bin, the others are a day older, and the order rule takes note
    of what was sold. Returns what was thrown away, J x S."""
    wasted = np.zeros((J, S), dtype=np.int64)
    wasted[goods.fresh] = left[:, :, 0]
    state.ages = np.concatenate([left[:, :, 1:], np.zeros((*left.shape[:2], 1), dtype=np.int64)], axis=2)
    state.stock = state.stock - sold - wasted
    known = open_share > 0.15  # a shelf that was empty nearly all day says nothing about the demand
    rate = sold / np.maximum(open_share, 0.4) / VISITS_BY_WEEKDAY[state.day % 7]
    state.speed = np.where(known, state.speed + SMOOTH * (rate - state.speed), state.speed)
    return wasted


def first_stock(goods: Shelf, speed: Floats, day: int) -> tuple[Ints, Ints]:
    """Full shelves for the first morning: J x S, and the fresh packs of it by age, all of them new."""
    stock = np.ceil(wanted_stock(goods, speed, day)).astype(np.int64)
    ages = np.zeros((goods.fresh.size, S, AGES), dtype=np.int64)
    ages[np.arange(goods.fresh.size), :, goods.life - 1] = stock[goods.fresh]
    return stock, ages
