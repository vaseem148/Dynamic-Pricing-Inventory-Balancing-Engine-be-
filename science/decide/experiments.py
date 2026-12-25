"""Price experiments: a product costs A in some stores and B in others like them, and the shop may look every day.

Three things make the answer worth something.

Pairs. Two stores of the same quarter that earned about the same before; a coin says which of them gets B. Whatever
happens to a whole quarter happens to both.

What a store did before (known as CUPED). A store is not compared with its partner but both with themselves: a day
counts as a part of what the store usually earns with the group. What is usual is a mixture of two guesses, what the
store earned with this group and what its size says; how far the first one is to be trusted is learned from all
sixty groups in the weeks before, so it is settled before the experiment begins.

A range for every day. Somebody who looks every day, with a range that is right for one look, finds a "clear result"
sooner or later, also where there is none. Here the range holds for all days together. The mean difference after n
days has the variance steady + daily / n, and on the scale of 1 / variance it moves like a random walk whose steps
know nothing of each other. For such a walk there is a border that it crosses, on whatever day, in only five of a
hundred experiments (Robbins' normal mixture, today called an always valid range).

The profit is that of the whole group: who does not take the dearer pack may take the one beside it."""

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import buyers, group_sum, nine_in_ten, remembered, rivals
from science.money import VAT_BP
from science.old_rule import USUAL_PERCENT
from science.types import (
    Books,
    Bools,
    ExperimentPoint,
    ExperimentReading,
    ExperimentSetup,
    Floats,
    Ints,
    K,
    Learned,
    Range,
)

BEFORE_DAYS = 42  # what a store usually does is what it did in the six weeks before
ALPHA = 0.05  # of a hundred experiments without any difference at most five may ever say there is one
ONE_LOOK = 1.959964  # deviations to each side in which a single look ends up 95 times out of 100
TIGHTEST = 21  # the day around which the range for every day is made as narrow as it can be
NOTES_BEFORE = (
    14  # the weeks before say how noisy a day is; they count as much as two weeks of the experiment
)
HARM_PERCENT = 2.0  # of what the group earns: more than that nobody pays for an answer
SMALL_PERCENT = 5.0  # a difference that is surely smaller than this is none
LEAST_STEP_PERCENT = 1.0  # two prices nearer to each other than this are the same one
SEED = 6121
VAT = 1 + VAT_BP / 10_000


class NoExperiment(ValueError):  # noqa: N818  (it is an answer, not a mistake of the program)
    """These two prices cannot be compared: nowhere apart, or dearer here and cheaper there."""


# ---------------------------------------------------------------- what the stores did


def profits(books: Books) -> Floats:
    """G x S x D: what each group of products earned in each store on each day of the books, in fils without VAT.
    What a sticker took off is not in the books, so the usual one is assumed; packs that were thrown away cost what
    they cost."""
    fresh, days = shelf().fresh, books.days
    price = books.price_fils[:, :, :days] / VAT
    cost = books.cost_fils[:, None, :days].astype(np.float64)
    money = books.units[:, :, :days] * (price - cost)
    money[fresh] -= books.reduced[:, :, :days] * price[fresh] * (USUAL_PERCENT / 100)
    money[fresh] -= books.wasted[:, :, :days] * cost[fresh]
    return group_sum(money.reshape(len(money), -1)).reshape(-1, *money.shape[1:])


def _size(before: Floats) -> Floats:
    """... x S x D to ... x S: what a store would do if it differed from the others of its quarter only by its size,
    that is by what it does with all rows together."""
    each, whole = before.mean(axis=-1), before.reshape(-1, *before.shape[-2:]).sum(axis=0).mean(axis=-1)
    guess = np.empty_like(each)
    for cluster in range(K):
        here = shelf().cluster_of == cluster
        guess[..., here] = each[..., here].mean(axis=-1, keepdims=True) * whole[here] / whole[here].mean()
    return np.asarray(np.maximum(guess, 1e-9))


def trust(before: Floats) -> float:
    """How far a store's own past with a row is to be trusted, and not only its size: 0 to 1, from how well the
    first half of the days foretells the second one, over all rows and stores. `before` is ... x S x D."""
    half = before.shape[-1] // 2
    first, second = before[..., :half], before[..., half : 2 * half]
    size = _size(first)
    told, came = first.mean(axis=-1) - size, second.mean(axis=-1) - _size(second)
    weight = 1 / size  # the noise of a day grows with what is sold on it
    alone = float((weight * told * came).sum() / (weight * told**2).sum())
    alone = min(max(alone, 0.0), 1.0)
    return 2 * alone / (1 + alone)  # what holds for half of the days, for all of them (Spearman and Brown)


def usual(before: Floats, trusted: float) -> Floats:
    """... x S: what each store usually does on a day."""
    mixed = trusted * before.mean(axis=-1) + (1 - trusted) * _size(before)
    return np.asarray(np.maximum(mixed, 0.05 * _size(before)))


# ---------------------------------------------------------------- the range for every day


@dataclass(frozen=True, slots=True)
class Noise:
    """Variance of the difference between the two prices, for a store and day."""

    daily: Floats | float  # of one day, all pairs together: gets smaller with the days
    steady: Floats | float  # of what we take for usual: does not

    def variance(self, days: Ints | int) -> Floats:
        """Of the mean difference after so many days."""
        return np.asarray(self.steady + self.daily / np.asarray(days, dtype=np.float64))


def always_valid(noise: Noise, days: Ints | int) -> Floats:
    """Half of the width of the range after so many days, that holds on all days together."""
    known = 1 / noise.variance(days)
    lean = -2 * np.log(ALPHA)
    prior = 1 / noise.variance(TIGHTEST) / (lean + np.log1p(lean))
    return np.asarray(np.sqrt((known + prior) * (lean + np.log((known + prior) / prior))) / known)


@dataclass(frozen=True, slots=True, eq=False)
class Funnel:
    """Day by day, each [... x] D: the mean difference so far and its two ranges, for a store and day."""

    effect: Floats
    low: Floats
    high: Floats
    single_low: Floats
    single_high: Floats


def funnel(before: Floats, during: Floats, trusted: float) -> Funnel:
    """From the daily differences of the pairs, before and during the experiment: ... x P x days each. What is said
    about a day comes from that day and earlier ones only, so it never changes later."""
    pairs, days = during.shape[-2], np.arange(1, during.shape[-1] + 1)
    quiet = before.var(axis=-1, ddof=1).sum(axis=-1)[..., None] / pairs**2
    total = np.cumsum(during, axis=-1)
    apart = np.maximum(np.cumsum(during**2, axis=-1) - total**2 / days, 0).sum(axis=-2) / pairs**2
    daily = (quiet * NOTES_BEFORE + apart) / (NOTES_BEFORE + days - 1)
    noise = Noise(daily, daily * trusted / BEFORE_DAYS)
    effect = total.mean(axis=-2) / days
    half, single = always_valid(noise, days), ONE_LOOK * np.sqrt(noise.variance(days))
    # A range that holds on every day also holds where the ranges of all days so far overlap.
    low, high = np.maximum.accumulate(effect - half, axis=-1), np.minimum.accumulate(effect + half, axis=-1)
    torn = low > high  # so far apart that something else must have happened: only today's range counts
    return Funnel(
        effect=effect,
        low=np.where(torn, effect - half, low),
        high=np.where(torn, effect + half, high),
        single_low=effect - single,
        single_high=effect + single,
    )


# ---------------------------------------------------------------- planning


def can_be_compared(a_fils: Ints, b_fils: int) -> Bools:
    """K: the quarters in which B is really another price than A."""
    step = b_fils / a_fils - 1
    apart = np.abs(step) * 100 >= LEAST_STEP_PERCENT
    if not apart.any():
        raise NoExperiment("this is the price of today")
    if step[apart].min() < 0 < step[apart].max():
        raise NoExperiment("the price is dearer than today's in some quarters and cheaper in others")
    return np.asarray(apart)


def pairs_of_stores(usually: Floats, clusters: Bools, coin: Ints) -> tuple[tuple[int, int], ...]:
    """Two pairs of stores in each quarter, as alike as five stores allow; the fifth one stays out of it. `usually`
    is S: what a store earns with the group on a day. `coin` says for each pair which one gets B."""
    found: list[tuple[int, int]] = []
    for cluster in np.flatnonzero(clusters):
        stores = np.flatnonzero(shelf().cluster_of == cluster)
        size = np.log(usually)
        ways = [
            (abs(size[a] - size[b]) + abs(size[c] - size[d]), ((a, b), (c, d)))
            for a, b in combinations(stores.tolist(), 2)
            for c, d in combinations(stores.tolist(), 2)
            if a < c and len({a, b, c, d}) == 4
        ]
        found.extend(min(ways)[1])
    return tuple((b, a) if side else (a, b) for (a, b), side in zip(found, coin, strict=False))


def set_up(
    books: Books,
    learned: Learned | None,
    product: int,
    b_fils: int,
    first_day: int,
    days: int,
) -> ExperimentSetup:
    """Who is compared with whom, what the shop expects of it, and how long it will take to see it."""
    goods = shelf()
    group = int(goods.group_of[product])
    today = books.price_fils[product, :, books.days - 1].astype(np.int64)
    a_fils = np.array([today[goods.cluster_of == cluster][0] for cluster in range(K)], dtype=np.int64)
    clusters = can_be_compared(a_fils, b_fils)
    before = profits(books)[:, :, books.columns(first_day - BEFORE_DAYS, first_day - 1)]
    trusted = trust(before)
    usually = usual(before, trusted)[group]
    coin = np.random.default_rng([SEED, product, first_day]).integers(0, 2, 2 * K)
    pairs = pairs_of_stores(usually, clusters, coin)

    promised = Range(0.0, 0.0, 0.0)
    if learned is not None:
        in_it = np.isin(goods.cluster_of, np.flatnonzero(clusters))
        promised = _promise(books, learned, product, b_fils, np.arange(first_day, first_day + days), in_it)
    apart = _differences(before[group], usually, pairs)[0]
    quiet = float(apart.var(axis=-1, ddof=1).sum()) / len(pairs) ** 2
    half = 7 * always_valid(Noise(quiet, quiet * trusted / BEFORE_DAYS), np.arange(1, days + 1))
    clear = np.flatnonzero(half < abs(promised.value))
    return ExperimentSetup(
        product=product,
        a_fils=a_fils,
        b_fils=b_fils,
        pairs=pairs,
        first_day=first_day,
        days=days,
        promised_fils=promised,
        visible_after_days=int(clear[0]) + 1 if clear.size else None,
        smallest_visible_fils=int(np.ceil(half[-1])),
    )


def _promise(books: Books, learned: Learned, product: int, b_fils: int, days: Ints, stores: Bools) -> Range:
    """More profit for a store and week with B, as the shop believes it before the start."""
    goods = shelf()
    members = goods.members[int(goods.group_of[product])]
    now = books.price_fils[:, :, books.days - 1].astype(np.int64)
    other = now.copy()
    other[product] = b_fils
    lists = np.stack([now, other])
    cost = books.cost_fils[members, books.days - 1].astype(np.float64)[:, None]
    seen = remembered(learned, books)
    elsewhere = rivals(learned, books.rival_fils[:, :, books.days - 1].astype(np.int64))

    def gain(draws: int) -> Floats:
        packs = buyers(learned, days, seen, elsewhere, draws=draws).units(lists)[..., members, :]
        money = (packs * (lists[:, members] / VAT - cost)).sum(axis=-2)[..., stores].mean(axis=-1)
        return np.asarray((money[..., 1] - money[..., 0]) * 7 / days.size)

    low, high = nine_in_ten(gain(100))
    return Range(float(gain(0)), float(low), float(high))


# ---------------------------------------------------------------- reading


def _differences(
    by_day: Floats, usually: Floats, pairs: tuple[tuple[int, int], ...]
) -> tuple[Floats, Floats]:
    """S x D to P x D: how much more the store with B did on each day than its partner, each measured by what it
    usually does, for a store as big as the two of them on average; and what the partner did, on the same scale."""
    with_a, with_b = np.array(pairs, dtype=np.int64).T
    scale = (usually[with_a] + usually[with_b])[:, None] / 2
    at_a = by_day[with_a] / usually[with_a][:, None] * scale
    at_b = by_day[with_b] / usually[with_b][:, None] * scale
    return at_b - at_a, at_a


def read(books: Books, setup: ExperimentSetup) -> ExperimentReading:
    """Day by day, as far as the books go."""
    goods, group = shelf(), int(shelf().group_of[setup.product])
    ran = min(books.next_day - setup.first_day, setup.days)
    past = books.columns(setup.first_day - BEFORE_DAYS, setup.first_day - 1)
    present = books.columns(setup.first_day, setup.first_day + max(ran, 0) - 1)
    money = profits(books)
    trusted = trust(money[:, :, past])
    usually = usual(money[:, :, past], trusted)[group]
    before, _ = _differences(money[group][:, past], usually, setup.pairs)
    in_it = np.array(setup.pairs, dtype=np.int64).ravel()
    a_week = 7 * float(usually[in_it].mean())
    harm = -a_week * HARM_PERCENT / 100
    if ran <= 0:
        removed = _noise_removed(before, usually[in_it], trusted, setup.days)
        return ExperimentReading((), None, removed, harm, "too_early", False)

    during, _ = _differences(money[group][:, present], usually, setup.pairs)
    seen = funnel(before, during, trusted)
    a_day = (seen.effect, seen.low, seen.high, seen.single_low, seen.single_high)
    whole = np.rint(7 * np.stack(a_day)).tolist()  # fils for a store and week
    points = tuple(ExperimentPoint(day + 1, *line) for day, line in enumerate(zip(*whole, strict=True)))
    packs = books.units[:, :, : books.days].astype(np.float64)
    return ExperimentReading(
        points=points,
        units_percent=_more_packs(packs[goods.members[group]], packs, setup, past, present),
        noise_removed_percent=_noise_removed(before, usually[in_it], trusted, ran),
        harm_line_fils=harm,
        verdict=_verdict(points[-1], a_week * SMALL_PERCENT / 100),
        stop_for_harm=points[-1].high_fils < harm,
    )


def _verdict(
    last: ExperimentPoint, small: float
) -> Literal["too_early", "b_better", "a_better", "no_difference"]:
    if last.low_fils > 0:
        return "b_better"
    if last.high_fils < 0:
        return "a_better"
    return "no_difference" if -small < last.low_fils and last.high_fils < small else "too_early"


def _more_packs(group: Floats, packs: Floats, setup: ExperimentSetup, past: slice, present: slice) -> Range:
    """How many percent more packs of the product itself went with B, with the same care as for the profit."""
    trusted = trust(packs[:, :, past])
    usually = usual(packs[:, :, past], trusted)[setup.product]
    before, _ = _differences(packs[setup.product][:, past], usually, setup.pairs)
    during, at_a = _differences(packs[setup.product][:, present], usually, setup.pairs)
    seen, base = funnel(before, during, trusted), max(float(at_a.mean()), 1e-9)
    ends = (seen.effect, seen.low, seen.high)  # nobody can sell more than all of it less
    return Range(*(max(float(100 * part[-1] / base), -100.0) for part in ends))


def _noise_removed(before: Floats, usually: Floats, trusted: float, days: int) -> float:
    """Percent of the variance that is gone against simply taking the mean of the stores with B and the mean of
    those with A: big stores earn more than small ones whatever the price is."""
    pairs = len(before)
    daily = float(before.var(axis=-1, ddof=1).sum()) / pairs**2
    clean = daily * (1 / days + trusted / BEFORE_DAYS)
    plain = daily / days + 2 * float(usually.var(ddof=1)) / pairs
    return 100 * (1 - clean / plain)
