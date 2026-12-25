"""How reduced packs sell: how strongly a sticker draws, how much people mind the date, and who takes the pack in front.

Every evening of the last nine weeks each batch near its end was counted: how many packs were there in the morning, how
much was taken off, how many were sold. What the full packs of the same product should have sold is known from the rest
of the learning, and what a pile sold beside them is what the sticker and the date make of it. The managers of the
stores did not all keep to the rule of the chain, so the same date was seen with many stickers and the same sticker with
many dates.

A pile that was sold out could have sold more. That is not forgotten: such a line only says "at least so many"."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy.special import gammainc

from science.catalogue.arrays import shelf
from science.learn.expect import SAME_PRODUCT
from science.types import LOOK_DAYS, Bools, C, Floats, G, Ints, J, ReducedLog, S

FRESH = 4  # the first categories
# Before any pile was counted: about as strong as other prices, and a little dislike for every day.
FIRST_PULL_SD, FIRST_STALE, FIRST_STALE_SD, FIRST_FRONT = 1.0, 0.15, 0.15, 0.2
LEAST_LINES = 200


@dataclass(frozen=True, slots=True, eq=False)
class Stickers:
    pull: Floats  # C
    pull_sd: Floats
    stale: Floats  # C
    front: float


def stickers(log: ReducedLog, full: Floats, share: Floats, reach: Floats, usual_pull: Floats) -> Stickers:
    """`full` is J x S x D: the packs that should go at the full price on each day, were there no stickers; `share`, as
    big, the part of its group that is; `reach` is J; `usual_pull` (C) says how strongly the prices of a category draw.
    """
    beside = full[log.product, log.store, log.day]
    known = np.isfinite(beside) & (beside > 0.02) & (log.on_shelf > 0)
    category = shelf().category_of[log.product]
    pull, pull_sd, stale = usual_pull.copy(), np.full(C, FIRST_PULL_SD), np.zeros(C)
    for number in range(FRESH):
        lines = np.flatnonzero(known & (category == number) & (log.percent_off > 0))
        piles = _Piles.of(log, lines, beside, share, reach)
        pull[number], pull_sd[number], stale[number] = _category(piles, float(usual_pull[number]))
    return Stickers(pull, pull_sd, stale, _front(log, beside, known))


@dataclass(frozen=True, slots=True, eq=False)
class _Piles:
    """The reduced batches of one category, line by line."""

    cut: Floats
    near: Floats  # days too near to its end for people to like it
    beside: Floats
    share: Floats
    more: Floats  # reach - 1
    product: Ints  # the number of the product, store and day of a line
    group: Ints  # and of its group, store and day
    group_of: Ints  # by number of the product, store and day
    sold: Ints
    there: Ints

    @classmethod
    def of(cls, log: ReducedLog, lines: Ints, beside: Floats, share: Floats, reach: Floats) -> "_Piles":
        product, store, day = log.product[lines], log.store[lines], log.day[lines]
        at = day * S + store
        _, product_at, own = np.unique(at * J + product, return_index=True, return_inverse=True)
        _, group = np.unique(at * G + shelf().group_of[product], return_inverse=True)
        return cls(
            cut=-np.log1p(-log.percent_off[lines] / 100),
            near=np.maximum(LOOK_DAYS - log.days_left[lines], 0).astype(np.float64),
            beside=beside[lines],
            share=share[product, store, day],
            more=reach[product] - 1,
            product=own,
            group=group,
            group_of=group[product_at],
            sold=log.sold[lines],
            there=log.on_shelf[lines],
        )

    def expected(self, pull: float, stale: float) -> Floats:
        """Packs of each pile that would go if there were enough of them, all piles of the store being there."""
        weight = np.exp(pull * self.cut - stale * self.near)
        times = 1 + np.bincount(self.product, weight)
        first = np.zeros(times.size)
        first[self.product] = self.share
        crowd = 1 + np.bincount(self.group_of, first * (times ** (1 - SAME_PRODUCT) - 1))
        return np.asarray(
            self.beside * weight * times[self.product] ** -SAME_PRODUCT * crowd[self.group] ** self.more
        )


def _surprise(expected: Floats, sold: Ints, there: Ints) -> Floats:
    """Minus the log likelihood of each line, up to what does not depend on the expectation."""
    at_least = np.maximum(gammainc(np.maximum(there, 1), expected), 1e-12)  # chance that so many are wanted
    return np.asarray(np.where(sold < there, expected - sold * np.log(expected), -np.log(at_least)))


def _category(piles: _Piles, usual: float) -> tuple[float, float, float]:
    """The pull of the reduced price with its uncertainty, and the dislike of a day less."""

    def misfit(guess: Floats) -> float:
        before = ((guess[0] - usual) / FIRST_PULL_SD) ** 2 + ((guess[1] - FIRST_STALE) / FIRST_STALE_SD) ** 2
        if not piles.cut.size:
            return float(before / 2)
        expected = piles.expected(float(guess[0]), float(guess[1]))
        return float(before / 2 + _surprise(expected, piles.sold, piles.there).sum())

    found = optimize.minimize(
        misfit, [usual, FIRST_STALE], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-2}
    )
    # How sharply the likelihood falls to both sides of the best guess is how much the lines know.
    steps = np.diag([0.05, 0.01])
    bend = np.array([[_bend(misfit, found.x, one, two) for two in steps] for one in steps])
    sd = float(np.sqrt(np.linalg.inv(bend)[0, 0]))
    return float(found.x[0]), sd, float(max(found.x[1], 0.0))


def _bend(misfit: Callable[[Floats], float], at: Floats, one: Floats, two: Floats) -> float:
    corners = (
        misfit(at + one + two) - misfit(at + one - two) - misfit(at - one + two) + misfit(at - one - two)
    )
    return float(corners / (4 * one.sum() * two.sum()))


def _front(log: ReducedLog, beside: Floats, known: Bools) -> float:
    """The share of the buyers at the full price who take the pack in front. Seen where the oldest packs had no sticker
    and newer ones, which the log does not show, stood behind them: in goods that keep for five days or more."""
    keeps = shelf().life[shelf().fresh_row[log.product]] >= 5
    place = (log.product * S + log.store) * (int(log.day.max(initial=0)) + 1) + log.day
    plain = np.flatnonzero(known & keeps & (log.percent_off == 0))
    order = plain[np.lexsort((log.days_left[plain], place[plain]))]
    oldest = order[np.unique(place[order], return_index=True)[1]]
    if oldest.size < LEAST_LINES:
        return FIRST_FRONT
    found = optimize.minimize_scalar(
        lambda share: float(_surprise(share * beside[oldest], log.sold[oldest], log.on_shelf[oldest]).sum()),
        bounds=(0.01, 0.99),
        method="bounded",
    )
    return float(found.x)
