"""How much a product sells in a store on a usual day at its normal price, and how that number follows the sales.

Two things move it. The whole group in a quarter has moods: a warm week, a fashion. They come and go within weeks, and
25 numbers (five products in five stores) show them together. What a single store likes about a single product hardly
changes, and its few packs a day say little about it, so it moves slowly. Both are steps of a Kalman filter that has
settled: the more packs were expected, the further the real ones may move the number. The same step is made with weeks
when the two years are learned, and with a day every night."""

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import SAME_PRODUCT, group_sum, of_group
from science.learn.weeks import stores_of
from science.types import Floats

# How much a level may wander in a day (variances of logarithms), chosen in the markets 7, 8 and 9 by the error of the
# expected sales one week ahead. The mood of a group in a cluster, and the liking of one store for one product.
MOOD_STEP, LIKING_STEP = 3e-4, 3e-6
# The moods of the coming weeks, which nobody can know today. So much that nine in ten weekly sales are inside their
# range when the luck of the counting is added (`with_luck`) and the shelves were full.
AHEAD = 0.09


def full_packs(level: Floats, minds: Floats, there: Floats, stickers: Floats, reach: Floats) -> Floats:
    """J x S: the packs that go at the price on the shelf, on a usual day.

    `minds` is the factor that the price makes of the weight of each product, `there` the part of the day for which it
    was on the shelf, `stickers` how many times as attractive its reduced packs made it, `reach` J x 1."""
    usual = np.exp(level)
    weight = usual / of_group(group_sum(usual)) * minds * stickers
    # While a product is there, the others may be missing; what it sells in that time is not made less by its own end.
    crowd = of_group(group_sum(weight * there)) + (1 - there) * weight
    left_for_full = stickers ** (-SAME_PRODUCT / (1 - SAME_PRODUCT))
    return np.asarray(usual * minds * left_for_full * there * crowd ** (reach - 1))


def _by_cluster(values: Floats) -> Floats:
    """J x S to G x K."""
    return group_sum(np.take(values, stores_of(), axis=1).sum(axis=2))


def _gain(step: float, expected: Floats) -> Floats:
    """The share of a surprise that is believed, once the filter has settled."""
    luck = 1 / np.maximum(expected, 1e-6)
    known = (step + np.sqrt(step**2 + 4 * step * luck)) / 2
    return np.asarray(known / (known + luck))


def follow(level: Floats, sold: Floats, expected: Floats, days: float) -> Floats:
    """The levels after `days` in which `sold` packs went at the full price where `expected` ones should have."""
    goods = shelf()
    hoped = _by_cluster(expected)
    step = _gain(MOOD_STEP * days, hoped) * (_by_cluster(sold) / np.maximum(hoped, 1e-6) - 1)
    mood = np.log1p(np.maximum(step, -0.9))[goods.group_of][:, goods.cluster_of]
    now = expected * np.exp(mood)
    own = _gain(LIKING_STEP * days, now) * (sold / np.maximum(now, 1e-6) - 1)
    return np.asarray(level + mood + np.log1p(np.maximum(own, -0.9)))


def level_doubt(a_day: Floats) -> Floats:
    """J x S: the uncertainty of the levels, for products that sell `a_day` packs on a usual day."""
    goods = shelf()

    def settled(step: float, packs: Floats) -> Floats:
        return (-step + np.sqrt(step**2 + 4 * step / np.maximum(packs, 1e-3))) / 2

    mood = settled(MOOD_STEP, _by_cluster(a_day))[goods.group_of][:, goods.cluster_of]
    return np.sqrt(mood + settled(LIKING_STEP, a_day) + AHEAD**2)
