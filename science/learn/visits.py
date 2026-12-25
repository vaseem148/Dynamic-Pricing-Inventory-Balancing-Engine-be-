"""How many people come, and what the prices that everybody compares have to do with it.

Nobody can compare three hundred prices. People know by heart what a few things cost, one in each group of products, and
carry home whether these are dearer here than elsewhere. After a while they come more often, or less.

A single day says nothing about that: weekdays, feasts and pay day move the visits far more than any price. But these
are the same for all stores, and the prices are not. The four quarters look at a price at different times, so on the
same day one of them is a little cheaper than it usually is and another one a little dearer. Only that is used here:
each store against its own mean, each day against the mean of all stores."""

from dataclasses import dataclass

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.weeks import stores_of
from science.types import Books, Floats, History, Ints, K

SPEEDS = np.array([0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.065, 0.08])
WARM_UP = 56  # days after which it no longer matters what people thought on the first one
BLOCK = 28  # days that share their luck, in all stores of a quarter
CAREFUL = 1.5  # the speed was looked for in the same numbers, so the range is wider than the sums say
SEEN = 2  # percent of the days on which the known basket was cheaper than what counts as seen
LIVED = 14  # days: as many in a row count as seen too


@dataclass(frozen=True, slots=True)
class Following:
    pull: float  # percent more visits when the known basket is one percent cheaper, once people have noticed
    sd: float
    speed: float  # the part of a difference that people notice in a day
    seen: Floats  # K: as cheap as the known basket has been against the others, but for a few days


def following(history: History) -> Following:
    gap = known_gap(history)
    visits = _apart(np.log(np.maximum(history.visits_day, 1.0))[:, WARM_UP:])
    cheaper = _apart(noticed(-gap, SPEEDS)[:, :, WARM_UP:])
    weight = (cheaper**2).sum(axis=(1, 2))
    pulls = (cheaper * visits).sum(axis=(1, 2)) / weight
    rest = visits - pulls[:, None, None] * cheaper
    best = int((rest**2).sum(axis=(1, 2)).argmin())
    luck = _blocks(cheaper[best] * rest[best])
    sd = CAREFUL * float(np.sqrt((luck**2).sum())) / weight[best]
    return Following(
        pull=float(max(pulls[best], 0.0)),
        sd=float(sd),
        speed=float(SPEEDS[best]),
        seen=np.percentile(gap[stores_of()[:, 0]], SEEN, axis=1),
    )


def known_gap(history: History) -> Floats:
    """S x D: how much dearer than the other shops we were each day with what everybody compares, in log points."""
    goods, days, weeks = shelf(), _days(history), history.price_fils.shape[2]
    gap = np.zeros(history.visits_day.shape)
    for product in goods.known:
        week = np.clip((days - history.first_day[goods.category_of[product]]) // 7, 0, weeks - 1)
        ours = np.log(history.price_fils[product][:, week])
        theirs = np.log(history.rival_fils[:, product][:, week]).mean(axis=0)
        gap += ours - theirs
    return gap / goods.known.size


def seen_by_now(seen: Floats, books: Books) -> Floats:
    """The same K after one more day in the books. A quarter that has lived with a cheaper known basket for two weeks
    has seen what its customers do then."""
    goods, days = shelf(), slice(max(books.days - LIVED, 0), books.days)
    ours = np.log(books.price_fils[goods.known, :, days].astype(np.float64))
    theirs = np.log(books.rival_fils[:, goods.known, days].astype(np.float64)).mean(axis=0)
    gap = (ours - theirs[:, None]).mean(axis=0)
    lived = [gap[goods.cluster_of == cluster].mean(axis=0).max() for cluster in range(K)]
    return np.minimum(seen, lived)


def noticed(gap: Floats, speeds: Floats) -> Floats:
    """V x S x D: what people have in mind on a day if they notice so much of the difference each day."""
    minds = np.empty((speeds.size, *gap.shape))
    mind = np.repeat(gap[None, :, 0], speeds.size, axis=0)
    for day in range(gap.shape[1]):
        minds[:, :, day] = mind
        mind = mind + speeds[:, None] * (gap[:, day] - mind)
    return minds


def _days(history: History) -> Ints:
    first = int(history.first_day.min())
    return np.arange(first, first + history.visits_day.shape[1])


def _apart(values: Floats) -> Floats:
    """... x S x D: without what belongs to the store, and without what belongs to the day."""
    whole = values.mean(axis=(-2, -1), keepdims=True)
    return np.asarray(
        values - values.mean(axis=-1, keepdims=True) - values.mean(axis=-2, keepdims=True) + whole
    )


def _blocks(values: Floats) -> Floats:
    """The sums over the stores of a quarter and four weeks."""
    of_quarter = np.stack([values[shelf().cluster_of == cluster].sum(axis=0) for cluster in range(K)])
    return np.add.reduceat(of_quarter, np.arange(0, values.shape[1], BLOCK), axis=1)
