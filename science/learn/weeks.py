"""The two years week by week, as the two steps of the learning need them: how far each price was from the normal one,
how far from the one that people remembered, and how long the product was on the shelf."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import used_to
from science.types import Floats, History, Ints, K


@lru_cache(maxsize=1)
def stores_of() -> Ints:
    """K x 5: the stores of each cluster. All clusters have as many."""
    return np.stack([np.flatnonzero(shelf().cluster_of == cluster) for cluster in range(K)])


@dataclass(frozen=True, slots=True, eq=False)
class Weeks:
    """Prices are the same in all stores of a cluster, and all through a week of the category."""

    sold: Floats  # J x S x W: at the price on the shelf, so without the reduced packs
    there: Floats  # J x S x W: share of the opening time with a pack on the shelf
    normal_fils: Ints  # J x K: the last price without an offer
    step: Floats  # J x K x W: log price against it
    history: History

    @property
    def number(self) -> int:
        return int(self.sold.shape[2])


def weeks_of(history: History) -> Weeks:
    first_store = stores_of()[:, 0]
    normal = history.normal_fils[:, :, -1]
    price = history.price_fils[:, first_store].astype(np.float64)
    sold = history.units.astype(np.float64)
    sold[shelf().fresh] -= history.reduced_units
    return Weeks(
        sold=sold,
        there=history.open_share,
        normal_fils=normal,
        step=np.log(price / normal[:, :, None]),
        history=history,
    )


def by_cluster(values: Floats) -> Floats:
    """... x S x W to ... x K x W: the stores of a cluster together."""
    return np.asarray(np.take(values, stores_of(), axis=-2).sum(axis=-2))


def surprise(step: Floats, memory: float) -> Floats:
    """... x W: how much dearer (or cheaper) than remembered a price was, on the mean day of its week. People begin with
    the first price in mind, and move towards the one they see by the share `memory` in a week."""
    mind = np.empty_like(step)
    mind[..., 0] = step[..., 0]
    for week in range(1, step.shape[-1]):
        mind[..., week] = step[..., week - 1] + (1 - memory) * (mind[..., week - 1] - step[..., week - 1])
    return np.asarray((step - mind) * used_to(memory, np.arange(7)).mean())
