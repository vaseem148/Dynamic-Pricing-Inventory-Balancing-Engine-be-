"""What a new price has really earned, once it has been on the shelf for a while.

The sales are known. What the old price would have sold is not, and comparing with the weeks before would mix up the
price with Ramadan, pay day and the weather. So the packs that were sold are kept as they are, and only the part that
belongs to the price is taken out: how many more or fewer the same buyers would have taken at the old price, on the same
days, with everything else as it was. How sure we are about the buyers makes the range.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import buyers, nine_in_ten, remembered, rivals
from science.money import VAT_BP
from science.types import Books, Floats, Ints, K, Learned, Range

DRAWS = 100


def gains_since(
    learned: Learned, books: Books, first_day: int, old_prices: Sequence[tuple[int, int, int]]
) -> list[Range]:
    """For changes (product, cluster, old price) that came to the shelf on `first_day`: the profit of the whole group in
    that cluster from then until the last day in the books, against the old price."""
    goods = shelf()
    since = books.columns(first_day, books.next_day - 1)
    if not 0 < since.start < since.stop:
        raise ValueError("the books have to know the days before the change and at least one with it")
    first_store = [int(np.flatnonzero(goods.cluster_of == cluster)[0]) for cluster in range(K)]
    price = books.price_fils[:, first_store, since.start].astype(np.int64)  # J x K
    before = replace(books, days=since.start)
    people = buyers(
        learned,
        np.arange(first_day, books.next_day),
        remembered(learned, before),
        rivals(learned, books.rival_fils[:, :, since.start].astype(np.int64)),
        place="cluster",
        draws=DRAWS,
    )
    sold = books.units[:, :, since].sum(axis=2)
    in_cluster = np.stack([sold[:, goods.cluster_of == cluster].sum(axis=1) for cluster in range(K)], axis=1)
    cost = books.cost_fils[:, since].mean(axis=1)[:, None]
    now = people.units(price)

    gains: list[Range] = []
    for options, changes in _in_rounds(price, old_prices):
        then = people.units(options)
        profit_now = in_cluster * (_net(price) - cost)
        profit_then = in_cluster * then / now * (_net(options) - cost)
        for product, cluster in changes:
            group = goods.group_of == goods.group_of[product]
            gain = (profit_now - profit_then)[:, group, cluster].sum(axis=1)
            low, high = nine_in_ten(gain)
            gains.append(Range(float(gain.mean()), float(low), float(high)))
    return gains


def _net(price_fils: Ints) -> Floats:
    return np.asarray(price_fils * 10_000 / (10_000 + VAT_BP))


def _in_rounds(
    price: Ints, old_prices: Sequence[tuple[int, int, int]]
) -> list[tuple[Ints, list[tuple[int, int]]]]:
    """Groups do not disturb each other, so all changes can be asked for together, except two of the same group in the
    same cluster: each of them is compared with the other one as it is. The order of the changes is kept."""
    rounds: list[tuple[Ints, list[tuple[int, int]]]] = []
    taken: set[tuple[int, int]] = set()
    for product, cluster, old_fils in old_prices:
        place = (int(shelf().group_of[product]), cluster)
        if not rounds or place in taken:
            rounds.append((price.copy(), []))
            taken = set()
        rounds[-1][0][product, cluster] = old_fils
        rounds[-1][1].append((product, cluster))
        taken.add(place)
    return rounds
