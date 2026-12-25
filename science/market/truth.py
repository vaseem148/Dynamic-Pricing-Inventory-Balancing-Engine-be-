"""What is really so in a market. The shop never gets to see this: it is for the page that grades the guesses, for the
tests, and for head office's plan of a season. Of science.learn only the grades may import it, science.decide never."""

import numpy as np

from science.market.shoppers import deviation
from science.market.world import (
    MARKDOWN_TRUST,
    NOTHING,
    STALE,
    UNIT,
    VISITS_BY_WEEKDAY,
    Market,
    _calendar_truth,
)
from science.types import C, Floats, G, Ints, J, K, S


def _chances(market: Market, group: int, price_fils: Ints, rivals: Floats | None) -> tuple[Floats, Floats]:
    """For each household the chance to take each product of the group on a usual visit, everything being there and
    nobody being surprised by a price; and how often it comes and wants something of the group."""
    products = market.shelf.members[group]
    step = deviation(market, price_fils)[products].astype(np.float64) * UNIT
    worth = market.taste(products) - market.pull(products) * step[:, market.store_of].T
    index = 0.0 if rivals is None else float(rivals[group])
    nothing = np.exp(NOTHING - market.away[:, group].astype(np.float64) * index)
    weight = np.exp(worth)
    chance = weight / (weight.sum(axis=1) + nothing)[:, None]
    return chance, market.visit * market.need[:, group]


def usual_units(market: Market, price_fils: Ints | None = None, rivals: Floats | None = None) -> Floats:
    """J x S: packs on a usual day (no event, no season's end) at these prices."""
    goods = market.shelf
    prices = market.first_fils[:, goods.cluster_of] if price_fils is None else price_fils
    first = np.concatenate([[0], np.cumsum(goods.households)[:-1]])
    units = np.zeros((J, S))
    for group in range(G):
        chance, often = _chances(market, group, prices, rivals)
        units[goods.members[group]] = np.add.reduceat(chance * often[:, None], first, axis=0).T
    return units


def reactions(market: Market, price_fils: Ints, rivals: Floats | None = None) -> tuple[Floats, Floats]:
    """How people react to a price that stays. J x K: percent fewer packs for one percent more; and G x K: how much of
    what a group gains or loses in attraction comes from outside of it (the `reach` of Learned)."""
    own, reach = np.zeros((J, K)), np.zeros((G, K))
    for group in range(G):
        products = market.shelf.members[group]
        chance, often = _chances(market, group, price_fils, rivals)
        for cluster in range(K):
            here = market.cluster_of == cluster
            take, weight = chance[here], often[here][:, None]
            sold = (weight * take).sum(axis=0)
            lost = (weight * take * (1 - take) * market.pull(products)[here]).sum(axis=0)
            own[products, cluster] = lost / sold
            reach[group, cluster] = 1 - sold.sum() / weight.sum()
    return own, reach


def event_factors(market: Market) -> Floats:
    """C x E: log change of what a category sells on a day of the event, prices being the same."""
    visits, wishes, _, _ = _calendar_truth(market.number)
    return np.asarray(visits + wishes)


def weekday_factors(market: Market) -> Floats:
    """C x 7: log factors of the weekdays, Monday first, mean 0."""
    weekday = np.log(VISITS_BY_WEEKDAY) + _calendar_truth(market.number)[2]
    return np.asarray(weekday - weekday.mean(axis=1, keepdims=True))


def season_factors(market: Market) -> Floats:
    """G: log factor out of the season, 0 for groups without one."""
    from science.market.world import _habits

    return np.asarray(-_habits()[2])


def markdown_truth(market: Market) -> tuple[Floats, Floats]:
    """C each: how strongly a reduced price draws, and how much each day nearer to the end is disliked."""
    pull = np.array(
        [market.pull(np.flatnonzero(market.shelf.category_of == category)).mean() for category in range(C)]
    )
    return pull * MARKDOWN_TRUST, STALE.copy()
