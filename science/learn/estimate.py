"""Everything that the two years say about the customers, in one call: `learn(history)`.

1. Within the groups: which product people take (within.py), and what products learn from each other (pool.py).
2. Outside the groups: how much a group sells in all, by costs, tried prices and offers (outside.py).
3. Weekdays, events and seasons from the days, prices taken out (days.py).
4. The level of every product in every store, followed week by week up to the last evening (levels.py).
5. Reduced packs (stickers.py).
6. How many people come at all, and what the known prices have to do with it (visits.py)."""

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.days import day_effects
from science.learn.expect import day_factors, group_sum, of_group, rivals
from science.learn.levels import follow, full_packs, level_doubt
from science.learn.outside import outside
from science.learn.pool import pool
from science.learn.stickers import stickers
from science.learn.visits import following
from science.learn.weeks import Weeks, stores_of, weeks_of
from science.learn.within import Split, felt, split
from science.types import C, Floats, History, Ints, J, Learned, S

FOLLOWED = 40  # weeks through which the levels are followed; those before them are forgotten anyway


def learn(history: History) -> Learned:
    """What the shop believes on the evening after the last week of the history."""
    goods, weeks = shelf(), weeks_of(history)
    first = split(weeks)
    pulls = pool(first.pull, first.error)
    whole = outside(weeks, first, pulls.pull)
    days = day_effects(history, whole.by_price, whole.mood)
    customers = following(history)
    of_groups = np.array([pulls.pull[products].mean() for products in goods.members])
    of_categories = np.array([pulls.pull[goods.category_of == category].mean() for category in range(C)])
    start = Learned(
        pull=pulls.pull,
        pull_sd=pulls.sd,
        reach=whole.reach,
        reach_sd=whole.reach_sd,
        loss=first.habits.loss * of_groups,
        gain=first.habits.gain * of_groups,
        memory=first.habits.memory,
        normal_fils=weeks.normal_fils,
        level=np.zeros((J, S)),
        level_sd=np.zeros((J, S)),
        weekday=days.weekday,
        event=days.event,
        event_sd=days.event_sd,
        season=days.season,
        rival=whole.rival,
        spread=np.ones(J),
        markdown_pull=of_categories,
        markdown_pull_sd=np.ones(C),
        stale=np.zeros(C),
        front=0.2,
        visits_pull=customers.pull,
        visits_pull_sd=customers.sd,
        visits_speed=customers.speed,
        visits_seen=customers.seen,
        weeks_seen=weeks.number,
        prices_seen=_prices_seen(history),
    )
    return _with_levels(start, weeks, first)


def _prices_seen(history: History) -> Ints:
    """J x K: how many different prices were on the shelf."""
    ordered = np.sort(history.price_fils[:, stores_of()[:, 0]], axis=2)
    return np.asarray(1 + (np.diff(ordered, axis=2) > 0).sum(axis=2), dtype=np.int64)


def _with_levels(start: Learned, weeks: Weeks, first: Split) -> Learned:
    """Follows the levels through the last weeks; what they miss on the way is the spread of the sales."""
    goods, history = shelf(), weeks.history
    cluster, reach = goods.cluster_of, of_group(start.reach[:, None])
    minds = np.exp(-start.pull[:, :, None] * felt(weeks.step, first.habits))[:, cluster]
    tempting = first.stickers[:, cluster]
    by_day = _factors(start, weeks)  # J x W x 7
    a_week = by_day.sum(axis=2)
    begins = max(weeks.number - FOLLOWED, 0)

    def expected(level: Floats, week: int) -> Floats:
        packs = full_packs(level, minds[:, :, week], weeks.there[:, :, week], tempting[:, :, week], reach)
        return np.asarray(packs * a_week[:, week, None])

    level = first.liking - np.log(of_group(group_sum(np.exp(first.liking))))
    before = range(max(begins - 8, 0), max(begins, 1))
    sold = weeks.sold[:, :, before.start : before.stop].sum(axis=2)
    for _ in range(3):  # the size of each group in each store; twice would do
        hoped = np.sum([expected(level, week) for week in before], axis=0)
        level = level + np.log(of_group((group_sum(sold) + 0.5) / (group_sum(hoped) + 0.5)))
    misses, packs = [], []
    full, share = np.full((J, S, 7 * weeks.number), np.nan), np.zeros((J, S, 7 * weeks.number))
    for week in range(begins, weeks.number):
        hoped, seen = expected(level, week), weeks.sold[:, :, week]
        level = follow(level, seen, hoped, 7)
        misses.append((seen - hoped) ** 2 - hoped)
        packs.append(hoped)
        everything = np.ones((J, S))  # full shelves and no stickers
        usual = full_packs(level, minds[:, :, week], everything, everything, reach)
        full[:, :, 7 * week : 7 * week + 7] = usual[:, :, None] * by_day[:, week, None]
        share[:, :, 7 * week : 7 * week + 7] = (usual / of_group(group_sum(usual)))[:, :, None]
    more = np.sum(misses, axis=(0, 2)) / np.sum(
        np.square(packs), axis=(0, 2)
    )  # variance of the misses, relative
    a_day = np.sum(packs, axis=(0, 2)) / (7 * S * len(packs))
    piles = stickers(
        history.reduced,
        _on_real_days(full, history),
        _on_real_days(share, history),
        reach[:, 0],
        start.markdown_pull,
    )
    return Learned(
        **{
            **{name: getattr(start, name) for name in Learned.__dataclass_fields__},
            "level": level,
            "level_sd": level_doubt(np.exp(level)),
            "spread": 1 + np.maximum(more, 0) * a_day,
            "markdown_pull": piles.pull,
            "markdown_pull_sd": piles.pull_sd,
            "stale": piles.stale,
            "front": piles.front,
        }
    )


def _factors(learned: Learned, weeks: Weeks) -> Floats:
    """J x W x 7: what each day of each week made of a usual day, prices aside."""
    goods, first_day = shelf(), weeks.history.first_day
    logs = day_factors(learned, np.arange(first_day.max() + 7 * weeks.number))
    start = first_day[goods.category_of_group]
    mine = np.stack([row[at : at + 7 * weeks.number] for row, at in zip(logs, start, strict=True)])
    elsewhere = np.stack(
        [rivals(learned, weeks.history.rival_fils[:, :, week]) for week in range(weeks.number)], axis=1
    )
    pull = (learned.rival[goods.category_of_group][:, None] * elsewhere)[:, :, None]
    return np.asarray(np.exp(mine.reshape(len(mine), weeks.number, 7) + pull)[goods.group_of])


def _on_real_days(by_week: Floats, history: History) -> Floats:
    """J x S x D: moves the days of each category's weeks to where they are in the calendar."""
    goods = shelf()
    days = np.full((J, S, history.visits_day.shape[1]), np.nan)
    for category in range(C):
        mine, at = goods.category_of == category, history.first_day[category]
        days[mine, :, at : at + by_week.shape[2]] = by_week[mine]
    return days
