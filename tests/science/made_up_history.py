"""Sales that follow the formula of `Learned` to the letter, with known numbers and an old price manager whose habits can
be chosen. The market of the demo is richer than the formula; here the learning has to find what was put in."""

from dataclasses import replace

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import buyers, rivals, used_to
from science.types import C, Floats, G, History, Ints, J, K, Learned, R, ReducedLog, S
from tests.science.made_up import made_up

LOSS, GAIN = 0.36, 0.18  # what a price above or below the remembered one counts more, as a part of the pull
VISITS = 800  # of a store on each day


def made_up_history(
    seed: int = 1, reacts: float = 0.0, weeks: int = 70, never_changed: Ints | None = None
) -> tuple[History, Learned]:
    """`reacts` says how much of the mood of a group, which only he can feel, the manager adds to its prices: with 0.5
    they are 5 % higher in a week in which people want 10 % more. The prices of `never_changed` stay as they are."""
    goods, roll = shelf(), np.random.default_rng([seed, 4242])
    true = made_up(seed)
    of_groups = np.array([true.pull[products].mean() for products in goods.members])
    true = replace(true, loss=LOSS * of_groups, gain=GAIN * of_groups)
    mood = _moods(roll, weeks)
    cost = _costs(roll, weeks)
    offer = roll.random((J, weeks)) < 0.1
    offer[:, 0] = False
    trial = np.where(roll.random((J, K, weeks)) < 0.04, roll.choice([-0.06, 0.06], (J, K, weeks)), 0.0)
    if never_changed is not None:
        cost[never_changed], offer[never_changed], trial[never_changed] = 0, False, 0
        mine = np.isin(np.arange(J), never_changed)[:, None, None]
    else:
        mine = np.zeros((J, 1, 1), dtype=np.bool_)
    his = _passed_on(cost)[:, None] + trial + np.where(mine, 0, reacts * mood[goods.group_of])
    normal = np.rint(true.normal_fils[:, :, None] * np.exp(his)).astype(np.int64)
    off = np.where(offer, roll.uniform(0.10, 0.25, (J, weeks)), 0)[:, None]
    price = np.rint(normal * (1 - off)).astype(np.int64)
    abroad = np.cumsum(roll.normal(0, 0.012, (R, J, weeks)), axis=2)
    elsewhere = np.rint(true.normal_fils.mean(axis=1)[None, :, None] * np.exp(abroad)).astype(np.int64)
    return _sold(roll, true, price, normal, offer, trial, cost, elsewhere, mood), true


def _moods(roll: np.random.Generator, weeks: int) -> Floats:
    """G x K x W: how much more people want of a group than usual. It stays for some weeks, and nobody can explain it."""
    mood = np.zeros((G, K, weeks))
    luck = roll.normal(0, 0.12, (G, K, weeks))
    mood[:, :, 0] = luck[:, :, 0]
    for week in range(1, weeks):
        mood[:, :, week] = 0.6 * mood[:, :, week - 1] + 0.8 * luck[:, :, week]
    return mood


def _costs(roll: np.random.Generator, weeks: int) -> Floats:
    """J x W: the log step of the cost from its first one; suppliers change it every few months."""
    return np.cumsum(np.where(roll.random((J, weeks)) < 0.08, roll.normal(0, 0.07, (J, weeks)), 0), axis=1)


def _passed_on(cost: Floats) -> Floats:
    """He looks at a quarter of the prices each week, so a cost comes to the shelf little by little."""
    passed = np.zeros_like(cost)
    for week in range(1, cost.shape[1]):
        passed[:, week] = passed[:, week - 1] + (cost[:, week] - passed[:, week - 1]) / 4
    return passed


def _sold(
    roll: np.random.Generator,
    true: Learned,
    price: Ints,
    normal: Ints,
    offer: np.ndarray,
    trial: Floats,
    cost: Floats,
    elsewhere: Ints,
    mood: Floats,
) -> History:
    goods, weeks = shelf(), price.shape[2]
    days = 7 * weeks + 7
    first_day = goods.review_weekday - 1
    begins = first_day[goods.category_of]
    log_normal = np.log(true.normal_fils)
    seen = np.log(price[:, :, 0]) - log_normal
    left = float(used_to(true.memory, 1))
    every = np.arange(J)
    units = np.zeros((J, S, weeks), dtype=np.int64)
    group_units, category_price = np.zeros((G, S, days), dtype=np.int64), np.zeros((C, S, days))
    for day in range(days):
        week = np.clip((day - begins) // 7, 0, weeks - 1)
        today = price[every, :, week]
        people = buyers(true, day, seen[:, goods.cluster_of], rivals(true, elsewhere[:, every, week]))
        groups_week = week[[products[0] for products in goods.members]]
        wish = np.exp(mood[np.arange(G), :, groups_week])[goods.group_of]
        packs = roll.poisson(people.units(today[:, goods.cluster_of]) * wish[:, goods.cluster_of])
        counts = (day >= begins) & ((day - begins) // 7 < weeks)
        units[every[counts], :, week[counts]] += packs[counts]
        np.add.at(group_units[:, :, day], goods.group_of, packs)
        step = np.log(today) - log_normal
        np.add.at(category_price[:, :, day], goods.category_of, step[:, goods.cluster_of] / 25)
        seen = step + left * (seen - step)
    category_units = np.zeros((C, S, days), dtype=np.int64)
    np.add.at(category_units, goods.category_of_group, group_units)
    nothing = np.zeros(0, dtype=np.int64)
    return History(
        first_day=first_day,
        units=units,
        reduced_units=np.zeros((goods.fresh.size, S, weeks), dtype=np.int64),
        price_fils=price[:, goods.cluster_of],
        normal_fils=normal,
        offer=offer,
        trial=trial,
        open_share=np.ones((J, S, weeks)),
        cost_fils=np.rint(0.6 * true.normal_fils.mean(axis=1)[:, None] * np.exp(cost)).astype(np.int64),
        rival_fils=elsewhere,
        visits=np.full((C, S, weeks), 7 * VISITS, dtype=np.int64),
        group_units=group_units,
        category_units=category_units,
        category_price=category_price,
        visits_day=np.full((S, days), VISITS, dtype=np.int64),
        reduced=ReducedLog(nothing, nothing, nothing, nothing, nothing, nothing, nothing),
    )
