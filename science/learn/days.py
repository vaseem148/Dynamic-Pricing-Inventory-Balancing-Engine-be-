"""What the days do: weekdays, events, and the goods that have a season.

The days of a category are compared with what its prices alone would have let expect. What is left is a year that goes
slowly up and down, a weekday, the events that are on, and a mood that nobody can explain and that lasts for weeks. The
mood is why a single White Friday proves little: its uncertainty goes into the range of every effect. The effects of one
event on the twelve categories then learn from each other: Ramadan brings people into the shop, whatever they buy."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from science.calendar import EVENTS, event_table, season_table
from science.catalogue.arrays import shelf
from science.learn.weeks import by_cluster
from science.types import C, Floats, G, History, Ints, K

FORM_EVENT = 0.01  # what the formula itself is wrong by, measured in the markets 7, 8 and 9 (see pool.py)


@dataclass(frozen=True, slots=True, eq=False)
class DayEffects:
    weekday: Floats  # C x 7
    event: Floats  # C x E
    event_sd: Floats
    season: Floats  # G


def day_effects(history: History, by_price: Floats, mood: tuple[float, float]) -> DayEffects:
    """`by_price` (G x K x W) is the log factor that prices, empty shelves and stickers made of each group's sales in
    each week, `mood` the deviation of a group's unexplained weeks and how much of it stays for the next week."""
    goods = shelf()
    sold = by_cluster(history.group_units.astype(np.float64))  # G x K x D
    days = np.arange(sold.shape[2])
    first = history.first_day[goods.category_of_group]
    week = (days - first[:, None]) // 7
    inside = (days >= first[:, None]) & (week < by_price.shape[2])
    factor = np.exp(np.take_along_axis(by_price, np.clip(week, 0, by_price.shape[2] - 1)[:, None], axis=2))
    table = _table(days)
    weekday, event, variance = np.empty((C, 7)), np.empty((C, len(EVENTS))), np.empty((C, len(EVENTS)))
    whole = np.empty((C, days.size))
    for category in range(C):
        mine = goods.category_of_group == category
        steady = np.flatnonzero(mine & (goods.season_of_group < 0))
        known = inside[steady[0]]
        usual = sold[steady][:, :, known].sum(axis=2) / factor[steady][:, :, known].sum(axis=2)
        expected = (usual[:, :, None] * factor[steady]).sum(axis=(0, 1))
        packs = sold[steady].sum(axis=(0, 1))
        alone = mood[0] / (steady.size * K) ** 0.5
        found, error = _regression(table[known], packs[known], expected[known], days[known], (alone, mood[1]))
        monday = np.concatenate([[0.0], found[4:10]])
        weekday[category] = monday - monday.mean()
        event[category], variance[category] = found[10:], error[10:]
        whole[category] = table @ found
    event, event_sd = _alike(event, variance)
    return DayEffects(
        weekday, event, np.hypot(event_sd, FORM_EVENT), _seasons(sold, factor, inside, whole, days)
    )


def _table(days: Ints) -> Floats:
    """D x (1, year up and down, trend, six weekdays, events)."""
    year = days / 365.25 * 2 * np.pi
    slow = np.column_stack([np.ones(days.size), np.sin(year), np.cos(year), days / 365.25 - 1])
    weekday = (days[:, None] % 7 == np.arange(1, 7)).astype(np.float64)
    return np.column_stack([slow, weekday, event_table(days).T])


def _regression(
    table: Floats, packs: Floats, expected: Floats, days: Ints, mood: tuple[float, float]
) -> tuple[Floats, Floats]:
    """The effects and their variances. Days near each other share a mood, and few packs say less than many."""
    apart = np.abs(days[:, None] - days) / 7
    lasting = mood[0] ** 2 * max(mood[1], 0.05) ** apart + np.diag(1 / np.maximum(packs, 1))
    root = np.linalg.cholesky(lasting)
    both = np.column_stack([table, np.log(np.maximum(packs, 0.5) / expected)])
    flat = linalg.solve_triangular(root, both, lower=True)
    design, seen = flat[:, :-1], flat[:, -1]
    inner = np.linalg.inv(design.T @ design)
    found = inner @ (design.T @ seen)
    rest = seen - design @ found
    more_than_thought = max(float(rest @ rest) / (len(rest) - design.shape[1]), 1.0)
    return found, np.diag(inner) * more_than_thought


def _alike(effect: Floats, variance: Floats) -> tuple[Floats, Floats]:
    """C x E: an effect that was measured badly moves towards the mean effect of its event."""
    apart = np.full(effect.shape[1], 0.08**2)
    for _ in range(50):
        weight = 1 / (variance + apart)
        mean = (weight * effect).sum(axis=0) / weight.sum(axis=0)
        own = apart / (apart + variance)
        mean_var = 1 / weight.sum(axis=0)
        guess = own * effect + (1 - own) * mean
        guess_var = own * variance + (1 - own) ** 2 * mean_var
        apart = ((guess - mean) ** 2 + guess_var).mean(axis=0)
    return guess, np.sqrt(guess_var)


def _seasons(sold: Floats, factor: Floats, inside: Floats, whole: Floats, days: Ints) -> Floats:
    """The log factor of a group on days that are not of its season: what it sells then, against what prices, weekdays
    and events would let expect from what it sells in the season."""
    goods = shelf()
    out = np.zeros(G)
    on = season_table(days) > 0
    for group in np.flatnonzero(goods.season_of_group >= 0):
        usual = np.exp(whole[goods.category_of_group[group]]) * factor[group].mean(axis=0)
        busy = inside[group] & on[goods.season_of_group[group]]
        quiet = inside[group] & ~on[goods.season_of_group[group]]
        packs = sold[group].sum(axis=0)
        if usual[busy].sum() > 0 and usual[quiet].sum() > 0:
            a_day = (packs[quiet].sum() + 0.5) / usual[quiet].sum()
            out[group] = min(np.log(a_day * usual[busy].sum() / (packs[busy].sum() + 0.5)), 0.0)
    return out
