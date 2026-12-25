"""One market: the people who shop there, what they like, and everything that comes from outside.

A market is its number. Everything in it is drawn from that number once and never changes, whatever a shop does: who
lives where, what they like, when they need rice, what the suppliers ask. Every part has dice of its own, so a change in
one part leaves the others as they were.

The same numbers have to come out on every computer. Logarithms and the like may differ in the last bit between two
processors, so whatever comes out of them is rounded to a coarse grid before anything is compared with it; the rest is
plain adding and multiplying, which is the same everywhere.
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from science.calendar import EVENTS, event_table, season_table
from science.catalogue import catalogue
from science.catalogue.arrays import Shelf, shelf
from science.ladder import nearest
from science.types import C, Floats, G, Ints, J, K, R, S

Small = NDArray[np.float32]

SEED = 20270118
HOUSEHOLDS = 6000
WEEKS = 136  # two years, the days of a desk, and half a year for the laboratory
DAYS = 7 * WEEKS
VAT = 1.05
TASTE_STEP, PULL_STEP = 1 / 1024, 1 / 256

# Dice for each part of the market.
PEOPLE, GOODS, SHOCKS, RIVALS, MANAGER, SUPPLIERS, SHOPPERS = range(1, 8)

# How people choose: the same rules for everybody, the numbers per household are below.
LOSS, GAIN = 0.4, 0.2  # a price above the remembered one hurts more than one below it pleases
MEMORY = 3  # with each visit the remembered price moves an eighth (two to the third) of the way to the one on the shelf
UNIT = 1 / 8192  # remembered prices are kept in these steps of a log point (0.012 %)
NOTHING = 0.9  # what it is worth to buy none at all
RIVAL_PULL = 0.5  # how much of their price sensitivity people also feel towards the other shops
# How fast a shop gets a name for being dear, and how many visits that costs.
IMAGE_SPEED, IMAGE_PULL = 0.08, 5.0
VISITS_LEAST, VISITS_MOST = 0.5, 1.5  # but never fewer or more than that

# By category: bread, dairy, meat, produce, rice, oil, cans, drinks, tea, sweets, home, family.
PRICE_PULL = np.array([3.0, 3.8, 3.8, 3.2, 4.4, 4.3, 3.8, 3.6, 3.3, 3.1, 3.8, 3.3])
MARKDOWN_TRUST = np.repeat([0.8, 1.0], [4, 8])  # of fresh goods a reduced price draws less than a low one
STALE = np.array([0.22, 0.15, 0.22, 0.22, 0, 0, 0, 0, 0, 0, 0, 0])  # dislike for each day nearer to the end
VISITS_BY_WEEKDAY = np.array([0.90, 0.88, 0.92, 0.98, 1.10, 1.18, 1.04])  # Monday to Sunday

# Log change of the visits, and of what each category sells to a visitor, while an event is on.
VISITS_BY_EVENT = {
    "ramadan_eve": 0.10, "ramadan_first": 0.05, "ramadan_middle": 0.02, "ramadan_last": 0.05, "eid_al_fitr": -0.12,
    "eid_al_adha": -0.08, "shopping_festival": 0.01, "summer_surprises": -0.02, "white_friday": 0.02,
    "back_to_school": 0.02, "national_day": -0.02, "pay_day": 0.05, "heat": -0.04,
}  # fmt: skip
WISHES_BY_EVENT = {
    "ramadan_eve": (0.02, 0.08, 0.14, 0.06, 0.32, 0.30, 0.26, 0.20, 0.12, 0.16, 0.06, 0.00),
    "ramadan_first": (0.10, 0.20, 0.16, 0.20, 0.16, 0.14, 0.16, 0.24, 0.02, 0.18, -0.02, -0.06),
    "ramadan_middle": (0.06, 0.15, 0.08, 0.14, 0.04, 0.06, 0.06, 0.16, 0.00, 0.12, -0.04, -0.06),
    "ramadan_last": (0.04, 0.10, 0.10, 0.10, 0.00, 0.04, 0.02, 0.12, 0.04, 0.24, 0.06, 0.04),
    "eid_al_fitr": (-0.06, 0.02, 0.18, 0.02, -0.10, -0.08, -0.10, 0.18, 0.14, 0.36, -0.10, -0.06),
    "eid_al_adha": (-0.02, 0.04, 0.36, 0.08, 0.12, 0.08, -0.02, 0.16, 0.08, 0.24, -0.06, -0.05),
    "shopping_festival": (0.00, 0.00, 0.01, 0.01, 0.00, 0.00, 0.00, 0.04, 0.03, 0.06, 0.04, 0.05),
    "summer_surprises": (-0.02, 0.00, -0.02, 0.02, -0.03, -0.03, -0.02, 0.05, -0.03, 0.02, 0.03, 0.06),
    "white_friday": (0.00, 0.00, 0.00, 0.00, 0.03, 0.03, 0.03, 0.05, 0.05, 0.12, 0.20, 0.18),
    "back_to_school": (0.10, 0.06, 0.00, 0.03, 0.00, 0.00, 0.03, 0.08, 0.00, 0.10, 0.02, 0.10),
    "national_day": (0.04, 0.03, 0.14, 0.06, 0.03, 0.02, 0.02, 0.16, 0.05, 0.18, 0.00, 0.00),
    "pay_day": (0.01, 0.02, 0.08, 0.04, 0.10, 0.09, 0.05, 0.03, 0.05, 0.06, 0.08, 0.09),
    "heat": (-0.03, 0.03, -0.05, 0.05, -0.06, -0.04, -0.03, 0.20, -0.12, -0.05, 0.00, 0.03),
}  # fmt: skip

# The old price manager's margin on the cost, as a part of what would be best if every product stood alone: he takes
# less for the products that everybody compares and more for the others. How far he has found out in the years that the
# groups of a category differ; and how his shops do.
OLD_MARKUP_KNOWN, OLD_MARKUP_OTHERS = 0.85, 1.30
OLD_KNOWS_GROUPS = 0.5
OLD_CLUSTERS = np.array([0.045, 0.02, -0.01, -0.035])


def dice(market: int, *purpose: int) -> np.random.Generator:
    return np.random.default_rng([SEED, market, *purpose])


def grid(values: Floats, step: float) -> Floats:
    return np.asarray(np.rint(values / step) * step)


def wander(roll: np.random.Generator, shape: tuple[int, ...], sd: float, keep: float) -> Floats:
    """A number that wanders about zero from week to week and keeps a part of where it was."""
    path = np.empty(shape)
    path[..., 0] = roll.normal(0, sd, shape[:-1])
    fresh = sd * (1 - keep**2) ** 0.5
    for week in range(1, shape[-1]):
        path[..., week] = keep * path[..., week - 1] + roll.normal(0, fresh, shape[:-1])
    return path


@dataclass(frozen=True, slots=True, eq=False)
class Market:
    number: int
    shelf: Shelf
    # people
    store_of: Ints  # H
    cluster_of: Ints  # H
    visit: Floats  # H: chance to come on a usual day
    need: Small  # H x G: chance to want something of the group on a visit
    # H x J x 2: taste and price sensitivity, side by side because they are read together
    minds: NDArray[np.int16]
    away: Small  # H x G: price sensitivity towards the other shops
    # calendar
    visit_factor: Floats  # DAYS
    need_factor: Floats  # G x K x DAYS
    # goods
    cost_log: Floats  # J x WEEKS: dirhams without VAT
    cost_fils: Ints  # J x WEEKS
    first_fils: Ints  # J x K: shelf price of day 0, which "normal" means for the shoppers
    first_log: Floats  # J x K: its logarithm, in dirhams
    margin: Floats  # J x K: the old manager's, as a log step on the cost
    shock: Floats  # G x K x WEEKS: fashion, weather and all that nobody can explain
    stance: Floats  # R x G: how the rival's usual price of the known product stands to ours
    rival_noise: Floats  # R x G x WEEKS

    def taste(self, products: Ints) -> Floats:
        """H x products: how much each household likes them."""
        return np.asarray(self.minds[:, products, 0] * TASTE_STEP, dtype=np.float64)

    def pull(self, products: Ints) -> Floats:
        """H x products: how strongly their price moves each household."""
        return np.asarray(self.minds[:, products, 1] * PULL_STEP, dtype=np.float64)


def _habits() -> tuple[Floats, Floats, Floats]:
    with (Path(__file__).resolve().parent / "habits.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if [row["group"] for row in rows] != [group.name_en for group in catalogue().groups]:
        raise ValueError("habits.csv and groups.csv do not name the same groups")
    often, draw, lift = (
        np.array([float(row[name]) for row in rows]) for name in ("often", "draw", "season_lift")
    )
    return often, draw, lift


def _people(
    number: int, goods: Shelf, pull_of_group: Floats, often: Floats
) -> dict[str, NDArray[np.generic]]:
    roll = dice(number, PEOPLE)
    store_of = np.repeat(np.arange(S), goods.households)
    cluster_of = goods.cluster_of[store_of]
    kind = roll.choice(4, HOUSEHOLDS, p=[0.35, 0.30, 0.25, 0.10])  # from the most careful to the least
    careful = np.array([1.25, 1.05, 0.90, 0.65])[kind] * np.array([0.85, 0.95, 1.05, 1.15])[cluster_of]
    by_group = pull_of_group * careful[:, None] * np.exp(roll.normal(0, 0.20, (HOUSEHOLDS, G)))
    by_product = np.exp(roll.normal(0, 0.12, J))
    liked = roll.normal(0, 0.45, J)
    fine = np.array([-0.5, -0.1, 0.1, 0.6])[kind][:, None] * goods.tier
    taste = liked + fine + roll.normal(0, 0.7, (HOUSEHOLDS, J))
    pull = by_group[:, goods.group_of] * by_product
    need = np.clip(roll.gamma(4, 0.25, (HOUSEHOLDS, G)) * often, 0.004, 0.85)
    return {
        "store_of": store_of,
        "cluster_of": cluster_of,
        "visit": grid(np.clip(roll.beta(4, 7, HOUSEHOLDS), 0.05, 0.8), 2**-20),
        "need": grid(need, 2**-20).astype(np.float32),
        "minds": np.stack([np.rint(taste / TASTE_STEP), np.rint(pull / PULL_STEP)], axis=2).astype(np.int16),
        "away": grid(by_group * RIVAL_PULL, 2**-8).astype(np.float32),
    }


def _calendar(number: int, goods: Shelf, shock: Floats, lift: Floats) -> tuple[Floats, Floats]:
    """How many come, and what they want, by day: the year, the weekday, events, seasons, and the unexplained part."""
    days = np.arange(DAYS)
    _, wishes, weekday, tide = _calendar_truth(number)
    on = event_table(days)
    visits = VISITS_BY_WEEKDAY[days % 7] * np.exp(np.array([VISITS_BY_EVENT[name] for name in EVENTS]) @ on)
    year = days / 365.25 * 2 * np.pi
    category = wishes @ on + weekday[:, days % 7] + 0.07 * np.sin(year + tide[:, None])
    season = season_table(days)[np.maximum(goods.season_of_group, 0)]
    off = np.where(goods.season_of_group[:, None] >= 0, 1 - season, 0.0) * lift[:, None]
    group = category[goods.category_of_group] - off
    wanted = np.exp(group[:, None, :] + shock[:, :, days // 7])
    return grid(visits, 2**-20), grid(wanted, 2**-20)


def _calendar_truth(number: int) -> tuple[Floats, Floats, Floats, Floats]:
    """Log factors: events on visits (E) and on wishes (C x E), weekdays on wishes (C x 7), the phase of the year."""
    roll = dice(number, SHOCKS, 1)
    wishes = np.array([WISHES_BY_EVENT[name] for name in EVENTS]).T + roll.normal(0, 0.02, (C, len(EVENTS)))
    weekday = roll.normal(0, 0.035, (C, 7))
    weekday -= weekday.mean(axis=1, keepdims=True)
    visits = np.array([VISITS_BY_EVENT[name] for name in EVENTS])
    return visits, wishes, weekday, roll.uniform(0, 2 * np.pi, C)


def _costs(number: int, goods: Shelf) -> Floats:
    """Costs stay for weeks and then jump: some with the whole category, some alone, and a little dearer every year."""
    roll = dice(number, GOODS)
    together = np.cumsum((roll.random((C, WEEKS)) < 0.05) * roll.normal(0.004, 0.05, (C, WEEKS)), axis=1)
    alone = np.cumsum((roll.random((J, WEEKS)) < 0.06) * roll.normal(0.002, 0.055, (J, WEEKS)), axis=1)
    path = np.log(goods.first_cost_fils / 100)[:, None] + together[goods.category_of] + alone
    return grid(path, 2**-16)


@lru_cache(maxsize=2)
def market(number: int = 1) -> Market:
    goods = shelf()
    often, draw, lift = _habits()
    roll = dice(number, GOODS, 1)
    pull_of_group = PRICE_PULL[goods.category_of_group] * draw * np.exp(roll.normal(0, 0.08, G))
    cost_log = _costs(number, goods)
    # What a shop would add to the cost if every product of the category, or of the group, were alike.
    category, group = (1 / (pull * 0.85 - 1) for pull in (PRICE_PULL[goods.category_of_group], pull_of_group))
    found = category ** (1 - OLD_KNOWS_GROUPS) * group**OLD_KNOWS_GROUPS
    his = np.where(goods.known_value, OLD_MARKUP_KNOWN, OLD_MARKUP_OTHERS)
    markup = his * found[goods.group_of] * np.exp(roll.normal(0, 0.06, J))
    margin = grid(np.log1p(np.clip(markup, 0.12, 0.75))[:, None] + OLD_CLUSTERS, 2**-16)
    first_fils = nearest(np.exp(cost_log[:, :1] + margin) * VAT * 100)
    shocks = dice(number, SHOCKS)
    shock = grid(wander(shocks, (G, K, WEEKS), 0.10, 0.6), 2**-16)
    rivals = dice(number, RIVALS)
    stance = np.array([-0.03, 0.01, 0.04])[:, None] + rivals.normal(0, 0.025, (R, G))
    visit_factor, need_factor = _calendar(number, goods, shock, lift)
    return Market(
        number=number,
        shelf=goods,
        **_people(number, goods, pull_of_group, often),  # type: ignore[arg-type]
        visit_factor=visit_factor,
        need_factor=need_factor,
        cost_log=cost_log,
        cost_fils=np.rint(np.exp(cost_log) * 100).astype(np.int64),
        first_fils=first_fils,
        first_log=grid(np.log(first_fils / 100), 2**-20),
        margin=margin,
        shock=shock,
        stance=grid(stance, 2**-16),
        rival_noise=grid(wander(rivals, (R, G, WEEKS), 0.05, 0.8), 2**-16),
    )
