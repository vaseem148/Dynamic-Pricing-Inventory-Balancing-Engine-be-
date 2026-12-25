"""Second step: how much a whole group sells when its prices move.

This is where a simple comparison goes wrong. The old price manager takes a little more for what people want to buy
anyway, so high prices and high sales come together, and who only looks at both believes that prices hardly matter. So
only those price moves count here that had nothing to do with the demand of the week: the supplier's costs, the prices
that were tried for their own sake, and the offers, which are planned long before (they are the instruments of a
regression in two stages).

What whole categories do from week to week (Ramadan, pay day, the time of the year) is taken out; what is left moves
slowly by itself (fashion, weather), and the regression takes that into account: ten weeks of the same mood are not ten
proofs."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize

from science.calendar import season_table
from science.catalogue.arrays import shelf
from science.learn.expect import group_sum, of_group
from science.learn.weeks import Weeks, by_cluster, stores_of
from science.learn.within import Split, felt
from science.types import C, Floats, G, K

# The old manager looked at a quarter of the prices each week: so slowly do costs reach the shelf.
REVIEWED = 0.25
LEAST_SOLD = 40  # packs of a group in a cluster and week; fewer say little and have no good logarithm
LEAST_REACH, MOST_REACH = 0.02, 0.95
FORM_REACH = 0.08  # what the formula itself is wrong by, measured in the markets 7, 8 and 9 (see pool.py)


@dataclass(frozen=True, slots=True, eq=False)
class Outside:
    reach: Floats  # G
    reach_sd: Floats
    rival: Floats  # C: log change of the sales when the other shops are one log point dearer
    by_price: Floats  # G x K x W: log factor that prices, empty shelves, stickers and rivals make
    strength: Floats  # C: how well the instruments explain the prices (F statistic; below 10 they would say nothing)
    mood: tuple[float, float]  # deviation of the unexplained weeks, and how much of it stays for the next


@dataclass(frozen=True, slots=True, eq=False)
class _Panel:
    """G x K x W each."""

    sales: Floats  # log of packs per visit
    sold: Floats  # packs
    draw: Floats  # attraction of the group: log sum of the weights
    causes: Floats  # 3 x G x K x W: costs, trials and offers, as they move the attraction
    rivals: Floats
    out: Floats  # share of the week out of the season


def _groups(values: Floats) -> Floats:
    """J x K x W to G x K x W."""
    return np.moveaxis(group_sum(np.moveaxis(values, 0, -2)), -2, 0)


def _panel(weeks: Weeks, pull: Floats, first: Split) -> _Panel:
    goods, history = shelf(), weeks.history
    weight = np.exp(first.liking)
    share = np.stack(
        [(weight / of_group(group_sum(weight)))[:, one].mean(axis=1) for one in stores_of()], axis=1
    )
    there = by_cluster(weeks.there) / stores_of().shape[1]
    draw = (
        share[:, :, None]
        * there
        * first.stickers
        * np.exp(-pull[:, :, None] * felt(weeks.step, first.habits))
    )
    sold = _groups(by_cluster(history.units.astype(np.float64)))
    visits = by_cluster(history.visits.astype(np.float64))[goods.category_of_group]
    moves = -(share * pull)[:, :, None]
    cost = np.log(history.cost_fils.astype(np.float64))
    passed = np.empty_like(cost)
    passed[:, 0] = cost[:, 0]
    for week in range(1, weeks.number):
        passed[:, week] = passed[:, week - 1] + REVIEWED * (cost[:, week] - passed[:, week - 1])
    first_store = stores_of()[:, 0]
    offers = np.log(history.price_fils[:, first_store] / history.normal_fils)
    known = (
        np.log(np.maximum(history.rival_fils[:, goods.known], 1))
        - np.log(weeks.normal_fils[goods.known]).mean(axis=1)[:, None]
    )
    days = history.first_day[goods.category_of_group][:, None] + np.arange(7 * weeks.number)
    season = np.stack(
        [season_table(row)[max(which, 0)] for row, which in zip(days, goods.season_of_group, strict=True)]
    )
    out = np.where(
        goods.season_of_group[:, None] >= 0, 1 - season.reshape(G, weeks.number, 7).mean(axis=2), 0.0
    )
    return _Panel(
        sales=np.log(np.maximum(sold, 0.5) / visits),
        sold=sold,
        draw=np.log(_groups(draw)),
        causes=np.stack(
            [_groups(moves * passed[:, None]), _groups(moves * history.trial), _groups(moves * offers)]
        ),
        rivals=np.repeat(known.mean(axis=0)[:, None], K, axis=1),
        out=np.repeat(out[:, None], K, axis=1),
    )


def outside(weeks: Weeks, first: Split, pull: Floats) -> Outside:
    """`pull` (J x K) are the pulls of the first step after they have learned from each other."""
    panel = _panel(weeks, pull, first)
    mood = (0.1, 0.6)
    for _ in range(2):  # the first round shows how the unexplained part moves; the second counts with it
        found = [_category(panel, category, mood) for category in range(C)]
        mood = _mood_of(panel, [one.rest for one in found])
    found = [_category(panel, category, mood) for category in range(C)]
    reach = np.concatenate([one.reach for one in found])
    reach_var = np.concatenate([one.error for one in found])
    size = np.log(shelf().slot_used.sum(axis=1))
    reach, reach_sd = _towards_each_other(reach, reach_var, np.column_stack([np.ones(G), size - size.mean()]))
    reach = np.clip(reach, LEAST_REACH, MOST_REACH)
    rival, _ = _towards_each_other(
        np.array([one.rival for one in found]), np.array([one.rival_error for one in found]), np.ones((C, 1))
    )
    return Outside(
        reach=reach,
        reach_sd=np.hypot(reach_sd, FORM_REACH),
        rival=rival,
        by_price=reach[:, None, None] * panel.draw
        + rival[shelf().category_of_group][:, None, None] * panel.rivals,
        strength=np.array([one.strength for one in found]),
        mood=mood,
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Found:
    reach: Floats  # the groups of the category
    error: Floats  # variance
    rival: float
    rival_error: float
    strength: float
    rest: Floats  # groups x K x W: what nothing explains, not a number where a week was left out


def _category(panel: _Panel, category: int, mood: tuple[float, float]) -> _Found:
    """One category: 2SLS with every week, and every group in every cluster, having a level of its own."""
    groups = np.flatnonzero(shelf().category_of_group == category)
    size, weeks = groups.size, panel.sales.shape[2]
    seasonal = shelf().season_of_group[groups] >= 0
    out_of_season = panel.out[groups]
    good = (panel.sold[groups] >= LEAST_SOLD) & ((out_of_season == 0) | (out_of_season == 1))
    own_group = np.repeat(np.eye(size), K * weeks, axis=0)
    level = np.repeat(np.eye(size * K), weeks, axis=0)
    week = np.tile(np.eye(weeks), (size * K, 1))[:, 1:]
    out = (own_group * out_of_season.ravel()[:, None])[:, seasonal]
    known = np.column_stack([level, week, out, panel.rivals[groups].ravel()])
    draws = own_group * panel.draw[groups].ravel()[:, None]
    causes = np.column_stack([own_group * cause[groups].ravel()[:, None] for cause in panel.causes])
    sales = panel.sales[groups].ravel()
    table = np.column_stack([sales, draws, known, causes]).reshape(size * K, weeks, -1)
    flat = _flatten(table, good.reshape(size * K, weeks), panel.sold[groups], mood)
    two = two_stages(*np.split(flat, np.cumsum([1, size, known.shape[1]]), axis=1))
    unexplained = sales - draws @ two.effect - known @ two.others
    return _Found(
        reach=two.effect,
        error=np.diag(two.error),
        rival=float(two.others[-1]),
        rival_error=two.last_error,
        strength=two.strength,
        rest=np.where(good.ravel(), unexplained, np.nan).reshape(size, K, weeks),
    )


@dataclass(frozen=True, slots=True, eq=False)
class TwoStages:
    effect: Floats  # of each moved column
    error: Floats  # its covariance
    others: Floats  # the effects of what is known beforehand
    last_error: float  # variance of the last one of them
    strength: float  # the smallest F statistic of the first stage


def two_stages(seen: Floats, moved: Floats, known: Floats, causes: Floats) -> TwoStages:
    """Two-stage least squares. `moved` (prices) may answer to what is not explained in `seen` (sales); so only the part
    of it counts that the `causes` and what is `known` beforehand explain."""
    # What is known is taken out of the three others; what remains is small and quick.
    root = np.linalg.qr(known)[0]
    sales, prices, reasons = (part - root @ (root.T @ part) for part in (seen, moved, causes))
    basis = np.linalg.qr(reasons)[0]
    explained = basis @ (basis.T @ prices)
    inner = np.linalg.inv(explained.T @ prices)
    effect = inner @ (explained.T @ sales)[:, 0]
    rest = sales[:, 0] - prices @ effect
    free = len(rest) - known.shape[1] - moved.shape[1]
    # The rows are scaled so that pure luck leaves 1; less than that is no knowledge.
    size_of_rest = max(float(rest @ rest) / free, 1.0)
    by_the_causes = (explained**2).sum(axis=0) / reasons.shape[1]
    by_others = ((prices - explained) ** 2).sum(axis=0) / free
    return TwoStages(
        effect=effect,
        error=inner * size_of_rest,
        others=np.linalg.lstsq(known, seen[:, 0] - moved @ effect, rcond=None)[0],
        last_error=float(np.linalg.pinv(known.T @ known)[-1, -1]) * size_of_rest,
        strength=float((by_the_causes / by_others).min()),
    )


def _flatten(table: Floats, good: Floats, sold: Floats, mood: tuple[float, float]) -> Floats:
    """Rows of the same group and cluster depend on each other, because a mood lasts for weeks. This turns them into
    rows that do not, and that are all as reliable. Weeks that say nothing are left out."""
    deviation, stays = mood
    weeks = np.arange(table.shape[1])
    lasting = deviation**2 * stays ** np.abs(weeks[:, None] - weeks)
    chance = 1 / np.maximum(sold.reshape(table.shape[:2]), 1)
    rows = []
    for one, some, luck in zip(table, good, chance, strict=True):
        root = np.linalg.cholesky(lasting[np.ix_(some, some)] + np.diag(luck[some]))
        rows.append(linalg.solve_triangular(root, one[some], lower=True))
    return np.concatenate(rows)


def _mood_of(panel: _Panel, rests: list[Floats]) -> tuple[float, float]:
    """How far the unexplained part goes, and how much of it is still there a week later."""
    rest = np.concatenate(rests)
    luck = float(np.nanmean(np.where(np.isnan(rest), np.nan, 1 / np.maximum(panel.sold, 1))))
    together = [float(np.nanmean(rest[:, :, lag:] * rest[:, :, : rest.shape[2] - lag])) for lag in range(4)]
    stays = float(np.clip((together[2] + together[3]) / max(together[1] + together[2], 1e-9), 0.0, 0.9))
    return max(together[0] - luck, 1e-4) ** 0.5, stays


def _towards_each_other(value: Floats, variance: Floats, design: Floats) -> tuple[Floats, Floats]:
    """Numbers that were found one by one move towards their common line, the less certain ones further."""

    def fit(apart: float) -> tuple[Floats, Floats, float]:
        weight = 1 / (variance + apart)
        middle = np.linalg.inv((design * weight[:, None]).T @ design)
        line = middle @ (design * weight[:, None]).T @ value
        rest = value - design @ line
        misfit = -np.log(weight).sum() - np.linalg.slogdet(middle)[1] + (weight * rest**2).sum()
        return line, middle, float(misfit)

    found = optimize.minimize_scalar(lambda size: fit(np.exp(size))[2], bounds=(-12, 2), method="bounded")
    apart = float(np.exp(found.x))
    line, middle, _ = fit(apart)
    own = apart / (apart + variance)
    common = design @ line
    common_var = np.einsum("ij,jk,ik->i", design, middle, design)
    return own * value + (1 - own) * common, np.sqrt(own * variance + (1 - own) ** 2 * common_var)
