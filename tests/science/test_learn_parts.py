"""The parts of the learning, each for itself: against two libraries that everybody trusts, and against numbers that were
put in by hand."""

from functools import lru_cache

import numpy as np
import pytest
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy.special import gammaln

from science.catalogue.arrays import shelf
from science.learn.expect import SAME_PRODUCT, beside_a_pile, buyers, group_sum, of_group, remembered, rivals
from science.learn.outside import outside, two_stages
from science.learn.pool import pool
from science.learn.stickers import _Piles, stickers
from science.learn.weeks import Weeks, weeks_of
from science.learn.within import Habits, Split, _Puzzle, felt, split
from science.live import Live, history
from science.types import LOOK_DAYS, C, Floats, G, J, K, ReducedLog, S
from tests.science.made_up_history import made_up_history

GOODS = shelf()


@lru_cache(maxsize=1)
def made_up_weeks() -> tuple[Weeks, Split]:
    weeks = weeks_of(made_up_history(seed=3, reacts=0.4, weeks=40)[0])
    return weeks, split(weeks)


# ---------------------------------------------------------------- which product of a group people take


def test_the_split_is_that_of_statsmodels() -> None:
    """A split of given totals is a Poisson regression in which every store and week has a level of its own, and every
    product in every store too. Written out that way it is slow, but another program can solve it."""
    weeks, _ = made_up_weeks()
    habits, group, cluster = Habits(0.3, 0.35, 0.2), 7, 2
    ours = _Puzzle.of(weeks, np.array([group]), np.ones_like(weeks.step)).solve(felt(weeks.step, habits))
    products, stores = GOODS.members[group], np.flatnonzero(GOODS.cluster_of == cluster)
    sold = weeks.sold[products][:, stores]
    price = np.repeat(felt(weeks.step, habits)[products, cluster][:, None], stores.size, axis=1)
    size, many, long = sold.shape
    which, where, when = (axis.ravel() for axis in np.indices(sold.shape))
    totals = np.eye(many * long)[where * long + when]
    likings = np.eye(size * many)[which * many + where].reshape(-1, size, many)[:, 1:].reshape(sold.size, -1)
    moves = -np.eye(size)[which] * price.ravel()[:, None]
    fit = sm.GLM(sold.ravel(), np.column_stack([moves, likings, totals]), family=sm.families.Poisson()).fit(
        scale="X2"
    )
    assert ours.pull[cluster, :size] == pytest.approx(fit.params[:size], rel=1e-3)
    error = np.sqrt(np.diag(ours.error[cluster]))[:size]
    assert error == pytest.approx(fit.bse[:size], rel=0.05)


def test_a_product_that_was_missing_leaves_its_buyers_to_the_others() -> None:
    """With empty shelves in the book the pulls stay what they were with full ones."""
    past, true = made_up_history(seed=3, reacts=0.4, weeks=40)
    roll = np.random.default_rng(8)
    there = np.where(roll.random(past.units.shape) < 0.15, roll.uniform(0.3, 0.9, past.units.shape), 1.0)
    share = past.units / np.maximum(_of_the_group(past.units), 1)
    sold = roll.binomial(past.units, there) + _taken_over(past.units, there, share, roll)
    past.units[:] = sold
    past.open_share[:] = there
    found = split(weeks_of(past)).pull
    assert abs(np.log(found / true.pull).mean()) < 0.04


def _of_the_group(units: np.ndarray) -> np.ndarray:
    whole = np.zeros((G, *units.shape[1:]))
    np.add.at(whole, GOODS.group_of, units)
    return np.asarray(whole[GOODS.group_of])


def _taken_over(units: np.ndarray, there: Floats, share: Floats, roll: np.random.Generator) -> np.ndarray:
    """Whoever does not find a product takes one of its neighbours, as often as these are liked."""
    lost = _of_the_group(units * (1 - there))
    left = np.maximum(_of_the_group(share * there), 1e-9)
    return np.asarray(roll.poisson(lost * share * there / left))


# ---------------------------------------------------------------- what products learn from each other


def test_pools_keep_what_is_known_well_and_share_the_rest() -> None:
    _, first = made_up_weeks()
    alone = np.sqrt(np.stack([np.diagonal(first.error[g, k]) for g in range(G) for k in range(K)])).reshape(
        G, K, -1
    )
    together = pool(first.pull, first.error)
    own = np.stack([alone[GOODS.group_of[j], :, j - GOODS.members[GOODS.group_of[j]][0]] for j in range(J)])
    moved = np.abs(np.log(together.pull / np.clip(first.pull, 0.5, 12)))
    sure, vague = own < np.quantile(own, 0.2), own > np.quantile(own, 0.8)
    assert moved[vague].mean() > 3 * moved[sure].mean()
    assert (together.sd[vague] < own[vague]).mean() > 0.95


# ---------------------------------------------------------------- how much a whole group sells


def test_two_stages_are_those_of_linearmodels() -> None:
    roll = np.random.default_rng(11)
    rows = 900
    known = np.column_stack([np.ones(rows), roll.normal(size=(rows, 3))])
    causes, hidden = roll.normal(size=(rows, 4)), roll.normal(size=rows)
    price = causes @ roll.normal(size=(4, 2)) + known @ roll.normal(size=(4, 2)) + hidden[:, None]
    seen = price @ [[-0.7], [0.4]] + known @ roll.normal(size=(4, 1)) + 2 * hidden[:, None]
    seen += roll.normal(size=(rows, 1))
    ours = two_stages(seen, price, known, causes)
    theirs = IV2SLS(seen, known, price, causes).fit(cov_type="unadjusted", debiased=True)
    assert ours.effect == pytest.approx(np.asarray(theirs.params)[4:], rel=1e-8)
    assert ours.others == pytest.approx(np.asarray(theirs.params)[:4], rel=1e-8)
    assert ours.error == pytest.approx(np.asarray(theirs.cov)[4:, 4:], rel=1e-8)
    plain = np.linalg.lstsq(np.column_stack([price, known]), seen, rcond=None)[0][:2, 0]
    assert np.abs(ours.effect - [-0.7, 0.4]).max() < 0.1 < np.abs(plain - [-0.7, 0.4]).max()


def test_the_causes_of_the_price_moves_say_enough() -> None:
    """An instrument that hardly moves the price would find anything; from an F of 10 on it is taken seriously."""
    weeks = weeks_of(history())
    first = split(weeks)
    found = outside(weeks, first, pool(first.pull, first.error).pull)
    assert (found.strength > 10).all()
    assert np.median(found.strength) > 50


# ---------------------------------------------------------------- reduced packs


def _log(pull: float, stale: float, front: float) -> tuple[ReducedLog, Floats, Floats]:
    """Piles of the first four categories on sixty days, sold as the formula says, some of them to the last pack."""
    roll = np.random.default_rng(21)
    days, lines = 60, 40_000
    full = np.full((J, S, days), np.nan)
    full[GOODS.fresh] = roll.uniform(1, 12, (GOODS.fresh.size, S, 1))
    share = np.repeat((1 / GOODS.slot_used.sum(axis=1))[GOODS.group_of][:, None, None], S, axis=1)
    share = np.repeat(share, days, axis=2)
    place = roll.choice(GOODS.fresh.size * S * days, lines, replace=False)
    row, store, day = np.unravel_index(place, (GOODS.fresh.size, S, days))
    product = GOODS.fresh[row]
    percent, left = roll.choice([0, 10, 20, 30, 50], lines), roll.integers(1, 5, lines)
    like = np.exp(-pull * np.log1p(-percent / 100) - stale * np.maximum(LOOK_DAYS - left, 0))
    # One pile a day and group, so that each stands for itself.
    _, first = np.unique(day * S * G + store * G + GOODS.group_of[product], return_index=True)
    beside = full[product, store, day]
    wanted, _, _ = beside_a_pile(like, share[product, store, day], np.full(lines, 0.3))
    mean = np.where(percent > 0, beside * wanted, beside * front)
    there = roll.integers(1, 14, lines)
    sold = np.minimum(roll.poisson(mean), there)
    keep = np.sort(first)
    parts = (product, store, day, left, percent, there, sold)
    return ReducedLog(*(part[keep].astype(np.int64) for part in parts)), full, share


def test_the_pull_of_a_sticker_is_found_though_piles_run_out() -> None:
    log, full, share = _log(pull=3.1, stale=0.17, front=0.22)
    assert (log.sold == log.on_shelf).mean() > 0.2
    found = stickers(log, full, share, np.full(J, 0.3), np.full(C, 3.0))
    assert found.pull[:4] == pytest.approx(3.1, abs=0.25)
    assert found.stale[:4] == pytest.approx(0.17, abs=0.03)
    assert found.front == pytest.approx(0.22, abs=0.02)
    assert (np.abs(found.pull[:4] - 3.1) < 3 * found.pull_sd[:4]).all()
    assert (found.pull[4:] == 3.0).all()  # no reduced packs, nothing learned


def test_one_pile_is_counted_as_everywhere_else() -> None:
    log, full, share = _log(pull=3.1, stale=0.17, front=0.22)
    lines = np.flatnonzero(log.percent_off > 0)[:50]
    beside = full[log.product, log.store, log.day]
    piles = _Piles.of(log, lines, beside, share, np.full(J, 0.3))
    like = np.exp(3.1 * piles.cut - 0.17 * piles.near)
    assert piles.expected(3.1, 0.17) == pytest.approx(
        beside[lines] * beside_a_pile(like, piles.share, np.full(50, 0.3))[0]
    )


def test_stickers_are_foreseen_on_days_that_were_not_learned_from() -> None:
    """Two weeks after the last day of the learning, every reduced pile under the old manager: what was expected of it in
    the morning, and what was sold of it."""
    live, wanted, sold, percents = Live.open(), [], [], []
    for _ in range(14):
        learned, day = live.learned, live.day
        assert learned is not None
        shop = live.old_manager.shop_day(day, varied=True)
        ages = live.stock()[1]
        elsewhere = live.books.rival_fils[:, :, live.books.days - 1].astype(np.int64)
        people = buyers(learned, day, remembered(learned, live.books), rivals(learned, elsewhere))
        full = people.units(shop.price_fils)
        share = full / of_group(group_sum(full))
        row, store, age = np.nonzero((shop.markdown_percent > 0) & (ages > 0))
        product, percent = GOODS.fresh[row], shop.markdown_percent[row, store, age]
        category = GOODS.category_of[product]
        like = np.exp(
            -learned.markdown_pull[category] * np.log1p(-percent / 100)
            - learned.stale[category] * np.maximum(LOOK_DAYS - (age + 1), 0)
        )
        several = np.zeros((J, S))
        np.add.at(several, (product, store), like)
        pile, _, _ = beside_a_pile(several, share, of_group(learned.reach[:, None]), _others(several, share))
        asked = (full * pile)[product, store] * like / several[product, store]
        there = ages[row, store, age]
        sales = live.run(shop)
        assert sales.sold_by_age is not None
        wanted.append(_at_most(asked, there))
        sold.append(sales.sold_by_age[row, store, age])
        percents.append(percent)
    hoped, real, percent = np.concatenate(wanted), np.concatenate(sold), np.concatenate(percents)
    assert real.sum() == pytest.approx(hoped.sum(), rel=0.05)
    for much in (20, 30, 40, 50):
        assert real[percent == much].sum() == pytest.approx(hoped[percent == much].sum(), rel=0.1)


def _others(several: Floats, share: Floats) -> Floats:
    """The crowd that the piles of the other products of a group add."""
    crowd = share * ((1 + several) ** (1 - SAME_PRODUCT) - 1)
    return np.asarray(of_group(group_sum(crowd)) - crowd)


def _at_most(mean: Floats, there: np.ndarray) -> Floats:
    """The mean of a Poisson number that cannot be more than what is there."""
    counts = np.arange(80)[:, None]
    chance = np.exp(counts * np.log(np.maximum(mean, 1e-12)) - mean - gammaln(counts + 1))
    return np.asarray((np.minimum(counts, there) * chance).sum(axis=0) + there * (1 - chance.sum(axis=0)))
