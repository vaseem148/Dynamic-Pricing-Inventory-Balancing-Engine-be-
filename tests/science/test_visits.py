"""How many people come because of the prices that everybody compares: found in two years of visits, and only where it
is there."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from science.catalogue.arrays import shelf
from science.learn.visits import LIVED, following, known_gap, noticed, seen_by_now
from science.live import Live, history
from science.market.world import IMAGE_PULL
from science.types import K, S


def test_what_people_do_is_found_again() -> None:
    found = following(history())
    assert abs(found.pull - IMAGE_PULL) < 2 * found.sd
    assert found.sd < 0.1 * found.pull
    learned = Live.open().learned
    assert learned is not None
    assert learned.visits_pull == pytest.approx(found.pull)
    assert learned.visits_seen == pytest.approx(found.seen)


def test_nothing_is_found_where_nothing_is() -> None:
    """The same prices, and visits that follow the weekday, the size of the store and chance."""
    past, wrong = history(), 0
    days, roll = past.visits_day.shape[1], np.random.default_rng(7)
    for _ in range(20):
        usual = 600 * np.exp(roll.normal(0, 0.3, (S, 1)) + 0.1 * np.sin(np.arange(days) * 2 * np.pi / 7))
        found = following(replace(past, visits_day=roll.poisson(usual)))
        wrong += found.pull > 1.645 * found.sd
    assert wrong <= 4  # of twenty; one is expected


def test_the_gap_is_the_mean_step_to_the_other_shops() -> None:
    past, goods, day, store = history(), shelf(), 700, 3
    gap, steps = known_gap(past), []
    for product in goods.known:
        week = (past.first_day.min() + day - past.first_day[goods.category_of[product]]) // 7
        ours, theirs = past.price_fils[product, store, week], past.rival_fils[:, product, week]
        steps.append(np.log(ours) - np.log(theirs).mean())
    assert gap[store, day] == pytest.approx(np.mean(steps))
    seen = following(past).seen
    assert seen.shape == (K,)
    for cluster in range(K):
        mine = gap[np.flatnonzero(goods.cluster_of == cluster)[0]]
        assert 0.01 < (mine <= seen[cluster]).mean() < 0.03, "as cheap as that it was on a few days only"


def test_what_a_quarter_has_lived_with_for_two_weeks_it_has_seen() -> None:
    books, goods = Live.open().books, shelf()
    for page in (books.price_fils, books.rival_fils):  # weeks in which nothing moves
        page[..., : books.days] = page[..., [books.days - 1]]
    usual = seen_by_now(np.full(K, np.inf), books)
    here = np.flatnonzero(goods.cluster_of == 2)
    for days, more in ((LIVED - 1, 0.0), (LIVED, np.log(0.9))):
        cheaper = deepcopy(books)
        some = np.ix_(goods.known, here, np.arange(books.days - days, books.days))
        cheaper.price_fils[some] = np.rint(cheaper.price_fils[some] * 0.9)
        seen = seen_by_now(usual, cheaper)
        assert seen[2] == pytest.approx(usual[2] + more, abs=0.001)
        assert np.array_equal(np.delete(seen, 2), np.delete(usual, 2))
        assert np.array_equal(seen_by_now(seen, books), seen), "and it does not forget"


def test_people_notice_a_little_every_day() -> None:
    gap = np.zeros((S, 200))
    gap[:, 100:] = 0.05
    slow, fast = noticed(gap, np.array([0.02, 0.05]))
    assert (slow[:, :101] == 0).all()
    assert slow[0, 101] == pytest.approx(0.05 * 0.02)
    assert (fast[:, 101:] > slow[:, 101:]).all()
    assert fast[0, -1] == pytest.approx(0.05, rel=0.01)
