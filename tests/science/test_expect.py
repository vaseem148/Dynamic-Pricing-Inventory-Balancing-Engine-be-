"""Expected sales against the formula in the docstring of `Learned`, written out by hand for one product at a time."""

import math
import time
from dataclasses import replace
from datetime import date
from functools import lru_cache

import numpy as np
import pytest

from science.calendar import EVENTS, day_of, event_table
from science.catalogue.arrays import shelf
from science.learn.expect import (
    SAME_MOOD,
    SAME_PRODUCT,
    beside_a_pile,
    buyers,
    day_factors,
    group_sum,
    leavers,
    nine_in_ten,
    reactions,
    remembered,
    rivals,
)
from science.live import Live
from science.types import FIRST_DAY, Floats, G, Ints, J, K, Learned, S
from tests.science.made_up import made_up

GOODS = shelf()
BELIEF = made_up()
NORMAL = BELIEF.normal_fils[:, GOODS.cluster_of]


@lru_cache(maxsize=1)
def evening() -> Live:
    return Live.open()


def by_hand(
    product: int, store: int, day: int, price: Ints, seen: Floats, rival: float, used: float
) -> float:
    """Packs of one product in one store, everything about the formula spelled out."""
    group, category = GOODS.group_of[product], GOODS.category_of[product]
    cluster, belief = GOODS.cluster_of[store], BELIEF

    def weight(other: int) -> float:
        x = math.log(price[other, store] / belief.normal_fils[other, cluster])
        gap = (x - seen[other, store]) * used
        worth = belief.level[other, store] - belief.pull[other, cluster] * x
        return math.exp(worth - belief.loss[group] * max(gap, 0) + belief.gain[group] * max(-gap, 0))

    everything = sum(weight(int(other)) for other in GOODS.members[group])
    usual = sum(math.exp(belief.level[int(other), store]) for other in GOODS.members[group])
    of_the_group = usual * (everything / usual) ** belief.reach[group]
    factor = belief.weekday[category, day % 7] + belief.event[category] @ event_table(day)[:, 0]
    return float(
        weight(product) / everything * of_the_group * math.exp(factor + belief.rival[category] * rival)
    )


def odd_prices(seed: int, *options: int) -> Ints:
    roll = np.random.default_rng(seed)
    return np.rint(NORMAL * np.exp(roll.normal(0, 0.08, (*options, J, S)))).astype(np.int64)


def quiet_days(belief: Learned) -> Learned:
    """The same belief in a year without weekends, events and seasons."""
    nothing = np.zeros_like(belief.event)
    return replace(belief, weekday=np.zeros_like(belief.weekday), event=nothing, season=np.zeros(G))


def test_it_is_the_formula_of_learned() -> None:
    price, roll = odd_prices(1), np.random.default_rng(5)
    seen, elsewhere = roll.normal(0, 0.05, (J, S)), roll.normal(0, 0.05, G)
    days = np.arange(FIRST_DAY + 17, FIRST_DAY + 24)  # Ramadan begins on the fifth of them
    found = buyers(BELIEF, days, seen, elsewhere).by_day(price)
    for product, store, step in ((0, 0, 0), (7, 3, 5), (120, 19, 6), (299, 11, 2)):
        if GOODS.season_of_group[GOODS.group_of[product]] >= 0:
            continue
        used = (1 - BELIEF.memory) ** (step / 7)
        group = GOODS.group_of[product]
        expected = by_hand(product, store, int(days[step]), price, seen, elsewhere[group], used)
        assert found[product, store, step] == pytest.approx(expected, rel=1e-9)


def test_normal_prices_on_a_usual_day_sell_the_level() -> None:
    assert buyers(quiet_days(BELIEF), FIRST_DAY).units(NORMAL) == pytest.approx(np.exp(BELIEF.level))


def test_the_days_together_are_the_sum_of_the_days() -> None:
    people = buyers(BELIEF, np.arange(FIRST_DAY, FIRST_DAY + 28), np.zeros((J, S)))
    for seed in range(3):
        price = odd_prices(seed)
        assert people.units(price) == pytest.approx(people.by_day(price).sum(axis=-1), rel=0.004)


def test_many_price_lists_at_once_are_each_of_them_alone() -> None:
    lists = odd_prices(3, 2, 4)
    people = buyers(BELIEF, [FIRST_DAY, FIRST_DAY + 1], np.full((J, S), 0.02), np.full(G, -0.03))
    together = people.units(lists)
    assert together.shape == (2, 4, J, S)
    assert together[1, 2] == pytest.approx(people.units(lists[1, 2]))
    assert people.by_day(lists)[0, 3] == pytest.approx(people.by_day(lists[0, 3]))


def test_some_groups_alone_say_the_same_as_among_all() -> None:
    groups = np.array([7, 3, 41])
    products = np.concatenate([GOODS.members[group] for group in groups])
    whole = buyers(made_up(), np.arange(FIRST_DAY, FIRST_DAY + 10), draws=5, place="cluster")
    prices = odd_prices(8, 6)[:, :, :K]
    some = whole.only(groups)
    assert np.allclose(some.units(prices[:, products]), whole.units(prices)[:, :, products], rtol=1e-12)
    assert np.allclose(some.by_day(prices[0][products]), whole.by_day(prices[0])[:, products], rtol=1e-12)


def test_a_cluster_sells_about_what_its_stores_sell() -> None:
    step = np.random.default_rng(4).normal(0, 0.08, (J, K))
    price = np.rint(BELIEF.normal_fils * np.exp(step)).astype(np.int64)
    days = np.arange(FIRST_DAY, FIRST_DAY + 7)
    together = buyers(BELIEF, days, place="cluster").units(price)
    apart = buyers(BELIEF, days).units(price[:, GOODS.cluster_of])
    stores = np.stack([apart[:, GOODS.cluster_of == cluster].sum(axis=1) for cluster in range(K)], axis=1)
    assert (
        np.abs(together / stores - 1).max() < 0.05
    )  # the stores of a cluster differ a little in what they sell
    assert together.sum() == pytest.approx(stores.sum(), rel=0.002)


def test_a_dearer_product_loses_buyers_to_its_neighbours_and_to_nobody_else() -> None:
    price = NORMAL.copy()
    price[7] = np.rint(price[7] * 1.1)
    people = buyers(BELIEF, FIRST_DAY)
    change = people.units(price) - people.units(NORMAL)
    group = GOODS.members[GOODS.group_of[7]]
    others = np.setdiff1d(group, [7])
    assert (change[7] < 0).all()
    assert (change[others] > 0).all()
    assert (change[group].sum(axis=0) < 0).all()
    assert (np.delete(change, group, axis=0) == 0).all()


def test_the_reaction_and_the_leavers_are_the_slopes_of_the_expected_sales() -> None:
    price = (
        np.rint(BELIEF.normal_fils * 1.05).astype(np.int64) * 1000
    )  # in thousandths, so that steps are small
    belief = replace(BELIEF, normal_fils=BELIEF.normal_fils * 1000)
    used = np.log(price / belief.normal_fils)[:, GOODS.cluster_of]
    people = buyers(belief, FIRST_DAY, used, place="cluster")
    before, product = people.units(price), 31
    dearer = price.copy()
    dearer[product] = np.rint(dearer[product] * 1.0001)
    after = people.units(dearer)
    quiet = replace(belief, loss=np.zeros(G), gain=np.zeros(G))
    slope = buyers(quiet, FIRST_DAY, used, place="cluster")
    lost = np.log(slope.units(dearer)[product] / slope.units(price)[product])
    reaction, _ = reactions(belief, price)
    assert -lost / np.log(dearer[product] / price[product]) == pytest.approx(reaction[product], rel=1e-3)
    takes, nobody = leavers(belief, price)
    gone = (before - after)[product].sum()
    slots = GOODS.slots[GOODS.group_of[product]]
    for slot, other in enumerate(slots):
        if other != product and GOODS.slot_used[GOODS.group_of[product], slot]:
            assert (after - before)[other].sum() / gone == pytest.approx(takes[product, slot], abs=0.01)
    assert takes.sum(axis=1) + nobody == pytest.approx(np.ones(J))
    assert (takes[~GOODS.slot_used[GOODS.group_of]] == 0).all()
    assert ((nobody > 0) & (nobody < 1)).all()


def test_a_surprise_wears_off_and_what_stays_is_the_price_itself() -> None:
    dearer = np.rint(NORMAL * 1.08).astype(np.int64)
    usual = quiet_days(BELIEF)
    by_day = buyers(usual, np.arange(FIRST_DAY, FIRST_DAY + 60)).by_day(dearer).sum(axis=(0, 1))
    used = buyers(usual, FIRST_DAY, np.log(dearer / NORMAL)).units(dearer).sum()
    assert (np.diff(by_day) > 0).all()
    assert by_day[0] < 0.97 * used
    assert by_day[-1] == pytest.approx(used, rel=0.01)


def test_what_people_remember_comes_from_the_books() -> None:
    books = evening().books
    seen = remembered(BELIEF, books)
    days = books.days
    part = 1 - (1 - BELIEF.memory) ** (1 / 7)
    for product, store in ((3, 2), (77, 18)):
        step = np.log(books.price_fils[product, store, :days] / NORMAL[product, store])
        mind = step[0]
        for today in step:
            mind += part * (today - mind)
        assert seen[product, store] == pytest.approx(mind, abs=1e-12)


def test_rivals_who_are_dearer_send_buyers() -> None:
    offer = evening().books.rival_fils[:, :, evening().books.days - 1].astype(np.int64)
    before = rivals(BELIEF, offer)
    after = rivals(BELIEF, np.rint(offer * 1.1).astype(np.int64))
    assert after - before == pytest.approx(np.full(G, math.log(1.1)), abs=2e-3)
    assert np.abs(before).max() < 0.4
    few = buyers(BELIEF, FIRST_DAY, elsewhere=before).units(NORMAL)
    more = buyers(BELIEF, FIRST_DAY, elsewhere=after).units(NORMAL)
    pull = np.log(more / few)
    assert pull == pytest.approx(
        np.repeat(BELIEF.rival[GOODS.category_of, None], S, axis=1) * math.log(1.1), abs=2e-3
    )


def test_a_group_out_of_its_season_sells_little() -> None:
    seasonal = np.flatnonzero(GOODS.season_of_group == 0)  # for Ramadan, whose goods come two weeks before it
    quiet, busy = FIRST_DAY, day_of(date(2027, 2, 1))
    factor = (
        day_factors(BELIEF, [quiet, busy])
        - (BELIEF.weekday[:, [quiet % 7, busy % 7]] + BELIEF.event @ event_table([quiet, busy]))[
            GOODS.category_of_group
        ]
    )
    assert factor[seasonal] == pytest.approx(np.stack([BELIEF.season[seasonal], 0 * seasonal], axis=1))
    assert factor[GOODS.season_of_group < 0] == pytest.approx(0)


# ---------------------------------------------------------------- draws


def test_the_draws_are_always_the_same_and_their_middle_is_the_best_guess() -> None:
    price = odd_prices(8)
    people = buyers(BELIEF, FIRST_DAY, draws=100)
    drawn = people.units(price)
    assert drawn.shape == (100, J, S)
    assert np.array_equal(drawn, buyers(BELIEF, FIRST_DAY, draws=100).units(price))
    best = buyers(BELIEF, FIRST_DAY).units(price)
    assert np.allclose(np.log(drawn).mean(axis=0), np.log(best), atol=0.03)
    assert np.allclose(people.by_day(price)[..., 0], drawn)
    lists = odd_prices(9, 5)
    assert np.allclose(people.units(lists)[:, 2], people.units(lists[2]))


def test_the_stores_of_a_cluster_share_the_mood_of_a_group() -> None:
    """What nobody can know today, a warm week or a fashion, is the same for the five stores: their sum is hardly surer
    than one of them. What only one store likes about one product is not."""
    sure = replace(
        BELIEF,
        pull_sd=np.zeros((J, K)),
        reach_sd=np.zeros(G),
        event_sd=np.zeros_like(BELIEF.event_sd),
        level_sd=np.full((J, S), 0.1),
    )
    packs = buyers(sure, FIRST_DAY, draws=400).units(BELIEF.normal_fils[:, GOODS.cluster_of])
    here = GOODS.cluster_of == 1
    together = np.log(group_sum(packs)[:, :, here].sum(axis=2)).std(axis=0)
    assert together == pytest.approx(np.full(G, 0.1 * SAME_MOOD**0.5), rel=0.2)


def test_who_knows_everything_has_no_doubt() -> None:
    sure = replace(
        BELIEF,
        pull_sd=np.zeros((J, K)),
        reach_sd=np.zeros(G),
        level_sd=np.zeros((J, S)),
        event_sd=np.zeros_like(BELIEF.event_sd),
    )
    low, high = nine_in_ten(buyers(sure, FIRST_DAY, draws=40).units(odd_prices(2)))
    assert low == pytest.approx(high)


def test_two_prices_are_compared_under_the_same_beliefs() -> None:
    """The level is uncertain by far more than the difference that a small step makes; that must not blur the step."""
    vague: Learned = replace(BELIEF, level_sd=np.full((J, S), 0.5))
    people = buyers(vague, FIRST_DAY, place="cluster", draws=200)
    now = BELIEF.normal_fils
    dearer = np.rint(now * 1.05).astype(np.int64)
    step = np.log(people.units(dearer).sum(axis=(1, 2)) / people.units(now).sum(axis=(1, 2)))
    assert step.std() < 0.03
    assert (step < 0).all()


# ---------------------------------------------------------------- reduced packs


def test_a_pile_takes_most_from_its_own_product() -> None:
    like, share, reach = np.array([0.5, 1.0, 3.0]), np.array([0.3, 0.3, 0.3]), np.array([0.3, 0.3, 0.3])
    pile, own, others = beside_a_pile(like, share, reach)
    assert (np.diff(pile) > 0).all()  # more off sells more
    assert (np.diff(own) < 0).all() and (np.diff(others) < 0).all()  # and takes more from the rest
    assert (own < others).all() and (others < 1).all()
    before, after = 1.0, share * (pile + own) + (1 - share) * others
    assert (after > before).all()  # some buyers come for the sticker alone
    assert (after - before < share * pile).all()  # but most would have bought something anyway


def test_no_pile_changes_nothing_and_other_piles_take_from_it() -> None:
    share, reach = np.array([0.3]), np.array([0.3])
    pile, own, others = beside_a_pile(np.zeros(1), share, reach)
    assert (pile[0], own[0], others[0]) == (0, 1, 1)
    alone, crowded = (beside_a_pile(np.ones(1), share, reach, piles)[0] for piles in (0.0, 0.4))
    assert crowded < alone


def test_piles_leave_the_group_as_big_as_its_attraction() -> None:
    """The group as a whole sells sum ** reach, with the pile and its product counting as one that is liked more."""
    like, share, reach = np.array([1.4]), np.array([0.25]), np.array([0.35])
    pile, own, others = beside_a_pile(like, share, reach)
    whole = share * (pile + own) + (1 - share) * others
    assert whole == pytest.approx((1 - share + share * (1 + like) ** (1 - SAME_PRODUCT)) ** reach)


# ---------------------------------------------------------------- time


def test_the_ladder_of_every_product_is_quick() -> None:
    """What the prices of a night ask: each product at 14 prices in every cluster, the others of its group as today."""
    most = GOODS.slots.shape[1]
    lists = np.repeat(BELIEF.normal_fils[None], 14 * most, axis=0).reshape(14, most, J, K)
    slot = np.arange(J) - GOODS.slots[GOODS.group_of, 0]
    for option in range(14):
        lists[option, slot, np.arange(J)] = np.rint(BELIEF.normal_fils * (0.9 + option * 0.015))
    people = buyers(BELIEF, np.arange(FIRST_DAY, FIRST_DAY + 28), place="cluster")
    people.units(lists[:1])
    start = time.perf_counter()
    units = people.units(lists)
    took = time.perf_counter() - start
    assert units.shape == (14, most, J, K)
    assert group_sum(units).shape == (14, most, G, K)
    assert took < 0.25  # 15 ms on a laptop; a busy computer gets time


def test_there_are_as_many_event_effects_as_events() -> None:
    assert BELIEF.event.shape == (12, len(EVENTS))
