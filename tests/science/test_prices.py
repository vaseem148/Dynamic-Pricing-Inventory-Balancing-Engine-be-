"""Proposed prices: every rule holds whatever the shop looks like, and the numbers beside a price agree to the fils."""

import time
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from unittest import mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.decide import prices
from science.decide.prices import new_prices, propose
from science.decide.review import Start, cluster_prices
from science.ladder import LADDER, nearest
from science.live import Live
from science.types import FIRST_DAY, Books, Ints, J, K, Learned, PriceProposal, Rules
from tests.science.made_up import made_up

GOODS = shelf()
FIRST_STORE = np.array([int(np.flatnonzero(GOODS.cluster_of == cluster)[0]) for cluster in range(K)])


@lru_cache(maxsize=1)
def evening() -> tuple[Learned, Books, Ints, Start]:
    live = Live.open()
    return made_up(books=live.books), live.books, live.stock()[0], Start.of(live.books)


def other_books(
    price_fils: Ints | None = None,  # J x K
    cost_fils: Ints | None = None,  # J
    since: Ints | None = None,  # J x K
    rival_fils: Ints | None = None,  # R x J
) -> Books:
    """The books of the first evening with another last day."""
    books = evening()[1]
    last = books.days - 1
    pages = {name: getattr(books, name).copy() for name in ("price_fils", "cost_fils", "rival_fils")}
    if price_fils is not None:
        pages["price_fils"][:, :, last] = price_fils[:, GOODS.cluster_of]
    if cost_fils is not None:
        pages["cost_fils"][:, last] = cost_fils
    if rival_fils is not None:
        pages["rival_fils"][:, :, last] = rival_fils
    began = books.price_since if since is None else since[:, GOODS.cluster_of]
    return replace(books, **pages, price_since=began)


def today(books: Books) -> tuple[Ints, Ints]:
    """Prices (J x K) and costs (J) of the last day in the books."""
    last = books.days - 1
    return books.price_fils[:, FIRST_STORE, last].astype(np.int64), books.cost_fils[:, last].astype(np.int64)


rules_of_a_desk = st.builds(
    Rules,
    least_margin_percent=st.sampled_from([0.0, 8.0, 15.0, 25.0]),
    largest_step_percent=st.sampled_from([1.0, 3.0, 6.5, 10.0, 20.0, 30.0]),
    rest_days=st.sampled_from([7, 14, 40]),
    known_value_percent=st.sampled_from([0.0, 5.0, 20.0]),
    price_level_percent=st.sampled_from([-3.0, 0.0, 2.0, 10.0]),
    labels_per_night=st.sampled_from([5, 9, 30, 200]),
    sure_percent=st.sampled_from([50.0, 72.5, 80.0, 99.0]),
    allow_rises_with_permission=st.booleans(),
)


@settings(max_examples=40, deadline=None)
@given(rules=rules_of_a_desk, day=st.integers(FIRST_DAY, FIRST_DAY + 5), seed=st.integers(0, 10_000))
def test_every_proposal_keeps_every_rule(rules: Rules, day: int, seed: int) -> None:
    learned, books, stock, start = evening()
    roll = np.random.default_rng(seed)
    now, cost = today(books)
    # A shop in which a lot has gone wrong: costs far away from the prices, empty stores, other shops anywhere.
    cost = np.maximum(np.rint(cost * np.exp(roll.normal(0, 0.12, J))), 20).astype(np.int64)
    now = nearest(now * np.exp(roll.normal(0, 0.05, (J, K))))
    since = day - roll.integers(1, 60, (J, K))
    rivals = np.rint(books.rival_fils[:, :, books.days - 1] * np.exp(roll.normal(0, 0.1, (3, J))))
    books = other_books(now, cost, since, rivals.astype(np.int64))
    stock = np.rint(stock * roll.choice([0, 0.2, 1, 2], (J, 1))).astype(np.int64)
    with mock.patch.object(prices, "DRAWS", 20):  # as good for this question, and quicker
        found = propose(learned, books, stock, start, rules, day)

    assert len({(GOODS.group_of[one.product], one.cluster) for one in found}) == len(found)
    assert max(Counter(one.cluster for one in found).values(), default=0) <= rules.labels_per_night
    level_is_kept(found, rules, learned, now, cost, start)
    for one in found:
        at = one.product, one.cluster
        assert GOODS.review_weekday[GOODS.category_of[one.product]] == weekday(day)
        assert one.now_fils == now[at] != one.new_fils and one.new_fils in LADDER
        rises = one.new_fils > one.now_fils
        thin = rises and margin(one.now_fils, cost[one.product]) < rules.least_margin_percent
        assert margin(one.new_fils, cost[one.product]) >= rules.least_margin_percent or thin
        assert abs(one.new_fils - one.now_fils) * 100 <= rules.largest_step_percent * one.now_fils + 1e-6
        assert day - since[at] >= rules.rest_days
        assert not (rises and GOODS.permission[one.product]) or rules.allow_rises_with_permission
        seen = rivals[:, one.product][rivals[:, one.product] > 0]
        if GOODS.known_value[one.product] and seen.size and rises:
            assert one.new_fils <= seen.mean() * (1 + rules.known_value_percent / 100) + 1e-6
        if not rises:
            assert one.stock_days >= (1 if GOODS.fresh_row[one.product] >= 0 else 4)
            assert stock[one.product, GOODS.cluster_of == one.cluster].sum() > 0
        assert (one.sure_percent >= rules.sure_percent and one.gain_fils.value > 0) or thin
        assert all(check.kept for check in one.rules)
        the_numbers_agree(one)


def margin(price_fils: int, cost_fils: int) -> float:
    return 100 * (1 - cost_fils * 1.05 / price_fils)


def level_is_kept(
    found: tuple[PriceProposal, ...], rules: Rules, learned: Learned, now: Ints, cost: Ints, start: Start
) -> None:
    """The basket of the products that everybody compares, of each category in each cluster: not dearer than its costs
    by more than the rule allows, and if it was too dear before, not dearer than before."""
    known, before, after = GOODS.known_value, np.log(now / start.price_fils), np.log(now / start.price_fils)
    costs = np.log(cost / start.cost_fils)[:, None]
    for one in found:
        after[one.product, one.cluster] = np.log(one.new_fils / start.price_fils[one.product, one.cluster])
    for category in {int(GOODS.category_of[one.product]) for one in found}:
        mine = known & (GOODS.category_of == category)
        was, will_be = ((prices_ - costs)[mine].mean(axis=0) for prices_ in (before, after))
        assert (will_be <= np.maximum(was, rules.price_level_percent / 100) + 1e-6).all()


def the_numbers_agree(one: PriceProposal) -> None:
    ladder = [option.price_fils for option in one.options]
    assert ladder == sorted(set(ladder)) and {one.now_fils, one.new_fils} <= set(ladder)
    stays, chosen = (
        next(option for option in one.options if option.price_fils == price)
        for price in (one.now_fils, one.new_fils)
    )
    assert (chosen.gain_fils, chosen.sure_percent) == (one.gain_fils, one.sure_percent)
    assert (chosen.if_wrong_fils, chosen.neighbours) == (one.if_wrong_fils, one.neighbours)
    assert chosen.stopped_by is None and stays.stopped_by is None
    assert (stays.gain_fils.value, stays.gain_fils.low, stays.gain_fils.high, stays.room_fils) == (0, 0, 0, 0)
    for option in one.options:
        by_itself = option.profit_fils.value - stays.profit_fils.value
        assert option.gain_fils.value == by_itself + option.room_fils + option.visits_fils
        assert option.visits_fils == 0 or GOODS.known_value[one.product]
        assert option.if_wrong_fils.value == option.gain_fils.value
        for guess in (option.units, option.profit_fils, option.gain_fils):
            assert guess.low <= guess.value <= guess.high
        others = [product for product, _, _ in option.neighbours]
        assert sorted([*others, one.product]) == GOODS.members[GOODS.group_of[one.product]].tolist()
    assert one.drivers and one.reaction.low <= one.reaction.value <= one.reaction.high


# ---------------------------------------------------------------- one thing is changed, and the proposals answer

RICE = 4  # reviewed on Wednesdays
WEDNESDAY = FIRST_DAY + 2


def of_place(found: tuple[PriceProposal, ...], product: int, cluster: int) -> PriceProposal | None:
    return next((one for one in found if (one.product, one.cluster) == (product, cluster)), None)


def quiet(learned: Learned) -> Learned:
    """A belief in which nobody buys more because of a feast, and all products of a category are alike."""
    pull = np.stack([learned.pull[GOODS.category_of == number].mean() for number in GOODS.category_of])
    return replace(learned, pull=np.repeat(pull[:, None], K, axis=1), event=np.zeros_like(learned.event))


def proposals(
    books: Books | None = None,
    learned: Learned | None = None,
    rules: Rules | None = None,
    day: int = WEDNESDAY,
) -> tuple[PriceProposal, ...]:
    belief, usual, stock, start = evening()
    return propose(learned or belief, books or usual, stock, start, rules or Rules(), day)


def test_nothing_is_reviewed_on_a_sunday() -> None:
    assert proposals(day=FIRST_DAY + 6) == ()


def test_only_the_prices_without_the_reasons_are_the_same_prices() -> None:
    learned, books, stock, start = evening()
    asked = new_prices(learned, books, stock, start, Rules(), WEDNESDAY)
    assert asked == [(one.product, one.cluster, one.new_fils) for one in proposals()] != []


def test_a_price_that_has_to_stay_stays_and_the_others_of_its_group_may_move() -> None:
    learned, books, stock, start = evening()
    first = proposals()[0]
    again = propose(
        learned, books, stock, start, Rules(), WEDNESDAY, leave_out={(first.product, first.cluster)}
    )
    assert again and of_place(again, first.product, first.cluster) is None


def plain_product(category: int) -> int:
    """One that no rule and no other shop has anything to say about."""
    here = (GOODS.category_of == category) & ~GOODS.permission & ~GOODS.known_value
    return int(np.flatnonzero(here)[0])


def alone(product: int, books: Books, learned: Learned, rules: Rules) -> dict[int, PriceProposal]:
    """The proposals for one product, by cluster, if all other prices have to stay and there is room for a rise."""
    _, _, stock, start = evening()
    others = [(other, cluster) for other in range(J) for cluster in range(K) if other != product]
    room = replace(rules, price_level_percent=10.0)
    return {one.cluster: one for one in propose(learned, books, stock, start, room, WEDNESDAY, others)}


LONG_AGO = np.full((J, K), FIRST_DAY - 50)


def test_a_margin_that_is_too_thin_does_not_wait_until_the_shop_is_sure() -> None:
    learned, (now, cost), product = quiet(evening()[0]), today(evening()[1]), plain_product(RICE)
    now[product] = 1000
    cost[product] = round(1000 / 1.05 * 0.76)  # 24 percent are left
    books = other_books(now, cost, LONG_AGO)
    hardly_known = replace(learned, pull_sd=np.full((J, K), 1.5))
    assert not alone(product, books, hardly_known, Rules(sure_percent=99.0, least_margin_percent=20.0))
    found = alone(product, books, hardly_known, Rules(sure_percent=99.0, least_margin_percent=30.0))
    assert found
    for one in found.values():
        assert one.new_fils > 1000
        assert one.sure_percent < 99
        assert one.drivers[0].code == "margin_thin"
        assert one.drivers[0].value == pytest.approx(24, abs=0.1)


def test_what_became_dearer_for_the_shop_is_the_reason_for_a_dearer_price() -> None:
    learned, (now, cost), product = quiet(evening()[0]), today(evening()[1]), plain_product(RICE)
    for _ in range(6):  # until its price is right everywhere
        better = alone(product, other_books(now, cost, LONG_AGO), learned, Rules(largest_step_percent=30.0))
        for cluster, one in better.items():
            now[product, cluster] = one.new_fils
    assert not better
    cost[product] = round(cost[product] * 1.12)
    books = other_books(now, cost, LONG_AGO)
    then = int(books.cost_fils[product, books.columns(FIRST_DAY - 50, FIRST_DAY - 50)][0])
    found = alone(product, books, learned, Rules())
    assert found
    for one in found.values():
        assert one.new_fils > one.now_fils
        assert [driver.code for driver in one.drivers] == ["cost_up"]
        assert one.drivers[0].value == pytest.approx(100 * (cost[product] / then - 1))


def test_loyal_buyers_pay_more_and_careful_ones_less() -> None:
    learned, (now, cost), product = quiet(evening()[0]), today(evening()[1]), plain_product(RICE)
    books = other_books(now, cost, LONG_AGO)
    for factor, code in ((0.6, "loyal_buyers"), (2.0, "careful_buyers")):
        pull = learned.pull.copy()
        pull[product] *= factor
        found = alone(product, books, replace(learned, pull=pull), Rules())
        assert found
        for one in found.values():
            assert (one.new_fils > one.now_fils) == (factor < 1)
            assert one.drivers[0].code == code


def test_a_reason_counts_the_days_until_ramadan_like_the_calendar_on_the_wall() -> None:
    until = {
        (day, driver.value)
        for day in (FIRST_DAY, FIRST_DAY + 5)
        for one in proposals(day=day)
        for driver in one.drivers
        if driver.event is not None and driver.event.startswith("ramadan")
    }
    # Made on the evening before: on 17 and on 22 January, for a Ramadan that begins on 8 February.
    assert until == {(FIRST_DAY, 22.0), (FIRST_DAY + 5, 17.0)}


def compared_product(category: int) -> int:
    here = (GOODS.category_of == category) & ~GOODS.permission & GOODS.known_value
    return int(np.flatnonzero(here)[0])


def test_a_product_that_everybody_compares_follows_the_other_shops() -> None:
    learned, (now, cost), product = quiet(evening()[0]), today(evening()[1]), compared_product(RICE)
    learned = replace(learned, visits_pull=0.0, visits_pull_sd=0.0)
    pull = learned.pull.copy()
    pull[product] *= 0.6  # alone, it would go up as far as it may
    now[product] = 1000
    rivals = evening()[1].rival_fils[:, :, evening()[1].days - 1].astype(np.int64)
    found = {}
    for mean in (900, 1000, 1250):
        rivals[:, product] = [mean - 100, mean, mean + 100]
        books = other_books(now, cost, LONG_AGO, rivals)
        found[mean] = alone(product, books, replace(learned, pull=pull), Rules())
    assert not found[900]
    for one in found[1000].values():
        assert 1000 < one.new_fils <= 1050
        assert [check.code for check in one.rules if check.decided] == ["known_value"]
    for one in found[1250].values():
        assert 1050 < one.new_fils <= 1100
        assert ("rivals_higher", 25.0) in [(driver.code, driver.value) for driver in one.drivers]
        assert [check.code for check in one.rules if check.decided] == ["largest_step"]


def test_a_lower_price_needs_packs_that_can_be_sold() -> None:
    learned, books, stock, start = evening()
    cut = next(one for one in proposals() if one.new_fils < one.now_fils)
    few = stock.copy()
    few[cut.product, GOODS.cluster_of == cut.cluster] = 0
    again = of_place(propose(learned, books, few, start, Rules(), WEDNESDAY), cut.product, cut.cluster)
    assert again is None or again.new_fils > again.now_fils


def test_a_store_with_an_experiment_does_not_change_the_price_of_its_cluster() -> None:
    books = evening()[1]
    pages = books.price_fils.copy()
    product, stores = plain_product(RICE), np.flatnonzero(GOODS.cluster_of == 1)
    pages[product, stores[:2], books.days - 1] = nearest(pages[product, stores[0], books.days - 1] * 1.1)
    now, _ = cluster_prices(replace(books, price_fils=pages))
    assert (now == cluster_prices(books)[0]).all()


def test_a_whole_review_is_quick() -> None:
    proposals()
    took = []
    for day in range(FIRST_DAY, FIRST_DAY + 3):
        began = time.perf_counter()
        proposals(day=day)
        took.append(time.perf_counter() - began)
    assert min(took) < 1.5


def test_without_a_belief_about_the_buyers_there_are_no_prices() -> None:
    live = Live.open()
    live.learned = None
    with pytest.raises(ValueError, match="learned"):
        live.propose_prices(Rules(), 1)


def test_the_market_proposes_for_the_next_day_with_that_number() -> None:
    live = Live.open()
    live.learned = evening()[0]
    assert live.propose_prices(Rules(), 3) == proposals()
    assert live.propose_prices(Rules(), 1) == proposals(day=FIRST_DAY)
    twin = live.copy()
    twin.run(replace(twin.usual_day(), price_fils=nearest(twin.usual_day().price_fils * 1.05)))
    assert twin.start is live.start and twin.copy().start is live.start


def test_a_price_that_everybody_compares_is_worth_the_customers_it_brings() -> None:
    learned, (now, cost), product = quiet(evening()[0]), today(evening()[1]), compared_product(RICE)
    books = other_books(now, cost, LONG_AGO)
    beyond = replace(learned, visits_seen=np.full(K, -0.5))
    found = alone(product, books, beyond, Rules())
    assert len(found) == K
    for one in found.values():
        assert one.new_fils < one.now_fils
        assert one.drivers[0].code == "brings_customers"
        assert one.drivers[0].value == learned.visits_pull
        cheaper = [option.visits_fils for option in one.options]
        assert cheaper == sorted(cheaper, reverse=True)
        chosen = next(option for option in one.options if option.price_fils == one.new_fils)
        assert chosen.visits_fils > 0
    without = alone(product, books, replace(beyond, visits_pull=0.0, visits_pull_sd=0.0), Rules())
    assert all(one.new_fils > one.now_fils for one in without.values())


def test_far_beyond_what_the_shop_has_seen_nothing_counts() -> None:
    """If the known basket has always been dearer than on the first evening, nobody knows whether more people come when
    it is cheaper."""
    learned, start = quiet(evening()[0]), evening()[3]
    never = replace(learned, visits_seen=start.known_gap() + prices.BEYOND)
    seen = replace(learned, visits_seen=start.known_gap() - 0.02)
    for belief, more in ((never, False), (seen, True)):
        found = proposals(learned=belief)
        known = [one for one in found if GOODS.known_value[one.product] and one.new_fils < one.now_fils]
        brought = [
            option.visits_fils for one in known for option in one.options if option.price_fils == one.new_fils
        ]
        assert (sum(brought) > 0) == more


def test_the_others_go_down_with_us_a_little_and_that_counts() -> None:
    """How far ahead of them the shop is counts, not how far it went. Dearer costs are no lead of theirs."""
    start = evening()[3]
    assert start.others_since(start.cost_fils, start.rival_fils) == 0
    assert start.others_since(start.cost_fils, start.rival_fils * 2) == pytest.approx(np.log(2))
    assert start.others_since(start.cost_fils * 2, start.rival_fils) == pytest.approx(-np.log(2))
    assert start.others_since(start.cost_fils * 2, start.rival_fils * 2) == pytest.approx(0)
