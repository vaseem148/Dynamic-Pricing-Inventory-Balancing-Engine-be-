"""What a new price has earned, held against the truth: the same shoppers in the same shop at the old price. And the last
prices of a product, as the page that proposes another one tells them."""

from itertools import pairwise

import numpy as np
import pytest

from science.catalogue.arrays import shelf
from science.live import Live
from science.types import FIRST_DAY, SalesDay

GOODS = shelf()
WEEKS = 2


def profit_of_group(days: list[SalesDay], product: int, cluster: int) -> float:
    """What the group brought in the stores of the cluster, without VAT and after the cost of what was sold."""
    here = np.ix_(GOODS.group_of == GOODS.group_of[product], GOODS.cluster_of == cluster)
    return sum(
        float((day.taken_fils / 1.05 - day.units * day.cost_fils[:, None].astype(np.float64))[here].sum())
        for day in days
    )


@pytest.fixture(scope="module")
def evening() -> Live:
    return Live.open()


def places(evening: Live) -> list[tuple[int, int]]:
    """The eight products that sell most, each of another group, in the clusters by turns."""
    sold = evening.books.units.sum(axis=(1, 2))
    found: list[int] = []
    for product in np.argsort(-sold).tolist():
        fresh = product in set(GOODS.fresh.tolist())
        if not fresh and GOODS.group_of[product] not in {GOODS.group_of[other] for other in found}:
            found.append(product)
    return [(product, at % 4) for at, product in enumerate(found[:8])]


def test_the_gain_is_what_two_shops_with_the_same_shoppers_differ_by(evening: Live) -> None:
    changed, usual = evening.copy(), evening.copy()
    prices = evening.usual_day().price_fils
    old = {place: int(prices[place[0], place[1] * 5]) for place in places(evening)}
    new_day = evening.usual_day()
    for (product, cluster), price in old.items():
        new_day.price_fils[product, GOODS.cluster_of == cluster] = round(price * 1.08)
    with_it = [changed.run(new_day) for _ in range(7 * WEEKS)]
    without = [usual.run(evening.usual_day()) for _ in range(7 * WEEKS)]

    asked = [(product, cluster, price) for (product, cluster), price in old.items()]
    told = changed.gains_since(FIRST_DAY, asked)
    truth = [profit_of_group(with_it, *place) - profit_of_group(without, *place) for place in old]
    inside = sum(one.low <= true <= one.high for one, true in zip(told, truth, strict=True))
    assert all(one.low < one.value < one.high for one in told)
    assert inside >= 5  # nine of ten, if the shop knew the spread of its shoppers too
    size = sum(abs(true) for true in truth)
    assert abs(sum(one.value for one in told) - sum(truth)) < 0.5 * size


def test_the_same_price_has_earned_nothing_and_the_order_is_kept(evening: Live) -> None:
    live = evening.copy()
    prices = live.usual_day().price_fils
    for _ in range(3):
        live.run(live.usual_day())
    one, other = np.flatnonzero(GOODS.group_of == 0)[:2].tolist()  # neighbours: each is compared on its own
    asked = [
        (one, 0, int(prices[one, 0])),
        (other, 0, int(prices[other, 0]) - 25),
        (one, 0, int(prices[one, 0]) + 25),
        (one, 1, int(prices[one, 5])),
    ]
    told = live.gains_since(FIRST_DAY, asked)
    for same in (told[0], told[3]):
        assert [same.low, same.value, same.high] == pytest.approx([0, 0, 0], abs=1e-6)
    assert told[1].value != 0 != told[2].value
    assert told[1] == live.gains_since(FIRST_DAY, asked[1:2])[0]


def test_before_the_first_day_with_a_price_nothing_can_be_said(evening: Live) -> None:
    with pytest.raises(ValueError, match="at least one with it"):
        evening.gains_since(evening.day, [(0, 0, 500)])


def test_the_last_prices_end_with_that_of_today(evening: Live) -> None:
    today = evening.usual_day().price_fils
    for product in range(0, len(GOODS.group_of), 7):
        for cluster in range(4):
            runs = evening.past_prices(product, cluster)
            days, prices, packs = zip(*runs, strict=True)
            assert 1 <= len(runs) <= 8
            assert list(days) == sorted(set(days)) and days[-1] < FIRST_DAY
            assert all(before != after for before, after in pairwise(prices))
            assert prices[-1] == today[product, cluster * 5]
            assert min(packs) >= 0


def test_a_price_that_changes_tomorrow_begins_a_new_line(evening: Live) -> None:
    live = evening.copy()
    before = live.past_prices(3, 2)
    day = live.usual_day()
    day.price_fils[3, GOODS.cluster_of == 2] += 25
    sold = live.run(day).units[3, GOODS.cluster_of == 2].sum()
    after = live.past_prices(3, 2)
    assert after[-1] == (FIRST_DAY, before[-1][1] + 25, 7.0 * sold)
    assert [line[1] for line in after[:-1]] == [line[1] for line in before][-len(after) + 1 :]
