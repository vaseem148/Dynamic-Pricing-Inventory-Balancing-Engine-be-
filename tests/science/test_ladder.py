"""Only prices that may stand on a label, and never too many to choose from."""

from itertools import pairwise

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from science.ladder import LADDER, LEAST_STEP, around, nearest

prices = st.integers(50, 19_900)


def test_the_ladder_climbs_and_ends_as_labels_end() -> None:
    assert (np.diff(LADDER) > 0).all()
    assert set((LADDER[LADDER < 300] % 5).tolist()) == {0}
    assert set((LADDER[(LADDER >= 300) & (LADDER < 1000)] % 100).tolist()) == {0, 25, 50, 75, 95, 99}
    assert set((LADDER[LADDER >= 1000] % 100).tolist()) == {0, 50, 75, 95, 99}


@given(prices)
def test_the_nearest_price_is_on_the_ladder_and_nothing_is_nearer(price: int) -> None:
    found = int(nearest(price))
    assert found in LADDER
    assert abs(found - price) == np.abs(LADDER - price).min()
    assert int(nearest(found)) == found


@given(prices, st.floats(1, 45))
def test_the_prices_around_one(price: int, percent: float) -> None:
    found = around(price, percent)
    assert price in found
    assert list(found) == sorted(set(found))
    assert len(found) <= 19
    others = [other for other in found if other != price]
    assert all(other in LADDER for other in others)
    assert all(abs(other / price - 1) * 100 <= percent + 1e-9 for other in others)
    assert all(high / low - 1 >= LEAST_STEP / 100 - 1e-9 for low, high in pairwise(found))


def test_a_cheap_product_has_few_prices_and_a_dear_one_enough() -> None:
    assert around(135, 10) == (125, 130, 135, 140, 145)
    assert around(1295, 10)[-1] == 1395
    assert 14 <= len(around(9900, 10)) <= 19
