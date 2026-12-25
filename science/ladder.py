"""The prices that may stand on a label: 3.50, 4.75, 12.95, 19.99, 25.00, and below three dirhams every five fils."""

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike

from science.types import Ints

ENDINGS_SMALL = (0, 25, 50, 75, 95, 99)  # from 3 to 10 dirhams
ENDINGS = (0, 50, 75, 95, 99)
HIGHEST_DIRHAMS = 200
LEAST_STEP = 1.2  # percent: nobody notices less


def _steps() -> Ints:
    small = list(range(50, 300, 5))
    middle = [100 * whole + end for whole in range(3, 10) for end in ENDINGS_SMALL]
    large = [100 * whole + end for whole in range(10, HIGHEST_DIRHAMS) for end in ENDINGS]
    return np.array([*small, *middle, *large], dtype=np.int64)


LADDER: Ints = _steps()


def nearest(price_fils: ArrayLike) -> Ints:
    """The price of the ladder that is nearest; the lower one when two are as near."""
    price = np.asarray(price_fils, dtype=np.float64)
    above = np.clip(np.searchsorted(LADDER, price), 1, LADDER.size - 1)
    low, high = LADDER[above - 1], LADDER[above]
    return np.asarray(np.where(price - low <= high - price, low, high), dtype=np.int64)


@lru_cache(maxsize=4096)
def around(price_fils: int, percent: float) -> tuple[int, ...]:
    """The prices of the ladder up to so many percent below and above a price, with the price itself, cheapest first.
    Where the steps are too small for anybody to notice, some are left out: at most nine remain to each side."""
    step = max(LEAST_STEP, percent / 9) / 100
    dearer, cheaper = [price_fils], [price_fils]
    for price in LADDER[(price_fils < LADDER) & (price_fils * (1 + percent / 100) >= LADDER)].tolist():
        if price >= dearer[-1] * (1 + step):
            dearer.append(price)
    for price in LADDER[(price_fils > LADDER) & (price_fils * (1 - percent / 100) <= LADDER)][::-1].tolist():
        if price <= cheaper[-1] * (1 - step):
            cheaper.append(price)
    return (*cheaper[:0:-1], *dearer)
