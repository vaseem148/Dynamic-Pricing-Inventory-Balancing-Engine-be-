"""Money is a whole number of fils (AED 1 = 100 fils). Shelf prices include VAT, costs and profit do not."""

from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the web process counts money without NumPy
    import numpy as np
    from numpy.typing import NDArray

VAT_BP = 500  # 5 %, in hundredths of a percent


def net_of_vat(gross_fils: int, vat_bp: int = VAT_BP) -> int:
    """The part of a shelf price that the shop keeps, rounded to the nearest fils (half up)."""
    if gross_fils < 0:
        raise ValueError("a price is not negative")
    net = Fraction(gross_fils * 10_000, 10_000 + vat_bp)
    return int(net + Fraction(1, 2))


def reduced_price[Whole: (int, NDArray[np.int64])](price_fils: Whole, percent_off: Whole) -> Whole:
    """The price on the sticker of a reduced pack: down to the next five fils."""
    return price_fils * (100 - percent_off) // 500 * 5
