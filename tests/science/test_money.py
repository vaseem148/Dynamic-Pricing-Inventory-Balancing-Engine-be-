from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from science.money import net_of_vat


def test_a_shelf_price_without_its_vat() -> None:
    assert net_of_vat(1050) == 1000
    assert net_of_vat(1295) == 1233  # 1233.33
    assert net_of_vat(0) == 0


@given(st.integers(0, 10_000_000))
def test_never_off_by_more_than_half_a_fils(gross: int) -> None:
    assert abs(net_of_vat(gross) - Fraction(gross * 100, 105)) <= Fraction(1, 2)


def test_a_negative_price_is_refused() -> None:
    with pytest.raises(ValueError, match="not negative"):
        net_of_vat(-1)
