"""The money of a day, against sums made by hand."""

import numpy as np

from science.figures import store_figures
from science.live import Live
from science.money import net_of_vat
from science.types import J, S, SalesDay


def quiet_day() -> SalesDay:
    none = np.zeros((J, S), dtype=np.int64)
    return SalesDay(
        day=0,
        units=none.copy(),
        reduced=none,
        taken_fils=none.copy(),
        wasted=none.copy(),
        open_share=np.ones((J, S)),
        visits=np.zeros(S, dtype=np.int64),
        cost_fils=np.full(J, 700, dtype=np.int64),
        delivered=none,
        stock=none,
        fresh_stock=np.zeros((106, S, 14), dtype=np.int64),
        next_delivery=none,
        rival_fils=np.zeros((3, J), dtype=np.int64),
    )


def test_two_packs_sold_and_one_thrown_away() -> None:
    day = quiet_day()
    day.units[5, 2], day.taken_fils[5, 2] = 2, 2100  # two packs at 10.50 dirhams with VAT, 20.00 without
    day.wasted[5, 2] = 1
    day.open_share[5, 2] = 0.25
    figures = store_figures(day)
    assert figures.sales_fils[2] == 2100
    assert figures.wasted_fils[2] == 700
    assert figures.profit_fils[2] == 2000 - 2 * 700 - 700
    assert figures.units.sum() == 2
    assert figures.empty_percent[2] == 0.25  # 75 percent of one product of 300
    assert figures.profit_fils[3] == figures.sales_fils[3] == figures.empty_percent[3] == 0


def test_the_part_without_vat_is_that_of_the_money_module() -> None:
    live = Live.open()
    sales = live.run(live.usual_day())
    figures = store_figures(sales)
    cost = ((sales.units + sales.wasted) * sales.cost_fils[:, None]).sum(axis=0)
    by_hand = [net_of_vat(int(taken)) for taken in sales.taken_fils.sum(axis=0)]
    assert (figures.profit_fils + cost).tolist() == by_hand
