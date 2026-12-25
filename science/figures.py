"""The figures of a day by store. A desk, the old rule and the laboratory are counted with the same sums, or their
difference would mean nothing."""

from dataclasses import dataclass

import numpy as np

from science.money import VAT_BP
from science.types import Floats, Ints, SalesDay


@dataclass(frozen=True, slots=True)
class StoreFigures:
    """Each an array over the stores."""

    sales_fils: Ints  # what customers paid, VAT included
    profit_fils: Ints  # sales without VAT, minus the cost of what was sold and thrown away
    units: Ints
    visits: Ints
    wasted_fils: Ints  # cost of what was thrown away
    empty_percent: Floats  # share of the opening time in which a product was sold out, mean over the products


def store_figures(sales: SalesDay) -> StoreFigures:
    cost = sales.cost_fils[:, None]
    taken = sales.taken_fils.sum(axis=0)
    wasted = (sales.wasted * cost).sum(axis=0)
    net = (2 * taken * 10_000 + 10_000 + VAT_BP) // (2 * (10_000 + VAT_BP))  # half up, in whole numbers
    return StoreFigures(
        sales_fils=taken,
        profit_fils=net - (sales.units * cost).sum(axis=0) - wasted,
        units=sales.units.sum(axis=0),
        visits=sales.visits,
        wasted_fils=wasted,
        empty_percent=np.rint((1 - sales.open_share.mean(axis=0)) * 10_000) / 100,
    )
