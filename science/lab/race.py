"""One rule in one market for some weeks."""

from collections.abc import Callable

import numpy as np

from science.catalogue.arrays import shelf
from science.figures import store_figures
from science.lab.strategies import STRATEGIES
from science.live import Live
from science.types import LabTotals, Rules, ShopDay, StrategyCode


def run(
    strategy: StrategyCode,
    market: int,
    weeks: int,
    rules: Rules,
    after_week: Callable[[], None] = lambda: None,
) -> LabTotals:
    """From the first evening of the market on. `after_week` is called after each week, for whoever shows how far it
    is; an exception in it ends the run."""
    live, rule = Live.open(market), STRATEGIES[strategy](rules)
    if not rule.learns:
        live.learned = None
    days = []
    for _ in range(weeks):
        for _ in range(7):
            shop = rule.tomorrow(live)
            figures = store_figures(live.run(shop))
            days.append(
                (
                    figures.profit_fils.sum(),
                    figures.sales_fils.sum(),
                    figures.visits.sum(),
                    figures.wasted_fils.sum(),
                    figures.empty_percent.mean() / 100,
                    known_basket(live, shop),
                )
            )
        after_week()
    by_week = np.array(days).reshape(weeks, 7, -1)
    profit, sales, visits, wasted = np.moveaxis(by_week.sum(axis=1), 1, 0)[:4].astype(np.int64)
    empty, level = np.moveaxis(by_week.mean(axis=1), 1, 0)[4:]
    return LabTotals(strategy, market, profit, sales, visits, wasted, empty, level)


def known_basket(live: Live, shop: ShopDay) -> float:
    """How much dearer the products that everybody compares are than on the first evening, all counted alike."""
    known, goods = shelf().known_value, shelf()
    first = live.start.price_fils[known][:, goods.cluster_of]
    return float(np.exp(np.log(shop.price_fils[known] / first).mean()) - 1)
