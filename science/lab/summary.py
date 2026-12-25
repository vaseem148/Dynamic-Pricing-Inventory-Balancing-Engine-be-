"""From the totals of single runs to what the page shows: every rule against cost plus in the same market.

Markets differ far more from each other than rules do. Because all rules meet the same shoppers in a market, only the
difference inside of each market counts, and how much that differs from market to market says how sure it is."""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from science.calendar import date_of
from science.lab.strategies import STRATEGIES
from science.types import FIRST_DAY, LabTotals, StrategyCode

MEASURE: StrategyCode = "cost_plus"
# Student's t: how many standard errors hold the true mean nine times out of ten, by the number of markets less one.
NINE_IN_TEN = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833)


def summary(totals: Sequence[LabTotals]) -> dict[str, Any]:
    """In the shape of LabResult. Each rule has to have run in the same markets as cost plus, for as many weeks."""
    found = {(one.strategy, one.market): one for one in totals}
    markets = sorted({one.market for one in totals})
    weeks = len(totals[0].profit_fils)
    measure = [found[MEASURE, market] for market in markets]

    def against(name: str, runs: list[LabTotals]) -> list[float]:
        return [
            100 * (getattr(run, name).sum() / getattr(base, name).sum() - 1)
            for run, base in zip(runs, measure, strict=True)
        ]

    strategies = []
    for code in STRATEGIES:
        if (code, markets[0]) not in found:
            continue
        runs = [found[code, market] for market in markets]
        in_each = [
            100 * (run.profit_fils / base.profit_fils - 1) for run, base in zip(runs, measure, strict=True)
        ]
        by_week = np.mean(in_each, axis=0)
        strategies.append(
            {
                "code": code,
                "profit_percent": over_markets(against("profit_fils", runs)),
                "sales_percent": over_markets(against("sales_fils", runs)),
                "visits_percent": over_markets(against("visits", runs)),
                "wasted_percent": over_markets(
                    [100 * run.wasted_fils.sum() / run.sales_fils.sum() for run in runs]
                ),
                "empty_shelf_percent": over_markets([100 * run.empty_share.mean() for run in runs]),
                "price_level_percent": over_markets([100 * run.price_level.mean() for run in runs]),
                "weeks": [
                    {
                        "starts": date_of(FIRST_DAY + 7 * week).isoformat(),
                        "profit_percent": two_places(by_week[week]),
                    }
                    for week in range(weeks)
                ],
            }
        )
    return {"weeks": weeks, "markets": len(markets), "strategies": strategies}


def over_markets(values: Sequence[float]) -> dict[str, float]:
    """The mean and its range. One market says nothing about the next one: then there is no range."""
    mean, half = float(np.mean(values)), 0.0
    if len(values) > 1:
        half = NINE_IN_TEN[len(values) - 2] * float(np.std(values, ddof=1)) / math.sqrt(len(values))
    return {"value": two_places(mean), "low": two_places(mean - half), "high": two_places(mean + half)}


def two_places(value: float) -> float:
    return round(float(value), 2) + 0.0
