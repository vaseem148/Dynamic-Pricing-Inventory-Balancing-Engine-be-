"""Four rules for prices. Each of them says in the evening what the shop does tomorrow, and nothing else is different:
the shoppers, the costs and the other shops are the same for all.

Three of them know nothing about fresh packs; there the usual rule for old packs goes on."""

from collections.abc import Callable
from typing import ClassVar, Protocol

import numpy as np

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.decide.prices import new_prices
from science.ladder import nearest
from science.live import Live
from science.old_rule import usual_markdowns
from science.types import Ints, Rules, S, ShopDay, StrategyCode


class Strategy(Protocol):
    learns: ClassVar[bool]  # whether it asks for what the shop has learned, which takes time every night

    def tomorrow(self, live: Live) -> ShopDay: ...


class CostPlus:
    """The old rule of this shop, exactly as it went on for two years: what a pack costs and the margin of its category
    on top, looked at every fourth week, with an offer here and there. Thaman is measured against it everywhere."""

    learns: ClassVar[bool] = False

    def __init__(self, rules: Rules) -> None:
        pass

    def tomorrow(self, live: Live) -> ShopDay:
        return ShopDay(self.prices(live), usual_markdowns(shelf().life, S))

    def prices(self, live: Live) -> Ints:
        """J x S"""
        return live.old_manager.prices(live.day)


class NeverChange(CostPlus):
    """The prices of the first day stay for good."""

    def prices(self, live: Live) -> Ints:
        return live.usual_day().price_fils


class FollowCheapest(CostPlus):
    """What everybody compares costs what the cheapest other shop asks, looked at once a week. All else is as in the old
    rule, because nobody can see what the others ask for it. What needs a permission does not become dearer."""

    def prices(self, live: Live) -> Ints:
        goods, now, usual = shelf(), live.usual_day().price_fils, super().prices(live)
        seen = live.books.rival_fils[:, goods.known_value, live.books.days - 1]
        cheapest = nearest(seen.min(axis=0))[:, None]
        mine = now[goods.known_value]
        due = goods.review_weekday[goods.category_of[goods.known_value]] == weekday(live.day)
        may = due[:, None] & ~(goods.permission[goods.known_value][:, None] & (cheapest > mine))
        usual[goods.known_value] = np.where(may, cheapest, mine)
        return usual


class Thaman:
    """Every price and every markdown that Thaman proposes is done. Its lorries stay at home: they bring a few tenths of
    a percent more and would double the time of a run."""

    learns: ClassVar[bool] = True

    def __init__(self, rules: Rules) -> None:
        self.rules = rules

    def tomorrow(self, live: Live) -> ShopDay:
        prices = self.prices(live)
        return ShopDay(prices, live.todays_markdowns(self.rules, prices))

    def prices(self, live: Live) -> Ints:
        """J x S"""
        if live.learned is None:
            raise ValueError(f"nothing was learned in market {live.market}")
        prices, stock = live.usual_day().price_fils, live.stock()[0]
        for product, cluster, fils in new_prices(
            live.learned, live.books, stock, live.start, self.rules, live.day
        ):
            prices[product, shelf().cluster_of == cluster] = fils
        return prices


STRATEGIES: dict[StrategyCode, Callable[[Rules], Strategy]] = {
    "never_change": NeverChange,
    "cost_plus": CostPlus,
    "follow_cheapest": FollowCheapest,
    "thaman": Thaman,
}
