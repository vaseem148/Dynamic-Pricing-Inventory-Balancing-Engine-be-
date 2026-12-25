"""One market with one shop in it, day after day. The service talks to the science only through this module.

A desk is not stored as a pile of numbers. Every shopper's dice are fixed by the market and the day, so the first
evening plus the decisions of each day give the same sales again, to the last loaf: `Live.replay` brings a desk back
after a restart, and the same shoppers can be sent through the shop twice, once with other prices.
"""

from collections.abc import Collection, Iterable, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from typing import Self

import numpy as np

from science.decide import balance, experiments, markdowns
from science.decide.outlook import outlook
from science.decide.prices import propose
from science.decide.review import Start
from science.decide.since import gains_since
from science.learn.kept import load_learned
from science.learn.night import after_night
from science.market import supply
from science.market.day import Shop
from science.market.manager import OldManager
from science.market.years import load_evening, load_history, write_day
from science.past import past_prices
from science.types import (
    AGES,
    BalancePlan,
    Books,
    ExperimentReading,
    ExperimentSetup,
    Floats,
    History,
    Ints,
    J,
    Learned,
    MarkdownPlan,
    PriceProposal,
    Range,
    Rules,
    S,
    SalesDay,
    ShopDay,
)


@lru_cache(maxsize=2)
def history(market: int = 1) -> History:
    """The two years before the first day, as the shop has them in its books. Only those of the first market are in the
    repository; others are made when somebody asks for them, in less than a minute, and stay in science/data/local."""
    return load_history(market)


class Live:
    """The market, its state tonight, the books of the shop, and what it has learned."""

    def __init__(
        self, shop: Shop, books: Books, old_manager: OldManager, learned: Learned | None = None
    ) -> None:
        self._shop = shop
        self.books = books  # the last weeks, day by day
        self.old_manager = old_manager  # goes on where the two years ended, for whoever wants to compare
        self.learned = learned
        self.start = Start.of(books)  # the price level is measured from the first evening
        self.sales: SalesDay | None = None  # of the last day that was run
        self._stickers: Ints = np.zeros(
            (self._fresh, S, AGES), dtype=np.int64
        )  # on the packs of the next morning

    @property
    def day(self) -> int:
        """The next day to run."""
        return self._shop.state.day

    @property
    def market(self) -> int:
        return self._shop.market.number

    @classmethod
    def open(cls, market: int = 1) -> Self:
        """The evening before the first day. Quick: it reads the prepared files in science/data."""
        evening = load_evening(market)
        return cls(evening.shop, evening.books, evening.manager, load_learned(market))

    @classmethod
    def replay(cls, days: Iterable[ShopDay], market: int = 1) -> Self:
        live = cls.open(market)
        for shop in days:
            live.run(shop)
        return live

    def copy(self) -> Self:
        """The same evening once more: what happens to one of the two does not touch the other. A tenth of the time
        that a single day takes, so nobody who begins where others begin has to go through their days again."""
        shop = Shop(self._shop.market, self._shop.state.copy(), self._shop.plan)
        twin = type(self)(shop, deepcopy(self.books), self.old_manager.copy(), deepcopy(self.learned))
        twin.sales, twin.start, twin._stickers = self.sales, self.start, self._stickers.copy()
        return twin

    def usual_day(self) -> ShopDay:
        """Tomorrow if nobody decides anything: today's prices, no markdowns, no moves."""
        prices = self.books.price_fils[:, :, self.books.days - 1].astype(np.int64)
        return ShopDay(price_fils=prices, markdown_percent=np.zeros((self._fresh, S, AGES), dtype=np.int64))

    def run(self, shop: ShopDay) -> SalesDay:
        """Lets the shoppers in, counts, throws away what is over, orders for the next days, and learns from it."""
        sales = self._shop.day(shop)
        write_day(self.books, shop, sales)
        self.sales = sales
        self._stickers = np.zeros_like(shop.markdown_percent)
        self._stickers[:, :, :-1] = shop.markdown_percent[:, :, 1:]
        # Where nobody asks what the shop believes, `learned` may be set to None: a day is then shorter.
        if self.learned is not None:
            self.learned = after_night(self.learned, self.books, sales)
        return sales

    @property
    def _fresh(self) -> int:
        return len(self._shop.market.shelf.fresh)

    def stock(self) -> tuple[np.ndarray, np.ndarray]:
        """What lies there in the morning of `day`: J x S, and the fresh packs of it by age, F x S x A."""
        return self._shop.state.stock.copy(), self._shop.state.ages.copy()

    def propose_prices(
        self, rules: Rules, weekday: int, leave_out: Collection[tuple[int, int]] = ()
    ) -> tuple[PriceProposal, ...]:
        """New prices for the categories that are reviewed on the next day with that number (Monday is 1), the most
        valuable first. `leave_out` are places (product, cluster) whose price has to stay as it is: an experiment is
        running there, or another price is on its way."""
        first_day = self.day + (weekday - 1 - self.day) % 7
        stock = self._shop.state.stock
        return propose(self._beliefs(), self.books, stock, self.start, rules, first_day, leave_out)

    def past_prices(self, product: int, cluster: int) -> list[tuple[int, int, float]]:
        """The last prices of a product in a cluster, oldest first: first day on the shelf, price, packs per week."""
        return past_prices(history(self.market), self.books, product, cluster)

    def gains_since(self, first_day: int, old_prices: Sequence[tuple[int, int, int]]) -> list[Range]:
        """For price changes (product, cluster, old price) that all came to the shelf on one day: the profit since then
        against what the old price would have earned, the whole group."""
        if self.learned is None:
            raise ValueError(
                "without a belief about the buyers nobody knows what the old price would have earned"
            )
        return gains_since(self.learned, self.books, first_day, old_prices)

    def plan_markdowns(
        self,
        rules: Rules,
        floor: Ints | None = None,
        ceiling: Ints | None = None,
        price_fils: Ints | None = None,
    ) -> tuple[MarkdownPlan, ...]:
        """For every batch that would not be sold in time: what to take off on which day, from the morning of `day` on.
        `floor` and `ceiling` (F x S x A, percent) are what is on the stickers already and the most that a person has
        approved for these packs; `price_fils` (J x S) are the prices of that morning. Left out, they are the stickers
        of the last day, what the rules allow, and the last prices."""
        fresh, demand = self._fresh_shelf(rules, floor, ceiling, price_fils)
        return markdowns.propose(fresh, demand, self.day, rules.largest_markdown_percent)

    def todays_markdowns(self, rules: Rules, price_fils: Ints | None = None) -> Ints:
        """F x S x A: the percentages of the coming day if all these plans are followed."""
        return markdowns.of_the_first_day(
            *self._fresh_shelf(rules, None, None, price_fils), rules.largest_markdown_percent
        )

    def _fresh_shelf(
        self, rules: Rules, floor: Ints | None, ceiling: Ints | None, price_fils: Ints | None
    ) -> tuple[markdowns.FreshShelf, markdowns.Demand]:
        goods = self._shop.market.shelf
        prices, costs = self._prices(price_fils), self._costs()
        largest = np.full((self._fresh, S, AGES), rules.largest_markdown_percent)
        fresh = markdowns.FreshShelf(
            life=goods.life,
            ages=self._shop.state.ages,
            floor=self._stickers if floor is None else floor,
            ceiling=largest if ceiling is None else np.minimum(ceiling, largest),
            morning=self._usual_mornings(markdowns.LOOK_AHEAD),
            price_fils=prices[goods.fresh],
            cost_fils=costs[goods.fresh].astype(np.float64),
        )
        return fresh, markdowns.what_is_expected(self._beliefs(), self.books, prices, costs)

    def _prices(self, price_fils: Ints | None) -> Ints:
        return self.usual_day().price_fils if price_fils is None else price_fils

    def _costs(self) -> Ints:
        return self.books.cost_fils[:, self.books.days - 1].astype(np.int64)

    def _beliefs(self) -> Learned:
        if self.learned is None:
            raise ValueError("nothing was learned yet, so nobody knows what will be sold")
        return self.learned

    def _usual_mornings(self, days: int) -> Floats:
        """F x S x days: the fresh packs that the chain's order rule wants to see in the mornings from `day` on. Whole
        boxes come, so there is half a box more on average."""
        goods, speed = self._shop.market.shelf, self._shop.state.speed
        half_a_box = (np.maximum(goods.per_crate // supply.FRESH_BOXES, 1) - 1)[goods.fresh, None] / 2
        wanted = [supply.wanted_stock(goods, speed, self.day + ahead)[goods.fresh] for ahead in range(days)]
        return np.stack([one + half_a_box for one in wanted], axis=2)

    def plan_lorries(self, rules: Rules, price_fils: Ints | None = None) -> BalancePlan:
        """What should move between the stores tonight, and for every surplus: move, mark down or wait. The lorries load
        after closing time, so today's shoppers come first, and what is delivered in the morning finds the packs at
        their new place."""
        goods, stock, learned = self._shop.market.shelf, self._shop.state.stock, self._beliefs()
        tomorrow = self.day + 1
        next_days, is_planned = supply.next_deliveries(goods, tomorrow)
        planned = np.zeros((J, S), dtype=np.int64)
        for ahead in np.unique(next_days[is_planned, 0]):
            planned += supply.season_goods(self._shop.market, self._shop.plan, tomorrow + int(ahead))
        planned[~is_planned] = 0
        horizon = max(balance.ENOUGH_DAYS, int(next_days.max())) + 1
        ahead_of_us = outlook(learned, self.books, self._prices(price_fils), self._costs(), horizon)
        today, later = ahead_of_us.per_day[:, :, 0], ahead_of_us.per_day[:, :, 1:]
        lately = self.books.open_permille[:, :, max(self.books.days - 28, 0) : self.books.days]
        shelves = balance.Shelves(
            stock=np.maximum(stock - today, 0),
            next_days=next_days,
            planned=planned,
            is_planned=is_planned,
            empty_share=1 - lately.mean(axis=2) / 1000,
            cost_fils=self._costs(),
            per_crate=goods.per_crate,
            fresh=goods.fresh,
            category_pull=learned.markdown_pull[goods.category_of],
            kilometres=goods.kilometres,
        )
        ways = markdowns.settle(*self._fresh_shelf(rules, None, None, price_fils))
        need = balance.Need.of(replace(ahead_of_us, per_day=later), shelves)
        return balance.propose(need, ways, self._shop.state.ages, learned.front)

    def set_up_experiment(self, product: int, b_fils: int, first_day: int, days: int) -> ExperimentSetup:
        """Pairs of stores that sold alike, one with today's price and one with the other. Raises `NoExperiment` when
        the two prices cannot be compared."""
        return experiments.set_up(self.books, self.learned, product, b_fils, first_day, days)

    def read_experiment(self, setup: ExperimentSetup) -> ExperimentReading:
        """Day by day: the effect so far with a range that stays right however often somebody looks."""
        return experiments.read(self.books, setup)
