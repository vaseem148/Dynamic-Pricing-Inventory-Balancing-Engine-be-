"""A stand-in for `science.live.Live`, for the tests of the service: the same functions, and answers that are small,
plausible and always the same. No market runs and nothing is learned, so a night takes milliseconds.

What it says keeps the promises of the real one, because the service relies on them: what came in is sold, thrown away,
moved or still there; the option of the proposed price has the numbers of the proposal; a dearer price sells less; the
same decisions give the same sales, whether they come one by one or in a replay.
"""

from collections.abc import Collection, Iterable, Sequence
from copy import deepcopy
from functools import lru_cache
from typing import Self

import numpy as np

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.ladder import LADDER, nearest
from science.money import VAT_BP, reduced_price
from science.old_rule import usual_markdowns
from science.types import (
    AGES,
    FIRST_DAY,
    BalancePlan,
    Books,
    Driver,
    ExperimentPoint,
    ExperimentReading,
    ExperimentSetup,
    Floats,
    Ints,
    J,
    K,
    Learned,
    Lorry,
    LorryLine,
    MarkdownPlan,
    MarkdownStep,
    MarkdownWay,
    Move,
    PriceOption,
    PriceProposal,
    R,
    Range,
    RuleCheck,
    Rules,
    S,
    SalesDay,
    ShopDay,
    StockCase,
)

BOOK_BEFORE, BOOK_DAYS = 56, 98
REACTION = 2.5  # everything sells this many percent less when it costs one percent more
WEEKDAYS = np.array([90, 90, 95, 100, 125, 120, 100])  # percent of a usual day, from Monday
PRODUCTS, STORES = np.arange(J)[:, None], np.arange(S)[None, :]


@lru_cache(maxsize=1)
def _usual() -> tuple[Ints, Ints, Ints]:
    """Costs (J), prices (J x K) and packs of a usual day (J x S)."""
    cost = shelf().first_cost_fils
    price = nearest(cost[:, None] * 1.05 * (1.30 + 0.02 * np.arange(K)))
    return cost, price, 1 + (PRODUCTS * 7 + STORES * 3) % 9


def _net(gross_fils: Floats | Ints) -> Floats:
    return np.asarray(gross_fils * 10_000 / (10_000 + VAT_BP), dtype=np.float64)


def _around(value: float, share: float = 0.4) -> Range:
    return Range(value, value - abs(value) * share, value + abs(value) * share)


class FakeManager:
    """The usual rule for old packs, in all stores alike."""

    def markdowns(self, day: int, varied: bool = False) -> Ints:
        return usual_markdowns(shelf().life, S)


class FakeLive:
    def __init__(self, market: int = 1) -> None:
        self.market = market
        self.day = FIRST_DAY
        self.sales: SalesDay | None = None
        self.learned: Learned | None = None
        self.old_manager = FakeManager()
        goods = shelf()
        self._fresh, self._life = goods.fresh, goods.life
        _, price, usual = _usual()
        # Three days of everything lie there; a few shelves are empty, and a few are much too full.
        self._stock: Ints = usual * 3
        self._stock[(PRODUCTS * 5 + STORES * 11) % 97 == 0] = 0
        full = (PRODUCTS * 3 + STORES * 7) % 61 == 0
        self._stock[full] *= 6
        self._ages: Ints = np.zeros((self._fresh.size, S, AGES), dtype=np.int64)
        old = self._stock[self._fresh] // 3
        self._ages[:, :, 0] = old
        rows = np.arange(self._fresh.size)
        self._ages[rows, :, self._life - 1] += self._stock[self._fresh] - old
        first = FIRST_DAY - BOOK_BEFORE
        self.books = Books(
            first=first,
            days=0,
            units=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
            reduced=np.zeros((self._fresh.size, S, BOOK_DAYS), dtype=np.int16),
            wasted=np.zeros((self._fresh.size, S, BOOK_DAYS), dtype=np.int16),
            price_fils=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
            open_permille=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
            visits=np.zeros((S, BOOK_DAYS), dtype=np.int32),
            cost_fils=np.zeros((J, BOOK_DAYS), dtype=np.int16),
            rival_fils=np.zeros((R, J, BOOK_DAYS), dtype=np.int16),
            price_since=np.full((J, S), first, dtype=np.int64),
        )
        by_store = price[:, goods.cluster_of]
        for day in range(first, FIRST_DAY):
            self._write(day, by_store, usual * WEEKDAYS[day % 7] // 100, None, None)

    # ---------------------------------------------------------------- the days

    @classmethod
    def open(cls, market: int = 1) -> Self:
        return cls(market)

    @classmethod
    def replay(cls, days: Iterable[ShopDay], market: int = 1) -> Self:
        live = cls(market)
        for shop in days:
            live.run(shop)
        return live

    def copy(self) -> Self:
        return deepcopy(self)

    def usual_day(self) -> ShopDay:
        prices = self.books.price_fils[:, :, self.books.days - 1].astype(np.int64)
        return ShopDay(
            price_fils=prices, markdown_percent=np.zeros((self._fresh.size, S, AGES), dtype=np.int64)
        )

    def stock(self) -> tuple[Ints, Ints]:
        return self._stock.copy(), self._ages.copy()

    def run(self, shop: ShopDay) -> SalesDay:
        """Everybody who comes buys in proportion to the price; old packs go first, reduced or not."""
        cost, normal, usual = _usual()
        goods, day = shelf(), self.day
        cheaper = np.power(shop.price_fils / normal[:, goods.cluster_of], -REACTION)
        wanted = np.floor(usual * cheaper * WEEKDAYS[day % 7] / 100 + 0.5).astype(np.int64)
        units = np.minimum(wanted, self._stock)
        open_share = np.where(wanted > 0, np.minimum(units / np.maximum(wanted, 1), 1), 1.0)

        there = self._ages
        sold = np.clip(units[self._fresh][:, :, None] - (there.cumsum(axis=2) - there), 0, there)
        percent = shop.markdown_percent
        less = np.zeros((J, S), dtype=np.int64)
        reduced = np.zeros((J, S), dtype=np.int64)
        full = np.repeat(shop.price_fils[self._fresh][:, :, None], AGES, axis=2)
        less[self._fresh] = ((full - reduced_price(full, percent)) * sold * (percent > 0)).sum(axis=2)
        reduced[self._fresh] = (sold * (percent > 0)).sum(axis=2)

        left = there - sold
        wasted = np.zeros((J, S), dtype=np.int64)
        wasted[self._fresh] = left[:, :, 0]
        self._ages = np.concatenate([left[:, :, 1:], np.zeros_like(left[:, :, :1])], axis=2)
        self._stock = self._stock - units - wasted
        moved = self._load(shop.moves)
        brought = np.maximum(usual * 3 - self._stock, 0)
        self._stock = self._stock + brought
        self._ages[np.arange(self._fresh.size), :, self._life - 1] += brought[self._fresh]
        self._write(day, shop.price_fils, units, reduced, wasted, open_share)
        self.day = day + 1
        self.sales = SalesDay(
            day=day,
            units=units,
            reduced=reduced,
            taken_fils=units * shop.price_fils - less,
            wasted=wasted,
            open_share=open_share,
            visits=np.full(S, 60) + 3 * np.arange(S),
            cost_fils=cost,
            delivered=brought,
            stock=self._stock.copy(),
            fresh_stock=self._ages.copy(),
            next_delivery=np.where(shelf().fresh_row >= 0, 1, 3)[:, None].repeat(S, axis=1),
            rival_fils=self._rivals(),
            moves=moved,
            sold_by_age=sold,
        )
        return self.sales

    def _load(self, moves: tuple[Move, ...]) -> tuple[Move, ...]:
        done = []
        for move in moves:
            units = min(move.units, int(self._stock[move.product, move.from_store]))
            if units <= 0:
                continue
            self._stock[move.product, move.from_store] -= units
            self._stock[move.product, move.to_store] += units
            row = int(shelf().fresh_row[move.product])
            if row >= 0:
                there = self._ages[row, move.from_store]
                loaded = np.clip(units - (there.cumsum() - there), 0, there)
                self._ages[row, move.from_store] -= loaded
                self._ages[row, move.to_store] += loaded
            done.append(Move(move.product, move.from_store, move.to_store, units))
        return tuple(done)

    def _rivals(self) -> Ints:
        goods, (_, normal, _) = shelf(), _usual()
        seen = nearest(normal.mean(axis=1) * np.array([0.97, 1.0, 1.04])[:, None])
        return np.where(goods.known_value, seen, 0)

    def _write(
        self,
        day: int,
        price: Ints,
        units: Ints,
        reduced: Ints | None,
        wasted: Ints | None,
        open_share: Floats | None = None,
    ) -> None:
        books = self.books
        if books.days == BOOK_DAYS:
            for page in (books.units, books.reduced, books.wasted, books.price_fils, books.open_permille):
                page[:, :, :-7] = page[:, :, 7:]
            books.visits[:, :-7] = books.visits[:, 7:]
            books.cost_fils[:, :-7] = books.cost_fils[:, 7:]
            books.rival_fils[:, :, :-7] = books.rival_fils[:, :, 7:]
            books.first, books.days = books.first + 7, books.days - 7
        column = books.days
        if column:
            books.price_since[books.price_fils[:, :, column - 1] != price] = day
        books.units[:, :, column] = units
        books.price_fils[:, :, column] = price
        books.open_permille[:, :, column] = 1000 if open_share is None else np.rint(open_share * 1000)
        if reduced is not None and wasted is not None:
            books.reduced[:, :, column] = reduced[self._fresh]
            books.wasted[:, :, column] = wasted[self._fresh]
        books.visits[:, column] = 60 + 3 * np.arange(S)
        books.cost_fils[:, column] = _usual()[0]
        books.rival_fils[:, :, column] = self._rivals()
        books.days += 1

    # ---------------------------------------------------------------- prices

    def past_prices(self, product: int, cluster: int) -> list[tuple[int, int, float]]:
        """What the books know: it never had another price than on the last day."""
        books, stores = self.books, shelf().cluster_of == cluster
        units = books.units[product, stores, : books.days].sum()
        price = int(books.price_fils[product, stores, books.days - 1][0])
        return [(books.first, price, 7 * float(units) / books.days)]

    def gains_since(self, first_day: int, old_prices: Sequence[tuple[int, int, int]]) -> list[Range]:
        """As the buyers of this market are: two and a half percent more for each percent less."""
        weeks = (self.day - first_day) / 7
        now = self.books.price_fils[:, :, self.books.days - 1].astype(np.int64)
        gains = []
        for product, cluster, old_fils in old_prices:
            price = int(now[product, np.flatnonzero(shelf().cluster_of == cluster)[0]])
            more = (
                self._group_profit(product, cluster, price)[1]
                - self._group_profit(product, cluster, old_fils)[1]
            )
            gains.append(_around(weeks * more))
        return gains

    def _group_profit(self, product: int, cluster: int, price_fils: int) -> tuple[float, float]:
        """Packs and profit of a week in all stores of the cluster, for any price."""
        cost, normal, usual = _usual()
        stores = shelf().cluster_of == cluster
        units = 7 * float(usual[product, stores].sum()) * (price_fils / normal[product, cluster]) ** -REACTION
        return units, units * float(_net(np.array(price_fils)) - cost[product])

    def _option(
        self, product: int, cluster: int, now_fils: int, price_fils: int, rules: Rules
    ) -> PriceOption:
        cost = _usual()[0][product]
        units, profit = self._group_profit(product, cluster, price_fils)
        gain = profit - self._group_profit(product, cluster, now_fils)[1]
        margin = 100 * float(1 - cost / _net(np.array(price_fils)))
        step = 100 * abs(price_fils / now_fils - 1)
        stopped = None
        if margin < rules.least_margin_percent:
            stopped = "least_margin"
        elif step > rules.largest_step_percent:
            stopped = "largest_step"
        elif shelf().permission[product] and price_fils > now_fils and not rules.allow_rises_with_permission:
            stopped = "permission"
        neighbour = (
            product - 1 if product and shelf().group_of[product - 1] == shelf().group_of[product] else None
        )
        return PriceOption(
            price_fils=price_fils,
            units=_around(units, 0.2),
            profit_fils=_around(profit, 0.2),
            stopped_by=stopped,  # type: ignore[arg-type]
            gain_fils=_around(gain),
            sure_percent=50.0 if price_fils == now_fils else 88.0 if gain > 0 else 20.0,
            if_wrong_fils=Range(gain * 0.8, gain * 0.5, gain * 1.2),
            neighbours=() if neighbour is None else ((neighbour, round(gain / 900, 1), round(gain / 8)),),
        )

    def propose_prices(
        self, rules: Rules, weekday: int, leave_out: Collection[tuple[int, int]] = ()
    ) -> tuple[PriceProposal, ...]:
        """About forty: every fifth price of the categories of that day, one step up or down the ladder."""
        goods = shelf()
        prices = self.books.price_fils[:, :, self.books.days - 1].astype(np.int64)
        found = []
        for product in np.flatnonzero(goods.review_weekday[goods.category_of] == weekday).tolist():
            for cluster in range(K):
                if (product + cluster) % 5 or (product, cluster) in leave_out:
                    continue
                now_fils = int(prices[product, np.flatnonzero(goods.cluster_of == cluster)[0]])
                at = int(np.searchsorted(LADDER, now_fils))
                ladder = LADDER[max(at - 5, 0) : at + 6].tolist()
                options = tuple(self._option(product, cluster, now_fils, int(one), rules) for one in ladder)
                allowed = [one for one in options if one.stopped_by is None and one.price_fils != now_fils]
                best = max(allowed, key=lambda one: one.gain_fils.value, default=None)
                if best is None or best.gain_fils.value <= 0:
                    continue
                found.append(self._proposal(product, cluster, now_fils, best, options, rules))
        return tuple(sorted(found, key=lambda one: -one.gain_fils.value))[: 4 * rules.labels_per_night]

    def _proposal(
        self,
        product: int,
        cluster: int,
        now_fils: int,
        best: PriceOption,
        options: tuple[PriceOption, ...],
        rules: Rules,
    ) -> PriceProposal:
        cost = _usual()[0][product]
        up = best.price_fils > now_fils
        margin = 100 * float(1 - cost / _net(np.array(best.price_fils)))
        step = 100 * abs(best.price_fils / now_fils - 1)
        beyond = any(
            one.stopped_by == "largest_step" and one.gain_fils.value > best.gain_fils.value for one in options
        )
        return PriceProposal(
            product=product,
            cluster=cluster,
            now_fils=now_fils,
            new_fils=best.price_fils,
            gain_fils=best.gain_fils,
            sure_percent=best.sure_percent,
            drivers=(
                Driver("loyal_buyers" if up else "careful_buyers", REACTION),
                Driver("cost_up" if up else "cost_down", 3.0),
                Driver("event_near", 21.0, "ramadan_eve"),
            ),
            rules=(
                RuleCheck("least_margin", rules.least_margin_percent, margin, True, False),
                RuleCheck("largest_step", rules.largest_step_percent, step, True, beyond),
                RuleCheck("rest_days", rules.rest_days, 56.0, True, False),
            ),
            options=options,
            reaction=Range(REACTION, REACTION - 0.6, REACTION + 0.6),
            neighbours=best.neighbours,
            if_wrong_fils=best.if_wrong_fils,
            stock_days=3.0,
            event=None,
        )

    # ---------------------------------------------------------------- fresh packs

    def plan_markdowns(
        self,
        rules: Rules,
        floor: Ints | None = None,
        ceiling: Ints | None = None,
        price_fils: Ints | None = None,
    ) -> tuple[MarkdownPlan, ...]:
        """For every tenth shelf the packs that go off today, 25 % off; for every tenth those with one or two days more
        too, whose stickers go up from day to day. Never less than is off already (`floor`), never more than was
        approved (`ceiling`)."""
        prices = self.usual_day().price_fils if price_fils is None else price_fils
        usual = usual_markdowns(self._life, S)
        plans = []
        for row, product in enumerate(self._fresh.tolist()):
            for store in range(S):
                ages = {0: (0,), 5: (0, 1, 2)}.get((row + store) % 10, ())
                for age in ages:
                    units = int(self._ages[row, store, age])
                    least = 0 if floor is None else int(floor[row, store, age])
                    most = (
                        rules.largest_markdown_percent if ceiling is None else int(ceiling[row, store, age])
                    )
                    if units:
                        wished = (25, 20, 10)[age::-1]
                        off = [max(least, min(most, one)) for one in wished]
                        asked = min(30, most) if usual[row, store, 0] else 0
                        price = int(prices[product, store])
                        plans.append(self._plan(product, store, units, price, off, asked, most))
        return tuple(sorted(plans, key=lambda one: one.ways[2].money_fils - one.ways[0].money_fils))

    def _plan(
        self, product: int, store: int, units: int, price: int, off: list[int], usual: int, most: int
    ) -> MarkdownPlan:
        """`off` by day, until the last one; on each day but the last a third of the packs goes."""
        days, last = [], len(off) - 1
        left = float(units)
        for ahead, percent in enumerate(off):
            sold = left * (0.9 if ahead == last else 1 / 3)
            left -= sold
            days.append(
                MarkdownStep(self.day + ahead, percent, int(reduced_price(price, percent)), sold, left)
            )
        ways = [
            units * share * reduced_price(price, percent) // 100
            for share, percent in ((90, off[-1]), (95, usual), (50, 0))
        ]
        best = max(ways)
        today = tuple(
            MarkdownStep(self.day, percent, int(reduced_price(price, percent)), units * share, 0.0)
            for percent, share in ((0, 0.5), (10, 0.7), (off[0], 0.9), (most, 1.0))
        )
        return MarkdownPlan(
            product=product,
            store=store,
            units=units,
            last_day=self.day + last,
            price_fils=price,
            steps=tuple(days),
            at_most_percent=max(step.percent_off for step in days),
            ways=(
                MarkdownWay("plan", best, units * 0.9, units * 0.1),
                MarkdownWay("usual", min(ways[1], best - 1), units * 0.95, units * 0.05),
                MarkdownWay("nothing", min(ways[2], best - 2), units * 0.5, units * 0.5),
            ),
            today=today,
            today_money_fils=(ways[2], ways[2] + 1, best, ways[1]),
            left_at_the_end=(0.6, 0.3, 0.1),
            sold_per_day_normally=units * 0.5,
        )

    # ---------------------------------------------------------------- lorries

    def plan_lorries(self, rules: Rules, price_fils: Ints | None = None) -> BalancePlan:
        """From every shelf that is much too full to the store after it; at most five lorries."""
        goods, (_, price, usual) = shelf(), _usual()
        lines: dict[tuple[int, int], list[LorryLine]] = {}
        cases = []
        much = self._stock > 10 * usual
        for product, store in np.argwhere(much).tolist():
            other = (store + 1) % S
            units = int(self._stock[product, store] - 5 * usual[product, store])
            worth = int(units * price[product, 0] // 4)
            choice = ("move", "mark_down", "wait")[(product + store) % 3]
            cases.append(
                StockCase(product, store, units, other, worth, worth // 2, worth // 4, choice)  # type: ignore[arg-type]
            )
            if choice == "move" and (len(lines) < 5 or (store, other) in lines):
                crates = round(units / int(goods.per_crate[product]), 1)
                lines.setdefault((store, other), []).append(LorryLine(product, units, crates, worth))
        lorries = tuple(
            Lorry(
                from_store=start,
                to_store=end,
                kilometres=float(goods.kilometres[start, end]),
                crates=round(sum(line.crates for line in load), 1),
                crates_max=60,
                cost_fils=6_000,
                gain_fils=sum(line.gain_fils for line in load) - 6_000,
                lines=tuple(load),
            )
            for (start, end), load in lines.items()
        )
        short = (self._stock < usual).sum(axis=0)
        return BalancePlan(
            lorries=lorries,
            cases=tuple(cases),
            too_much=much.sum(axis=0),
            short=short,
            worth_fils=short * 1_500,
            empty_percent=1.6,
            empty_without_percent=2.1,
        )

    # ---------------------------------------------------------------- experiments

    def set_up_experiment(self, product: int, b_fils: int, first_day: int, days: int) -> ExperimentSetup:
        cluster_of = shelf().cluster_of
        pairs = []
        for cluster in range(K):
            stores = np.flatnonzero(cluster_of == cluster).tolist()
            pairs += list(zip(stores[::2], stores[1::2], strict=False))
        prices = self.books.price_fils[product, :, self.books.days - 1].astype(np.int64)
        a_fils = np.array([prices[np.flatnonzero(cluster_of == cluster)[0]] for cluster in range(K)])
        return ExperimentSetup(
            product=product,
            a_fils=a_fils,
            b_fils=b_fils,
            pairs=tuple(pairs),
            first_day=first_day,
            days=days,
            promised_fils=Range(1_200.0, 300.0, 2_100.0),
            visible_after_days=18 if days >= 18 else None,
            smallest_visible_fils=900,
        )

    def read_experiment(self, setup: ExperimentSetup) -> ExperimentReading:
        """B is a little better every day; a B above 150 % of A does harm. The range gets narrower with the days."""
        seen = min(max(self.day - setup.first_day, 0), setup.days)
        harmful = setup.b_fils > 1.5 * float(setup.a_fils.mean())
        effect = -4_000.0 if harmful else 1_000.0
        points = tuple(
            ExperimentPoint(
                day=day,
                effect_fils=effect,
                low_fils=effect - 9_000 / day**0.5,
                high_fils=effect + 9_000 / day**0.5,
                single_low_fils=effect - 5_000 / day**0.5,
                single_high_fils=effect + 5_000 / day**0.5,
            )
            for day in range(1, seen + 1)
        )
        last = points[-1] if points else None
        clear = last is not None and (last.low_fils > 0 or last.high_fils < 0)
        return ExperimentReading(
            points=points,
            units_percent=None if last is None else Range(2.0, -1.0, 5.0),
            noise_removed_percent=45.0,
            harm_line_fils=-1_500.0,
            verdict=("a_better" if harmful else "b_better") if clear else "too_early",
            stop_for_harm=last is not None and last.high_fils < -1_500,
        )


__all__ = ["FakeLive", "weekday"]
