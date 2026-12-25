"""From a chosen price to a proposal: the whole ladder with its numbers, the rules, the reasons.

The reasons are not written by hand. One thing after the other is left out (the cost has not moved, people react
like those of the other products, the other shops cost what we cost) and the best price is searched again: what
moves it most is the first reason. The rules are asked in the same way: a rule has decided if the price were another
one without it."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import get_args

import numpy as np

from science.calendar import EVENTS, days_until, event_table
from science.catalogue.arrays import shelf
from science.decide.review import Answers, Limits, Review, mean_of_rivals
from science.learn.expect import nine_in_ten, reactions
from science.types import (
    Books,
    Bools,
    C,
    Driver,
    DriverCode,
    Floats,
    Ints,
    Learned,
    PriceOption,
    PriceProposal,
    Range,
    RuleCheck,
    RuleCode,
    Rules,
)

IN_ORDER: tuple[RuleCode, ...] = get_args(RuleCode)
NINE_IN_TEN = 1.644854
LEAST_PULL = 0.3
LEAST_EVENT = 0.01  # log points: less than that in the mean of the weeks is not worth a word


@dataclass(frozen=True, slots=True, order=True)
class Pick:
    """A price of the review: the row of the product, the quarter, the place in the ladder."""

    row: int
    cluster: int
    option: int

    @property
    def at(self) -> tuple[int, int, int]:
        return self.row, self.cluster, self.option


@dataclass(frozen=True, eq=False)
class Case:
    """Everything that is known about tonight's prices."""

    learned: Learned
    review: Review
    rules: Rules
    limits: Limits
    best: Answers
    gain: Floats  # N x K x M: against today's price: profit of the group, and what more or fewer customers bring
    visits: Floats  # N x K x M: this second part alone
    drawn: Answers
    drawn_gain: Floats
    uses: Floats  # 2 x N x K x M: what a price takes of the two baskets
    rent: Floats  # N x K x M: what it pays for that
    enough: Floats  # N x K x 1: what a new label has to earn at least
    level: Floats  # 2 x C x K
    picks: list[Pick]
    others: Callable[[Floats], Answers] = field(repr=False)  # the answers if people reacted like this
    books: Books
    since: Ints
    rival_fils: Ints

    def proposal(self, pick: Pick) -> PriceProposal:
        review, (row, cluster, _) = self.review, pick.at
        product, new = int(review.products[row]), int(review.options[pick.at])
        options = self._options(pick)
        mine = next(one for one in options if one.price_fils == new)
        reaction, sd = (float(part[product, cluster]) for part in self._reactions)
        return PriceProposal(
            product=product,
            cluster=cluster,
            now_fils=int(review.now[row, cluster]),
            new_fils=new,
            gain_fils=mine.gain_fils,
            sure_percent=mine.sure_percent,
            drivers=self._drivers(pick, reaction),
            rules=self._checks(pick),
            options=options,
            reaction=Range(reaction, max(reaction - NINE_IN_TEN * sd, 0.0), reaction + NINE_IN_TEN * sd),
            neighbours=mine.neighbours,
            if_wrong_fils=mine.if_wrong_fils,
            stock_days=float(self.limits.stock_days[row, cluster]),
            event=self._event(row)[0],
        )

    @cached_property
    def _reactions(self) -> tuple[Floats, Floats]:
        now = self.learned.normal_fils.copy()
        now[self.review.products] = self.review.now
        return reactions(self.learned, now)

    @cached_property
    def _strong(self) -> Answers:
        return self.others(self.learned.pull + NINE_IN_TEN * self.learned.pull_sd)

    @cached_property
    def _weak(self) -> Answers:
        return self.others(np.maximum(self.learned.pull - NINE_IN_TEN * self.learned.pull_sd, LEAST_PULL))

    @cached_property
    def _typical(self) -> Answers:
        """If people reacted to every product as they do to the others of its category on average."""
        category, pull = shelf().category_of, self.learned.pull
        mean = np.stack([pull[category == number].mean(axis=0) for number in range(C)])
        return self.others(mean[category])

    # ---------------------------------------------------------------- the ladder

    def _options(self, pick: Pick) -> tuple[PriceOption, ...]:
        """All numbers are whole fils that add up: gain = profit here - profit today + room + visits."""
        review, (row, cluster, _) = self.review, pick.at
        at, today = (row, cluster), int(review.today[row, cluster])
        room, visits = -self.rent[at], self.visits[at]
        packs, profit, gain = self.best.own[at], self.best.group[at], self.gain[at] + room
        packs_low, packs_high = nine_in_ten(self.drawn.own[:, row, cluster])
        profit_low, profit_high = nine_in_ten(self.drawn.group[:, row, cluster])
        drawn_gain = self.drawn_gain[:, row, cluster] + room
        gain_low, gain_high = nine_in_ten(drawn_gain)
        sure = 100 * (drawn_gain > 0).mean(axis=0)
        strong, weak = (
            one.group[at] - one.group[at][today] + room + visits for one in (self._strong, self._weak)
        )
        return tuple(
            PriceOption(
                price_fils=int(review.options[row, cluster, place]),
                units=_range(packs[place], packs_low[place], packs_high[place]),
                profit_fils=_whole(profit[place], profit_low[place], profit_high[place]),
                stopped_by=self._stopped_by(pick, int(place)),
                gain_fils=_whole(gain[place], gain_low[place], gain_high[place]),
                room_fils=int(room[place]),
                visits_fils=int(visits[place]),
                sure_percent=float(sure[place]),
                if_wrong_fils=Range(float(gain[place]), float(strong[place]), float(weak[place])),
                neighbours=self._neighbours(row, cluster, int(place)),
            )
            for place in np.flatnonzero(review.real[at])
        )

    def _neighbours(self, row: int, cluster: int, option: int) -> tuple[tuple[int, float, int], ...]:
        """What happens to the others of the group: packs and profit a week, more or fewer than today."""
        review, slot, today = self.review, int(self.review.slot_of[row]), int(self.review.today[row, cluster])
        others = np.flatnonzero(review.group_of == review.group_of[row])
        others = others[others != row]
        packs, money = (
            table[slot, option, others, cluster] - table[slot, today, others, cluster]
            for table in (self.best.packs, self.best.money)
        )
        return tuple(
            (int(review.products[other]), float(more), int(fils))
            for other, more, fils in zip(others, packs, money, strict=True)
        )

    def _levels_without(self, pick: Pick) -> Floats:
        """2: the level of the two baskets of its category if every other price of tonight is accepted."""
        category = self.review.category
        same = [
            self.uses[:, *one.at]
            for one in self.picks
            if one != pick and one.cluster == pick.cluster and category[one.row] == category[pick.row]
        ]
        return np.asarray(self.level[:, category[pick.row], pick.cluster] + sum(same))

    def _stopped_by(self, pick: Pick, option: int) -> RuleCode | None:
        row, cluster, chosen = pick.at
        for code in IN_ORDER:
            if code in self.limits.stops and self.limits.stops[code][row, cluster, option]:
                return code
        uses = self.uses[:, row, cluster, option]
        after = self._levels_without(pick) + uses
        over = (uses > 0) & (after > self.rules.price_level_percent / 100 + 1e-9)
        return "price_level" if option != chosen and over.any() else None

    # ---------------------------------------------------------------- the search, with one thing left out

    def _best_price(
        self,
        pick: Pick,
        money: Floats | None = None,
        allowed: Bools | None = None,
        room_is_free: bool = False,
        same_customers: bool = False,
    ) -> float:
        """The logarithm of the best price for this product alone; today's price if no other one is worth a new label.
        `money` is the profit of the group by price."""
        at = pick.row, pick.cluster
        profit, today = self.best.group[at] if money is None else money, int(self.review.today[at])
        worth = profit - profit[today]
        worth = (
            worth - (0.0 if room_is_free else self.rent[at]) + (0.0 if same_customers else self.visits[at])
        )
        may = self.limits.allowed()[at] if allowed is None else allowed
        worth = np.where(may & self.review.real[at], worth, -np.inf)
        best = int(worth.argmax())
        return float(np.log(self.review.options[*at, best if worth[best] >= self.enough[at] else today]))

    def _drivers(self, pick: Pick, reaction: float) -> tuple[Driver, ...]:
        """The reasons that push the price the way it goes, the strongest first."""
        review, says, (row, cluster, _) = self.review, self.limits, pick.at
        at, product = (row, cluster), int(review.products[row])
        now, cost, profit = int(review.now[at]), int(review.cost[row]), self.best.group[at]
        rises = int(review.options[pick.at]) > now
        best = self._best_price(pick)
        found: list[tuple[float, Driver]] = []

        def consider(
            without: float, up: DriverCode, down: DriverCode, value: float, event: str | None = None
        ) -> None:
            push = best - without if rises else without - best
            if push > 1e-9:
                found.append((push, Driver(up if rises else down, value, event)))

        if says.thin[at]:
            found.append((np.inf, Driver("margin_thin", float(says.margin[row, cluster, review.today[at]]))))
        then = self._cost_then(product, cluster)
        if then != cost:
            as_then = self._best_price(pick, profit + self.best.own[at] * (cost - then))
            consider(as_then, "cost_up", "cost_down", 100 * (cost / then - 1))
        consider(self._best_price(pick, self._typical.group[at]), "loyal_buyers", "careful_buyers", reaction)
        if shelf().known_value[product]:
            as_many = self._best_price(pick, same_customers=True)
            consider(as_many, "brings_customers", "brings_customers", self.learned.visits_pull)
        mean = float(mean_of_rivals(self.rival_fils)[product])
        if shelf().known_value[product] and not np.isnan(mean):
            reach = review.options[at] <= now * (1 + self.rules.known_value_percent / 100)
            as_we_are = says.allowed("known_value")[at] & (reach | (review.options[at] <= now))
            consider(
                self._best_price(pick, allowed=as_we_are),
                "rivals_higher",
                "rivals_lower",
                100 * (mean / now - 1),
            )
        event, lift, starts = self._event(row)
        if event is not None:
            consider(self._best_price(pick, profit / lift), "event_near", "event_near", starts, event)
        if not found:  # nothing that is special about this product: it is how people buy here
            found.append((0.0, Driver("loyal_buyers" if rises else "careful_buyers", reaction)))
        return tuple(driver for _, driver in sorted(found, key=lambda one: -one[0]))

    def _cost_then(self, product: int, cluster: int) -> int:
        """What a pack cost on the day on which its price of today began, as far back as the books go."""
        column = min(max(int(self.since[product, cluster]) - self.books.first, 0), self.books.days - 1)
        return int(self.books.cost_fils[product, column])

    def _event(self, row: int) -> tuple[str | None, float, float]:
        """The event that moves the sales of these weeks most, how much all events move them, and in how many days
        it starts: 0 while it is on."""
        category, days = int(self.review.category[row]), self.review.days
        on = event_table(days)
        weight = np.abs(self.learned.event[category]) * on.mean(axis=1)
        strongest = int(weight.argmax())
        if weight[strongest] < LEAST_EVENT:
            return None, 1.0, 0.0
        lift = float(np.exp(self.learned.event[category] @ on).mean())
        today = int(days[0]) - 1  # the prices of tomorrow morning are made today
        return EVENTS[strongest], lift, float(days_until(EVENTS[strongest], today))

    # ---------------------------------------------------------------- the rules

    def _checks(self, pick: Pick) -> tuple[RuleCheck, ...]:
        """Every rule that has something to say about this product, its limit, and whether it decided."""
        says, rules, (row, cluster, _) = self.limits, self.rules, pick.at
        at, product, goods = (row, cluster), int(self.review.products[row]), shelf()
        change = 100 * (int(self.review.options[pick.at]) / int(self.review.now[at]) - 1)
        best = self._best_price(pick)

        def check(code: RuleCode, limit: float, value: float) -> RuleCheck:
            if code == "price_level":
                without = self._best_price(pick, room_is_free=True)
            else:
                without = self._best_price(pick, allowed=says.allowed(code)[at])
            return RuleCheck(code, limit, value, True, abs(without - best) > 1e-9)

        found = [
            check("least_margin", rules.least_margin_percent, float(says.margin[pick.at])),
            check("largest_step", rules.largest_step_percent, abs(change)),
            check("rest_days", rules.rest_days, int(says.rested[at])),
        ]
        if not np.isnan(says.above[pick.at]):
            found.append(check("known_value", rules.known_value_percent, float(says.above[pick.at])))
        if goods.permission[product]:
            found.append(check("permission", 0.0, max(change, 0.0)))
        if change < 0:
            found.append(check("stock", int(says.must_last[row]), float(says.stock_days[at])))
        counts = self.uses[:, *pick.at] != 0
        after = (self._levels_without(pick) + self.uses[:, *pick.at])[counts]
        if after.size:
            found.append(check("price_level", rules.price_level_percent, 100 * float(after.max())))
        labels = sum(one.cluster == cluster for one in self.picks)
        found.append(RuleCheck("labels_per_night", rules.labels_per_night, labels, True, False))
        return tuple(found)


def _range(value: float, low: float, high: float) -> Range:
    return Range(float(value), float(min(low, value)), float(max(high, value)))


def _whole(value: float, low: float, high: float) -> Range:
    """Fils are whole numbers, also when they are only expected."""
    return _range(*(float(np.rint(number)) for number in (value, low, high)))
