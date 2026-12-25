"""The price manager whom Thaman replaces: decent, busy, and a man of habits.

He puts a margin on the cost, the same for a whole category, and looks at each price every fourth week. He runs offers.
When something sells well he takes a little more for it: that is why a simple comparison of prices and sales goes wrong,
because it finds high prices exactly where people wanted to buy anyway. Now and then he tries a price for its own sake,
and these small steps are what the science can learn from. Fresh packs get 30 % off shortly before their last day.

When he looks, what he offers and what he tries was drawn beforehand, so he acts the same whatever anybody else does."""

from copy import copy

import numpy as np

from science.calendar import events_on
from science.ladder import nearest
from science.market.world import DAYS, MANAGER, VAT, WEEKS, Market, dice
from science.old_rule import usual_days, usual_markdowns
from science.types import AGES, FIRST_DAY, C, Floats, Ints, J, K, S, ShopDay

REACTS = 0.30  # share of an unexplained rise of the demand that he puts on the price
REVIEWED = 0.25  # of the prices in a week
OFFERS, OFFERS_AT_EVENTS = 0.045, 0.08  # chance that a product goes on offer in a week
OFFER_LEAST, OFFER_MOST = 8, 18  # percent off
TRIALS = 0.02
TRIAL_STEPS = np.array([-0.08, -0.05, 0.05, 0.08])


def week_of(review_weekday: Ints, day: int) -> Ints:
    """C: the number of the running week of each category, which begins on its review day."""
    return np.asarray((day - (review_weekday - 1)) // 7 + 1)


class OldManager:
    def __init__(self, market: Market) -> None:
        self.market = market
        goods = market.shelf
        roll = dice(market.number, MANAGER)
        self.review = roll.random((J, K, WEEKS)) < REVIEWED
        self.offer = np.zeros((J, WEEKS))
        self.trial = np.zeros((J, K, WEEKS))
        starts = goods.review_weekday - 1
        busy = np.array(
            [[bool(events_on(min(7 * (w - 1) + int(s) + 3, DAYS - 1))) for w in range(WEEKS)] for s in starts]
        )
        until, depth = np.zeros(J, dtype=np.int64), np.zeros(J)
        tried, step = np.zeros((J, K), dtype=np.int64), np.zeros((J, K))
        for week in range(WEEKS):
            chance = np.where(busy[goods.category_of, week], OFFERS_AT_EVENTS, OFFERS)
            begins = (roll.random(J) < chance) & (until <= week)
            until = np.where(begins, week + roll.integers(1, 3, J), until)
            depth = np.where(begins, np.log1p(-roll.integers(OFFER_LEAST, OFFER_MOST + 1, J) / 100), depth)
            self.offer[:, week] = np.where(until > week, depth, 0)
            tries = (roll.random((J, K)) < TRIALS) & (tried <= week)
            tried = np.where(tries, week + roll.integers(2, 4, (J, K)), tried)
            step = np.where(tries, roll.choice(TRIAL_STEPS, (J, K)), step)
            self.trial[:, :, week] = np.where(tried > week, step, 0)
        # On the last evening of the two years nothing is on offer and nothing is being tried.
        last = week_of(goods.review_weekday, FIRST_DAY)[goods.category_of]
        self.offer[np.arange(J), last] = 0
        for product in range(J):
            self.trial[product, :, last[product] :] = 0
        self.base: Floats = (
            market.cost_log[:, 0][:, None] + market.margin
        )  # J x K: dirhams without VAT, as a logarithm
        self.normal_fils: Ints = market.first_fils.copy()  # J x K: without the offers
        self.shelf_fils: Ints = market.first_fils.copy()  # J x K
        self.trial_step: Floats = np.zeros((J, K))  # as it came out on the ladder

    def copy(self) -> "OldManager":
        """The same man on the same evening. His plans never change, only his prices do."""
        twin = copy(self)
        twin.base, twin.trial_step = self.base.copy(), self.trial_step.copy()
        twin.normal_fils, twin.shelf_fils = self.normal_fils.copy(), self.shelf_fils.copy()
        return twin

    def prices(self, day: int) -> Ints:
        """J x S: what he puts on the labels in the morning of `day`. To be asked once for every day, in order."""
        market, goods = self.market, self.market.shelf
        due = np.flatnonzero(goods.review_weekday[goods.category_of] - 1 == day % 7)
        if due.size:
            week = week_of(goods.review_weekday, day)[goods.category_of[due]]
            monday = day // 7
            aim = (
                market.cost_log[due, monday][:, None]
                + market.margin[due]
                + REACTS * market.shock[goods.group_of[due], :, monday]
            )
            self.base[due] = np.where(self.review[due, :, week], aim, self.base[due])
            plain = np.exp(self.base[due]) * VAT * 100
            trial = self.trial[due, :, week]
            untried, normal = nearest(plain), nearest(plain * np.exp(trial))
            self.normal_fils[due] = normal
            self.trial_step[due] = np.where(trial != 0, np.log(normal / untried), 0)
            offer = self.offer[due, week][:, None]
            self.shelf_fils[due] = np.where(offer < 0, nearest(normal * np.exp(offer)), normal)
        return self.shelf_fils[:, goods.cluster_of]

    def on_offer(self, day: int) -> Ints:
        goods = self.market.shelf
        week = week_of(goods.review_weekday, day)[goods.category_of]
        return np.asarray(self.offer[np.arange(J), week] < 0)

    def markdowns(self, day: int, varied: bool) -> Ints:
        """F x S x A: his markdowns. In the two years the store managers did not all keep to the rule, and that is why
        something can be learned from them: each store and category has its own habit for a week."""
        goods = self.market.shelf
        if not varied:
            return usual_markdowns(goods.life, S)
        roll = dice(self.market.number, MANAGER, 1, day // 7)
        category = goods.category_of[goods.fresh]
        percent = roll.choice([0, 20, 30, 40, 50], (C, S), p=[0.1, 0.15, 0.45, 0.18, 0.12])[category]
        sooner = roll.choice([-1, 0, 1], (C, S), p=[0.15, 0.6, 0.25])[category]
        days = np.clip(usual_days(goods.life)[:, None] + sooner, 1, goods.life[:, None] - 1)
        left = np.arange(1, AGES + 1)
        return np.asarray(np.where(left <= days[:, :, None], percent[:, :, None], 0), dtype=np.int64)

    def shop_day(self, day: int, varied: bool = False) -> ShopDay:
        return ShopDay(price_fils=self.prices(day), markdown_percent=self.markdowns(day, varied))
