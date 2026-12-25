"""What lies on the table when the prices of a category are reviewed: every product with every price it could have,
what the shop expects of each of them, and what each rule says about it. Nothing is decided here.

N products of G groups (only those under review), K quarters of stores, M prices of a ladder. Whole categories are
reviewed together, so nobody outside of them is touched."""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from science.calendar import SEASONS, season_window
from science.catalogue.arrays import shelf
from science.ladder import around
from science.learn.expect import buyers
from science.money import VAT_BP
from science.types import Books, Bools, C, Floats, Ints, J, K, Learned, RuleCode, Rules

RESTOCKED = 4  # days in which everything that keeps has been delivered again
A_USUAL_WEEK = 28  # days of which it is the mean
VAT = 1 + VAT_BP / 10_000
ALMOST = 1e-9  # a price that is exactly at a limit is allowed, whatever the last digits of a fraction are
KNOWN, WHOLE = 0, 1  # the two baskets


@dataclass(frozen=True, slots=True, eq=False)
class Start:
    """What the shop cost, and what it paid, on the first evening: the price level is measured from there."""

    price_fils: Ints  # J x K
    cost_fils: Ints  # J
    rival_fils: Ints  # R x J

    @classmethod
    def of(cls, books: Books) -> Self:
        cost, rivals = (
            page[..., books.days - 1].astype(np.int64) for page in (books.cost_fils, books.rival_fils)
        )
        return cls(cluster_prices(books)[0], cost, rivals)

    def known_gap(self) -> Floats:
        """K: how much dearer than the other shops we were with what everybody compares, as a log step."""
        known = shelf().known
        theirs = np.log(self.rival_fils[:, known]).mean(axis=0)
        return np.asarray((np.log(self.price_fils[known]) - theirs[:, None]).mean(axis=0))

    def others_since(self, cost: Ints, rival_fils: Ints) -> float:
        """How much dearer than the costs (J) the other shops (R x J) have become since then with the same products.
        They go a little with us, so whoever becomes cheaper is less far ahead of them than he thinks."""
        known = shelf().known
        theirs = np.log(rival_fils[:, known] / self.rival_fils[:, known]).mean()
        return float(theirs - np.log(cost[known] / self.cost_fils[known]).mean())


def cluster_prices(books: Books) -> tuple[Ints, Ints]:
    """J x K: the price of the last day in each quarter, and the day on which it began. While an experiment runs, a
    few stores of a quarter have another one; then it is the price that most of them have."""
    price, since = books.price_fils[:, :, books.days - 1].astype(np.int64), books.price_since
    now, began = np.empty((J, K), dtype=np.int64), np.empty((J, K), dtype=np.int64)
    for cluster in range(K):
        here = np.flatnonzero(shelf().cluster_of == cluster)
        same = (price[:, here][:, :, None] == price[:, here][:, None, :]).sum(axis=2)
        store = here[same.argmax(axis=1)]
        now[:, cluster], began[:, cluster] = price[np.arange(J), store], since[np.arange(J), store]
    return now, began


def keep_todays_sales(learned: Learned, pull: Floats, now: Ints) -> Learned:
    """Another belief about how people react, under which today's prices sell what they sell."""
    step = np.log(now / learned.normal_fils)
    level = learned.level + ((pull - learned.pull) * step)[:, shelf().cluster_of]
    return replace(learned, pull=pull, level=level)


@dataclass(frozen=True, slots=True, eq=False)
class Answers:
    """What would come of every price of every ladder in a week, if all other prices stayed. With draws there is an
    axis more in front."""

    packs: Floats  # L x M x N x K: one price list for each place in a group and each step of the ladder
    money: Floats  # the same in fils of profit
    own: Floats  # N x K x M: packs of the product itself
    group: Floats  # N x K x M: profit of its whole group


@dataclass(frozen=True, slots=True, eq=False)
class Review:
    products: Ints  # N: their numbers
    groups: Ints  # G
    first: Ints  # G: where each group begins among the products
    group_of: Ints  # N
    slot_of: Ints  # N: the place of a product in its group
    now: Ints  # N x K
    cost: Ints  # N
    options: Ints  # N x K x M: today's price again where a ladder has fewer prices than others
    real: Bools  # N x K x M
    today: Ints  # N x K: the place of today's price in its ladder
    days: Ints  # for which the prices are judged

    @classmethod
    def of(cls, due: Bools, now: Ints, cost: Ints, outlook: float, days: Ints) -> Self:
        """`due` says of each product whether its category is reviewed; `outlook` is how many percent up and down a
        ladder reaches."""
        goods = shelf()
        groups = np.flatnonzero(due[goods.known])  # each group has one product that everybody knows
        members = [goods.members[group] for group in groups]
        products, sizes = np.concatenate(members), np.array([len(some) for some in members], dtype=np.int64)
        ladders = [
            [around(int(now[product, cluster]), outlook) for cluster in range(K)] for product in products
        ]
        most = max(len(ladder) for row in ladders for ladder in row)
        options = np.repeat(now[products][:, :, None], most, axis=2)
        real, today = np.zeros(options.shape, dtype=np.bool_), np.zeros((products.size, K), dtype=np.int64)
        for row, of_clusters in enumerate(ladders):
            for cluster, ladder in enumerate(of_clusters):
                options[row, cluster, : len(ladder)] = ladder
                real[row, cluster, : len(ladder)] = True
                today[row, cluster] = ladder.index(int(now[products[row], cluster]))
        first = np.cumsum(sizes) - sizes
        group_of = np.repeat(np.arange(groups.size), sizes)
        slot_of = np.arange(products.size) - first[group_of]
        return cls(
            products,
            groups,
            first,
            group_of,
            slot_of,
            now[products],
            cost[products],
            options,
            real,
            today,
            days,
        )

    @property
    def category(self) -> Ints:
        return shelf().category_of[self.products]

    def ask(self, learned: Learned, seen: Floats, elsewhere: Floats, draws: int = 0) -> Answers:
        """What would be sold and earned a week with every price of every ladder."""
        rows, steps = np.arange(self.products.size), self.options.shape[2]
        lists = np.broadcast_to(self.now, (int(self.slot_of.max()) + 1, steps, *self.now.shape)).copy()
        lists[self.slot_of, :, rows] = np.moveaxis(self.options, 2, 1)
        people = buyers(learned, self.days, seen, elsewhere, place="cluster", draws=draws).only(self.groups)
        packs = people.units(lists) * 7 / self.days.size
        money = packs * (lists / VAT - self.cost[:, None])
        if not draws:
            money = np.rint(money)  # what is shown adds up to the last fils
        group = np.add.reduceat(money, self.first, axis=-2)
        slot, row, cluster = self.slot_of[:, None, None], rows[:, None, None], np.arange(K)[:, None]
        return Answers(
            packs=packs,
            money=money,
            own=packs[..., slot, np.arange(steps), row, cluster],
            group=group[..., slot, np.arange(steps), self.group_of[:, None, None], cluster],
        )

    def at_today(self, table: Floats) -> Floats:
        """... x N x K x M to ... x N x K x 1: the number that belongs to today's price."""
        return np.asarray(
            table[..., np.arange(self.products.size)[:, None], np.arange(K), self.today][..., None]
        )

    def by_category(self, values: Floats) -> Floats:
        """... x N x K to ... x C x K."""
        total = np.zeros((*values.shape[:-2], C, K))
        for number in np.unique(self.category):
            total[..., number, :] = values[..., self.category == number, :].sum(axis=-2)
        return total


# ---------------------------------------------------------------- the customers


def brought(review: Review, learned: Learned, books: Books, pull: Floats) -> Floats:
    """... x N x K x M: what the customers bring in a week who come, or stay away, because of a price that everybody
    compares. Everything that a usual customer buys counts, not only this product. It takes time until people have
    noticed, so it is the mean of the days for which the prices are judged. `pull` is one number, or one for each
    draw."""
    goods, last = shelf(), slice(max(books.days - A_USUAL_WEEK, 0), books.days)
    price = books.price_fils[:, :, last] / VAT - books.cost_fils[:, None, last]
    by_store = (books.units[:, :, last] * price).sum(axis=(0, 2)) * 7 / (last.stop - last.start)
    a_week = np.array([by_store[goods.cluster_of == cluster].sum() for cluster in range(K)])
    noticed = 1 - (1 - learned.visits_speed) ** np.arange(1, review.days.size + 1)
    known = goods.known_value[review.products] / goods.known_value.sum()  # the part of the basket that it is
    cheaper = -np.log(review.options / review.now[:, :, None]) * known[:, None, None]
    return np.asarray(pull[..., None, None, None] * noticed.mean() * cheaper * a_week[:, None])


# ---------------------------------------------------------------- the price level


def baskets(review: Review, spent: Floats) -> Floats:
    """2 x N x K: how much a product counts in the two baskets of its category. In the first one are the products
    that everybody compares, all alike; in the second one is what people buy, by the money that is spent on it."""
    known = np.repeat(shelf().known_value[review.products][:, None], K, axis=1).astype(np.float64)
    parts = np.stack([known, spent])
    return np.asarray(parts / np.maximum(review.by_category(parts), 1e-9)[:, review.category])


def price_level(review: Review, start: Start, basket: Floats) -> Floats:
    """2 x C x K: how much dearer than its costs each basket has become since the first evening, as a log step. Zero
    means that its prices have moved as its costs have."""
    prices = np.log(review.now / start.price_fils[review.products])
    costs = np.log(review.cost / start.cost_fils[review.products])
    return review.by_category(basket * (prices - costs[:, None]))


# ---------------------------------------------------------------- the rules that look at one price alone


@dataclass(frozen=True, slots=True, eq=False)
class Limits:
    """What each rule says about each price of each ladder, and the numbers behind it."""

    stops: dict[RuleCode, Bools]  # N x K x M
    margin: Floats  # N x K x M: percent of the price without VAT
    above: Floats  # N x K x M: percent above the mean of the other shops; nan where nobody compares
    rested: Ints  # N x K: days since the last change, on the first morning of the new price
    stock_days: Floats  # N x K
    must_last: Ints  # N: days that the stock has to last
    thin: Bools  # N x K: the margin of today is below the least one

    def allowed(self, without: RuleCode | None = None) -> Bools:
        return np.asarray(
            ~np.logical_or.reduce([mask for code, mask in self.stops.items() if code != without])
        )


def limits(
    review: Review, rules: Rules, rival_fils: Ints, since: Ints, stock_days: Floats, first_day: int
) -> Limits:
    """`rival_fils` is R x J and `since` J x K, the day on which the price of today began."""
    goods, products = shelf(), review.products
    options, now = review.options, review.now[:, :, None]
    dearer, cheaper = options > now, options < now
    margin = 100 * (1 - review.cost[:, None, None] * VAT / options)
    least = rules.least_margin_percent - ALMOST
    thin = review.at_today(margin) < least
    mean = mean_of_rivals(rival_fils)[products]
    above = 100 * (options / np.where(goods.known_value[products], mean, np.nan)[:, None, None] - 1)
    must_last, rested = _must_last(products, first_day, rules.rest_days), first_day - since[products]
    step = 100 * np.abs(options - now)
    # A price that breaks a rule today may always move towards keeping it.
    return Limits(
        stops={
            "permission": dearer
            & goods.permission[products][:, None, None]
            & (not rules.allow_rises_with_permission),
            "least_margin": (options != now) & (margin < least) & ~(dearer & thin),
            "known_value": dearer & (np.nan_to_num(above, nan=-np.inf) > rules.known_value_percent + ALMOST),
            "stock": cheaper & (stock_days < must_last[:, None])[:, :, None],
            "largest_step": step > (rules.largest_step_percent + ALMOST) * now,
            "rest_days": (options != now) & (rested < rules.rest_days)[:, :, None],
        },
        margin=margin,
        above=above,
        rested=rested,
        stock_days=stock_days,
        must_last=must_last,
        thin=thin[:, :, 0],
    )


def mean_of_rivals(rival_fils: Ints) -> Floats:
    """J: the mean of the other shops that have the product, nan if nobody has."""
    seen = (rival_fils > 0).sum(axis=0)
    return np.asarray(np.where(seen > 0, rival_fils.sum(axis=0) / np.maximum(seen, 1), np.nan))


def _must_last(products: Ints, first_day: int, rest_days: int) -> Ints:
    """N: how long the stock has to last before a lower price can sell anything more. Until the next delivery; but
    the goods of a season are handed out at its beginning and not ordered again, so as long as the new price has to
    stay."""
    goods = shelf()
    days = np.where(goods.fresh_row[products] >= 0, 1, RESTOCKED)
    for number, season in enumerate(SEASONS):
        window = season_window(season, first_day)
        if window and window[0] <= first_day:
            of_it = goods.season_of_group[goods.group_of[products]] == number
            days[of_it] = min(rest_days, window[1] - first_day + 1)
    return days
