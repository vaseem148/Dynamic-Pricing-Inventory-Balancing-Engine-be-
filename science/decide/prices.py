"""Tomorrow's prices for the categories whose review day comes.

What a price is worth. Every price of the ladder around today's is tried for every product and quarter, all other
prices staying as they are: what would the whole group earn in the coming weeks, with the events in them, with
people who are surprised at first and get used to it, and with buyers who go to the product beside it? A hundred
possible beliefs about these people answer the same question, and that says how sure the answer is.

The customers. A few prices everybody knows by heart, one in each group, and where these are low people come more
often (`science.learn.visits`). So a known price earns more than what is sold of it: with it comes a part of
everything that these customers buy. That is counted only as far as the shop has seen it: it knows how many
more people come when these prices are as low as they once were, and further down it would be a guess. One percent
beyond that it may try, and what a quarter has lived with for two weeks it has seen as well. So the shop goes on
step by step, and never far from what it knows.

The price level. Nearly every price could go up and earn more for a while, and a shop that lets them all go up loses
its customers later. So two baskets of each category, the products that everybody compares and all that people buy,
may not become dearer than their costs. That makes room in a basket something scarce, and scarce things have a
price: whoever goes up pays for the room it takes, whoever comes down is paid for the room it makes, and the price
of the room is raised until the baskets are in order. (A mathematician calls it a Lagrange multiplier.) So eggs may
become cheaper although eggs alone earn less then: they pay for something else, and the proposal says how much. What
one pays another one gets: in the sum over all proposals only the profit remains.

One at a time. In a group only one price changes at a time in a quarter. So nothing that is said about one proposal
depends on another group's, the gains may be added up, and afterwards everybody can see what a change has done.

The other rules are in `review`, the reasons that a person gets to read in `reasons`."""

import math
from collections.abc import Collection
from dataclasses import dataclass, replace

import numpy as np

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.decide.reasons import Case, Pick
from science.decide.review import (
    KNOWN,
    Answers,
    Review,
    Start,
    baskets,
    brought,
    cluster_prices,
    keep_todays_sales,
    limits,
    price_level,
)
from science.learn.expect import drawn_visits_pull, remembered, rivals
from science.types import Books, Bools, C, Floats, Ints, J, K, Learned, PriceProposal, Rules

HORIZON = 56  # days: a price is judged by what it earns in eight weeks
DRAWS = 100
# A ladder shows prices beyond the largest step too: up to so many times it, and at least so many percent.
OUTLOOK, LEAST_OUTLOOK = 1.5, 12.0
# What a new label has to earn: fils a week, and a part of what the group earns.
LEAST_GAIN, LEAST_PART = 1000, 0.005
NOTHING = -np.inf
FIRST = 1e12  # worth more than any profit
BEYOND = 0.01  # log step: so far may the known basket go beyond what was seen, to see what people do then


def propose(
    learned: Learned,
    books: Books,
    stock: Ints,
    start: Start,
    rules: Rules,
    first_day: int,
    leave_out: Collection[tuple[int, int]] = (),
) -> tuple[PriceProposal, ...]:
    """New prices from `first_day` on, for the categories that are reviewed on its weekday, the most valuable first.
    `stock` is J x S. `leave_out` are places (product, cluster) whose price has to stay, because an experiment is
    running there or another price is already on its way."""
    case = tonight(learned, books, stock, start, rules, first_day, leave_out)
    return () if case is None else tuple(case.proposal(pick) for pick in case.picks)


def new_prices(
    learned: Learned,
    books: Books,
    stock: Ints,
    start: Start,
    rules: Rules,
    first_day: int,
) -> list[tuple[int, int, int]]:
    """The same prices (product, cluster, fils) for somebody who does not ask why, and has them in half the time."""
    case = tonight(learned, books, stock, start, rules, first_day)
    if case is None:
        return []
    products, options = case.review.products, case.review.options
    return [(int(products[pick.row]), pick.cluster, int(options[pick.at])) for pick in case.picks]


def tonight(
    learned: Learned,
    books: Books,
    stock: Ints,
    start: Start,
    rules: Rules,
    first_day: int,
    leave_out: Collection[tuple[int, int]] = (),
) -> Case | None:
    """What there is to say about the prices of `first_day`; nothing on a day without a review."""
    goods = shelf()
    due = goods.review_weekday[goods.category_of] == weekday(first_day)
    if not due.any():
        return None
    now, since = cluster_prices(books)
    cost, rival_fils = (
        page[..., books.days - 1].astype(np.int64) for page in (books.cost_fils, books.rival_fils)
    )
    outlook = max(OUTLOOK * rules.largest_step_percent, LEAST_OUTLOOK)
    review = Review.of(due, now, cost, outlook, np.arange(first_day, first_day + HORIZON))
    seen, elsewhere = remembered(learned, books), rivals(learned, rival_fils)

    def ask(pull: Floats | None = None, draws: int = 0) -> Answers:
        belief = learned if pull is None else keep_todays_sales(learned, pull, now)
        return review.ask(belief, seen, elsewhere, draws)

    best, drawn = ask(), ask(draws=DRAWS)
    more, drawn_more = (one.group - review.at_today(one.group) for one in (best, drawn))
    sold = review.at_today(best.own)[:, :, 0]
    there = np.stack(
        [stock[review.products][:, goods.cluster_of == cluster].sum(axis=1) for cluster in range(K)], axis=1
    )
    says = limits(review, rules, rival_fils, since, there / np.maximum(sold / 7, 1e-6), first_day)
    basket = baskets(review, sold * review.now)
    level = price_level(review, start, basket)
    pulls = drawn_visits_pull(learned, DRAWS)
    # In how many of the drawn beliefs a price has to be better: so many of them, from the best one down.
    needed = min(max(math.ceil(DRAWS * rules.sure_percent / 100 - 1e-9), 1), DRAWS)
    stays = np.zeros((J, K), dtype=np.bool_)
    for product, cluster in leave_out:
        stays[product, cluster] = True
    table = Table(
        review=review,
        more=more,
        safe=np.partition(drawn_more, DRAWS - needed, axis=0)[DRAWS - needed],
        visits=brought(review, learned, books, np.array(learned.visits_pull)),
        safe_visits=np.minimum(
            *(brought(review, learned, books, np.sort(pulls)[at]) for at in (DRAWS - needed, needed - 1))
        ),
        enough=np.maximum(LEAST_GAIN, LEAST_PART * review.at_today(best.group)),
        thin=says.thin,
        possible=says.allowed() & review.real & ~stays[review.products][:, :, None],
        uses=basket[..., None] * np.log(review.options / review.now[:, :, None]),
        room=rules.price_level_percent / 100 - level,
        # The shop has seen what customers do when the known basket gets cheaper, but only so far.
        seen=np.minimum(learned.visits_seen - BEYOND - start.known_gap(), 0)
        + start.others_since(cost, rival_fils)
        - level[KNOWN],
        spent=review.by_category(sold * review.now),
    )
    choice = table.choose()
    share = choice.counted[review.category][:, :, None]
    drawn_gain = drawn_more + brought(review, learned, books, pulls) * share
    choice = _within(table, _few_labels(_sure(choice, drawn_gain, needed), rules.labels_per_night))
    gain = more + choice.visits
    return Case(
        learned=learned,
        review=review,
        rules=rules,
        limits=says,
        best=best,
        gain=gain,
        visits=choice.visits,
        drawn=drawn,
        drawn_gain=drawn_gain,
        uses=table.uses,
        rent=choice.rent,
        enough=table.enough,
        level=level,
        picks=sorted(choice.picks(), key=lambda pick: (choice.rent[pick.at] - gain[pick.at], pick)),
        others=ask,
        books=books,
        since=since,
        rival_fils=rival_fils,
    )


# ---------------------------------------------------------------- the choice


@dataclass(frozen=True, slots=True, eq=False)
class Choice:
    """One price for each group and quarter, or none."""

    product: Ints  # G x K: rows of the review
    option: Ints  # G x K: places in their ladders
    found: Bools  # G x K
    worth: Floats  # G x K: its gain without the rent, and far more than that if it cannot wait
    counted: Floats  # C x K: which part of what the customers would bring has counted
    visits: Floats  # N x K x M: that part, in fils a week
    rent: Floats  # N x K x M: what a price pays for the room it takes, in fils a week; below zero for a cut

    def picks(self) -> list[Pick]:
        places = zip(*np.nonzero(self.found), strict=True)
        return [Pick(int(self.product[at]), int(at[1]), int(self.option[at])) for at in places]


@dataclass(frozen=True, slots=True, eq=False)
class Table:
    """All prices with everything that decides between them. Money is fils a week against today's price."""

    review: Review
    more: Floats  # N x K x M: profit of the group
    safe: Floats  # N x K x M: the same with the less lucky beliefs
    visits: Floats  # N x K x M: what customers bring who come because everybody compares this price
    safe_visits: Floats  # N x K x M: the same with the less lucky beliefs
    enough: Floats  # N x K x 1: what a new label has to earn at least
    thin: Bools  # N x K
    possible: Bools  # N x K x M
    uses: Floats  # 2 x N x K x M: what a price takes of the two baskets, below zero for a cut
    room: Floats  # 2 x C x K: what the baskets still have
    seen: Floats  # C x K: how far the known basket may move until nobody knows what the customers do; below zero
    spent: Floats  # C x K: the money that customers leave in the category in a week

    def choose(self) -> Choice:
        """The most valuable price in each group and quarter, at a price of the room at which all together would keep
        the price level, and with so much of the customers' worth that the known basket stays within what was seen."""
        # Room is never worth more than all the money that is spent: one percent dearer cannot bring more than that.
        price, counted = np.zeros((2, C, K)), np.ones((C, K))
        for _ in range(4):  # they take turns, because what helps one of them moves the others
            for basket in range(2):
                price[basket] = 0.0
                free = self.used(self.best(price, counted))[basket] <= self.room[basket] + 1e-9
                low, high = np.zeros((C, K)), self.spent.copy()
                for _ in range(14):
                    price[basket] = np.where(free, 0.0, (low + high) / 2)
                    over = self.used(self.best(price, counted))[basket] > self.room[basket] + 1e-9
                    low, high = np.where(over, price[basket], low), np.where(over, high, price[basket])
                price[basket] = np.where(free, 0.0, high)
            all_seen = self._known(price, np.ones((C, K)))
            low, high = np.zeros((C, K)), np.ones((C, K))
            for _ in range(10):
                half = (low + high) / 2
                seen = self._known(price, half)
                low, high = np.where(seen, half, low), np.where(seen, high, half)
            counted = np.where(all_seen, 1.0, low)
        return self.best(price, counted)

    def best(self, price: Floats, counted: Floats) -> Choice:
        """Everybody pays for the room that he takes: which price is worth most in each group and quarter then?"""
        category, cluster = self.review.category, np.arange(K)
        rent = np.rint(
            np.einsum("bnk,bnkm->nkm", price[:, category], self.uses)
        )  # whole fils, as it is shown
        share = counted[category][:, :, None]
        visits = np.rint(self.visits * share)
        value = self.more + visits - rent
        # Good enough for a new label, and sure enough: with the less lucky beliefs too it is worth more than its rent.
        good = (value >= self.enough) & (self.safe + self.safe_visits * share > rent)
        # A margin that is too thin comes first in its group, and does not wait until the shop is sure.
        dearer = self.review.options > self.review.now[:, :, None]
        urgent = self.thin[:, :, None] & dearer & (self.more > 0)
        value = np.where(self.possible & (good | urgent), value + FIRST * urgent, NOTHING)
        option, best = value.argmax(axis=2), value.max(axis=2)
        ends = np.append(self.review.first[1:], self.review.products.size)
        product = np.stack(
            [a + best[a:b].argmax(axis=0) for a, b in zip(self.review.first, ends, strict=True)]
        )
        worth, option = best[product, cluster], option[product, cluster]
        return Choice(product, option, worth > 0, worth, counted, visits, rent)

    def _known(self, price: Floats, counted: Floats) -> Bools:
        return np.asarray(self.used(self.best(price, counted))[KNOWN] >= self.seen - 1e-9)

    def used(self, choice: Choice) -> Floats:
        """2 x C x K: what all chosen prices together take of the baskets."""
        asked, used = self.asked(choice), np.zeros((2, C, K))
        for basket in range(2):
            np.add.at(used[basket], self.of_group, np.where(choice.found, asked[basket], 0.0))
        return used

    @property
    def of_group(self) -> Ints:
        return self.review.category[self.review.first]

    def asked(self, choice: Choice) -> Floats:
        """2 x G x K"""
        return np.asarray(self.uses[:, choice.product, np.arange(K), choice.option])


def _sure(choice: Choice, drawn_gain: Floats, needed: int) -> Choice:
    """The certainty of what is left, counted belief by belief: exactly the number that will stand beside the price."""
    at = choice.product, np.arange(K), choice.option
    better = (drawn_gain[:, *at] > choice.rent[at]).sum(axis=0)
    return replace(choice, found=choice.found & ((better >= needed) | (choice.worth >= FIRST / 2)))


def _few_labels(choice: Choice, labels: int) -> Choice:
    """The staff of a store can change only so many labels in a night: the most valuable prices first, and before them
    those whose margin is too thin."""
    order = np.where(choice.found, -choice.worth, np.inf).argsort(axis=0, kind="stable")
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(order.shape[0])[:, None], axis=0)
    return replace(choice, found=choice.found & (place < labels))


def _within(table: Table, choice: Choice) -> Choice:
    """Prices come in steps, so the last rise may still be too much for a basket: then the least valuable rises go,
    one by one, until everything fits. Whatever happened to the costs, tonight's prices never make it worse."""
    asked, room = table.asked(choice), np.maximum(table.room, 0.0)
    while True:
        over = np.argwhere(table.used(choice) > room + 1e-9)
        if not over.size:
            return choice
        basket, category, cluster = over[0]
        rises = np.flatnonzero(
            (table.of_group == category) & choice.found[:, cluster] & (asked[basket, :, cluster] > 0)
        )
        found = choice.found.copy()
        found[rises[choice.worth[rises, cluster].argmin()], cluster] = False
        choice = replace(choice, found=found)
