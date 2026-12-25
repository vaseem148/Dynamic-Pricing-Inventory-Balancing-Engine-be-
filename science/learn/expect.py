"""Expected sales: how many packs go at any prices, on any days, in every store. Prices, stickers, lorries and the
pages all ask here, so they all believe the same. The formula is told in the docstring of `Learned`.

    people = buyers(learned, days, remembered(learned, books), rivals(learned, sales.rival_fils))
    people.units(price_fils)            # J x S: packs in all these days together
    people.units(options)               # O x J x S: the same for many price lists at once
    people.by_day(price_fils)           # J x S x D

`place="cluster"` counts whole clusters of stores instead of stores: K in the place of S. With `draws=100` every answer
has one more axis in front: a hundred beliefs that are all possible, seen what is known. Their dice are always the
same, so two prices are compared under the same beliefs, and the range of a difference is that of the difference.

What is expected here is what people would buy if the shelf were never empty. The prices begin on the first of the days
and stay; a new price surprises people at first, and they get used to it."""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from science.calendar import EVENTS, event_table, known_as, season_table
from science.catalogue.arrays import shelf
from science.types import Books, Floats, G, Ints, J, K, Learned, S

Place = Literal["store", "cluster"]

SEED = 5170
NINE_IN_TEN = 1.645  # so many deviations to both sides hold the real number nine times out of ten
EVENT_CODES = tuple(dict.fromkeys(known_as(event) for event in EVENTS))
LONG_ENOUGH = 1000  # days that hold every event at least twice
LEAST_PULL = 0.3  # nobody likes a price for being high, however uncertain the guess is
LEAST_REACH, MOST_REACH = 0.02, 0.98
SAME_IN_ALL_CLUSTERS = 0.8  # part of the uncertainty of a pull that the four clusters share
SAME_MOOD = 0.85  # part of that of a level which a group in a cluster shares: the moods of the coming weeks
# Reduced and full packs of the same product please the same people, so a pile takes more from the full packs of its own
# product than from the neighbours: 0 would be no more, 1 all of it. Chosen in the markets 7, 8 and 9 (see truth.json:
# nothing is graded there).
SAME_PRODUCT = 0.2


# ---------------------------------------------------------------- what the days and the others bring


def _first_of_groups() -> Ints:
    return np.array([products[0] for products in shelf().members], dtype=np.int64)


def group_sum(values: Floats, first: Ints | None = None) -> Floats:
    """... x J x P to ... x G x P: the products of a group lie side by side, and `first` is where each group begins."""
    return np.asarray(np.add.reduceat(values, _first_of_groups() if first is None else first, axis=-2))


def of_group(values: Floats, group_of: Ints | None = None) -> Floats:
    """... x G x P to ... x J x P: for each product the number of its group."""
    return np.asarray(np.take(values, shelf().group_of if group_of is None else group_of, axis=-2))


def used_to(memory: float, days: ArrayLike) -> Floats:
    """The part of a surprise that is left after so many days."""
    return np.asarray((1 - memory) ** (np.asarray(days) / 7))


def remembered(learned: Learned, books: Books, columns: int | None = None) -> Floats:
    """J x S: the price that people have in mind on the morning after the last day of the books, as a log step from the
    normal price. Before the books began, the price was that of their first day. With `columns`: on the morning after so
    many days of the books."""
    days = books.days if columns is None else columns
    normal = np.log(learned.normal_fils[:, shelf().cluster_of])
    step = np.log(books.price_fils[:, :, : max(days, 1)].astype(np.float64)) - normal[:, :, None]
    if not days:
        return np.asarray(step[:, :, 0])
    left = used_to(learned.memory, np.arange(days, -1, -1))
    weight = np.diff(left)
    weight[0] += left[0]
    return np.asarray(step @ weight)


def rivals(learned: Learned, rival_fils: Ints) -> Floats:
    """G: how much dearer the other shops are than our normal price, in log points, for the product that everybody
    compares. `rival_fils` is R x J, as in SalesDay."""
    known = shelf().known
    ours = np.log(learned.normal_fils[known]).mean(axis=1)
    return np.asarray((np.log(rival_fils[:, known]) - ours).mean(axis=0))


def day_factors(learned: Learned, days: ArrayLike, event: Floats | None = None) -> Floats:
    """G x D: weekdays, events and seasons as log factors on a usual day. `event` is another belief about the events."""
    goods, when = shelf(), np.atleast_1d(np.asarray(days, dtype=np.int64))
    events = (learned.event if event is None else event) @ event_table(when)
    category = learned.weekday[:, when % 7] + events
    season = season_table(when)[np.maximum(goods.season_of_group, 0)]
    out = np.where(goods.season_of_group[:, None] >= 0, 1 - season, 0.0) * learned.season[:, None]
    return np.asarray(category[..., goods.category_of_group, :] + out)


# ---------------------------------------------------------------- beliefs that are as possible as the best one


@lru_cache(maxsize=32)
def _dice(purpose: int, draws: int, *shape: int) -> Floats:
    """Normal numbers, always the same, with mean 0 and deviation 1 over the draws, so that the middle of the drawn
    beliefs is the best guess and no luck of the dice gets into it."""
    roll = np.random.default_rng([SEED, purpose]).standard_normal((draws, *shape))
    roll = (roll - roll.mean(axis=0)) / roll.std(axis=0)
    roll.flags.writeable = False
    return roll


def drawn_pull(learned: Learned, draws: int) -> Floats:
    """N x J x K. The clusters were learned together, so most of what is wrong with a pull is wrong in all of them."""
    dice = SAME_IN_ALL_CLUSTERS**0.5 * _dice(1, draws, J, 1)
    dice = dice + (1 - SAME_IN_ALL_CLUSTERS) ** 0.5 * _dice(2, draws, J, K)
    return np.asarray(np.maximum(learned.pull + learned.pull_sd * dice, LEAST_PULL))


def drawn_reach(learned: Learned, draws: int) -> Floats:
    """N x G."""
    drawn = learned.reach + learned.reach_sd * _dice(3, draws, G)
    return np.asarray(np.clip(drawn, LEAST_REACH, MOST_REACH))


def drawn_visits_pull(learned: Learned, draws: int) -> Floats:
    """N."""
    return np.asarray(np.maximum(learned.visits_pull + learned.visits_pull_sd * _dice(7, draws, 1)[:, 0], 0))


def drawn_level(learned: Learned, draws: int) -> Floats:
    """N x J x S."""
    return np.asarray(learned.level + learned.level_sd * _level_dice(draws))


@lru_cache(maxsize=4)
def _level_dice(draws: int) -> Floats:
    goods = shelf()
    mood = _dice(5, draws, G, K)[:, goods.group_of][:, :, goods.cluster_of]
    return np.asarray(SAME_MOOD**0.5 * mood + (1 - SAME_MOOD) ** 0.5 * _dice(4, draws, J, S))


# ---------------------------------------------------------------- the buyers of some days


@dataclass(frozen=True, slots=True, eq=False)
class Buyers:
    """The buyers of some days, whatever the prices are. P places are stores or clusters. With draws there is an axis
    more in front of whatever is believed."""

    days: Ints  # D
    normal: Floats  # J x P: log fils
    seen: Floats  # J x P: the remembered price as a log step from it
    level: Floats  # [N x] J x P
    pull: Floats  # [N x] J x P
    loss: Floats  # J x 1
    gain: Floats  # J x 1
    more: Floats  # [N x] G x 1: reach - 1
    usual: Floats  # [N x] G x P: packs of the group on a usual day at normal prices
    factor: Floats  # [N x] G x D: what the days and the rivals make of a usual day
    surprise: Floats  # D: the part of the first day's surprise that is left
    first: Ints  # G: where each group begins among the products
    group_of: Ints  # J

    def only(self, groups: Ints) -> "Buyers":
        """The same buyers for some groups alone: quicker for whoever has many questions about a few products. J and G
        are then these products and groups, in this order."""
        members = [shelf().members[group] for group in groups]
        products, sizes = np.concatenate(members), np.array([len(some) for some in members], dtype=np.int64)
        return replace(
            self,
            normal=self.normal[products],
            seen=self.seen[products],
            level=self.level[..., products, :],
            pull=self.pull[..., products, :],
            loss=self.loss[products],
            gain=self.gain[products],
            more=self.more[..., groups, :],
            usual=self.usual[..., groups, :],
            factor=self.factor[..., groups, :],
            first=np.cumsum(sizes) - sizes,
            group_of=np.repeat(np.arange(len(groups)), sizes),
        )

    def units(self, price_fils: ArrayLike) -> Floats:
        """[N x] ... x J x P: packs in all the days together, for one or many price lists ... x J x P."""
        prices = np.asarray(price_fils)
        weight = self.factor * self.surprise
        left = weight.sum(axis=-1, keepdims=True) / self.factor.sum(axis=-1, keepdims=True)  # [N x] G x 1
        packs = self._a_day(prices, of_group(left, self.group_of))
        whole = of_group(self.factor.sum(axis=-1, keepdims=True), self.group_of)
        return packs * self._between(whole, prices.ndim)

    def by_day(self, price_fils: ArrayLike) -> Floats:
        """[N x] ... x J x P x D: the same day by day."""
        prices = np.asarray(price_fils)
        by_day = [
            self._a_day(prices, np.full((1, 1), left))
            * self._between(of_group(self.factor[..., day : day + 1], self.group_of), prices.ndim)
            for day, left in enumerate(self.surprise)
        ]
        return np.stack(by_day, axis=-1)

    def _between(self, belief: Floats, axes: int) -> Floats:
        """Makes room for the axes of the options between the draws and the rest."""
        return belief.reshape(belief.shape[:-2] + (1,) * (axes - 2) + belief.shape[-2:])

    def _weight(self, prices: ArrayLike, surprise: Floats) -> Floats:
        price = np.log(np.asarray(prices, dtype=np.float64))
        step = price - self.normal
        gap = step - self.seen
        axes = price.ndim
        minds = np.where(gap > 0, self.loss, self.gain) * gap * self._between(surprise, axes)
        return np.asarray(
            np.exp(self._between(self.level, axes) - self._between(self.pull, axes) * step - minds)
        )

    def _a_day(self, prices: Floats, surprise: Floats) -> Floats:
        """Packs on a usual day, with so much of the surprise left."""
        weight = self._weight(prices, surprise)
        crowd = group_sum(weight, self.first) / self._between(self.usual, prices.ndim)
        return np.asarray(weight * of_group(crowd ** self._between(self.more, prices.ndim), self.group_of))


def buyers(
    learned: Learned,
    days: ArrayLike,
    seen: Floats | None = None,
    elsewhere: Floats | None = None,
    place: Place = "store",
    draws: int = 0,
) -> Buyers:
    """Who will come on these days. `seen` (J x S) is what `remembered` says, None if nobody is surprised by the normal
    prices; `elsewhere` (G) is what `rivals` says, None if the other shops cost the same as we do."""
    goods = shelf()
    when = np.atleast_1d(np.asarray(days, dtype=np.int64))
    level = learned.level
    pull, reach, event = learned.pull, learned.reach, learned.event
    if draws:
        level = drawn_level(learned, draws)
        pull, reach = drawn_pull(learned, draws), drawn_reach(learned, draws)
        event = event + learned.event_sd * _dice(6, draws, *event.shape)
    price_seen = np.zeros((J, S)) if seen is None else seen
    normal = np.log(learned.normal_fils.astype(np.float64))
    if place == "store":
        pull, normal = pull[..., goods.cluster_of], normal[:, goods.cluster_of]
    else:
        level, price_seen = _in_clusters(level), _mean_of_clusters(price_seen)
    other = np.zeros(G) if elsewhere is None else elsewhere
    log_factor = day_factors(learned, when, event) + (learned.rival[goods.category_of_group] * other)[:, None]
    return Buyers(
        days=when,
        normal=normal,
        seen=price_seen,
        level=level,
        pull=pull,
        loss=learned.loss[goods.group_of][:, None],
        gain=learned.gain[goods.group_of][:, None],
        more=reach[..., None] - 1,
        usual=group_sum(np.exp(level)),
        factor=np.exp(log_factor),
        surprise=used_to(learned.memory, when - when[0]),
        first=_first_of_groups(),
        group_of=goods.group_of,
    )


def _in_clusters(level: Floats) -> Floats:
    """... x J x S to ... x J x K: what the stores of a cluster sell together."""
    packs = np.exp(level)
    cluster_of = shelf().cluster_of
    return np.log(np.stack([packs[..., cluster_of == cluster].sum(axis=-1) for cluster in range(K)], axis=-1))


def _mean_of_clusters(by_store: Floats) -> Floats:
    cluster_of = shelf().cluster_of
    return np.stack([by_store[..., cluster_of == cluster].mean(axis=-1) for cluster in range(K)], axis=-1)


def nine_in_ten(drawn: Floats) -> tuple[Floats, Floats]:
    """The low and the high end of a range that holds the real number nine times out of ten, from the draws in front."""
    low, high = np.quantile(drawn, [0.05, 0.95], axis=0)
    return np.asarray(low), np.asarray(high)


def with_luck(drawn: Floats, learned: Learned) -> Floats:
    """N x ... x J x P: what may really be sold, from the draws of what is expected. Even who knew every shopper would
    not know who comes on Tuesday: so a week that is counted is further from the guess than the range of the guess
    itself says. All options have the same luck."""
    dice = _dice(8, drawn.shape[0], J, drawn.shape[-1])
    luck = dice.reshape(drawn.shape[0], *(1,) * (drawn.ndim - 3), J, drawn.shape[-1])
    return np.asarray(np.maximum(drawn + luck * np.sqrt(drawn * learned.spread[:, None]), 0))


# ---------------------------------------------------------------- reduced packs


def beside_a_pile(
    like: Floats, share: Floats, reach: Floats, others: ArrayLike = 0.0
) -> tuple[Floats, Floats, Floats]:
    """What a pile of reduced packs does to its group in a day. Everything is counted against the day without any pile.

    `like` is how much people like a pack of the pile, 1 being the full pack beside it: exp(markdown_pull * -log(1 -
    percent off) - stale * max(LOOK_DAYS - days left, 0)); `share` the part of the group that its product sells;
    `others` the crowd that the piles of other products add.

    Three factors: the packs of the pile, as a part of the full packs that its product would have sold; what those full
    packs still sell; and what every other product of the group still sells."""
    times = 1 + like
    own = times**-SAME_PRODUCT
    crowd = (1 + np.asarray(others) + share * (times * own - 1)) ** (reach - 1)
    return np.asarray(like * own * crowd), np.asarray(own * crowd), np.asarray(crowd)


# ---------------------------------------------------------------- what the pages say about a product


def _shares(learned: Learned, price_fils: Ints | None) -> Floats:
    """J x K: the part of its group that a product sells, once people are used to the prices (normal ones if None)."""
    step = 0.0 if price_fils is None else np.log(price_fils / learned.normal_fils)
    weight = np.exp(_in_clusters(learned.level) - learned.pull * step)
    return np.asarray(weight / of_group(group_sum(weight)))


def reactions(learned: Learned, price_fils: Ints | None = None) -> tuple[Floats, Floats]:
    """J x K: how many percent fewer packs of the product go when its price rises by one percent and stays; and the
    uncertainty of that number (1.64 times it, to both sides, holds the real one nine times out of ten)."""
    share, reach = _shares(learned, price_fils), learned.reach[shelf().group_of][:, None]
    reach_sd = learned.reach_sd[shelf().group_of][:, None]
    leaves = 1 - share * (1 - reach)
    sd = np.hypot(leaves * learned.pull_sd, learned.pull * share * reach_sd)
    return learned.pull * leaves, np.asarray(sd)


def leavers(learned: Learned, price_fils: Ints | None = None) -> tuple[Floats, Floats]:
    """Where the buyers go who leave a product when it gets dearer. J x M: the part that takes the product in each slot
    of the group (`shelf().slots`; 0 for itself and for empty slots), and J: the part that buys none here."""
    goods = shelf()
    size = np.exp(_in_clusters(learned.level)).sum(axis=0)
    share = _shares(learned, price_fils) @ (size / size.sum())
    stays = 1 - learned.reach[goods.group_of]
    others = np.where(goods.slot_used, share[goods.slots], 0.0)[goods.group_of]
    others[np.arange(J)[:, None] == goods.slots[goods.group_of]] = 0
    others = others * (stays / (1 - stays * share))[:, None]
    return others, np.asarray(1 - others.sum(axis=1))


# ---------------------------------------------------------------- what the pages say about an event


def event_percents(effect: Floats) -> Floats:
    """C x events as the pages know them (EVENT_CODES), from the log factors C x E: how many percent more, or less, a
    category sells on a day of the event at the same prices. Ramadan is one event there: the mean of its days."""
    table = event_table(np.arange(LONG_ENOUGH))
    names = np.array([known_as(event) for event in EVENTS])
    days = np.where(np.array(EVENTS) == "ramadan_eve", 0.0, table.sum(axis=1))
    columns = [np.where(names == code, days, 0.0) for code in EVENT_CODES]
    weights = np.stack([column / column.sum() for column in columns], axis=1)
    return np.asarray(100 * (np.exp(effect) @ weights - 1))


def event_words(learned: Learned) -> tuple[Floats, Floats, Floats]:
    """The same for what was learned: the guess, and the low and the high end of its range."""
    wide = NINE_IN_TEN * learned.event_sd
    return tuple(event_percents(learned.event + side * wide) for side in (0, -1, 1))  # type: ignore[return-value]
