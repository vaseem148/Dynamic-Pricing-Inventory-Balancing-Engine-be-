"""What the shop learns in one night.

The levels move every night: what each product sold today, against what it should have sold at today's price, on this
weekday, with these events and with the time its shelf was empty.

The reactions to prices move once a week, on the last evening of a category's week. What the new week adds to the weeks
before it is worked out with the same likelihood as in the two years, and yesterday's belief is what it is added to. A
week in which no price moved adds nothing, however much was sold. So this is a small step, not the whole learning again:
what events do, and how many buyers a whole group wins or loses, stays as the two years had it."""

from dataclasses import replace

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import (
    SAME_IN_ALL_CLUSTERS,
    SAME_PRODUCT,
    day_factors,
    of_group,
    remembered,
    rivals,
    used_to,
)
from science.learn.levels import follow, full_packs, level_doubt
from science.learn.pool import FORM_PRODUCT
from science.learn.visits import seen_by_now
from science.learn.weeks import by_cluster, stores_of
from science.types import Books, Bools, Floats, Ints, J, K, Learned, S, SalesDay

WINDOW = 7  # days over which the reduced packs of a cluster are counted
WEEKS_BEFORE = 7  # weeks that say what each store sold before the week that is over
LEAST_THERE = 0.02
# The part of the uncertainty (variance) of a pull that more weeks can still take away; the rest is the simplicity of
# the formula, which no sales cure. Chosen in the markets 7, 8 and 9: there eight weeks of nights came nearest to the
# truth and to learning everything again.
STILL_OPEN = 0.12


def after_night(learned: Learned, books: Books, sales: SalesDay) -> Learned:
    """What the shop believes after the day that was just written into the books."""
    after = _levels(learned, books, sales.day, sales.rival_fils)
    after = replace(after, visits_seen=seen_by_now(after.visits_seen, books))
    tomorrow = (sales.day + 1) % 7
    over = np.flatnonzero(shelf().review_weekday - 1 == tomorrow)
    if over.size:
        after = _reactions(after, books, over)
    return replace(after, weeks_seen=after.weeks_seen + 1) if tomorrow == 0 else after


def catch_up(learned: Learned, books: Books, first_day: Ints) -> Learned:
    """The nights that were missed: from `first_day` (C, the first day that each category has not learned from yet) up
    to the last day of the books. Only the levels move: no week of a category is over in between."""
    goods, level = shelf(), learned.level.copy()
    for day in range(int(first_day.min()), books.next_day):
        elsewhere = books.rival_fils[:, :, day - books.first].astype(np.int64)
        moved = _levels(replace(learned, level=level), books, day, elsewhere)
        late = (first_day <= day)[goods.category_of]
        level = np.where(late[:, None], moved.level, level)
    return replace(learned, level=level, level_sd=level_doubt(np.exp(level)))


def _full_price(books: Books, days: slice) -> Floats:
    """J x S x D: packs without a sticker."""
    sold = books.units[:, :, days].astype(np.float64)
    sold[shelf().fresh] -= books.reduced[:, :, days]
    return sold


def _levels(learned: Learned, books: Books, day: int, rival_fils: Ints) -> Learned:
    goods, column = shelf(), day - books.first
    sold = _full_price(books, slice(column, column + 1))[:, :, 0]
    minds = np.exp(-_felt_pull(learned, books, column))
    there = np.maximum(books.open_permille[:, :, column] / 1000, LEAST_THERE)
    reach = of_group(learned.reach[:, None])
    logs = day_factors(learned, day)[:, 0] + learned.rival[goods.category_of_group] * rivals(
        learned, rival_fils
    )
    factor = np.exp(logs)[goods.group_of][:, None]
    tempting = _stickers(learned, books, column)
    expected = full_packs(learned.level, minds, there, tempting, reach) * factor
    level = follow(learned.level, sold, expected, 1)
    return replace(learned, level=level, level_sd=level_doubt(np.exp(level)))


def _felt_pull(learned: Learned, books: Books, column: int) -> Floats:
    """J x S: what the prices of that day cost each product of its weight, as a logarithm."""
    goods = shelf()
    normal = np.log(learned.normal_fils[:, goods.cluster_of])
    step = np.log(books.price_fils[:, :, column].astype(np.float64)) - normal
    gap = step - remembered(learned, books, column)
    surprise = np.where(gap > 0, of_group(learned.loss[:, None]), of_group(learned.gain[:, None])) * gap
    return np.asarray(learned.pull[:, goods.cluster_of] * step + surprise)


def _stickers(learned: Learned, books: Books, column: int) -> Floats:
    """J x S: how many times as attractive its reduced packs make each product, from a week of its cluster."""
    goods = shelf()
    days = slice(max(column + 1 - WINDOW, 0), column + 1)
    count = days.stop - days.start
    usual = by_cluster(np.exp(learned.level)[:, :, None])[goods.fresh, :, 0] * count
    times = np.ones((J, K))
    times[goods.fresh] += by_cluster(books.reduced[:, :, days].astype(np.float64)).sum(axis=2) / np.maximum(
        usual, 0.5
    )
    return np.asarray(times ** (1 - SAME_PRODUCT))[:, goods.cluster_of]


def _reactions(learned: Learned, books: Books, categories: Ints) -> Learned:
    """One step of the pulls of these categories, whose week ended with the last day of the books."""
    goods = shelf()
    weeks = min(books.days // 7, WEEKS_BEFORE + 1)
    if weeks < 2:
        return learned
    days = slice(books.days - 7 * weeks, books.days)
    products = np.flatnonzero(np.isin(goods.category_of, categories))
    pull, pull_sd, level = learned.pull.copy(), learned.pull_sd.copy(), learned.level.copy()
    price = _felt_prices(learned, books, days)
    sold = _weekly(_full_price(books, days))
    there = np.maximum(
        books.open_permille[:, :, days].reshape(J, S, weeks, 7).mean(axis=3) / 1000, LEAST_THERE
    )
    for group in np.unique(goods.group_of[products]):
        mine = goods.members[group]
        rows = np.ix_(mine, stores_of().ravel())
        shape = (mine.size, K, stores_of().shape[1], weeks)
        packs, shelf_time, prices = (values[rows].reshape(shape) for values in (sold, there, price))
        slope, bend = _what_the_week_adds(packs, shelf_time, prices, learned.pull[mine])
        open_part = STILL_OPEN**0.5 * learned.pull_sd[mine]
        step, left = _believe(open_part, slope, bend)
        pull[mine] += step
        now = np.sqrt(learned.pull_sd[mine] ** 2 - open_part**2 + left**2)
        pull_sd[mine] = np.maximum(now, FORM_PRODUCT * pull[mine])
    # What is expected at today's prices was right before and stays: only the way to other prices has changed.
    last = np.log(books.price_fils[:, :, books.days - 1] / learned.normal_fils[:, goods.cluster_of])
    level += (pull - learned.pull)[:, goods.cluster_of] * last
    seen = learned.prices_seen + _new_prices(books, np.isin(goods.category_of, categories))
    return replace(learned, pull=pull, pull_sd=pull_sd, level=level, prices_seen=seen)


def _new_prices(books: Books, products: Bools) -> Ints:
    """J x K: 1 where the price of the week that is over was not on the shelf before, as far as the books go back."""
    prices = books.price_fils[:, stores_of()[:, 0], : books.days]
    known = (prices[:, :, : books.days - 7] == prices[:, :, -1:]).any(axis=2)
    return np.asarray(~known & products[:, None], dtype=np.int64)


def _weekly(by_day: Floats) -> Floats:
    return by_day.reshape(*by_day.shape[:-1], -1, 7).sum(axis=-1)


def _felt_prices(learned: Learned, books: Books, days: slice) -> Floats:
    """J x S x W: the log price of each week as people felt it, in units that the pull of the product multiplies."""
    goods = shelf()
    normal = np.log(learned.normal_fils[:, goods.cluster_of])[:, :, None]
    step = np.log(books.price_fils[:, :, days].astype(np.float64)) - normal
    seen = np.empty_like(step)
    seen[:, :, 0] = remembered(learned, books, days.start)
    stays = float(used_to(learned.memory, 1))
    for day in range(1, step.shape[2]):
        seen[:, :, day] = step[:, :, day - 1] + stays * (seen[:, :, day - 1] - step[:, :, day - 1])
    gap = step - seen
    of_groups = np.array([learned.pull[mine].mean() for mine in goods.members])
    loss, gain = (of_group((part / of_groups)[:, None])[:, :, None] for part in (learned.loss, learned.gain))
    felt = step + np.where(gap > 0, loss, gain) * gap
    return np.asarray(felt.reshape(J, S, -1, 7).mean(axis=3))


def _what_the_week_adds(sold: Floats, there: Floats, price: Floats, pull: Floats) -> tuple[Floats, Floats]:
    """Slope (M x K) and bend (K x M x M) of the log likelihood of the pulls that the last week adds to the ones before.
    Each store's own liking for each product is worked out anew from the weeks that are looked at. Arrays are
    M x K x stores x W."""
    slope, bend = _slope_and_bend(sold, there, price, pull)
    before, bend_before = _slope_and_bend(sold[..., :-1], there[..., :-1], price[..., :-1], pull)
    return slope - before, bend - bend_before


def _slope_and_bend(sold: Floats, there: Floats, price: Floats, pull: Floats) -> tuple[Floats, Floats]:
    most = sold.shape[0]
    y, a, x = (np.moveaxis(values, 0, -1) for values in (sold, there, price))  # K x stores x W x M
    total = y.sum(axis=-1, keepdims=True)
    worth = np.log(a) - pull.T[:, None, None, :] * x
    liking = np.log((y.sum(axis=2) + 0.5) / (np.exp(worth) * total).sum(axis=2).clip(1e-9))
    eye = np.eye(most)
    for _ in range(4):  # the likings that fit best, the pulls being what they are
        chance = np.exp(liking[:, :, None] + worth)
        chance /= chance.sum(axis=-1, keepdims=True)
        root = np.sqrt(total) * chance
        turned = np.swapaxes(root, -1, -2)
        expected = total * chance
        inner = eye * (expected.sum(axis=2)[..., None] + 1e-3) - turned @ root
        liking = liking + np.linalg.solve(inner, (y - expected).sum(axis=2)[..., None])[..., 0]
    dear = root * x
    cross = turned @ dear - eye * (expected * x).sum(axis=2)[..., None]
    outer = eye * (expected * x**2).sum(axis=(1, 2))[..., None] - (np.swapaxes(dear, -1, -2) @ dear).sum(
        axis=1
    )
    bend = outer - (np.swapaxes(cross, -1, -2) @ np.linalg.solve(inner, cross)).sum(axis=1)
    return -((y - expected) * x).sum(axis=(1, 2)).T, bend


def _believe(sd: Floats, slope: Floats, bend: Floats) -> tuple[Floats, Floats]:
    """How far the pulls (M x K) move, and their uncertainty afterwards. What is learned about a product in one cluster
    is mostly true in the others as well."""
    most = sd.shape[0]
    alike = SAME_IN_ALL_CLUSTERS + (1 - SAME_IN_ALL_CLUSTERS) * np.eye(K)
    known = np.zeros((most * K, most * K))
    news = np.zeros_like(known)
    for product in range(most):
        at = np.arange(K) + product * K
        known[np.ix_(at, at)] = np.outer(sd[product], sd[product]) * alike
    for cluster in range(K):
        at = np.arange(most) * K + cluster
        news[np.ix_(at, at)] = bend[cluster]
    after = np.linalg.solve(np.eye(most * K) + known @ news, known)
    step = after @ slope.ravel()
    return step.reshape(most, K), np.sqrt(np.maximum(np.diag(after), 0)).reshape(most, K)
