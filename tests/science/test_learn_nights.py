"""What the shop learns night by night, against learning everything again."""

import time
from dataclasses import replace
from functools import lru_cache

import numpy as np

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.learn.estimate import learn
from science.learn.expect import buyers, nine_in_ten, reactions, remembered, rivals, with_luck
from science.learn.night import after_night, catch_up
from science.learn.weeks import stores_of
from science.live import Live, history
from science.types import FIRST_DAY, HISTORY_WEEKS, Floats, G, History, Ints, J, K, Learned, S

GOODS = shelf()
WEEKS = 8


@lru_cache(maxsize=1)
def eight_weeks(market: int = 1) -> tuple[Live, History]:
    """The shop goes on for eight weeks as before. Back come the desk, which learned every night, and the two years with
    these weeks behind them."""
    live, days = Live.open(market), 7 * WEEKS
    normal, offer = np.empty((J, K, days), dtype=np.int64), np.empty((J, days), dtype=np.bool_)
    for step in range(days):
        shop = live.old_manager.shop_day(live.day)
        normal[:, :, step], offer[:, step] = live.old_manager.normal_fils, live.old_manager.on_offer(live.day)
        live.run(shop)
    return live, _longer(history(market), live, normal, offer)


def _longer(past: History, live: Live, normal: Ints, offer: np.ndarray) -> History:
    books, goods = live.books, GOODS
    begins = past.first_day + 7 * HISTORY_WEEKS

    def weekly(daily: np.ndarray, category: Ints, first: int, whole: bool = True) -> np.ndarray:
        parts = np.empty((*daily.shape[:-1], WEEKS), dtype=daily.dtype if not whole else np.float64)
        for number, start in enumerate(begins - first):
            block = daily[category == number][..., start : start + 7 * WEEKS]
            block = block.reshape(*block.shape[:-1], WEEKS, 7)
            parts[category == number] = block.sum(axis=-1) if whole else block[..., 0]
        return parts

    def longer(before: np.ndarray, after: np.ndarray) -> np.ndarray:
        return np.concatenate([before, after.astype(before.dtype)], axis=-1)

    of, categories = goods.category_of, np.arange(len(begins))
    # The first days of a week that began under the two years are in the books, but not in the notes: nothing changed
    # on them, because prices only change on the first day of a week.
    lead = FIRST_DAY - int(begins.min())
    normal = np.concatenate([np.repeat(normal[:, :, :1], lead, axis=2), normal], axis=2)
    offer = np.concatenate([np.repeat(offer[:, :1], lead, axis=1), offer], axis=1)
    fresh_of = of[goods.fresh]
    days = slice(FIRST_DAY - books.first, books.days)
    group_units = np.zeros((G, S, days.stop - days.start), dtype=np.int64)
    np.add.at(group_units, goods.group_of, books.units[:, :, days].astype(np.int64))
    visits = np.repeat(books.visits[None], len(begins), axis=0)
    rival = np.stack([weekly(one, of, books.first) for one in books.rival_fils]) / 7
    return replace(
        past,
        units=longer(past.units, weekly(books.units, of, books.first)),
        reduced_units=longer(past.reduced_units, weekly(books.reduced, fresh_of, books.first)),
        price_fils=longer(past.price_fils, weekly(books.price_fils, of, books.first, whole=False)),
        normal_fils=longer(past.normal_fils, weekly(normal, of, FIRST_DAY - lead, whole=False)),
        offer=longer(past.offer, weekly(offer, of, FIRST_DAY - lead, whole=False)),
        trial=longer(past.trial, np.zeros((J, K, WEEKS))),
        open_share=longer(past.open_share, weekly(books.open_permille, of, books.first) / 7000),
        cost_fils=longer(past.cost_fils, np.rint(weekly(books.cost_fils, of, books.first) / 7)),
        rival_fils=longer(past.rival_fils, np.rint(rival)),
        visits=longer(past.visits, weekly(visits, categories, books.first)),
        group_units=longer(past.group_units, group_units),
        visits_day=longer(past.visits_day, books.visits[:, days]),
    )


def _apart(one: Floats, other: Floats) -> float:
    return float(np.sqrt((np.log(one / other) ** 2).mean()))


def _next_week(learned: Learned, live: Live) -> Floats:
    last = live.books.days - 1
    elsewhere = rivals(learned, live.books.rival_fils[:, :, last].astype(np.int64))
    days = np.arange(live.day, live.day + 7)
    prices = live.books.price_fils[:, :, last].astype(np.int64)
    return buyers(learned, days, remembered(learned, live.books), elsewhere).units(prices)


def test_eight_weeks_of_nights_come_near_to_learning_everything_again() -> None:
    live, past = eight_weeks()
    first, nights = Live.open().learned, live.learned
    assert first is not None and nights is not None
    again = catch_up(learn(past), live.books, past.first_day + 7 * (HISTORY_WEEKS + WEEKS))
    assert _apart(nights.pull, again.pull) < 0.03
    wanted = _next_week(again, live)
    off, off_before = (
        np.abs(_next_week(belief, live) - wanted).sum() / wanted.sum() for belief in (nights, first)
    )
    assert off < 0.04
    assert off < off_before / 3  # what is wanted has changed in eight weeks, and the nights have seen it
    assert 0.9 < np.median(nights.level_sd / again.level_sd) < 1.1


def test_the_nights_do_not_make_the_shop_surer_than_it_can_be() -> None:
    first, nights = Live.open().learned, eight_weeks()[0].learned
    assert first is not None and nights is not None
    surer = nights.pull_sd / first.pull_sd
    assert (surer < 1.02).all()  # more sales never say less
    assert 0.9 < surer.mean() < 1  # but eight weeks are few beside two years
    assert (reactions(nights)[0] > 0).all()


def test_only_the_levels_move_when_no_week_is_over() -> None:
    """Every category is looked at on its own day between Monday and Saturday; the evening before is the end of its
    week. So on the evening of a Saturday no week is over, and on that of a Sunday two are."""
    assert 7 not in GOODS.review_weekday
    live, moved = Live.open(), []
    while weekday(live.day) != 6:
        live.run(live.usual_day())
    for _ in range(2):
        before = live.learned
        live.run(live.usual_day())
        after = live.learned
        assert before is not None and after is not None
        assert not np.array_equal(before.level, after.level)
        moved.append(np.flatnonzero((before.pull != after.pull).any(axis=1)))
    assert moved[0].size == 0
    assert moved[1].size > 0
    assert set(GOODS.review_weekday[GOODS.category_of[moved[1]]]) == {1}


def test_a_night_is_quick() -> None:
    live, spent = Live.open(), []
    for _ in range(7):
        learned, books = live.learned, live.books
        assert learned is not None
        live.learned = None
        sales = live.run(live.usual_day())
        tries = []
        for _ in range(3):  # the quickest one: the others were waiting for the rest of the computer
            start = time.perf_counter()
            live.learned = after_night(learned, books, sales)
            tries.append(time.perf_counter() - start)
        spent.append(min(tries))
    assert np.mean(spent) < 0.1  # 40 ms on a laptop


def test_weeks_and_prices_are_counted_on() -> None:
    live = Live.open()
    first = live.learned
    assert first is not None
    product = int(np.flatnonzero(GOODS.category_of == 0)[0])
    shop = live.usual_day()
    shop.price_fils[product] += 25  # on the shelf from Monday to Sunday, the week of this category
    for _ in range(7):
        live.run(shop)
        shop = live.usual_day()
    now = live.learned
    assert now is not None
    assert now.weeks_seen == first.weeks_seen + 1
    assert (now.prices_seen[product] == first.prices_seen[product] + 1).all()
    others = np.setdiff1d(np.flatnonzero(GOODS.category_of == 0), product)
    assert np.array_equal(now.prices_seen[others], first.prices_seen[others])


def test_nine_in_ten_weeks_sell_what_their_range_says() -> None:
    """Three weeks of every product in every cluster, the shelves being full: the range was drawn on the evening before
    the week of the category began."""
    live, sold, full = Live.open(), np.zeros((J, K, 27)), np.zeros((J, K, 27), dtype=np.bool_)
    asked = []
    for step in range(27):
        learned, day, last = live.learned, live.day, live.books.days - 1
        assert learned is not None
        shop = live.old_manager.shop_day(day)
        mine = np.flatnonzero(GOODS.review_weekday[GOODS.category_of] == weekday(day))
        if mine.size and step <= 20:
            elsewhere = rivals(learned, live.books.rival_fils[:, :, last].astype(np.int64))
            seen, days = remembered(learned, live.books), np.arange(day, day + 7)
            people = buyers(learned, days, seen, elsewhere, place="cluster", draws=100)
            packs = people.units(shop.price_fils[:, stores_of()[:, 0]])
            low, high = nine_in_ten(with_luck(packs, learned)[:, mine])
            asked.append((step, mine, low, high))
        sales = live.run(shop)
        sold[:, :, step] = sales.units[:, stores_of()].sum(axis=2)
        full[:, :, step] = (sales.open_share[:, stores_of()] > 0.99).all(axis=2)
    held = [
        (
            (low <= sold[mine, :, step : step + 7].sum(axis=2))
            & (sold[mine, :, step : step + 7].sum(axis=2) <= high)
        )[full[mine, :, step : step + 7].all(axis=2)]
        for step, mine, low, high in asked
    ]
    assert np.concatenate(held).size > 1500
    assert 0.84 < np.concatenate(held).mean() < 0.96
