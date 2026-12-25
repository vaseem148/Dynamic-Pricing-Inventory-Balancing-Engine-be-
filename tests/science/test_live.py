import time
from dataclasses import fields, is_dataclass

import numpy as np

from science.calendar import weekday
from science.catalogue.arrays import shelf
from science.live import Live, history
from science.market.manager import OldManager, week_of
from science.market.world import market
from science.old_rule import usual_days
from science.types import AGES, FIRST_DAY, HISTORY_DAYS, HISTORY_WEEKS, C, J, K, S, ShopDay

GOODS = shelf()


def test_the_same_decisions_give_the_same_days_again_to_the_last_loaf() -> None:
    live = Live.open()
    decided = []
    for step in range(6):
        usual = live.usual_day()
        price = usual.price_fils.copy()
        price[step * 7 : step * 7 + 5] += 25
        percent = usual.markdown_percent.copy()
        percent[:, step, :2] = 30
        decided.append(ShopDay(price, percent))
        live.run(decided[-1])
    again = Live.replay(decided)
    assert again.day == live.day == FIRST_DAY + 6
    assert again.sales is not None
    assert live.sales is not None
    for name in (
        "units",
        "taken_fils",
        "wasted",
        "stock",
        "fresh_stock",
        "open_share",
        "visits",
        "rival_fils",
    ):
        assert np.array_equal(getattr(again.sales, name), getattr(live.sales, name)), name
    assert np.array_equal(again.books.units, live.books.units)


def test_a_desk_opens_quickly_and_a_day_is_short() -> None:
    Live.open()  # the market itself is made once for all desks
    start = time.perf_counter()
    live = Live.open()
    opened = time.perf_counter() - start
    for _ in range(5):
        live.run(live.usual_day())
    assert opened < 1.5
    assert (time.perf_counter() - start - opened) / 5 < 0.5  # 45 ms on a laptop; a busy computer gets time


def bytes_of(thing: object) -> int:
    if isinstance(thing, np.ndarray):
        return int(thing.nbytes)
    return sum(bytes_of(getattr(thing, part.name)) for part in fields(thing)) if is_dataclass(thing) else 0


def test_many_desks_fit_into_a_small_server() -> None:
    live = Live.open()
    live.run(live.usual_day())
    assert bytes_of(market(1)) < 40_000_000  # once for all desks
    of_the_desk = (live.stock(), live.books, live.sales, live._shop.state)
    assert sum(bytes_of(part) for part in of_the_desk) < 10_000_000


def test_the_first_evening() -> None:
    live = Live.open()
    stock, ages = live.stock()
    assert live.day == FIRST_DAY
    assert weekday(live.day) == 1
    assert live.books.next_day == FIRST_DAY
    assert live.books.days == 56
    assert (stock >= 0).all()
    assert (ages.sum(axis=2) == stock[GOODS.fresh]).all()
    usual = live.usual_day()
    assert usual.price_fils.shape == (J, S)
    assert not usual.markdown_percent.any()
    assert usual.markdown_percent.shape == (GOODS.fresh.size, S, AGES)
    assert (live.books.price_since <= FIRST_DAY - 1).all()
    assert live.books.price_since.min() < FIRST_DAY - 100


def test_the_books_keep_the_last_weeks_and_forget_the_oldest_one() -> None:
    live = Live.open()
    for _ in range(70):
        sales = live.run(live.usual_day())
    books = live.books
    assert books.days <= books.units.shape[2]
    assert books.next_day == FIRST_DAY + 70
    assert books.first % 7 == 0
    today = books.columns(FIRST_DAY + 69, FIRST_DAY + 69)
    assert np.array_equal(books.units[:, :, today][:, :, 0], sales.units)
    assert books.columns(0, FIRST_DAY - 1).start == 0


def test_the_weeks_of_the_history_are_the_days_of_the_shop() -> None:
    past = history()
    assert past.units.shape == (J, S, HISTORY_WEEKS)
    assert past.price_fils.shape == (J, S, HISTORY_WEEKS)
    assert (past.first_day % 7 == GOODS.review_weekday - 1).all()
    assert (past.first_day >= 0).all()
    ends = past.first_day + 7 * HISTORY_WEEKS
    assert (ends <= HISTORY_DAYS).all()
    assert (ends > HISTORY_DAYS - 7).all()
    for category in range(C):
        days = slice(past.first_day[category], ends[category])
        weeks = past.units[GOODS.category_of == category].sum(axis=0)
        assert np.array_equal(weeks.sum(axis=1), past.category_units[category][:, days].sum(axis=1))
        assert np.array_equal(past.visits[category].sum(axis=1), past.visits_day[:, days].sum(axis=1))


def test_the_trials_of_the_old_manager_are_there_to_learn_from() -> None:
    past = history()
    tried = past.trial != 0
    assert 0.01 < tried.mean() < 0.08
    assert np.abs(past.trial).max() < 0.2
    assert abs(past.trial[tried].mean()) < 0.02, "as many up as down"
    changes = (np.diff(past.normal_fils, axis=2) != 0).sum(axis=2)
    assert (changes > 5).all(), "every price has moved in two years"
    seen = [len(np.unique(past.price_fils[product, 0])) for product in range(J)]
    assert np.median(seen) >= 8


def test_the_last_weeks_have_lines_about_reduced_packs() -> None:
    log = history().reduced
    assert log.sold.size > 20_000
    assert (log.sold <= log.on_shelf).all()
    assert (log.on_shelf > 0).all()
    assert set(np.unique(log.percent_off)) == {0, 20, 30, 40, 50}
    assert log.day.max() == HISTORY_DAYS - 1
    assert (log.days_left >= 1).all()


def test_the_old_manager_looks_at_a_price_only_on_its_day_and_leaves_the_shop_tidy() -> None:
    manager = OldManager(market(1))
    before = manager.prices(0)
    changed_on: dict[int, set[int]] = {category: set() for category in range(C)}
    for day in range(1, FIRST_DAY + 1):
        now = manager.prices(day)
        for product in np.flatnonzero((now != before).any(axis=1)):
            changed_on[int(GOODS.category_of[product])].add(day % 7 + 1)
        before = now
    assert {category: list(days) for category, days in changed_on.items()} == {
        category: [int(GOODS.review_weekday[category])] for category in range(C)
    }
    assert not manager.on_offer(FIRST_DAY).any()
    assert np.array_equal(manager.shelf_fils, manager.normal_fils)
    assert manager.normal_fils.shape == (J, K)
    assert week_of(GOODS.review_weekday, FIRST_DAY).tolist() == [105, 105] + [104] * 10


def test_thirty_percent_off_in_the_last_days_but_never_for_a_pack_that_came_today() -> None:
    assert usual_days(np.array([2, 3, 5, 7, 14])).tolist() == [1, 1, 1, 2, 3]
    manager = OldManager(market(1))
    percent = manager.markdowns(FIRST_DAY, varied=False)
    varied = manager.markdowns(FIRST_DAY - 100, varied=True)
    for row, days in enumerate(GOODS.life):
        assert not percent[row, :, days - 1 :].any()
        assert not varied[row, :, days - 1 :].any()
        assert set(np.unique(percent[row, :, 0])) == {30}
    assert set(np.unique(varied[:, :, 0])) == {0, 20, 30, 40, 50}
