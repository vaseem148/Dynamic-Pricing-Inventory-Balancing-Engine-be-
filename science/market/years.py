"""Two years of the chain under its old price manager: the history from which everything is learned, the evening on
which a desk begins, and both as files."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from science.files import is_there, load, save
from science.market.day import Shop, open_shop
from science.market.manager import OldManager
from science.market.state import State
from science.market.truth import usual_units
from science.market.world import market
from science.types import (
    AGES,
    FIRST_DAY,
    HISTORY_DAYS,
    HISTORY_WEEKS,
    Books,
    C,
    G,
    History,
    Ints,
    J,
    K,
    R,
    ReducedLog,
    S,
    SalesDay,
    ShopDay,
)

BOOK_BEFORE = 56  # days before the first one that a desk still has in its books
BOOK_DAYS = 98  # columns of the books: fourteen weeks
LOG_DAYS = 63  # the lines about packs near their end go back nine weeks
NEAR_END = 3  # days left; reduced packs are written down whatever they have left


@dataclass(slots=True, eq=False)
class Evening:
    """The evening before the first day of a desk."""

    shop: Shop
    manager: OldManager
    books: Books


def empty_books(first: int) -> Books:
    fresh = market(1).shelf.fresh.size
    return Books(
        first=first,
        days=0,
        units=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
        reduced=np.zeros((fresh, S, BOOK_DAYS), dtype=np.int16),
        wasted=np.zeros((fresh, S, BOOK_DAYS), dtype=np.int16),
        price_fils=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
        open_permille=np.zeros((J, S, BOOK_DAYS), dtype=np.int16),
        visits=np.zeros((S, BOOK_DAYS), dtype=np.int32),
        cost_fils=np.zeros((J, BOOK_DAYS), dtype=np.int16),
        rival_fils=np.zeros((R, J, BOOK_DAYS), dtype=np.int16),
        price_since=np.full((J, S), first, dtype=np.int64),
    )


def write_day(books: Books, shop: ShopDay, sales: SalesDay) -> None:
    """One more day in the books. A full book loses its oldest week."""
    if books.days == BOOK_DAYS:
        for page in (books.units, books.reduced, books.wasted, books.price_fils, books.open_permille):
            page[:, :, :-7] = page[:, :, 7:]
        books.visits[:, :-7] = books.visits[:, 7:]
        books.cost_fils[:, :-7] = books.cost_fils[:, 7:]
        books.rival_fils[:, :, :-7] = books.rival_fils[:, :, 7:]
        books.first, books.days = books.first + 7, books.days - 7
    today = books.days
    if today and sales.day != books.next_day:
        raise ValueError(f"the books are open at day {books.next_day}, not {sales.day}")
    if today:
        changed = books.price_fils[:, :, today - 1] != shop.price_fils
        books.price_since[changed] = sales.day
    books.units[:, :, today] = sales.units
    fresh = market(1).shelf.fresh
    books.reduced[:, :, today] = sales.reduced[fresh]
    books.wasted[:, :, today] = sales.wasted[fresh]
    books.price_fils[:, :, today] = shop.price_fils
    books.open_permille[:, :, today] = np.rint(sales.open_share * 1000)
    books.visits[:, today] = sales.visits
    books.cost_fils[:, today] = sales.cost_fils
    books.rival_fils[:, :, today] = sales.rival_fils
    books.days += 1


class _Diary:
    """The notes of every single day of the two years."""

    def __init__(self) -> None:
        days = HISTORY_DAYS
        self.units = np.zeros((J, S, days), dtype=np.int32)
        self.reduced = np.zeros((market(1).shelf.fresh.size, S, days), dtype=np.int32)
        self.price = np.zeros((J, S, days), dtype=np.int32)
        self.open_share = np.zeros((J, S, days), dtype=np.float32)
        self.normal = np.zeros((J, K, days), dtype=np.int32)
        self.trial = np.zeros((J, K, days))
        self.offer = np.zeros((J, days), dtype=np.bool_)
        self.cost = np.zeros((J, days), dtype=np.int64)
        self.rival = np.zeros((R, J, days), dtype=np.int64)
        self.visits = np.zeros((S, days), dtype=np.int64)
        self.lines: list[Ints] = []


def _weekly(
    daily: NDArray[np.generic], category: Ints, first_day: Ints, last: bool = False
) -> NDArray[np.generic]:
    """Days to weeks: the last axis is days, the first one products or categories. The sum of the week, or its first
    day where every day of the week is the same."""
    weeks = np.empty((*daily.shape[:-1], HISTORY_WEEKS), dtype=daily.dtype)
    for number, start in enumerate(first_day):
        block = daily[category == number][..., start : start + 7 * HISTORY_WEEKS]
        block = block.reshape(*block.shape[:-1], HISTORY_WEEKS, 7)
        weeks[category == number] = block[..., 0] if last else block.sum(axis=-1)
    return weeks


def make(number: int) -> None:
    """Runs the two years of a market and keeps what came of them."""
    history, evening = two_years(number)
    save_history(number, history)
    save_evening(evening)


def two_years(number: int) -> tuple[History, Evening]:
    """Runs the whole history. Takes less than a minute."""
    world = market(number)
    goods, shop, manager = world.shelf, open_shop(world), OldManager(world)
    notes, books = _Diary(), empty_books(HISTORY_DAYS - BOOK_BEFORE)
    for day in range(HISTORY_DAYS):
        decided = manager.shop_day(day, varied=True)
        morning = shop.state.ages
        sales = shop.day(decided)
        notes.units[:, :, day] = sales.units
        notes.reduced[:, :, day] = sales.reduced[goods.fresh]
        notes.price[:, :, day] = decided.price_fils
        notes.open_share[:, :, day] = sales.open_share
        notes.normal[:, :, day] = manager.normal_fils
        notes.trial[:, :, day] = manager.trial_step
        notes.offer[:, day] = manager.on_offer(day)
        notes.cost[:, day] = sales.cost_fils
        notes.rival[:, :, day] = sales.rival_fils
        notes.visits[:, day] = sales.visits
        if day >= HISTORY_DAYS - LOG_DAYS and sales.sold_by_age is not None:
            near = (decided.markdown_percent > 0) | (np.arange(AGES) < NEAR_END)
            line = np.nonzero(near & (morning > 0))
            what = (
                goods.fresh[line[0]], line[1], np.full(line[0].size, day), line[2] + 1,
                decided.markdown_percent[line], morning[line], sales.sold_by_age[line],
            )  # fmt: skip
            notes.lines.append(np.stack(what))
        if day >= books.first:
            write_day(books, decided, sales)
    return _history(world.shelf.review_weekday, notes), Evening(
        shop, manager, _with_first_prices(books, notes)
    )


def _with_first_prices(books: Books, notes: _Diary) -> Books:
    """A price may be older than the book: when did it begin?"""
    today = notes.price[:, :, -1:]
    same = (notes.price == today)[:, :, ::-1]
    books.price_since = HISTORY_DAYS - np.where(same.all(axis=2), HISTORY_DAYS, (~same).argmax(axis=2))
    return books


def _history(review_weekday: Ints, notes: _Diary) -> History:
    goods = market(1).shelf
    offset = review_weekday - 1
    last_review = FIRST_DAY - (FIRST_DAY - offset) % 7
    first_day = last_review - 7 * HISTORY_WEEKS
    category, categories = goods.category_of, np.arange(C)

    group_units = np.zeros((G, S, HISTORY_DAYS), dtype=np.int64)
    np.add.at(group_units, goods.group_of, notes.units)
    category_units = np.zeros((C, S, HISTORY_DAYS), dtype=np.int64)
    np.add.at(category_units, goods.category_of_group, group_units)
    share = notes.units.sum(axis=(1, 2), dtype=np.int64) / category_units.sum(axis=(1, 2))[category]
    first_price = notes.price[:, :, :1]
    step = np.log(notes.price / first_price) * share[:, None, None]
    category_price = np.zeros((C, S, HISTORY_DAYS))
    np.add.at(category_price, category, step)

    def total(daily: NDArray[np.generic]) -> Ints:
        return np.asarray(_weekly(daily, category, first_day), dtype=np.int64)

    def start(daily: NDArray[np.generic]) -> NDArray[np.generic]:
        return _weekly(daily, category, first_day, last=True)

    rival_weeks = np.stack([total(one) for one in notes.rival])
    lines = np.concatenate(notes.lines, axis=1)
    return History(
        first_day=first_day,
        units=total(notes.units),
        reduced_units=np.asarray(_weekly(notes.reduced, category[goods.fresh], first_day), dtype=np.int64),
        price_fils=start(notes.price).astype(np.int64),
        normal_fils=start(notes.normal).astype(np.int64),
        offer=start(notes.offer).astype(np.bool_),
        trial=start(notes.trial).astype(np.float64),
        open_share=np.asarray(_weekly(notes.open_share.astype(np.float64), category, first_day)) / 7,
        cost_fils=np.rint(total(notes.cost) / 7).astype(np.int64),
        rival_fils=np.rint(rival_weeks / 7).astype(np.int64),
        visits=np.asarray(
            _weekly(np.repeat(notes.visits[None], C, axis=0), categories, first_day), dtype=np.int64
        ),
        group_units=group_units,
        category_units=category_units,
        category_price=category_price,
        visits_day=notes.visits,
        reduced=ReducedLog(*lines),
    )


# ---------------------------------------------------------------- files


def save_history(number: int, history: History) -> int:
    log = history.reduced
    return save(
        f"history_{number}",
        first_day=history.first_day.astype(np.int16),
        units=history.units.astype(np.int16),
        reduced_units=history.reduced_units.astype(np.int16),
        price_fils=history.price_fils[:, _one_store_each()].astype(np.int16),
        normal_fils=history.normal_fils.astype(np.int16),
        offer=history.offer,
        trial=np.rint(history.trial * 1e4).astype(np.int16),
        open_share=np.rint(history.open_share * 1000).astype(np.int16),
        cost_fils=history.cost_fils.astype(np.int16),
        rival_fils=history.rival_fils[:, market(number).shelf.known].astype(np.int16),
        visits=history.visits.astype(np.int16),
        group_units=history.group_units.astype(np.int16),
        category_price=np.rint(history.category_price * 1e4).astype(np.int16),
        visits_day=history.visits_day.astype(np.int16),
        log=np.stack(
            [log.product, log.store, log.day, log.days_left, log.percent_off, log.on_shelf, log.sold]
        ).astype(np.int16),
    )


def _one_store_each() -> Ints:
    """A store of each cluster: the old manager had one price for all of them."""
    cluster_of = market(1).shelf.cluster_of
    return np.array([np.flatnonzero(cluster_of == cluster)[0] for cluster in range(K)], dtype=np.int64)


def load_history(number: int) -> History:
    if not is_there(f"history_{number}"):
        make(number)
    goods, raw = market(1).shelf, load(f"history_{number}")
    whole = {key: value.astype(np.int64) for key, value in raw.items() if value.dtype != np.bool_}
    group_units = whole["group_units"]
    category_units = np.zeros((C, S, HISTORY_DAYS), dtype=np.int64)
    np.add.at(category_units, goods.category_of_group, group_units)
    rival_fils = np.zeros((R, J, HISTORY_WEEKS), dtype=np.int64)
    rival_fils[:, goods.known] = whole["rival_fils"]
    return History(
        first_day=whole["first_day"],
        units=whole["units"],
        reduced_units=whole["reduced_units"],
        price_fils=whole["price_fils"][:, goods.cluster_of],
        normal_fils=whole["normal_fils"],
        offer=raw["offer"].astype(np.bool_),
        trial=whole["trial"] / 1e4,
        open_share=whole["open_share"] / 1000,
        cost_fils=whole["cost_fils"],
        rival_fils=rival_fils,
        visits=whole["visits"],
        group_units=group_units,
        category_units=category_units,
        category_price=whole["category_price"] / 1e4,
        visits_day=whole["visits_day"],
        reduced=ReducedLog(*whole["log"]),
    )


def save_evening(evening: Evening) -> int:
    """The state is rounded on its way into the file: what people remember is kept as the mean of each store, which is
    what a desk begins with. Everybody begins with the same rounded state, so nothing depends on where it was made."""
    state, books, manager = evening.shop.state, evening.books, evening.manager
    goods = evening.shop.market.shelf
    first = np.concatenate([[0], np.cumsum(goods.households)[:-1]])
    seen = np.add.reduceat(state.seen.astype(np.int64), first, axis=0) / goods.households[:, None]
    image = np.add.reduceat(state.image.astype(np.float64), first) / goods.households
    kept = slice(0, books.days)
    cluster = _one_store_each()
    return save(
        f"evening_{evening.shop.market.number}",
        day=np.array(state.day),
        seen=np.rint(seen).astype(np.int16),
        image=np.rint(image * 65536).astype(np.int32),
        stock=state.stock.astype(np.int16),
        ages=state.ages.astype(np.int16),
        speed=np.rint(state.speed * 1024).astype(np.int32),
        rivals=np.rint(state.rivals * 65536).astype(np.int32),
        base=np.rint(manager.base * 65536).astype(np.int32),
        normal_fils=manager.normal_fils.astype(np.int32),
        shelf_fils=manager.shelf_fils.astype(np.int32),
        books_first=np.array(books.first),
        units=books.units[:, :, kept],
        reduced=books.reduced[:, :, kept],
        wasted=books.wasted[:, :, kept],
        price_fils=books.price_fils[:, cluster][:, :, kept],
        open_permille=books.open_permille[:, :, kept],
        visits=books.visits[:, kept],
        cost_fils=books.cost_fils[:, kept],
        rival_fils=books.rival_fils[:, goods.known][:, :, kept],
        price_since=books.price_since[:, cluster].astype(np.int16),
    )


def load_evening(number: int) -> Evening:
    raw = load(f"evening_{number}")
    world = market(number)
    goods = world.shelf
    state = State(
        day=int(raw["day"]),
        seen=raw["seen"].astype(np.int16)[world.store_of],
        image=(raw["image"].astype(np.float64) / 65536).astype(np.float32)[world.store_of],
        stock=raw["stock"].astype(np.int64),
        ages=raw["ages"].astype(np.int64),
        speed=raw["speed"].astype(np.float64) / 1024,
        rivals=raw["rivals"].astype(np.float64) / 65536,
    )
    manager = OldManager(world)
    manager.base = raw["base"].astype(np.float64) / 65536
    manager.normal_fils = raw["normal_fils"].astype(np.int64)
    manager.shelf_fils = raw["shelf_fils"].astype(np.int64)
    books = empty_books(int(raw["books_first"]))
    books.days = days = raw["units"].shape[2]
    books.units[:, :, :days] = raw["units"]
    books.reduced[:, :, :days] = raw["reduced"]
    books.wasted[:, :, :days] = raw["wasted"]
    books.price_fils[:, :, :days] = raw["price_fils"][:, goods.cluster_of]
    books.open_permille[:, :, :days] = raw["open_permille"]
    books.visits[:, :days] = raw["visits"]
    books.cost_fils[:, :days] = raw["cost_fils"]
    books.rival_fils[:, goods.known, :days] = raw["rival_fils"]
    books.price_since = raw["price_since"].astype(np.int64)[:, goods.cluster_of]
    return Evening(Shop(world, state, usual_units(world)), manager, books)
