"""The first start, in the worker: two years of every product, the last weeks of the old price manager, and the two
weeks in which the made-up staff have worked with Thaman. What comes out is the morning on which every visit begins: a
desk that nobody visits (the template), of which every new desk is a copy."""

from time import perf_counter

import numpy as np
import structlog
from django.db import transaction

from science.catalogue.arrays import shelf
from science.live import Live, history
from science.money import reduced_price
from science.types import J, S, SalesDay
from thaman.common.clock import now
from thaman.common.market_day import FIRST_DAY, ONE_DAY, WARM_DAYS, date_of
from thaman.desk import night as decisions
from thaman.desks.models import Desk, FirstStart, Markdown, ProductWeek
from thaman.desks.models import SalesDay as SalesRow
from thaman.desks.usual import USUAL_RULES
from thaman.night import memory, news, staff
from thaman.night.close import close, sales_columns
from thaman.night.products import write_products

trace = structlog.get_logger()

DAYS_BEFORE = 42  # of the old price manager: the first page looks back four weeks, and a week more to compare


def build() -> None:
    if FirstStart.objects.filter(id=1, done_at__isnull=False).exists():
        return
    started = perf_counter()
    _nothing_half_done()
    _progress(1)
    two_years()
    _progress(3)
    desk = open_shop()
    for number in range(WARM_DAYS):
        staff.work(desk)
        Desk.objects.filter(pk=desk.pk).update(closing=True)
        close(desk.pk, desk.day)
        desk.refresh_from_db()
        _progress(5 + 94 * (number + 1) // WARM_DAYS)
    staff.prepare(desk)
    Markdown.objects.filter(desk=desk, state="over").delete()  # every new desk would get a copy of them
    memory.keep_as_first(desk.pk)
    FirstStart.objects.filter(id=1).update(percent=100, done_at=now())
    trace.info("first_start_done", seconds=round(perf_counter() - started, 1))


def _nothing_half_done() -> None:
    """A first start that was interrupted begins again."""
    memory.forget()
    Desk.objects.filter(template=True).delete()
    ProductWeek.objects.all().delete()


def _progress(percent: int) -> None:
    FirstStart.objects.filter(id=1).update(percent=percent)


def two_years() -> None:
    """One row for each product, with the packs of all stores and the mean of the prices on the shelf that they were
    bought from."""
    past, category = history(), shelf().category_of
    units = past.units.sum(axis=1)
    price = np.where(
        units > 0,
        (past.price_fils * past.units).sum(axis=1) / np.maximum(units, 1),
        past.price_fils.mean(axis=1),
    )
    price = np.rint(price).astype(np.int64)
    ProductWeek.objects.bulk_create(
        ProductWeek(
            product_id=product + 1,
            first_day=date_of(int(past.first_day[category[product]])),
            units=units[product].tolist(),
            price_fils=price[product].tolist(),
            cost_fils=past.cost_fils[product].tolist(),
            offer=past.offer[product].tolist(),
        )
        for product in range(J)
    )


def open_shop(market: int = 1) -> Desk:
    """The template on Monday 18 January: the old manager's prices are on the shelf, and the first proposals wait."""
    live = memory.open_live(market)
    with transaction.atomic():
        desk = Desk.objects.create(
            template=True,
            market=market,
            day=FIRST_DAY,
            playing=False,
            rules=USUAL_RULES.model_dump(mode="json"),
        )
        SalesRow.objects.bulk_create(
            SalesRow(desk=desk, day=date_of(sales.day), **sales_columns(prices, sales))
            for prices, sales in _days_before(live)
        )
        prices = live.usual_day().price_fils
        write_products(desk, live, prices, FIRST_DAY)
        decisions.prepare(desk, FIRST_DAY, live, prices)
        news.write(desk, FIRST_DAY - ONE_DAY, news.of_the_day(desk, live, None, FIRST_DAY - ONE_DAY))
        news.write(desk, FIRST_DAY, news.of_the_morning(desk, live, FIRST_DAY))
    memory.give_back(desk.pk, live)
    return desk


def _days_before(live: Live) -> "list[tuple[np.ndarray, SalesDay]]":
    """The last days of the old manager out of the books: the money in the tills follows from the packs, the prices and
    his markdowns."""
    books, goods, found = live.books, shelf(), []
    for column in range(max(books.days - DAYS_BEFORE, 0), books.days):
        day = books.first + column
        prices = books.price_fils[:, :, column].astype(np.int64)
        units = books.units[:, :, column].astype(np.int64)
        reduced, wasted = np.zeros((J, S), dtype=np.int64), np.zeros((J, S), dtype=np.int64)
        reduced[goods.fresh] = books.reduced[:, :, column]
        wasted[goods.fresh] = books.wasted[:, :, column]
        percent = np.zeros((J, S), dtype=np.int64)
        percent[goods.fresh] = live.old_manager.markdowns(day, varied=True).max(axis=2)
        found.append(
            (
                prices,
                SalesDay(
                    day=day,
                    units=units,
                    reduced=reduced,
                    taken_fils=(units - reduced) * prices + reduced * reduced_price(prices, percent),
                    wasted=wasted,
                    open_share=books.open_permille[:, :, column] / 1000,
                    visits=books.visits[:, column].astype(np.int64),
                    cost_fils=books.cost_fils[:, column].astype(np.int64),
                    delivered=np.zeros((J, S), dtype=np.int64),
                    stock=np.zeros((J, S), dtype=np.int64),
                    fresh_stock=np.zeros((goods.fresh.size, S, 0), dtype=np.int64),
                    next_delivery=np.zeros((J, S), dtype=np.int64),
                    rival_fils=books.rival_fils[:, :, column].astype(np.int64),
                ),
            )
        )
    return found
