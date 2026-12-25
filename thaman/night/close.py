"""The night of a desk: the day goes through the market, its decisions are carried out, and the next morning is made.

The doors were closed before (`end_day`), so nothing of the desk changes while this runs. The day is shopped outside of
a transaction, and everything that comes of it is written in one: a worker that dies in the middle has done nothing. If
two workers do the same night, the second one finds the next morning there and throws its work away. The same decisions
give the same night, because every dice of the market is fixed by the day."""

from datetime import date, timedelta
from time import perf_counter
from uuid import UUID

import numpy as np
import structlog
from django.db import transaction
from django.db.models import Q

from science.figures import store_figures
from science.live import Live
from science.types import Ints, SalesDay, ShopDay
from thaman.common.clock import now
from thaman.common.market_day import LAST_DAY, ONE_DAY
from thaman.contract.desk import Topic
from thaman.desk import log
from thaman.desk import night as decisions
from thaman.desks import clock
from thaman.desks.models import Desk, Label, Markdown, News, ProductNow, Proposal
from thaman.desks.models import SalesDay as SalesRow
from thaman.desks.models import ShopDay as ShopRow
from thaman.night import labels, memory, news
from thaman.night.pack import pack
from thaman.night.products import write_products
from thaman.stream.tell import tell_changed, tell_clock

trace = structlog.get_logger()

KEPT = timedelta(days=7)  # decided proposals, with everything that their page shows
NEW_IN_THE_MORNING: tuple[Topic, ...] = (
    "today",
    "products",
    "proposals",
    "changes",
    "labels",
    "markdowns",
    "balance",
    "experiments",
)


def close(desk_id: UUID, day: date) -> None:
    started = perf_counter()
    desk = Desk.objects.filter(pk=desk_id, day=day, closing=True).first()
    if desk is None:
        return  # thrown away in the meantime, or done already
    live = memory.take(desk)
    shop = what_was_decided(desk, live)
    sales = live.run(shop)
    shopped = perf_counter()
    with transaction.atomic():
        desk = Desk.objects.select_for_update().filter(pk=desk_id, day=day, closing=True).first()
        if desk is None:
            return
        _throw_away(desk, day)
        _write_day(desk, live, shop, sales)
        if day < LAST_DAY:
            make_morning(desk, live, day + ONE_DAY)
        _open_doors(desk, day + ONE_DAY)
    memory.give_back(desk_id, live)
    trace.info(
        "night",
        desk=str(desk_id),
        day=day.isoformat(),
        shopping_ms=round(1000 * (shopped - started)),
        ms=round(1000 * (perf_counter() - started)),
    )


def shelf_prices(desk: Desk) -> Ints:
    """J x S: what the labels should show today."""
    rows = ProductNow.objects.filter(desk=desk).order_by("product_id")
    return np.array(list(rows.values_list("store_prices_fils", flat=True)), dtype=np.int64)


def what_was_decided(desk: Desk, live: Live) -> ShopDay:
    """The day as the shop had it: the prices of the tills, the stickers on old packs, and the lorries of its night."""
    prices = shelf_prices(desk)
    for label in Label.objects.filter(desk=desk):
        prices[label.product_id - 1, label.store_id - 1] = label.till_fils
    return ShopDay(
        price_fils=prices,
        markdown_percent=decisions.markdowns_for(desk, desk.day),
        moves=decisions.moves_for(desk, desk.day),
    )


def _write_day(desk: Desk, live: Live, shop: ShopDay, sales: SalesDay) -> None:
    """The books of the day that is over."""
    ShopRow.objects.create(desk=desk, day=desk.day, **pack(shop))
    SalesRow.objects.create(desk=desk, day=desk.day, **sales_columns(shop.price_fils, sales))
    # What the decisions made of it comes first: it reads what the day left behind.
    items = decisions.day_is_over(desk, desk.day, live, sales)
    news.write(desk, desk.day, [*items, *news.of_the_day(desk, live, sales, desk.day)])
    log.write(desk, None, "day_closed", fils=int(store_figures(sales).profit_fils.sum()))


def sales_columns(price_fils: Ints, sales: SalesDay) -> dict[str, list[int] | list[float]]:
    figures = store_figures(sales)
    return {
        "sales_fils": figures.sales_fils.tolist(),
        "profit_fils": figures.profit_fils.tolist(),
        "units": figures.units.tolist(),
        "visits": figures.visits.tolist(),
        "wasted_fils": figures.wasted_fils.tolist(),
        "empty_percent": figures.empty_percent.tolist(),
        "product_units": sales.units.sum(axis=1).tolist(),
        "product_fils": (sales.units * price_fils).sum(axis=1).tolist(),
        "product_cost_fils": sales.cost_fils.tolist(),
    }


def make_morning(desk: Desk, live: Live, morning: date) -> None:
    """New prices go to the labels, the lists get their numbers, and the next decisions are prepared."""
    old = shelf_prices(desk)
    prices = old.copy()
    for (product_id, store_id), price in decisions.goes_on_the_shelf(desk, morning).items():
        prices[product_id - 1, store_id - 1] = price
    labels.tidy_up(desk)
    labels.send(desk, morning, old, prices)
    write_products(desk, live, prices, morning)
    decisions.prepare(desk, morning, live, prices)
    news.write(desk, morning, news.of_the_morning(desk, live, morning))


def _throw_away(desk: Desk, day: date) -> None:
    """What nobody looks at any more. With all their reasons, the plans and proposals of a desk would fill a small
    database in a few weeks of the market. Plans that end in this night stay for a day, so that whoever decides about
    one a moment too late is told so."""
    Markdown.objects.filter(Q(state="over") | Q(last_day__lt=day), desk=desk).delete()
    Proposal.objects.filter(desk=desk, starts__lt=day - KEPT).exclude(state="open").delete()
    News.objects.filter(desk=desk, day__lt=day - 3 * KEPT).delete()


def _open_doors(desk: Desk, morning: date) -> None:
    moment = now()
    over = morning > LAST_DAY
    desk.day, desk.closing, desk.seconds_before = morning, False, 0
    desk.playing = desk.playing and not over
    desk.day_started_at = moment if desk.playing else None
    desk.save()
    tell_changed(desk.pk, *NEW_IN_THE_MORNING)
    tell_clock(desk.pk, clock.clock_of(desk, moment))
