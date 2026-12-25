"""What was worth telling about the last day and night. Never more than a handful of lines: the first page is no log."""

from datetime import date
from typing import Any

import numpy as np

from science.calendar import OCCASIONS
from science.catalogue.arrays import shelf
from science.live import Live
from science.types import C, SalesDay
from thaman.common.market_day import ONE_DAY
from thaman.desks.models import Desk, Label, News, PriceChange, Proposal

Item = dict[str, Any]
MOVED = 0.02  # a price or a cost that moved less than this is not worth a line


def of_the_day(desk: Desk, live: Live, sales: SalesDay | None, day: date) -> list[Item]:
    """The oldest first: the pages show them the other way round."""
    return [
        *_rivals(live),
        *_costs(live),
        *([] if sales is None else _waste(live, sales)),
        _closed(desk, day),
    ]


def of_the_morning(desk: Desk, live: Live, morning: date) -> list[Item]:
    found: list[Item] = []
    stock, _ = live.stock()
    empty = (stock == 0).sum(axis=1)
    if empty.sum():
        found.append({"code": "sold_out", "count": int(empty.sum()), "product_id": int(empty.argmax()) + 1})
    for one in OCCASIONS:
        if one.starts == morning:
            found.append({"code": "event_starts", "event": one.code})
        elif one.ends == morning - ONE_DAY:
            found.append({"code": "event_ends", "event": one.code})
    if live_now := PriceChange.objects.filter(desk=desk, starts=morning, state="on_shelf").count():
        found.append({"code": "prices_live", "count": live_now})
    silent = list(
        Label.objects.filter(desk=desk, since=morning, answers_on_try=None).values_list("store_id", flat=True)
    )
    if silent:
        only = silent[0] if len(set(silent)) == 1 else None
        found.append({"code": "labels_silent", "count": len(silent), "store_id": only})
    worth = list(Proposal.objects.filter(desk=desk, state="open").values_list("gain_fils", flat=True))
    if worth:
        found.append({"code": "proposals_ready", "count": len(worth), "fils": sum(worth)})
    return found


def write(desk: Desk, day: date, items: list[Item]) -> None:
    News.objects.bulk_create([News(desk=desk, day=day, **item) for item in items])


def _closed(desk: Desk, day: date) -> Item:
    from thaman.desks.opening import days_of

    rows = days_of(desk).filter(day__in=[day, day - 7 * ONE_DAY])
    profit = {row.day: sum(row.profit_fils) for row in rows}
    before = profit.get(day - 7 * ONE_DAY)
    percent = None if not before else round(100 * (profit[day] / before - 1), 1)
    return {"code": "day_closed", "fils": profit[day], "percent": percent}


def _waste(live: Live, sales: SalesDay) -> list[Item]:
    """Only a bad day is news: half as much again as on the days before."""
    goods, books = shelf(), live.books
    cost = sales.cost_fils[goods.fresh][:, None]
    before = books.wasted[:, :, max(books.days - 15, 0) : books.days - 1]
    if before.shape[2] < 7:
        return []
    usual = float((before * cost[:, :, None]).sum() / before.shape[2])
    today = (sales.wasted[goods.fresh] * cost).sum(axis=1)
    if today.sum() < 1.5 * usual:
        return []
    by_category = np.bincount(goods.category_of[goods.fresh], weights=today, minlength=C)
    return [{"code": "waste", "fils": int(today.sum()), "category_id": int(by_category.argmax()) + 1}]


def _rivals(live: Live) -> list[Item]:
    books = live.books
    if books.days < 2:
        return []
    now, before = (books.rival_fils[:, :, books.days - back].astype(np.float64) for back in (1, 2))
    seen = (now > 0) & (before > 0)
    step = np.where(seen, now / np.where(seen, before, 1) - 1, 0)
    rival, product = np.unravel_index(int(np.abs(step).argmax()), step.shape)
    if abs(step[rival, product]) < MOVED:
        return []
    percent = round(100 * float(step[rival, product]), 1)
    return [
        {
            "code": "rival_moved",
            "rival_id": int(rival) + 1,
            "product_id": int(product) + 1,
            "percent": percent,
        }
    ]


def _costs(live: Live) -> list[Item]:
    books, category = live.books, shelf().category_of
    if books.days < 2:
        return []
    now, before = (books.cost_fils[:, books.days - back].astype(np.float64) for back in (1, 2))
    step = np.bincount(category, weights=now / before - 1, minlength=C) / np.bincount(category, minlength=C)
    most = int(np.abs(step).argmax())
    if abs(step[most]) < MOVED:
        return []
    return [{"code": "cost_moved", "category_id": most + 1, "percent": round(100 * float(step[most]), 1)}]
