"""The first page: how yesterday went, what waits for a decision, what comes, what happened."""

from collections.abc import Callable
from datetime import date

from django.db.models import Count, Q, Sum

from thaman.common.clock import now
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.common.prepared import prepared
from thaman.contract.today import (
    AgainstOldRule,
    DayAgainstOldRule,
    DayFigures,
    NewsItem,
    TodayPage,
    ToDoItem,
)
from thaman.desks.events import soon
from thaman.desks.labels import state_of, tries_so_far
from thaman.desks.models import Desk, Experiment, Label, Lorry, Markdown, News, Proposal, SalesDay
from thaman.desks.opening import days_of
from thaman.desks.visits import Visit

LOOK_BACK = 28
NEWS = 20


def page(visit: Visit) -> TodayPage:
    """A store manager sees the figures of the own store, everybody else those of the chain."""
    desk, store_id = visit.desk, visit.store_id
    rows = {
        row.day: row
        for row in days_of(desk)
        .filter(day__gte=FIRST_DAY - LOOK_BACK * ONE_DAY)
        .defer("product_units", "product_fils", "product_cost_fils")
    }
    last = desk.day - ONE_DAY
    return TodayPage(
        yesterday=_figures(rows[last], store_id),
        week_before=_figures(rows[last - 7 * ONE_DAY], store_id),
        last_days=[_figures(rows[last - back * ONE_DAY], store_id) for back in reversed(range(LOOK_BACK))],
        against_old_rule=_against_old_rule(rows, last, store_id),
        to_do=_to_do(desk, store_id),
        events=soon(desk.day),
        news=_news(desk, store_id),
    )


def _of(store_id: int | None) -> Callable[[list[int]], int]:
    return sum if store_id is None else lambda by_store: by_store[store_id - 1]


def _figures(row: SalesDay, store_id: int | None) -> DayFigures:
    of, empty = _of(store_id), row.empty_percent
    return DayFigures(
        day=row.day,
        sales_fils=of(row.sales_fils),
        profit_fils=of(row.profit_fils),
        units=of(row.units),
        visits=of(row.visits),
        wasted_fils=of(row.wasted_fils),
        empty_shelf_percent=round(sum(empty) / len(empty) if store_id is None else empty[store_id - 1], 2),
    )


def _against_old_rule(rows: dict[date, SalesDay], last: date, store_id: int | None) -> AgainstOldRule:
    """Since Thaman began. The old rule has met the same shoppers on the same days, when the files were prepared."""
    of, told = _of(store_id), prepared("old_rule")
    by_day = dict(zip(map(date.fromisoformat, told["days"]), told["profit_fils"], strict=True))
    days = [
        DayAgainstOldRule(day=day, ours_fils=of(rows[day].profit_fils), old_rule_fils=of(by_day[day]))
        for day in sorted(by_day)
        if day <= last
    ]
    ours, old = sum(day.ours_fils for day in days), sum(day.old_rule_fils for day in days)
    return AgainstOldRule(
        days=days, gain_fils=ours - old, gain_percent=round(100 * (ours / old - 1), 1) if old > 0 else 0.0
    )


def _to_do(desk: Desk, store_id: int | None) -> list[ToDoItem]:
    """What waits for a person. A store manager has nothing to do with prices and experiments."""
    here = Q() if store_id is None else Q(store_id=store_id)
    plans = Markdown.objects.filter(here, desk=desk, state="open").aggregate(
        count=Count("pk"), worth=Sum("gain_over_nothing_fils")
    )
    lorries = Lorry.objects.filter(desk=desk, state="open")
    if store_id is not None:
        lorries = lorries.filter(Q(from_store_id=store_id) | Q(to_store_id=store_id))
    leaving = lorries.aggregate(count=Count("pk"), worth=Sum("gain_fils"))
    at = now()
    silent = sum(
        state_of(label, tries_so_far(label, desk, at)) == "silent"
        for label in Label.objects.filter(here, desk=desk)
    )
    found = [
        ToDoItem(kind="markdowns", count=plans["count"], worth_fils=plans["worth"] or 0),
        ToDoItem(kind="lorries", count=leaving["count"], worth_fils=leaving["worth"] or 0),
        ToDoItem(kind="silent_labels", count=silent, worth_fils=None),
    ]
    if store_id is None:
        prices = Proposal.objects.filter(desk=desk, state="open").aggregate(
            count=Count("pk"), worth=Sum("gain_fils")
        )
        ready = Experiment.objects.filter(
            ~Q(verdict="too_early") | Q(state="finished"), desk=desk, adopted=None
        )
        found.insert(0, ToDoItem(kind="proposals", count=prices["count"], worth_fils=prices["worth"] or 0))
        found.append(ToDoItem(kind="experiments", count=ready.count(), worth_fils=None))
    return found


def _news(desk: Desk, store_id: int | None) -> list[NewsItem]:
    lines = News.objects.filter(desk=desk)
    if store_id is not None:
        lines = lines.filter(Q(store_id=None) | Q(store_id=store_id))
    return [
        NewsItem.model_validate(
            {
                "id": line.pk,
                "code": line.code,
                "day": line.day,
                "count": line.count,
                "percent": line.percent,
                "fils": line.fils,
                "product_id": line.product_id,
                "category_id": line.category_id,
                "store_id": line.store_id,
                "rival_id": line.rival_id,
                "experiment_id": line.experiment_id,
                "event": line.event,
            }
        )
        for line in lines.order_by("-pk")[:NEWS]
    ]
