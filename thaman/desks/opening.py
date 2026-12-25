"""New desks. The first evening is worked out once, on a desk that nobody visits (the template); a new desk is a copy of
its rows, made inside the database in one transaction."""

from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4

from django.db import connection, models, transaction

from thaman.common.clock import now
from thaman.common.problems import Problem
from thaman.desks.models import (
    Balance,
    Desk,
    Experiment,
    ExperimentDay,
    FirstStart,
    Label,
    Log,
    Lorry,
    Markdown,
    News,
    PriceChange,
    ProductNow,
    Proposal,
    SalesDay,
    Session,
    StockCase,
    Ticket,
    Used,
)
from thaman.env import get_env
from thaman.stream.tell import tell_gone

MOST_DESKS = 60  # about 5 MB each: a small free database has room for them
KEPT_FOR = timedelta(days=2)  # after the last look
_ONE_AT_A_TIME = 7_402_001  # advisory lock: whoever counts the desks counts alone

# What a new desk begins with. The days before it are read from the template (`days_of`), they are the same for all.
COPIED: tuple[type[models.Model], ...] = (
    ProductNow,
    Proposal,
    Experiment,
    PriceChange,
    Label,
    Markdown,
    Lorry,
    StockCase,
    Balance,
    News,
    Log,
)


def _columns(model: type[models.Model]) -> list[str]:
    """Every column that is copied as it is: all but the number of the row and the desk."""
    names = [field.column for field in model._meta.concrete_fields]
    return [name for name in names if name is not None and name not in {"id", "desk_id"}]


def copy_rows(first: Desk, target: UUID) -> None:
    # Rows that point to other rows of the desk find the copy of that row by what makes it unique.
    points_to = {
        "proposal_id": "SELECT c.id FROM proposal o JOIN proposal c USING (product_id, cluster_id, starts)"
        " WHERE o.id = t.proposal_id AND c.desk_id = %(target)s",
        "experiment_id": "SELECT c.id FROM experiment o JOIN experiment c USING (product_id, starts)"
        " WHERE o.id = t.experiment_id AND c.desk_id = %(target)s",
        "change_id": "SELECT c.id FROM price_change o JOIN price_change c USING (product_id, cluster_id, starts)"
        " WHERE o.id = t.change_id AND c.desk_id = %(target)s AND o.state = c.state",
        "takes_back_id": "NULL::bigint",  # found below, when all changes are there
        # The days before the visit took as long as days take, so the staff decided some minutes ago.
        "at": "%(moment)s - (%(day)s - t.market_day) * %(day_length)s",
    }
    values: dict[str, Any] = {
        "source": first.pk,
        "target": target,
        "moment": now(),
        "day": first.day,
        "day_length": timedelta(seconds=get_env().seconds_per_day),
    }
    with connection.cursor() as cursor:
        for model in COPIED:
            table, columns = model._meta.db_table, _columns(model)
            chosen = [f"({points_to[name]})" if name in points_to else f't."{name}"' for name in columns]
            order = "" if model in {ProductNow, Balance} else " ORDER BY t.id"
            cursor.execute(
                f'INSERT INTO "{table}" (desk_id, {", ".join(f'"{name}"' for name in columns)})'  # noqa: S608
                f' SELECT %(target)s, {", ".join(chosen)} FROM "{table}" t WHERE t.desk_id = %(source)s{order}',
                values,
            )
        cursor.execute(
            "UPDATE price_change c SET takes_back_id = b.id FROM price_change o"
            " JOIN price_change u ON u.id = o.takes_back_id"
            " JOIN price_change b ON b.desk_id = %(target)s AND b.state = u.state"
            " AND (b.product_id, b.cluster_id, b.starts) = (u.product_id, u.cluster_id, u.starts)"
            " WHERE o.desk_id = %(source)s AND c.desk_id = %(target)s AND c.state = o.state"
            " AND (c.product_id, c.cluster_id, c.starts) = (o.product_id, o.cluster_id, o.starts)",
            values,
        )
        columns = [name for name in _columns(ExperimentDay) if name != "experiment_id"]
        cursor.execute(
            f"INSERT INTO experiment_day (experiment_id, {', '.join(columns)})"  # noqa: S608
            f" SELECT c.id, {', '.join(f'd.{name}' for name in columns)}"
            " FROM experiment_day d JOIN experiment o ON o.id = d.experiment_id"
            " JOIN experiment c ON c.desk_id = %(target)s AND (c.product_id, c.starts) = (o.product_id, o.starts)"
            " WHERE o.desk_id = %(source)s",
            values,
        )


def template() -> Desk:
    """The first evening. While the first start is still filling the tables there is none."""
    ready = FirstStart.objects.filter(done_at__isnull=False).exists()
    desk = Desk.objects.filter(template=True).first() if ready else None
    if desk is None:
        raise Problem(503, "warming_up", "The market is being set up. Try again in a moment.", retry_after=3)
    return desk


def open_desk() -> Desk:
    """A copy of the first evening, with the clock running. If there are too many desks, those go that nobody has
    looked at for the longest time."""
    with transaction.atomic():
        first = template()
        moment = now()
        desk = Desk.objects.create(
            id=uuid4(),
            market=first.market,
            day=first.day,
            rules=first.rules,
            labels_changed=first.labels_changed,
            labels_at_once=first.labels_at_once,
            day_started_at=moment,
            seen_at=moment,
            created_at=moment,
        )
        copy_rows(first, desk.pk)
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", [_ONE_AT_A_TIME])
        others = Desk.objects.filter(template=False).exclude(pk=desk.pk).order_by("-seen_at", "id")
        too_many = list(others.values_list("pk", flat=True)[MOST_DESKS - 1 :])
        remove(too_many)
    return desk


def remove(desk_ids: list[UUID]) -> None:
    """The rows of a desk go with it; whoever is looking at it is told to go. A desk in which something happens at this
    moment stays until the next time: two that wait for the desk of the other would wait for ever."""
    if not desk_ids:
        return
    unused = Desk.objects.select_for_update(skip_locked=True).filter(pk__in=desk_ids, template=False)
    gone = list(unused.values_list("pk", flat=True))
    Desk.objects.filter(pk__in=gone).delete()
    for desk_id in gone:
        tell_gone(desk_id)


def days_of(desk: Desk) -> "models.QuerySet[SalesDay]":
    """The days of a desk, and those before its beginning, which belong to the template. The newest first."""
    return SalesDay.objects.filter(
        models.Q(desk=desk) | models.Q(desk__template=True, day__lt=_begins())
    ).order_by("-day")


def _begins() -> "models.Subquery":
    return models.Subquery(Desk.objects.filter(template=True).values("day")[:1])


def tidy() -> int:
    """Desks that nobody looked at for two days, sessions and tickets that ended, old counts."""
    moment = now()
    old = list(
        Desk.objects.filter(template=False, seen_at__lt=moment - KEPT_FOR).values_list("pk", flat=True)[:50]
    )
    with transaction.atomic():
        remove(old)
        Session.objects.filter(expires_at__lt=moment).delete()
        Ticket.objects.filter(expires_at__lt=moment).delete()
        Used.objects.filter(began__lt=moment - timedelta(days=2)).delete()
    return len(old)
