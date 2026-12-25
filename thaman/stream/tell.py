"""Tells the browsers of a desk that something is new. Goes through PostgreSQL, because the worker is another process,
and arrives when the transaction is committed: nobody hears of something that did not happen."""

import json
from uuid import UUID

from django.db import connection

from thaman.contract.desk import Clock, Topic

CHANNEL = "thaman"


def _tell(desk_id: UUID, event: str, **values: object) -> None:
    message = json.dumps({"desk": str(desk_id), "event": event, **values}, separators=(",", ":"))
    with connection.cursor() as cursor:
        cursor.execute("SELECT pg_notify(%s, %s)", [CHANNEL, message])


def tell_changed(desk_id: UUID, *topics: Topic) -> None:
    """These pages have something new."""
    _tell(desk_id, "changed", topics=list(topics))


def tell_clock(desk_id: UUID, clock: Clock) -> None:
    _tell(desk_id, "clock", clock=clock.model_dump(mode="json"))


def tell_lab(desk_id: UUID, run_id: int, percent: int) -> None:
    _tell(desk_id, "lab", lab_run_id=run_id, lab_percent=percent)


def tell_gone(desk_id: UUID) -> None:
    """The desk is not there any more: whoever listens to it may stop."""
    _tell(desk_id, "gone")
