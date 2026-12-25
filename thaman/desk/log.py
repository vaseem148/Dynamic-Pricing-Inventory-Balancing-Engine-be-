"""Who did what, and why. A decision writes its line in its own transaction, so that there is no decision without a line
and no line about something that did not happen.

A decision about many things is one line: how many, and what they are worth together. When it was about a single one,
the line names it. The words are made by the pages, in the language of the reader; a line only has codes and numbers.
"""

import re
from collections.abc import Sequence
from typing import Any, cast

from django.db.models import Q

from thaman.common.problems import Problem
from thaman.contract.desk import Role
from thaman.contract.rules import LogAction, LogEntry, LogPage, RuleChanged
from thaman.desks.models import Desk, Log
from thaman.desks.people import SYSTEM
from thaman.desks.visits import Visit
from thaman.stream.tell import tell_changed

ON_A_PAGE = 50
_CURSOR = re.compile(r"[0-9]{1,18}")


def write(desk: Desk, who: Visit | None, action: LogAction, **values: Any) -> None:
    """One more line. Nobody (`who` is None) is the system: the night, or the stop of an experiment that did harm."""
    Log.objects.create(
        desk=desk,
        market_day=desk.day,
        role=None if who is None else who.role,
        name=SYSTEM if who is None else who.name,
        action=action,
        **values,
    )
    tell_changed(desk.pk, "log")


def the_only[Thing](things: Sequence[Thing]) -> Thing | None:
    """The one thing that a line is about, if it is about one: the only product, the only store."""
    different = set(things)
    return things[0] if len(different) == 1 else None


def page(visit: Visit, after: str | None) -> LogPage:
    lines = Log.objects.filter(desk=visit.desk)
    if visit.store_id is not None:
        # What was decided for another store is nobody's business in this one.
        lines = lines.filter(Q(store_id=None) | Q(store_id=visit.store_id))
    if after is not None:
        if not _CURSOR.fullmatch(after):
            error = {"field": "after", "code": "cursor", "message": "Take the value of `next` as it is."}
            raise Problem(422, "invalid", "Some fields are not valid.", extra={"errors": [error]})
        lines = lines.filter(pk__lt=int(after))
    found = list(lines.order_by("-pk")[: ON_A_PAGE + 1])
    more = len(found) > ON_A_PAGE
    return LogPage(
        items=[shown(line) for line in found[:ON_A_PAGE]],
        next=str(found[ON_A_PAGE - 1].pk) if more else None,
    )


def shown(line: Log) -> LogEntry:
    return LogEntry(
        id=line.pk,
        at=line.at,
        market_day=line.market_day,
        role=cast(Role | None, line.role),
        name=line.name,
        action=cast(LogAction, line.action),
        count=line.count,
        fils=line.fils,
        product_id=line.product_id,
        cluster_id=line.cluster_id,
        store_id=line.store_id,
        old_fils=line.old_fils,
        new_fils=line.new_fils,
        reason=line.reason,
        note=line.note,
        rules=None if line.rules is None else [RuleChanged(**one) for one in line.rules],
    )
