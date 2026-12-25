"""Markdowns: the plans for the packs that go off soon, and yes or no.

A plan is about the packs of one product in one store with one last day. Once it is approved it goes on by itself:
every evening the science reads it again with the packs that are really left. If fewer were sold than expected, more
may come off than its steps say, up to the limit that stands beside them: whoever says yes says yes to that limit.
A plan that was rejected does not come back for the same packs.
"""

import json
from collections.abc import Mapping
from datetime import date
from functools import lru_cache
from pathlib import Path

from django.db import connection
from django.db.models import Q
from django.http import HttpResponse

import science
from thaman.common.long_list import long_list
from thaman.common.market_day import ONE_DAY
from thaman.contract.common import Outcome, Outcomes
from thaman.contract.fresh import DecideMarkdowns, MarkdownPage
from thaman.contract.rules import LogAction
from thaman.desk import log
from thaman.desk.outcomes import collect, done, missing, refused
from thaman.desk.shapes import Fields
from thaman.desks.models import Desk, Markdown, SalesDay
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

DECIDED: dict[str, tuple[str, LogAction]] = {
    "approve": ("approved", "markdowns_approved"),
    "reject": ("rejected", "markdowns_rejected"),
    "reopen": ("open", "markdowns_reopened"),
}


def row(plan: Markdown, today: date) -> Fields:
    """MarkdownRow of the contract."""
    return {
        "id": plan.pk,
        "store_id": plan.store_id,
        "product_id": plan.product_id,
        "units": plan.units,
        "last_day": plan.last_day,
        "days_left": (plan.last_day - today).days + 1,
        "price_fils": plan.price_fils,
        "steps": plan.steps,
        "money_fils": plan.money_fils,
        "gain_over_nothing_fils": plan.gain_over_nothing_fils,
        "gain_over_usual_fils": plan.gain_over_usual_fils,
        "at_most_percent": plan.limit_percent,
        "state": plan.state,
        "decided_by": plan.decided_by,
    }


# In all stores together these are about 1,800 rows. PostgreSQL writes the JSON itself: a tenth of the time.
LISTED = """
SELECT coalesce(json_agg(plan)::text, '[]'),
       count(*) FILTER (WHERE plan.state = 'open'),
       coalesce(sum(plan.gain_over_nothing_fils) FILTER (WHERE plan.state = 'open'), 0)
FROM (
    SELECT id, store_id, product_id, units, last_day, last_day - %(today)s + 1 AS days_left, price_fils, steps,
           money_fils, gain_over_nothing_fils, gain_over_usual_fils, limit_percent AS at_most_percent, state,
           decided_by
    FROM markdown
    WHERE desk_id = %(desk)s AND last_day >= %(today)s
      AND (state IN ('open', 'approved') OR state = 'rejected' AND decided_on = %(today)s)
      AND (%(store)s::smallint IS NULL OR store_id = %(store)s)
    ORDER BY gain_over_nothing_fils DESC, id
) plan
"""


def listed(visit: Visit, store_id: int | None) -> HttpResponse:
    """MarkdownList of the contract: the plans for the packs that are on the shelf today, the most valuable first, and
    those that were rejected today, which can still be undone. A store manager gets the own store, whatever is asked
    for."""
    if store_id is not None:
        visit.need_store(store_id)
    store = visit.store_id or store_id
    with connection.cursor() as cursor:
        cursor.execute(LISTED, {"desk": visit.desk.pk, "today": visit.desk.day, "store": store})
        rows, waiting, worth = cursor.fetchone()
    ours, old_rule = wasted_last_week(visit.desk, store)
    return long_list(
        rows, open=waiting, worth_fils=worth, wasted_last_week_fils=ours, wasted_old_rule_fils=old_rule
    )


def page(visit: Visit, markdown_id: int) -> MarkdownPage:
    plan = Markdown.objects.filter(desk=visit.desk, pk=markdown_id).first()
    if plan is None:
        raise missing("plan")
    visit.need_store(plan.store_id)
    return MarkdownPage.model_validate({**plan.details, "markdown": row(plan, visit.desk.day)})


# ---------------------------------------------------------------- what was thrown away


@lru_cache(maxsize=1)
def _wasted_by_the_old_rule() -> Mapping[date, list[int]]:
    """What the same shoppers would have left behind with the old rule, by day and store."""
    file = Path(science.__file__).parent / "data" / "old_rule.json"
    told = json.loads(file.read_text(encoding="utf-8"))
    return dict(zip(map(date.fromisoformat, told["days"]), told["wasted_fils"], strict=True))


def wasted_last_week(desk: Desk, store_id: int | None) -> tuple[int, int]:
    """Cost of what was thrown away in the last seven days, and with the old rule for the same shoppers. Before the
    first day of a desk both are the same: there the old rule was in force."""
    days = SalesDay.objects.filter(
        Q(desk=desk) | Q(desk__template=True), day__gte=desk.day - 7 * ONE_DAY, day__lt=desk.day
    )
    ours = {row.day: _of_store(row.wasted_fils, store_id) for row in days.only("day", "wasted_fils")}
    by_the_rule = _wasted_by_the_old_rule()
    old_rule = {
        day: _of_store(by_the_rule[day], store_id) if day in by_the_rule else fils
        for day, fils in ours.items()
    }
    return sum(ours.values()), sum(old_rule.values())


def _of_store(by_store: list[int], store_id: int | None) -> int:
    return sum(by_store) if store_id is None else by_store[store_id - 1]


# ---------------------------------------------------------------- yes or no


def decide(visit: Visit, body: DecideMarkdowns) -> Outcomes:
    visit.need("decide_markdowns")
    asked = list(dict.fromkeys(body.ids))
    state, action = DECIDED[body.decision]
    with open_day(visit) as desk:
        found = {plan.pk: plan for plan in Markdown.objects.filter(desk=desk, pk__in=asked).defer("details")}
        results = {pk: _look_again(plan, visit, desk, state) for pk, plan in found.items()}
        decided = [found[pk] for pk, outcome in results.items() if outcome.done and found[pk].state != state]
        for plan in decided:
            plan.state = state
            plan.decided_by = None if state == "open" else visit.name
            plan.decided_on = None if state == "open" else desk.day
        Markdown.objects.bulk_update(decided, ["state", "decided_by", "decided_on"])
        if decided:
            log.write(
                desk,
                visit,
                action,
                count=len(decided),
                fils=sum(plan.gain_over_nothing_fils for plan in decided),
                store_id=log.the_only([plan.store_id for plan in decided]),
                product_id=log.the_only([plan.product_id for plan in decided]),
            )
            tell_changed(desk.pk, "markdowns", "labels", "today")
    return collect([results.get(one) or refused(one, "not_found") for one in asked])


def most_off(plan: Markdown) -> int:
    return max((int(step["percent_off"]) for step in plan.steps), default=0)


def _look_again(plan: Markdown, visit: Visit, desk: Desk, state: str) -> Outcome:
    if visit.store_id is not None and plan.store_id != visit.store_id:
        return refused(plan.pk, "not_yours")
    if plan.state == "over" or plan.last_day < desk.day:
        return refused(plan.pk, "too_late")
    if state == "open":  # undone on the day of the decision; what was reduced yesterday stays reduced
        undone = plan.state == "open" or plan.decided_on == desk.day
        return done(plan.pk) if undone else refused(plan.pk, "too_late")
    if plan.state != "open":
        return refused(plan.pk, "already_decided")
    if state == "approved" and most_off(plan) > desk.rules["largest_markdown_percent"]:
        return refused(plan.pk, "against_a_rule")  # somebody has lowered the limit since the night
    return done(plan.pk)
