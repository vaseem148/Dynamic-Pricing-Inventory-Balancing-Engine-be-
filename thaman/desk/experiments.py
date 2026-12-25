"""Price experiments: half of the stores with another price for some weeks.

    planned  -> running    in the night before the first morning
             -> stopped    by a person, before anybody has seen the price
    running  -> finished   when the planned days are over; the other price goes from the shelves
             -> stopped    by a person, or by the night when even the best end of the range is below the line of harm
    finished -> finished   once more, when somebody makes the tried price the price everywhere, or says no to it

While an experiment is planned or runs, nothing else changes the price of its product: open proposals for it are put
away, the night makes no new ones, and nobody can take its price back. Trying a price needs the right to run
experiments; making it the price in all stores is a decision about prices and needs that right too.
"""

from collections.abc import Mapping
from typing import Any

from django.db.models import Case, IntegerField, Value, When

from science.catalogue import catalogue
from thaman.common.market_day import ONE_DAY
from thaman.common.problems import Problem
from thaman.contract.experiments import (
    ExperimentList,
    ExperimentPage,
    ExperimentPlan,
    ExperimentPoint,
    ExperimentRow,
    PlanExperiment,
    StopExperiment,
    StorePair,
)
from thaman.contract.rules import Rules
from thaman.desk import log
from thaman.desk.ask import plan_of_an_experiment
from thaman.desk.outcomes import against_a_rule, missing, wrong_field
from thaman.desk.proposals import labels_of_the_night, leave_out
from thaman.desk.rulebook import Standing, broken, may_stand_on_a_label
from thaman.desk.shapes import Fields, stores_of
from thaman.desks.models import Desk, Experiment, PriceChange, ProductNow
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

GOING = ("planned", "running")
AT_THE_SAME_TIME = 5  # more, and nobody in the stores knows any more which price is the usual one


# ---------------------------------------------------------------- what the pages show


def shown(one: Experiment) -> ExperimentRow:
    effect = {"value": one.effect_fils, "low": one.effect_low_fils, "high": one.effect_high_fils}
    return ExperimentRow.model_validate(
        {
            "id": one.pk,
            "product_id": one.product_id,
            "a_fils": one.a_fils,
            "b_fils": one.b_fils,
            "starts": one.starts,
            "day": one.days_seen,
            "days": one.days,
            "state": one.state,
            "stopped_by": one.stopped_by,
            "effect": None if one.effect_fils is None else effect,
            "verdict": one.verdict,
            "adopted": one.adopted,
        }
    )


def listed(visit: Visit) -> ExperimentList:
    first = Case(
        When(state="running", then=Value(0)),
        When(state="planned", then=Value(1)),
        default=Value(2),
        output_field=IntegerField(),
    )
    rows = Experiment.objects.filter(desk=visit.desk).order_by(first, "-starts", "-pk")
    return ExperimentList(items=[shown(one) for one in rows])


def page(visit: Visit, experiment_id: int) -> ExperimentPage:
    one = Experiment.objects.filter(desk=visit.desk, pk=experiment_id).first()
    if one is None:
        raise missing("experiment")
    points = one.points.order_by("day").values(*ExperimentPoint.model_fields)
    return ExperimentPage.model_validate(
        {
            "experiment": shown(one),
            "points": list(points),
            "pairs": _pairs(one.pairs),
            "units_percent": one.units_percent,
            "noise_removed_percent": one.noise_removed_percent,
            "harm_line_fils": one.harm_line_fils,
            "promised": _promised(vars(one)),
        }
    )


def _pairs(pairs: list[list[int]]) -> list[StorePair]:
    return [StorePair(a_store_id=a_store, b_store_id=b_store) for a_store, b_store in pairs]


def _promised(row: Mapping[str, Any]) -> Fields:
    return {
        "value": row["promised_fils"],
        "low": row["promised_low_fils"],
        "high": row["promised_high_fils"],
    }


# ---------------------------------------------------------------- a new one


def plan(visit: Visit, body: PlanExperiment) -> ExperimentPlan:
    """Who would be compared, and how long until something shows. Refuses what could not be started either."""
    visit.need("run_experiments")
    found = _plan(visit.desk, body)
    return ExperimentPlan.model_validate(
        {
            "pairs": _pairs(found["pairs"]),
            "a_fils": found["a_fils"],
            "promised": _promised(found),
            "visible_after_days": found["visible_after_days"],
            "smallest_visible_fils": found["smallest_visible_fils"],
        }
    )


def _plan(desk: Desk, body: PlanExperiment) -> Fields:
    _is_possible(desk, body)
    found = plan_of_an_experiment(desk, product_id=body.product_id, b_fils=body.b_fils, days=body.days)
    _keeps_the_rules(desk, body, found)
    return found


def _is_possible(desk: Desk, body: PlanExperiment) -> None:
    if not 1 <= body.product_id <= len(catalogue().products):
        raise wrong_field("product_id", "unknown", "There is no such product.")
    if not may_stand_on_a_label(body.b_fils):
        raise wrong_field("b_fils", "not_on_the_ladder", "Take a price as it stands on a label, like 12.95.")
    going = list(Experiment.objects.filter(desk=desk, state__in=GOING).values_list("product_id", flat=True))
    if body.product_id in going:
        raise Problem(409, "in_experiment", "There is an experiment with this product already.")
    if len(going) >= AT_THE_SAME_TIME:
        raise Problem(
            409, "too_many", f"{AT_THE_SAME_TIME} experiments at the same time are the most. End one first."
        )
    if _is_moving(desk, body.product_id):
        raise Problem(409, "price_is_moving", "This product gets a new price tomorrow. Take that back first.")


def _is_moving(desk: Desk, product_id: int) -> bool:
    return PriceChange.objects.filter(desk=desk, product_id=product_id, state="planned").exists()


def _keeps_the_rules(desk: Desk, body: PlanExperiment, found: Fields) -> None:
    """A price that is only tried keeps the same limits, in every area. A product whose price may not rise without a
    permission can be tried cheaper: at the end it goes back like after an offer."""
    _check(desk, body.product_id, body.b_fils, found["a_by_cluster"], found["rested_days"], "b_fils")


def _check(
    desk: Desk,
    product_id: int,
    b_fils: int,
    now_fils: list[int],
    rested_days: list[int] | None,
    field: str,
) -> None:
    rules, product = Rules(**desk.rules), catalogue().products[product_id - 1]
    today = ProductNow.objects.filter(desk=desk, product_id=product_id).first()
    labels = labels_of_the_night(desk, desk.day + ONE_DAY)
    for cluster, now in enumerate(now_fils, 1):
        standing = Standing(
            now_fils=now,
            cost_fils=product.cost_fils if today is None else today.cost_fils,
            rivals_fils=() if today is None else tuple(price for price in today.rivals_fils if price > 0),
            known_value=product.known_value,
            needs_permission=product.permission is not None,
            rested_days=None if rested_days is None else rested_days[cluster - 1],
            labels_that_night=labels[cluster],
        )
        rule = broken(rules, standing, b_fils) if now != b_fils else None
        if rule is not None:
            raise against_a_rule(rule, field)


def start(visit: Visit, body: PlanExperiment) -> ExperimentRow:
    """From tomorrow morning on. The plan is asked for before the desk is locked, because the worker may take a moment,
    and everything is looked at once more after it."""
    visit.need("run_experiments")
    found = _plan(visit.desk, body)
    with open_day(visit) as desk:
        if found["starts"] != (desk.day + ONE_DAY).isoformat():
            raise Problem(409, "too_late", "The day has ended in the meantime. Please try again.")
        _is_possible(desk, body)
        _keeps_the_rules(desk, body, found)
        columns = {name: value for name, value in found.items() if name != "rested_days"}
        one = Experiment.objects.create(
            **{**columns, "starts": desk.day + ONE_DAY}, desk=desk, started_by=visit.name
        )
        leave_out(desk, body.product_id)
        log.write(
            desk,
            visit,
            "experiment_started",
            product_id=one.product_id,
            old_fils=one.a_fils,
            new_fils=one.b_fils,
            count=one.days,
        )
        tell_changed(desk.pk, "experiments", "proposals", "today")
    return shown(one)


# ---------------------------------------------------------------- the end


def stop(visit: Visit, experiment_id: int, body: StopExperiment) -> ExperimentRow:
    visit.need("run_experiments")
    if body.adopt_b:
        visit.need("decide_prices")
    with open_day(visit) as desk:
        one = Experiment.objects.filter(desk=desk, pk=experiment_id).first()
        if one is None:
            raise missing("experiment")
        if one.adopted is not None:
            raise Problem(
                409, "already_decided", "This experiment is over, and it is decided what came of it."
            )
        if one.state == "planned" and body.adopt_b:
            raise Problem(409, "not_started", "Nobody has seen this price yet. Let the experiment run first.")
        if body.adopt_b:
            _adopt(desk, visit, one)
        if one.state in GOING:
            one.state, one.stopped_by, one.ended_on = "stopped", "person", desk.day
        one.adopted = body.adopt_b
        one.save()
        note_the_end(desk, visit, one, "adopted" if body.adopt_b else "went_back")
        tell_changed(desk.pk, "experiments", "changes", "proposals", "products", "today")
    return shown(one)


def note_the_end(desk: Desk, visit: Visit | None, one: Experiment, reason: str) -> None:
    log.write(
        desk,
        visit,
        "experiment_stopped",
        product_id=one.product_id,
        old_fils=one.a_fils,
        new_fils=one.b_fils,
        count=one.days_seen,
        fils=one.effect_fils,
        reason=reason,
    )


def _adopt(desk: Desk, visit: Visit, one: Experiment) -> None:
    """The tried price in all stores, from tomorrow morning on."""
    others = Experiment.objects.filter(desk=desk, product_id=one.product_id, state__in=GOING)
    if others.exclude(pk=one.pk).exists():
        raise Problem(409, "in_experiment", "Another experiment with this product is on its way.")
    if _is_moving(desk, one.product_id):
        raise Problem(409, "price_is_moving", "This product gets a new price tomorrow. Take that back first.")
    today = ProductNow.objects.filter(desk=desk, product_id=one.product_id).first()
    now_fils: list[int] = one.a_by_cluster if today is None else today.prices_fils
    _check(desk, one.product_id, one.b_fils, now_fils, None, "adopt_b")
    PriceChange.objects.bulk_create(
        PriceChange(
            desk=desk,
            experiment=one,
            product_id=one.product_id,
            cluster_id=cluster,
            old_fils=now,
            new_fils=one.b_fils,
            starts=desk.day + ONE_DAY,
            decided_on=desk.day,
            source="experiment",
            by=visit.name,
            labels=len(stores_of(cluster)),
        )
        for cluster, now in enumerate(now_fils, 1)
        if now != one.b_fils
    )
    leave_out(desk, one.product_id)
