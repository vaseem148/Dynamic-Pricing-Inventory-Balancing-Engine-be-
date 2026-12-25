"""Price changes: decided, on their way to the shelf, on it, or taken back.

A change is planned until the night before its first morning. In that night it goes to the labels, and from then on its
old price can only come back as a change of its own, in the next night. The ways out of each state:

    planned   -> on_shelf     the night before its first morning
              -> taken_back   by a person, at once; the proposal behind it can be decided again
    on_shelf  -> taken_back   by a person; the old price is planned for tomorrow morning
    taken_back -> on_shelf    when that person takes the way back back, before the night
"""

from collections import Counter, defaultdict

from django.http import HttpResponse

from science.catalogue import catalogue
from thaman.common.clock import now
from thaman.common.long_list import long_list
from thaman.common.market_day import ONE_DAY
from thaman.common.problems import Problem
from thaman.contract.prices import PriceChange as ChangeShown
from thaman.contract.prices import TakeBack
from thaman.contract.rules import Rules
from thaman.desk import log
from thaman.desk.outcomes import against_a_rule, missing
from thaman.desk.shapes import Fields
from thaman.desks.labels import LabelState, state_of, tries_so_far
from thaman.desks.models import Desk, Experiment, Label, PriceChange, Proposal
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

AT_MOST = 1000  # the newest ones; a desk that approves everything for 60 days has about this many


def row(change: PriceChange, waiting: int = 0, silent: int = 0) -> Fields:
    """PriceChange of the contract. `waiting` and `silent` are the labels that do not show the new price yet."""
    on_shelf = change.state == "on_shelf"
    return {
        "id": change.pk,
        "product_id": change.product_id,
        "cluster_id": change.cluster_id,
        "old_fils": change.old_fils,
        "new_fils": change.new_fils,
        "starts": change.starts,
        "state": change.state,
        "source": change.source,
        "labels": change.labels,
        "labels_right": change.labels - waiting - silent if on_shelf else 0,
        "labels_silent": silent if on_shelf else 0,
        "by": change.by,
        "reason": change.reason,
        "note": change.note,
        "gain_so_far": change.gain_so_far,
    }


def not_right(desk: Desk) -> dict[int, tuple[int, int]]:
    """By change: labels that are still being asked, and labels that somebody has to go to."""
    at, found = now(), defaultdict[int, Counter[LabelState]](Counter)
    for label in Label.objects.filter(desk=desk, mended=False):
        if label.change_id is not None:  # the labels of an experiment belong to no change
            found[label.change_id][state_of(label, tries_so_far(label, desk, at))] += 1
    return {change_id: (count["waiting"], count["silent"]) for change_id, count in found.items()}


def listed(visit: Visit) -> HttpResponse:
    """PriceChangeList of the contract, the newest first."""
    labels = not_right(visit.desk)
    newest = PriceChange.objects.filter(desk=visit.desk).order_by("-pk")[:AT_MOST]
    return long_list([row(one, *labels.get(one.pk, (0, 0))) for one in newest])


# ---------------------------------------------------------------- back to the old price


def take_back(visit: Visit, change_id: int, body: TakeBack) -> ChangeShown:
    """The change itself when it was not on the shelf yet, else the new change that brings the old price back."""
    visit.need("decide_prices")
    with open_day(visit) as desk:
        change = PriceChange.objects.filter(desk=desk, pk=change_id).first()
        if change is None:
            raise missing("price change")
        if change.state == "taken_back":
            raise Problem(409, "already_decided", "This price has been taken back already.")
        way_back = _forget(change, body) if change.state == "planned" else _undo(desk, visit, change, body)
        log.write(
            desk,
            visit,
            "price_taken_back",
            product_id=change.product_id,
            cluster_id=change.cluster_id,
            old_fils=change.new_fils,
            new_fils=change.old_fils,
            reason=body.reason,
            note=body.note,
        )
        tell_changed(desk.pk, "changes", "proposals", "products", "today")
    return ChangeShown.model_validate(row(way_back))


def _forget(change: PriceChange, body: TakeBack) -> PriceChange:
    """It never got to the shelf, so it is as if it had not been decided."""
    change.state, change.reason, change.note = "taken_back", body.reason, body.note or change.note
    change.save(update_fields=["state", "reason", "note"])
    if change.proposal_id is not None:
        Proposal.objects.filter(pk=change.proposal_id, starts=change.starts).update(
            state="open", decided_by=None, decided_on=None
        )
    if change.takes_back_id is not None:  # the price that was to go stays
        PriceChange.objects.filter(pk=change.takes_back_id).update(state="on_shelf")
    return change


def _undo(desk: Desk, visit: Visit, change: PriceChange, body: TakeBack) -> PriceChange:
    """The old price is back tomorrow morning, as a change of its own."""
    later = PriceChange.objects.filter(
        desk=desk, product_id=change.product_id, cluster_id=change.cluster_id, pk__gt=change.pk
    ).exclude(state="taken_back")
    if later.exists():
        raise Problem(409, "replaced", "There is a newer price for this product. Take that one back.")
    if Experiment.objects.filter(
        desk=desk, product_id=change.product_id, state__in=["planned", "running"]
    ).exists():
        raise Problem(409, "in_experiment", "An experiment needs this price as it is until it is over.")
    rises = change.old_fils > change.new_fils
    needs_permission = catalogue().products[change.product_id - 1].permission is not None
    if rises and needs_permission and not Rules(**desk.rules).allow_rises_with_permission:
        raise against_a_rule("permission", "change")  # the way back would be a rise like any other
    way_back = PriceChange.objects.create(
        desk=desk,
        product_id=change.product_id,
        cluster_id=change.cluster_id,
        old_fils=change.new_fils,
        new_fils=change.old_fils,
        starts=desk.day + ONE_DAY,
        decided_on=desk.day,
        source="take_back",
        takes_back=change,
        by=visit.name,
        reason=body.reason,
        note=body.note,
        labels=change.labels,
        room_fils=-change.room_fils,
    )
    change.state = "taken_back"
    change.save(update_fields=["state"])
    return way_back
