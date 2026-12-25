"""Stock between the stores: where there is too much and too little, the lorries for tonight, and yes or no.

A lorry can be decided for one day. An approved one leaves in the night after it, and what it brings is on sale in the
morning.
"""

from django.db.models import Q

from thaman.common.market_day import ONE_DAY
from thaman.contract.balance import BalancePage, DecideLorries, LorryLine, StockCase, StoreStock
from thaman.contract.balance import Lorry as LorryShown
from thaman.contract.common import Outcome, Outcomes
from thaman.contract.rules import LogAction
from thaman.desk import log
from thaman.desk.outcomes import collect, done, refused
from thaman.desks import models
from thaman.desks.models import Desk, Lorry
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

GOING = ("open", "approved", "on_the_road")
DECIDED: dict[str, tuple[str, LogAction]] = {
    "approve": ("approved", "lorries_approved"),
    "reject": ("rejected", "lorries_rejected"),
    "reopen": ("open", "lorries_reopened"),
}


def shown(lorry: Lorry) -> LorryShown:
    return LorryShown.model_validate(
        {
            "id": lorry.pk,
            "from_store_id": lorry.from_store_id,
            "to_store_id": lorry.to_store_id,
            "kilometres": lorry.kilometres,
            "crates": lorry.crates,
            "crates_max": lorry.crates_max,
            "cost_fils": lorry.cost_fils,
            "gain_fils": lorry.gain_fils,
            "lines": [LorryLine.model_validate(line) for line in lorry.lines],
            "leaves": lorry.leaves,
            "state": lorry.state,
            "decided_by": lorry.decided_by,
        }
    )


def page(visit: Visit) -> BalancePage:
    """The lorries of tonight, and those that came this morning. A store manager sees what concerns the own store. The
    sums are about tonight, without the lorries that somebody has said no to."""
    desk = visit.desk
    lorries = Lorry.objects.filter(desk=desk).filter(
        Q(leaves=desk.day) | Q(leaves=desk.day - ONE_DAY, state="arrived")
    )
    cases = models.StockCase.objects.filter(desk=desk)
    if visit.store_id is not None:
        lorries = lorries.filter(Q(from_store_id=visit.store_id) | Q(to_store_id=visit.store_id))
        cases = cases.filter(store_id=visit.store_id)
    rows = list(lorries.order_by("-leaves", "-gain_fils", "pk"))
    tonight = [lorry for lorry in rows if lorry.leaves == desk.day and lorry.state in GOING]
    balance = models.Balance.objects.filter(desk=desk).first()
    stores = [] if balance is None else balance.stores
    return BalancePage(
        day=desk.day,
        stores=[
            StoreStock.model_validate(store)
            for store in stores
            if visit.store_id is None or store["store_id"] == visit.store_id
        ],
        lorries=[shown(lorry) for lorry in rows],
        cases=[case_shown(case) for case in cases.order_by("pk")],
        gain_fils=sum(lorry.gain_fils for lorry in tonight),
        cost_fils=sum(lorry.cost_fils for lorry in tonight),
        units=sum(line["units"] for lorry in tonight for line in lorry.lines),
        kilometres=round(sum(lorry.kilometres for lorry in tonight), 1),
        empty_shelf_percent=0 if balance is None else balance.empty_percent,
        empty_shelf_without_percent=0 if balance is None else balance.empty_without_percent,
    )


def case_shown(case: models.StockCase) -> StockCase:
    return StockCase.model_validate(
        {
            "product_id": case.product_id,
            "store_id": case.store_id,
            "units": case.units,
            "move_to_store_id": case.move_to_store_id,
            "move_fils": case.move_fils,
            "mark_down_fils": case.mark_down_fils,
            "wait_fils": case.wait_fils,
            "choice": case.choice,
        }
    )


def decide(visit: Visit, body: DecideLorries) -> Outcomes:
    """A store manager decides about lorries that leave from the own store or come to it."""
    visit.need("decide_lorries")
    asked = list(dict.fromkeys(body.ids))
    state, action = DECIDED[body.decision]
    with open_day(visit) as desk:
        found = {lorry.pk: lorry for lorry in Lorry.objects.filter(desk=desk, pk__in=asked)}
        results = {pk: _look_again(lorry, visit, desk, state) for pk, lorry in found.items()}
        decided = [found[pk] for pk, outcome in results.items() if outcome.done and found[pk].state != state]
        for lorry in decided:
            lorry.state = state
            lorry.decided_by = None if state == "open" else visit.name
            lorry.decided_on = None if state == "open" else desk.day
        Lorry.objects.bulk_update(decided, ["state", "decided_by", "decided_on"])
        if decided:
            log.write(
                desk,
                visit,
                action,
                count=len(decided),
                fils=sum(lorry.gain_fils for lorry in decided),
                store_id=visit.store_id or log.the_only([lorry.from_store_id for lorry in decided]),
            )
            tell_changed(desk.pk, "balance", "today")
    return collect([results.get(one) or refused(one, "not_found") for one in asked])


def _look_again(lorry: Lorry, visit: Visit, desk: Desk, state: str) -> Outcome:
    if visit.store_id is not None and visit.store_id not in {lorry.from_store_id, lorry.to_store_id}:
        return refused(lorry.pk, "not_yours")
    if lorry.state == "over" or lorry.leaves < desk.day:
        return refused(lorry.pk, "too_late")
    if lorry.state != "open" and state != "open":
        return refused(lorry.pk, "already_decided")
    return done(lorry.pk)
