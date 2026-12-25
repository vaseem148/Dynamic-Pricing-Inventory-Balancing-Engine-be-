"""Proposed prices: the queue, the page that says why, another price from a person, and yes or no.

A proposal is made in the night, can be decided for one day, and would be on the shelf the next morning. Its page is
stored as it was made. Another price needs nothing from the worker: each price of the ladder has been worked out in the
night with all that would come of it, so that the answer is there at once.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import date
from typing import Any, cast

from django.db.models import Count, Q, Sum
from django.http import HttpResponse

from science.catalogue import catalogue
from thaman.common.long_list import long_list
from thaman.common.market_day import ONE_DAY
from thaman.common.problems import Problem
from thaman.contract.common import Outcome, Outcomes, RuleCode
from thaman.contract.prices import (
    DecideProposals,
    ProposalPage,
    ProposalRow,
    ProposalState,
    SuggestPrice,
)
from thaman.contract.rules import LogAction, Rules
from thaman.desk import log, shapes
from thaman.desk.outcomes import against_a_rule, collect, done, missing, refused, wrong_field
from thaman.desk.rulebook import NIGHT_ONLY, Standing, broken, checks_of_a_person
from thaman.desk.shapes import Fields
from thaman.desks.models import Desk, Experiment, PriceChange, ProductNow, Proposal
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

AT_MOST = 500  # of the decided ones; the open ones are never that many
IN_THE_LOG: dict[str, LogAction] = {
    "approve": "prices_approved",
    "reject": "prices_rejected",
    "reopen": "prices_reopened",
}


# ---------------------------------------------------------------- what the pages show


def row(proposal: Proposal) -> Fields:
    """ProposalRow of the contract."""
    return {
        "id": proposal.pk,
        "product_id": proposal.product_id,
        "category_id": proposal.category_id,
        "cluster_id": proposal.cluster_id,
        "now_fils": proposal.now_fils,
        "new_fils": proposal.new_fils,
        "change_percent": shapes.change_percent(proposal.now_fils, proposal.new_fils),
        "margin_now_percent": shapes.margin_percent(proposal.now_fils, proposal.cost_fils),
        "margin_new_percent": shapes.margin_percent(proposal.new_fils, proposal.cost_fils),
        "gain": {
            "value": proposal.gain_fils,
            "low": proposal.gain_low_fils,
            "high": proposal.gain_high_fils,
        },
        "sure_percent": proposal.sure_percent,
        "driver": proposal.driver,
        "decided_by_rule": proposal.decided_by_rule,
        "state": proposal.state,
        "starts": proposal.starts,
        "suggested_by": proposal.suggested_by,
        "decided_by": proposal.decided_by,
        "decided_at": proposal.decided_on,
    }


def shown(proposal: Proposal) -> ProposalRow:
    return ProposalRow.model_validate(row(proposal))


def listed(visit: Visit, state: ProposalState) -> HttpResponse:
    """ProposalList of the contract. The open ones by their worth; the decided ones by day, the newest first, and at
    most the last 500."""
    mine = Proposal.objects.filter(desk=visit.desk)
    order = ("-gain_fils", "pk") if state == "open" else ("-made_on", "-gain_fils", "pk")
    waiting = mine.filter(state="open").aggregate(count=Count("pk"), worth=Sum("gain_fils"))
    return long_list(
        [row(one) for one in mine.filter(state=state).defer("details").order_by(*order)[:AT_MOST]],
        open=waiting["count"],
        worth_fils=waiting["worth"] or 0,
        decide_until=visit.desk.day,
    )


def page(visit: Visit, proposal_id: int) -> ProposalPage:
    proposal = Proposal.objects.filter(desk=visit.desk, pk=proposal_id).first()
    if proposal is None:
        raise missing("proposal")
    details = dict(proposal.details)
    if proposal.state == "open":
        rules, standing = Rules(**visit.desk.rules), _standings(visit.desk, [proposal])[proposal.pk]
        details["options"] = [_allowed_today(one, rules, standing) for one in details["options"]]
        if proposal.suggested_by is not None:
            details["rules"] = checks_of_a_person(rules, standing, proposal.new_fils, details["rules"])
    if proposal.suggested_by is not None:
        option = _option(proposal, proposal.new_fils)
        details |= {"neighbours": option["neighbours"], "if_wrong": option["if_wrong"]}
    return ProposalPage.model_validate(
        {**details, "proposal": shown(proposal), "note": proposal.note},
    )


def _allowed_today(option: Fields, rules: Rules, standing: Standing) -> Fields:
    """Somebody may have changed the rules since the night."""
    rule = _forbidden(option, rules, standing)
    return {**option, "allowed": rule is None, "stopped_by": rule}


def _option(proposal: Proposal, price_fils: int) -> Fields:
    options: list[Fields] = proposal.details["options"]
    return next(one for one in options if one["price_fils"] == price_fils)


def _room_and_visits(proposal: Proposal) -> int:
    """The part of its gain that is earned with other products."""
    option = _option(proposal, proposal.new_fils)
    return int(option["room_fils"]) + int(option["visits_fils"])


# ---------------------------------------------------------------- the rules, checked again


def _forbidden(option: Fields, rules: Rules, standing: Standing) -> RuleCode | None:
    """The rule that forbids a price of the ladder now. What only the night can weigh stays as the night said."""
    if option["price_fils"] == standing.now_fils:
        return None
    if option["stopped_by"] in NIGHT_ONLY:
        return cast(RuleCode, option["stopped_by"])
    return broken(rules, standing, option["price_fils"])


def _standings(desk: Desk, proposals: Iterable[Proposal]) -> dict[int, Standing]:
    """How each price stands today: its cost, the other shops, and what is planned already for the same night."""
    proposals = list(proposals)
    products = catalogue().products
    today = {
        one.product_id: one
        for one in ProductNow.objects.filter(
            desk=desk, product_id__in={one.product_id for one in proposals}
        ).only("product_id", "cost_fils", "rivals_fils")
    }
    planned = labels_of_the_night(desk, desk.day + ONE_DAY)
    found = {}
    for one in proposals:
        product, now = products[one.product_id - 1], today.get(one.product_id)
        found[one.pk] = Standing(
            now_fils=one.now_fils,
            cost_fils=one.cost_fils if now is None else now.cost_fils,
            rivals_fils=() if now is None else tuple(price for price in now.rivals_fils if price > 0),
            known_value=product.known_value,
            needs_permission=product.permission is not None,
            rested_days=_rested_days(one.details["rules"]),
            labels_that_night=planned[one.cluster_id],
        )
    return found


def _rested_days(rules: Iterable[Mapping[str, Any]]) -> int | None:
    """The night has counted the days since the last change up to the morning of the new price, and that is still true:
    no price can change by day."""
    return next((round(one["value"]) for one in rules if one["code"] == "rest_days"), None)


def labels_of_the_night(desk: Desk, morning: date) -> Counter[int]:
    """How many labels each store of a cluster has to change before that morning, as far as it is decided: by cluster.
    An experiment that begins changes one more in half of the stores."""
    counted = Counter(
        PriceChange.objects.filter(desk=desk, starts=morning, state="planned").values_list(
            "cluster_id", flat=True
        )
    )
    beginning = Experiment.objects.filter(desk=desk, starts=morning, state="planned").count()
    if beginning:
        counted.update({cluster.id: beginning for cluster in catalogue().clusters})
    return counted


# ---------------------------------------------------------------- another price


def suggest(visit: Visit, proposal_id: int, body: SuggestPrice) -> ProposalRow:
    """Puts another price of the ladder in place of the computed one. The computed one can be put back the same way."""
    visit.need("suggest_prices")
    with open_day(visit) as desk:
        proposal = Proposal.objects.filter(desk=desk, pk=proposal_id).first()
        if proposal is None:
            raise missing("proposal")
        if proposal.state == "expired":
            raise Problem(409, "too_late", "This proposal was for a day that is over.")
        if proposal.state != "open":
            raise Problem(409, "already_decided", f"{proposal.decided_by} has decided about it already.")
        if body.price_fils == proposal.now_fils:
            raise wrong_field("price_fils", "same_price", "This is today's price. To keep it, say no.")
        option = next(
            (one for one in proposal.details["options"] if one["price_fils"] == body.price_fils), None
        )
        if option is None:
            raise wrong_field("price_fils", "not_on_the_ladder", "Take one of the prices of the ladder.")
        rule = _forbidden(option, Rules(**desk.rules), _standings(desk, [proposal])[proposal.pk])
        if rule is not None:
            raise against_a_rule(rule, "price_fils")

        before, computed = proposal.new_fils, proposal.computed_fils or proposal.new_fils
        is_computed = body.price_fils == computed
        proposal.new_fils = body.price_fils
        proposal.computed_fils = None if is_computed else computed
        proposal.suggested_by = None if is_computed else visit.name
        proposal.gain_fils = option["gain"]["value"]
        proposal.gain_low_fils = option["gain"]["low"]
        proposal.gain_high_fils = option["gain"]["high"]
        proposal.sure_percent = option["sure_percent"]
        # A person's price was not decided by a rule.
        proposal.decided_by_rule = _deciding_rule(proposal.details["rules"]) if is_computed else None
        proposal.note = body.note
        proposal.save()
        log.write(
            desk,
            visit,
            "price_suggested",
            product_id=proposal.product_id,
            cluster_id=proposal.cluster_id,
            old_fils=before,
            new_fils=body.price_fils,
            fils=proposal.gain_fils,
            note=body.note,
        )
        tell_changed(desk.pk, "proposals", "today")
    return shown(proposal)


def _deciding_rule(rules: Iterable[Mapping[str, Any]]) -> str | None:
    return next((one["code"] for one in rules if one["decided"]), None)


# ---------------------------------------------------------------- yes or no


def decide(visit: Visit, body: DecideProposals) -> Outcomes:
    """Yes or no to one or many, each one looked at on its own.

    The desk is locked, so two people who decide at the same moment do it one after the other, and the second one finds
    out. When there are more yeses than labels for one night, the most valuable ones get them.
    """
    visit.need("decide_prices")
    if body.decision != "reject" and body.reason is not None:
        raise wrong_field("reason", "only_for_a_no", "A reason belongs to a no. Say more in the note.")
    asked = list(dict.fromkeys(body.ids))
    with open_day(visit) as desk:
        found = {one.pk: one for one in Proposal.objects.filter(desk=desk, pk__in=asked)}
        if body.decision == "approve":
            results, decided = _approve(desk, visit, found, body.note)
        elif body.decision == "reject":
            results, decided = _reject(desk, visit, found, body)
        else:
            results, decided = _reopen(desk, found)
        if decided:
            only = decided[0] if len(decided) == 1 else None
            log.write(
                desk,
                visit,
                IN_THE_LOG[body.decision],
                count=len(decided),
                fils=sum(one.gain_fils for one in decided),
                product_id=only and only.product_id,
                cluster_id=only and only.cluster_id,
                old_fils=only and only.now_fils,
                new_fils=only and only.new_fils,
                reason=body.reason,
                note=body.note,
            )
            tell_changed(desk.pk, "proposals", "changes", "products", "today")
    return collect([results.get(one) or refused(one, "not_found") for one in asked])


def _cannot_be_decided(proposal: Proposal, desk: Desk) -> Outcome | None:
    if proposal.state in {"approved", "rejected"}:
        return refused(proposal.pk, "already_decided")
    if proposal.state == "expired" or proposal.starts <= desk.day:
        return refused(proposal.pk, "too_late")
    return None


def _approve(
    desk: Desk, visit: Visit, found: Mapping[int, Proposal], note: str | None
) -> tuple[dict[int, Outcome], list[Proposal]]:
    rules, standings = Rules(**desk.rules), _standings(desk, found.values())
    planned = labels_of_the_night(desk, desk.day + ONE_DAY)
    moving = set(
        PriceChange.objects.filter(desk=desk, starts__gt=desk.day, state="planned").values_list(
            "product_id", "cluster_id"
        )
    )
    results: dict[int, Outcome] = {}
    decided = []
    for one in sorted(found.values(), key=lambda proposal: (-proposal.gain_fils, proposal.pk)):
        trouble = _cannot_be_decided(one, desk)
        if trouble is None and (one.product_id, one.cluster_id) in moving:
            trouble = refused(one.pk, "already_decided")  # its old price is on the way back
        if trouble is None:
            standing = replace(standings[one.pk], labels_that_night=planned[one.cluster_id])
            rule = broken(rules, standing, one.new_fils)
            trouble = None if rule is None else refused(one.pk, "against_a_rule", rule)
        results[one.pk] = trouble or done(one.pk)
        if trouble is None:
            planned[one.cluster_id] += 1
            decided.append(_decided(one, "approved", visit, desk, note))
    Proposal.objects.bulk_update(decided, ["state", "decided_by", "decided_on", "note"])
    PriceChange.objects.bulk_create(
        PriceChange(
            desk=desk,
            proposal=one,
            product_id=one.product_id,
            cluster_id=one.cluster_id,
            old_fils=one.now_fils,
            new_fils=one.new_fils,
            starts=one.starts,
            decided_on=desk.day,
            source="proposal" if one.suggested_by is None else "suggestion",
            by=visit.name,
            note=one.note,
            labels=len(shapes.stores_of(one.cluster_id)),
            room_fils=_room_and_visits(one),
        )
        for one in decided
    )
    return results, decided


def _reject(
    desk: Desk, visit: Visit, found: Mapping[int, Proposal], body: DecideProposals
) -> tuple[dict[int, Outcome], list[Proposal]]:
    results: dict[int, Outcome] = {}
    decided = []
    for one in found.values():
        trouble = _cannot_be_decided(one, desk)
        results[one.pk] = trouble or done(one.pk)
        if trouble is None:
            one.reason = body.reason
            decided.append(_decided(one, "rejected", visit, desk, body.note))
    Proposal.objects.bulk_update(decided, ["state", "decided_by", "decided_on", "note", "reason"])
    return results, decided


def _reopen(desk: Desk, found: Mapping[int, Proposal]) -> tuple[dict[int, Outcome], list[Proposal]]:
    """Undoes a yes or a no of today. The change that a yes has planned goes as if it had never been there: the log
    keeps both lines. A proposal that is open already is what was asked for."""
    results: dict[int, Outcome] = {}
    decided = []
    for one in found.values():
        late = one.state == "expired" or one.starts <= desk.day
        results[one.pk] = refused(one.pk, "too_late") if late else done(one.pk)
        if not late and one.state != "open":
            one.state, one.decided_by, one.decided_on, one.reason = "open", None, None, None
            decided.append(one)
    PriceChange.objects.filter(desk=desk, state="planned", proposal__in=decided).delete()
    Proposal.objects.bulk_update(decided, ["state", "decided_by", "decided_on", "reason"])
    return results, decided


def _decided(proposal: Proposal, state: str, visit: Visit, desk: Desk, note: str | None) -> Proposal:
    proposal.state, proposal.decided_by, proposal.decided_on = state, visit.name, desk.day
    # The words of whoever suggested the price stay, if there are no newer ones.
    proposal.note = note or proposal.note
    return proposal


def leave_out(desk: Desk, product_id: int) -> int:
    """An experiment with this product begins: its price stays as it is until the experiment is over."""
    return Proposal.objects.filter(Q(desk=desk), product_id=product_id, state="open").update(state="expired")
