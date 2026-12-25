"""Proposed prices: the queue, the reasons, another price from a person, and yes or no."""

import threading
from typing import Any

import pytest
from django.db import connection

from tests.service.conftest import Visitor, Visits, new_desk
from tests.service.evening import end_day, fill
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.contract.prices import DecideProposals
from thaman.desk import proposals
from thaman.desk.shapes import change_percent, margin_percent
from thaman.desks.models import Desk, Log, PriceChange, ProductNow, Proposal
from thaman.desks.visits import Visit
from thaman.night import memory


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    one = visit("manager")
    fill(one.desk)
    return one


def queue(visitor: Visitor, **query: Any) -> dict[str, Any]:
    answer = visitor.get("/proposals", **query)
    assert answer.status_code == 200
    told: dict[str, Any] = answer.json()
    return told


def decide(visitor: Visitor, ids: list[int], decision: str = "approve", **more: Any) -> dict[str, Any]:
    answer = visitor.post("/proposals/decide", {"ids": ids, "decision": decision, **more})
    assert answer.status_code == 200, answer.content
    told: dict[str, Any] = answer.json()
    return told


def set_rules(desk: Desk, **changed: Any) -> None:
    desk.refresh_from_db()
    desk.rules = {**desk.rules, **changed}
    desk.save()


def test_the_queue_begins_with_the_most_valuable_one(manager: Visitor) -> None:
    told = queue(manager)
    worth = [one["gain"]["value"] for one in told["items"]]
    assert len(worth) > 10
    assert worth == sorted(worth, reverse=True)
    assert told["open"] == len(worth)
    assert told["worth_fils"] == sum(worth)
    assert told["decide_until"] == FIRST_DAY.isoformat()
    first = told["items"][0]
    assert first["starts"] == (FIRST_DAY + ONE_DAY).isoformat()
    row = Proposal.objects.get(pk=first["id"])
    assert first["change_percent"] == change_percent(row.now_fils, row.new_fils)
    assert first["margin_new_percent"] == margin_percent(row.new_fils, row.cost_fils)


def test_the_queue_can_show_what_was_decided(manager: Visitor) -> None:
    first, second, *_ = [one["id"] for one in queue(manager)["items"]]
    decide(manager, [first])
    decide(manager, [second], "reject", reason="bad_moment")
    open_ones = queue(manager)
    assert not {first, second} & {one["id"] for one in open_ones["items"]}
    approved, rejected = queue(manager, state="approved"), queue(manager, state="rejected")
    assert [one["id"] for one in approved["items"]] == [first]
    assert [one["id"] for one in rejected["items"]] == [second]
    assert approved["open"] == rejected["open"] == open_ones["open"]
    assert (approved["items"][0]["decided_by"], approved["items"][0]["decided_at"]) == (
        "Omar Siddiqui",
        FIRST_DAY.isoformat(),
    )
    assert manager.get("/proposals", state="lost").status_code == 422


def test_the_page_tells_the_whole_ladder_and_agrees_with_itself(manager: Visitor) -> None:
    chosen = queue(manager)["items"][0]
    page = manager.get(f"/proposals/{chosen['id']}").json()
    assert page["proposal"] == chosen
    prices = [one["price_fils"] for one in page["options"]]
    assert prices == sorted(prices)
    assert {chosen["now_fils"], chosen["new_fils"]} <= set(prices)
    option = next(one for one in page["options"] if one["price_fils"] == chosen["new_fils"])
    assert option["gain"] == chosen["gain"]
    assert option["allowed"]
    today = next(one for one in page["options"] if one["price_fils"] == chosen["now_fils"])
    assert today["gain"]["value"] == 0
    assert today["allowed"]
    # Farther than ten percent from today's price nothing can be chosen, and the page says which rule it is.
    far, _ = with_a_price_too_far(manager)
    for one in manager.get(f"/proposals/{far['id']}").json()["options"]:
        beyond = abs(change_percent(far["now_fils"], one["price_fils"])) > 10
        assert (one["stopped_by"] == "largest_step") == beyond
    assert page["past"][0]["price_fils"] == chosen["now_fils"]
    assert page["learned_from_weeks"] == 103


def test_somebody_elses_proposal_is_not_there(manager: Visitor, visit: Visits) -> None:
    chosen = queue(manager)["items"][0]["id"]
    stranger = visit("manager")
    assert stranger.get(f"/proposals/{chosen}").status_code == 404
    assert stranger.put(f"/proposals/{chosen}/price", {"price_fils": 995}).status_code == 404
    assert decide(stranger, [chosen])["results"] == [
        {"id": chosen, "done": False, "problem": "not_found", "rule": None}
    ]
    assert Proposal.objects.get(pk=chosen).state == "open"


# ---------------------------------------------------------------- another price


def others(visitor: Visitor, proposal_id: int) -> list[dict[str, Any]]:
    """The prices of the ladder that are neither today's nor the proposed one."""
    page = visitor.get(f"/proposals/{proposal_id}").json()
    known = {page["proposal"]["now_fils"], page["proposal"]["new_fils"]}
    return [one for one in page["options"] if one["price_fils"] not in known]


def with_a_price_too_far(visitor: Visitor) -> tuple[dict[str, Any], dict[str, Any]]:
    """A proposal whose ladder reaches beyond the largest step, and such a price."""
    return next(
        (chosen, one)
        for chosen in queue(visitor)["items"]
        for one in others(visitor, chosen["id"])
        if one["stopped_by"] == "largest_step"
    )


def test_another_price_is_worked_out_at_once(manager: Visitor, visit: Visits) -> None:
    analyst = visit("analyst", desk=manager.desk)
    before = queue(analyst)["items"][0]
    option = next(one for one in others(analyst, before["id"]) if one["allowed"])
    address = f"/proposals/{before['id']}"
    answer = analyst.put(f"{address}/price", {"price_fils": option["price_fils"], "note": "Rounder."})
    assert answer.status_code == 200
    row = answer.json()
    assert (row["new_fils"], row["gain"], row["sure_percent"]) == (
        option["price_fils"],
        option["gain"],
        option["sure_percent"],
    )
    assert (row["suggested_by"], row["state"], row["decided_by_rule"]) == ("Layla Haddad", "open", None)
    page = analyst.get(address).json()
    assert page["note"] == "Rounder."
    step = next(one for one in page["rules"] if one["code"] == "largest_step")
    assert step["value"] == abs(row["change_percent"])
    assert not any(one["decided"] for one in page["rules"])
    stored = Proposal.objects.get(pk=before["id"])
    fits = next(one for one in stored.details["options"] if one["price_fils"] == option["price_fils"])
    assert (page["if_wrong"], page["neighbours"]) == (fits["if_wrong"], fits["neighbours"])
    line = Log.objects.get(action="price_suggested")
    assert (line.old_fils, line.new_fils, line.name) == (
        before["new_fils"],
        option["price_fils"],
        "Layla Haddad",
    )

    # and the computed one can be put back
    analyst.put(f"{address}/price", {"price_fils": before["new_fils"]})
    again = queue(analyst)["items"][0]
    assert again == before


def test_a_price_that_cannot_be_suggested(manager: Visitor) -> None:
    chosen, too_far = with_a_price_too_far(manager)
    address = f"/proposals/{chosen['id']}/price"
    for price, status, code in (
        (chosen["now_fils"], 422, "same_price"),
        (chosen["new_fils"] + 1, 422, "not_on_the_ladder"),
        (too_far["price_fils"], 409, "largest_step"),
        (0, 422, "greater_than"),
    ):
        answer = manager.put(address, {"price_fils": price})
        assert answer.status_code == status
        assert answer.json()["errors"][0]["code"] == code
    assert manager.put(address, {"price_fils": 995, "colour": "red"}).status_code == 422
    decide(manager, [chosen["id"]])
    assert manager.put(address, {"price_fils": 995}).json()["code"] == "already_decided"


def test_new_rules_count_for_what_is_open_already(manager: Visitor) -> None:
    """Somebody makes the largest step smaller at noon: what was proposed in the night may be too far now."""
    ids = [one["id"] for one in queue(manager)["items"]]
    steps = {one["id"]: abs(one["change_percent"]) for one in queue(manager)["items"]}
    set_rules(manager.desk, largest_step_percent=4)
    page = manager.get(f"/proposals/{max(steps, key=lambda one: steps[one])}").json()
    option = next(o for o in page["options"] if o["price_fils"] == page["proposal"]["new_fils"])
    assert option["stopped_by"] == "largest_step"
    told = decide(manager, ids)
    for one in told["results"]:
        assert one["done"] == (steps[one["id"]] <= 4)
        assert one["rule"] == (None if one["done"] else "largest_step")
    assert 0 < told["done"] < len(ids)


# ---------------------------------------------------------------- yes or no


def test_a_yes_plans_the_change_for_the_next_morning(manager: Visitor) -> None:
    chosen = queue(manager)["items"][:3]
    told = decide(manager, [one["id"] for one in chosen], note="For Ramadan.")
    assert (told["done"], told["refused"]) == (3, 0)
    changes = {one.proposal_id: one for one in PriceChange.objects.filter(desk=manager.desk)}
    for one in chosen:
        change = changes[one["id"]]
        assert (change.old_fils, change.new_fils, change.starts) == (
            one["now_fils"],
            one["new_fils"],
            FIRST_DAY + ONE_DAY,
        )
        assert (change.state, change.source, change.by, change.note, change.labels) == (
            "planned",
            "proposal",
            "Omar Siddiqui",
            "For Ramadan.",
            5,
        )
    line = Log.objects.get(action="prices_approved")
    assert (line.count, line.fils) == (3, sum(one["gain"]["value"] for one in chosen))
    assert line.product_id is None


def test_a_decision_about_one_names_it_in_the_log(manager: Visitor) -> None:
    one = queue(manager)["items"][0]
    decide(manager, [one["id"]], "reject", reason="supplier_talks", note="Wait for Friday.")
    line = Log.objects.get(action="prices_rejected")
    assert (line.product_id, line.cluster_id, line.old_fils, line.new_fils, line.reason, line.note) == (
        one["product_id"],
        one["cluster_id"],
        one["now_fils"],
        one["new_fils"],
        "supplier_talks",
        "Wait for Friday.",
    )
    assert not PriceChange.objects.exists()


def test_each_one_is_looked_at_on_its_own(manager: Visitor) -> None:
    """One that cannot be done does not stop the others, and the answer says for each one why, in the order asked."""
    fresh, taken, late, against = [one["id"] for one in queue(manager)["items"][:4]]
    decide(manager, [taken], "reject")
    Proposal.objects.filter(pk=late).update(state="expired")
    row = Proposal.objects.get(pk=against)
    ProductNow.objects.filter(desk=manager.desk, product_id=row.product_id).update(cost_fils=row.new_fils)
    told = decide(manager, [taken, late, 987654321, against, fresh, fresh])
    rule = "least_margin" if row.new_fils < row.now_fils else None
    assert [(one["id"], one["problem"], one["rule"]) for one in told["results"]] == [
        (taken, "already_decided", None),
        (late, "too_late", None),
        (987654321, "not_found", None),
        (against, "against_a_rule", "least_margin") if rule else (against, None, None),
        (fresh, None, None),
    ]
    assert Proposal.objects.get(pk=fresh).state == "approved"


def test_nothing_done_is_nothing_in_the_log(manager: Visitor) -> None:
    one = queue(manager)["items"][0]["id"]
    decide(manager, [one])
    assert decide(manager, [one])["results"][0]["problem"] == "already_decided"
    assert Log.objects.filter(action="prices_approved").count() == 1
    assert PriceChange.objects.count() == 1


def test_the_labels_of_a_night_go_to_the_most_valuable_ones(manager: Visitor) -> None:
    items = queue(manager)["items"]
    of_one_cluster = [one for one in items if one["cluster_id"] == items[0]["cluster_id"]]
    assert len(of_one_cluster) >= 7
    set_rules(manager.desk, labels_per_night=5)
    ProductNow.objects.filter(desk=manager.desk).update(
        rivals_fils=[0, 0, 0]
    )  # so that no other rule says no
    # asked for with the least valuable one first
    told = decide(manager, [one["id"] for one in reversed(of_one_cluster)])
    assert [one["done"] for one in reversed(told["results"])] == [True] * 5 + [False] * (
        len(of_one_cluster) - 5
    )
    assert {one["rule"] for one in told["results"] if not one["done"]} == {"labels_per_night"}


def test_a_reason_belongs_to_a_no(manager: Visitor) -> None:
    one = queue(manager)["items"][0]["id"]
    for decision in ("approve", "reopen"):
        body = {"ids": [one], "decision": decision, "reason": "too_risky"}
        assert manager.post("/proposals/decide", body).status_code == 422
    assert manager.post("/proposals/decide", {"ids": [], "decision": "approve"}).status_code == 422
    assert manager.post("/proposals/decide", {"ids": [1] * 501, "decision": "approve"}).status_code == 422


def test_a_yes_and_a_no_can_be_undone_on_the_same_day(manager: Visitor) -> None:
    before = queue(manager)
    yes, no, untouched = [one["id"] for one in before["items"][:3]]
    decide(manager, [yes])
    decide(manager, [no], "reject", reason="too_risky")
    told = decide(manager, [yes, no, untouched], "reopen")
    assert told["done"] == 3
    assert queue(manager) == before
    assert not PriceChange.objects.exists()
    assert Log.objects.get(action="prices_reopened").count == 2
    decide(manager, [yes])  # and decided once more
    assert PriceChange.objects.get().state == "planned"


def test_after_the_night_a_proposal_is_over(manager: Visitor) -> None:
    live: Any = memory.take(manager.desk)
    yes, other = [one["id"] for one in queue(manager)["items"][:2]]
    decide(manager, [yes])
    end_day(manager.desk, live)
    assert [one["problem"] for one in decide(manager, [yes, other], "reopen")["results"]] == ["too_late"] * 2
    assert decide(manager, [other])["results"][0]["problem"] == "too_late"
    assert Proposal.objects.get(pk=other).state == "expired"
    assert manager.put(f"/proposals/{other}/price", {"price_fils": 995}).json()["code"] == "too_late"
    new = queue(manager)
    assert {one["starts"] for one in new["items"]} == {(FIRST_DAY + 2 * ONE_DAY).isoformat()}


def test_while_the_night_is_worked_out_nothing_can_be_decided(manager: Visitor) -> None:
    one = queue(manager)["items"][0]["id"]
    Desk.objects.filter(pk=manager.desk.pk).update(closing=True)
    answer = manager.post("/proposals/decide", {"ids": [one], "decision": "approve"})
    assert (answer.status_code, answer.json()["code"]) == (409, "too_late")
    assert manager.put(f"/proposals/{one}/price", {"price_fils": 995}).json()["code"] == "too_late"
    assert Proposal.objects.get(pk=one).state == "open"


@pytest.mark.django_db(transaction=True)
def test_two_people_at_the_same_moment_and_one_of_them_wins() -> None:
    desk = new_desk()
    fill(desk)
    # Few enough that no rule stands against approving them together: the first one gets all of them, whoever it is.
    ids = list(Proposal.objects.filter(desk=desk).order_by("pk").values_list("pk", flat=True)[:8])
    ready, answers = threading.Barrier(2), {}

    def say(decision: str) -> None:
        body = DecideProposals.model_validate({"ids": ids, "decision": decision})
        ready.wait()
        try:
            answers[decision] = proposals.decide(Visit(desk, "manager", None, ""), body)
        finally:
            connection.close()

    people = [threading.Thread(target=say, args=(decision,)) for decision in ("approve", "reject")]
    for one in people:
        one.start()
    for one in people:
        one.join(timeout=20)
    winner, loser = sorted(answers.values(), key=lambda one: -one.done)
    assert (winner.done, winner.refused) == (len(ids), 0)
    assert (loser.done, loser.refused) == (0, len(ids))
    assert {one.problem for one in loser.results} == {"already_decided"}
    assert Log.objects.filter(desk=desk).count() == 1
