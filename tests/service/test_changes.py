"""Decided prices on their way: planned, on the shelf in the coming night, taken back."""

from typing import Any

import pytest

from science.catalogue import catalogue
from tests.science.made_up import made_up
from tests.service.conftest import Visitor, Visits
from tests.service.evening import end_day, fill
from tests.service.test_proposals import decide, queue, set_rules
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desks.models import Desk, Experiment, Label, Log, PriceChange, ProductNow, Proposal
from thaman.night.fake import FakeLive


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


@pytest.fixture
def live(manager: Visitor) -> FakeLive:
    return fill(manager.desk)


def changes(visitor: Visitor) -> list[dict[str, Any]]:
    told: list[dict[str, Any]] = visitor.get("/changes").json()["items"]
    return told


def take_back(visitor: Visitor, change_id: int, **body: Any) -> Any:
    return visitor.post(f"/changes/{change_id}/take-back", {"reason": "customer_trust", **body})


def approved(visitor: Visitor, how_many: int = 1) -> list[dict[str, Any]]:
    """The first proposals of the queue, approved."""
    chosen: list[dict[str, Any]] = queue(visitor)["items"][:how_many]
    decide(visitor, [one["id"] for one in chosen])
    return chosen


def on_the_shelf(visitor: Visitor, product_id: int, cluster_id: int) -> int:
    row = ProductNow.objects.get(desk=visitor.desk, product_id=product_id)
    return int(row.prices_fils[cluster_id - 1])


def test_a_planned_change_goes_to_the_labels_in_the_night(manager: Visitor, live: FakeLive) -> None:
    first, second = approved(manager, 2)
    planned = changes(manager)
    assert [one["id"] for one in planned] == sorted((one["id"] for one in planned), reverse=True)
    assert {(one["state"], one["labels"], one["labels_right"], one["starts"]) for one in planned} == {
        ("planned", 5, 0, (FIRST_DAY + ONE_DAY).isoformat())
    }
    assert on_the_shelf(manager, first["product_id"], first["cluster_id"]) == first["now_fils"]

    end_day(manager.desk, live)
    there = changes(manager)
    assert {(one["state"], one["labels_right"], one["labels_silent"]) for one in there} == {
        ("on_shelf", 5, 0)
    }
    for one in (first, second):
        assert on_the_shelf(manager, one["product_id"], one["cluster_id"]) == one["new_fils"]


def test_labels_that_do_not_answer_are_counted_until_they_are_right(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    end_day(manager.desk, live)
    change = PriceChange.objects.get()
    stores = [store for store in range(1, 21) if (store - 1) % 4 + 1 == 1][:3]
    for store_id, tries, mended in zip(stores, (3, None, None), (False, False, True), strict=True):
        Label.objects.create(
            desk=manager.desk,
            store_id=store_id,
            product_id=one["product_id"],
            change=change,
            shows_fils=one["now_fils"],
            should_fils=one["new_fils"],
            till_fils=min(one["now_fils"], one["new_fils"]),
            since=manager.desk.day,
            answers_on_try=tries,
            mended=mended,
        )
    in_the_morning = changes(manager)[0]
    assert (in_the_morning["labels_right"], in_the_morning["labels_silent"]) == (3, 0)  # two are asked again
    Desk.objects.filter(pk=manager.desk.pk).update(seconds_before=60)
    at_noon = changes(manager)[0]
    assert (at_noon["labels"], at_noon["labels_right"], at_noon["labels_silent"]) == (5, 4, 1)


def test_a_planned_change_is_gone_at_once(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    change = changes(manager)[0]
    told = take_back(manager, change["id"], note="The wrong one.").json()
    assert (told["id"], told["state"], told["reason"], told["note"]) == (
        change["id"],
        "taken_back",
        "customer_trust",
        "The wrong one.",
    )
    assert Proposal.objects.get(pk=one["id"]).state == "open"
    line = Log.objects.get(action="price_taken_back")
    assert (line.old_fils, line.new_fils, line.reason) == (one["new_fils"], one["now_fils"], "customer_trust")
    decide(manager, [one["id"]])  # it can be decided again, and is a change of its own then
    assert [each["state"] for each in changes(manager)] == ["planned", "taken_back"]

    end_day(manager.desk, live)
    assert on_the_shelf(manager, one["product_id"], one["cluster_id"]) == one["new_fils"]
    assert [each["state"] for each in changes(manager)] == ["on_shelf", "taken_back"]


def test_a_price_on_the_shelf_comes_back_in_the_coming_night(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    end_day(manager.desk, live)
    change = changes(manager)[0]
    way_back = take_back(manager, change["id"], reason="bad_moment").json()
    assert (way_back["source"], way_back["state"], way_back["old_fils"], way_back["new_fils"]) == (
        "take_back",
        "planned",
        one["new_fils"],
        one["now_fils"],
    )
    assert way_back["starts"] == (FIRST_DAY + 2 * ONE_DAY).isoformat()
    # until the night it is still on the shelf, though nobody wants it any more
    assert on_the_shelf(manager, one["product_id"], one["cluster_id"]) == one["new_fils"]
    assert {each["id"]: each["state"] for each in changes(manager)} == {
        change["id"]: "taken_back",
        way_back["id"]: "planned",
    }
    assert take_back(manager, change["id"]).json()["code"] == "already_decided"

    end_day(manager.desk, live)
    assert on_the_shelf(manager, one["product_id"], one["cluster_id"]) == one["now_fils"]
    assert changes(manager)[0]["state"] == "on_shelf"


def test_the_way_back_can_be_taken_back_too(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    end_day(manager.desk, live)
    change = changes(manager)[0]
    way_back = take_back(manager, change["id"]).json()
    take_back(manager, way_back["id"])
    assert {each["id"]: each["state"] for each in changes(manager)} == {
        change["id"]: "on_shelf",
        way_back["id"]: "taken_back",
    }
    end_day(manager.desk, live)
    assert on_the_shelf(manager, one["product_id"], one["cluster_id"]) == one["new_fils"]


def test_only_the_newest_price_of_a_product_can_go_back(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    end_day(manager.desk, live)
    older = changes(manager)[0]
    PriceChange.objects.create(
        desk=manager.desk,
        product_id=one["product_id"],
        cluster_id=one["cluster_id"],
        old_fils=one["new_fils"],
        new_fils=one["now_fils"] + 100,
        starts=FIRST_DAY + 2 * ONE_DAY,
        decided_on=FIRST_DAY + ONE_DAY,
        by="Omar Siddiqui",
    )
    answer = take_back(manager, older["id"])
    assert (answer.status_code, answer.json()["code"]) == (409, "replaced")


def test_a_price_in_an_experiment_stays(manager: Visitor, live: FakeLive) -> None:
    one = approved(manager)[0]
    end_day(manager.desk, live)
    Experiment.objects.create(
        desk=manager.desk,
        product_id=one["product_id"],
        a_fils=one["new_fils"],
        a_by_cluster=[one["new_fils"]] * 4,
        b_fils=one["now_fils"],
        pairs=[[1, 5]],
        starts=FIRST_DAY + 2 * ONE_DAY,
        days=14,
        promised_fils=1,
        promised_low_fils=0,
        promised_high_fils=2,
        started_by="Layla Haddad",
    )
    answer = take_back(manager, changes(manager)[0]["id"])
    assert (answer.status_code, answer.json()["code"]) == (409, "in_experiment")


def test_the_way_back_of_a_cheaper_rice_needs_the_permission(manager: Visitor, live: FakeLive) -> None:
    """The old price would be a rise, and the price of rice may only rise with the permission of the Ministry."""
    rice = next(one.id for one in catalogue().products if one.permission == "rice")
    change = PriceChange.objects.create(
        desk=manager.desk,
        product_id=rice,
        cluster_id=1,
        old_fils=1595,
        new_fils=1495,
        starts=FIRST_DAY,
        decided_on=FIRST_DAY - ONE_DAY,
        state="on_shelf",
        by="Omar Siddiqui",
    )
    answer = take_back(manager, change.pk)
    assert (answer.status_code, answer.json()["code"]) == (409, "against_a_rule")
    assert answer.json()["errors"][0]["code"] == "permission"
    set_rules(manager.desk, allow_rises_with_permission=True)
    assert take_back(manager, change.pk).status_code == 200


def test_no_new_price_is_proposed_while_one_is_on_its_way(manager: Visitor, live: FakeLive) -> None:
    """A change that comes to the shelf tomorrow is not in the books of tonight."""
    one = approved(manager)[0]
    place = {"product_id": one["product_id"], "cluster_id": one["cluster_id"]}
    end_day(manager.desk, live)
    assert not Proposal.objects.filter(desk=manager.desk, **place, state="open").exists()


def test_the_gain_is_counted_after_each_whole_week(manager: Visitor, live: FakeLive) -> None:
    live.learned = made_up(books=live.books)
    approved(manager, 2)
    end_day(manager.desk, live)
    for _ in range(6):
        end_day(manager.desk, live)
        assert {one["gain_so_far"] for one in changes(manager)} == {None}
    end_day(manager.desk, live)
    after_a_week = [one["gain_so_far"] for one in changes(manager)]
    assert all(one["low"] <= one["value"] <= one["high"] for one in after_a_week)
    for _ in range(7):
        end_day(manager.desk, live)
    after_two = [one["gain_so_far"] for one in changes(manager)]
    assert [one["value"] / 2 for one in after_two] == pytest.approx(
        [one["value"] for one in after_a_week], rel=0.001
    )


def test_what_a_price_leaves_to_others_is_part_of_its_gain(manager: Visitor, live: FakeLive) -> None:
    """As in the gain of the proposal: a cut makes room for prices of its category that go up."""
    live.learned = made_up(books=live.books)
    with_room, without = queue(manager)["items"][:2]
    proposal = Proposal.objects.get(pk=with_room["id"])
    for option in proposal.details["options"]:
        option["room_fils"], option["visits_fils"] = 40_000, 2_000
    proposal.save(update_fields=["details"])
    decide(manager, [with_room["id"], without["id"]])
    kept = PriceChange.objects.filter(desk=manager.desk, proposal_id__in=[with_room["id"], without["id"]])
    assert dict(kept.values_list("proposal_id", "room_fils")) == {with_room["id"]: 42_000, without["id"]: 0}
    end_day(manager.desk, live)
    for _ in range(7):
        end_day(manager.desk, live)
    by_product = {(one["product_id"], one["cluster_id"]): one for one in changes(manager)}
    told = by_product[with_room["product_id"], with_room["cluster_id"]]
    kept.filter(proposal_id=with_room["id"]).update(room_fils=0)
    for _ in range(7):
        end_day(manager.desk, live)
    alone = next(one for one in changes(manager) if one["id"] == told["id"])["gain_so_far"]["value"] / 2
    assert told["gain_so_far"]["value"] - 42_000 == pytest.approx(alone, rel=0.001)
    back = take_back(manager, told["id"]).json()
    assert PriceChange.objects.get(pk=back["id"]).room_fils == 0


def test_a_proposal_that_nobody_looked_at_is_over_the_next_day(manager: Visitor, live: FakeLive) -> None:
    ids = [one["id"] for one in queue(manager)["items"]]
    end_day(manager.desk, live)
    told = decide(manager, ids[:3])
    assert {one["problem"] for one in told["results"]} == {"too_late"}
    assert queue(manager, state="expired")["items"][0]["state"] == "expired"
    assert not set(ids) & {one["id"] for one in queue(manager)["items"]}


def test_what_nobody_has_is_not_found(manager: Visitor, live: FakeLive, visit: Visits) -> None:
    approved(manager)
    stranger = visit("manager")
    assert take_back(stranger, changes(manager)[0]["id"]).status_code == 404
    assert take_back(manager, 987654321).status_code == 404
    assert changes(stranger) == []
