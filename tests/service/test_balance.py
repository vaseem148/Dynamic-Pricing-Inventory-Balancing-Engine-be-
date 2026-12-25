"""Lorries between the stores: approved in the day, gone in the night, on sale in the morning."""

from typing import Any

import pytest

from science.catalogue.arrays import shelf as goods
from science.types import S
from tests.service.conftest import Visitor, Visits
from tests.service.evening import end_day, fill
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desk import night
from thaman.desks.models import Log, Lorry
from thaman.night.fake import FakeLive


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


@pytest.fixture
def live(manager: Visitor) -> FakeLive:
    return fill(manager.desk)


def balance(visitor: Visitor) -> dict[str, Any]:
    answer = visitor.get("/balance")
    assert answer.status_code == 200
    told: dict[str, Any] = answer.json()
    return told


def decide(visitor: Visitor, ids: list[int], decision: str = "approve") -> dict[str, Any]:
    answer = visitor.post("/balance/decide", {"ids": ids, "decision": decision})
    assert answer.status_code == 200, answer.content
    told: dict[str, Any] = answer.json()
    return told


def test_the_page_tells_what_tonight_would_bring(manager: Visitor, live: FakeLive) -> None:
    told = balance(manager)
    tonight = told["lorries"]
    assert len(tonight) == 5
    assert {(one["state"], one["leaves"]) for one in tonight} == {("open", FIRST_DAY.isoformat())}
    assert told["gain_fils"] == sum(one["gain_fils"] for one in tonight)
    assert told["cost_fils"] == sum(one["cost_fils"] for one in tonight)
    assert told["units"] == sum(line["units"] for one in tonight for line in one["lines"])
    assert told["kilometres"] == pytest.approx(sum(one["kilometres"] for one in tonight), abs=0.1)
    assert [one["store_id"] for one in told["stores"]] == list(range(1, S + 1))
    assert told["empty_shelf_percent"] < told["empty_shelf_without_percent"]
    for one in tonight:
        assert one["gain_fils"] == sum(line["gain_fils"] for line in one["lines"]) - one["cost_fils"]
        assert one["crates"] == pytest.approx(sum(line["crates"] for line in one["lines"]), abs=0.1)
    for case in told["cases"]:
        ways = {"move": case["move_fils"], "mark_down": case["mark_down_fils"], "wait": case["wait_fils"]}
        assert ways[case["choice"]] is not None


def test_a_lorry_that_somebody_refused_is_not_counted(manager: Visitor, live: FakeLive) -> None:
    before = balance(manager)
    no = before["lorries"][0]
    decide(manager, [no["id"]], "reject")
    after = balance(manager)
    assert after["gain_fils"] == before["gain_fils"] - no["gain_fils"]
    assert [one["state"] for one in after["lorries"] if one["id"] == no["id"]] == ["rejected"]


def test_an_approved_lorry_brings_its_packs_in_the_night(manager: Visitor, live: FakeLive) -> None:
    yes, no, untouched, *_ = balance(manager)["lorries"]
    told = decide(manager, [yes["id"]])
    assert (told["done"], told["refused"]) == (1, 0)
    decide(manager, [no["id"]], "reject")
    line = Log.objects.get(action="lorries_approved")
    assert (line.count, line.fils, line.store_id) == (1, yes["gain_fils"], yes["from_store_id"])
    assert {
        (move.from_store + 1, move.to_store + 1) for move in night.moves_for(manager.desk, FIRST_DAY)
    } == {(yes["from_store_id"], yes["to_store_id"])}

    news = end_day(manager.desk, live)
    states = {one.pk: one.state for one in Lorry.objects.filter(leaves=FIRST_DAY)}
    assert (states[yes["id"]], states[no["id"]], states[untouched["id"]]) == ("arrived", "rejected", "over")
    there = next(one for one in balance(manager)["lorries"] if one["id"] == yes["id"])
    assert [(one["code"], one["count"], one["fils"]) for one in news] == [
        ("lorries_arrived", 1, there["gain_fils"])
    ]
    # the lorries of this evening come first, then the one of this morning, which is not in tonight's sums
    assert balance(manager)["lorries"][-1]["id"] == yes["id"]
    assert balance(manager)["gain_fils"] == sum(
        one["gain_fils"]
        for one in balance(manager)["lorries"]
        if one["leaves"] == (FIRST_DAY + ONE_DAY).isoformat()
    )


def test_a_lorry_takes_what_is_left_in_the_evening(manager: Visitor, live: FakeLive) -> None:
    """The plan is of the morning. What was sold during the day cannot leave."""
    yes, line = next(
        (lorry, line)
        for lorry in balance(manager)["lorries"]
        for line in lorry["lines"]
        if goods().fresh_row[line["product_id"] - 1] < 0
    )
    decide(manager, [yes["id"]])
    shelf = (line["product_id"] - 1, yes["from_store_id"] - 1)
    live._stock[shelf] = 12
    end_day(manager.desk, live)
    assert live.sales is not None
    left = 12 - int(live.sales.units[shelf])
    assert 0 < left < min(12, line["units"])
    after = Lorry.objects.get(pk=yes["id"])
    came = [one for one in after.lines if one["product_id"] == line["product_id"]]
    assert [one["units"] for one in came] == [left]
    assert came[0]["gain_fils"] == round(line["gain_fils"] * left / line["units"])
    assert after.gain_fils == sum(one["gain_fils"] for one in after.lines) - after.cost_fils


def test_a_store_manager_decides_about_both_ends(manager: Visitor, live: FakeLive, visit: Visits) -> None:
    lorry = balance(manager)["lorries"][0]
    sender = visit("store", desk=manager.desk, store_id=lorry["from_store_id"])
    receiver = visit("store", desk=manager.desk, store_id=lorry["to_store_id"])
    stranger = visit(
        "store",
        desk=manager.desk,
        store_id=next(s for s in range(1, 21) if s not in {lorry["from_store_id"], lorry["to_store_id"]}),
    )
    assert decide(stranger, [lorry["id"]])["results"][0]["problem"] == "not_yours"
    assert lorry["id"] not in {one["id"] for one in balance(stranger)["lorries"]}
    assert decide(receiver, [lorry["id"]])["done"] == 1
    assert decide(sender, [lorry["id"]], "reject")["results"][0]["problem"] == "already_decided"
    mine = balance(sender)
    assert [one["store_id"] for one in mine["stores"]] == [lorry["from_store_id"]]
    assert {one["store_id"] for one in mine["cases"]} <= {lorry["from_store_id"]}
    assert lorry["id"] in {one["id"] for one in mine["lorries"]}


def test_a_decision_can_be_undone_until_the_night(manager: Visitor, live: FakeLive) -> None:
    yes, no = [one["id"] for one in balance(manager)["lorries"][:2]]
    decide(manager, [yes])
    decide(manager, [no], "reject")
    assert decide(manager, [yes, no], "reopen")["done"] == 2
    assert night.moves_for(manager.desk, FIRST_DAY) == ()
    decide(manager, [yes])
    end_day(manager.desk, live)
    told = decide(manager, [yes, no, 987654321], "reopen")
    assert [one["problem"] for one in told["results"]] == ["too_late", "too_late", "not_found"]
