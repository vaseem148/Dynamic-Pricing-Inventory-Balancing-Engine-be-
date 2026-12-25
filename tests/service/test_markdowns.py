"""Plans for packs that go off soon: approved ones go on every evening, rejected ones do not come back."""

from typing import Any

import numpy as np
import pytest

from science.catalogue.arrays import shelf
from science.types import MarkdownPlan
from tests.service.conftest import Visitor, Visits
from tests.service.evening import end_day, fill
from tests.service.test_proposals import set_rules
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desk import night
from thaman.desks.models import Desk, Log, Markdown, SalesDay
from thaman.night.fake import FakeLive


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


@pytest.fixture
def every_plan_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also those that are worth so little that the desk would not ask."""
    monkeypatch.setattr(night, "ROUTINE_BELOW_FILS", 0)


@pytest.fixture
def live(manager: Visitor, every_plan_waits: None) -> FakeLive:
    return fill(manager.desk)


def plans(visitor: Visitor, **query: Any) -> list[dict[str, Any]]:
    told: list[dict[str, Any]] = visitor.get("/markdowns", **query).json()["items"]
    return told


def decide(visitor: Visitor, ids: list[int], decision: str = "approve") -> dict[str, Any]:
    answer = visitor.post("/markdowns/decide", {"ids": ids, "decision": decision})
    assert answer.status_code == 200, answer.content
    told: dict[str, Any] = answer.json()
    return told


def with_days_left(visitor: Visitor, days: int) -> dict[str, Any]:
    return next(one for one in plans(visitor) if one["days_left"] == days)


def test_the_list_begins_with_the_most_valuable_plan(manager: Visitor, live: FakeLive) -> None:
    told = manager.get("/markdowns").json()
    worth = [one["gain_over_nothing_fils"] for one in told["items"]]
    assert len(worth) > 50
    assert worth == sorted(worth, reverse=True)
    assert (told["open"], told["worth_fils"]) == (len(worth), sum(worth))
    for one in told["items"]:
        first = one["steps"][0]
        assert first["day"] == FIRST_DAY.isoformat()
        assert one["steps"][-1]["day"] == one["last_day"]
        assert one["days_left"] == len(one["steps"])


def test_a_store_manager_sees_and_decides_for_the_own_store(
    manager: Visitor, live: FakeLive, visit: Visits
) -> None:
    everything = plans(manager)
    keeper = visit("store", desk=manager.desk, store_id=3)
    mine, others = (
        [one["id"] for one in everything if (one["store_id"] == 3) is own] for own in (True, False)
    )
    assert mine and others
    assert [one["id"] for one in plans(keeper)] == mine
    assert [one["id"] for one in plans(manager, store_id=3)] == mine
    assert keeper.get("/markdowns", store_id=4).json()["code"] == "not_your_store"
    assert keeper.get(f"/markdowns/{others[0]}").status_code == 403
    assert keeper.get(f"/markdowns/{mine[0]}").status_code == 200
    told = decide(keeper, [mine[0], others[0]])
    assert [(one["done"], one["problem"]) for one in told["results"]] == [(True, None), (False, "not_yours")]
    line = Log.objects.get(action="markdowns_approved")
    assert (line.count, line.store_id, line.name) == (1, 3, "Elena Petrova")


def test_the_page_of_a_plan(manager: Visitor, live: FakeLive) -> None:
    one = plans(manager)[0]
    page = manager.get(f"/markdowns/{one['id']}").json()
    assert page["markdown"] == one
    ways = {way["code"]: way["money_fils"] for way in page["ways"]}
    assert one["money_fils"] == ways["plan"]
    assert one["gain_over_nothing_fils"] == ways["plan"] - ways["nothing"]
    assert one["gain_over_usual_fils"] == ways["plan"] - ways["usual"]
    assert sum(chance["percent"] for chance in page["left_at_the_end"]) == pytest.approx(100, abs=0.5)
    assert manager.get("/markdowns/987654321").status_code == 404


def off_today(desk: Desk) -> dict[tuple[int, int, int], int]:
    """What the shoppers of today get off: by product, store and days left."""
    desk.refresh_from_db()
    percent, goods = night.markdowns_for(desk, desk.day), shelf()
    return {
        (int(goods.fresh[row]) + 1, int(store) + 1, int(age) + 1): int(percent[row, store, age])
        for row, store, age in np.argwhere(percent)
    }


def test_an_approved_plan_counts_from_the_same_day(manager: Visitor, live: FakeLive) -> None:
    assert off_today(manager.desk) == {}
    one = with_days_left(manager, 1)
    decide(manager, [one["id"]])
    place = (one["product_id"], one["store_id"], 1)
    assert off_today(manager.desk) == {place: one["steps"][0]["percent_off"]}
    sales = live.books.days
    end_day(manager.desk, live)
    row = int(shelf().fresh_row[one["product_id"] - 1])
    assert live.books.reduced[row, one["store_id"] - 1, sales] > 0


def test_it_goes_on_every_evening_until_the_last_day(manager: Visitor, live: FakeLive) -> None:
    one = with_days_left(manager, 2)
    decide(manager, [one["id"]])
    first = off_today(manager.desk)
    assert list(first) == [(one["product_id"], one["store_id"], 2)]
    end_day(manager.desk, live)
    row = Markdown.objects.get(pk=one["id"])
    assert (row.state, row.made_on) == ("approved", FIRST_DAY + ONE_DAY)
    second = off_today(manager.desk)
    assert list(second) == [(one["product_id"], one["store_id"], 1)]
    # once a sticker is on the pack, it never becomes dearer again
    assert max(second.values()) >= max(first.values())
    end_day(manager.desk, live)
    assert Markdown.objects.get(pk=one["id"]).state == "over"
    assert not [key for key in off_today(manager.desk) if key[:2] == (one["product_id"], one["store_id"])]


def test_nobody_is_asked_about_a_plan_worth_little(manager: Visitor) -> None:
    live = fill(manager.desk)
    everything = Markdown.objects.filter(desk=manager.desk)
    small = everything.filter(gain_over_nothing_fils__lt=night.ROUTINE_BELOW_FILS)
    large = everything.filter(gain_over_nothing_fils__gte=night.ROUTINE_BELOW_FILS)
    assert small and large
    assert {(one.state, one.decided_by, one.decided_on) for one in small} == {
        ("approved", night.BY_ITSELF, FIRST_DAY)
    }
    assert {(one.state, one.decided_by, one.decided_on) for one in large} == {("open", None, None)}
    # they are carried out today, and nobody has to agree with them
    assert len(off_today(manager.desk)) == len([one for one in small if one.steps[0]["percent_off"]])
    one = small.filter(last_day__gt=FIRST_DAY + ONE_DAY).first()
    assert one is not None
    assert decide(manager, [one.pk], "reopen")["done"] == 1
    assert decide(manager, [one.pk], "reject")["done"] == 1
    end_day(manager.desk, live)
    one.refresh_from_db()
    assert (one.state, one.decided_by) == ("rejected", "Omar Siddiqui")
    # the others go on by themselves, and say so
    going = everything.filter(state="approved", made_on=FIRST_DAY + ONE_DAY)
    assert {one.decided_by for one in going} == {night.BY_ITSELF}


def finds_nothing(live: FakeLive, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """From now on the science has no plan for any packs. Gives back what it was allowed to take off."""
    seen: list[Any] = []

    def plan_markdowns(rules: Any, **limits: Any) -> tuple[MarkdownPlan, ...]:
        seen.append((limits["floor"], limits["ceiling"]))
        return ()

    monkeypatch.setattr(live, "plan_markdowns", plan_markdowns)
    return seen


def test_the_science_is_told_what_was_approved(
    manager: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never less off than yesterday, never more than the person has seen; for everything else, what the rules say."""
    one = with_days_left(manager, 3)
    decide(manager, [one["id"]])
    seen = finds_nothing(live, monkeypatch)
    end_day(manager.desk, live)
    floor, ceiling = seen[0]
    place = (int(shelf().fresh_row[one["product_id"] - 1]), one["store_id"] - 1, 1)
    assert floor[place] == one["steps"][0]["percent_off"]
    assert ceiling[place] == max(step["percent_off"] for step in one["steps"])
    floor[place], ceiling[place] = 0, 60
    assert (floor.max(), ceiling.min(), ceiling.max()) == (0, 60, 60)
    # The science had nothing new to say, but the packs are there: the plan of yesterday goes on.
    left = Markdown.objects.get(pk=one["id"])
    assert left.state == "approved"
    assert left.units == int(live.stock()[1][place])
    assert off_today(manager.desk)[one["product_id"], one["store_id"], 2] == one["steps"][1]["percent_off"]


def test_a_rejected_plan_does_not_come_back_for_the_same_packs(manager: Visitor, live: FakeLive) -> None:
    one = with_days_left(manager, 3)
    decide(manager, [one["id"]], "reject")
    end_day(manager.desk, live)
    same = Markdown.objects.filter(
        desk=manager.desk, store_id=one["store_id"], product_id=one["product_id"], last_day=one["last_day"]
    )
    assert [plan.state for plan in same] == ["rejected"]
    assert off_today(manager.desk) == {}
    assert one["id"] not in {each["id"] for each in plans(manager)}  # nothing can be done about it any more


def test_a_plan_that_was_not_needed_yesterday_is_open_again(
    manager: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The packs sold well for a day, then badly."""
    one = with_days_left(manager, 3)
    with monkeypatch.context() as patched:
        finds_nothing(live, patched)
        end_day(manager.desk, live)
    assert plans(manager) == []
    end_day(manager.desk, live)
    packs = ("store_id", "product_id", "last_day")
    again = next(
        each for each in plans(manager) if [each[name] for name in packs] == [one[name] for name in packs]
    )
    assert (again["state"], again["days_left"]) == ("open", 1)


def test_each_one_is_looked_at_on_its_own(manager: Visitor, live: FakeLive) -> None:
    first, second, third, fourth = [one["id"] for one in plans(manager)[:4]]
    decide(manager, [first])
    Markdown.objects.filter(pk=second).update(state="over")
    told = decide(manager, [first, second, 987654321, third, third])
    assert [(one["id"], one["problem"]) for one in told["results"]] == [
        (first, "already_decided"),
        (second, "too_late"),
        (987654321, "not_found"),
        (third, None),
    ]
    set_rules(manager.desk, largest_markdown_percent=5)
    assert decide(manager, [fourth])["results"][0]["problem"] == "against_a_rule"
    assert decide(manager, [fourth], "reject")["done"] == 1


def test_a_decision_can_be_undone_on_its_day(manager: Visitor, live: FakeLive) -> None:
    yes = with_days_left(manager, 3)["id"]
    no = next(one["id"] for one in plans(manager) if one["days_left"] == 3 and one["id"] != yes)
    decide(manager, [yes])
    decide(manager, [no], "reject")
    assert decide(manager, [yes, no], "reopen")["done"] == 2
    assert {one["state"] for one in plans(manager) if one["id"] in {yes, no}} == {"open"}
    assert off_today(manager.desk) == {}
    assert Log.objects.get(action="markdowns_reopened").count == 2

    decide(manager, [yes])
    end_day(manager.desk, live)  # the stickers are on the packs now
    assert decide(manager, [yes], "reopen")["results"][0]["problem"] == "too_late"


def test_what_was_thrown_away_last_week(manager: Visitor, live: FakeLive) -> None:
    """A desk on its first morning has the days of the first evening, on which the old rule was in force."""
    before = SalesDay.objects.filter(desk__template=True, day__lt=FIRST_DAY)
    assert before.update(wasted_fils=[1000 * store for store in range(20)]) >= 28
    told = manager.get("/markdowns").json()
    assert told["wasted_last_week_fils"] == told["wasted_old_rule_fils"] == 7 * 190_000
    assert manager.get("/markdowns", store_id=5).json()["wasted_last_week_fils"] == 7 * 4_000
