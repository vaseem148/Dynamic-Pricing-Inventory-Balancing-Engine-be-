"""Price experiments: planned by the worker, started by a person, read every night, ended by whoever comes first."""

from dataclasses import replace
from typing import Any

import pytest
from procrastinate.contrib.django.models import ProcrastinateJob

from science.catalogue import catalogue
from science.decide.experiments import NoExperiment
from science.ladder import nearest
from science.types import S
from tests.service.conftest import Visitor, Visits
from tests.service.evening import end_day, fill
from tests.service.test_proposals import decide, queue, set_rules
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desk import ask, experiments, jobs
from thaman.desks.models import Desk, Experiment, Log, PriceChange, ProductNow, Proposal, Question
from thaman.night import memory
from thaman.night.fake import FakeLive

FREE = [one.id for one in catalogue().products if one.permission is None and not one.known_value]


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


@pytest.fixture
def analyst(visit: Visits, manager: Visitor) -> Visitor:
    return visit("analyst", desk=manager.desk)


@pytest.fixture
def live(manager: Visitor, monkeypatch: pytest.MonkeyPatch) -> FakeLive:
    """With a worker beside it: while the web process waits for an answer, the jobs in the queue are done."""
    market = fill(manager.desk)

    def work(_pause: float) -> None:
        manager.desk.refresh_from_db()
        memory.give_back(manager.desk.pk, market)  # type: ignore[arg-type]
        for job in ProcrastinateJob.objects.filter(task_name="answer_question", status="todo"):
            assert job.lock == f"night {manager.desk.pk}"
            jobs.answer_question(**job.args)

    monkeypatch.setattr(ask, "sleep", work)
    return market


def price_of(visitor: Visitor, product_id: int) -> list[int]:
    return list(ProductNow.objects.get(desk=visitor.desk, product_id=product_id).prices_fils)


def on_the_labels(visitor: Visitor, product_id: int) -> list[int]:
    return list(ProductNow.objects.get(desk=visitor.desk, product_id=product_id).store_prices_fils)


def cheaper(visitor: Visitor, product_id: int) -> int:
    """A price that is a little below today's in every area."""
    return int(nearest(min(price_of(visitor, product_id)) * 0.96))


def wish(visitor: Visitor, product_id: int = FREE[0], days: int = 14, **more: Any) -> dict[str, Any]:
    return {"product_id": product_id, "b_fils": cheaper(visitor, product_id), "days": days, **more}


def started(visitor: Visitor, **body: Any) -> dict[str, Any]:
    answer = visitor.post("/experiments", wish(visitor, **body))
    assert answer.status_code == 201, answer.content
    told: dict[str, Any] = answer.json()
    return told


def stop(visitor: Visitor, experiment_id: int, adopt_b: bool) -> Any:
    return visitor.post(f"/experiments/{experiment_id}/stop", {"adopt_b": adopt_b})


def page(visitor: Visitor, experiment_id: int) -> dict[str, Any]:
    told: dict[str, Any] = visitor.get(f"/experiments/{experiment_id}").json()
    return told


# ---------------------------------------------------------------- the plan


def test_a_plan_shows_who_is_compared_and_changes_nothing(analyst: Visitor, live: FakeLive) -> None:
    plan = analyst.post("/experiments/plan", wish(analyst, days=28)).json()
    clusters = {store.id: store.cluster_id for store in catalogue().stores}
    stores = [pair[side] for pair in plan["pairs"] for side in ("a_store_id", "b_store_id")]
    assert len(set(stores)) == len(stores) == 16
    assert all(clusters[pair["a_store_id"]] == clusters[pair["b_store_id"]] for pair in plan["pairs"])
    assert plan["a_fils"] in price_of(analyst, FREE[0])
    assert plan["visible_after_days"] == 18
    assert plan["promised"]["low"] <= plan["promised"]["value"] <= plan["promised"]["high"]
    assert not Experiment.objects.exists()
    assert not Log.objects.exists()


def test_the_worker_is_asked_once(analyst: Visitor, manager: Visitor, live: FakeLive) -> None:
    """Looking at a plan, looking again and starting it are one question; tomorrow it is a new one."""
    first = analyst.post("/experiments/plan", wish(analyst)).json()
    assert manager.post("/experiments/plan", wish(manager)).json() == first
    started(analyst)
    assert Question.objects.count() == 1
    assert ProcrastinateJob.objects.filter(task_name="answer_question").count() == 1


def test_when_the_worker_is_busy(analyst: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask, "PATIENCE", -1)
    answer = analyst.post("/experiments/plan", wish(analyst))
    assert (answer.status_code, answer.json()["code"]) == (503, "busy")
    assert answer["Retry-After"] == "5"


def test_what_the_science_cannot_compare(
    analyst: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no(*_: Any) -> None:
        raise NoExperiment("In some areas this price is higher than today's, in others lower.")

    monkeypatch.setattr(live, "set_up_experiment", no)
    for path in ("/experiments/plan", "/experiments"):
        answer = analyst.post(path, wish(analyst))
        assert answer.status_code == 422
        assert answer.json()["errors"][0]["code"] == "no_experiment"
        assert "in others lower" in answer.json()["detail"]


def test_a_price_that_cannot_be_tried(analyst: Visitor, live: FakeLive) -> None:
    listed = next(one.id for one in catalogue().products if one.permission and not one.known_value)
    dearer = int(nearest(max(price_of(analyst, listed)) * 1.05))
    too_far = int(nearest(max(price_of(analyst, FREE[0])) * 1.25))
    for body, status, code in (
        ({"product_id": 301}, 422, "unknown"),
        ({"b_fils": 1234}, 422, "not_on_the_ladder"),
        ({"days": 13}, 422, "greater_than_equal"),
        ({"b_fils": too_far}, 409, "largest_step"),
        ({"product_id": listed, "b_fils": dearer}, 409, "permission"),
    ):
        answer = analyst.post("/experiments/plan", {**wish(analyst), **body})
        assert (answer.status_code, answer.json()["errors"][0]["code"]) == (status, code)


# ---------------------------------------------------------------- from start to end


def test_it_starts_in_the_night_in_half_of_the_stores(analyst: Visitor, live: FakeLive) -> None:
    product_id = FREE[0]
    before = on_the_labels(analyst, product_id)
    one = started(analyst)
    assert (one["state"], one["starts"], one["day"], one["effect"], one["verdict"]) == (
        "planned",
        (FIRST_DAY + ONE_DAY).isoformat(),
        0,
        None,
        "too_early",
    )
    assert on_the_labels(analyst, product_id) == before
    line = Log.objects.get(action="experiment_started")
    assert (line.name, line.product_id, line.new_fils, line.count) == (
        "Layla Haddad",
        product_id,
        one["b_fils"],
        14,
    )

    end_day(analyst.desk, live)
    b_stores = {pair["b_store_id"] for pair in page(analyst, one["id"])["pairs"]}
    after = on_the_labels(analyst, product_id)
    for store in range(1, S + 1):
        assert after[store - 1] == (one["b_fils"] if store in b_stores else before[store - 1])
    assert price_of(analyst, product_id) == [before[0], before[5], before[10], before[15]]
    assert analyst.get("/experiments").json()["items"][0]["state"] == "running"


def test_no_other_price_for_its_product(manager: Visitor, live: FakeLive) -> None:
    """Its open proposals are put away, and the night makes no new ones, until it is over."""
    chosen = next(one for one in queue(manager)["items"] if one["product_id"] in FREE)
    product_id = chosen["product_id"]
    one = started(manager, product_id=product_id)
    open_ones = Proposal.objects.filter(desk=manager.desk, product_id=product_id, state="open")
    assert product_id not in {each["product_id"] for each in queue(manager)["items"]}
    assert decide(manager, [chosen["id"]])["results"][0]["problem"] == "too_late"
    for _ in range(7):  # once around the week, so that the review day of its category has come again
        end_day(manager.desk, live)
        assert not open_ones.exists()
    stop(manager, one["id"], adopt_b=False)
    for _ in range(7):
        end_day(manager.desk, live)
        if open_ones.exists():
            return
    pytest.fail("After the experiment there are no proposals for its product.")


def test_day_by_day(analyst: Visitor, live: FakeLive) -> None:
    one = started(analyst)
    end_day(analyst.desk, live)
    assert page(analyst, one["id"])["points"] == []
    seen: list[dict[str, Any]] = []
    for day in range(1, 5):
        end_day(analyst.desk, live)
        told = page(analyst, one["id"])
        assert told["experiment"]["day"] == day
        assert [point["day"] for point in told["points"]] == list(range(1, day + 1))
        assert told["points"][: day - 1] == seen  # what was shown yesterday does not change
        seen = told["points"]
        last = seen[-1]
        assert told["experiment"]["effect"] == {
            "value": last["effect_fils"],
            "low": last["low_fils"],
            "high": last["high_fils"],
        }
        assert last["low_fils"] < last["single_low_fils"] < last["single_high_fils"] < last["high_fils"]


def test_after_its_days_the_price_goes_back_and_can_still_be_taken_over(
    manager: Visitor, live: FakeLive
) -> None:
    product_id = FREE[0]
    before = on_the_labels(manager, product_id)
    one = started(manager)
    for _ in range(1 + 14):
        end_day(manager.desk, live)
    told = page(manager, one["id"])["experiment"]
    assert (told["state"], told["day"], told["adopted"], told["stopped_by"]) == ("finished", 14, None, None)
    assert on_the_labels(manager, product_id) == before

    after = stop(manager, one["id"], adopt_b=True).json()
    assert (after["state"], after["adopted"]) == ("finished", True)
    changes = PriceChange.objects.filter(desk=manager.desk, experiment=one["id"])
    assert {(change.source, change.new_fils, change.state) for change in changes} == {
        ("experiment", one["b_fils"], "planned")
    }
    line = Log.objects.filter(action="experiment_stopped").latest("pk")
    assert (line.reason, line.count) == ("adopted", 14)
    end_day(manager.desk, live)
    assert set(on_the_labels(manager, product_id)) == {one["b_fils"]}
    assert stop(manager, one["id"], adopt_b=False).json()["code"] == "already_decided"


def test_stopped_by_a_person_without_taking_over(analyst: Visitor, live: FakeLive) -> None:
    before = on_the_labels(analyst, FREE[0])
    one = started(analyst)
    for _ in range(3):
        end_day(analyst.desk, live)
    after = stop(analyst, one["id"], adopt_b=False).json()
    assert (after["state"], after["stopped_by"], after["adopted"]) == ("stopped", "person", False)
    assert on_the_labels(analyst, FREE[0]) != before  # the labels change in the night
    end_day(analyst.desk, live)
    assert on_the_labels(analyst, FREE[0]) == before
    assert page(analyst, one["id"])["experiment"]["day"] == 2  # and its last day is not read any more


def test_stopped_and_taken_over_at_once(manager: Visitor, live: FakeLive) -> None:
    one = started(manager)
    for _ in range(3):
        end_day(manager.desk, live)
    pairs = page(manager, one["id"])["pairs"]
    assert stop(manager, one["id"], adopt_b=True).json()["state"] == "stopped"
    end_day(manager.desk, live)
    assert set(on_the_labels(manager, FREE[0])) == {one["b_fils"]}
    for change in PriceChange.objects.filter(experiment=one["id"]):
        # the stores that tried the price show it already: only the others got a new label
        tried = [pair for pair in pairs if (pair["b_store_id"] - 1) // 5 + 1 == change.cluster_id]
        assert (change.state, change.labels) == ("on_shelf", 5 - len(tried))


def test_the_night_stops_what_does_harm(
    manager: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = on_the_labels(manager, FREE[0])
    one = started(manager)
    end_day(manager.desk, live)
    read = live.read_experiment
    monkeypatch.setattr(live, "read_experiment", lambda setup: replace(read(setup), stop_for_harm=True))
    news = end_day(manager.desk, live)
    assert [item["code"] for item in news] == ["experiment_stopped"]
    told = page(manager, one["id"])["experiment"]
    assert (told["state"], told["stopped_by"], told["adopted"]) == ("stopped", "harm", False)
    assert on_the_labels(manager, FREE[0]) == before  # already on the next morning
    line = Log.objects.get(action="experiment_stopped")
    assert (line.name, line.role, line.reason) == ("Thaman", None, "harm")


def test_a_clear_answer_is_news_once(
    manager: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    started(manager)
    end_day(manager.desk, live)
    read = live.read_experiment
    assert end_day(manager.desk, live) == []
    monkeypatch.setattr(live, "read_experiment", lambda setup: replace(read(setup), verdict="b_better"))
    assert [item["code"] for item in end_day(manager.desk, live)] == ["experiment_clear"]
    assert end_day(manager.desk, live) == []


def test_nobody_has_seen_the_price_before_it_started(manager: Visitor, live: FakeLive) -> None:
    one = started(manager)
    assert stop(manager, one["id"], adopt_b=True).json()["code"] == "not_started"
    assert stop(manager, one["id"], adopt_b=False).json()["state"] == "stopped"
    before = on_the_labels(manager, FREE[0])
    end_day(manager.desk, live)
    assert on_the_labels(manager, FREE[0]) == before


# ---------------------------------------------------------------- what stands in the way


def test_one_at_a_time_for_a_product_and_five_at_once(manager: Visitor, live: FakeLive) -> None:
    for product_id in FREE[:5]:
        started(manager, product_id=product_id)
    again = manager.post("/experiments", wish(manager))
    assert (again.status_code, again.json()["code"]) == (409, "in_experiment")
    sixth = manager.post("/experiments", wish(manager, product_id=FREE[5]))
    assert (sixth.status_code, sixth.json()["code"]) == (409, "too_many")


def test_a_price_that_moves_cannot_be_tried(manager: Visitor, live: FakeLive) -> None:
    chosen = next(one for one in queue(manager)["items"] if one["product_id"] in FREE)
    decide(manager, [chosen["id"]])
    answer = manager.post("/experiments", wish(manager, product_id=chosen["product_id"]))
    assert (answer.status_code, answer.json()["code"]) == (409, "price_is_moving")


def test_the_price_must_have_rested(manager: Visitor, live: FakeLive) -> None:
    """The books know since when a price is on the shelf: here nine days in one store, and it would be ten tomorrow."""
    live.books.price_since[FREE[0] - 1, 4] = live.day - 9
    answer = manager.post("/experiments/plan", wish(manager))
    assert (answer.status_code, answer.json()["errors"][0]["code"]) == (409, "rest_days")
    set_rules(manager.desk, rest_days=10)
    assert manager.post("/experiments/plan", wish(manager)).status_code == 200


def test_the_day_ends_while_somebody_starts(
    manager: Visitor, live: FakeLive, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = experiments._plan

    def slowly(desk: Desk, body: Any) -> Any:
        found = plan(desk, body)
        Desk.objects.filter(pk=desk.pk).update(day=FIRST_DAY + ONE_DAY)
        return found

    monkeypatch.setattr(experiments, "_plan", slowly)
    answer = manager.post("/experiments", wish(manager))
    assert (answer.status_code, answer.json()["code"]) == (409, "too_late")
    assert not Experiment.objects.exists()


def test_a_price_for_all_stores_is_the_managers_decision(
    analyst: Visitor, manager: Visitor, live: FakeLive, visit: Visits
) -> None:
    one = started(analyst)
    for _ in range(2):
        end_day(analyst.desk, live)
    assert stop(analyst, one["id"], adopt_b=True).status_code == 403
    stranger = visit("manager")
    assert stranger.get(f"/experiments/{one['id']}").status_code == 404
    assert stop(stranger, one["id"], adopt_b=False).status_code == 404
    assert stop(manager, one["id"], adopt_b=True).status_code == 200


def test_the_running_ones_come_first(manager: Visitor, live: FakeLive) -> None:
    first = started(manager)
    end_day(manager.desk, live)
    second = started(manager, product_id=FREE[1])
    third = started(manager, product_id=FREE[2])
    stop(manager, third["id"], adopt_b=False)
    items = manager.get("/experiments").json()["items"]
    assert [one["id"] for one in items] == [first["id"], second["id"], third["id"]]
