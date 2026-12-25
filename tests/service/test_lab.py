"""Runs of the laboratory: asked for in the web process, worked out by the worker, watched while they grow."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from procrastinate.contrib.django.models import ProcrastinateJob

from science.lab import summary
from science.types import LAB_MARKETS, LabTotals, Rules, StrategyCode
from tests.service.conftest import Visitor, Visits
from thaman.contract.lab import LabResult
from thaman.desk import jobs, lab, laboratory
from thaman.desks.models import Desk, LabRun, Log

RUN = {"strategies": ["thaman", "never_change"], "weeks": 4, "markets": 2}


def made_up_run(
    strategy: StrategyCode, market: int, weeks: int, rules: Rules, after_week: Callable[[], None]
) -> LabTotals:
    """Thaman earns ten percent more than the others, in every week."""
    for _ in range(weeks):
        after_week()
    money = np.full(weeks, (1100 if strategy == "thaman" else 1000) * market, dtype=np.int64)
    share = np.full(weeks, 0.02)
    return LabTotals(strategy, market, money, 5 * money, money, money // 10, share, share)


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, float]]:
    """What the worker has run, with the largest step that it was told."""
    seen: list[tuple[str, int, float]] = []

    def run(strategy: StrategyCode, market: int, weeks: int, rules: Rules, after_week: Any) -> LabTotals:
        seen.append((strategy, market, rules.largest_step_percent))
        return made_up_run(strategy, market, weeks, rules, after_week)

    monkeypatch.setattr(laboratory, "lab", SimpleNamespace(run=run, summary=summary))
    return seen


@pytest.fixture
def analyst(visit: Visits, monkeypatch: pytest.MonkeyPatch) -> Visitor:
    totals = [
        made_up_run(code, market, 26, Rules(), lambda: None) for code in lab.IN_ORDER for market in (2, 3)
    ]
    monkeypatch.setattr(lab, "prepared", lambda: LabResult.model_validate(summary(totals)))
    return visit("analyst")


def start(visitor: Visitor, **more: Any) -> dict[str, Any]:
    answer = visitor.post("/lab/runs", {**RUN, **more})
    assert answer.status_code == 202, answer.content
    told: dict[str, Any] = answer.json()
    return told


def work() -> None:
    """The worker takes the first job of its queue."""
    job = ProcrastinateJob.objects.filter(queue_name="lab", status="todo").order_by("id")[0]
    ProcrastinateJob.objects.filter(pk=job.pk).delete()
    jobs.run_lab(**job.args)


def test_a_run_from_the_question_to_the_result(analyst: Visitor, ran: list[Any]) -> None:
    one = start(analyst, largest_step_percent=7)
    assert (one["state"], one["percent"], one["result"]) == ("waiting", 0, None)
    assert one["strategies"] == ["never_change", "thaman"]  # always in the same order
    line = Log.objects.get(action="lab_started")
    assert (line.count, line.name) == (4, "Layla Haddad")

    work()
    # cost plus is the measure: it runs along, though nobody asked to see it
    codes = ["cost_plus", "never_change", "thaman"]
    assert ran == [(code, market, 7.0) for market in LAB_MARKETS[:2] for code in codes]
    done = analyst.get(f"/lab/runs/{one['id']}").json()
    assert (done["state"], done["percent"]) == ("done", 100)
    result = done["result"]
    assert (result["weeks"], result["markets"]) == (4, 2)
    assert [each["code"] for each in result["strategies"]] == ["never_change", "thaman"]
    assert [each["profit_percent"]["value"] for each in result["strategies"]] == [0, 10]
    assert [len(each["weeks"]) for each in result["strategies"]] == [4, 4]
    told = analyst.get("/lab").json()
    assert told["runs"] == [done]
    assert len(told["prepared"]["strategies"]) == 4


def test_it_tells_how_far_it_is(analyst: Visitor, ran: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    one = start(analyst)
    told: list[tuple[int, int]] = []
    monkeypatch.setattr(laboratory, "tell_lab", lambda _desk, run, percent: told.append((run, percent)))
    work()
    assert {run for run, _ in told} == {one["id"]}
    shares = [percent for _, percent in told]
    assert len(shares) == 2 * 3 * 4  # markets, rules, weeks
    assert shares == sorted(set(shares))
    assert shares[-1] == 99  # a hundred is when the result is there


def test_two_runs_at_a_time(analyst: Visitor, ran: list[Any]) -> None:
    start(analyst)
    start(analyst)
    third = analyst.post("/lab/runs", RUN)
    assert (third.status_code, third.json()["code"]) == (409, "too_many")
    work()
    start(analyst)
    assert [one["state"] for one in analyst.get("/lab").json()["runs"]] == ["waiting", "waiting", "done"]


def test_so_many_a_day_for_an_address(
    analyst: Visitor, visit: Visits, ran: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new desk is no way around it."""
    monkeypatch.setattr(lab, "A_DAY", 3)
    start(analyst)
    start(analyst)
    other = visit("manager")
    start(other)
    answer = other.post("/lab/runs", RUN)
    assert answer.status_code == 429
    assert int(answer["Retry-After"]) > 0
    assert LabRun.objects.filter(desk=other.desk).count() == 1


def test_a_run_that_breaks_is_failed(
    analyst: Visitor, ran: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> LabTotals:
        raise ZeroDivisionError

    monkeypatch.setattr(laboratory, "lab", SimpleNamespace(run=broken, summary=summary))
    one = start(analyst)
    with pytest.raises(ZeroDivisionError):
        work()
    told = analyst.get(f"/lab/runs/{one['id']}").json()
    assert (told["state"], told["result"]) == ("failed", None)
    start(analyst)  # it does not stand in the way of the next one


def test_a_run_begins_again_after_its_worker_has_died(analyst: Visitor, ran: list[Any]) -> None:
    one = start(analyst)
    LabRun.objects.filter(pk=one["id"]).update(state="running", percent=60)
    work()
    assert len(ran) == 6
    assert analyst.get(f"/lab/runs/{one['id']}").json()["state"] == "done"
    laboratory.run(one["id"])  # given back once more, though it was done already
    assert len(ran) == 6


def test_a_run_stops_when_its_desk_is_thrown_away(
    analyst: Visitor, ran: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    start(analyst)
    seen = []

    def run(strategy: Any, market: int, weeks: int, rules: Rules, after_week: Any) -> LabTotals:
        seen.append(strategy)
        Desk.objects.filter(pk=analyst.desk.pk).delete()
        return made_up_run(strategy, market, weeks, rules, after_week)

    monkeypatch.setattr(laboratory, "lab", SimpleNamespace(run=run, summary=summary))
    work()
    assert seen == ["cost_plus"]


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"weeks": 3}, "weeks"),
        ({"weeks": 27}, "weeks"),
        ({"markets": 6}, "markets"),
        ({"strategies": []}, "strategies"),
        ({"strategies": ["luck"]}, "strategies.0"),
        ({"largest_step_percent": 0}, "largest_step_percent"),
    ],
)
def test_what_cannot_be_run(analyst: Visitor, body: dict[str, Any], field: str) -> None:
    answer = analyst.post("/lab/runs", {**RUN, **body})
    assert (answer.status_code, answer.json()["errors"][0]["field"]) == (422, field)
    assert not LabRun.objects.exists()


def test_the_runs_of_another_desk(analyst: Visitor, visit: Visits, ran: list[Any]) -> None:
    one = start(analyst)
    stranger = visit("manager")
    assert stranger.get(f"/lab/runs/{one['id']}").status_code == 404
    assert stranger.get("/lab").json()["runs"] == []
