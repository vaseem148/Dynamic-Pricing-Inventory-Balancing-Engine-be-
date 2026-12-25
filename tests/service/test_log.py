"""Who did what: only ever added to, read in pages, the newest first."""

from typing import Any

import pytest

from tests.service.conftest import Visitor, Visits
from thaman.common.market_day import FIRST_DAY
from thaman.desk import log
from thaman.desks.models import Log
from thaman.desks.visits import Visit


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


def write(visitor: Visitor, how_many: int, **values: Any) -> None:
    Log.objects.bulk_create(
        Log(
            desk=visitor.desk,
            market_day=FIRST_DAY,
            role="manager",
            name="Omar Siddiqui",
            action="prices_approved",
            count=number,
            **values,
        )
        for number in range(how_many)
    )


def test_the_pages_have_every_line_once(manager: Visitor) -> None:
    write(manager, 120)
    seen: list[int] = []
    after, sizes = None, []
    while True:
        told = manager.get("/log", **({} if after is None else {"after": after})).json()
        sizes.append(len(told["items"]))
        seen += [line["count"] for line in told["items"]]
        after = told["next"]
        if after is None:
            break
        write(manager, 1)  # new lines do not push old ones to the next page
    assert sizes == [50, 50, 20]
    assert seen == list(range(119, -1, -1))


@pytest.mark.parametrize("cursor", ["x", "-1", "1e3", "٣", "9" * 19, " 5"])
def test_a_made_up_cursor(manager: Visitor, cursor: str) -> None:
    answer = manager.get("/log", after=cursor)
    assert (answer.status_code, answer.json()["errors"][0]["code"]) == (422, "cursor")


def test_an_empty_log(manager: Visitor) -> None:
    assert manager.get("/log").json() == {"items": [], "next": None}


def test_a_store_manager_does_not_read_what_other_stores_did(manager: Visitor, visit: Visits) -> None:
    for store_id in (None, 3, 4):
        write(manager, 1, store_id=store_id)
    keeper = visit("store", desk=manager.desk, store_id=3)
    assert {line["store_id"] for line in keeper.get("/log").json()["items"]} == {None, 3}
    assert {line["store_id"] for line in manager.get("/log").json()["items"]} == {None, 3, 4}


def test_every_desk_has_its_own_log(manager: Visitor, visit: Visits) -> None:
    write(manager, 2)
    assert visit("manager").get("/log").json()["items"] == []


def test_a_line_of_the_system_has_no_role(manager: Visitor) -> None:
    log.write(manager.desk, None, "day_closed", fils=5)
    log.write(manager.desk, Visit(manager.desk, "store", 3, ""), "labels_mended", count=2, store_id=3)
    second, first = manager.get("/log").json()["items"]
    assert (first["name"], first["role"], first["fils"]) == ("Thaman", None, 5)
    assert (second["name"], second["role"], second["market_day"]) == (
        "Elena Petrova",
        "store",
        FIRST_DAY.isoformat(),
    )


def test_the_only_one() -> None:
    assert log.the_only([4, 4]) == 4
    assert log.the_only([4, 5]) is None
