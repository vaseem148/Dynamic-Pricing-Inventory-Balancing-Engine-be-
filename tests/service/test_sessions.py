"""Signing in, looking at the desk as somebody else, starting again, and the limits."""

from datetime import timedelta

import pytest
from django.test import Client

from tests.service.conftest import ORIGIN, Answer, Visits, new_desk
from thaman.common.clock import now
from thaman.common.market_day import FIRST_DAY
from thaman.contract.desk import Role
from thaman.desks import opening
from thaman.desks.models import (
    Desk,
    Experiment,
    ExperimentDay,
    FirstStart,
    Label,
    Log,
    News,
    PriceChange,
    Proposal,
    Session,
)
from thaman.desks.opening import open_desk, tidy
from thaman.routes.desk import NEW_DESKS_AN_HOUR

pytestmark = pytest.mark.django_db


def sign_in(client: Client, role: str = "manager", store_id: int | None = None) -> Answer:
    body = {"role": role} | ({} if store_id is None else {"store_id": store_id})
    return client.post("/api/v1/session", body, content_type="application/json", headers={"Origin": ORIGIN})


@pytest.fixture
def first_evening() -> Desk:
    """A small one: a proposal that became a change with a label that does not answer, and an experiment."""
    first = new_desk(template=True, day=FIRST_DAY)
    FirstStart.objects.create(belongs_to="test", percent=100, done_at=now())
    proposal = Proposal.objects.create(
        desk=first, product_id=7, category_id=1, cluster_id=2, made_on=FIRST_DAY, starts=FIRST_DAY, now_fils=500,
        new_fils=550, cost_fils=300, gain_fils=100, gain_low_fils=50, gain_high_fils=150, sure_percent=90,
        driver={}, details={"options": []}, state="approved",
    )  # fmt: skip
    change = PriceChange.objects.create(
        desk=first, product_id=7, cluster_id=2, old_fils=500, new_fils=550, starts=FIRST_DAY, decided_on=FIRST_DAY,
        state="on_shelf", proposal=proposal, by="Omar Siddiqui", labels=5,
    )  # fmt: skip
    Label.objects.create(
        desk=first, store_id=3, product_id=7, change=change, shows_fils=500, should_fils=550, till_fils=500,
        since=FIRST_DAY,
    )  # fmt: skip
    experiment = Experiment.objects.create(
        desk=first, product_id=9, a_fils=800, b_fils=850, pairs=[[1, 2]], starts=FIRST_DAY, days=28, state="running",
        promised_fils=1, promised_low_fils=0, promised_high_fils=2, started_by="Layla Haddad",
    )  # fmt: skip
    for day in (1, 2):
        ExperimentDay.objects.create(
            experiment=experiment, day=day, effect_fils=day, low_fils=0, high_fils=9, single_low_fils=1,
            single_high_fils=8,
        )  # fmt: skip
    News.objects.create(desk=first, day=FIRST_DAY, code="experiment_clear", experiment_id=experiment.pk)
    return first


def test_one_click_opens_a_desk(first_evening: Desk) -> None:
    client = Client()
    answer = sign_in(client)
    assert answer.status_code == 201
    me = answer.json()
    assert (me["role"], me["name"], me["store_id"]) == ("manager", "Omar Siddiqui", None)
    assert me["clock"]["playing"]
    assert me["clock"]["day"] == FIRST_DAY.isoformat()
    cookie = answer.cookies["thaman_session"]
    assert cookie["httponly"]
    assert cookie["samesite"] == "Lax"
    assert cookie.value not in str(list(Session.objects.values()))
    assert client.get("/api/v1/session").json()["may"] == me["may"]
    assert Log.objects.get().action == "signed_in"


def test_a_new_desk_has_rows_of_its_own_that_belong_together(first_evening: Desk) -> None:
    desk = open_desk()
    change = PriceChange.objects.get(desk=desk)
    assert change.proposal is not None
    assert change.proposal.desk_id == desk.pk
    assert Label.objects.get(desk=desk).change_id == change.pk
    experiment = Experiment.objects.get(desk=desk)
    assert [point.effect_fils for point in experiment.points.order_by("day")] == [1, 2]
    assert News.objects.get(desk=desk).experiment_id == experiment.pk
    # and nothing of the template has changed or moved
    assert Proposal.objects.filter(desk=first_evening).count() == 1
    assert ExperimentDay.objects.count() == 4


def test_without_a_first_evening_nobody_gets_in_yet() -> None:
    answer = sign_in(Client())
    assert (answer.status_code, answer.json()["code"]) == (503, "warming_up")
    assert int(answer["Retry-After"]) > 0
    assert Desk.objects.count() == 0


def test_waiting_for_the_server_does_not_use_up_the_visits(client: Client) -> None:
    assert {sign_in(client).status_code for _ in range(NEW_DESKS_AN_HOUR + 1)} == {503}
    new_desk(template=True, day=FIRST_DAY)
    FirstStart.objects.create(belongs_to="test", percent=100, done_at=now())
    assert sign_in(client).status_code == 201


def test_only_our_web_site_may_sign_somebody_in(first_evening: Desk) -> None:
    answer = Client().post("/api/v1/session", {"role": "viewer"}, content_type="application/json")
    assert answer.json()["code"] == "wrong_origin"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"role": "store"}, 201),
        ({"role": "store", "store_id": 20}, 201),
        ({"role": "store", "store_id": 21}, 404),
        ({"role": "store", "store_id": 0}, 404),
        ({"role": "manager", "store_id": 3}, 422),
        ({"role": "owner"}, 422),
        ({"role": "manager", "admin": True}, 422),
        ({}, 422),
    ],
)
def test_what_a_visitor_may_ask_for(first_evening: Desk, body: dict[str, object], status: int) -> None:
    client = Client()
    answer = client.post("/api/v1/session", body, content_type="application/json", headers={"Origin": ORIGIN})
    assert answer.status_code == status
    if status == 201:
        assert answer.json()["store_id"] == body.get("store_id", 1)


def test_a_browser_with_a_desk_keeps_it(first_evening: Desk) -> None:
    client = Client()
    sign_in(client)
    again = sign_in(client, "store", 4)
    assert (again.status_code, again.json()["store_id"], again.json()["name"]) == (201, 4, "Joseph Mwangi")
    assert Desk.objects.filter(template=False).count() == 1


@pytest.mark.parametrize("role", ["analyst", "manager", "viewer"])
def test_the_same_desk_as_somebody_else(visit: Visits, role: Role) -> None:
    visitor = visit("store", store_id=5)
    answer = visitor.put("/session", {"role": role})
    assert (answer.json()["role"], answer.json()["store_id"]) == (role, None)
    assert visitor.get("/session").json()["role"] == role
    assert Log.objects.get().action == "role_changed"


def test_starting_again_gives_a_new_desk_to_the_same_browser(first_evening: Desk) -> None:
    client = Client()
    sign_in(client, "analyst")
    old = Desk.objects.get(template=False)
    answer = client.post("/api/v1/session/fresh", headers={"Origin": ORIGIN})
    assert (answer.status_code, answer.json()["role"]) == (200, "analyst")
    new = Desk.objects.get(template=False)
    assert new.pk != old.pk
    assert client.get("/api/v1/session").status_code == 200


def test_who_leaves_takes_the_desk_with_him(first_evening: Desk) -> None:
    client = Client()
    sign_in(client)
    answer = client.delete("/api/v1/session", headers={"Origin": ORIGIN})
    assert answer.status_code == 204
    assert client.get("/api/v1/session").status_code == 401
    assert Desk.objects.filter(template=False).count() == 0
    assert Proposal.objects.count() == 1


def test_at_most_twenty_new_desks_an_hour_for_one_address(first_evening: Desk) -> None:
    codes = [sign_in(Client()).status_code for _ in range(21)]
    assert codes == [201] * 20 + [429]


def test_the_desk_that_nobody_looked_at_goes_first(
    first_evening: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(opening, "MOST_DESKS", 3)
    desks = [open_desk() for _ in range(3)]
    Desk.objects.filter(pk=desks[1].pk).update(seen_at=now() - timedelta(minutes=5))
    newest = open_desk()
    left = set(Desk.objects.filter(template=False).values_list("pk", flat=True))
    assert left == {desks[0].pk, desks[2].pk, newest.pk}
    assert Desk.objects.filter(template=True).exists()


def test_after_two_days_a_desk_is_thrown_away(first_evening: Desk) -> None:
    kept, old = open_desk(), open_desk()
    Desk.objects.filter(pk=old.pk).update(seen_at=now() - timedelta(days=2, minutes=1))
    Desk.objects.filter(template=True).update(seen_at=now() - timedelta(days=30))
    assert tidy() == 1
    assert set(Desk.objects.values_list("pk", flat=True)) == {kept.pk, first_evening.pk}


def test_the_clock_over_http(visit: Visits) -> None:
    visitor = visit("viewer")
    assert visitor.put("/clock", {"playing": True}).json()["playing"]
    assert not visitor.put("/clock", {"playing": False}).json()["playing"]
    assert visitor.put("/clock", {"playing": "perhaps"}).status_code == 422
    answer = visitor.post("/clock/next")
    assert (answer.status_code, answer.json()["closing"], answer.json()["seconds_passed"]) == (202, True, 120)
    assert visitor.post("/clock/next").json()["closing"]  # a second click changes nothing
