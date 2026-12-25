"""Who gets in, and who may do what."""

from datetime import timedelta

import pytest
from django.test import Client

from tests.service.conftest import ORIGIN, Visits
from thaman.common.clock import now
from thaman.common.problems import Problem
from thaman.contract.desk import Role
from thaman.desks.models import Session
from thaman.desks.rights import EVERYTHING, RIGHTS
from thaman.desks.visits import COOKIE, Visit, open_day


def test_without_a_cookie_nothing_is_shown(db: None) -> None:
    answer = Client().get("/api/v1/today")
    assert (answer.status_code, answer.json()["code"]) == (401, "not_signed_in")


def test_a_made_up_or_ended_session_is_none(visit: Visits) -> None:
    visitor = visit()
    assert visitor.get("/today").status_code != 401
    Session.objects.update(expires_at=now() - timedelta(seconds=1))
    assert visitor.get("/today").status_code == 401
    client = Client()
    client.cookies[COOKIE] = "x" * 43
    assert client.get("/api/v1/today").status_code == 401


@pytest.mark.parametrize("origin", [None, "https://elsewhere.example", ORIGIN + ".elsewhere.example"])
def test_a_write_from_another_page_is_refused(visit: Visits, origin: str | None) -> None:
    headers = {} if origin is None else {"Origin": origin}
    answer = visit().client.put(
        "/api/v1/clock", '{"playing": true}', content_type="application/json", headers=headers
    )
    assert (answer.status_code, answer.json()["code"]) == (403, "wrong_origin")


def test_every_role_has_its_rights() -> None:
    assert set(RIGHTS["manager"]) == set(EVERYTHING)
    assert "decide_prices" not in RIGHTS["analyst"]
    assert RIGHTS["viewer"] == ()


@pytest.mark.parametrize(("role", "refused"), [("viewer", True), ("analyst", True), ("manager", False)])
def test_need_refuses_who_may_not(visit: Visits, role: Role, refused: bool) -> None:
    someone = Visit(visit(role).desk, role, None, "")
    if refused:
        with pytest.raises(Problem, match="not_allowed"):
            someone.need("decide_prices")
    else:
        someone.need("decide_prices")


def test_nothing_is_decided_while_the_night_is_worked_out(visit: Visits) -> None:
    desk = visit().desk
    someone = Visit(desk, "manager", None, "")
    with open_day(someone) as mine:
        assert mine.pk == desk.pk
    desk.closing = True
    desk.save()
    with pytest.raises(Problem, match="too_late"), open_day(someone):
        pass
