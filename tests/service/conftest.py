"""For everything about desks. `visit("manager")` opens a desk of its own and signs in; `visit("analyst", desk=...)` is
somebody else at the same desk.

    manager = visit("manager")  # every answer is held against the OpenAPI document
    answer = manager.post("/proposals/decide", {"ids": [1], "decision": "approve"})
    assert answer.status_code == 200
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from django.test import Client

from tests.service.document import checked
from thaman.common.market_day import FIRST_DAY
from thaman.contract.desk import Role
from thaman.desks.models import Desk
from thaman.desks.usual import USUAL_RULES
from thaman.desks.visits import COOKIE, begin

ORIGIN = "http://localhost:3020"
Answer = Any  # what the test client gives back: .status_code and .json()


@dataclass(frozen=True, slots=True)
class Visitor:
    """A browser that is signed in."""

    client: Client
    desk: Desk
    role: Role

    def get(self, path: str, **query: Any) -> Answer:
        return checked("GET", path, self.client.get(f"/api/v1{path}", query))

    def post(self, path: str, body: Any = None) -> Answer:
        return self._send("POST", path, body)

    def put(self, path: str, body: Any = None) -> Answer:
        return self._send("PUT", path, body)

    def delete(self, path: str) -> Answer:
        return self._send("DELETE", path, None)

    def _send(self, method: str, path: str, body: Any) -> Answer:
        content = "" if body is None else json.dumps(body, default=str)
        answer = self.client.generic(
            method, f"/api/v1{path}", content, content_type="application/json", headers={"Origin": ORIGIN}
        )
        return checked(method, path, answer)


Visits = Callable[..., Visitor]


def new_desk(**values: Any) -> Desk:
    """An empty desk on its first morning. Its clock stands still, so that no test depends on the time it takes."""
    return Desk.objects.create(
        **{"day": FIRST_DAY, "playing": False, "rules": USUAL_RULES.model_dump(mode="json"), **values}
    )


@pytest.fixture
def visit(db: None) -> Visits:
    def open_visit(
        role: Role = "manager", *, store_id: int | None = None, desk: Desk | None = None
    ) -> Visitor:
        if role == "store":
            store_id = store_id or 1
        desk = desk or new_desk()
        _, token = begin(desk, role, store_id)
        client = Client()
        client.cookies[COOKIE] = token
        return Visitor(client, desk, role)

    return open_visit
