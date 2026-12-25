import json

import pytest
from django.test import Client

from thaman.common.clock import dubai_today, now
from thaman.desks.models import FirstStart


@pytest.mark.django_db
def test_health_says_which_day_it_is_in_dubai_and_whether_visitors_can_come_in() -> None:
    FirstStart.objects.create(id=1, belongs_to="this code", percent=40)
    answer = Client().get("/api/v1/health")
    assert answer.status_code == 200, "a server that is warming up is a healthy one"
    assert (answer.json()["status"], answer.json()["progress_percent"]) == ("warming_up", 40)
    assert answer.json()["today"] == dubai_today().isoformat()

    FirstStart.objects.update(percent=100, done_at=now())
    answer = Client().get("/api/v1/health")
    assert (answer.json()["status"], answer.json()["progress_percent"]) == ("ok", None)


def test_an_unknown_address_is_a_problem_document() -> None:
    answer = Client().get("/api/v1/nothing-here")
    assert answer.status_code == 404
    assert answer["Content-Type"] == "application/problem+json"
    assert json.loads(answer.content)["code"] == "not_found"


def test_the_contract_is_served() -> None:
    document = Client().get("/api/v1/openapi.json").json()
    assert document["openapi"] == "3.1.0"
    assert "/api/v1/health" in document["paths"]
