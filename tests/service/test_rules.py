"""The limits of a desk: read by everybody, changed by the manager, and what changed is in the log."""

from typing import Any

import pytest

from tests.service.conftest import Visitor, Visits
from thaman.contract.rules import Rules
from thaman.desk.rules import differences
from thaman.desks.models import Log
from thaman.desks.usual import USUAL_RULES


@pytest.fixture
def manager(visit: Visits) -> Visitor:
    return visit("manager")


def rules(visitor: Visitor) -> dict[str, Any]:
    told: dict[str, Any] = visitor.get("/rules").json()
    return told


def test_a_new_desk_has_the_usual_rules(manager: Visitor, visit: Visits) -> None:
    told = rules(manager)
    assert told["rules"] == told["usual"] == USUAL_RULES.model_dump(mode="json")
    assert told["may_edit"] is True
    assert rules(visit("analyst", desk=manager.desk))["may_edit"] is False


def test_what_was_changed_is_in_the_log(manager: Visitor) -> None:
    new = {**rules(manager)["rules"], "largest_step_percent": 6.5, "allow_rises_with_permission": True}
    answer = manager.put("/rules", new)
    assert answer.status_code == 200
    assert answer.json()["rules"] == rules(manager)["rules"] == new
    assert answer.json()["usual"] == USUAL_RULES.model_dump(mode="json")
    line = manager.get("/log").json()["items"][0]
    assert (line["action"], line["count"], line["name"]) == ("rules_changed", 2, "Omar Siddiqui")
    assert line["rules"] == [
        {"rule": "largest_step_percent", "old": 10, "new": 6.5},
        {"rule": "allow_rises_with_permission", "old": 0, "new": 1},
    ]


def test_the_same_rules_are_no_change(manager: Visitor) -> None:
    assert manager.put("/rules", rules(manager)["rules"]).status_code == 200
    assert not Log.objects.exists()


@pytest.mark.parametrize(
    ("wrong", "code"),
    [
        ({"least_margin_percent": -1}, "greater_than_equal"),
        ({"rest_days": 3}, "greater_than_equal"),
        ({"labels_per_night": 1000}, "less_than_equal"),
        ({"sure_percent": "very"}, "float_parsing"),
        ({"colour": "red"}, "extra_forbidden"),
    ],
)
def test_a_limit_has_limits(manager: Visitor, wrong: dict[str, Any], code: str) -> None:
    answer = manager.put("/rules", {**rules(manager)["rules"], **wrong})
    assert answer.status_code == 422
    assert [(one["field"], one["code"]) for one in answer.json()["errors"]] == [(next(iter(wrong)), code)]
    assert not Log.objects.exists()


def test_every_limit_is_needed(manager: Visitor) -> None:
    some = {name: value for name, value in rules(manager)["rules"].items() if name != "rest_days"}
    answer = manager.put("/rules", some)
    assert (answer.status_code, answer.json()["errors"][0]["code"]) == (422, "missing")


def test_differences_name_every_limit_once() -> None:
    other = Rules(
        least_margin_percent=9,
        largest_step_percent=9,
        rest_days=9,
        known_value_percent=9,
        price_level_percent=9,
        labels_per_night=9,
        sure_percent=99,
        allow_rises_with_permission=not USUAL_RULES.allow_rises_with_permission,
        largest_markdown_percent=19,
    )
    assert [one.rule for one in differences(USUAL_RULES, other)] == list(Rules.model_fields)
