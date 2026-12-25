"""A price is checked again when somebody decides. The limit itself is allowed, one step beyond is not."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from science.catalogue import catalogue
from science.ladder import LADDER
from science.live import Live
from science.types import Rules as ScienceRules
from thaman.contract.common import RuleCode
from thaman.contract.rules import Rules
from thaman.desk.rulebook import (
    NIGHT_ONLY,
    Standing,
    broken,
    checks,
    checks_of_a_person,
    may_stand_on_a_label,
)
from thaman.desk.shapes import contract_rules, margin_percent

USUAL = contract_rules(ScienceRules())  # margin 8, step 10, rest 14, known value 5, labels 30


def standing(**changed: object) -> Standing:
    usual: dict[str, object] = {
        "now_fils": 1000,
        "cost_fils": 700,
        "rivals_fils": (),
        "known_value": False,
        "needs_permission": False,
        "rested_days": 21,
        "labels_that_night": 0,
    }
    return Standing(**{**usual, **changed})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changed", "new_fils", "rule"),
    [
        ({}, 1050, None),
        ({}, 1100, None),
        ({}, 1105, "largest_step"),
        ({}, 900, None),
        ({}, 895, "largest_step"),
        ({"cost_fils": 830}, 950, None),  # 9.05 without VAT and a cost of 8.30: 8.3 percent
        ({"cost_fils": 830}, 940, "least_margin"),
        ({"rested_days": 14}, 1050, None),
        ({"rested_days": 13}, 1050, "rest_days"),
        ({"rested_days": None}, 1050, None),  # nobody remembers when it changed: it has rested
        ({"known_value": True, "rivals_fils": (980, 1000, 1020)}, 1050, None),
        ({"known_value": True, "rivals_fils": (980, 1000, 1020)}, 1055, "known_value"),
        ({"known_value": False, "rivals_fils": (980, 1000, 1020)}, 1055, None),
        ({"known_value": True, "rivals_fils": ()}, 1055, None),  # nobody else sells it
        ({"needs_permission": True}, 1005, "permission"),
        ({"needs_permission": True}, 995, None),
        ({"labels_that_night": 29}, 1050, None),
        ({"labels_that_night": 30}, 1050, "labels_per_night"),
    ],
)
def test_each_rule_at_its_limit_and_one_step_beyond(
    changed: dict[str, object], new_fils: int, rule: RuleCode | None
) -> None:
    assert broken(USUAL, standing(**changed), new_fils) == rule


def test_a_price_outside_a_rule_may_move_towards_it() -> None:
    too_thin = standing(cost_fils=960)  # sold below its cost, once VAT is taken off
    assert broken(USUAL, too_thin, 1050) is None
    assert broken(USUAL, too_thin, 995) == "least_margin"
    too_dear = standing(known_value=True, rivals_fils=(800, 800))
    assert broken(USUAL, too_dear, 950) is None
    assert broken(USUAL, too_dear, 1005) == "known_value"


def test_a_rise_with_permission_is_possible_when_the_desk_allows_it() -> None:
    allowed = USUAL.model_copy(update={"allow_rises_with_permission": True})
    assert broken(allowed, standing(needs_permission=True), 1050) is None


rules = st.builds(
    Rules,
    least_margin_percent=st.floats(0, 60),
    largest_step_percent=st.floats(1, 30),
    rest_days=st.integers(7, 84),
    known_value_percent=st.floats(0, 30),
    price_level_percent=st.floats(-5, 10),
    labels_per_night=st.integers(5, 200),
    sure_percent=st.floats(50, 99),
    allow_rises_with_permission=st.booleans(),
    largest_markdown_percent=st.integers(10, 80),
)
standings = st.builds(
    Standing,
    now_fils=st.integers(50, 19_999),
    cost_fils=st.integers(20, 15_000),
    rivals_fils=st.lists(st.integers(50, 19_999), max_size=3).map(tuple),
    known_value=st.booleans(),
    needs_permission=st.booleans(),
    rested_days=st.none() | st.integers(0, 900),
    labels_that_night=st.integers(0, 250),
)


@given(rules=rules, today=standings, new_fils=st.integers(50, 19_999))
def test_a_price_that_passes_breaks_nothing_that_can_be_checked_by_day(
    rules: Rules, today: Standing, new_fils: int
) -> None:
    if broken(rules, today, new_fils) is not None:
        return
    assert abs(new_fils / today.now_fils - 1) * 100 <= rules.largest_step_percent + 0.051
    if new_fils < today.now_fils:
        assert margin_percent(new_fils, today.cost_fils) >= rules.least_margin_percent
    if new_fils > today.now_fils and today.needs_permission:
        assert rules.allow_rises_with_permission
    assert today.labels_that_night < rules.labels_per_night


def test_the_list_beside_a_suggested_price_keeps_what_only_the_night_knows() -> None:
    night = [
        {"code": "largest_step", "limit": 10, "value": 4, "kept": True, "decided": True},
        {"code": "stock", "limit": 7, "value": 21, "kept": True, "decided": False},
        {"code": "price_level", "limit": 0, "value": -0.2, "kept": True, "decided": True},
    ]
    listed = checks_of_a_person(USUAL, standing(), 1080, night)
    assert [one["code"] for one in listed] == [
        "least_margin",
        "largest_step",
        "rest_days",
        "stock",
        "price_level",
        "labels_per_night",
    ]
    assert next(one for one in listed if one["code"] == "largest_step")["value"] == 8.0
    assert not any(one["decided"] for one in listed)  # a person decided, not a rule
    assert {check.code for check in checks(USUAL, standing(), 1080)} >= {"least_margin", "largest_step"}


def test_the_ladder_without_numpy_is_the_ladder_of_the_science() -> None:
    assert [price for price in range(25_000) if may_stand_on_a_label(price)] == LADDER.tolist()


@pytest.mark.parametrize(
    "rules",
    [
        ScienceRules(),
        ScienceRules(least_margin_percent=18, largest_step_percent=6.5, known_value_percent=0, rest_days=7),
        ScienceRules(least_margin_percent=0, largest_step_percent=20, allow_rises_with_permission=True),
    ],
    ids=["usual", "narrow", "wide"],
)
def test_the_night_and_the_day_say_the_same_about_every_price_of_every_ladder(rules: ScienceRules) -> None:
    """The night keeps the rules when it works prices out, this module checks them once more with its own few lines."""
    live, looked_at = Live.open(), 0
    today = live.books.days - 1
    costs, rivals = live.books.cost_fils[:, today].tolist(), live.books.rival_fils[:, :, today].T.tolist()
    for weekday in range(1, 7):
        for one in live.propose_prices(rules, weekday):
            product = catalogue().products[one.product]
            how_it_stands = Standing(
                now_fils=one.now_fils,
                cost_fils=costs[one.product],
                rivals_fils=tuple(price for price in rivals[one.product] if price > 0),
                known_value=product.known_value,
                needs_permission=product.permission is not None,
                rested_days=next((round(rule.value) for rule in one.rules if rule.code == "rest_days"), None),
                labels_that_night=0,
            )
            for option in one.options:
                if option.price_fils == one.now_fils:
                    continue
                by_day = broken(contract_rules(rules), how_it_stands, option.price_fils)
                if option.stopped_by in NIGHT_ONLY:
                    continue
                assert by_day == option.stopped_by, (
                    one.product,
                    one.cluster,
                    one.now_fils,
                    option.price_fils,
                )
                looked_at += 1
    assert looked_at > 200
