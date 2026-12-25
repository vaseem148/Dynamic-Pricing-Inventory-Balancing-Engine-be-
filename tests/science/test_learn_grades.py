"""The page that lays the guesses beside the truth, and what the calendar says about the events."""

from typing import Any

import numpy as np
import pytest

from science.calendar import EVENTS
from science.files import load_json
from science.learn import grade as grades
from science.learn.expect import EVENT_CODES, event_percents
from science.learn.grade import CHOSEN_IN, NEVER_SEEN, grade, sales_error, truth_page
from science.types import C, J, K
from thaman.contract.truth import TruthPage

STALE = "science/data is from other code: python -m science.prepare, and commit what has changed"


def test_a_grade_counts_what_it_says() -> None:
    guess, sd = np.array([1.0, 2.0, 3.0, np.nan]), np.array([0.1, 1.0, 0.5, 1.0])
    found = grade(guess, sd, np.array([1.5, 2.0, 2.5, 7.0]))
    assert found.bias == 0
    assert found.typical_error == pytest.approx((0.5 / 3) ** 0.5, abs=1e-4)
    assert found.covered_percent == pytest.approx(66.7)  # 0.5 is far more than 1.645 times 0.1


def test_the_markets_that_chose_the_constants_are_not_graded() -> None:
    kept = load_json("truth")
    assert {one["market"] for one in kept["other_markets"]} == set(NEVER_SEEN)
    assert not {1, *CHOSEN_IN} & set(NEVER_SEEN)


def test_the_page_is_what_the_contract_promises() -> None:
    page = TruthPage.model_validate(load_json("truth"))
    assert len(page.points) == J * K
    assert len(page.events) == C * len(EVENT_CODES)
    assert [one.category_id for one in page.categories] == list(range(1, C + 1))
    assert all(one.guess.low < one.guess.value < one.guess.high for one in page.points)
    inside = [one.guess.low <= one.truth <= one.guess.high for one in page.points]
    assert page.covered_percent == pytest.approx(100 * np.mean(inside), abs=0.3)  # rounded ends
    off = np.array([one.guess.value - one.truth for one in page.points])
    assert page.bias == pytest.approx(off.mean(), abs=1e-3)
    assert page.typical_error == pytest.approx(np.sqrt((off**2).mean()), abs=1e-3)
    held = [one.guess.low <= one.truth <= one.guess.high for one in page.events]
    assert np.mean(held) > 0.84


def test_the_page_still_belongs_to_the_code(monkeypatch: pytest.MonkeyPatch) -> None:
    kept = load_json("truth")
    monkeypatch.setattr(grades, "sales_error", lambda: kept["sales_error_percent"])
    _same(truth_page(), kept)


def _same(now: Any, kept: Any) -> None:
    if isinstance(kept, dict):
        assert now.keys() == kept.keys(), STALE
        for name in kept:
            _same(now[name], kept[name])
    elif isinstance(kept, list):
        assert len(now) == len(kept), STALE
        for one, other in zip(now, kept, strict=True):
            _same(one, other)
    elif isinstance(kept, str):
        assert now == kept, STALE
    else:
        assert now == pytest.approx(kept, rel=2e-3, abs=2e-3), STALE


def test_the_expected_sales_of_a_week_are_near_the_real_ones() -> None:
    assert sales_error(weeks=2) < 15
    assert load_json("truth")["sales_error_percent"] < 15


def test_ramadan_is_one_event_on_the_pages() -> None:
    effect = np.zeros((C, len(EVENTS)))
    effect[:, EVENTS.index("ramadan_eve")] = 9.0  # the week before it is not Ramadan
    assert (event_percents(effect) == 0).all()
    for part in ("ramadan_first", "ramadan_middle", "ramadan_last"):
        effect[:, EVENTS.index(part)] = np.log(1.2)
    percents = event_percents(effect)
    assert percents[:, EVENT_CODES.index("ramadan")] == pytest.approx(20)
    assert np.delete(percents, EVENT_CODES.index("ramadan"), axis=1) == pytest.approx(0)


def test_the_calendar_says_what_every_event_does() -> None:
    truths = {(one["event"], one["category_id"]): one["guess"] for one in load_json("truth")["events"]}
    for event in load_json("calendar")["events"]:
        effects = event["effects"]
        assert sorted(one["category_id"] for one in effects) == list(range(1, C + 1))
        sizes = [abs(one["percent"]["value"]) for one in effects]
        assert sizes == sorted(sizes, reverse=True)
        for one in effects:
            assert one["percent"]["low"] < one["percent"]["value"] < one["percent"]["high"]
            assert one["percent"] == truths[event["code"], one["category_id"]]
