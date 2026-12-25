"""Plans for packs that go off soon: against every plan there is in small cases, and against the shelf of a real evening."""

from itertools import combinations_with_replacement

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from science.decide import markdowns
from science.decide.markdowns import PERCENTS, Days, asked_for, best_answers, expect
from science.live import Live
from science.types import MarkdownPlan, Rules
from tests.science.made_up import made_up

Q = PERCENTS.size


@pytest.fixture(scope="module")
def plans() -> tuple[MarkdownPlan, ...]:
    live = Live.open()
    live.learned = made_up()
    return live.plan_markdowns(Rules())


def some_days(seed: int, days: int, packs: int, batches: int = 3) -> Days:
    """Made-up days: more is asked for when more comes off, and each pack brings less."""
    roll = np.random.default_rng(seed)
    chance, worth = [], []
    for _ in range(days):
        mean = roll.uniform(0.2, 3.0, (batches, 1)) * np.exp(
            roll.uniform(1, 4, (batches, 1)) * PERCENTS / 100
        )
        chance.append(asked_for(mean, np.full(mean.shape, roll.uniform(1.0, 1.6)), packs + 1))
        worth.append(1000 * (1 - PERCENTS / 100) - roll.uniform(100, 300, (batches, 1)))
    return Days(chance, worth, roll.uniform(0, 150, batches))


@pytest.mark.parametrize("seed", range(5))
def test_no_plan_for_six_packs_and_four_days_brings_more(seed: int) -> None:
    days, packs = some_days(seed, 4, 6), np.full(3, 6)
    nothing_on = np.zeros(3, dtype=np.int64)
    answers = best_answers(days, np.full(3, Q - 1))
    best = expect(days, packs, nothing_on, answers.choice)
    assert np.allclose(best.money, answers.each[3][:, 6].max(axis=1)), "forwards and backwards agree"
    stairs = np.array(list(combinations_with_replacement(range(Q), 4)))[:, ::-1]  # the last day first
    money = [expect(days.always(np.tile(one, (3, 1))), packs, nothing_on).money for one in stairs]
    assert (best.money >= np.max(money, axis=0) - 1e-6).all()
    assert (best.money <= np.max(money, axis=0) * 1.1 + 1).all(), "and it does not promise the moon"


@settings(max_examples=60, deadline=None)
@given(
    buyers=st.floats(0.05, 6),
    pull=st.floats(1, 4),
    spread=st.floats(1, 1.6),
    lost=st.floats(-200, 400),
    thrown=st.floats(-100, 300),
)
def test_more_packs_or_fewer_days_never_mean_less_off(
    buyers: float, pull: float, spread: float, lost: float, thrown: float
) -> None:
    """On a week of days that are all alike."""
    mean = buyers * np.exp(pull * PERCENTS / 100)[None]
    chance = asked_for(mean, np.full(mean.shape, spread), 21)
    week = Days([chance] * 7, [1000 * (1 - PERCENTS / 100)[None] - lost] * 7, np.array([thrown]))
    answers = best_answers(week, np.array([Q - 1]))
    off = np.array([choice[0, 1:, 0] for choice in answers.choice])  # by days left and by packs
    assert (np.diff(off, axis=1) >= 0).all()
    assert (np.diff(off, axis=0) <= 0).all()


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10**6), units=st.lists(st.integers(0, 12), min_size=3, max_size=3))
def test_no_pack_is_lost_on_the_way(seed: int, units: list[int]) -> None:
    """Every pack is sold or is there at the end, whatever is taken off, and the best choice brings the most."""
    days, packs, nothing_on = some_days(seed, 5, 12), np.array(units), np.zeros(3, dtype=np.int64)
    stairs = np.sort(np.random.default_rng(seed).integers(0, Q, (3, 5)), axis=1)[:, ::-1]
    some = expect(days.always(stairs), packs, nothing_on)
    best = expect(days, packs, nothing_on, best_answers(days, np.full(3, Q - 1)).choice)
    for course in (some, best):
        assert np.allclose(course.sold.sum(axis=1) + course.left[:, 0], packs)
        assert np.allclose(course.at_the_end.sum(axis=1), 1)
        assert course.at_the_end.min() >= -1e-9
    assert (best.money >= some.money - 1e-6).all()


def test_the_numbers_of_a_plan_agree_with_each_other(plans: tuple[MarkdownPlan, ...]) -> None:
    assert len(plans) > 300
    for plan in plans:
        percents = [step.percent_off for step in plan.steps]
        assert percents == sorted(percents), "a percentage never goes down again"
        assert [step.day for step in plan.steps] == list(range(plan.steps[0].day, plan.last_day + 1))
        left: float = plan.units
        for step in plan.steps:
            assert step.left == pytest.approx(left - step.sold, abs=1e-6)
            left = step.left
        best, usual, nothing = plan.ways
        assert best.thrown_away == pytest.approx(plan.steps[-1].left, abs=1e-6)
        assert best.sold + best.thrown_away == pytest.approx(plan.units, abs=1e-6)
        assert best.money_fils >= max(usual.money_fils, nothing.money_fils) - 1
        assert best.money_fils == max(plan.today_money_fils)
        assert sum(plan.left_at_the_end) == pytest.approx(1, abs=1e-6)
        mean = sum(number * chance for number, chance in enumerate(plan.left_at_the_end))
        assert mean == pytest.approx(best.thrown_away, abs=1e-6)
    gains = [plan.ways[0].money_fils - plan.ways[2].money_fils for plan in plans]
    assert min(gains) >= markdowns.GAIN_WORTH_A_PLAN - 1
    assert max(np.diff(gains)) <= 1, "the most valuable first; a fils is what rounding may do"


def test_a_plan_says_the_most_that_a_yes_allows(plans: tuple[MarkdownPlan, ...]) -> None:
    for plan in plans:
        assert max(step.percent_off for step in plan.steps) <= plan.at_most_percent <= 60
    assert any(plan.at_most_percent > plan.steps[-1].percent_off for plan in plans), "a bad day may need more"


def test_what_somebody_has_decided_about_always_gets_a_plan_again() -> None:
    live = Live.open()
    _, ages = live.stock()
    asked = ages > 0
    asked[:, :, markdowns.LOOK_AHEAD :] = False
    ceiling = np.where(asked, 20, 60)
    found = {
        (plan.product, plan.store, plan.last_day): plan
        for plan in live.plan_markdowns(Rules(), ceiling=ceiling)
    }
    fresh = live._shop.market.shelf.fresh
    places = {(int(fresh[row]), int(store), live.day + int(age)) for row, store, age in np.argwhere(asked)}
    assert places == set(found)
    assert max(plan.at_most_percent for plan in found.values()) == 20
