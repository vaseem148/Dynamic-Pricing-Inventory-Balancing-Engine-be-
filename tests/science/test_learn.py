"""What the shop learns from its two years, against what is really so.

First in a made-up history that follows the formula, where the learning has to find what was put in; then in the markets
of the simulation, where people are richer than the formula and the ranges have to say so honestly."""

import time
from functools import lru_cache

import numpy as np
import pytest

from science.catalogue.arrays import shelf
from science.learn.estimate import learn
from science.learn.expect import SAME_IN_ALL_CLUSTERS, buyers, reactions
from science.learn.grade import CHOSEN_IN, NEVER_SEEN, grade, simple_way, true_reactions
from science.learn.kept import load_learned
from science.learn.night import catch_up
from science.live import history
from science.market.years import load_evening
from science.types import HISTORY_WEEKS, LAB_MARKETS, Floats, Ints, J, K, Learned, S
from tests.science.made_up_history import made_up_history

GOODS = shelf()
STALE = "science/data is from other code: python -m science.prepare, and commit what has changed"
NEVER_CHANGED = np.array([2, 41, 117, 203, 288])


@lru_cache(maxsize=2)
def found(reacts: float) -> tuple[Learned, Learned, Floats]:
    """What is learned under a manager who reacts so strongly to what people want, what is true, and what a plain
    regression says."""
    past, true = made_up_history(reacts=reacts, never_changed=NEVER_CHANGED)
    return learn(past), true, simple_way(past)[0]


@lru_cache(maxsize=1)
def of_the_demo() -> tuple[Learned, float]:
    past = history()
    start = time.process_time()
    learned = learn(past)
    return learned, time.process_time() - start


def _changed() -> Ints:
    return np.setdiff1d(np.arange(J), NEVER_CHANGED)


# ---------------------------------------------------------------- a history with known numbers


def test_known_pulls_are_found_again() -> None:
    learned, true, _ = found(0.6)
    off = np.log(learned.pull / true.pull)[_changed()]
    assert abs(off.mean()) < 0.03
    assert off.std() < 0.07
    held = np.abs(learned.pull - true.pull) < 1.645 * learned.pull_sd
    assert held[_changed()].mean() > 0.84


def test_what_people_remember_is_found_again() -> None:
    learned, true, _ = found(0.6)
    assert learned.memory == pytest.approx(true.memory, abs=0.05)
    assert (learned.loss / true.loss).mean() == pytest.approx(1, abs=0.15)
    assert (learned.gain / true.gain).mean() == pytest.approx(1, abs=0.25)


def test_a_manager_who_reacts_to_the_buyers_does_not_fool_the_learning() -> None:
    """The trap: he takes more in weeks in which people want more. Whoever lays prices and sales side by side then
    believes that a price hardly matters. The learning says the same whatever his habit is."""
    (calm, true, plain_calm), (eager, _, plain_eager) = found(0.0), found(0.6)
    products = _changed()
    right = reactions(true, eager.normal_fils)[0][products]
    fooled = np.nanmean(plain_eager[products]) - np.nanmean(plain_calm[products])
    assert fooled < -1  # far less than the truth, which is about 3
    for learned in (calm, eager):
        guess = reactions(learned, eager.normal_fils)[0][products]
        assert abs((guess - right).mean()) < 0.06
        assert abs((learned.reach - true.reach).mean()) < 0.04
    assert abs(np.log(eager.pull / calm.pull)[products].mean()) < 0.03


def test_a_price_that_never_moved_is_learned_from_the_neighbours() -> None:
    learned, _, _ = found(0.6)
    for product in NEVER_CHANGED:
        group = GOODS.members[GOODS.group_of[product]]
        category = np.flatnonzero(GOODS.category_of == GOODS.category_of[product])
        others = np.setdiff1d(category, NEVER_CHANGED)
        low, high = learned.pull[others].min(), learned.pull[others].max()
        assert (learned.pull[product] > low).all() and (learned.pull[product] < high).all()
        neighbours = np.setdiff1d(group, NEVER_CHANGED)
        assert (learned.pull_sd[product] > 1.5 * learned.pull_sd[neighbours].mean(axis=0)).all()
        assert (learned.prices_seen[product] == 1).all()


def test_weekdays_events_and_rivals_are_found_again() -> None:
    learned, true, _ = found(0.6)
    assert np.abs(learned.weekday - true.weekday).max() < 0.03
    assert np.sqrt(((learned.event - true.event) ** 2).mean()) < 0.03
    assert (np.abs(learned.event - true.event) < 1.645 * learned.event_sd).mean() > 0.84
    assert np.abs(learned.rival - true.rival).mean() < 0.15


def test_what_a_price_list_changes_is_known_within_a_few_percent() -> None:
    """What every decision asks: how much more or less goes at other prices than at those of today."""
    learned, true, _ = found(0.6)
    roll = np.random.default_rng(3)
    today = learned.normal_fils
    other = np.rint(today * np.exp(roll.normal(0, 0.06, (J, K)))).astype(np.int64)
    steps = []
    for belief in (learned, true):
        people = buyers(belief, np.arange(500, 507), place="cluster")
        steps.append(np.log(people.units(other) / people.units(today))[_changed()])
    assert np.sqrt(((steps[0] - steps[1]) ** 2).mean()) < 0.02
    assert np.sqrt((steps[1] ** 2).mean()) > 0.15


# ---------------------------------------------------------------- the markets of the simulation


def test_two_years_are_learned_in_time() -> None:
    assert (
        of_the_demo()[1] < 30
    )  # 8 to 10 seconds of the processor when the computer is quiet, up to twice when not


def test_the_prepared_belief_is_what_the_code_learns() -> None:
    past, books, kept = history(), load_evening(1).books, load_learned(1)
    assert kept is not None, STALE
    learned = catch_up(of_the_demo()[0], books, past.first_day + 7 * HISTORY_WEEKS)
    for name in ("pull", "pull_sd", "reach", "level", "event", "season", "markdown_pull", "spread"):
        assert np.allclose(getattr(learned, name), getattr(kept, name), rtol=5e-3, atol=1e-3), (
            f"{name}: {STALE}"
        )
    assert np.array_equal(learned.normal_fils, kept.normal_fils), STALE


@pytest.mark.parametrize("number", [1, *NEVER_SEEN])
def test_ranges_hold_the_truth_nine_times_out_of_ten(number: int) -> None:
    """In markets that were not used to choose anything."""
    learned = load_learned(number)
    assert learned is not None, STALE
    guess, sd = reactions(learned)
    grades = grade(guess, sd, true_reactions(number, learned.normal_fils))
    assert 84 <= grades.covered_percent <= 96
    assert abs(grades.bias) < 0.06  # the reactions themselves are about 3
    assert grades.typical_error < 0.2


def test_the_plain_way_is_far_off_in_the_demo() -> None:
    learned = of_the_demo()[0]
    true = true_reactions(1, learned.normal_fils)
    plain = grade(*simple_way(history()), true)
    ours = grade(*reactions(learned), true)
    assert plain.bias < -0.5
    assert plain.covered_percent < 50
    assert ours.typical_error < plain.typical_error / 4


def test_what_is_wrong_with_a_pull_is_mostly_wrong_in_all_clusters() -> None:
    """The draws of `buyers` count on it: SAME_IN_ALL_CLUSTERS."""
    parts = []
    for number in CHOSEN_IN:
        learned = load_learned(number)
        assert learned is not None
        off = reactions(learned)[0] - true_reactions(number, learned.normal_fils)
        parts.append((off.mean(axis=1) ** 2).mean() / (off**2).mean())
    shared = (np.mean(parts) - 1 / K) / (1 - 1 / K)
    assert shared == pytest.approx(SAME_IN_ALL_CLUSTERS, abs=0.1)


def test_every_market_of_the_laboratory_has_a_belief() -> None:
    for number in LAB_MARKETS:
        learned = load_learned(number)
        assert learned is not None, STALE
        assert learned.level.shape == (J, S)
        assert learned.weeks_seen == HISTORY_WEEKS
        assert (learned.pull > 0.5).all() and (learned.pull < 12).all()
        assert ((learned.reach > 0) & (learned.reach < 1)).all()
