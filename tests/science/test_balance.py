"""Lorries between stores: against every plan there is in small cases, and what must hold whatever the stocks are."""

from functools import lru_cache
from itertools import combinations, permutations, product

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from science.decide import balance
from science.decide.balance import (
    CRATES,
    LEAST_LORRY_FILS,
    Trade,
    at_least,
    best_loads,
    choose,
    line_gains,
    missed,
    moved,
    with_lorries,
)
from science.live import Live
from science.types import BalancePlan, Rules


def some_trade(seed: int, products: int = 2, stores: int = 3, steps: int = 2, road: float = 60) -> Trade:
    roll = np.random.default_rng(seed)
    give = roll.integers(0, 60, (products, stores, steps)).astype(float)
    give[roll.random(give.shape) < 0.15] = np.inf
    take = roll.integers(-10, 100, (products, stores, steps)).astype(float)
    crates, roads = roll.uniform(0.2, 1.0, products), roll.uniform(road / 3, road, (stores, stores))
    return Trade(np.sort(give, axis=2), -np.sort(-take, axis=2), crates, roads)


def the_most(trade: Trade, lorries: tuple[tuple[int, int], ...], room: float) -> float:
    """What these lorries can bring at best, by trying every load there is."""
    steps, best = trade.give.shape[2], 0.0
    one_product = list(product(range(steps + 1), repeat=len(lorries)))
    for loads in product(one_product, repeat=len(trade.crates)):
        load = np.array(loads).T
        leaves, comes = moved(load, lorries, trade.road.shape[0])
        if leaves.max() > steps or comes.max() > steps or (load @ trade.crates > room + 1e-9).any():
            continue
        lost = [trade.give[j, s, : leaves[j, s]].sum() for j, s in np.argwhere(leaves)]
        won = [trade.take[j, s, : comes[j, s]].sum() for j, s in np.argwhere(comes)]
        best = max(best, sum(won) - sum(lost))
    return best


@pytest.mark.parametrize("seed", range(12))
def test_no_load_of_two_lorries_between_three_stores_brings_more(seed: int) -> None:
    trade = some_trade(seed)
    for lorries in list(combinations(permutations(range(3), 2), 2))[:: 1 + seed % 3]:
        load = best_loads(trade, lorries, room=100)
        assert line_gains(trade, lorries, load).sum() == pytest.approx(the_most(trade, lorries, 100), abs=0.1)


def test_the_lorries_that_leave_are_nearly_always_the_best_ones() -> None:
    pairs, reached = list(permutations(range(3), 2)), []
    for seed in range(40):
        trade, best = some_trade(seed, products=5, road=70), 0.0
        for number in range(1, 4):  # two at most for each of three stores: never more than three together
            for lorries in combinations(pairs, number):
                if np.bincount(np.array(lorries).ravel(), minlength=3).max() <= 2:
                    best = max(best, with_lorries(trade, lorries, 100, least=0).worth)
        reached.append(choose(trade, room=100, least=0).worth / best)
    assert max(reached) == pytest.approx(1, abs=1e-3), "nothing can be better than the best"
    assert np.mean(np.array(reached) > 0.999) >= 0.75
    assert min(reached) > 0.85


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10**6), st.integers(2, 7), st.floats(1, 6), st.floats(5, 300))
def test_nothing_leaves_that_is_not_there_and_no_lorry_is_too_full(
    seed: int, stores: int, room: float, road: float
) -> None:
    trade = some_trade(seed, products=8, stores=stores, steps=4, road=road)
    plan = choose(trade, room=room, most=4, least=20)
    assert len(plan.lorries) == len(set(plan.lorries)) <= 4
    if not plan.lorries:
        return
    assert np.bincount(np.array(plan.lorries).ravel()).max() <= 2, "a store can load or unload two of them"
    leaves, comes = moved(plan.load, plan.lorries, stores)
    assert leaves.sum() == comes.sum() > 0
    assert (leaves <= np.isfinite(trade.give).sum(axis=2)).all()
    assert (plan.load @ trade.crates <= room + 1e-6).all()
    gains = line_gains(trade, plan.lorries, plan.load)
    assert gains[plan.load > 0].min() >= 0
    assert (gains.sum(axis=1) > [trade.road[pair] for pair in plan.lorries]).all(), "each one pays for itself"
    assert plan.worth == pytest.approx(gains.sum() - sum(trade.road[pair] for pair in plan.lorries), abs=0.1)


def test_a_lorry_that_costs_more_than_it_brings_does_not_leave() -> None:
    trade = some_trade(3, products=4)
    everything = np.maximum(trade.take, 0).sum()
    assert choose(trade, room=100, least=0).lorries
    dear = Trade(trade.give, trade.take, trade.crates, np.full((3, 3), everything + 1))
    assert not choose(dear, room=100, least=0).lorries


@pytest.mark.parametrize(("mean", "wide"), [(0.4, 1e-6), (3.0, 0.5), (40.0, 2.0)])
def test_what_is_asked_for_in_vain(mean: float, wide: float) -> None:
    """The short formula against the sum over every number that may be asked for."""
    number = np.arange(1, 400, dtype=float)
    more = at_least(number, np.array(mean), np.array(wide))
    assert more.sum() == pytest.approx(mean, rel=1e-6)
    for packs in (0, 1, 5, 40):
        assert missed(np.array(float(packs)), np.array(mean), np.array(wide)) == pytest.approx(
            more[packs:].sum(), abs=1e-6
        )


# ---------------------------------------------------------------- a real evening


@lru_cache(maxsize=1)
def evening() -> tuple[Live, BalancePlan]:
    live = Live.open()
    for _ in range(3):  # to a Thursday, a few days before Ramadan's first delivery
        live.run(live.usual_day())
    return live, live.plan_lorries(Rules())


def test_the_lorries_of_a_real_evening() -> None:
    live, plan = evening()
    stock, _ = live.stock()
    assert 1 <= len(plan.lorries) <= 8
    left = stock.copy()
    for lorry in plan.lorries:
        assert lorry.from_store != lorry.to_store
        assert lorry.gain_fils == sum(line.gain_fils for line in lorry.lines) - lorry.cost_fils
        assert lorry.gain_fils > LEAST_LORRY_FILS - len(lorry.lines), "each line is rounded on its own"
        assert lorry.crates == pytest.approx(sum(line.crates for line in lorry.lines))
        assert lorry.crates <= lorry.crates_max == CRATES
        for line in lorry.lines:
            left[line.product, lorry.from_store] -= line.units
            assert line.units > 0
    assert left.min() >= 0, "only what is there can leave"
    assert [lorry.gain_fils for lorry in plan.lorries] == sorted(
        (x.gain_fils for x in plan.lorries), reverse=True
    )
    assert 0 < plan.empty_percent < plan.empty_without_percent < 10


def test_when_nothing_is_worth_a_drive_every_pack_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    live, _ = evening()
    monkeypatch.setattr(balance, "LEAST_LORRY_FILS", 1_000_000)
    plan = live.plan_lorries(Rules())
    assert plan.lorries == ()
    assert plan.empty_percent == plan.empty_without_percent
    assert {case.choice for case in plan.cases} == {"mark_down", "wait"}


def test_the_three_amounts_of_a_surplus() -> None:
    _, plan = evening()
    places = [(case.product, case.store) for case in plan.cases]
    assert len(set(places)) == len(places) > 50
    moving = {(line.product, lorry.from_store) for lorry in plan.lorries for line in lorry.lines}
    for case in plan.cases:
        assert case.units > 0
        assert (case.move_to is None) == (case.move_fils is None)
        assert case.move_to != case.store
        amounts = {"move": case.move_fils, "mark_down": case.mark_down_fils, "wait": case.wait_fils}
        if case.choice == "move":
            assert (case.product, case.store) in moving
            assert amounts["move"] == max(amount for amount in amounts.values() if amount is not None)
        else:
            assert (case.product, case.store) not in moving
            assert amounts[case.choice] == max(case.mark_down_fils, case.wait_fils)
    assert {case.choice for case in plan.cases} == {"move", "mark_down", "wait"}
    assert (plan.too_much > 0).all()
    assert (plan.worth_fils > 0).all()
