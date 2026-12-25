"""The answers of an experiment can be trusted: also by somebody who looks every day."""

from contextlib import suppress

import numpy as np
import pytest

from science.catalogue.arrays import shelf
from science.decide.experiments import (
    BEFORE_DAYS,
    HARM_PERCENT,
    NoExperiment,
    Noise,
    always_valid,
    funnel,
    pairs_of_stores,
    profits,
    set_up,
    trust,
    usual,
)
from science.live import Live
from science.types import FIRST_DAY, Books, ExperimentSetup, G, K, S, ShopDay
from tests.science.made_up import made_up

GOODS = shelf()
PRODUCT = 259  # washing liquid


def differences(
    runs: int, days: int, effect: float = 0.0, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pairs of made-up stores before and during an experiment: noise of each day, and an error in what is thought
    usual that stays for the whole experiment, as large as `trusted` says."""
    roll, trusted, pairs = np.random.default_rng(seed), 0.45, 8
    sd = roll.uniform(0.5, 2.0, (runs, pairs, 1))
    wrong = roll.normal(0, 1, (runs, pairs, 1)) * sd * (trusted / BEFORE_DAYS) ** 0.5
    before = roll.normal(0, 1, (runs, pairs, BEFORE_DAYS)) * sd
    during = roll.normal(0, 1, (runs, pairs, days)) * sd + wrong + effect
    return before, during, trusted


def test_looking_every_day_for_six_weeks_raises_a_false_alarm_in_at_most_five_of_a_hundred_runs() -> None:
    seen = funnel(*differences(4000, 42))
    always = ((seen.low > 0) | (seen.high < 0)).any(axis=1).mean()
    single = ((seen.single_low > 0) | (seen.single_high < 0)).any(axis=1).mean()
    once = ((seen.single_low[:, -1] > 0) | (seen.single_high[:, -1] < 0)).mean()
    assert always <= 0.05
    assert single > 0.25, "who looks every day with a range for one look is fooled in every fourth experiment"
    assert 0.03 < once < 0.07, "which is right for somebody who looks once, at the end"


def test_the_range_holds_the_true_difference_on_all_days_together() -> None:
    seen = funnel(*differences(4000, 42, effect=0.8))
    inside = (seen.low <= 0.8) & (seen.high >= 0.8)
    assert inside.all(axis=1).mean() >= 0.95
    assert (seen.low[:, -1] > 0).mean() > 0.5, "and a real difference is found"


def test_no_experiment_in_the_real_market_finds_a_difference_where_none_is() -> None:
    """The same with real shoppers: 42 days on which nobody tried anything, read as if somebody had."""
    live = Live.open()
    for _ in range(42):
        live.run(live.usual_day())
    money = profits(live.books)
    before = money[:, :, live.books.columns(FIRST_DAY - BEFORE_DAYS, FIRST_DAY - 1)]
    during = money[:, :, live.books.columns(FIRST_DAY, FIRST_DAY + 41)]
    trusted = trust(before)
    usually, roll = usual(before, trusted), np.random.default_rng(5)
    always, single = [], []
    for group in range(G):
        for _ in range(4):
            pairs = np.array(
                pairs_of_stores(usually[group], np.ones(K, dtype=np.bool_), roll.integers(0, 2, 8))
            )
            each = [
                days[group][pairs[:, 1]] / usually[group][pairs[:, 1], None]
                - days[group][pairs[:, 0]] / usually[group][pairs[:, 0], None]
                for days in (before, during)
            ]
            seen = funnel(each[0], each[1], trusted)
            always.append(((seen.low > 0) | (seen.high < 0)).any())
            single.append(((seen.single_low > 0) | (seen.single_high < 0)).any())
    assert np.mean(always) <= 0.075  # five of a hundred, and the luck of 240 runs that share their days
    assert np.mean(single) > 0.2


def test_the_look_at_the_past_removes_as_much_noise_as_is_said() -> None:
    """Four weeks on which nobody tried anything: whatever an experiment finds in them is noise. The same stores
    without pairs and without their past, dealt out by chance, have several times as much of it."""
    live, roll = Live.open(), np.random.default_rng(4)
    live.learned = None
    now, setups = live.usual_day().price_fils, []
    for product in range(0, len(now), 3):
        with suppress(NoExperiment):
            setups.append(live.set_up_experiment(product, int(now[product].max() * 1.1), FIRST_DAY, 28))
    assert len(setups) > 60
    for _ in range(28):
        live.run(live.usual_day())
    earned = profits(live.books)[:, :, live.books.columns(FIRST_DAY, FIRST_DAY + 27)].mean(axis=2)
    clean, plain, said = [], [], []
    for setup in setups:
        seen = live.read_experiment(setup)
        a_week = 100 * seen.harm_line_fils / -HARM_PERCENT
        clean.append((seen.points[-1].effect_fils / a_week) ** 2)
        said.append(seen.noise_removed_percent)
        here = earned[GOODS.group_of[setup.product], np.array(setup.pairs).ravel()]
        dealt = np.stack([roll.permutation(here) for _ in range(40)]).reshape(40, 2, -1).mean(axis=2)
        plain.append(np.mean((7 * (dealt[:, 1] - dealt[:, 0]) / a_week) ** 2))
    removed = 100 * (1 - np.mean(clean) / np.mean(plain))
    assert removed > 75
    assert removed == pytest.approx(np.mean(said), abs=8)


def test_what_is_said_about_a_day_never_changes_later() -> None:
    before, during, trusted = differences(50, 30)
    whole = funnel(before, during, trusted)
    for days in (1, 9, 29):
        part = funnel(before, during[:, :, :days], trusted)
        for name in ("effect", "low", "high", "single_low", "single_high"):
            assert np.allclose(getattr(part, name), getattr(whole, name)[:, :days], rtol=0, atol=1e-9), name


def test_the_range_for_every_day_is_wider_than_that_of_a_single_look_and_never_gets_wider() -> None:
    days = np.arange(1, 43)
    noise = Noise(1.0, 0.01)
    half = always_valid(noise, days)
    assert (np.diff(half) < 0).all()
    assert (half > 1.96 * np.sqrt(noise.variance(days))).all()
    seen = funnel(*differences(200, 42))
    assert (np.diff(seen.high - seen.low, axis=1) <= 1e-12).all()


# ---------------------------------------------------------------- with the books of the shop


@pytest.fixture(scope="module")
def evening() -> tuple[Books, ExperimentSetup]:
    live = Live.open()
    price = int(live.books.price_fils[PRODUCT, 0, live.books.days - 1] * 1.1)
    return live.books, set_up(live.books, made_up(), PRODUCT, price, FIRST_DAY, 28)


def test_pairs_are_neighbours_in_what_they_earn_and_nobody_is_in_two(
    evening: tuple[Books, ExperimentSetup],
) -> None:
    books, setup = evening
    stores = [store for pair in setup.pairs for store in pair]
    assert len(stores) == len(set(stores)) == 16
    assert all(GOODS.cluster_of[a] == GOODS.cluster_of[b] for a, b in setup.pairs)
    before = profits(books)[:, :, books.columns(FIRST_DAY - BEFORE_DAYS, FIRST_DAY - 1)]
    usually = usual(before, trust(before))[GOODS.group_of[PRODUCT]]
    apart = [abs(np.log(usually[a] / usually[b])) for a, b in setup.pairs]
    by_chance = [
        abs(np.log(usually[a] / usually[b]))
        for a in range(S)
        for b in range(a)
        if GOODS.cluster_of[a] == GOODS.cluster_of[b]
    ]
    assert np.mean(apart) < 0.7 * np.mean(by_chance)


def test_a_coin_says_who_gets_the_other_price(evening: tuple[Books, ExperimentSetup]) -> None:
    books, setup = evening
    assert set_up(books, None, PRODUCT, setup.b_fils, FIRST_DAY, 28).pairs == setup.pairs
    sides = {set_up(books, None, PRODUCT, setup.b_fils, FIRST_DAY + later, 28).pairs for later in range(6)}
    assert len(sides) > 1


def test_the_plan_says_what_it_can_show(evening: tuple[Books, ExperimentSetup]) -> None:
    books, setup = evening
    assert setup.promised_fils.low < setup.promised_fils.value < setup.promised_fils.high
    longer = set_up(books, made_up(), PRODUCT, setup.b_fils, FIRST_DAY, 42)
    assert 0 < longer.smallest_visible_fils < setup.smallest_visible_fils
    if setup.visible_after_days is None:
        assert abs(setup.promised_fils.value) <= setup.smallest_visible_fils
    else:
        assert abs(setup.promised_fils.value) > setup.smallest_visible_fils - 1


def test_two_prices_that_cannot_be_compared_are_refused(evening: tuple[Books, ExperimentSetup]) -> None:
    books, _ = evening
    apart = next(
        product
        for product in range(300)
        if np.ptp(books.price_fils[product, :, books.days - 1])
        > 0.03 * books.price_fils[product, 0, books.days - 1]
    )
    prices = books.price_fils[apart, :, books.days - 1]
    with pytest.raises(NoExperiment, match="dearer than today's in some"):
        set_up(books, None, apart, int(prices.min() + prices.max()) // 2, FIRST_DAY, 28)
    same = next(
        product for product in range(300) if np.ptp(books.price_fils[product, :, books.days - 1]) == 0
    )
    with pytest.raises(NoExperiment, match="price of today"):
        set_up(books, None, same, int(books.price_fils[same, 0, books.days - 1]), FIRST_DAY, 28)


def test_an_experiment_from_its_first_day_to_its_last() -> None:
    """A price that is a third higher: many stay away, and the shop is told before the end."""
    live = Live.open()
    now = live.usual_day().price_fils
    setup = live.set_up_experiment(PRODUCT, int(now[PRODUCT].max() * 4 / 3), FIRST_DAY, 14)
    with_b = [b for _, b in setup.pairs]
    nothing_yet = live.read_experiment(setup)
    assert nothing_yet.points == ()
    assert nothing_yet.verdict == "too_early"
    assert nothing_yet.units_percent is None
    before: tuple[object, ...] = ()
    for day in range(16):
        price = live.usual_day().price_fils
        price[PRODUCT, with_b] = setup.b_fils if day < 14 else now[PRODUCT, with_b]
        live.run(ShopDay(price, live.usual_day().markdown_percent))
        seen = live.read_experiment(setup)
        assert len(seen.points) == min(day + 1, 14)
        assert seen.points[: len(before)] == before, "yesterday's points stay as they were"
        before = seen.points
    assert seen.units_percent is not None
    assert seen.units_percent.high < 0
    assert -95 < seen.units_percent.value < -50
    assert seen.units_percent.low >= -100
    assert 50 < seen.noise_removed_percent < 100
    assert seen.harm_line_fils < 0
    assert seen.stop_for_harm == (seen.points[-1].high_fils < seen.harm_line_fils)
