"""What the science says arrives on the pages: the same numbers, ids that begin with one, dates, whole fils."""

import json
from datetime import date
from typing import Any

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from science import calendar
from science.types import (
    DESK_DAYS,
    FIRST_DAY,
    BalancePlan,
    Driver,
    ExperimentPoint,
    ExperimentReading,
    ExperimentSetup,
    J,
    K,
    Lorry,
    LorryLine,
    MarkdownPlan,
    MarkdownStep,
    MarkdownWay,
    PriceOption,
    PriceProposal,
    Range,
    RuleCheck,
    Rules,
    S,
    StockCase,
)
from thaman.common.market_day import date_of, day_of
from thaman.contract.balance import Lorry as LorryShown
from thaman.contract.balance import StockCase as StockCaseShown
from thaman.contract.balance import StoreStock
from thaman.contract.experiments import ExperimentPoint as PointShown
from thaman.contract.fresh import MarkdownPage
from thaman.contract.prices import PriceOption as OptionShown
from thaman.contract.prices import ProposalPage
from thaman.desk import shapes

numbers = st.floats(-1e6, 1e6, allow_nan=False)
shares = st.floats(0, 100, allow_nan=False)
prices = st.integers(50, 19_999)
products = st.integers(0, J - 1)
days = st.integers(FIRST_DAY, FIRST_DAY + DESK_DAYS)


@st.composite
def ranges(draw: st.DrawFn) -> Range:
    low, value, high = sorted(draw(st.tuples(numbers, numbers, numbers)))
    return Range(value, low, high)


options = st.builds(
    PriceOption,
    price_fils=prices,
    units=ranges(),
    profit_fils=ranges(),
    stopped_by=st.sampled_from([None, "largest_step", "permission"]),
    gain_fils=ranges(),
    sure_percent=shares,
    if_wrong_fils=ranges(),
    neighbours=st.lists(st.tuples(products, numbers, st.integers(-9999, 9999)), max_size=3).map(tuple),
)
proposals = st.builds(
    PriceProposal,
    product=products,
    cluster=st.integers(0, K - 1),
    now_fils=prices,
    new_fils=prices,
    gain_fils=ranges(),
    sure_percent=shares,
    drivers=st.lists(
        st.builds(
            Driver,
            code=st.sampled_from(["cost_up", "event_near", "stock_high"]),
            value=numbers,
            event=st.sampled_from([None, "ramadan_eve", "pay_day"]),
        ),
        min_size=1,
        max_size=4,
    ).map(tuple),
    rules=st.lists(
        st.builds(
            RuleCheck,
            code=st.sampled_from(["least_margin", "largest_step", "known_value"]),
            limit=numbers,
            value=numbers,
            kept=st.booleans(),
            decided=st.booleans(),
        ),
        max_size=3,
    ).map(tuple),
    options=st.lists(options, min_size=1, max_size=6).map(tuple),
    reaction=ranges(),
    neighbours=st.lists(st.tuples(products, numbers, st.integers(-9999, 9999)), max_size=3).map(tuple),
    if_wrong_fils=ranges(),
    stock_days=st.floats(0, 200),
    event=st.sampled_from([None, "ramadan_first", "eid_al_fitr"]),
)


def through_the_database(fields: Any) -> Any:
    """What comes back from a jsonb column."""
    return json.loads(json.dumps(fields))


@given(day=st.integers(0, 1500))
def test_a_day_of_the_science_is_the_same_date_everywhere(day: int) -> None:
    assert date_of(day) == calendar.date_of(day)
    assert day_of(date_of(day)) == day


def test_the_first_day_of_a_desk_is_the_monday_three_weeks_before_ramadan() -> None:
    assert date_of(FIRST_DAY) == date(2027, 1, 18)


@given(found=proposals)
def test_a_proposal_has_the_same_numbers_on_its_page(found: PriceProposal) -> None:
    row = shapes.proposal(
        found,
        starts=date(2027, 1, 19),
        cost_fils=400,
        rivals_fils=[0, 975, 1050],
        weeks_seen=103,
        prices_seen=7,
    )
    details = through_the_database(row["details"])
    page = ProposalPage.model_validate(
        {
            **details,
            "proposal": {
                "id": 1,
                "state": "open",
                "suggested_by": None,
                "decided_by": None,
                "decided_at": None,
                "change_percent": shapes.change_percent(row["now_fils"], row["new_fils"]),
                "margin_now_percent": shapes.margin_percent(row["now_fils"], 400),
                "margin_new_percent": shapes.margin_percent(row["new_fils"], 400),
                "gain": {
                    "value": row["gain_fils"],
                    "low": row["gain_low_fils"],
                    "high": row["gain_high_fils"],
                },
                **{name: row[name] for name in ("product_id", "category_id", "cluster_id", "now_fils")},
                **{name: row[name] for name in ("new_fils", "sure_percent", "driver", "decided_by_rule")},
                "starts": row["starts"],
            },
            "past": [],
            "note": None,
        }
    )
    assert page.proposal.product_id == found.product + 1
    assert page.proposal.cluster_id == found.cluster + 1
    assert abs(page.proposal.gain.value - found.gain_fils.value) <= 0.5
    assert page.proposal.gain.low <= page.proposal.gain.value <= page.proposal.gain.high
    assert [option.price_fils for option in page.options] == [option.price_fils for option in found.options]
    assert [option.allowed for option in page.options] == [o.stopped_by is None for o in found.options]
    assert [effect.product_id for effect in page.neighbours] == [one[0] + 1 for one in found.neighbours]
    # The first shop does not sell it, so it is not among them.
    assert [(rival.rival_id, rival.price_fils) for rival in page.rivals] == [(2, 975), (3, 1050)]
    assert page.event in {None, "ramadan", "eid_al_fitr"}
    decided = [check.code for check in found.rules if check.decided]
    assert page.proposal.decided_by_rule == (decided[0] if decided else None)


@given(found=proposals)
def test_each_price_of_the_ladder_keeps_what_a_suggestion_needs(found: PriceProposal) -> None:
    row = shapes.proposal(
        found, starts=date(2027, 1, 19), cost_fils=400, rivals_fils=[], weeks_seen=1, prices_seen=1
    )
    for stored, option in zip(through_the_database(row["details"]["options"]), found.options, strict=True):
        assert abs(stored["if_wrong"]["low"] - option.if_wrong_fils.low) <= 0.5
        assert [one["product_id"] - 1 for one in stored["neighbours"]] == [
            one[0] for one in option.neighbours
        ]
        assert set(OptionShown.model_validate(stored).model_dump()) == set(OptionShown.model_fields)


steps = st.lists(
    st.builds(
        MarkdownStep,
        day=days,
        percent_off=st.sampled_from([0, 10, 20, 25, 30, 40, 50, 60]),
        price_fils=prices,
        sold=st.floats(0, 50),
        left=st.floats(0, 50),
    ),
    min_size=1,
    max_size=6,
).map(tuple)
plans = steps.flatmap(
    lambda today: st.builds(
        MarkdownPlan,
        product=products,
        store=st.integers(0, S - 1),
        units=st.integers(1, 60),
        last_day=days,
        price_fils=prices,
        steps=steps,
        ways=st.tuples(st.integers(0, 9999), st.integers(0, 9999), st.integers(0, 9999)).map(
            lambda money: (
                MarkdownWay("plan", money[0], 5.0, 0.4),
                MarkdownWay("usual", money[1], 4.0, 1.4),
                MarkdownWay("nothing", money[2], 3.0, 2.4),
            )
        ),
        today=st.just(today),
        today_money_fils=st.just(tuple(range(len(today)))),
        left_at_the_end=st.lists(st.floats(0, 1), min_size=1, max_size=20).map(tuple),
        sold_per_day_normally=st.floats(0, 90),
    )
)


@given(plan=plans)
def test_a_markdown_says_what_it_brings_against_the_other_two_ways(plan: MarkdownPlan) -> None:
    row = shapes.markdown(plan, moving_instead_fils=1250)
    page = MarkdownPage.model_validate(
        {
            **through_the_database(row["details"]),
            "markdown": {
                **{name: value for name, value in row.items() if name != "details"},
                "id": 1,
                "days_left": 1,
                "at_most_percent": row["limit_percent"],
                "state": "open",
                "decided_by": None,
            },
        }
    )
    plan_way, usual, nothing = plan.ways
    assert page.markdown.gain_over_usual_fils == plan_way.money_fils - usual.money_fils
    assert page.markdown.gain_over_nothing_fils == plan_way.money_fils - nothing.money_fils
    assert page.markdown.store_id == plan.store + 1
    assert page.markdown.last_day == date_of(plan.last_day)
    assert [step.percent_off for step in page.markdown.steps] == [step.percent_off for step in plan.steps]
    assert [one.money_fils for one in page.today] == list(plan.today_money_fils)
    assert [chance.left for chance in page.left_at_the_end] == list(range(len(page.left_at_the_end)))


def test_what_never_happens_is_not_in_the_list_of_chances() -> None:
    assert shapes.chances((0.5, 0.0, 0.4999, 0.0001, 0.0)) == [
        {"left": 0, "percent": 50.0},
        {"left": 1, "percent": 0.0},
        {"left": 2, "percent": 50.0},
    ]
    assert shapes.chances((1.0, 0.0)) == [{"left": 0, "percent": 100.0}]


def test_lorries_and_cases_name_the_stores_of_the_pages() -> None:
    plan = BalancePlan(
        lorries=(Lorry(0, 19, 141.26, 11.94, 40, 9000, 31250, (LorryLine(299, 36, 11.94, 40250),)),),
        cases=(
            StockCase(0, 0, 14, 19, 5200, 3100, -900, "move"),
            StockCase(4, 2, 3, None, None, 10, 0, "wait"),
        ),
        too_much=np.arange(S),
        short=np.arange(S)[::-1],
        worth_fils=np.arange(S) * 100,
        empty_percent=2.25,
        empty_without_percent=2.75,
    )
    (lorry,) = shapes.lorries(plan, leaves=date(2027, 1, 18))
    shown = LorryShown.model_validate({**lorry, "id": 7, "state": "open", "decided_by": None})
    assert (shown.from_store_id, shown.to_store_id, shown.lines[0].product_id) == (1, 20, 300)
    assert (shown.kilometres, shown.crates, shown.gain_fils) == (141.3, 11.9, 31250)
    cases = [StockCaseShown.model_validate(case) for case in shapes.stock_cases(plan)]
    assert (cases[0].product_id, cases[0].store_id, cases[0].move_to_store_id) == (1, 1, 20)
    assert cases[1].move_to_store_id is None
    assert cases[1].move_fils is None
    stores = [StoreStock.model_validate(store) for store in shapes.store_stock(plan)]
    assert [(one.store_id, one.too_much, one.worth_fils) for one in stores[:2]] == [(1, 0, 0), (2, 1, 100)]


setups = st.builds(
    ExperimentSetup,
    product=products,
    a_fils=st.lists(prices, min_size=K, max_size=K).map(lambda four: np.array(four, dtype=np.int64)),
    b_fils=prices,
    pairs=st.permutations(range(S)).map(
        lambda order: tuple((order[2 * pair], order[2 * pair + 1]) for pair in range(S // 2))
    ),
    first_day=days,
    days=st.integers(14, 42),
    promised_fils=st.tuples(st.integers(-999, 0), st.integers(0, 50), st.integers(50, 999)).map(
        lambda three: Range(three[1], three[0], three[2])
    ),
    visible_after_days=st.none() | st.integers(7, 42),
    smallest_visible_fils=st.integers(1, 5000),
)


@given(setup=setups)
def test_an_experiment_comes_back_from_its_row_as_it_went_in(setup: ExperimentSetup) -> None:
    back = shapes.experiment_setup(shapes.experiment(setup))
    assert (back.a_fils == setup.a_fils).all()
    for name in (
        "product",
        "b_fils",
        "pairs",
        "first_day",
        "days",
        "promised_fils",
        "visible_after_days",
        "smallest_visible_fils",
    ):
        assert getattr(back, name) == getattr(setup, name)


def test_the_price_of_a_is_the_one_of_most_stores_that_keep_it() -> None:
    a_stores = [0, 1, 2, 5, 6]
    clusters = [shapes.cluster_of(store + 1) for store in a_stores]
    prices_of_a = np.array([995, 1050, 1099, 1150])
    setup = ExperimentSetup(
        product=3,
        a_fils=prices_of_a,
        b_fils=1025,
        pairs=tuple((store, 19 - store) for store in a_stores),
        first_day=FIRST_DAY + 1,
        days=28,
        promised_fils=Range(1, 0, 2),
        visible_after_days=None,
        smallest_visible_fils=3,
    )
    most = max(set(clusters), key=clusters.count)
    assert shapes.experiment(setup)["a_fils"] == prices_of_a[most - 1]


def test_the_days_of_an_experiment_and_what_is_known_after_the_last_one() -> None:
    reading = ExperimentReading(
        points=(
            ExperimentPoint(1, 10.4, -200.0, 220.0, -90.0, 110.0),
            ExperimentPoint(2, 30.6, -99.5, 160.4, -20.0, 80.0),
        ),
        units_percent=Range(12.34, 3.0, 20.0),
        noise_removed_percent=61.26,
        harm_line_fils=-50.0,
        verdict="too_early",
        stop_for_harm=False,
    )
    points = [PointShown.model_validate(point) for point in shapes.experiment_points(reading)]
    assert [(point.day, point.effect_fils) for point in points] == [(1, 10), (2, 31)]
    now = shapes.experiment_reading(reading)
    assert (now["days_seen"], now["effect_fils"], now["effect_high_fils"]) == (2, 31, 160)
    assert (now["noise_removed_percent"], now["units_percent"]["value"]) == (61.3, 12.3)

    nothing_yet = ExperimentReading((), None, 0.0, -50.0, "too_early", stop_for_harm=False)
    assert shapes.experiment_points(nothing_yet) == []
    assert shapes.experiment_reading(nothing_yet)["effect_fils"] is None


def test_the_rules_are_the_same_on_both_sides() -> None:
    usual = shapes.contract_rules(Rules())
    assert shapes.science_rules(usual) == Rules()
    assert usual.largest_step_percent == Rules().largest_step_percent


def test_money_and_shares_as_a_person_works_them_out() -> None:
    # 10.50 with VAT is 10.00 without; a cost of 7.50 leaves a quarter.
    assert shapes.margin_percent(1050, 750) == 25.0
    assert shapes.margin_percent(1050, 1100) == -10.0
    assert shapes.change_percent(1000, 1075) == 7.5
    assert shapes.profit_fils(10, 1050, 750) == 2500
    assert str(shapes.percent(-0.01)) == "0.0"
