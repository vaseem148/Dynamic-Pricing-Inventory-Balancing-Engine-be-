"""The laboratory is fair: the rules meet the same shoppers and differ in nothing but their decisions."""

from dataclasses import fields

import numpy as np
import pytest

from science import lab
from science.catalogue.arrays import shelf
from science.files import load_json
from science.lab.race import known_basket
from science.lab.strategies import CostPlus, FollowCheapest, NeverChange, Thaman
from science.lab.summary import over_markets
from science.live import Live
from science.types import LAB_MARKETS, LabTotals, Rules, StrategyCode
from thaman.contract.lab import LabResult

GOODS = shelf()


def same(one: LabTotals, other: LabTotals) -> bool:
    return all(np.array_equal(getattr(one, f.name), getattr(other, f.name)) for f in fields(LabTotals))


def test_the_old_rule_is_the_one_of_the_first_page() -> None:
    """Every page says "against the old rule", and means the same shop on the same days."""
    told, kept = lab.run("cost_plus", 1, 2, Rules()), load_json("old_rule")
    for name in ("profit_fils", "sales_fils", "visits", "wasted_fils"):
        by_day = np.array(kept[name]).sum(axis=1)
        assert getattr(told, name).tolist() == [by_day[:7].sum(), by_day[7:14].sum()], name


def test_a_run_again_gives_the_same_and_tells_after_each_week() -> None:
    told: list[int] = []
    once = lab.run("follow_cheapest", 2, 2, Rules(), lambda: told.append(1))
    assert told == [1, 1]
    assert same(once, lab.run("follow_cheapest", 2, 2, Rules()))
    assert not same(once, lab.run("follow_cheapest", 3, 2, Rules()))
    one, other = (Thaman(Rules()).tomorrow(Live.open(2)) for _ in range(2))
    assert np.array_equal(one.price_fils, other.price_fils)
    assert np.array_equal(one.markdown_percent, other.markdown_percent)


def test_whoever_shows_the_progress_can_end_the_run() -> None:
    class EnoughError(Exception):
        pass

    def stop() -> None:
        raise EnoughError

    with pytest.raises(EnoughError):
        lab.run("never_change", 2, 26, Rules(), stop)


def test_the_same_people_come_whatever_the_rule_is() -> None:
    """On the first day; later more of them come where the prices that everybody compares are low."""
    evenings = {code: Live.open(2) for code in lab.STRATEGIES}
    days = [live.run(lab.STRATEGIES[code](Rules()).tomorrow(live)) for code, live in evenings.items()]
    assert all(np.array_equal(day.visits, days[0].visits) for day in days)
    assert len({day.taken_fils.sum() for day in days}) == len(days), "but they buy other things"


# ---------------------------------------------------------------- what each rule does


def test_never_change_means_never() -> None:
    live, rule = Live.open(3), NeverChange(Rules())
    first = live.usual_day().price_fils
    for _ in range(8):
        shop = rule.tomorrow(live)
        assert np.array_equal(shop.price_fils, first)
        assert known_basket(live, shop) == 0
        live.run(shop)


def test_the_cheapest_shop_is_followed_with_what_everybody_compares() -> None:
    live, rule, old = Live.open(2), FollowCheapest(Rules()), CostPlus(Rules())
    asks = GOODS.known[GOODS.permission[GOODS.known]]  # a rise of these needs the ministry
    for _ in range(7):
        now, shop, usual = live.usual_day().price_fils, rule.tomorrow(live), old.prices(live)
        others = np.setdiff1d(np.arange(len(now)), GOODS.known)
        assert np.array_equal(shop.price_fils[others], usual[others])
        assert (shop.price_fils[asks] <= now[asks]).all()
        live.run(shop)
    # A week later every category had its day.
    cheapest = live.books.rival_fils[:, GOODS.known, live.books.days - 1].min(axis=0)
    ours = live.usual_day().price_fils[GOODS.known].max(axis=1)
    free = ~GOODS.permission[GOODS.known]
    assert np.median(ours[free] / cheapest[free]) == pytest.approx(1, abs=0.03)


def test_thaman_does_what_the_desk_would_propose() -> None:
    live, rules = Live.open(2), Rules()
    rule = Thaman(rules)
    for _ in range(2):
        shop, now = rule.tomorrow(live), live.usual_day().price_fils
        proposed = now.copy()
        for one in live.propose_prices(rules, live.day % 7 + 1):
            proposed[one.product, GOODS.cluster_of == one.cluster] = one.new_fils
        assert np.array_equal(shop.price_fils, proposed)
        assert (proposed != now).any()
        plans = live.plan_markdowns(rules, price_fils=proposed)
        percent = np.zeros_like(shop.markdown_percent)
        for plan in plans:
            row, left = GOODS.fresh_row[plan.product], plan.last_day - live.day
            percent[row, plan.store, left] = next(
                step.percent_off for step in plan.steps if step.day == live.day
            )
        assert np.array_equal(shop.markdown_percent, percent)
        live.run(shop)


def test_the_rules_of_a_visitor_count_in_the_laboratory() -> None:
    live = Live.open(2)
    now = live.usual_day().price_fils
    small, usual = (
        np.abs(Thaman(Rules(largest_step_percent=step)).prices(live) / now - 1).max() for step in (3, 10)
    )
    assert 0 < small <= 0.03 < usual <= 0.10


# ---------------------------------------------------------------- the summary


def totals(code: StrategyCode, market: int, *profit: int) -> LabTotals:
    money, share = np.array(profit, dtype=np.int64), np.full(len(profit), 0.02)
    return LabTotals(code, market, money, 4 * money, money // 10, money // 50, share, -share)


def test_each_market_is_compared_with_itself_and_the_range_comes_from_the_markets() -> None:
    runs = [totals("cost_plus", market, 1000 * market, 3000 * market) for market in (2, 3, 4)]
    gains = {2: (1100, 3300), 3: (1200, 3600), 4: (1300, 3900)}  # 10, 20 and 30 percent
    runs += [totals("thaman", market, *(market * fils for fils in gains[market])) for market in gains]
    told = LabResult.model_validate(lab.summary(runs))
    assert (told.weeks, told.markets) == (2, 3)
    measure, thaman = told.strategies  # in the order of the page, whatever came first
    assert (measure.code, thaman.code) == ("cost_plus", "thaman")
    assert (measure.profit_percent.low, measure.profit_percent.high) == (0, 0)
    half = 2.920 * 10 / 3**0.5  # Student's t with two degrees of freedom, nine times out of ten
    seen = thaman.profit_percent
    assert (seen.value, seen.low, seen.high) == (20, round(20 - half, 2), round(20 + half, 2))
    assert [(str(week.starts), week.profit_percent) for week in thaman.weeks] == [
        ("2027-01-18", 20),
        ("2027-01-25", 20),
    ]
    assert thaman.wasted_percent.value == 0.5
    assert (thaman.empty_shelf_percent.value, thaman.price_level_percent.value) == (2, -2)


def test_one_market_says_nothing_about_the_next_one() -> None:
    assert over_markets([7.123]) == {"value": 7.12, "low": 7.12, "high": 7.12}


def test_the_prepared_result_is_complete() -> None:
    told = LabResult.model_validate(load_json("lab"))
    assert told.weeks == 26
    assert 1 < told.markets <= len(LAB_MARKETS)
    found = {one.code: one for one in told.strategies}
    assert list(found) == list(lab.STRATEGIES)
    assert all(len(one.weeks) == 26 for one in told.strategies)
    assert found["cost_plus"].profit_percent.value == 0
    assert found["thaman"].profit_percent.low > 0, "in all of these markets together it earns more, surely"
