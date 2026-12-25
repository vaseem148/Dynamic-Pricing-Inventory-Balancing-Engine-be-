"""The stand-in for the science keeps the promises on which the service relies."""

import numpy as np

from science.types import Move, Rules, ShopDay
from thaman.night.fake import FakeLive


def decided(live: FakeLive) -> ShopDay:
    usual = live.usual_day()
    percent = usual.markdown_percent.copy()
    percent[:, :, 0] = 30
    price = usual.price_fils.copy()
    price[::2] += 50
    return ShopDay(price, percent, (Move(3, 0, 1, 2),))


def test_no_pack_appears_or_gets_lost() -> None:
    live = FakeLive.open()
    for _ in range(3):
        before, _ = live.stock()
        sales = live.run(decided(live))
        moved = np.zeros_like(before)
        for move in sales.moves:
            moved[move.product, move.from_store] -= move.units
            moved[move.product, move.to_store] += move.units
        assert (before + moved + sales.delivered - sales.units - sales.wasted == sales.stock).all()
        assert (sales.stock >= 0).all()
        assert (sales.fresh_stock >= 0).all()
        assert (sales.taken_fils >= 0).all()


def test_a_replay_gives_the_same_sales() -> None:
    live, days = FakeLive.open(), []
    for _ in range(4):
        days.append(decided(live) if live.day % 2 else live.usual_day())
        last = live.run(days[-1])
    again = FakeLive.replay(days)
    assert again.day == live.day
    assert (again.sales is not None) and (again.sales.taken_fils == last.taken_fils).all()
    assert (again.books.units == live.books.units).all()


def test_there_is_something_to_decide_on_every_page() -> None:
    live, rules = FakeLive.open(), Rules()
    proposals = live.propose_prices(rules, 2)
    assert 20 <= len(proposals) <= 60
    for one in proposals:
        same = next(option for option in one.options if option.price_fils == one.new_fils)
        assert (same.gain_fils, same.sure_percent) == (one.gain_fils, one.sure_percent)
        assert same.stopped_by is None
    assert len(live.plan_markdowns(rules)) > 50
    plan = live.plan_lorries(rules)
    assert plan.lorries
    assert plan.cases
