"""The market keeps its own rules: nobody gets a pack that is not there, nothing appears or disappears, and the same
people come on the same day."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from science.catalogue.arrays import shelf
from science.ladder import nearest
from science.live import Live
from science.market.day import Shop
from science.market.shoppers import _first_come, _take
from science.market.truth import reactions, usual_units
from science.types import AGES, FIRST_DAY, G, J, Move, S, SalesDay, ShopDay

GOODS = shelf()


@pytest.fixture(scope="module")
def evening() -> Live:
    return Live.open()


def shop_of(live: Live) -> Shop:
    """The same evening once more, to be changed freely."""
    return Shop(live._shop.market, live._shop.state.copy(), live._shop.plan)


def random_day(roll: np.random.Generator, usual: ShopDay, stock: np.ndarray) -> ShopDay:
    price = nearest(usual.price_fils * np.exp(roll.normal(0, 0.12, (J, S))))
    percent = roll.choice([0, 0, 0, 10, 25, 50, 90], size=(GOODS.fresh.size, S, AGES))
    moves = []
    for _ in range(40):
        product, start, end = int(roll.integers(J)), int(roll.integers(S)), int(roll.integers(S))
        if start != end:
            moves.append(Move(product, start, end, int(roll.integers(1, stock[product, start] + 4))))
    return ShopDay(price, percent, tuple(moves))


def moved(sales: SalesDay) -> np.ndarray:
    change = np.zeros((J, S), dtype=np.int64)
    for move in sales.moves:
        change[move.product, move.from_store] -= move.units
        change[move.product, move.to_store] += move.units
    return change


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 2**32 - 1))
def test_what_came_in_was_sold_or_thrown_away_or_moved_or_still_lies_there(seed: int) -> None:
    live = Live.open()
    roll = np.random.default_rng(seed)
    stock, ages = live.stock()
    for _ in range(3):
        day = random_day(roll, live.usual_day(), stock)
        sales = live.run(day)
        assert (sales.stock == stock + moved(sales) - sales.units - sales.wasted + sales.delivered).all()
        assert (sales.stock >= 0).all()
        assert (sales.fresh_stock >= 0).all()
        assert (sales.fresh_stock.sum(axis=2) == sales.stock[GOODS.fresh]).all()
        assert not sales.wasted[GOODS.fresh_row < 0].any(), "only fresh goods go off"
        assert (sales.reduced <= sales.units).all()
        assert sales.sold_by_age is not None
        assert (sales.sold_by_age.sum(axis=2) == sales.units[GOODS.fresh]).all()
        assert ((sales.open_share >= 0) & (sales.open_share <= 1)).all()
        assert not sales.units[sales.open_share == 0].any(), "nobody buys from an empty shelf"
        assert (sales.open_share[(stock > sales.units)] == 1).all(), "what is left was there all day"
        assert (sales.taken_fils <= sales.units * day.price_fils).all()
        there = sum(move.units for move in sales.moves)
        assert 0 < there <= sum(move.units for move in day.moves)
        stock, ages = sales.stock, sales.fresh_stock
    assert ages.shape == (GOODS.fresh.size, S, AGES)


def one_after_the_other(
    worth: np.ndarray, pack: np.ndarray, nothing: np.ndarray, stock: np.ndarray
) -> list[int]:
    left, none = stock.copy(), stock.size - 1
    choice = []
    for row in range(len(worth)):
        value = np.where(left[pack[row]] > 0, worth[row], -np.inf)
        best = int(value.argmax())
        taken = int(pack[row, best]) if value[best] > nothing[row] else none
        left[taken] -= 1
        choice.append(taken)
    return choice


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(1, 60), st.integers(2, 9))
def test_first_come_first_served_is_the_same_as_letting_them_in_one_by_one(
    seed: int, people: int, packs: int
) -> None:
    roll = np.random.default_rng(seed)
    choices = min(packs, 4)
    pack = np.stack([roll.permutation(packs)[:choices] for _ in range(people)])
    worth = roll.normal(0, 1, (people, choices)).astype(np.float32)
    nothing = roll.normal(-0.5, 1, people).astype(np.float32)
    stock = np.append(roll.integers(0, 6, packs), 1 << 40)
    worth[stock[pack] == 0] = -np.inf
    expected = one_after_the_other(worth, pack, nothing, stock)
    assert _first_come(worth.copy(), pack, nothing, stock).tolist() == expected


def test_buyers_in_front_take_the_oldest_and_the_others_the_newest() -> None:
    ages = np.array([[3, 0, 2, 4]])
    assert _take(ages, np.array([4]), np.array([0])).tolist() == [[0, 0, 1, 4]]
    assert _take(ages, np.array([0]), np.array([5])).tolist() == [[3, 0, 1, 0]]
    assert _take(ages, np.array([5]), np.array([4])).tolist() == [[0, 0, 0, 0]]


def test_another_price_in_one_group_changes_only_this_group_on_the_first_day(evening: Live) -> None:
    usual = evening.usual_day()
    group = 5
    dearer = usual.price_fils.copy()
    dearer[GOODS.members[group][0]] = nearest(dearer[GOODS.members[group][0]] * 1.15)
    one, two = shop_of(evening), shop_of(evening)
    first, second = one.day(usual), two.day(replace(usual, price_fils=dearer))
    others = GOODS.group_of != group
    assert (first.units[others] == second.units[others]).all()
    assert (first.visits == second.visits).all()
    product = GOODS.members[group][0]
    assert second.units[product].sum() < first.units[product].sum()
    # Later on some people come less often, and then the rest moves too, but only a little.
    for _ in range(4):
        first, second = one.day(usual), two.day(replace(usual, price_fils=dearer))
    apart = np.abs(first.units[others] - second.units[others]).sum() / first.units[others].sum()
    assert 0 < apart < 0.05


def test_a_shop_that_is_dear_for_what_everybody_compares_loses_visits(evening: Live) -> None:
    usual = evening.usual_day()
    dear, cheap = usual.price_fils.copy(), usual.price_fils.copy()
    dear[GOODS.known] = nearest(dear[GOODS.known] * 1.10)
    cheap[GOODS.known] = nearest(cheap[GOODS.known] * 0.90)
    visits = []
    for price in (dear, usual.price_fils, cheap):
        shop = shop_of(evening)
        visits.append([shop.day(replace(usual, price_fils=price)).visits.sum() for _ in range(14)][-1])
    assert visits[0] < visits[1] * 0.93
    assert visits[2] > visits[1] * 1.07


def with_full_shelves(evening: Live) -> Shop:
    shop = shop_of(evening)
    goods = GOODS
    shop.state.stock[:] = 10_000
    shop.state.ages[:] = 0
    shop.state.ages[np.arange(goods.fresh.size), :, goods.life - 1] = 10_000
    return shop


def test_the_truth_is_what_the_shoppers_do(evening: Live) -> None:
    """The formulas of science.market.truth against the simulation: ten products get 8 % dearer for good, one in each of
    ten groups, and over many days the packs they lose are the packs that the formula says."""
    from science.market.shoppers import deviation, shopping

    market = evening._shop.market
    usual = evening.usual_day().price_fils
    dearer = usual.copy()
    chosen = [GOODS.members[group][1] for group in range(0, 50, 5)]
    dearer[chosen] = np.rint(dearer[chosen] * 1.08).astype(np.int64)
    none = np.zeros((GOODS.fresh.size, S, AGES), dtype=np.int64)
    rivals = evening.books.rival_fils[:, :, evening.books.days - 1].astype(np.int64)
    sold = []
    for price in (usual, dearer):
        shop = with_full_shelves(evening)
        shop.state.seen[:] = deviation(market, price).T[market.store_of]  # nobody is surprised any more
        total = np.zeros(J)
        for day in range(200, 240):
            shop.state.day = day
            shop.state.image[:] = 0
            total += shopping(market, shop.state, price, none, rivals).full.sum(axis=1)
        sold.append(total)
    from science.market.shoppers import rival_index

    index = rival_index(market, rivals)
    expected = usual_units(market, dearer, index).sum(axis=1) / usual_units(market, usual, index).sum(axis=1)
    lost = 1 - sold[1][chosen].sum() / sold[0][chosen].sum()
    promised = 1 - (expected[chosen] * sold[0][chosen]).sum() / sold[0][chosen].sum()
    assert lost == pytest.approx(promised, abs=0.03)
    assert 0.12 < promised < 0.35
    own, reach = reactions(market, usual, index)
    assert 1 < own.min() < own.max() < 8
    assert reach.shape == (G, 4)
    assert ((reach > 0.05) & (reach < 0.8)).all()


@pytest.mark.parametrize("chance", [0.0, 0.0004, 0.004])
def test_a_day_on_which_hardly_anybody_comes(evening: Live, chance: float) -> None:
    shop, usual = shop_of(evening), evening.usual_day()
    quiet = replace(shop.market, visit=np.full(shop.market.visit.size, chance))
    percent = np.full_like(usual.markdown_percent, 30)
    lonely = Shop(quiet, shop.state, shop.plan)
    visits = [int(lonely.day(ShopDay(usual.price_fils, percent)).visits.sum()) for _ in range(5)]
    assert sum(visits) <= 6000 * 5 * chance * 3
    assert (chance == 0) == (sum(visits) == 0)


def test_old_packs_go_faster_with_a_sticker(evening: Live) -> None:
    usual = evening.usual_day()
    percent = np.zeros((GOODS.fresh.size, S, AGES), dtype=np.int64)
    left, sold = [], []
    for off in (0, 30, 60):
        percent[:, :, 0] = off
        shop = shop_of(evening)
        _, ages = evening.stock()
        sales = shop.day(replace(usual, markdown_percent=percent.copy()))
        left.append(int(sales.wasted.sum()))
        sold.append(int(sales.units[GOODS.fresh].sum()))
        assert ages[:, :, 0].sum() > 0
    assert left[0] > left[1] > left[2]
    assert sold[2] > sold[0]


def test_a_move_takes_the_oldest_packs_and_only_what_is_there(evening: Live) -> None:
    stock, ages = evening.stock()
    row = int(np.argmax((ages > 0).sum(axis=2).max(axis=1)))
    store = int(np.argmax((ages[row] > 0).sum(axis=1)))
    product, there = int(GOODS.fresh[row]), int(stock[int(GOODS.fresh[row]), store])
    from science.market.supply import move_packs

    shop = shop_of(evening)
    other = (store + 1) % S
    done = move_packs(
        GOODS, shop.state, (Move(product, store, other, 1), Move(product, store, other, there + 5))
    )
    assert [move.units for move in done] == [1, there - 1]
    assert shop.state.stock[product, store] == 0
    assert (shop.state.ages[row, other] == ages[row, other] + ages[row, store]).all()
    assert shop.state.stock.sum() == stock.sum()
    with pytest.raises(ValueError, match="not a move"):
        move_packs(GOODS, shop.state, (Move(product, store, store, 1),))


def test_a_shop_day_that_makes_no_sense_is_refused(evening: Live) -> None:
    usual = evening.usual_day()
    with pytest.raises(ValueError, match="price"):
        shop_of(evening).day(replace(usual, price_fils=usual.price_fils * 0))
    with pytest.raises(ValueError, match="markdown"):
        shop_of(evening).day(replace(usual, markdown_percent=usual.markdown_percent + 100))
    assert evening.day == FIRST_DAY
