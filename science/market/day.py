"""From one morning to the next: shoppers, closing time, lorries, deliveries, the other shops."""

from dataclasses import dataclass

import numpy as np

from science.market import rivals, supply
from science.market.shoppers import deviation, shopping
from science.market.state import State
from science.market.truth import usual_units
from science.market.world import UNIT, Market
from science.money import reduced_price
from science.types import AGES, G, J, R, S, SalesDay, ShopDay


@dataclass(slots=True, eq=False)
class Shop:
    """The market with the shop in it."""

    market: Market
    state: State
    plan: np.ndarray  # J x S: what head office believes a usual day of a season sells

    def day(self, shop: ShopDay) -> SalesDay:
        market, state, goods = self.market, self.state, self.market.shelf
        _check(shop)
        day = state.day
        before = state.ages
        at_the_rivals = rivals.prices(market, state)
        price, percent = shop.price_fils, shop.markdown_percent
        sold = shopping(market, state, price, percent, at_the_rivals)

        reduced = np.zeros((J, S), dtype=np.int64)
        reduced[goods.fresh] = sold.reduced.sum(axis=2)
        units = sold.full + reduced
        taken = sold.full * price
        sticker = reduced_price(np.repeat(price[goods.fresh][:, :, None], AGES, axis=2), percent)
        taken[goods.fresh] += (sold.reduced * sticker).sum(axis=2)

        wasted = supply.close(goods, state, sold.left, units, sold.open_share)
        moved = supply.move_packs(goods, state, shop.moves)
        brought = supply.deliveries(market, state, self.plan, day + 1)
        supply.put_on_shelf(goods, state, brought)
        if day % 7 == 6:
            known = deviation(market, price)[goods.known].astype(np.float64).mean(axis=1) * UNIT
            rivals.next_week(market, state, known, (day + 1) // 7)
        state.day = day + 1
        return SalesDay(
            day=day,
            units=units,
            reduced=reduced,
            taken_fils=taken,
            wasted=wasted,
            open_share=sold.open_share,
            visits=sold.visits,
            cost_fils=market.cost_fils[:, day // 7],
            delivered=brought,
            stock=state.stock.copy(),
            fresh_stock=state.ages.copy(),
            next_delivery=np.repeat(supply.days_until(goods, day + 1)[:, None], S, axis=1),
            rival_fils=at_the_rivals,
            moves=moved,
            sold_by_age=before - sold.left,
        )


def _check(shop: ShopDay) -> None:
    if shop.price_fils.shape != (J, S) or (shop.price_fils <= 0).any():
        raise ValueError("a price for every product in every store, please")
    if (
        shop.markdown_percent.shape[1:] != (S, AGES)
        or not ((shop.markdown_percent >= 0) & (shop.markdown_percent < 100)).all()
    ):
        raise ValueError("a markdown is between 0 and 99 percent")


def open_shop(market: Market) -> Shop:
    """The first morning of the two years: full shelves, and people who find the prices normal."""
    from science.market.world import HOUSEHOLDS

    goods = market.shelf
    plan = usual_units(market)
    season = market.need_factor[:, :, 0].mean(axis=1)[goods.group_of]
    speed = plan * season[:, None]
    stock, ages = supply.first_stock(goods, speed, 0)
    state = State(
        day=0,
        seen=np.zeros((HOUSEHOLDS, J), dtype=np.int16),
        image=np.zeros(HOUSEHOLDS, dtype=np.float32),
        stock=stock,
        ages=ages,
        speed=speed,
        rivals=np.zeros((R, G)),
    )
    return Shop(market, state, plan)
