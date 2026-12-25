"""What the lists and pages say about the products in the morning: one row for each, written anew every night."""

from datetime import date

import numpy as np

from science.catalogue.arrays import shelf
from science.live import Live
from science.money import VAT_BP
from science.types import C, Floats, Ints, J, K, S, SalesDay
from thaman.common.market_day import day_of
from thaman.common.rows import add
from thaman.desks.models import Desk, ProductNow, ProductWeek

WEEKS = 12  # in the lists
SPEED_DAYS = (
    14  # how fast something sells: the mean of the last two weeks, without the hours of an empty shelf
)
MOST_DAYS = 99.0
TOO_LONG = 21.0  # days on the shelf for what keeps; fresh goods have their life
NINE_IN_TEN = 1.6449


def net(gross_fils: Floats | Ints) -> Floats:
    return np.asarray(gross_fils * (10_000 / (10_000 + VAT_BP)), dtype=np.float64)


def by_cluster(by_store: Ints | Floats) -> Ints:
    """J x S to J x K, as sums."""
    member = np.eye(K, dtype=np.int64)[shelf().cluster_of]
    return np.asarray(np.rint(by_store @ member), dtype=np.int64)


def usual_in_cluster(prices: Ints) -> Ints:
    """J x K: the price of most stores of a cluster. In an experiment some stores have another one."""
    clusters = [prices[:, shelf().cluster_of == cluster] for cluster in range(K)]
    counts = [(group[:, :, None] == group[:, None, :]).sum(axis=2) for group in clusters]
    return np.stack(
        [group[np.arange(J), count.argmax(axis=1)] for group, count in zip(clusters, counts, strict=True)],
        axis=1,
    )


def profit_of(sales: SalesDay) -> Ints:
    """J x K: what was earned with each product on that day, after what was thrown away."""
    cost = sales.cost_fils[:, None]
    return by_cluster(net(sales.taken_fils) - cost * (sales.units + sales.wasted))


def _history(live: Live) -> tuple[Ints, Ints]:
    """J x W: packs in the weeks before the first day, and C: the day on which the first of them began."""
    rows = ProductWeek.objects.order_by("product_id").values_list("first_day", "units")
    category = shelf().category_of
    first = np.zeros(C, dtype=np.int64)
    first[category] = [day_of(day) for day, _ in rows]
    return np.array([units for _, units in rows], dtype=np.int64), first


def last_weeks(live: Live, morning: int) -> Ints:
    """J x WEEKS: packs in the last whole weeks of each category, oldest first; the weeks begin on its review day, as
    on the product page."""
    goods, books = shelf(), live.books
    before, first = _history(live)
    daily = books.units[:, :, : books.days].sum(axis=1, dtype=np.int64)
    weeks = np.zeros((J, WEEKS), dtype=np.int64)
    for category in range(C):
        mine = goods.category_of == category
        review = morning - (morning - (goods.review_weekday[category] - 1)) % 7
        for back in range(WEEKS):
            start = review - 7 * (WEEKS - back)
            column = start - books.first
            if column >= 0:
                weeks[mine, back] = daily[mine, column : column + 7].sum(axis=1)
            else:
                weeks[mine, back] = before[mine, (start - first[category]) // 7]
    return weeks


def _reactions(live: Live, prices: Ints, sold: Ints) -> tuple[Floats, Floats, Floats, Floats]:
    """How strongly people react, J x K with its range, and as one number for the lists (J x 3)."""
    if live.learned is None:  # the stand-in has learned nothing
        value, sd = np.full((J, K), 2.5), np.full((J, K), 0.35)
    else:
        from science.learn.expect import reactions

        value, sd = reactions(live.learned, prices)
    low, high = np.maximum(value - NINE_IN_TEN * sd, 0), value + NINE_IN_TEN * sd
    weight = (sold + 1) / (sold + 1).sum(axis=1, keepdims=True)
    return value, low, high, np.stack([(one * weight).sum(axis=1) for one in (value, low, high)], axis=1)


def _neighbours(live: Live, prices: Ints) -> tuple[Floats, Floats]:
    """J x M: who takes the buyers that leave a product, by the slots of its group; J: how many buy none here."""
    goods = shelf()
    if live.learned is None:
        others = goods.slot_used[goods.group_of] & (np.arange(J)[:, None] != goods.slots[goods.group_of])
        shares = 0.7 * others / np.maximum(others.sum(axis=1, keepdims=True), 1)
        return shares, np.asarray(1 - shares.sum(axis=1))
    from science.learn.expect import leavers

    return leavers(live.learned, prices)


def _shelves(live: Live, stock: Ints) -> tuple[Floats, Floats, list[str]]:
    """Days that the stock lasts, by store and all together, and a letter for the state of each shelf."""
    goods, books = shelf(), live.books
    window = slice(max(books.days - SPEED_DAYS, 0), books.days)
    open_share = np.maximum(books.open_permille[:, :, window] / 1000, 0.2)
    speed = (books.units[:, :, window] / open_share).mean(axis=2)
    days = np.where(stock > 0, np.minimum(stock / np.maximum(speed, 0.02), MOST_DAYS), 0.0)
    all_stores = np.minimum(stock.sum(axis=1) / np.maximum(speed.sum(axis=1), 0.02), MOST_DAYS)
    if live.sales is None:
        until_next = np.where(goods.fresh_row >= 0, 1, 3)[:, None].repeat(S, axis=1)
    else:
        until_next = live.sales.next_delivery
    longest = np.full(J, TOO_LONG)
    longest[goods.fresh] = goods.life
    letters = np.full((J, S), "f")
    letters[days > longest[:, None]] = "t"
    letters[days < until_next] = "s"
    letters[stock == 0] = "0"
    return days, all_stores, ["".join(row) for row in letters.tolist()]


def write_products(desk: Desk, live: Live, prices: Ints, morning: date) -> None:
    """`prices` is J x S: what the labels should show tomorrow morning."""
    goods, books = shelf(), live.books
    last = books.days - 1
    cost = books.cost_fils[:, last].astype(np.int64)
    in_cluster = usual_in_cluster(prices)
    week = by_cluster(books.units[:, :, last - 6 : last + 1].sum(axis=2, dtype=np.int64))
    month = books.units[:, :, max(last - 55, 0) : last + 1].sum(axis=1, dtype=np.int64)
    now, before = month[:, -28:].sum(axis=1), month[:, :-28].sum(axis=1)
    change = np.where(before > 0, 100 * (now / np.maximum(before, 1) - 1), 0.0)
    margin = 100 * (1 - cost[:, None] / net(in_cluster)).mean(axis=1)
    value, low, high, overall = _reactions(live, in_cluster, week)
    takes, leave = _neighbours(live, in_cluster)
    stock, _ = live.stock()
    days, all_days, letters = _shelves(live, stock)
    weeks = last_weeks(live, day_of(morning))
    since = np.stack(
        [
            books.price_since[:, np.flatnonzero(goods.cluster_of == cluster)].min(axis=1)
            for cluster in range(K)
        ],
        axis=1,
    )
    today = in_cluster != usual_in_cluster(books.price_fils[:, :, last].astype(np.int64))
    since = np.where(today, day_of(morning), since)
    profits = _last_profits(desk, live)
    rivals = books.rival_fils[:, :, last].astype(np.int64)

    rows = []
    for index in range(J):
        slots = goods.slots[goods.group_of[index]]
        rows.append(
            {
                "desk_id": desk.pk,
                "product_id": index + 1,
                "prices_fils": in_cluster[index].tolist(),
                "store_prices_fils": prices[index].tolist(),
                "cost_fils": int(cost[index]),
                "margin_percent": round(float(margin[index]), 1),
                "units_last_week": int(week[index].sum()),
                "change_percent": round(float(change[index]), 1),
                "reaction": [round(float(one), 2) for one in overall[index]],
                "stock_days": round(float(all_days[index]), 1),
                "weeks": weeks[index].tolist(),
                "stock": stock[index].tolist(),
                "stock_days_by_store": [round(float(one), 1) for one in days[index]],
                "stock_states": letters[index],
                "rivals_fils": rivals[:, index].tolist() if goods.known_value[index] else [],
                "details": {
                    "clusters": [
                        {
                            "reaction": [round(float(one[index, cluster]), 2) for one in (value, low, high)],
                            "units_last_week": int(week[index, cluster]),
                            "price_since": int(since[index, cluster]),
                        }
                        for cluster in range(K)
                    ],
                    "profits": [day[index] for day in profits],  # of the last seven days, by cluster
                    "neighbours": [
                        [int(slot) + 1, round(100 * float(share), 1)]
                        for slot, share in zip(slots, takes[index], strict=True)
                        if share > 0
                    ],
                    "leave_percent": round(100 * float(leave[index]), 1),
                },
            }
        )
    ProductNow.objects.filter(desk=desk).delete()
    add(ProductNow, rows)


def _last_profits(desk: Desk, live: Live) -> list[list[list[int]]]:
    """Days x J x K: the last six days as they stand in the rows of yesterday, and the day that is just over."""
    details = ProductNow.objects.filter(desk=desk).order_by("product_id").values_list("details", flat=True)
    old = [row["profits"] for row in details]
    days = [[product[day] for product in old] for day in range(len(old[0]))] if old else []
    if live.sales is not None:
        days.append(profit_of(live.sales).tolist())
    return days[-7:]
