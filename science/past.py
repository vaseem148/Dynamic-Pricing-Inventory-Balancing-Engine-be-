"""The last prices of a product, as the books have them, for the page that says why it should get another one."""

from science.catalogue.arrays import shelf
from science.types import HISTORY_WEEKS, Books, History

AT_MOST = 8


def past_prices(
    history: History, books: Books, product: int, cluster: int, at_most: int = AT_MOST
) -> list[tuple[int, int, float]]:
    """Oldest first: the first day of each price in the stores of the cluster, offers included, and how many packs all
    of them sold in a week. Two years are told by whole weeks, what comes after them by days."""
    goods = shelf()
    stores = goods.cluster_of == cluster
    start = int(history.first_day[goods.category_of[product]])
    prices = history.price_fils[product, stores][0]
    units = history.units[product, stores].sum(axis=0)
    seen = [(start + 7 * week, 7, int(prices[week]), int(units[week])) for week in range(HISTORY_WEEKS)]

    after = max(start + 7 * HISTORY_WEEKS, books.first)
    days = range(after, books.next_day)
    by_day = books.price_fils[product, stores][0]
    sold = books.units[product, stores].sum(axis=0)
    seen += [(day, 1, int(by_day[day - books.first]), int(sold[day - books.first])) for day in days]

    runs: list[list[int]] = []
    for first_day, length, price, packs in seen:
        if runs and runs[-1][2] == price:
            runs[-1][1] += length
            runs[-1][3] += packs
        else:
            runs.append([first_day, length, price, packs])
    return [(first, price, 7 * packs / length) for first, length, price, packs in runs[-at_most:]]
