"""The labels on the shelves: how many are right, the shelf of one store, mending the silent ones, and the files for the
tills and for the shop on the net."""

import csv
import io
from collections import Counter
from datetime import datetime
from typing import Any

from science.catalogue import CHAIN_EN, Product, catalogue
from thaman.common.clock import now
from thaman.common.market_day import date_of
from thaman.common.problems import Problem
from thaman.contract.shelf import LabelsPage, MendLabels, ShelfLabel, StoreLabels, StoreShelf
from thaman.desk import log
from thaman.desks.labels import LabelState, state_of, tries_so_far
from thaman.desks.models import Desk, Label, Markdown, ProductNow
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed

ON_A_SHELF = len(catalogue().products)


def page(visit: Visit) -> LabelsPage:
    """A store manager sees the own store, everybody else all of them."""
    desk, at = visit.desk, now()
    counts: dict[int, Counter[LabelState]] = {
        store.id: Counter() for store in catalogue().stores if visit.store_id in {None, store.id}
    }
    for label in Label.objects.filter(desk=desk, store_id__in=counts):
        counts[label.store_id][state_of(label, tries_so_far(label, desk, at))] += 1
    asked, at_once = desk.labels_changed, desk.labels_at_once
    return LabelsPage(
        stores=[_counted(store_id, count) for store_id, count in counts.items()],
        last_night=asked,
        first_try_percent=round(100 * at_once / asked, 1) if asked else 100.0,
    )


def _counted(store_id: int, count: Counter[LabelState]) -> StoreLabels:
    waiting, silent = count["waiting"], count["silent"]
    return StoreLabels(
        store_id=store_id,
        labels=ON_A_SHELF,
        right=ON_A_SHELF - waiting - silent,
        waiting=waiting,
        silent=silent,
    )


def _known(store_id: int) -> None:
    if not 1 <= store_id <= len(catalogue().stores):
        raise Problem(404, "not_found", "There is no such store.")


def of_store(visit: Visit, store_id: int) -> StoreShelf:
    _known(store_id)
    visit.need_store(store_id)
    return _shelf(visit.desk, store_id, now())


def _shelf(desk: Desk, store_id: int, at: datetime) -> StoreShelf:
    cluster = catalogue().stores[store_id - 1].cluster_id - 1
    not_right = {label.product_id: label for label in Label.objects.filter(desk=desk, store_id=store_id)}
    off = _stickers(desk, store_id)
    rows = ProductNow.objects.filter(desk=desk).order_by("product_id")
    count: Counter[LabelState] = Counter()
    labels = []
    for product_id, prices, details in rows.values_list("product_id", "store_prices_fils", "details"):
        price, label = prices[store_id - 1], not_right.get(product_id)
        shows, till, tries = price, price, 1
        state: LabelState = "right"
        since = date_of(details["clusters"][cluster]["price_since"])
        if label is not None:
            tries, till, since = tries_so_far(label, desk, at), label.till_fils, label.since
            state = state_of(label, tries)
            shows = price if state == "right" else label.shows_fils
        count[state] += 1
        labels.append(
            ShelfLabel(
                product_id=product_id,
                state=state,
                shows_fils=shows,
                should_show_fils=price,
                till_fils=till,
                markdown_percent=off.get(product_id, 0),
                tries=tries,
                since=since,
            )
        )
    return StoreShelf(store=_counted(store_id, count), labels=labels)


def _stickers(desk: Desk, store_id: int) -> dict[int, int]:
    """What is off today for the packs that go off soon, by product; the most of it if there are several."""
    today = desk.day.isoformat()
    off: dict[int, int] = {}
    plans = Markdown.objects.filter(desk=desk, store_id=store_id, state="approved", last_day__gte=desk.day)
    for product_id, steps in plans.values_list("product_id", "steps"):
        percent = max((step["percent_off"] for step in steps if step["day"] == today), default=0)
        off[product_id] = max(off.get(product_id, 0), percent)
    return off


def mend(visit: Visit, store_id: int, body: MendLabels) -> StoreShelf:
    """Somebody went there. The label is right at once; the till takes the lower price until the next night, because it
    gets its prices only then."""
    visit.need("mend_labels")
    _known(store_id)
    visit.need_store(store_id)
    with open_day(visit) as desk:
        at, wrong = now(), Label.objects.filter(desk=desk, store_id=store_id, mended=False)
        if body.product_ids is not None:
            wrong = wrong.filter(product_id__in=body.product_ids)
        silent = [one for one in wrong if state_of(one, tries_so_far(one, desk, at)) == "silent"]
        Label.objects.filter(pk__in=[one.pk for one in silent]).update(mended=True)
        if silent:
            log.write(
                desk,
                visit,
                "labels_mended",
                count=len(silent),
                store_id=store_id,
                product_id=log.the_only([one.product_id for one in silent]),
            )
            tell_changed(desk.pk, "labels", "changes", "today")
        return _shelf(desk, store_id, at)


# ---------------------------------------------------------------- files


def dirhams(fils: int) -> str:
    return f"{fils // 100}.{fils % 100:02d}"


def tills_file(visit: Visit, store_id: int) -> str:
    """What the tills of a store take today, VAT included. Where a label shows something else, it is the lower one."""
    _known(store_id)
    visit.need_store(store_id)
    lower = dict(
        Label.objects.filter(desk=visit.desk, store_id=store_id).values_list("product_id", "till_fils")
    )
    file = io.StringIO()
    table = csv.writer(file)
    table.writerow(["product_id", "name", "name_ar", "size", "price_aed", "till_price_aed", "day"])
    rows = ProductNow.objects.filter(desk=visit.desk).order_by("product_id")
    for product_id, prices in rows.values_list("product_id", "store_prices_fils"):
        product, price = catalogue().products[product_id - 1], prices[store_id - 1]
        table.writerow(
            [
                product_id,
                _full_name(product),
                f"{product.name_ar} {product.brand_ar}",
                product.size,
                dirhams(price),
                dirhams(lower.get(product_id, price)),
                visit.desk.day.isoformat(),
            ]
        )
    return file.getvalue()


def shop_feed(visit: Visit) -> dict[str, Any]:
    """The prices of today for the shop on the net: by area, and in which stores there is something left."""
    goods, products = catalogue(), []
    rows = ProductNow.objects.filter(desk=visit.desk).order_by("product_id")
    for product_id, prices, stock in rows.values_list("product_id", "prices_fils", "stock"):
        product = goods.products[product_id - 1]
        products.append(
            {
                "id": product_id,
                "name": {"en": _full_name(product), "ar": f"{product.name_ar} {product.brand_ar}"},
                "size": product.size,
                "prices": [
                    {"area_id": area, "aed": dirhams(price)} for area, price in enumerate(prices, start=1)
                ],
                "in_stock_at": [store for store, packs in enumerate(stock, start=1) if packs > 0],
            }
        )
    return {
        "shop": CHAIN_EN,
        "day": visit.desk.day.isoformat(),
        "currency": "AED",
        "vat_included": True,
        "areas": [
            {
                "id": area.id,
                "name": {"en": area.name_en, "ar": area.name_ar},
                "store_ids": [store.id for store in goods.stores if store.cluster_id == area.id],
            }
            for area in goods.clusters
        ],
        "products": products,
    }


def _full_name(product: Product) -> str:
    return f"{product.brand} {product.name_en}"
