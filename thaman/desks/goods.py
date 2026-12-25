"""The chain and its products: the lists, and the page of one product with its two years."""

from collections import defaultdict
from datetime import timedelta
from functools import lru_cache

from django.db.models import F

from science import catalogue as chain
from science.catalogue import catalogue
from thaman.common.clock import now
from thaman.common.market_day import ONE_DAY, date_of
from thaman.common.problems import Problem
from thaman.contract.catalogue import (
    Catalogue,
    Category,
    Cluster,
    Group,
    Neighbour,
    ProductInCluster,
    ProductInStore,
    ProductList,
    ProductPage,
    ProductRow,
    ProductWeek,
    Rival,
    RivalPrice,
    Store,
)
from thaman.contract.common import Estimate, Words
from thaman.desks import models
from thaman.desks.events import event_of_week
from thaman.desks.labels import state_of, tries_so_far
from thaman.desks.models import Desk, Label, ProductNow, Proposal
from thaman.desks.opening import days_of

WEEK = timedelta(days=7)


@lru_cache(maxsize=1)
def everything() -> Catalogue:
    """What never changes during a visit."""
    goods = catalogue()
    return Catalogue(
        chain=Words(en=chain.CHAIN_EN, ar=chain.CHAIN_AR),
        clusters=[
            Cluster(
                id=one.id,
                name=Words(en=one.name_en, ar=one.name_ar),
                store_ids=[store.id for store in goods.stores if store.cluster_id == one.id],
            )
            for one in goods.clusters
        ],
        stores=[
            Store.model_validate(
                {
                    "id": one.id,
                    "name": {"en": one.name_en, "ar": one.name_ar},
                    "emirate": one.emirate,
                    "cluster_id": one.cluster_id,
                    "latitude": one.latitude,
                    "longitude": one.longitude,
                    "households": one.households,
                }
            )
            for one in goods.stores
        ],
        categories=[
            Category(
                id=one.id,
                key=one.key,
                name=Words(en=one.name_en, ar=one.name_ar),
                fresh=one.fresh,
                review_weekday=one.review_weekday,
            )
            for one in goods.categories
        ],
        groups=[
            Group(id=one.id, category_id=one.category_id, name=Words(en=one.name_en, ar=one.name_ar))
            for one in goods.groups
        ],
        rivals=[Rival(id=number, name=name) for number, name in enumerate(chain.RIVALS, start=1)],
    )


def listed(desk: Desk) -> ProductList:
    waiting: dict[int, list[int]] = defaultdict(list)
    for pk, product_id in (
        Proposal.objects.filter(desk=desk, state="open").order_by("pk").values_list("pk", "product_id")
    ):
        waiting[product_id].append(pk)
    rows = ProductNow.objects.filter(desk=desk).defer("details").order_by("product_id")
    return ProductList(items=[_row(one, waiting[one.product_id]) for one in rows])


def _row(one: ProductNow, proposal_ids: list[int]) -> ProductRow:
    product = catalogue().products[one.product_id - 1]
    value, low, high = one.reaction
    return ProductRow(
        id=product.id,
        name=Words(en=product.name_en, ar=product.name_ar),
        brand=product.brand,
        size=product.size,
        unit_price=product.unit_price,
        units_per_pack=product.units_per_pack,
        group_id=product.group_id,
        category_id=catalogue().groups[product.group_id - 1].category_id,
        known_value=product.known_value,
        needs_permission=product.permission is not None,
        prices_fils=one.prices_fils,
        cost_fils=one.cost_fils,
        margin_percent=one.margin_percent,
        units_last_week=one.units_last_week,
        change_percent=one.change_percent,
        reaction=Estimate(value=value, low=low, high=high),
        stock_days=one.stock_days,
        weeks=one.weeks,
        proposal_ids=proposal_ids,
    )


def page(desk: Desk, product_id: int) -> ProductPage:
    one = ProductNow.objects.filter(desk=desk, product_id=product_id).first()
    if one is None:
        raise Problem(404, "not_found", "There is no such product.")
    proposals = Proposal.objects.filter(desk=desk, product_id=product_id, state="open").order_by("pk")
    return ProductPage(
        product=_row(one, list(proposals.values_list("pk", flat=True))),
        clusters=_clusters(one),
        weeks=_weeks(desk, product_id),
        stores=_stores(desk, one),
        rivals=[
            RivalPrice(rival_id=rival, price_fils=price, seen=desk.day - ONE_DAY)
            for rival, price in enumerate(one.rivals_fils, start=1)
            if price > 0
        ],
        neighbours=_neighbours(desk, one),
        leave_percent=one.details["leave_percent"],
    )


def _clusters(one: ProductNow) -> list[ProductInCluster]:
    earned = [sum(day[cluster] for day in one.details["profits"]) for cluster in range(len(one.prices_fils))]
    return [
        ProductInCluster(
            cluster_id=index + 1,
            price_fils=one.prices_fils[index],
            reaction=Estimate(**dict(zip(("value", "low", "high"), told["reaction"], strict=True))),
            units_last_week=told["units_last_week"],
            profit_last_week_fils=earned[index],
            price_since=date_of(told["price_since"]),
        )
        for index, told in enumerate(one.details["clusters"])
    ]


def _weeks(desk: Desk, product_id: int) -> list[ProductWeek]:
    """Two years as the shop had them in its books, and the whole weeks since then. A week begins on the day on which
    the prices of the category are reviewed."""
    past = models.ProductWeek.objects.get(pk=product_id)
    weeks = [
        (past.first_day + number * WEEK, *told)
        for number, told in enumerate(
            zip(past.units, past.price_fils, past.cost_fils, past.offer, strict=True)
        )
    ]
    starts, index = past.first_day + len(weeks) * WEEK, product_id - 1
    # One number of each array, picked out by the database.
    days = (
        days_of(desk)
        .filter(day__gte=starts, day__lt=desk.day, product_units__len__gt=0)
        .order_by("day")
        .values_list(
            "day", F(f"product_units__{index}"), F(f"product_fils__{index}"), F(f"product_cost_fils__{index}")
        )
    )
    by_week: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for day, units, fils, cost in days:
        by_week[(day - starts).days // 7].append((units, fils, cost))
    for number, sold in sorted(by_week.items()):
        if len(sold) == 7:
            units, fils = sum(one[0] for one in sold), sum(one[1] for one in sold)
            price = round(fils / units) if units else weeks[-1][2]
            weeks.append(
                (starts + number * WEEK, units, price, round(sum(one[2] for one in sold) / 7), False)
            )
    return [
        ProductWeek(
            starts=start,
            units=units,
            price_fils=price,
            cost_fils=cost,
            offer=offer,
            event=event_of_week(start),
        )
        for start, units, price, cost, offer in weeks
    ]


def _stores(desk: Desk, one: ProductNow) -> list[ProductInStore]:
    at = now()
    labels = {
        label.store_id: state_of(label, tries_so_far(label, desk, at))
        for label in Label.objects.filter(desk=desk, product_id=one.product_id)
    }
    return [
        ProductInStore.model_validate(
            {
                "store_id": store,
                "units": units,
                "days": days,
                "state": models.STOCK_STATES[letter],
                "label": labels.get(store, "right"),
            }
        )
        for store, (units, days, letter) in enumerate(
            zip(one.stock, one.stock_days_by_store, one.stock_states, strict=True), start=1
        )
    ]


def _neighbours(desk: Desk, one: ProductNow) -> list[Neighbour]:
    """The others of the group, whoever takes most of the buyers first, with the price of most areas."""
    takes = dict(one.details["neighbours"])
    prices = ProductNow.objects.filter(desk=desk, product_id__in=takes).values_list(
        "product_id", "prices_fils"
    )
    found = [
        Neighbour(
            product_id=product_id,
            price_fils=max(sorted(set(by_cluster)), key=by_cluster.count),
            takes_percent=takes[product_id],
        )
        for product_id, by_cluster in prices
    ]
    return sorted(found, key=lambda other: (-other.takes_percent, other.product_id))
