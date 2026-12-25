import re
from collections import Counter

import numpy as np
import pytest

from science.catalogue import catalogue
from science.catalogue.arrays import shelf
from science.types import AGES, C, G, J, K, S

BOOK = catalogue()
SMALL_LINE = {"kg", "L", "g", "100 g", "100 ml", "piece", "100 pieces"}
MEASURES = {"kg": 1000.0, "g": 1.0, "L": 1000.0, "ml": 1.0}


def test_the_chain_has_the_size_that_the_science_counts_on() -> None:
    goods = shelf()
    assert (len(BOOK.products), len(BOOK.stores), len(BOOK.clusters)) == (J, S, K)
    assert (len(BOOK.groups), len(BOOK.categories)) == (G, C)
    assert Counter(goods.category_of_group.tolist()) == dict.fromkeys(range(C), 5)
    assert Counter(goods.cluster_of.tolist()) == dict.fromkeys(range(K), 5)
    assert 90 <= goods.fresh.size <= 110
    assert set(goods.category_of[goods.fresh]) == {0, 1, 2, 3}
    assert goods.life.min() >= 2
    assert goods.life.max() <= AGES
    assert goods.households.sum() == 6000


def test_every_group_has_one_product_that_everybody_compares_and_something_to_choose_from() -> None:
    goods = shelf()
    assert goods.known_value.sum() == G
    assert (goods.group_of[goods.known] == np.arange(G)).all()
    assert all(3 <= products.size <= 7 for products in goods.members)
    assert all((np.diff(products) == 1).all() for products in goods.members)


def test_nobody_reads_the_same_label_twice() -> None:
    labels = Counter((product.brand, product.name_en, product.size) for product in BOOK.products)
    assert not [label for label, times in labels.items() if times > 1]


@pytest.mark.parametrize("product", BOOK.products, ids=lambda p: str(p.id))
def test_a_label_is_complete_and_its_small_line_is_right(product) -> None:  # type: ignore[no-untyped-def]
    assert product.unit_price in SMALL_LINE
    for arabic in (product.name_ar, product.brand_ar):
        assert re.search(r"[\u0600-\u06ff]", arabic)
        assert not re.search(r"[A-Za-z]", arabic)
    assert re.fullmatch(r"[\x20-\x7e]+", product.name_en + product.brand + product.size)
    # What the pack holds, read from its size, is what the small line divides by.
    found = re.fullmatch(r"(?:(\d+) x )?([\d.]+) (kg|g|L|ml)", product.size)
    if found and product.unit_price not in ("piece", "100 pieces"):
        many, much, measure = found.groups()
        holds = int(many or 1) * float(much) * MEASURES[measure]
        per = {"kg": 1000.0, "L": 1000.0, "g": 1.0, "100 g": 100.0, "100 ml": 100.0}[product.unit_price]
        assert holds / per == pytest.approx(product.units_per_pack, rel=1e-6)


def test_a_larger_pack_of_the_same_thing_is_not_dearer_by_weight() -> None:
    same: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for product in BOOK.products:
        key = (product.brand, product.name_en, product.unit_price)
        same.setdefault(key, []).append((product.units_per_pack, product.cost_fils / product.units_per_pack))
    several = {key: sorted(sizes) for key, sizes in same.items() if len(sizes) > 1}
    assert len(several) > 10
    for key, sizes in several.items():
        costs = [cost for _, cost in sizes]
        assert costs == sorted(costs, reverse=True), key


def test_the_nine_groups_of_the_ministry() -> None:
    assert {product.permission for product in BOOK.products} - {None} == {
        "cooking_oil", "eggs", "dairy", "rice", "sugar", "poultry", "legumes", "bread", "wheat",
    }  # fmt: skip


def test_two_categories_are_reviewed_on_a_day_and_none_on_sunday() -> None:
    assert Counter(category.review_weekday for category in BOOK.categories) == dict.fromkeys(range(1, 7), 2)


def test_the_stores_are_where_the_quarters_are() -> None:
    kilometres = shelf().kilometres
    names = [store.name_en for store in BOOK.stores]
    marina, deira, reem = (names.index(name) for name in ("Dubai Marina", "Deira", "Al Reem Island"))
    assert 25 < kilometres[marina, deira] < 45
    assert 110 < kilometres[marina, reem] < 150
    assert (kilometres == kilometres.T).all()
    assert (np.diag(kilometres) == 0).all()
    limits = {
        "dubai": (24.9, 25.35, 55.0, 55.5),
        "sharjah": (25.25, 25.4, 55.35, 55.7),
        "abu_dhabi": (24.3, 24.55, 54.3, 54.7),
    }
    for store in BOOK.stores:
        south, north, west, east = limits[store.emirate]
        assert south < store.latitude < north
        assert west < store.longitude < east
    assert Counter(store.emirate for store in BOOK.stores) == {"dubai": 10, "sharjah": 5, "abu_dhabi": 5}
