"""What the chain sells and where. Plain rows out of the CSV files beside this one, without NumPy, so that the web
process may read them too. The arrays for the science are in science.catalogue.arrays.

An id is the number of the row, beginning with one."""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAIN_EN, CHAIN_AR = "Tamra Markets", "أسواق تمرة"
RIVALS = ("Sidra Hyper", "Noor Basket", "Wadi Fresh")


@dataclass(frozen=True, slots=True)
class Cluster:
    id: int
    name_en: str
    name_ar: str


@dataclass(frozen=True, slots=True)
class Store:
    id: int
    cluster_id: int
    name_en: str
    name_ar: str
    emirate: str
    latitude: float
    longitude: float
    households: int


@dataclass(frozen=True, slots=True)
class Category:
    id: int
    key: str
    name_en: str
    name_ar: str
    fresh: bool
    review_weekday: int  # Monday is 1: two categories a day, none on Sunday


@dataclass(frozen=True, slots=True)
class Group:
    id: int
    category_id: int
    name_en: str
    name_ar: str
    season: str | None  # a name of science.calendar.SEASONS for goods that only sell well then


@dataclass(frozen=True, slots=True)
class Product:
    id: int
    group_id: int
    name_en: str
    name_ar: str
    brand: str
    brand_ar: str
    size: str
    unit_price: str  # what the small line of the label compares by: kg, L, 100 g, piece
    units_per_pack: float
    cost_fils: int  # without VAT, at the beginning of the two years
    life_days: int  # days on sale from the morning on which it comes; 0 if it keeps
    per_crate: int
    tier: int  # -1 plain, 0 middle, 1 fine
    known_value: bool  # everybody knows what it costs: it is compared with the other shops
    permission: str | None  # the group of the Ministry's list whose price rises need a permission


@dataclass(frozen=True, slots=True)
class Catalogue:
    clusters: tuple[Cluster, ...]
    stores: tuple[Store, ...]
    categories: tuple[Category, ...]
    groups: tuple[Group, ...]
    products: tuple[Product, ...]


def _rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@lru_cache(maxsize=1)
def catalogue() -> Catalogue:
    clusters = tuple(
        Cluster(number, row["name_en"], row["name_ar"]) for number, row in enumerate(_rows("clusters.csv"), 1)
    )
    cluster_of = {cluster.name_en: cluster.id for cluster in clusters}
    stores = tuple(
        Store(
            id=number,
            cluster_id=cluster_of[row["cluster"]],
            name_en=row["name_en"],
            name_ar=row["name_ar"],
            emirate=row["emirate"],
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            households=int(row["households"]),
        )
        for number, row in enumerate(_rows("stores.csv"), 1)
    )
    categories = tuple(
        Category(
            number, row["key"], row["name_en"], row["name_ar"], row["fresh"] == "1", (number - 1) // 2 + 1
        )
        for number, row in enumerate(_rows("categories.csv"), 1)
    )
    category_of = {category.key: category.id for category in categories}
    groups = tuple(
        Group(number, category_of[row["category"]], row["name_en"], row["name_ar"], row["season"] or None)
        for number, row in enumerate(_rows("groups.csv"), 1)
    )
    group_of = {group.name_en: group.id for group in groups}
    products = tuple(
        Product(
            id=number,
            group_id=group_of[row["group"]],
            name_en=row["name_en"],
            name_ar=row["name_ar"],
            brand=row["brand"],
            brand_ar=row["brand_ar"],
            size=row["size"],
            unit_price=row["unit_price"],
            units_per_pack=float(row["units_per_pack"]),
            cost_fils=int(row["cost_fils"]),
            life_days=int(row["life_days"]),
            per_crate=int(row["per_crate"]),
            tier=int(row["tier"]),
            known_value=row["known_value"] == "1",
            permission=row["permission"] or None,
        )
        for number, row in enumerate(_rows("products.csv"), 1)
    )
    return Catalogue(clusters, stores, categories, groups, products)
