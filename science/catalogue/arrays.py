"""The catalogue as arrays, for everything that counts. Indices are ids minus one; read, never written."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from science.calendar import SEASONS
from science.catalogue import catalogue
from science.types import Bools, C, Floats, G, Ints, J, K, S


@dataclass(frozen=True, slots=True)
class Shelf:
    """Who belongs to what."""

    group_of: Ints  # J
    category_of: Ints  # J
    category_of_group: Ints  # G
    cluster_of: Ints  # S
    members: tuple[Ints, ...]  # G: the products of each group, which lie side by side
    slots: Ints  # G x M: the same as a table, 0 where a group has fewer products
    slot_used: Bools  # G x M
    fresh: Ints  # F: the products that go off, in the order of the fresh arrays
    fresh_row: Ints  # J: the row of a product in the fresh arrays, -1 if it keeps
    life: Ints  # F: days on sale from the morning on which a pack comes
    known: Ints  # G: the product of each group that everybody compares
    known_value: Bools  # J
    permission: Bools  # J: a rise needs the permission of the Ministry
    per_crate: Ints  # J
    first_cost_fils: Ints  # J: at the beginning of the two years
    tier: Ints  # J
    season_of_group: Ints  # G: index into SEASONS, -1 for what sells all year
    review_weekday: Ints  # C: Monday is 1
    households: Ints  # S
    kilometres: Floats  # S x S: by road


def _kilometres(latitude: Floats, longitude: Floats) -> Floats:
    """Great circle times 1.3, which is about what the roads between these places take."""
    north, east = np.radians(latitude), np.radians(longitude)
    half = (
        np.sin((north[:, None] - north) / 2) ** 2
        + np.cos(north[:, None]) * np.cos(north) * np.sin((east[:, None] - east) / 2) ** 2
    )
    return np.asarray(np.round(1.3 * 2 * 6371.0 * np.arcsin(np.sqrt(half)), 1))


@lru_cache(maxsize=1)
def shelf() -> Shelf:
    book = catalogue()
    sizes = (len(book.products), len(book.stores), len(book.clusters), len(book.groups), len(book.categories))
    if sizes != (J, S, K, G, C):
        raise ValueError(f"the catalogue has {sizes} products, stores, clusters, groups, categories")
    group_of = np.array([product.group_id - 1 for product in book.products], dtype=np.int64)
    if (np.diff(group_of) < 0).any():
        raise ValueError("the products of a group have to stand side by side, in the order of the groups")
    category_of_group = np.array([group.category_id - 1 for group in book.groups], dtype=np.int64)
    members = tuple(np.flatnonzero(group_of == group) for group in range(G))
    most = max(len(products) for products in members)
    slots = np.zeros((G, most), dtype=np.int64)
    used = np.zeros((G, most), dtype=np.bool_)
    for group, products in enumerate(members):
        slots[group, : len(products)] = products
        used[group, : len(products)] = True
    life = np.array([product.life_days for product in book.products], dtype=np.int64)
    fresh = np.flatnonzero(life > 0)
    fresh_row = np.full(J, -1, dtype=np.int64)
    fresh_row[fresh] = np.arange(len(fresh))
    seasons = [str(season) for season in SEASONS]
    known_value = np.array([product.known_value for product in book.products], dtype=np.bool_)
    known = np.flatnonzero(known_value)
    if not np.array_equal(group_of[known], np.arange(G)):
        raise ValueError("each group has exactly one product that everybody compares")
    return Shelf(
        group_of=group_of,
        category_of=category_of_group[group_of],
        category_of_group=category_of_group,
        cluster_of=np.array([store.cluster_id - 1 for store in book.stores], dtype=np.int64),
        members=members,
        slots=slots,
        slot_used=used,
        fresh=fresh,
        fresh_row=fresh_row,
        life=life[fresh],
        known=known,
        known_value=known_value,
        permission=np.array([product.permission is not None for product in book.products], dtype=np.bool_),
        per_crate=np.array([product.per_crate for product in book.products], dtype=np.int64),
        first_cost_fils=np.array([product.cost_fils for product in book.products], dtype=np.int64),
        tier=np.array([product.tier for product in book.products], dtype=np.int64),
        season_of_group=np.array(
            [-1 if group.season is None else seasons.index(group.season) for group in book.groups],
            dtype=np.int64,
        ),
        review_weekday=np.array([category.review_weekday for category in book.categories], dtype=np.int64),
        households=np.array([store.households for store in book.stores], dtype=np.int64),
        kilometres=_kilometres(
            np.array([store.latitude for store in book.stores]),
            np.array([store.longitude for store in book.stores]),
        ),
    )
