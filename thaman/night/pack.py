"""The decisions of a day as bytes: 6,000 prices and 30,000 markdowns that are nearly all zero take three kilobytes."""

import zlib

import numpy as np

from science.types import AGES, Ints, J, Move, S, ShopDay


def pack(shop: ShopDay) -> dict[str, object]:
    """The columns of a row in shop_day."""
    return {
        "prices": _bytes(shop.price_fils, "<i4"),
        "markdowns": _bytes(shop.markdown_percent, "u1"),
        "moves": [[move.product, move.from_store, move.to_store, move.units] for move in shop.moves],
    }


def unpack(prices: bytes, markdowns: bytes, moves: list[list[int]]) -> ShopDay:
    return ShopDay(
        price_fils=_ints(prices, "<i4", J, S),
        markdown_percent=_ints(markdowns, "u1", -1, S, AGES),
        moves=tuple(Move(*move) for move in moves),
    )


def _bytes(values: Ints, kind: str) -> bytes:
    small = values.astype(kind)
    if (small != values).any():
        raise ValueError(f"a number is too large for {kind}")
    return zlib.compress(small.tobytes(), 6)


def _ints(packed: bytes, kind: str, *shape: int) -> Ints:
    return np.frombuffer(zlib.decompress(packed), dtype=kind).reshape(shape).astype(np.int64)
