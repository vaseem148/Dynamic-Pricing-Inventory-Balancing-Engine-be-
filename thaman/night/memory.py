"""The markets that the worker has in its head. A market of a desk takes about 12 MB, so it keeps the few that were
needed last. Any other one comes back by going through its days again, which gives the same market to the last loaf.
The morning on which every visit begins stays for good: whoever is new begins with a copy of it."""

import threading
from collections import OrderedDict
from collections.abc import Iterable
from typing import TYPE_CHECKING
from uuid import UUID

from thaman.common.market_day import day_of
from thaman.desks.models import Desk, FirstStart, ShopDay
from thaman.env import get_env
from thaman.night.pack import unpack

if TYPE_CHECKING:
    from django.db.models import QuerySet

    from science.live import Live
    from science.types import ShopDay as Decided

KEPT = 6

_lock = threading.Lock()
_lives: "OrderedDict[UUID, Live]" = OrderedDict()
_first_lock = threading.Lock()
_first: "Live | None" = None


def open_live(market: int = 1) -> "Live":
    """The market on the evening before the shop begins with Thaman."""
    if get_env().science == "fake":
        from thaman.night.fake import FakeLive

        return FakeLive.open(market)  # type: ignore[return-value] # the same functions, that is the point
    from science.live import Live

    return Live.open(market)


def take(desk: Desk) -> "Live":
    """The market of the desk in the morning of its day, and nobody else has it until it is given back. Who changes it
    and fails does not give it back: then it is made again next time."""
    with _lock:
        live = _lives.pop(desk.pk, None)
    if live is not None and live.day == day_of(desk.day):
        return live
    live = open_live(desk.market) if desk.template else _first_morning(desk.market)
    for shop in _decided(ShopDay.objects.filter(desk=desk, day__lt=desk.day)):
        live.run(shop)
    if live.day != day_of(desk.day):
        raise RuntimeError(f"desk {desk.pk} is at {desk.day}, but its days lead to {live.day}")
    return live


def _first_morning(market: int) -> "Live":
    global _first  # noqa: PLW0603
    with _first_lock:
        if _first is None:
            live = open_live(market)
            for shop in _decided(ShopDay.objects.filter(desk__template=True)):
                live.run(shop)
            _first = live
        return _first.copy()


def warm() -> None:
    """When the worker starts: loads the science and goes through the days before every visit, so that nobody waits for
    that in his first night."""
    if FirstStart.objects.filter(done_at__isnull=False).exists():
        _first_morning(market=1)


def _decided(days: "QuerySet[ShopDay]") -> "Iterable[Decided]":
    rows = days.order_by("day").values_list("prices", "markdowns", "moves")
    return (unpack(bytes(prices), bytes(off), moves) for prices, off, moves in rows)


def give_back(desk_id: UUID, live: "Live") -> None:
    with _lock:
        _lives[desk_id] = live
        while len(_lives) > KEPT:
            _lives.popitem(last=False)


def live_of(desk: Desk) -> "Live":
    """Only to look something up, between two nights. The caller has the lock of the desk in the queue
    (`night <desk id>`), so no night runs meanwhile."""
    live = take(desk)
    give_back(desk.pk, live)
    return live


def keep_as_first(desk_id: UUID) -> None:
    """The template has just been made: its market is the one that every visit begins with."""
    global _first  # noqa: PLW0603
    with _lock, _first_lock:
        _first = _lives.pop(desk_id)


def forget() -> None:
    """Everything: the first morning is made anew."""
    global _first  # noqa: PLW0603
    with _lock, _first_lock:
        _lives.clear()
        _first = None
