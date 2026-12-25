"""The first morning and the nights as they really are, with the stand-in for the science: the first start without the
two weeks of the staff takes a second, and so does a night."""

from typing import Any, cast

from thaman.common.clock import now
from thaman.desks import clock, opening
from thaman.desks.models import Desk, FirstStart, News
from thaman.night import first, memory
from thaman.night.close import close
from thaman.night.fake import FakeLive

OF_THE_DECISIONS = ("lorries_arrived", "experiment_clear", "experiment_stopped")


def first_start() -> Desk:
    """The template: the evening before the shop begins with Thaman, and the first proposals."""
    memory.forget()
    first.two_years()
    template = first.open_shop()
    memory.keep_as_first(template.pk)
    FirstStart.objects.create(id=1, percent=100, done_at=now(), belongs_to="the tests")
    return template


def fill(desk: Desk) -> FakeLive:
    """Everything that a new desk finds on its first morning. Gives back its market."""
    opening.copy_rows(first_start(), desk.pk)
    return cast(FakeLive, memory.take(desk))


def end_day(desk: Desk, live: FakeLive) -> list[dict[str, Any]]:
    """The doors close, and the night is worked out. Gives back what the decisions made of the day, as news."""
    day = desk.day
    memory.give_back(desk.pk, live)  # type: ignore[arg-type]
    clock.end_day(desk.pk)
    close(desk.pk, day)
    desk.refresh_from_db()
    lines = News.objects.filter(desk=desk, day=day, code__in=OF_THE_DECISIONS).order_by("pk")
    return [
        {"code": one.code, "count": one.count, "fils": one.fils, "product_id": one.product_id}
        for one in lines
    ]
