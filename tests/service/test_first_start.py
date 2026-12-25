"""The first morning: made by the worker, or out of its file; and what a visitor gets of it."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.service.test_night import close, everything
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desks import first_morning, first_start, opening
from thaman.desks.models import (
    Desk,
    Experiment,
    ExperimentDay,
    FirstStart,
    Label,
    Log,
    PriceChange,
    ProductWeek,
)
from thaman.env import get_env
from thaman.night import first, memory, staff

OF_THE_TEMPLATE = {"SalesDay", "ShopDay"}  # the days before a visit are the same for everybody


@pytest.fixture
def template() -> Desk:
    """A shop after two days, in which every kind of decision was made."""
    memory.forget()
    first.two_years()
    desk = first.open_shop()
    for _ in range(2):
        staff.work(desk)
        close(desk)
    staff.prepare(desk)
    # One of the prices on the shelf goes back tonight.
    change = PriceChange.objects.filter(desk=desk, state="on_shelf").order_by("pk")[0]
    change.state = "taken_back"
    change.save()
    PriceChange.objects.create(
        desk=desk, product_id=change.product_id, cluster_id=change.cluster_id, takes_back=change, by="Omar Siddiqui",
        old_fils=change.new_fils, new_fils=change.old_fils, starts=desk.day + ONE_DAY, decided_on=desk.day,
        source="take_back",
    )  # fmt: skip
    FirstStart.objects.create(id=1, percent=100, belongs_to="the tests", done_at=desk.created_at)
    memory.keep_as_first(desk.pk)
    return desk


def pointers(desk: Desk) -> list[Any]:
    """What the rows point to, told by what makes the other row unique."""
    changes = PriceChange.objects.filter(desk=desk).order_by("pk")
    return [
        [(one.proposal and (one.proposal.product_id, one.proposal.starts)) for one in changes],
        [(one.takes_back and (one.takes_back.product_id, one.takes_back.starts)) for one in changes],
        [
            (one.change and (one.change.product_id, one.change.cluster_id))
            for one in Label.objects.filter(desk=desk).order_by("pk")
        ],
        list(
            ExperimentDay.objects.filter(experiment__desk=desk)
            .order_by("day")
            .values_list("day", "effect_fils")
        ),
    ]


@pytest.mark.django_db
def test_the_first_morning_comes_back_out_of_its_file(template: Desk, tmp_path: Path) -> None:
    file, again = tmp_path / "morning.gz", tmp_path / "again.gz"
    rows, points, weeks = everything(template), pointers(template), list(ProductWeek.objects.values())
    first_morning.write("this code", file)
    Desk.objects.all().delete()
    ProductWeek.objects.all().delete()

    first_morning.read(file)
    found = Desk.objects.get(template=True)
    assert everything(found) == rows
    assert pointers(found) == points
    assert list(ProductWeek.objects.values()) == weeks
    assert first_morning.belongs_to(file) == "this code"
    first_morning.write("this code", again)
    assert again.read_bytes() != b""


@pytest.mark.django_db
def test_a_visitor_gets_a_copy_of_the_first_morning(template: Desk) -> None:
    desk = opening.open_desk()
    mine, first_one = everything(desk), everything(template)
    assert {name for name in mine if mine[name] != first_one[name]} == OF_THE_TEMPLATE
    assert pointers(desk) == pointers(template)
    assert Experiment.objects.get(desk=desk).points.exists()
    assert len(opening.days_of(desk)) == len(opening.days_of(template))

    # What the staff did yesterday, they did as long ago as a day of the market takes.
    yesterday = Log.objects.filter(desk=desk, market_day=FIRST_DAY + ONE_DAY)[0]
    today = Log.objects.filter(desk=desk, market_day=FIRST_DAY + 2 * ONE_DAY)[0]
    assert today.at - yesterday.at == timedelta(seconds=get_env().seconds_per_day)


@pytest.mark.django_db
def test_a_server_begins_with_the_file_or_leaves_the_morning_to_the_worker(
    template: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(first_start, "queue_first_start", lambda: asked.append("worker"))
    fits, other = tmp_path / "fits.gz", tmp_path / "other.gz"
    first_morning.write(first_start.belongs_to("fake"), fits)
    first_morning.write("real 1234", other)
    guest = opening.open_desk()

    first_start.begin(fits)  # this version of the code meets a morning of another one
    assert not Desk.objects.filter(pk=guest.pk).exists()
    assert Desk.objects.get().pk == first_morning.DESK
    assert (first_start.percent_done(), asked) == (None, [])
    assert opening.open_desk().day == template.day

    first_start.begin(other)
    assert Desk.objects.count() == 2, "nothing is made anew without need"

    FirstStart.objects.update(belongs_to="something older")
    for file in (other, tmp_path / "not there.gz"):
        first_start.begin(file)
        assert (first_start.percent_done(), Desk.objects.count()) == (0, 0)
    assert asked == ["worker", "worker"]


def test_the_file_tells_what_is_in_it() -> None:
    names = [model._meta.db_table for model in first_morning.TABLES]
    assert json.dumps(names) == json.dumps(list(dict.fromkeys(names)))
    assert {model._meta.db_table for model in opening.COPIED} < set(names)


def test_the_file_in_the_repository_belongs_to_this_code() -> None:
    """If not, a new server works all the same, but its first visitor waits for minutes."""
    assert first_morning.belongs_to() == first_start.belongs_to("real"), (
        "uv run python -m scripts.first_morning"
    )
