"""The night of a desk: everything that was decided happens, once, whatever dies in the middle."""

import threading
from collections.abc import Iterator
from datetime import date
from typing import Any

import numpy as np
import pytest
from django.db import connection
from django.forms.models import model_to_dict

from science.catalogue.arrays import shelf
from science.types import J, S, ShopDay
from tests.service.conftest import Visits
from thaman.common.market_day import FIRST_DAY, LAST_DAY, ONE_DAY, day_of
from thaman.desks import models
from thaman.desks.models import (
    Balance,
    Desk,
    Experiment,
    Label,
    Log,
    Lorry,
    Markdown,
    News,
    PriceChange,
    ProductNow,
    Proposal,
    SalesDay,
    StockCase,
)
from thaman.night import close as night
from thaman.night import first, memory, news, staff
from thaman.night.labels import tries_of
from thaman.night.pack import unpack

NUMBERS = {"id", "desk_id", "at", "proposal_id", "change_id", "experiment_id", "takes_back_id"}
TOLD = (
    ProductNow, Proposal, Experiment, PriceChange, Label, Markdown, Lorry, StockCase, Balance, News, Log, SalesDay,
    models.ShopDay,
)  # fmt: skip


@pytest.fixture(autouse=True)
def nothing_in_mind() -> Iterator[None]:
    memory.forget()
    yield
    memory.forget()


def a_shop() -> Desk:
    """A visitor's desk on Monday 18 January, with everything that waits for a decision."""
    if not models.ProductWeek.objects.exists():
        first.two_years()
    desk = first.open_shop()
    Desk.objects.filter(pk=desk.pk).update(template=False)
    desk.refresh_from_db()
    return desk


def close(desk: Desk) -> Desk:
    Desk.objects.filter(pk=desk.pk).update(closing=True)
    night.close(desk.pk, desk.day)
    desk.refresh_from_db()
    return desk


def everything(desk: Desk) -> dict[str, list[Any]]:
    """All that a night leaves behind, without what is different in every desk: numbers of rows and times."""
    rows: dict[str, list[Any]] = {}
    for model in TOLD:
        found = []
        for row in model.objects.filter(desk=desk):
            told = {
                field.attname: getattr(row, field.attname)
                for field in row._meta.concrete_fields
                if field.attname not in NUMBERS
            }
            found.append(
                {
                    name: bytes(value) if isinstance(value, memoryview) else value
                    for name, value in told.items()
                }
            )
        rows[model.__name__] = sorted(found, key=repr)
    rows["Desk"] = [
        model_to_dict(desk, fields=["day", "closing", "rules", "labels_changed", "labels_at_once"])
    ]
    return rows


@pytest.mark.django_db
def test_what_was_decided_happens_in_the_night() -> None:
    desk = a_shop()
    staff.work(desk)
    planned = {
        (one.product_id, one.cluster_id): one.new_fils for one in PriceChange.objects.filter(desk=desk)
    }
    lorries = Lorry.objects.filter(desk=desk, state="approved").count()
    stickers = Markdown.objects.filter(desk=desk, state="approved", last_day__gte=desk.day).count()
    assert planned
    assert lorries
    assert stickers
    close(desk)
    assert (desk.day, desk.closing) == (FIRST_DAY + ONE_DAY, False)

    # The first day still had the old prices. What people paid is what the till took.
    shop = models.ShopDay.objects.get(desk=desk)
    decided = unpack(bytes(shop.prices), bytes(shop.markdowns), shop.moves)
    sales = SalesDay.objects.get(desk=desk, day=FIRST_DAY)
    assert np.count_nonzero(decided.markdown_percent) == stickers
    assert len({(move.from_store, move.to_store) for move in decided.moves}) == lorries
    assert sum(sales.product_fils) >= sum(sales.sales_fils) > 0

    # In the morning the new ones are on the shelf, in every store of their area and nowhere else. The experiment
    # that has begun shows its other price in one store of each pair.
    trying = Experiment.objects.get(desk=desk)
    tried_in = {b_store for _, b_store in trying.pairs}
    for row in ProductNow.objects.filter(desk=desk):
        for store, price in enumerate(row.store_prices_fils):
            place = (row.product_id, int(shelf().cluster_of[store]) + 1)
            before = int(decided.price_fils[row.product_id - 1, store])
            is_tried = row.product_id == trying.product_id and store + 1 in tried_in
            assert price == (trying.b_fils if is_tried else planned.get(place, before))
        assert all(price in row.store_prices_fils for price in row.prices_fils)
    assert desk.labels_changed == 5 * len(planned) + len(tried_in)
    assert desk.labels_at_once + Label.objects.filter(desk=desk).count() == desk.labels_changed
    assert Proposal.objects.filter(desk=desk, state="open", starts=desk.day + ONE_DAY).exists()
    codes = set(News.objects.filter(desk=desk, day__gte=FIRST_DAY).values_list("code", flat=True))
    assert codes >= {"day_closed", "prices_live", "proposals_ready", "lorries_arrived"}
    assert Log.objects.filter(desk=desk, action="day_closed", role=None, name="Thaman").count() == 1


def the_worker_is_gone(*_: object) -> None:
    raise OSError("the worker is gone")


@pytest.mark.django_db
def test_a_night_that_is_cut_off_is_done_again_and_ends_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    calm, unlucky = a_shop(), a_shop()
    for desk in (calm, unlucky):
        staff.work(desk)
    close(calm)

    before = everything(unlucky)
    with monkeypatch.context() as patch:
        patch.setattr(news, "of_the_morning", the_worker_is_gone)
        with pytest.raises(OSError, match="gone"):
            close(unlucky)
    unlucky.refresh_from_db()
    assert (unlucky.day, unlucky.closing) == (FIRST_DAY, True), "nothing has happened yet"
    unlucky.closing = False
    assert everything(unlucky) == before
    close(unlucky)
    assert everything(unlucky) == everything(calm)
    night.close(unlucky.pk, FIRST_DAY)  # a job that comes too late finds the day done
    assert SalesDay.objects.filter(desk=unlucky, day=FIRST_DAY).count() == 1


@pytest.mark.django_db
def test_a_market_comes_back_out_of_its_days() -> None:
    kept, lost = a_shop(), a_shop()
    for _ in range(3):
        for desk in (kept, lost):
            staff.work(desk)
            if desk is lost:
                memory._lives.pop(desk.pk, None)
            close(desk)
    assert everything(kept) == everything(lost)


@pytest.mark.django_db(transaction=True)
def test_two_workers_do_one_night(monkeypatch: pytest.MonkeyPatch) -> None:
    alone, desk = a_shop(), a_shop()
    for one in (alone, desk):
        staff.work(one)
    close(alone)

    Desk.objects.filter(pk=desk.pk).update(closing=True)
    together, decide = threading.Barrier(2, timeout=30), night.what_was_decided
    trouble: list[BaseException] = []

    def decided(of: Desk, live: Any) -> ShopDay:
        found = decide(of, live)
        together.wait()  # both have seen the closed doors before one of them writes
        return found

    def work() -> None:
        try:
            night.close(desk.pk, FIRST_DAY)
        except BaseException as error:  # noqa: BLE001 - told in the test itself
            trouble.append(error)
        finally:
            connection.close()

    monkeypatch.setattr(night, "what_was_decided", decided)
    workers = [threading.Thread(target=work) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)
    assert trouble == []
    desk.refresh_from_db()
    assert desk.day == FIRST_DAY + ONE_DAY
    assert everything(desk) == everything(alone)


@pytest.mark.django_db
def test_a_price_is_decided_in_time_or_it_is_too_late(visit: Visits) -> None:
    desk = a_shop()
    manager = visit("manager", desk=desk)
    yes, late = Proposal.objects.filter(desk=desk, state="open").order_by("pk")[:2]
    assert manager.post("/proposals/decide", {"ids": [yes.pk], "decision": "approve"}).json()["done"] == 1
    assert manager.post("/clock/next").status_code == 202
    answer = manager.post("/proposals/decide", {"ids": [late.pk], "decision": "approve"})
    assert (answer.status_code, answer.json()["code"]) == (409, "too_late")
    assert manager.post("/clock/next").status_code == 202, "asking twice for the next day is no mistake"
    night.close(desk.pk, FIRST_DAY)

    assert PriceChange.objects.get(proposal=yes).state == "on_shelf"
    late.refresh_from_db()
    assert late.state == "expired"
    outcome = manager.post("/proposals/decide", {"ids": [late.pk], "decision": "approve"}).json()["results"][
        0
    ]
    assert (outcome["done"], outcome["problem"]) == (False, "too_late")


def silent_place(morning: date) -> tuple[int, int]:
    """A product and an area with exactly one label that will not answer in the night before that morning."""
    for product_id in range(1, J + 1):
        for cluster in range(4):
            stores = [int(store) + 1 for store in np.flatnonzero(shelf().cluster_of == cluster)]
            if [tries_of(morning, product_id, store) for store in stores].count(None) == 1:
                return product_id, cluster + 1
    raise AssertionError("every label answers")


@pytest.mark.django_db
@pytest.mark.parametrize("step", [50, -50])
def test_nobody_pays_more_than_the_shelf_says(visit: Visits, step: int) -> None:
    """A label that does not answer still shows the old price: until the night after it was mended, the till takes the
    lower one of the two."""
    desk = a_shop()
    morning = desk.day + ONE_DAY
    product_id, cluster_id = silent_place(morning)
    old = ProductNow.objects.get(desk=desk, product_id=product_id).prices_fils[cluster_id - 1]
    PriceChange.objects.create(
        desk=desk, product_id=product_id, cluster_id=cluster_id, old_fils=old, new_fils=old + step, starts=morning,
        decided_on=desk.day, source="proposal", by="Omar Siddiqui",
    )  # fmt: skip
    close(desk)
    label = Label.objects.get(desk=desk, product_id=product_id, answers_on_try=None)
    store = visit("store", store_id=label.store_id, desk=desk)

    def shown() -> dict[str, Any]:
        labels: list[dict[str, Any]] = store.get(f"/labels/{label.store_id}").json()["labels"]
        return next(one for one in labels if one["product_id"] == product_id)

    assert shown()["state"] == "waiting", "it is asked three times before somebody has to go there"
    Desk.objects.filter(pk=desk.pk).update(seconds_before=70)
    assert (shown()["state"], shown()["tries"]) == ("silent", 3)
    assert (shown()["shows_fils"], shown()["should_show_fils"]) == (old, old + step)
    assert shown()["till_fils"] == min(old, old + step)
    assert store.get("/labels").json()["stores"][0]["silent"] == 1

    answer = store.post(f"/labels/{label.store_id}/mend", {})
    assert answer.json()["store"]["silent"] == 0
    assert (shown()["state"], shown()["shows_fils"]) == ("right", old + step)
    assert shown()["till_fils"] == min(old, old + step), "the tills get their prices at night"
    other = visit("store", store_id=label.store_id % S + 1, desk=desk)
    assert other.post(f"/labels/{label.store_id}/mend", {}).status_code == 403

    desk.refresh_from_db()
    close(desk)
    taken = models.ShopDay.objects.get(desk=desk, day=morning)
    price = unpack(bytes(taken.prices), bytes(taken.markdowns), taken.moves).price_fils
    assert price[product_id - 1, label.store_id - 1] == min(old, old + step)
    assert not Label.objects.filter(desk=desk, product_id=product_id).exists()
    assert shown()["till_fils"] == old + step


@pytest.mark.django_db
def test_after_the_last_day_the_market_is_over(visit: Visits) -> None:
    desk = a_shop()
    live = memory.take(desk)
    while live.day < day_of(LAST_DAY):
        live.run(live.usual_day())
    memory.give_back(desk.pk, live)
    Desk.objects.filter(pk=desk.pk).update(day=LAST_DAY)
    desk.refresh_from_db()
    close(desk)
    assert (desk.day, desk.playing, desk.day_started_at) == (LAST_DAY + ONE_DAY, False, None)
    manager = visit("manager", desk=desk)
    assert manager.get("/session").json()["clock"]["day_number"] == 60
    assert manager.post("/clock/next").json()["code"] == "market_over"


@pytest.mark.django_db
def test_a_desk_does_not_grow_without_end() -> None:
    desk = a_shop()
    for _ in range(4):
        close(desk)
    assert not Markdown.objects.filter(desk=desk, last_day__lt=desk.day - ONE_DAY).exists()
