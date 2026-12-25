"""The pages that only tell something: their numbers agree with each other. That every answer has the shape of the
document is looked at with every answer, and who may see it in test_rights.py."""

import csv
import io
import re
from datetime import date
from typing import Any

import pytest

from science.types import J, S
from tests.service.conftest import Visits
from tests.service.test_night import a_shop, close
from thaman.common.market_day import FIRST_DAY, ONE_DAY
from thaman.desks.models import Desk, Label, PriceChange, SalesDay

pytestmark = pytest.mark.django_db
SUMS = ("sales_fils", "profit_fils", "units", "visits", "wasted_fils")


@pytest.fixture
def shop() -> Desk:
    """After its first night, in which the price of product 1 went up in the first area."""
    desk = a_shop()
    PriceChange.objects.create(
        desk=desk, product_id=1, cluster_id=1, old_fils=1000, new_fils=1095, starts=desk.day + ONE_DAY,
        decided_on=desk.day, by="Omar Siddiqui",
    )  # fmt: skip
    return close(desk)


def test_the_chain_is_the_sum_of_its_stores(visit: Visits, shop: Desk) -> None:
    page = visit("manager", desk=shop).get("/today").json()
    stores = [visit("store", store_id=one, desk=shop).get("/today").json() for one in range(1, S + 1)]
    assert page["yesterday"]["day"] == FIRST_DAY.isoformat()
    for name in SUMS:
        assert page["yesterday"][name] == sum(one["yesterday"][name] for one in stores)
        assert page["week_before"][name] == sum(one["week_before"][name] for one in stores)
    days = [date.fromisoformat(day["day"]) for day in page["last_days"]]
    assert days == [shop.day - back * ONE_DAY for back in range(28, 0, -1)]

    against = page["against_old_rule"]
    assert [day["day"] for day in against["days"]] == [FIRST_DAY.isoformat()]
    assert against["days"][0]["ours_fils"] == sum(SalesDay.objects.get(desk=shop, day=FIRST_DAY).profit_fils)
    assert against["gain_fils"] == against["days"][0]["ours_fils"] - against["days"][0]["old_rule_fils"]
    assert against["gain_fils"] == sum(one["against_old_rule"]["gain_fils"] for one in stores)


def test_a_price_is_the_same_wherever_it_stands(visit: Visits, shop: Desk) -> None:
    manager = visit("manager", desk=shop)
    listed = {row["id"]: row for row in manager.get("/products").json()["items"]}
    assert len(listed) == J
    assert listed[1]["prices_fils"][0] == 1095

    page = manager.get("/products/1").json()
    assert page["product"] == listed[1]
    assert [one["price_fils"] for one in page["clusters"]] == listed[1]["prices_fils"]
    assert page["clusters"][0]["price_since"] == shop.day.isoformat()
    assert sum(one["units_last_week"] for one in page["clusters"]) == listed[1]["units_last_week"]
    assert len(page["weeks"]) >= 103, "two years, without the weeks that are not whole"

    feed = manager.get("/exports/shop.json").json()
    fils = [round(100 * float(one["aed"])) for one in feed["products"][0]["prices"]]
    assert fils == listed[1]["prices_fils"]
    store = feed["areas"][0]["store_ids"][0]
    labels = {one["product_id"]: one for one in manager.get(f"/labels/{store}").json()["labels"]}
    assert labels[1]["should_show_fils"] == 1095


def test_the_tills_never_take_more_than_the_label_shows(visit: Visits, shop: Desk) -> None:
    Label.objects.filter(desk=shop).delete()
    Label.objects.create(
        desk=shop, store_id=3, product_id=1, shows_fils=1000, should_fils=1095, till_fils=1000, since=shop.day
    )
    answer = visit("store", store_id=3, desk=shop).get("/exports/tills.csv", store_id=3)
    rows: list[dict[str, Any]] = list(csv.DictReader(io.StringIO(answer.content.decode("utf-8-sig"))))
    assert len(rows) == J
    assert (rows[0]["price_aed"], rows[0]["till_price_aed"]) == ("10.95", "10.00")
    for row in rows:
        assert re.fullmatch(r"\d+\.\d\d", row["till_price_aed"])
        assert float(row["till_price_aed"]) <= float(row["price_aed"])
        assert row["day"] == shop.day.isoformat()
    assert visit("store", store_id=4, desk=shop).get("/exports/tills.csv", store_id=3).status_code == 403


def test_the_calendar_tells_what_events_did(visit: Visits, shop: Desk) -> None:
    events = visit("viewer", desk=shop).get("/calendar").json()["events"]
    assert [one["starts"] for one in events] == sorted(one["starts"] for one in events)
    assert any(one["past"] and one["effects"] for one in events)
    assert any(not one["past"] and one["depends_on_the_moon"] for one in events)
    coming = visit("viewer", desk=shop).get("/today").json()["events"]
    assert coming, "Ramadan is three weeks away"
