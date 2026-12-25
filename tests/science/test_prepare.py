"""The committed files in science/data still belong to the code, and are complete."""

import subprocess
import sys
from datetime import date
from typing import get_args

import numpy as np
import pytest

from science.calendar import date_of, events_on, known_as
from science.figures import store_figures
from science.files import DATA, load_json
from science.live import Live, history
from science.market.fingerprint import fingerprint
from science.types import DESK_DAYS, FIRST_DAY, HISTORY_DAYS, LAB_MARKETS, S
from thaman.contract.catalogue import CalendarEvent
from thaman.contract.common import EventCode

STALE = "science/data is from other code: python -m science.prepare, and commit what has changed"


def test_the_files_were_made_with_these_numbers() -> None:
    assert load_json("prepared")["fingerprint"] == fingerprint(1), STALE


def test_the_first_days_run_again_give_the_same() -> None:
    kept, live = load_json("old_rule"), Live.open()
    assert live.day == FIRST_DAY
    for step in range(3):
        figures = store_figures(live.run(live.old_manager.shop_day(live.day)))
        for name in ("sales_fils", "profit_fils", "units", "visits", "wasted_fils", "empty_percent"):
            assert kept[name][step] == getattr(figures, name).tolist(), f"{name} on day {step}: {STALE}"


def test_the_old_rule_covers_the_days_of_a_desk() -> None:
    kept = load_json("old_rule")
    assert kept["days"][0] == "2027-01-18"
    assert kept["days"][-1] == "2027-03-18"
    assert kept["store_ids"] == list(range(1, S + 1))
    for name in ("sales_fils", "profit_fils", "units", "visits", "wasted_fils", "empty_percent"):
        assert np.array(kept[name]).shape == (DESK_DAYS, S)
    sales, profit = np.array(kept["sales_fils"]), np.array(kept["profit_fils"])
    assert (sales > 0).all()
    assert 0.20 < profit.sum() / sales.sum() < 0.40


def test_the_evening_continues_the_history() -> None:
    books, past = Live.open().books, history()
    assert books.next_day == HISTORY_DAYS
    in_the_books = books.units[:, :, : books.days].sum(axis=0, dtype=np.int64)
    in_the_history = past.group_units[:, :, books.first :].sum(axis=0)
    assert np.array_equal(in_the_books, in_the_history)
    assert np.array_equal(books.visits[:, : books.days], past.visits_day[:, books.first :])


def test_every_market_of_the_laboratory_is_another_one() -> None:
    first = Live.open(LAB_MARKETS[0])
    second = Live.open(LAB_MARKETS[1])
    assert first.day == second.day == FIRST_DAY
    assert (first.stock()[0] != second.stock()[0]).mean() > 0.5
    for number in LAB_MARKETS:
        assert (DATA / f"evening_{number}.npz").exists(), STALE


def test_all_of_it_is_small() -> None:
    assert sum(path.stat().st_size for path in DATA.glob("*.*")) < 12_000_000


def test_the_calendar_page_has_every_event_with_its_dates() -> None:
    events = load_json("calendar")["events"]
    assert {event["code"] for event in events} == set(get_args(EventCode))
    assert [event["starts"] for event in events] == sorted(event["starts"] for event in events)
    for event in events:
        CalendarEvent.model_validate({**event, "past": False})
        starts, ends = date.fromisoformat(event["starts"]), date.fromisoformat(event["ends"])
        assert starts <= ends
        for when in (starts, ends):
            day = (when - date_of(0)).days
            if 0 <= day < FIRST_DAY + DESK_DAYS:
                assert event["code"] in {known_as(name) for name in events_on(day)}


@pytest.mark.parametrize(("words", "code"), [(["--list"], 0), (["markets"], 2)])
def test_the_command_knows_its_steps(words: list[str], code: int) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "science.prepare", *words], capture_output=True, text=True, check=False
    )
    assert done.returncode == code
    assert "lab_markets" in done.stdout + done.stderr
