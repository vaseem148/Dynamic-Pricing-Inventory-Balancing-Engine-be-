"""Everything that is slow is done once, here, and what comes of it is committed in science/data: nobody waits for a
simulation at the first start.

    python -m science.prepare                    every step, in this order
    python -m science.prepare market old_rule    only these
    python -m science.prepare --list             what there is

The same code writes the same files, byte for byte. tests/science/test_prepare.py says whether they still belong to the
code; if they do not, run this again and commit what has changed.
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, timedelta

import numpy as np

from science import lab
from science.calendar import NAMES, OCCASIONS, date_of
from science.figures import store_figures
from science.files import save_json
from science.learn.estimate import learn
from science.learn.expect import EVENT_CODES, event_words
from science.learn.grade import truth_page
from science.learn.kept import load_learned, save_learned
from science.learn.night import catch_up
from science.live import Live, history
from science.market import years
from science.market.fingerprint import fingerprint
from science.types import DESK_DAYS, HISTORY_WEEKS, LAB_MARKETS, Rules, S

LAB_WEEKS = 26


def the_market() -> None:
    years.make(1)
    save_json("prepared", {"fingerprint": fingerprint(1)})


def lab_markets() -> None:
    for number in LAB_MARKETS:
        years.make(number)
        print(f"  market {number}", flush=True)


def old_rule() -> None:
    """The days of the demo once more, with the old price manager and the usual rule for old packs. The shoppers are
    the same as those of every desk, so the difference to a desk is the true one."""
    live, by_day = Live.open(), []
    for _ in range(DESK_DAYS):
        sales = live.run(live.old_manager.shop_day(live.day))
        by_day.append(asdict(store_figures(sales)))
    save_json(
        "old_rule",
        {
            "days": [date_of(live.day - DESK_DAYS + step).isoformat() for step in range(DESK_DAYS)],
            "store_ids": list(range(1, S + 1)),
            **{name: np.stack([day[name] for day in by_day]).tolist() for name in by_day[0]},
        },
    )


def the_calendar() -> None:
    """The events of the calendar page with their dates; what they did to the sales is learned from the history."""
    effects = event_effects()
    salaries = (date(2026, 12, 25), date(2027, 1, 25), date(2027, 2, 25), date(2027, 3, 25))
    pay_days = [("pay_day", day, (day + timedelta(days=10)).replace(day=2), False) for day in salaries]
    occasions = [(one.code, one.starts, one.ends, one.moon) for one in OCCASIONS] + pay_days
    events = [
        {
            "code": code,
            "name": dict(zip(("en", "ar"), NAMES[code], strict=True)),
            "starts": starts.isoformat(),
            "ends": ends.isoformat(),
            "depends_on_the_moon": moon,
            "effects": effects[code],
        }
        for code, starts, ends, moon in sorted(occasions, key=lambda one: (one[1], one[0]))
    ]
    save_json("calendar", {"events": events})


def learned() -> None:
    for number in (1, *LAB_MARKETS):
        past, books = history(number), years.load_evening(number).books
        belief = catch_up(learn(past), books, past.first_day + 7 * HISTORY_WEEKS)
        save_learned(number, belief)
        print(f"  market {number}", flush=True)


def event_effects() -> dict[str, list[dict[str, object]]]:
    """For every event what each category sells more or less on its days, the strongest effect first."""
    belief = load_learned(1)
    if belief is None:
        raise FileNotFoundError("the calendar page tells what was learned: python -m science.prepare learned")
    value, low, high = event_words(belief)
    ways = (("value", value), ("low", low), ("high", high))
    return {
        code: [
            {
                "category_id": int(category) + 1,
                "percent": {name: round(float(numbers[category, at]), 1) for name, numbers in ways},
            }
            for category in np.argsort(-np.abs(value[:, at]), kind="stable")
        ]
        for at, code in enumerate(EVENT_CODES)
    }


def the_truth() -> None:
    save_json("truth", truth_page())


def laboratory() -> None:
    """The result that the page shows before anybody starts a run of their own. Longer than all other steps together."""
    totals = []
    for number in LAB_MARKETS:
        totals += [lab.run(strategy, number, LAB_WEEKS, Rules()) for strategy in lab.STRATEGIES]
        print(f"  market {number}", flush=True)
    save_json("lab", lab.summary(totals))


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    what: str
    run: Callable[[], None]


STEPS = (
    Step("market", "two years of the market of all desks, and the evening on which they begin", the_market),
    Step("lab_markets", "the same evening in the markets of the laboratory", lab_markets),
    Step("old_rule", "the days of the demo under the old rule", old_rule),
    Step("learned", "what the shop learns from the two years, in every market", learned),
    Step("calendar", "the events of the calendar page, and what they do to the sales", the_calendar),
    Step("truth", "the guesses beside the truth", the_truth),
    Step("lab", "half a year of every rule for prices in the markets of the laboratory", laboratory),
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m science.prepare", description="Writes science/data.")
    parser.add_argument("steps", nargs="*", metavar="step", help="all of them if none is named")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    wanted = parser.parse_args()
    names = [step.name for step in STEPS]
    if unknown := [name for name in wanted.steps if name not in names]:
        parser.error(f"there is no step {', '.join(unknown)}; there are {', '.join(names)}")
    for step in STEPS:
        if wanted.list:
            print(f"{step.name:12} {step.what}")
        elif not wanted.steps or step.name in wanted.steps:
            start = time.perf_counter()
            print(f"{step.name}: {step.what}", flush=True)
            step.run()
            print(f"  {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
