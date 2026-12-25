"""How good the guesses are. The customers are simulated, so the truth can be looked up: this is the only module of the
learning that does it, and nothing from here goes back into a guess.

    python -m science.prepare truth     writes what the truth page shows

A grade has three numbers. The bias is the mean of guess minus truth: 0 is best. The typical error is the root of the
mean square of the same differences. Covered is the part of the ranges that hold the truth: every range promises that
it does so nine times out of ten.

The few constants of the learning (how much the formula itself is wrong, how fast the levels wander) were chosen in the
markets 7, 8 and 9. The demo is market 1. The markets 2 to 6 were only ever graded."""

from dataclasses import asdict, dataclass

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import (
    EVENT_CODES,
    NINE_IN_TEN,
    buyers,
    event_percents,
    event_words,
    reactions,
    remembered,
    rivals,
)
from science.learn.kept import load_learned
from science.live import Live, history
from science.market import truth
from science.market.world import market
from science.types import C, Floats, History, Ints, J, K, Learned

CHOSEN_IN = (7, 8, 9)
NEVER_SEEN = (2, 3, 4, 5, 6)
WEEKS = 8  # of sales that were not used for learning


@dataclass(frozen=True, slots=True)
class Grade:
    bias: float
    typical_error: float
    covered_percent: float


def grade(guess: Floats, sd: Floats, true: Floats) -> Grade:
    """Places without a guess (not a number) are left out."""
    off = (guess - true).ravel()
    known = np.isfinite(off)
    off, wide = off[known], NINE_IN_TEN * sd.ravel()[known]
    return Grade(
        bias=round(float(off.mean()), 4),
        typical_error=round(float(np.sqrt((off**2).mean())), 4),
        covered_percent=round(100 * float((np.abs(off) <= wide).mean()), 1),
    )


def true_reactions(number: int, normal_fils: Ints) -> Floats:
    """J x K: what `reactions` guesses, looked up."""
    return truth.reactions(market(number), normal_fils[:, shelf().cluster_of])[0]


def simple_way(past: History) -> tuple[Floats, Floats]:
    """J x K: what a plain regression of the sales of each week on its price says, and how sure it thinks it is. Not a
    number where the price never changed."""
    cluster_of = shelf().cluster_of
    stores = np.array([np.flatnonzero(cluster_of == cluster) for cluster in range(K)])
    sold = np.log(np.maximum(past.units[:, stores].sum(axis=2), 1.0))
    price = np.log(past.price_fils[:, stores[:, 0]].astype(np.float64))
    x, y = price - price.mean(axis=2, keepdims=True), sold - sold.mean(axis=2, keepdims=True)
    moved = (x**2).sum(axis=2)
    known = np.where(moved > 1e-6, moved, np.nan)
    slope = (x * y).sum(axis=2) / known
    rest = ((y - slope[..., None] * x) ** 2).sum(axis=2) / (x.shape[2] - 2)
    return -slope, np.sqrt(rest / known)


def true_event_percents(number: int) -> Floats:
    """C x events as the pages know them."""
    return event_percents(truth.event_factors(market(number)))


def sales_error(number: int = 1, weeks: int = WEEKS) -> float:
    """How far off the expected sales of a product in a cluster for one week are, in percent: all differences together,
    measured on all the packs that were expected. The shop goes on under the old manager; before each week of a category
    the evening's belief says what will go at the new prices, and afterwards it is counted. Everything counts: empty
    shelves, reduced packs, and weeks with events."""
    live, goods = Live.open(number), shelf()
    begins = goods.review_weekday[goods.category_of] - 1  # J: the day of the week on which its week begins
    first = live.day
    sold = np.zeros((J, K, 7 * weeks + 6))
    hoped: list[tuple[int, Ints, Floats]] = []
    for step in range(sold.shape[2]):
        day = live.day
        shop = live.old_manager.shop_day(day)
        mine = np.flatnonzero(begins == day % 7)
        if live.learned is not None and mine.size and step + 7 <= sold.shape[2]:
            elsewhere = live.books.rival_fils[:, :, live.books.days - 1].astype(np.int64)
            people = buyers(
                live.learned,
                np.arange(day, day + 7),
                remembered(live.learned, live.books),
                rivals(live.learned, elsewhere),
            )
            hoped.append((step, mine, _of_clusters(people.units(shop.price_fils))[mine]))
        sold[:, :, step] = _of_clusters(live.run(shop).units.astype(np.float64))
    assert live.day == first + sold.shape[2]
    missed = sum(
        float(np.abs(sold[mine, :, at : at + 7].sum(axis=2) - packs).sum()) for at, mine, packs in hoped
    )
    return round(100 * missed / sum(float(packs.sum()) for _, _, packs in hoped), 1)


def _of_clusters(by_store: Floats) -> Floats:
    cluster_of = shelf().cluster_of
    return np.stack([by_store[:, cluster_of == cluster].sum(axis=1) for cluster in range(K)], axis=1)


def _belief(number: int) -> Learned:
    learned = load_learned(number)
    if learned is None:
        raise FileNotFoundError(f"nothing was learned in market {number}: python -m science.prepare learned")
    return learned


def _of_market(number: int) -> tuple[Learned, Floats, Floats, Floats]:
    learned = _belief(number)
    guess, sd = reactions(learned)
    return learned, guess, sd, true_reactions(number, learned.normal_fils)


def truth_page() -> dict[str, object]:
    """What GET /truth answers (thaman/contract/truth.py)."""
    learned, guess, sd, true = _of_market(1)
    category_of = shelf().category_of
    whole = grade(guess, sd, true)
    value, low, high = event_words(learned)
    events = true_event_percents(1)
    others = {number: _of_market(number)[1:] for number in NEVER_SEEN}
    return {
        "points": [
            {
                "product_id": product + 1,
                "cluster_id": cluster + 1,
                "guess": _estimate(
                    guess[product, cluster],
                    max(guess[product, cluster] - NINE_IN_TEN * sd[product, cluster], 0.0),
                    guess[product, cluster] + NINE_IN_TEN * sd[product, cluster],
                    3,
                ),
                "truth": round(float(true[product, cluster]), 3),
            }
            for product in range(J)
            for cluster in range(K)
        ],
        **asdict(whole),
        "simple_way": asdict(grade(*simple_way(history(1)), true)),
        "categories": [
            {
                "category_id": category + 1,
                **asdict(grade(*(numbers[category_of == category] for numbers in (guess, sd, true)))),
            }
            for category in range(C)
        ],
        "events": [
            {
                "event": code,
                "category_id": category + 1,
                "guess": _estimate(value[category, at], low[category, at], high[category, at], 1),
                "truth": round(float(events[category, at]), 1),
            }
            for at, code in enumerate(EVENT_CODES)
            for category in range(C)
        ],
        "other_markets": [{"market": number, **asdict(grade(*found))} for number, found in others.items()],
        "sales_error_percent": sales_error(),
    }


def _estimate(value: float, low: float, high: float, digits: int) -> dict[str, float]:
    return {
        name: round(float(number), digits)
        for name, number in (("value", value), ("low", low), ("high", high))
    }
