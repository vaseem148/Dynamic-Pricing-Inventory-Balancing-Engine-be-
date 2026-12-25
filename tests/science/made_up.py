"""A made-up `Learned` with plausible numbers, for tests that need one but not the learning."""

import numpy as np

from science.calendar import EVENTS
from science.catalogue.arrays import shelf
from science.live import Live
from science.types import Books, C, G, J, K, Learned


def made_up(seed: int = 1, books: Books | None = None) -> Learned:
    """Fits the first evening of the demo: the normal prices are those of the last day in the books, and the levels are
    what the last four weeks sold. How people react is drawn."""
    goods, roll = shelf(), np.random.default_rng([seed, 77])
    book = Live.open().books if books is None else books
    last = slice(max(book.days - 28, 0), book.days)
    first_store = [int(np.flatnonzero(goods.cluster_of == cluster)[0]) for cluster in range(K)]
    normal = book.price_fils[:, first_store, book.days - 1].astype(np.int64)
    a_day = (book.units[:, :, last].mean(axis=2) + 0.1) / np.maximum(
        book.open_permille[:, :, last].mean(axis=2) / 1000, 0.5
    )
    pull_of_category = np.array([2.6, 3.4, 3.4, 2.9, 3.9, 3.8, 3.4, 3.2, 3.0, 2.8, 3.4, 3.0])
    pull = pull_of_category[goods.category_of] * np.exp(roll.normal(0, 0.15, J))
    weekday = np.log(np.array([0.90, 0.88, 0.92, 0.98, 1.10, 1.18, 1.04]))
    seasonal = goods.season_of_group >= 0
    return Learned(
        pull=pull[:, None] * np.array([0.92, 0.97, 1.03, 1.08]),
        pull_sd=np.full((J, K), 0.25),
        reach=np.clip(roll.normal(0.3, 0.08, G), 0.05, 0.9),
        reach_sd=np.full(G, 0.08),
        loss=np.full(G, 1.2),
        gain=np.full(G, 0.6),
        memory=0.27,
        normal_fils=normal,
        level=np.log(a_day),
        level_sd=np.full(a_day.shape, 0.08),
        weekday=np.repeat((weekday - weekday.mean())[None], C, axis=0) + roll.normal(0, 0.02, (C, 7)),
        event=roll.normal(0.05, 0.08, (C, len(EVENTS))),
        event_sd=np.full((C, len(EVENTS)), 0.03),
        season=np.where(seasonal, -1.0, 0.0),
        rival=np.full(C, 0.5),
        spread=np.full(J, 1.2),
        markdown_pull=np.where(np.arange(C) < 4, 0.8, 1.0) * pull_of_category,
        markdown_pull_sd=np.full(C, 0.2),
        stale=np.where(np.arange(C) < 4, 0.2, 0.0),
        front=0.2,
        visits_pull=5.0,
        visits_pull_sd=0.5,
        visits_speed=0.03,
        visits_seen=np.array([0.0, -0.03, -0.05, -0.08]),
        weeks_seen=103,
        prices_seen=roll.integers(3, 20, (J, K)),
    )
