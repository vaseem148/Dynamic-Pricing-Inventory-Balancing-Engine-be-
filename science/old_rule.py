"""The rule for old packs that everybody in the chain knows, and that Thaman's plans are compared with: 30 % off in the
last days, three of them for what keeps longer than a week, two for a week, one for bread, meat and the like."""

import numpy as np

from science.types import AGES, Ints

USUAL_PERCENT = 30


def usual_days(life: Ints) -> Ints:
    """By the days a pack is on sale: how many days before its end it gets the sticker."""
    return np.asarray(np.where(life <= 5, 1, np.where(life <= 8, 2, 3)))


def usual_markdowns(life: Ints, stores: int) -> Ints:
    """F x S x A: the rule as a markdown for every pack."""
    reduced = np.arange(1, AGES + 1) <= usual_days(life)[:, None]
    return np.asarray(np.repeat(reduced[:, None] * USUAL_PERCENT, stores, axis=1), dtype=np.int64)
