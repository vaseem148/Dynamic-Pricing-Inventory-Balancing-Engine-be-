"""Three other shops. They follow their own costs, look a little at ours, and have moods. Once a week they change the
price of the product that everybody compares, one in each group."""

import numpy as np

from science.ladder import nearest
from science.market.state import State
from science.market.world import Market, grid
from science.types import Floats, Ints, J, R

KEEP = 0.5  # share of last week's price step that stays
FOLLOW = 0.2  # how far they go with us


def next_week(market: Market, state: State, ours: Floats, week: int) -> None:
    """`ours` is the log step of our own known prices against the normal ones, G."""
    known = market.shelf.known
    costs = market.cost_log[known, week] - market.cost_log[known, 0]
    aim = (1 - FOLLOW) * costs + FOLLOW * ours
    state.rivals = grid(
        KEEP * state.rivals + (1 - KEEP) * aim + (1 - KEEP) * market.rival_noise[:, :, week], 2**-16
    )


def prices(market: Market, state: State) -> Ints:
    """R x J: what stands on their labels, 0 for products that are not compared."""
    known = market.shelf.known
    usual = market.first_log[known].mean(axis=1) + market.stance
    shown = np.zeros((R, J), dtype=np.int64)
    shown[:, known] = nearest(np.exp(usual + state.rivals) * 100)
    return shown
