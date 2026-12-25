"""What a label says at this moment. A label that did not answer in the night is asked again twice while the day passes;
what does not answer after the third try is silent, and somebody has to go there."""

from datetime import datetime
from typing import Literal

from thaman.desks.clock import seconds_passed
from thaman.desks.models import Desk, Label
from thaman.env import get_env

TRIES = 3
LabelState = Literal["right", "waiting", "silent"]


def tries_so_far(label: Label, desk: Desk, at: datetime) -> int:
    """The second try is a quarter of a day after the first one, the third one another quarter later."""
    if label.since < desk.day or desk.closing:
        return TRIES
    return min(1 + int(4 * seconds_passed(desk, at) / get_env().seconds_per_day), TRIES)


def state_of(label: Label, tries: int) -> LabelState:
    if label.mended or (label.answers_on_try is not None and label.answers_on_try <= tries):
        return "right"
    return "waiting" if tries < TRIES else "silent"
