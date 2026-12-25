"""Everything that changes from day to day: what lies on the shelves, and what people remember."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from science.types import Floats, Ints


@dataclass(slots=True, eq=False)
class State:
    """The morning of `day`, before the doors open."""

    day: int
    seen: NDArray[np.int16]  # H x J: the price people remember against the normal one, in steps of world.UNIT
    image: NDArray[np.float32]  # H: how dear people think the shop is, in log points against the rivals
    stock: Ints  # J x S: packs on the shelf
    ages: Ints  # F x S x A: the fresh ones among them, by the days they still have
    speed: Floats  # J x S: packs a day, as the shop's order rule has it
    rivals: Floats  # R x G: log step of the rival's price of the known product against its usual one

    def copy(self) -> "State":
        return replace(
            self,
            seen=self.seen.copy(),
            image=self.image.copy(),
            stock=self.stock.copy(),
            ages=self.ages.copy(),
            speed=self.speed.copy(),
            rivals=self.rivals.copy(),
        )
