"""Do the prepared files still belong to the code? One short text for every number that a market is made of."""

import hashlib
from dataclasses import fields
from types import ModuleType
from typing import Any

import numpy as np

from science import old_rule
from science.market import manager, rivals, shoppers, supply, world, years
from science.market.world import market

RULES: tuple[ModuleType, ...] = (world, shoppers, supply, rivals, manager, old_rule, years)


def _add(digest: Any, name: str, value: object) -> None:
    digest.update(name.encode())
    if isinstance(value, np.ndarray):
        digest.update(f"{value.dtype.str}{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    else:
        digest.update(repr(value).encode())


def fingerprint(number: int = 1) -> str:
    """Of the constants of all rules, and of everything that was drawn for one market."""
    digest = hashlib.sha256()
    for module in RULES:
        for name, value in sorted(vars(module).items()):
            if name.isupper() and isinstance(value, int | float | str | tuple | dict | np.ndarray):
                _add(digest, f"{module.__name__}.{name}", value)
    people = market(number)
    for part in (people, people.shelf):
        for field in fields(part):
            value = getattr(part, field.name)
            if isinstance(value, int | np.ndarray):
                _add(digest, field.name, value)
    return digest.hexdigest()
