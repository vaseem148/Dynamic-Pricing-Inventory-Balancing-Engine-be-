"""What was learned from the two years, as a file: every desk begins with it, and nobody waits for the learning."""

from dataclasses import fields

import numpy as np

from science.files import is_there, load, save
from science.types import Learned


def save_learned(market: int, learned: Learned) -> int:
    """Seven digits are kept, which is more than anybody knows."""
    arrays = {}
    for field in fields(Learned):
        value = np.asarray(getattr(learned, field.name))
        arrays[field.name] = value.astype(np.int32 if value.dtype.kind == "i" else np.float32)
    return save(f"learned_{market}", **arrays)


def load_learned(market: int) -> Learned | None:
    """None where nothing was learned yet: python -m science.prepare learned."""
    if not is_there(f"learned_{market}"):
        return None
    raw = load(f"learned_{market}")
    whole = {
        key: value.astype(np.int64 if value.dtype.kind == "i" else np.float64) for key, value in raw.items()
    }
    numbers = {
        "memory": float(whole["memory"]),
        "front": float(whole["front"]),
        "visits_pull": float(whole["visits_pull"]),
        "visits_pull_sd": float(whole["visits_pull_sd"]),
        "visits_speed": float(whole["visits_speed"]),
        "weeks_seen": int(whole["weeks_seen"]),
    }
    return Learned(**{**whole, **numbers})  # type: ignore[arg-type]
