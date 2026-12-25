"""The JSON files of science/data that the web process reads itself. They are part of the code, so each is read once."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import science

DATA = Path(science.__file__).parent / "data"


@lru_cache(maxsize=8)
def prepared(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
