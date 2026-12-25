"""The prepared files in science/data: arrays in archives and texts that come out the same, byte for byte, each time.

What the service and the tests need is committed. The two years of the other markets are only needed once, to learn from
them, and are too big for that: they stay in science/data/local on the computer where they were made.
"""

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DATA = Path(__file__).resolve().parent / "data"
LOCAL = DATA / "local"


def _place(name: str) -> Path:
    big = name.startswith("history_") and name != "history_1"
    return (LOCAL if big else DATA) / f"{name}.npz"


def is_there(name: str) -> bool:
    return _place(name).exists()


def save(name: str, **arrays: NDArray[np.generic]) -> int:
    """Writes <name>.npz and returns its size. The date in the archive is fixed, so equal content makes an equal file
    and a commit shows only what really changed."""
    path = _place(name)
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for key in sorted(arrays):
            content = io.BytesIO()
            np.lib.format.write_array(content, np.asarray(arrays[key]), allow_pickle=False)
            entry = zipfile.ZipInfo(f"{key}.npy", date_time=(2027, 1, 18, 0, 0, 0))
            entry.create_system = 3  # the same on every system, else the archive notes where it was made
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, content.getvalue())
    return path.stat().st_size


def load(name: str) -> dict[str, NDArray[np.generic]]:
    path = _place(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} is not prepared: python -m science.prepare")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def save_json(name: str, content: dict[str, Any]) -> int:
    """Writes <name>.json for the web process, which reads no arrays. One line for each entry of the first level."""
    lines = (f"{json.dumps(key)}: {_short(value)}" for key, value in content.items())
    path = DATA / f"{name}.json"
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
    return path.stat().st_size


def _short(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_json(name: str) -> dict[str, Any]:
    content: dict[str, Any] = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    return content
