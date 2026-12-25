"""The tables that all desks share, and the morning on which every visit begins, are filled at the first start, and
again when a new version of the code would fill them with something else. Usually they come out of a file in a second
(first_morning.py). If the file belongs to other code, the worker makes them, and until then nobody can sign in;
/health says how far it is."""

import hashlib
from functools import lru_cache
from pathlib import Path

import structlog
from django.db import transaction

from thaman.common.clock import now
from thaman.desks import first_morning
from thaman.desks.models import Desk, FirstStart, ProductWeek
from thaman.env import get_env
from thaman.night.queue import queue_first_start

log = structlog.get_logger()

ROOT = Path(__file__).resolve().parents[2]
MADE_OF = (
    "science/**/*.py",
    "science/**/*.csv",
    "science/data/*_1.npz",
    "thaman/contract/*.py",
    "thaman/desk/*.py",
    "thaman/desks/migrations/*.py",
    "thaman/desks/usual.py",
    "thaman/night/*.py",
)
# The laboratory, and how good the guesses are: nothing of that is in a first morning.
NOT_OF = (
    "science/lab/",
    "science/prepare.py",
    "thaman/desk/lab",
    "thaman/contract/lab.py",
    "thaman/contract/truth.py",
)


@lru_cache
def belongs_to(science: str) -> str:
    """One short text for all files that the first morning is made of."""
    digest = hashlib.sha256()
    for pattern in MADE_OF:
        for path in sorted(ROOT.glob(pattern)):
            name = path.relative_to(ROOT).as_posix()
            if path.is_file() and not name.startswith(NOT_OF):
                content = path.read_bytes()
                if path.suffix != ".npz":  # git may have given a text other ends of its lines
                    content = content.replace(b"\r\n", b"\n")
                digest.update(name.encode() + b"\0" + content)
    return f"{science} {digest.hexdigest()}"


def begin(file: Path = first_morning.FILE) -> None:
    """Before the doors open. If there is nothing yet, or something from other code, everything goes and comes anew: out
    of the file, or made by the worker."""
    wanted = belongs_to(get_env().science)
    with transaction.atomic():
        row, _ = FirstStart.objects.get_or_create(id=1, defaults={"belongs_to": ""})
        row = FirstStart.objects.select_for_update().get(id=1)
        if row.belongs_to != wanted:
            fits = first_morning.belongs_to(file) == wanted
            why = "new_version" if row.belongs_to else "empty"
            log.info("first_start", why=why, by="file" if fits else "worker")
            Desk.objects.all().delete()
            ProductWeek.objects.all().delete()
            if fits:
                first_morning.read(file)
            row.belongs_to, row.percent, row.done_at = wanted, 100 if fits else 0, now() if fits else None
            row.save()
        if row.done_at is None:
            queue_first_start()


def percent_done() -> int | None:
    """None when it is finished."""
    row = FirstStart.objects.filter(id=1).values_list("percent", "done_at").first()
    if row is None:
        return 0
    percent, done_at = row
    return percent if done_at is None else None
