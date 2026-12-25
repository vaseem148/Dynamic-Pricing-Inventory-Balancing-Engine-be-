"""The morning on which every visit begins, worked out beforehand and kept in a file of the repository.

To make it, the made-up staff have to work for two weeks in a market with thousands of shoppers. That takes a minute on
a good computer and many on a small free one, and always gives the same. So `python -m scripts.first_morning` does it
once and writes the rows down as PostgreSQL gives them out; an empty database has them within a second or two.

The file names the code that it belongs to. With any other code it is left alone: then the worker makes the morning
itself (thaman/night/first.py), and CI says that the file has to be written again."""

import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

from django.db import connection, models

from thaman.desks.models import (
    Balance,
    Desk,
    Experiment,
    ExperimentDay,
    Label,
    Log,
    Lorry,
    Markdown,
    News,
    PriceChange,
    ProductNow,
    ProductWeek,
    Proposal,
    SalesDay,
    ShopDay,
    StockCase,
)

FILE = Path(__file__).with_name("first_morning.gz")
DESK = UUID("7ba3a000-0000-4000-8000-000000000001")
LONG_AGO = "2027-01-01 00:00+00"  # a morning out of a file has no time of its own
# The rows of the file have numbers below zero, in their order. They never meet the ones that the database gives.
BELOW_ZERO = 1_000_000_000
POINTERS = {"id", "proposal_id", "change_id", "experiment_id", "takes_back_id"}
PIECE = 1 << 16

# In an order in which every row finds the ones that it points to.
TABLES: tuple[type[models.Model], ...] = (
    ProductWeek, Desk, ShopDay, SalesDay, ProductNow, Proposal, Experiment, ExperimentDay, PriceChange, Label, Markdown,
    Lorry, StockCase, Balance, News, Log,
)  # fmt: skip
OF_IT: dict[type[models.Model], str] = {
    ProductWeek: "true",
    Desk: "template",
    ExperimentDay: "experiment_id IN (SELECT e.id FROM experiment e JOIN desk d ON d.id = desk_id WHERE template)",
}


def write(belongs_to: str, file: Path = FILE) -> int:
    """The first morning of this database. Gives back how many bytes the file has."""
    tables, texts = [], []
    for model in TABLES:
        text = b"".join(_rows_of(model))
        tables.append({"name": model._meta.db_table, "columns": _columns(model), "bytes": len(text)})
        texts.append(text)
    head = json.dumps({"belongs_to": belongs_to, "tables": tables}).encode() + b"\n"
    # No name and no time in it: the same morning gives the same file.
    with file.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as packed:
        packed.write(head)
        for text in texts:
            packed.write(text)
    return file.stat().st_size


def belongs_to(file: Path = FILE) -> str | None:
    """The code for which the file was written; None if there is no file."""
    if not file.exists():
        return None
    with gzip.open(file, "rb") as packed:
        return str(json.loads(packed.readline())["belongs_to"])


def read(file: Path = FILE) -> None:
    """Fills the empty tables, in the transaction of the caller."""
    with gzip.open(file, "rb") as packed, connection.cursor() as cursor:
        for table in json.loads(packed.readline())["tables"]:
            columns, left = ", ".join(f'"{name}"' for name in table["columns"]), table["bytes"]
            with cursor.copy(f'COPY "{table["name"]}" ({columns}) FROM STDIN') as copy:
                while left:
                    piece = packed.read(min(left, PIECE))
                    copy.write(piece)
                    left -= len(piece)


def _columns(model: type[models.Model]) -> list[str]:
    return [field.column for field in model._meta.concrete_fields if field.column is not None]


def _rows_of(model: type[models.Model]) -> Iterator[bytes]:
    chosen = []
    for field in model._meta.concrete_fields:
        name = str(field.column)
        if name == "desk_id" or (model is Desk and name == "id"):
            chosen.append(f"'{DESK}'::uuid")
        elif name in POINTERS:
            chosen.append(f'"{name}" - {BELOW_ZERO}')
        elif isinstance(field, models.DateTimeField):
            chosen.append(f"CASE WHEN \"{name}\" IS NOT NULL THEN '{LONG_AGO}'::timestamptz END")
        else:
            chosen.append(f'"{name}"')
    of_it = OF_IT.get(model, "desk_id IN (SELECT id FROM desk WHERE template)")
    order = next((name for name in ("id", "product_id") if name in _columns(model)), "desk_id")
    parts = ("SELECT", ", ".join(chosen), "FROM", model._meta.db_table, "WHERE", of_it, "ORDER BY", order)
    with connection.cursor() as cursor, cursor.copy(f"COPY ({' '.join(parts)}) TO STDOUT") as copy:
        for piece in copy:
            yield bytes(piece)
