"""Many rows at once, as PostgreSQL likes them.

A night writes about three thousand rows with long JSON columns. Through the ORM that took longer than to work them
out: every value passes four functions, and the statement has a place for each of them. COPY takes the same rows as
plain text, five times quicker. The checks of the tables hold as ever, and what a model fills in by itself is filled
in here too."""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Any
from uuid import UUID

from django.contrib.postgres.fields import ArrayField
from django.db import connection, models

type Row = Mapping[
    str, Any
]  # by the names of the fields; all rows of one call have the same ones in the same order

_SPECIAL = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"})
_NULL = "\\N"


def add(model: type[models.Model], rows: Sequence[Row]) -> None:
    if rows:
        _copy(model._meta.db_table, model, rows)


def add_or_renew(
    model: type[models.Model], rows: Sequence[Row], *, unique: Sequence[str], renew: Sequence[str]
) -> None:
    """A row that is there already, by its `unique` fields, keeps everything but the fields of `renew`."""
    if not rows:
        return
    table, waiting = model._meta.db_table, f"{model._meta.db_table}_waiting"
    names, _ = _columns(model, rows[0])
    listed = ", ".join(names)
    same = ", ".join(_column(model, name) for name in unique)
    changed = ", ".join(f"{name} = EXCLUDED.{name}" for name in (_column(model, one) for one in renew))
    with connection.cursor() as cursor:
        # The names are those of our own tables; no value is ever part of a statement.
        cursor.execute(f"CREATE TEMP TABLE {waiting} ON COMMIT DROP AS SELECT {listed} FROM {table} LIMIT 0")  # noqa: S608
        _copy(waiting, model, rows)
        cursor.execute(
            f"INSERT INTO {table} ({listed}) SELECT {listed} FROM {waiting}"  # noqa: S608
            f" ON CONFLICT ({same}) DO UPDATE SET {changed}"
        )
        cursor.execute(f"DROP TABLE {waiting}")


def _column(model: type[models.Model], name: str) -> str:
    field = model._meta.get_field(name)
    if not isinstance(field, models.Field) or field.column is None:
        raise TypeError(f"{model.__name__}.{name} is not a column")
    return f'"{field.column}"'


def _columns(model: type[models.Model], row: Row) -> tuple[list[str], list[str]]:
    """The columns that are written, and the text of those that a row leaves out because the model knows them."""
    names, constants = [_column(model, name) for name in row], []
    for field in model._meta.concrete_fields:
        if field.has_default() and _column(model, field.name) not in names:
            constants.append(_writer(field)(field.get_default()))
            names.append(_column(model, field.name))
    return names, constants


def _copy(table: str, model: type[models.Model], rows: Sequence[Row]) -> None:
    names, constants = _columns(model, rows[0])
    writers = [_writer(model._meta.get_field(name)) for name in rows[0]]
    lines = [
        "\t".join(
            [
                *(
                    _NULL if value is None else write(value)
                    for write, value in zip(writers, row.values(), strict=True)
                ),
                *constants,
            ]
        )
        for row in rows
    ]
    with (
        connection.cursor() as cursor,
        cursor.copy(f"COPY {table} ({', '.join(names)}) FROM STDIN") as copy,
    ):
        copy.write("\n".join(lines) + "\n")


def _writer(field: Any) -> Callable[[Any], str]:
    """How a value of this field looks in the text of COPY."""
    if isinstance(field, models.ForeignKey):
        field = field.target_field
    if isinstance(field, models.JSONField):
        return _json
    if isinstance(field, ArrayField):
        return _numbers
    if isinstance(field, models.BooleanField):
        return lambda value: "t" if value else "f"
    if isinstance(field, models.IntegerField | models.FloatField):
        return repr
    if isinstance(field, models.CharField | models.TextField):
        return _text
    if isinstance(field, models.DateField | models.UUIDField):
        return _plain
    raise TypeError(f"nobody has written rows with a {type(field).__name__} yet")


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":")).replace("\\", "\\\\")


def _numbers(values: Sequence[float]) -> str:
    return "{" + ",".join(map(repr, values)) + "}"


def _text(value: str) -> str:
    return value.translate(_SPECIAL)


def _plain(value: date | UUID) -> str:
    return str(value)
