"""Answers with hundreds of rows.

To build a schema object for every row and to check it once more on its way out takes ten times as long as the query.
The rows come from our own tables and have the shape of the contract already, so long lists go out as plain values, and
the tests hold them against the OpenAPI document like every other answer.
"""

import json
from collections.abc import Sequence
from typing import Any

from django.http import HttpResponse


def long_list(items: Sequence[Any] | str, **beside: Any) -> HttpResponse:
    """`items` as values or as the JSON that the database made of them, and what the list says besides."""
    rows = items if isinstance(items, str) else _json(items)
    rest = "".join(f",{_json(name)}:{_json(value)}" for name, value in beside.items())
    return HttpResponse(f'{{"items":{rows}{rest}}}', content_type="application/json")


def _json(value: Any) -> str:
    """Days become text as in the contract, 2027-02-01."""
    return json.dumps(value, default=str, ensure_ascii=False, separators=(",", ":"))
