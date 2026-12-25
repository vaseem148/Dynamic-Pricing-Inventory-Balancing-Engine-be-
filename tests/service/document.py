"""Every answer in the service tests is held against the OpenAPI document. The types of the web site are made from that
document, so what is promised there has to be what the server says, also when it says no."""

import json
import re
from functools import lru_cache
from typing import Any, cast

from django.http import HttpResponse
from jsonschema import Draft202012Validator, FormatChecker

from thaman.api import api


@lru_cache(maxsize=1)
def document() -> dict[str, Any]:
    told: dict[str, Any] = json.loads(json.dumps(api.get_openapi_schema(), default=str))
    return told


@lru_cache(maxsize=1)
def operations() -> list[tuple[str, re.Pattern[str], dict[str, Any]]]:
    return [
        (method.upper(), re.compile(re.sub(r"\{\w+\}", r"[^/]+", path)), operation)
        for path, methods in document()["paths"].items()
        for method, operation in methods.items()
    ]


def operation(method: str, path: str) -> dict[str, Any]:
    address = f"/api/v1{path}".split("?", maxsplit=1)[0]
    # An address with a word where another one has a number (/experiments/plan) belongs to the word.
    fits = [one for one in operations() if one[0] == method and one[1].fullmatch(address)]
    assert fits, f"{method} {path} is not in the document"
    return min(fits, key=lambda one: one[1].pattern.count("[^/]+"))[2]


def checked[Answer](method: str, path: str, given: Answer) -> Answer:
    answer = cast(HttpResponse, given)
    if answer.status_code >= 500:
        name = "ProblemDocument"  # something is out of order: the same document for every operation
    else:
        promised = operation(method, path)["responses"]
        assert str(answer.status_code) in promised, f"{method} {path} may not answer {answer.status_code}"
        content = promised[str(answer.status_code)].get("content")
        if not content or "json" not in answer.headers.get("Content-Type", ""):
            return given
        shape = content["application/json"]["schema"]
        if not shape:
            return given  # a file for somebody else's program
        name = shape["$ref"].rsplit("/", 1)[-1]
    schema = {"$ref": f"#/components/schemas/{name}", "components": document()["components"]}
    errors = [
        f"{'.'.join(map(str, error.path))}: {error.message}"
        for error in Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(
            json.loads(answer.content)
        )
    ]
    assert not errors, f"{method} {path} {answer.status_code}: {errors[:5]}"
    return given
