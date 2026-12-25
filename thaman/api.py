"""The HTTP API. Every app adds its router here; every error leaves as an RFC 9457 problem document."""

from typing import Literal

import structlog
from django.db import DatabaseError
from django.http import Http404, HttpRequest, HttpResponse
from ninja import NinjaAPI, Schema
from ninja.errors import HttpError, ValidationError
from psycopg_pool import PoolTimeout
from pydantic import Field

from thaman.common.clock import dubai_today
from thaman.common.plain_date import PlainDate
from thaman.common.problems import Problem, problem_response
from thaman.desks.first_start import percent_done
from thaman.desks.visits import SignedIn
from thaman.env import get_env
from thaman.routes import (
    balance,
    catalogue,
    desk,
    experiments,
    fresh,
    lab,
    prices,
    rules,
    shelf,
    today,
    truth,
)

log = structlog.get_logger()

api = NinjaAPI(
    title="Thaman API",
    version=get_env().app_version,
    description="Dynamic pricing and inventory balancing for a fictional supermarket chain.",
    openapi_url="/openapi.json",
    docs_url="/docs",
    urls_namespace="api",
    auth=SignedIn(),
)


for part in (desk, today, prices, catalogue, shelf, fresh, balance, experiments, lab, truth, rules):
    api.add_router("", part.router)


class Health(Schema):
    status: Literal["ok", "warming_up"]
    version: str
    today: PlainDate
    progress_percent: int | None = Field(
        default=None, description="While it is warming up: how far the first start has come."
    )


@api.get("/health", response=Health, tags=["system"], auth=None, operation_id="health")
def health(request: HttpRequest) -> Health:
    """Is the API up, and is the market ready for visitors?"""
    percent = percent_done()
    return Health(
        status="ok" if percent is None else "warming_up",
        version=get_env().app_version,
        today=dubai_today(),
        progress_percent=percent,
    )


@api.exception_handler(Problem)
def on_problem(request: HttpRequest, exc: Problem) -> HttpResponse:
    return problem_response(exc)


@api.exception_handler(ValidationError)
def on_invalid(request: HttpRequest, exc: ValidationError) -> HttpResponse:
    """Says which field is wrong, in the words of the contract: `body.body.price_fils` (where it was, the name of the
    argument, the field) becomes `price_fils`, `query.store_id` becomes `store_id`."""
    errors = [
        {
            "field": ".".join(map(str, error["loc"][2 if error["loc"][0] == "body" else 1 :])) or "body",
            "code": str(error["type"]),
            "message": str(error["msg"]),
        }
        for error in exc.errors[:50]
    ]
    return problem_response(Problem(422, "invalid", "Some fields are not valid.", extra={"errors": errors}))


@api.exception_handler(Http404)
def on_missing(request: HttpRequest, exc: Http404) -> HttpResponse:
    return problem_response(Problem(404, "not_found", "There is nothing at this address."))


@api.exception_handler(HttpError)
def on_http_error(request: HttpRequest, exc: HttpError) -> HttpResponse:
    return problem_response(Problem(exc.status_code, "refused", str(exc)))


@api.exception_handler(DatabaseError)
@api.exception_handler(PoolTimeout)
def on_database_away(request: HttpRequest, exc: Exception) -> HttpResponse:
    log.exception("database_error", path=request.path)
    return problem_response(Problem(503, "database_unavailable", "The database does not answer."))


@api.exception_handler(Exception)
def on_bug(request: HttpRequest, exc: Exception) -> HttpResponse:
    log.exception("unexpected_error", path=request.path)
    return problem_response(Problem(500, "internal", "Something went wrong on our side."))
