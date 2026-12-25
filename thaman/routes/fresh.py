"""Markdowns of what goes off soon."""

from django.http import HttpRequest, HttpResponse
from ninja import Router

from thaman.contract.common import Outcomes, ProblemDocument
from thaman.contract.fresh import DecideMarkdowns, MarkdownList, MarkdownPage
from thaman.desk import markdowns as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["fresh"])


@router.get("/markdowns", response={200: MarkdownList, REFUSED: ProblemDocument}, operation_id="markdowns")
def markdowns(request: HttpRequest, store_id: int | None = None) -> HttpResponse:
    """The plans for the packs that go off soon, the most valuable first."""
    return service.listed(current(request), store_id)


@router.get(
    "/markdowns/{int:markdown_id}",
    response={200: MarkdownPage, REFUSED: ProblemDocument},
    operation_id="markdown",
)
def markdown(request: HttpRequest, markdown_id: int) -> MarkdownPage:
    """One plan: its steps, the usual rule beside it, and what each percentage today would bring."""
    return service.page(current(request), markdown_id)


@router.post(
    "/markdowns/decide", response={200: Outcomes, REFUSED: ProblemDocument}, operation_id="decideMarkdowns"
)
def decide_markdowns(request: HttpRequest, body: DecideMarkdowns) -> Outcomes:
    """Says yes or no to one or many plans, or undoes it on the same day. An approved plan goes on by itself until the
    last day."""
    return service.decide(current(request), body)
