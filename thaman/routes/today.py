"""The first page."""

from django.http import HttpRequest
from ninja import Router

from thaman.contract.common import ProblemDocument
from thaman.contract.today import TodayPage
from thaman.desks import today as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["today"])


@router.get("/today", response={200: TodayPage, REFUSED: ProblemDocument}, operation_id="today")
def today(request: HttpRequest) -> TodayPage:
    """How the chain is doing, what waits for a decision, and what comes next. A store manager sees the own store."""
    return service.page(current(request))
