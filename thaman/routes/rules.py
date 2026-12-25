"""The rules, and the log."""

from django.http import HttpRequest
from ninja import Router

from thaman.contract.common import ProblemDocument
from thaman.contract.rules import LogPage, Rules, RulesPage
from thaman.desk import log as lines
from thaman.desk import rules as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["rules"])


@router.get("/rules", response={200: RulesPage, REFUSED: ProblemDocument}, operation_id="rules")
def rules(request: HttpRequest) -> RulesPage:
    """The limits that every proposal keeps."""
    return service.page(current(request))


@router.put("/rules", response={200: RulesPage, REFUSED: ProblemDocument}, operation_id="changeRules")
def change_rules(request: HttpRequest, body: Rules) -> RulesPage:
    """New limits. The proposals of the next night keep them."""
    return service.change(current(request), body)


@router.get("/log", response={200: LogPage, REFUSED: ProblemDocument}, operation_id="log")
def log(request: HttpRequest, after: str | None = None) -> LogPage:
    """Who did what, the newest first."""
    return lines.page(current(request), after)
