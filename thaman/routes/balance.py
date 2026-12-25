"""Stock that moves between stores."""

from django.http import HttpRequest
from ninja import Router

from thaman.contract.balance import BalancePage, DecideLorries
from thaman.contract.common import Outcomes, ProblemDocument
from thaman.desk import balance as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["balance"])


@router.get("/balance", response={200: BalancePage, REFUSED: ProblemDocument}, operation_id="balance")
def balance(request: HttpRequest) -> BalancePage:
    """Too much here, too little there: the lorries for tomorrow, and why move, mark down or wait."""
    return service.page(current(request))


@router.post(
    "/balance/decide", response={200: Outcomes, REFUSED: ProblemDocument}, operation_id="decideLorries"
)
def decide_lorries(request: HttpRequest, body: DecideLorries) -> Outcomes:
    """Says yes or no to lorries, or undoes it before the night."""
    return service.decide(current(request), body)
