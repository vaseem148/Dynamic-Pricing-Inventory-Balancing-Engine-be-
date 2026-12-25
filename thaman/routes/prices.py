"""Proposals, decisions and price changes."""

from django.http import HttpRequest, HttpResponse
from ninja import Router

from thaman.contract.common import Outcomes, ProblemDocument
from thaman.contract.prices import (
    DecideProposals,
    PriceChange,
    PriceChangeList,
    ProposalList,
    ProposalPage,
    ProposalRow,
    ProposalState,
    SuggestPrice,
    TakeBack,
)
from thaman.desk import changes as shelf_changes
from thaman.desk import proposals as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["prices"])


@router.get("/proposals", response={200: ProposalList, REFUSED: ProblemDocument}, operation_id="proposals")
def proposals(request: HttpRequest, state: ProposalState = "open") -> HttpResponse:
    """The prices that were worked out in the last night, the most valuable first."""
    return service.listed(current(request), state)


@router.get(
    "/proposals/{int:proposal_id}",
    response={200: ProposalPage, REFUSED: ProblemDocument},
    operation_id="proposal",
)
def proposal(request: HttpRequest, proposal_id: int) -> ProposalPage:
    """Why this price: every price of the ladder with its sales and profit, the rules, and what could be wrong."""
    return service.page(current(request), proposal_id)


@router.put(
    "/proposals/{int:proposal_id}/price",
    response={200: ProposalRow, REFUSED: ProblemDocument},
    operation_id="suggestPrice",
)
def suggest_price(request: HttpRequest, proposal_id: int, body: SuggestPrice) -> ProposalRow:
    """Puts another price of the ladder in place of the computed one."""
    return service.suggest(current(request), proposal_id, body)


@router.post(
    "/proposals/decide", response={200: Outcomes, REFUSED: ProblemDocument}, operation_id="decideProposals"
)
def decide_proposals(request: HttpRequest, body: DecideProposals) -> Outcomes:
    """Says yes or no to one or many, or undoes it on the same day. Each one is checked again; one that fails does not
    stop the others."""
    return service.decide(current(request), body)


@router.get("/changes", response={200: PriceChangeList, REFUSED: ProblemDocument}, operation_id="changes")
def changes(request: HttpRequest) -> HttpResponse:
    """Decided prices: planned, on the shelf, taken back. The newest first."""
    return shelf_changes.listed(current(request))


@router.post(
    "/changes/{int:change_id}/take-back",
    response={200: PriceChange, REFUSED: ProblemDocument},
    operation_id="takeBack",
)
def take_back(request: HttpRequest, change_id: int, body: TakeBack) -> PriceChange:
    """Back to the old price: at once if it is not on the shelf yet, else in the coming night."""
    return shelf_changes.take_back(current(request), change_id, body)
