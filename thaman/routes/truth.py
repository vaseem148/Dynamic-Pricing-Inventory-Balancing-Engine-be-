"""How good the numbers are."""

from functools import lru_cache

from django.http import HttpRequest
from ninja import Router

from thaman.common.prepared import prepared
from thaman.contract.common import ProblemDocument
from thaman.contract.truth import TruthPage
from thaman.routes import REFUSED

router = Router(tags=["truth"])


@lru_cache(maxsize=1)
def _page() -> TruthPage:
    """About the evening before the first day, so it is the same for every desk. Written by `science.prepare`."""
    return TruthPage.model_validate(prepared("truth"))


@router.get("/truth", response={200: TruthPage, REFUSED: ProblemDocument}, operation_id="truth")
def truth(request: HttpRequest) -> TruthPage:
    """Every guess of the model beside the truth of the simulated market."""
    return _page()
