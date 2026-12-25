"""Shelf labels, and the files for the tills and the shop on the net."""

from typing import Any

from django.http import HttpRequest, HttpResponse, JsonResponse
from ninja import Router

from thaman.contract.common import ProblemDocument
from thaman.contract.shelf import LabelsPage, MendLabels, StoreShelf
from thaman.desks import shelf as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["shelf"])


@router.get("/labels", response={200: LabelsPage, REFUSED: ProblemDocument}, operation_id="labels")
def labels(request: HttpRequest) -> LabelsPage:
    """How many labels of each store show the right price."""
    return service.page(current(request))


@router.get(
    "/labels/{int:store_id}", response={200: StoreShelf, REFUSED: ProblemDocument}, operation_id="storeLabels"
)
def store_labels(request: HttpRequest, store_id: int) -> StoreShelf:
    """The whole shelf of one store."""
    return service.of_store(current(request), store_id)


@router.post(
    "/labels/{int:store_id}/mend",
    response={200: StoreShelf, REFUSED: ProblemDocument},
    operation_id="mendLabels",
)
def mend_labels(request: HttpRequest, store_id: int, body: MendLabels) -> StoreShelf:
    """Somebody went there and put the silent labels right."""
    return service.mend(current(request), store_id, body)


def _file(description: str, content_type: str) -> dict[str, Any]:
    """A file has no schema; what is said when there is none has one."""
    return {"responses": {200: {"description": description, "content": {content_type: {"schema": {}}}}}}


@router.get(
    "/exports/tills.csv",
    response={REFUSED: ProblemDocument},
    operation_id="tillsFile",
    openapi_extra=_file("One line for each product", "text/csv"),
)
def tills_file(request: HttpRequest, store_id: int) -> HttpResponse:
    """The prices of today for the tills of one store, as a CSV file."""
    visit = current(request)
    file = HttpResponse(service.tills_file(visit, store_id), content_type="text/csv; charset=utf-8")
    name = f"tills-store-{store_id}-{visit.desk.day.isoformat()}.csv"
    file.headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return file


@router.get(
    "/exports/shop.json",
    response={REFUSED: ProblemDocument},
    operation_id="shopFeed",
    openapi_extra=_file("Prices by area, and the stores that have some left", "application/json"),
)
def shop_feed(request: HttpRequest) -> HttpResponse:
    """The prices of today for the shop on the net."""
    visit = current(request)
    file = JsonResponse(service.shop_feed(visit), json_dumps_params={"ensure_ascii": False})
    file.headers["Content-Disposition"] = f'attachment; filename="shop-{visit.desk.day.isoformat()}.json"'
    return file
