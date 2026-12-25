"""The laboratory."""

from django.http import HttpRequest
from ninja import Router, Status

from thaman.common.visitor import address_key
from thaman.contract.common import ProblemDocument
from thaman.contract.lab import LabPage, LabRun, StartLabRun
from thaman.desk import lab as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["lab"])


@router.get("/lab", response={200: LabPage, REFUSED: ProblemDocument}, operation_id="lab")
def lab(request: HttpRequest) -> LabPage:
    """Four rules for prices in the same markets, and the runs of this desk."""
    return service.page(current(request))


@router.post("/lab/runs", response={202: LabRun, REFUSED: ProblemDocument}, operation_id="startLabRun")
def start_lab_run(request: HttpRequest, body: StartLabRun) -> Status[LabRun]:
    """Runs rules of your choice in fresh markets, in the background."""
    return Status(202, service.start(current(request), body, address_key(request)))


@router.get("/lab/runs/{int:run_id}", response={200: LabRun, REFUSED: ProblemDocument}, operation_id="labRun")
def lab_run(request: HttpRequest, run_id: int) -> LabRun:
    """How far a run is, and its result."""
    return service.one(current(request), run_id)
