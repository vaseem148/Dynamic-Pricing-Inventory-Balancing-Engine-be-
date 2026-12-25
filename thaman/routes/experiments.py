"""Price experiments."""

from django.http import HttpRequest
from ninja import Router, Status

from thaman.contract.common import ProblemDocument
from thaman.contract.experiments import (
    ExperimentList,
    ExperimentPage,
    ExperimentPlan,
    ExperimentRow,
    PlanExperiment,
    StopExperiment,
)
from thaman.desk import experiments as service
from thaman.desks.visits import current
from thaman.routes import REFUSED

router = Router(tags=["experiments"])


@router.get(
    "/experiments", response={200: ExperimentList, REFUSED: ProblemDocument}, operation_id="experiments"
)
def experiments(request: HttpRequest) -> ExperimentList:
    """All experiments, the running ones first."""
    return service.listed(current(request))


@router.get(
    "/experiments/{int:experiment_id}",
    response={200: ExperimentPage, REFUSED: ProblemDocument},
    operation_id="experiment",
)
def experiment(request: HttpRequest, experiment_id: int) -> ExperimentPage:
    """One experiment day by day."""
    return service.page(current(request), experiment_id)


@router.post(
    "/experiments/plan",
    response={200: ExperimentPlan, REFUSED: ProblemDocument},
    operation_id="planExperiment",
)
def plan_experiment(request: HttpRequest, body: PlanExperiment) -> ExperimentPlan:
    """Which stores would be compared, and how long until a difference shows. Changes nothing."""
    return service.plan(current(request), body)


@router.post(
    "/experiments", response={201: ExperimentRow, REFUSED: ProblemDocument}, operation_id="startExperiment"
)
def start_experiment(request: HttpRequest, body: PlanExperiment) -> Status[ExperimentRow]:
    """Starts tomorrow morning."""
    return Status(201, service.start(current(request), body))


@router.post(
    "/experiments/{int:experiment_id}/stop",
    response={200: ExperimentRow, REFUSED: ProblemDocument},
    operation_id="stopExperiment",
)
def stop_experiment(request: HttpRequest, experiment_id: int, body: StopExperiment) -> ExperimentRow:
    """Ends it before its time, or takes over the result."""
    return service.stop(current(request), experiment_id, body)
