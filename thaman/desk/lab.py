"""The laboratory as the web process sees it: the prepared result, the runs of this desk, and a new one into the queue.
The work itself is done by the worker, in thaman/desk/laboratory.py."""

from functools import lru_cache
from pathlib import Path

from django.db import transaction

import science
from thaman.common.limits import take
from thaman.common.problems import Problem
from thaman.contract.lab import LabPage, LabResult, StartLabRun, StrategyCode
from thaman.contract.lab import LabRun as RunShown
from thaman.desk import log
from thaman.desk.jobs import run_lab
from thaman.desk.outcomes import missing
from thaman.desks.clock import lock
from thaman.desks.models import LabRun
from thaman.desks.visits import Visit
from thaman.stream.tell import tell_changed

IN_ORDER: tuple[StrategyCode, ...] = ("never_change", "cost_plus", "follow_cheapest", "thaman")
GOING = ("waiting", "running")
AT_ONCE = 2  # for one desk
A_DAY = 20  # for one address: each run keeps a processor busy for a minute or more
SHOWN = 10


@lru_cache(maxsize=1)
def prepared() -> LabResult:
    """Half a year in eight markets, worked out once and kept beside the code."""
    file = Path(science.__file__).parent / "data" / "lab.json"
    return LabResult.model_validate_json(file.read_text(encoding="utf-8"))


def shown(run: LabRun) -> RunShown:
    return RunShown.model_validate(
        {
            "id": run.pk,
            "state": run.state,
            "percent": run.percent,
            "weeks": run.weeks,
            "markets": run.markets,
            "strategies": run.strategies,
            "least_margin_percent": run.least_margin_percent,
            "largest_step_percent": run.largest_step_percent,
            "result": run.result,
        }
    )


def page(visit: Visit) -> LabPage:
    newest = LabRun.objects.filter(desk=visit.desk).order_by("-pk")[:SHOWN]
    return LabPage(prepared=prepared(), runs=[shown(run) for run in newest])


def one(visit: Visit, run_id: int) -> RunShown:
    run = LabRun.objects.filter(desk=visit.desk, pk=run_id).first()
    if run is None:
        raise missing("run")
    return shown(run)


def start(visit: Visit, body: StartLabRun, address: str) -> RunShown:
    """Possible at any time, also while the night is worked out: it is about other markets, not about this desk."""
    visit.need("run_lab")
    with transaction.atomic():
        desk = lock(visit.desk.pk)
        if LabRun.objects.filter(desk=desk, state__in=GOING).count() >= AT_ONCE:
            raise Problem(
                409, "too_many", "Two runs are on their way already. Wait until one of them is done."
            )
        take(
            f"lab {address}",
            limit=A_DAY,
            seconds=86_400,
            detail=f"{A_DAY} runs a day are the most. Tomorrow there are new ones.",
        )
        run = LabRun.objects.create(
            desk=desk,
            weeks=body.weeks,
            markets=body.markets,
            strategies=[code for code in IN_ORDER if code in body.strategies],
            least_margin_percent=body.least_margin_percent,
            largest_step_percent=body.largest_step_percent,
        )
        run_lab.defer(run_id=run.pk)
        log.write(desk, visit, "lab_started", count=run.markets * len(run.strategies))
        tell_changed(desk.pk, "lab")
    return shown(run)
