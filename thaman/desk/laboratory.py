"""A run of the laboratory, in the worker: the chosen rules for prices in fresh markets, week by week.

Every result is told against `cost_plus` in the same market, so that rule always runs along, also when nobody asked for
it. A run that was cut off with its worker begins again from the start: the same markets give the same result.
"""

from collections.abc import Callable
from typing import cast

import structlog

from science import lab
from science.types import LAB_MARKETS
from thaman.common.clock import now
from thaman.contract.lab import LabResult, StrategyCode
from thaman.desk.shapes import science_rules
from thaman.desks.models import LabRun
from thaman.desks.usual import USUAL_RULES
from thaman.stream.tell import tell_changed, tell_lab

log = structlog.get_logger()
MEASURE: StrategyCode = "cost_plus"


class DeskGoneError(Exception):
    """The desk was thrown away while its run was on: nobody waits for the result."""


def run(run_id: int) -> None:
    if not LabRun.objects.filter(pk=run_id, state__in=["waiting", "running"]).update(
        state="running", percent=0
    ):
        return
    row = LabRun.objects.get(pk=run_id)
    tell_changed(row.desk_id, "lab")
    try:
        result = _work(row)
    except DeskGoneError:
        return
    except Exception:
        log.exception("lab_run_failed", run_id=run_id)
        LabRun.objects.filter(pk=run_id).update(state="failed", ended_at=now())
        tell_changed(row.desk_id, "lab")
        raise
    LabRun.objects.filter(pk=run_id).update(
        state="done", percent=100, result=result.model_dump(mode="json"), ended_at=now()
    )
    tell_changed(row.desk_id, "lab")


def _work(row: LabRun) -> LabResult:
    rules = science_rules(
        USUAL_RULES.model_copy(
            update={
                "least_margin_percent": row.least_margin_percent,
                "largest_step_percent": row.largest_step_percent,
            }
        )
    )
    wanted = cast(list[StrategyCode], row.strategies)
    strategies = wanted if MEASURE in wanted else [MEASURE, *wanted]
    after_week = _progress(row, row.markets * len(strategies) * row.weeks)
    totals = [
        lab.run(strategy, market, row.weeks, rules, after_week)
        for market in LAB_MARKETS[: row.markets]
        for strategy in strategies
    ]
    told = LabResult.model_validate(lab.summary(totals))
    return told.model_copy(
        update={"strategies": [one for one in told.strategies if one.code in row.strategies]}
    )


def _progress(row: LabRun, weeks: int) -> Callable[[], None]:
    done = shown = 0

    def after_week() -> None:
        nonlocal done, shown
        done += 1
        percent = min(100 * done // weeks, 99)  # 100 is when the result is there
        if percent > shown:
            shown = percent
            if not LabRun.objects.filter(pk=row.pk).update(percent=percent):
                raise DeskGoneError
            tell_lab(row.desk_id, row.pk, percent)

    return after_week
