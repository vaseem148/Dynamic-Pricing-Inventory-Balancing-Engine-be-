"""Puts nights into the queue, and back into it when a worker died with them."""

from datetime import date
from uuid import UUID

import structlog
from django.db import connection, transaction
from procrastinate.contrib.django import app
from procrastinate.exceptions import AlreadyEnqueued

from thaman.common.clock import now
from thaman.night.jobs import close_day, first_start

log = structlog.get_logger()

DEAD_AFTER = 30  # seconds without a sign of life of a worker


def queue_night(desk_id: UUID, day: date) -> None:
    """One night for each day of a desk, and never two at once for the same desk."""
    name = f"night {desk_id}"
    job = close_day.configure(lock=name, queueing_lock=f"{name} {day}")
    try:
        with transaction.atomic():  # a savepoint: a night that waits already is no reason to undo the rest
            job.defer(desk_id=str(desk_id), day=day.isoformat())
    except AlreadyEnqueued:
        pass


def queue_first_start() -> None:
    try:
        with transaction.atomic():
            first_start.configure(lock="first start", queueing_lock="first start", priority=100).defer()
    except AlreadyEnqueued:
        pass


def rescue() -> None:
    """Gives the jobs of dead workers to a living one, and makes a night for every desk that waits for one without a
    job. A night that is done twice changes nothing: only the first one that is finished counts."""
    give_back(DEAD_AFTER)
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT d.id, d.day FROM desk d
            WHERE d.closing AND NOT d.template AND NOT EXISTS (
              SELECT 1 FROM procrastinate_jobs j
              WHERE j.task_name = 'close_day' AND j.status IN ('todo', 'doing') AND j.lock = 'night ' || d.id)
            """
        )
        waiting = cursor.fetchall()
    for desk_id, day in waiting:
        log.warning("night_again", desk=str(desk_id), day=day.isoformat())
        queue_night(desk_id, day)


def give_back(silent_for: int) -> int:
    """The jobs in work whose worker is gone, or has given no sign of life for so many seconds."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT j.id FROM procrastinate_jobs j LEFT JOIN procrastinate_workers w ON w.id = j.worker_id
            WHERE j.status = 'doing'
              AND (w.id IS NULL OR w.last_heartbeat <= now() - make_interval(secs => %s))
            """,
            [silent_for],
        )
        lost = [row[0] for row in cursor.fetchall()]
    for job_id in lost:
        log.warning("job_given_back", job=job_id)
        app.job_manager.retry_job_by_id(job_id, retry_at=now())
    return len(lost)
