"""Questions that only the science can answer while somebody waits.

The web process loads no science. It writes the question down and puts a job into the queue; the worker answers into the
same row, usually within a fraction of a second. The same question on the same day has the same answer, so whoever looks
at a plan and then starts it asks only once, and so do two people at the same desk.
"""

from time import monotonic, sleep

from django.db import connection, transaction
from procrastinate.exceptions import AlreadyEnqueued

from thaman.common.problems import Problem
from thaman.desk.jobs import answer_question
from thaman.desk.shapes import Fields
from thaman.desks.models import Desk, Question

PATIENCE = 12.0  # seconds; the night of the same desk may be in front of the question
FIRST_LOOK, LONGEST_PAUSE = 0.02, 0.25


def plan_of_an_experiment(desk: Desk, *, product_id: int, b_fils: int, days: int) -> Fields:
    """What thaman/desk/answers.py says about it: the row of the experiment as it would be, and how long each area has
    had its price."""
    asked = {"product_id": product_id, "b_fils": b_fils, "days": days}
    question, _ = Question.objects.get_or_create(desk=desk, day=desk.day, asked=asked)
    if question.answer is None and question.trouble is None:
        _queue(question)
        _wait(question)
    if question.trouble is not None:
        error = {"field": "b_fils", "code": "no_experiment", "message": question.trouble}
        raise Problem(422, "invalid", question.trouble, extra={"errors": [error]})
    answer: Fields = question.answer
    return answer


def _queue(question: Question) -> None:
    job = answer_question.configure(
        lock=f"night {question.desk_id}",  # the worker has one market for each desk: never beside its night
        queueing_lock=f"question {question.pk}",
        priority=10,
    )
    try:
        with transaction.atomic():
            job.defer(question_id=question.pk)
    except AlreadyEnqueued:
        pass


def _wait(question: Question) -> None:
    until, pause = monotonic() + PATIENCE, FIRST_LOOK
    while True:
        question.refresh_from_db(fields=["answer", "trouble"])
        if question.answer is not None or question.trouble is not None:
            return
        if monotonic() > until:
            raise Problem(503, "busy", "The night shift is busy. Please try again.", retry_after=5)
        if not connection.in_atomic_block:
            connection.close()  # back to the pool: others need it while we only wait
        sleep(pause)
        pause = min(pause * 1.5, LONGEST_PAUSE)
