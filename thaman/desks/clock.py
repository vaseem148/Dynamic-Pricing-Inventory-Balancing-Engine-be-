"""The clock of a market. A day passes in two minutes while somebody looks; when nobody has looked for forty seconds,
the time stands still and goes on from there at the next look.

Everything follows from four columns of the desk: the clock runs since `day_started_at` (null: it stands),
`seconds_before` had passed before, `seen_at` is the last look, and `closing` says that the night is being worked
out."""

from datetime import date, datetime, timedelta
from time import monotonic
from uuid import UUID

from django.db import connection, transaction

from thaman.common.clock import now
from thaman.common.market_day import DESK_DAYS, FIRST_DAY, LAST_DAY
from thaman.common.problems import Problem
from thaman.contract.desk import Clock
from thaman.desks.models import Desk, Lorry
from thaman.env import get_env
from thaman.stream.tell import tell_changed, tell_clock

AWAY_AFTER = timedelta(seconds=40)
LOOKED = timedelta(seconds=5)  # a look is written down at most this often


def seconds_passed(desk: Desk, at: datetime) -> float:
    passed = desk.seconds_before
    if desk.day_started_at is not None:
        until = min(at, desk.seen_at + AWAY_AFTER)
        passed += max((until - desk.day_started_at).total_seconds(), 0)
    return min(passed, get_env().seconds_per_day)


def clock_of(desk: Desk, at: datetime | None = None) -> Clock:
    return Clock(
        day=desk.day,
        day_number=(desk.day - FIRST_DAY).days,
        last_day_number=DESK_DAYS - 1,
        playing=desk.playing,
        seconds_per_day=get_env().seconds_per_day,
        seconds_passed=int(seconds_passed(desk, at or now())),
        closing=desk.closing,
    )


last_look = 0.0  # by the clock of this process: the loop rests while nobody looks at anything


def look(desk: Desk) -> None:
    """Somebody is looking. If the clock stood still because nobody was, it goes on from where it stood."""
    global last_look  # noqa: PLW0603
    last_look = monotonic()
    if now() - desk.seen_at >= LOOKED:
        for row in look_at([desk.pk]):
            _, desk.seconds_before, desk.day_started_at, desk.seen_at = row


def look_at(desk_ids: list[UUID]) -> list[tuple[UUID, float, datetime | None, datetime]]:
    """The same for many. A desk whose night is just being written down is left out: nobody waits for a look."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            WITH slept AS (
              SELECT id, seen_at + make_interval(secs => %(away)s) AS since
              FROM desk WHERE id = ANY(%(ids)s) FOR UPDATE SKIP LOCKED)
            UPDATE desk SET
              seconds_before = CASE WHEN day_started_at IS NULL OR since >= %(now)s THEN seconds_before
                ELSE seconds_before + greatest(extract(epoch FROM since - day_started_at), 0) END,
              day_started_at = CASE WHEN day_started_at IS NULL OR since >= %(now)s THEN day_started_at
                ELSE %(now)s END,
              seen_at = greatest(seen_at, %(now)s)
            FROM slept WHERE desk.id = slept.id
            RETURNING desk.id, seconds_before, day_started_at, seen_at
            """,
            {"away": AWAY_AFTER.total_seconds(), "now": now(), "ids": desk_ids},
        )
        return [(row[0], row[1], row[2], row[3]) for row in cursor.fetchall()]


def lock(desk_id: UUID) -> Desk:
    """The row of the desk, for as long as the transaction lasts. Whoever changes anything of a desk takes it first:
    one order of locks for the whole program."""
    try:
        return Desk.objects.select_for_update().get(pk=desk_id)
    except Desk.DoesNotExist:
        raise Problem(
            401, "not_signed_in", "This desk is not there any more. Please sign in again."
        ) from None


def set_playing(desk_id: UUID, playing: bool) -> Desk:
    with transaction.atomic():
        desk = lock(desk_id)
        moment = now()
        desk.seconds_before = seconds_passed(desk, moment)
        desk.playing = playing and desk.day <= LAST_DAY
        desk.day_started_at = moment if desk.playing and not desk.closing else None
        desk.seen_at = moment
        desk.save(update_fields=["seconds_before", "playing", "day_started_at", "seen_at"])
        tell_clock(desk.pk, clock_of(desk, moment))
    return desk


def end_day(desk_id: UUID, day: date | None = None) -> Desk:
    """The doors close. From this moment on nothing can be decided for the day, and what was decided before it counts:
    the row of the desk is locked for both. The night goes into the queue in the same transaction. A second call for
    the same day finds the doors closed and does nothing."""
    from thaman.night.queue import queue_night

    with transaction.atomic():
        desk = lock(desk_id)
        if desk.closing or (day is not None and desk.day != day):
            return desk
        if desk.day > LAST_DAY:
            raise Problem(
                409, "market_over", "The market has ended. Start again to go back to the first day."
            )
        desk.closing, desk.day_started_at = True, None
        desk.seconds_before = get_env().seconds_per_day
        desk.save(update_fields=["closing", "day_started_at", "seconds_before"])
        if Lorry.objects.filter(desk=desk, leaves=desk.day, state="approved").update(state="on_the_road"):
            tell_changed(desk.pk, "balance")
        queue_night(desk.pk, desk.day)
        tell_clock(desk.pk, clock_of(desk))
    return desk


def days_that_are_over(at: datetime) -> list[tuple[UUID, date]]:
    """Desks whose two minutes have passed, for the loop that closes them."""
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id, day FROM desk
            WHERE day_started_at IS NOT NULL AND NOT closing AND NOT template AND day <= %(last)s
              AND seconds_before + extract(epoch FROM
                least(%(now)s, seen_at + make_interval(secs => %(away)s)) - day_started_at) >= %(day)s
            """,
            {
                "last": LAST_DAY,
                "now": at,
                "away": AWAY_AFTER.total_seconds(),
                "day": get_env().seconds_per_day,
            },
        )
        return [(row[0], row[1]) for row in cursor.fetchall()]
