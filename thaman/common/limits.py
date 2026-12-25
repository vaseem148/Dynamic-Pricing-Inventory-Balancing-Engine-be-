"""How often something may be done. Counted in the database before it is done, in one step, so that requests that come
at the same moment cannot slip through together."""

from datetime import UTC, datetime, timedelta

from django.db import connection

from thaman.common.clock import now
from thaman.common.problems import Problem


def take(key: str, *, limit: int, seconds: int, detail: str) -> None:
    """Counts one use of `key` in the running stretch of `seconds`; refuses the one after the limit."""
    moment = now()
    began = datetime.fromtimestamp(int(moment.timestamp()) // seconds * seconds, UTC)
    with connection.cursor() as cursor:
        cursor.execute(
            "INSERT INTO used (key, began, times) VALUES (%s, %s, 1)"
            " ON CONFLICT (key, began) DO UPDATE SET times = used.times + 1 RETURNING times",
            [key, began],
        )
        row = cursor.fetchone()
    if row is not None and row[0] > limit:
        wait = began + timedelta(seconds=seconds) - moment
        raise Problem(429, "too_often", detail, retry_after=max(int(wait.total_seconds()) + 1, 1))
