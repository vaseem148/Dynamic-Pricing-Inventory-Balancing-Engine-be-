"""Time. Instants are UTC. A day is a plain date, and "today" is the day in Dubai, wherever the server stands."""

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

DUBAI = ZoneInfo("Asia/Dubai")


def now() -> datetime:
    return datetime.now(UTC)


def dubai_day(instant: datetime) -> date:
    return instant.astimezone(DUBAI).date()


def dubai_today() -> date:
    return dubai_day(now())
