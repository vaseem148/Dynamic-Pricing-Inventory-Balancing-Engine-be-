"""The jobs of the worker. The web process knows them by name only: whatever loads NumPy is imported inside."""

from uuid import UUID

from django.db import connection
from procrastinate import RetryStrategy
from procrastinate.contrib.django import app

from thaman.common.plain_date import read_day


@app.task(name="close_day", queue="night")
def close_day(*, desk_id: str, day: str) -> None:
    from thaman.night.close import close

    try:
        close(UUID(desk_id), read_day(day))
    finally:
        connection.close()  # back to the pool: this thread may have nothing to do for hours


@app.task(name="first_start", queue="night", retry=RetryStrategy(max_attempts=5, wait=15))
def first_start() -> None:
    from thaman.night.first import build

    try:
        build()
    finally:
        connection.close()
