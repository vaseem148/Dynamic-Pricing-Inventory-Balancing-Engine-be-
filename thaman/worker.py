"""`python -m thaman.worker`: the nights of all desks, questions that need the science, the laboratory, the first start.

A process of its own, started by `python -m thaman`. Two jobs at a time, and of the laboratory only one, so that a long
simulation never holds up a night. A worker may be killed at any moment: what it was doing is given back to the queue,
and doing it twice changes nothing."""

import asyncio
import os
import threading

import django
import structlog
from procrastinate import App

AT_A_TIME = 2
LAST_WORDS = 8.0  # seconds for the jobs in work when it is told to stop

log = structlog.get_logger()


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "thaman.settings")
    django.setup()
    from django.db import connection
    from procrastinate.contrib.django import app

    from thaman.night.queue import give_back

    # There is one worker only: whatever is in work now was left behind by the last one.
    left = give_back(0)
    connection.close()
    log.info("worker", given_back=left)
    threading.Thread(target=_warm_up, name="warm up", daemon=True).start()
    # On Windows, psycopg needs the older kind of event loop.
    loop = asyncio.SelectorEventLoop if os.name == "nt" else None
    connector = app.connector.get_worker_connector()  # type: ignore[attr-defined]
    with app.replace_connector(connector) as working:
        asyncio.run(_work(working), loop_factory=loop)


def _warm_up() -> None:
    from django.db import connection

    from thaman.night import memory

    try:
        memory.warm()
    finally:
        connection.close()


async def _work(app: App) -> None:
    async with app.open_async():
        await app.run_worker_async(
            queues=["night", "lab"],
            concurrency=AT_A_TIME,
            delete_jobs="successful",
            shutdown_graceful_timeout=LAST_WORDS,
        )


if __name__ == "__main__":
    main()
