"""`python -m thaman`: migrates the database, starts the worker beside the web server and serves until told to stop.

One command and one container, because a free host gives one. The worker is a process of its own: the science packages
never load in the web server, and a long simulation never holds up a request.
"""

import os
import subprocess
import sys
import threading
from time import monotonic

import django
import structlog
import uvicorn
from django.core.management import call_command

from thaman.env import get_env

log = structlog.get_logger()

FELL_AT_ONCE = 20.0  # seconds: a worker that lives shorter than this is not started again right away
LONGEST_WAIT = 60.0


class Worker(threading.Thread):
    """Keeps one worker alive."""

    def __init__(self) -> None:
        super().__init__(name="worker", daemon=True)
        self._stopping = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None

    def run(self) -> None:
        wait = 1.0
        while not self._stopping.is_set():
            started = monotonic()
            self._process = subprocess.Popen([sys.executable, "-m", "thaman.worker"])
            code = self._process.wait()
            if self._stopping.is_set():
                return
            wait = min(2 * wait, LONGEST_WAIT) if monotonic() - started < FELL_AT_ONCE else 1.0
            log.error("worker_fell", exit_code=code, again_in_seconds=wait)
            self._stopping.wait(wait)

    def stop(self) -> None:
        self._stopping.set()
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "thaman.settings")
    django.setup()
    from django.db import connection

    from thaman.desks import first_start

    call_command("migrate", interactive=False, verbosity=0)
    first_start.begin()
    connection.close()

    env = get_env()
    worker = Worker()
    worker.start()
    try:
        uvicorn.run(
            "thaman.asgi:application",
            host=env.host,
            port=env.port,
            lifespan="off",
            log_config=None,
            access_log=False,
            server_header=False,
            proxy_headers=False,  # the visitor's address is worked out in one place, thaman/common/visitor.py
            timeout_graceful_shutdown=5,  # a live stream would never end by itself
        )
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
