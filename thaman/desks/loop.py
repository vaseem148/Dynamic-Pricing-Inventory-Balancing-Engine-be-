"""The hand of the clock: a thread of the web process that closes the days that are over, keeps the desks awake that
somebody is looking at, and picks up what was left lying. It rests while nobody looks at anything, so that a database
that sleeps when it has nothing to do may sleep."""

import threading
from time import monotonic

import structlog
from django.db import DatabaseError, connection

from thaman.common.clock import now
from thaman.common.problems import Problem
from thaman.desks import clock
from thaman.desks.opening import tidy
from thaman.night.queue import rescue
from thaman.stream.hub import hub

log = structlog.get_logger()

EVERY = 1.0  # seconds
REST_AFTER = 60.0


class Loop(threading.Thread):
    def __init__(self) -> None:
        super().__init__(name="loop", daemon=True)
        self._stop_now = threading.Event()
        self._due: dict[str, float] = {}

    def run(self) -> None:
        wait = EVERY
        while not self._stop_now.wait(wait):
            try:
                self.turn()
                wait = EVERY
            except (DatabaseError, OSError) as error:
                log.warning("loop_failed", error=str(error))
                wait = min(wait * 2, 30.0)
            finally:
                connection.close()  # back to the pool

    def stop(self) -> None:
        self._stop_now.set()
        if self.is_alive():
            self.join(timeout=10)

    def _is_due(self, what: str, seconds: float) -> bool:
        if monotonic() < self._due.get(what, 0):
            return False
        self._due[what] = monotonic() + seconds
        return True

    def turn(self) -> None:
        looking = hub.desks()
        if not looking and monotonic() - clock.last_look > REST_AFTER:
            return
        if looking and self._is_due("look", 10):
            clock.look_at(looking)
        for desk_id, day in clock.days_that_are_over(now()):
            try:
                clock.end_day(desk_id, day)
            except Problem as problem:
                log.info("day_not_closed", desk=str(desk_id), code=problem.code)
        if self._is_due("rescue", 15):
            rescue()
        if self._is_due("tidy", 600):
            tidy()
