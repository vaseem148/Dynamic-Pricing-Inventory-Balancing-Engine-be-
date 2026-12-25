"""One connection to PostgreSQL listens for all browsers, and hands each message to the readers of its desk. It listens
only while somebody reads."""

import asyncio
import json
import threading
from typing import Any
from uuid import UUID

import psycopg
import structlog
from django.db import connection

from thaman.stream.tell import CHANNEL

log = structlog.get_logger()

MOST_WAITING = 100  # messages for one reader; a browser that is slower than that loses the oldest ones
MOST_STREAMS = 8  # of one desk: more tabs than that nobody looks at
Message = dict[str, object]
LOAD_AGAIN: Message = {"event": "again"}  # something may have been missed: the reader is told that all is new
HANG_UP: Message = {"event": "gone"}  # the stream ends


class Reader:
    """One open stream. Belongs to the event loop in which it is read."""

    def __init__(self, desk_id: UUID) -> None:
        self.desk_id = desk_id
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[Message] = asyncio.Queue(MOST_WAITING)

    async def next(self, seconds: float) -> Message | None:
        """The next message, or None if nothing came in that time."""
        try:
            return await asyncio.wait_for(self._queue.get(), seconds)
        except TimeoutError:
            return None

    def give(self, message: Message) -> None:
        """From any thread."""
        self._loop.call_soon_threadsafe(self._put, message)

    def _put(self, message: Message) -> None:
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait(message)


class Hub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._readers: dict[UUID, list[Reader]] = {}  # of each desk, the oldest first
        self._thread: threading.Thread | None = None

    def add(self, reader: Reader) -> None:
        with self._lock:
            readers = self._readers.setdefault(reader.desk_id, [])
            readers.append(reader)
            for oldest in readers[:-MOST_STREAMS]:
                oldest.give(HANG_UP)
            if self._thread is None:
                self._thread = threading.Thread(target=self._listen, name="listen", daemon=True)
                self._thread.start()

    def remove(self, reader: Reader) -> None:
        with self._lock:
            readers = self._readers.get(reader.desk_id, [])
            if reader in readers:
                readers.remove(reader)
            if not readers:
                self._readers.pop(reader.desk_id, None)

    def desks(self) -> list[UUID]:
        """The desks that somebody is looking at right now."""
        with self._lock:
            return list(self._readers)

    def _all(self) -> list[Reader]:
        with self._lock:
            return [reader for readers in self._readers.values() for reader in readers]

    def hand_out(self, payload: str) -> None:
        message: Message = json.loads(payload)
        desk_id = UUID(str(message.pop("desk")))
        with self._lock:
            readers = list(self._readers.get(desk_id, ()))
        for reader in readers:
            reader.give(message)

    def _listen(self) -> None:
        """Until nobody reads any more. After a broken connection messages may be missing, so every reader is told to
        load again."""
        wait = 0.5
        while True:
            try:
                with psycopg.connect(**_parameters(), autocommit=True) as listener:
                    listener.execute(f"LISTEN {CHANNEL}")
                    for reader in self._all():
                        reader.give(LOAD_AGAIN)
                    wait = 0.5
                    while True:
                        for notification in listener.notifies(timeout=5):
                            self.hand_out(notification.payload)
                        with self._lock:
                            if not self._readers:
                                self._thread = None
                                return
            except psycopg.Error as error:
                log.warning("listener_lost", error=str(error), wait=wait)
                threading.Event().wait(wait)
                wait = min(wait * 2, 10)
                with self._lock:
                    if not self._readers:
                        self._thread = None
                        return


def _parameters() -> dict[str, Any]:
    """Of a connection of its own, beside the pool: it stays open as long as somebody reads."""
    parameters = dict(connection.get_connection_params())
    for name in ("cursor_factory", "context", "pool"):
        parameters.pop(name, None)
    return parameters


hub = Hub()
