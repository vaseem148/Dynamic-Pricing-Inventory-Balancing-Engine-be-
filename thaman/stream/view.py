"""`GET /api/v1/stream?ticket=...`: server-sent events for one browser, as `StreamEvent` in the contract has them."""

import json
from collections.abc import AsyncIterator
from typing import get_args

from asgiref.sync import sync_to_async
from django.db import connection
from django.http import HttpRequest, HttpResponse, HttpResponseBase, StreamingHttpResponse

from thaman.common.problems import Problem, problem_response
from thaman.contract.desk import Topic
from thaman.desks.clock import clock_of
from thaman.desks.models import Desk
from thaman.env import get_env
from thaman.stream.hub import Message, Reader, hub
from thaman.stream.ticket import use_ticket

SAY_SOMETHING = 15  # seconds: proxies close a connection on which nothing moves
ALL: tuple[Topic, ...] = get_args(Topic)


def _open(token: str) -> Desk | None:
    """In a thread. The connection goes back at once: a stream stays open for hours and must not keep one."""
    try:
        return use_ticket(token) if 0 < len(token) <= 100 else None
    finally:
        connection.close()


def _event(name: str, content: object) -> bytes:
    return f"event: {name}\ndata: {json.dumps(content, separators=(',', ':'))}\n\n".encode()


def _said(message: Message) -> bytes:
    """A message as the contract has it: {"event": "changed", "topics": [...]}."""
    if message["event"] == "again":
        message = {"event": "changed", "topics": list(ALL)}
    return _event(str(message["event"]), message)


async def _events(reader: Reader, first: bytes) -> AsyncIterator[bytes]:
    hub.add(reader)
    try:
        yield b"retry: 3000\n\n" + first
        while True:
            message = await reader.next(SAY_SOMETHING)
            if message is None:
                yield b": still here\n\n"
            elif message["event"] == "gone":
                return
            else:
                yield _said(message)
    finally:
        hub.remove(reader)


async def stream(request: HttpRequest) -> HttpResponseBase:
    origin = request.headers.get("Origin", "").rstrip("/")
    allowed = origin in get_env().allowed_origins
    answer: HttpResponse | StreamingHttpResponse
    if request.method != "GET":
        answer = problem_response(Problem(405, "refused", "The stream can only be read."))
    elif origin and not allowed:
        answer = problem_response(Problem(403, "wrong_origin", "The stream is for the web site."))
    else:
        desk = await sync_to_async(_open)(request.GET.get("ticket", ""))
        if desk is None:
            answer = problem_response(
                Problem(401, "ticket_used", "This ticket is not valid any more. Ask for a new one.")
            )
        else:
            clock = {"event": "clock", "clock": clock_of(desk).model_dump(mode="json")}
            answer = StreamingHttpResponse(
                _events(Reader(desk.pk), _event("clock", clock)), content_type="text/event-stream"
            )
            answer["X-Accel-Buffering"] = "no"
    answer["Cache-Control"] = "no-store"
    answer["Vary"] = "Origin"
    if allowed:
        answer["Access-Control-Allow-Origin"] = origin
    return answer
